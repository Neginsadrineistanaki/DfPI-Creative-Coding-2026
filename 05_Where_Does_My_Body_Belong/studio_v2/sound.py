"""Browser microphone levels and server-side loudness smoothing."""

import json
import math
from dataclasses import dataclass, field
from statistics import median_low

REFERENCE_RMS = .0115
AMBIENT_SAMPLES = 4

# The browser sends only a small mean-square scalar and a status string.
# No Gradio Audio component, audio uploads, or recording buffers are used.
START_MICROPHONE = """
(...inputs) => {
    window.studioV2Sound?.stop();
    const state = {status: 'waiting'};
    window.studioV2Sound = state;
    let context, stream;
    state.stop = () => {
        state.status = 'stopped';
        stream?.getTracks().forEach(track => track.stop());
        if (context && context.state !== 'closed') context.close().catch(() => {});
        delete state.analyser;
        delete state.samples;
        window.removeEventListener('pagehide', state.stop);
    };
    window.addEventListener('pagehide', state.stop, {once: true});
    const start = async () => {
        try {
            const Audio = window.AudioContext || window.webkitAudioContext;
            if (!navigator.mediaDevices?.getUserMedia || !Audio) {
                state.status = 'unavailable';
                return;
            }
            context = new Audio();
            const resumed = context.resume().then(() => true, () => false);
            stream = await navigator.mediaDevices.getUserMedia({
                audio: {autoGainControl: false, echoCancellation: false, noiseSuppression: false}
            });
            if (state.status === 'stopped') {
                state.stop();
                return;
            }
            if (!(await resumed) || context.state !== 'running') throw new Error('Audio context unavailable');
            if (state.status === 'stopped') return;
            const analyser = context.createAnalyser();
            analyser.fftSize = 2048;
            context.createMediaStreamSource(stream).connect(analyser);
            state.analyser = analyser;
            state.samples = new Float32Array(analyser.fftSize);
            state.status = 'tracking';
            stream.getAudioTracks().forEach(track => track.addEventListener('ended', () => {
                state.stop();
                state.status = 'unavailable';
            }, {once: true}));
        } catch (error) {
            if (state.status === 'stopped') return;
            state.stop();
            state.status = error?.name === 'NotAllowedError' || error?.name === 'SecurityError'
                ? 'denied' : 'unavailable';
        }
    };
    start();
    return inputs;
}
"""

READ_MICROPHONE = """
(session, _) => {
    const state = window.studioV2Sound;
    if (state?.status !== 'tracking') return [session, JSON.stringify({status: state?.status || 'waiting'})];
    state.analyser.getFloatTimeDomainData(state.samples);
    let sum = 0;
    for (const sample of state.samples) sum += sample * sample;
    return [session, JSON.stringify({
        status: 'tracking', mean_square: Math.min(1, sum / state.samples.length)
    })];
}
"""

STOP_MICROPHONE = """
(...inputs) => {
    window.studioV2Sound?.stop();
    return inputs;
}
"""


def rms_level(mean_square):
    """Convert the browser's mean-square feature into normalized RMS amplitude."""
    if not isinstance(mean_square, (int, float)) or not math.isfinite(mean_square) or not 0 <= mean_square <= 1:
        raise ValueError('Invalid microphone level.')
    return math.sqrt(mean_square)


def sound_level_to_colour(adjusted):
    """Map above-ambient RMS to grey, original palette, voice, and glow."""
    if adjusted <= .0018:
        return .34 * max(0, adjusted) / .0018
    if adjusted <= .0055:
        return .34 + .38 * (adjusted - .0018) / .0037
    return min(1, .72 + .28 * (adjusted - .0055) / (REFERENCE_RMS - .0055))


def smooth_level(previous, target, elapsed):
    time_constant = .105 if target > previous else 1.1
    return previous + (target - previous) * -math.expm1(-max(0, elapsed) / time_constant)


@dataclass
class SoundCapture:
    last_sample: float
    colour: float
    rms: float | None = None
    status: str = 'Waiting for microphone permission.'
    noise_floor: float | None = None
    ambient_levels: list[float] = field(default_factory=list)

    def sample(self, payload, now):
        packet = json.loads(payload)
        state = packet['status']
        if state == 'denied':
            return 'Microphone permission was denied. Allow access to retry or use manual colour control.'
        if state == 'unavailable':
            return 'Microphone unavailable. Check the device or use manual colour control.'
        if state != 'tracking':
            self.last_sample = now
            return None
        self.rms = rms_level(packet['mean_square'])
        if self.noise_floor is None:
            self.ambient_levels.append(self.rms)
            self.status = 'Calibrating ambient sound. Stay quiet for a moment.'
            if len(self.ambient_levels) >= AMBIENT_SAMPLES:
                self.noise_floor = median_low(self.ambient_levels)
                self.ambient_levels.clear()
            self.last_sample = now
            return None

        # Leave headroom for small ambient fluctuations, then lift quiet voices.
        margin = max(.00025, .06 * self.noise_floor)
        adjusted = max(0, self.rms - self.noise_floor - margin)
        target = sound_level_to_colour(adjusted)
        self.colour = smooth_level(self.colour, target, now - self.last_sample)
        self.last_sample = now
        self.status = 'Listening.' if target > 0 else 'Listening · near silence.'
        return None

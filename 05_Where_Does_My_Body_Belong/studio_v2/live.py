"""Webcam stream decoding and session-local pose throttling."""

import base64
import math
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from gradio.data_classes import FileData, ImageData
from PIL import Image, ImageOps

LIVE_CAMERA_ID = 'studio-v2-live-webcam'
# Gradio 6 opens the webcam preview independently of its native Record button.
# Use the native control so Gradio owns the stream transport and its lifecycle.
START_WEBCAM_STREAM = """
() => {
    const app = document.querySelector('gradio-app');
    const host = app || document.documentElement;
    const request = String(performance.now());
    host.dataset.studioV2RecordRequest = request;
    const deadline = performance.now() + 60000;
    const record = () => {
        if (host.dataset.studioV2RecordRequest !== request || performance.now() > deadline) return;
        const root = document.getElementById('studio-v2-live-webcam')
            || app?.shadowRoot?.getElementById('studio-v2-live-webcam');
        const video = root?.querySelector('video');
        const button = root?.querySelector('button[aria-label="capture photo"]');
        const label = button?.textContent.trim();
        if (label === 'Stop' || label === 'Waiting') return;
        if (root?.getClientRects().length && video?.videoWidth && video.videoHeight &&
            button && !button.disabled && label === 'Record') {
            button.click();
            return;
        }
        setTimeout(record, 100);
    };
    record();
    return [];
}
"""
STOP_WEBCAM_STREAM = """
(...inputs) => {
    const app = document.querySelector('gradio-app');
    const host = app || document.documentElement;
    delete host.dataset.studioV2RecordRequest;
    host.studioBodyCameraAttempt?.abort();
    delete host.studioBodyCameraAttempt;
    const root = document.getElementById('studio-v2-live-webcam')
        || app?.shadowRoot?.getElementById('studio-v2-live-webcam');
    if (root) {
        const button = root.querySelector('button[aria-label="capture photo"]');
        if (button?.textContent.trim() === 'Stop') button.click();
    }
    return inputs;
}
"""


BODY_CAMERA_UNAVAILABLE = 'Camera unavailable — allow camera access and retry'

# Gradio separates granting camera access from starting its stream. Click the
# native access control during the Start gesture, then Record after setup.
REQUEST_BODY_CAMERA = """
(session) => {
    const app = document.querySelector('gradio-app');
    const host = app || document.documentElement;
    const root = document.getElementById('studio-v2-live-webcam')
        || app?.shadowRoot?.getElementById('studio-v2-live-webcam');
    host.studioBodyCameraAttempt?.abort();
    delete host.dataset.studioBodyCameraError;
    if (!navigator.mediaDevices?.getUserMedia) {
        host.dataset.studioBodyCameraError = 'unavailable';
        return [session];
    }
    const attempt = new AbortController();
    host.studioBodyCameraAttempt = attempt;
    const permissionErrors = ['NotAllowedError', 'PermissionDeniedError', 'NotFoundError',
                              'NotReadableError', 'SecurityError'];
    window.addEventListener('unhandledrejection', event => {
        if (permissionErrors.includes(event.reason?.name)) {
            host.dataset.studioBodyCameraError = 'unavailable';
            event.preventDefault();
            attempt.abort();
        }
    }, { signal: attempt.signal });
    window.setTimeout(() => attempt.abort(), 15000);
    root?.querySelector('[title="grant webcam access"] button')?.click();
    return [session];
}
"""

READ_BODY_CAMERA = """
(session, _) => {
    const host = document.querySelector('gradio-app') || document.documentElement;
    const error = host.dataset.studioBodyCameraError || '';
    if (!error && host.dataset.studioV2RecordRequest && host.studioBodyCameraAttempt) {
        const root = document.getElementById('studio-v2-live-webcam')
            || host.shadowRoot?.getElementById('studio-v2-live-webcam');
        const video = root?.querySelector('video');
        const button = root?.querySelector('button[aria-label="capture photo"]');
        if (root?.getClientRects().length && video?.videoWidth &&
            button?.textContent.trim() === 'Record' && !button.disabled) button.click();
    }
    return [session, error];
}
"""

STOP_BODY_CAMERA_ON_FAILURE = f"""
(failed) => {{
    if (failed === 'stop') {{
        const host = document.querySelector('gradio-app') || document.documentElement;
        host.studioBodyCameraAttempt?.abort();
        ({STOP_WEBCAM_STREAM})();
    }}
    return [];
}}
"""


def normalize_frame(payload):
    """Decode Gradio 6's inline JPEG stream and local image payloads into RGB."""
    if isinstance(payload, np.ndarray):
        if payload.ndim == 3 and payload.shape[2] == 3 and payload.size:
            return payload
        payload = Image.fromarray(payload)
    if isinstance(payload, Image.Image):
        return np.array(ImageOps.exif_transpose(payload).convert('RGB'))
    if isinstance(payload, (ImageData, FileData)):
        payload = payload.model_dump()
    if isinstance(payload, dict):
        url = payload.get('url')
        if isinstance(url, str) and url.startswith('data:image/'):
            header, _, encoded = url.partition(',')
            if not header.endswith(';base64') or not encoded:
                raise ValueError('Invalid webcam image data URL.')
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
                return normalize_frame(image)
        payload = payload.get('path')
    if isinstance(payload, (str, Path)) and payload and '://' not in str(payload):
        with Image.open(payload) as image:
            return normalize_frame(image)
    raise ValueError('Unsupported webcam frame payload.')


@dataclass
class FrameCapture:
    started_at: float
    last_frame: float | None = None
    last_sample: float = float('-inf')
    frames_received: int = 0

    def admit(self, now):
        self.last_frame = now
        self.frames_received += 1
        # The browser targets 250 ms. Leave room for delivery jitter.
        if now - self.last_sample < .22:
            return False
        self.last_sample = now
        return True


@dataclass
class LightCapture(FrameCapture):
    tracker: object = None
    tracking_status: str = 'Waiting for a webcam frame.'
    update_pending: bool = False


@dataclass
class LiveCapture(FrameCapture):
    last_centre: list | None = None
    last_motion_time: float | None = None
    last_decoded_frame: float | None = None
    world_changed: bool = False
    zone_bases: dict | None = None
    updates_sent: int = 0
    pose_status: str = 'Waiting for a frame.'
    update_error: str = ''

    def track_motion(self, anchor, now):
        """Measure raw speed. The mapped controls are amplified before their EMA."""
        previous = self.last_centre
        distance = math.dist(previous, anchor) if previous is not None else 0
        if distance > .65:
            return None
        speed = distance / max(.15, now - self.last_motion_time) if self.last_motion_time is not None else 0
        self.last_centre = anchor
        self.last_motion_time = now
        return min(1, max(0, (speed - .035) / .65))

    def live_label(self, now=None):
        now = time.monotonic() if now is None else now
        if self.last_frame is not None and now - self.last_frame <= 3:
            return f'**Live · {self.frames_received} frames · {self.pose_status}**'
        return ''

    def status(self, now=None, *, automatic=False):
        if now is None:
            now = time.monotonic()
        if self.last_frame is None:
            if now - self.started_at > 3:
                frames = ('Waiting for the live stream. Allow camera access if prompted.' if automatic else
                          'No live webcam frames received. Select Record in the webcam panel.')
            else:
                frames = 'Waiting for the webcam. Allow camera access if prompted.'
        elif now - self.last_frame > 3:
            frames = f'{self.frames_received}. Waiting for the stream to resume.' if automatic else (
                f'{self.frames_received}. No recent frames. Check the webcam recorder.')
        else:
            frames = str(self.frames_received)
        updates = str(self.updates_sent)
        if self.update_error:
            updates += f'. {self.update_error}'
        live = self.live_label(now) if automatic else ''
        prefix = f'{live}\n\n' if live else ''
        return prefix + f'**Webcam frames received** · {frames}\n\n**Tracking mode** · {self.pose_status}\n\n**Blender updates sent** · {updates}'

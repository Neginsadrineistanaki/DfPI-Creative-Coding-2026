import json
import math
import unittest

from studio_v2.sound import AMBIENT_SAMPLES, SoundCapture, rms_level, smooth_level, sound_level_to_colour
from studio_v2.spatial import colour_mode, sound_colour


def tone_packet(rms):
    # A sine wave with the given RMS amplitude, sampled across complete periods.
    samples = [math.sqrt(2) * rms * math.sin(2 * math.pi * i / 16) for i in range(64)]
    return json.dumps({'status': 'tracking', 'mean_square': sum(value ** 2 for value in samples) / len(samples)})


class SoundTests(unittest.TestCase):
    def test_rms_extraction_from_browser_mean_square(self):
        samples = [-.5, 0, .5, 0]
        self.assertAlmostEqual(rms_level(sum(value ** 2 for value in samples) / len(samples)), math.sqrt(.125))
        for invalid in (-.01, float('nan'), 1.2):
            with self.assertRaises(ValueError):
                rms_level(invalid)

    def test_attack_is_faster_than_release(self):
        self.assertGreater(smooth_level(0, 1, .25), .85)
        self.assertGreater(smooth_level(1, 0, .25), .75)
        self.assertEqual(smooth_level(.2, 1, 0), .2)

    def calibrated(self, ambient=.002):
        capture = SoundCapture(0, 0)
        ambient_packet = tone_packet(ambient)
        for index in range(1, AMBIENT_SAMPLES + 1):
            capture.sample(ambient_packet, index / 4)
        self.assertAlmostEqual(capture.noise_floor, ambient)
        self.assertEqual(capture.colour, 0)
        return capture

    def test_calibrated_silence_and_small_ambient_variation_do_not_drive_colour(self):
        capture = self.calibrated()
        capture.sample(tone_packet(.0022), 1.25)
        self.assertLess(capture.colour, .01)
        self.assertIn('near silence', capture.status)

    def test_low_amplitude_sustained_tone_produces_noticeable_colour(self):
        capture = self.calibrated()
        voice = tone_packet(.008)
        capture.sample(voice, 1.25)
        self.assertGreater(capture.colour, .6)
        capture.sample(voice, 1.50)
        self.assertGreater(capture.colour, .65)
        self.assertAlmostEqual(capture.rms, .008)

    def test_stronger_tone_reaches_high_intensity(self):
        capture = self.calibrated()
        capture.sample(tone_packet(.014), 1.25)
        self.assertGreater(capture.colour, .9)

    def test_calibrated_sound_thresholds_match_guide(self):
        self.assertEqual([colour_mode(sound_level_to_colour(value))
                          for value in (0, .0018, .0055, .02)],
                         ['Near silence', 'Quiet sound', 'Normal voice', 'Loud voice'])
        rgb = (.18, .35, .55)
        self.assertEqual(sound_colour(rgb, 0), (.55, .55, .55))
        for original, quiet in zip(rgb, sound_colour(rgb, .34)):
            self.assertAlmostEqual(original, quiet)
        self.assertGreater(max(sound_colour(rgb, 1)), max(rgb))

    def test_silence_decays_toward_baseline(self):
        capture = self.calibrated()
        capture.sample(tone_packet(.014), 1.25)
        peak = capture.colour
        silence = tone_packet(.002)
        capture.sample(silence, 1.5)
        self.assertTrue(.75 * peak < capture.colour < peak)
        capture.sample(silence, 5)
        self.assertLess(capture.colour, .04)

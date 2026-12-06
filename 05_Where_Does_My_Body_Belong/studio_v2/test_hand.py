import unittest

import numpy as np

from studio_v2.hand import FINGERS, hand_openness, light_intensity, smooth_openness


def synthetic_hand(open_fingers):
    """A palm with finger chains in either an extended or curled configuration."""
    points = np.zeros((21, 3))
    for index, finger in enumerate(FINGERS):
        origin = np.array([(index - 2) * .24, .7, 0])
        if index in open_fingers:
            offsets = [[0, 0, 0], [0, .38, 0], [0, .72, 0], [0, 1.04, 0]]
        else:
            offsets = [[0, 0, 0], [0, .24, 0], [0, .18, -.17], [0, .03, -.09]]
        points[list(finger)] = origin + offsets
    return points


class HandTests(unittest.TestCase):
    def test_openness_orders_fist_partial_and_open_hand(self):
        dark = hand_openness(synthetic_hand(set()))
        medium = hand_openness(synthetic_hand({1, 2}))
        bright = hand_openness(synthetic_hand(set(range(5))))
        self.assertLess(dark, .15)
        self.assertTrue(.3 < medium < .7)
        self.assertGreater(bright, .9)
        self.assertEqual(light_intensity(0), .25)
        self.assertEqual(light_intensity(1), 2.5)
        self.assertAlmostEqual(light_intensity(.5), 1.375)

    def test_openness_is_invariant_to_scale_translation_and_rotation(self):
        hand = synthetic_hand({1, 2})
        rotated = hand[:, [1, 0, 2]] * [1, -1, 1]
        self.assertAlmostEqual(hand_openness(hand), hand_openness(rotated * 25 + [3, 5, 7]))

    def test_smoothing_keeps_first_value_and_limits_later_changes(self):
        self.assertEqual(smooth_openness(None, .25), .25)
        updated = smooth_openness(.25, 1)
        self.assertTrue(.25 < updated < .6)
        self.assertGreater(smooth_openness(updated, 1), updated)

    def test_degenerate_or_missing_landmarks_are_rejected(self):
        for points in (np.zeros((21, 3)), np.zeros((20, 3))):
            with self.assertRaises(ValueError):
                hand_openness(points)

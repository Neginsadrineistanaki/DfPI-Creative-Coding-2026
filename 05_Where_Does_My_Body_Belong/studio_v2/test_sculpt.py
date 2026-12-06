import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from studio_v2.hand import HandTracker
from studio_v2.sculpt import SculptCapture
from studio_v2.test_hand import synthetic_hand

LAYOUT = {'width': 8, 'depth': 6}


def hand_at(x, y=.5, openness=.5):
    return {'palm': [x, y], 'wrist': [x, y + .06], 'index': [x + .025, y - .09],
            'openness': openness}


class SculptTests(unittest.TestCase):
    def test_one_hand_observation_and_movement_generate_volumetric_sections(self):
        world = synthetic_hand(set(range(5)))
        screen = world * .13 + [.45, .42, 0]
        landmarks = lambda points: [SimpleNamespace(x=x, y=y, z=z) for x, y, z in points]
        tracker = HandTracker.__new__(HandTracker)
        tracker.detect = Mock(return_value=SimpleNamespace(
            hand_landmarks=[landmarks(screen)], hand_world_landmarks=[landmarks(world)],
        ))
        hands = tracker.observations(np.zeros((80, 100, 3)))
        self.assertEqual(len(hands), 1)
        self.assertEqual(set(hands[0]), {'palm', 'wrist', 'index', 'openness'})
        self.assertGreater(hands[0]['openness'], .9)
        capture = SculptCapture(0)
        self.assertFalse(capture.observe(hands, 0, LAYOUT))
        self.assertTrue(capture.observe([hand_at(.62, .41)], .25, LAYOUT))
        self.assertEqual(len(capture.sections), 2)
        self.assertGreater(capture.volume, .2)
        self.assertGreater(capture.sections[-1]['position'][2], capture.sections[0]['position'][2])

    def grow(self, positions, openness=.5, second=None):
        capture = SculptCapture(0)
        for time, x in positions:
            hands = [hand_at(x, openness=openness)]
            if second is not None:
                hands.append(hand_at(second))
            capture.observe(hands, time, LAYOUT)
        return capture

    def test_two_hands_widen_the_membrane(self):
        motion = [(0, .2), (.25, .32)]
        one = self.grow(motion)
        two = self.grow(motion, second=.79)
        self.assertGreater(two.distance, .4)
        self.assertGreater(two.sections[-1]['width'], one.sections[-1]['width'] + .8)

    def test_speed_increases_extrusion_and_openness_adds_width_and_softness(self):
        slow = self.grow([(0, .2), (.65, .32)], openness=.8)
        fast = self.grow([(0, .2), (.25, .32)], openness=.8)
        closed = self.grow([(0, .2), (.25, .32)], openness=.1)
        self.assertGreater(fast.energy, slow.energy)
        self.assertGreater(fast.sections[-1]['height'], slow.sections[-1]['height'])
        self.assertGreater(fast.sections[-1]['depth'], slow.sections[-1]['depth'])
        self.assertGreater(fast.sections[-1]['width'], closed.sections[-1]['width'])
        self.assertGreater(fast.sections[-1]['softness'], closed.sections[-1]['softness'])

    def test_smoothing_and_jump_rejection_prevent_spurious_growth(self):
        capture = self.grow([(0, .2), (.25, .32)])
        self.assertAlmostEqual(capture.palm[0], .254)
        previous = list(capture.sections)
        self.assertFalse(capture.observe([hand_at(.9)], .5, LAYOUT))
        self.assertEqual(capture.sections, previous)
        self.assertIn('jump ignored', capture.status)
        capture.observe([], 1.25, LAYOUT)
        self.assertFalse(capture.observe([hand_at(.75)], 1.5, LAYOUT))
        self.assertEqual(capture.sections, previous)
        self.assertTrue(capture.observe([hand_at(.89)], 1.75, LAYOUT))
        self.assertTrue(capture.sections[2]['start'])

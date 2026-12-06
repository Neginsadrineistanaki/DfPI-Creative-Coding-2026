import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from studio_v2.deformation import NEUTRAL, deformation_controls, interpolate_controls, offset_controls, snapshot_controls
from studio_v2.live import LiveCapture
from studio_v2.walking import TRACKING_LOST, describe_pose, live_pose, snapshot_pose


class WalkingTests(unittest.TestCase):
    def test_hip_midpoint_and_deformation_use_normalized_frame_positions(self):
        points = [[20, 30]] * 17
        points[11], points[12] = [30, 40], [50, 40]
        scores = [1] * 17
        start = describe_pose(points, scores, 200, 100, .25)
        shifted = [[x + 20, y + 20] for x, y in points]
        end = describe_pose(shifted, scores, 200, 100, .25)
        self.assertEqual(start['body_centre'], [.2, .4])
        self.assertEqual(end['body_centre'], [.3, .6])
        self.assertGreater(snapshot_controls(start, end)['scale'], 1)
        self.assertEqual(snapshot_controls(start, start)['height'], 1)

    def test_zone_controls_are_bounded_smoothed_and_have_a_dead_zone(self):
        start = {'frame_size': [640, 480], 'body_centre': [.5, .5]}
        right_up = {**start, 'body_centre': [.95, .05]}
        left_down = {**start, 'body_centre': [.05, .95]}
        expanded = deformation_controls(start, right_up, energy=1)
        contracted = deformation_controls(start, left_down, energy=0)
        self.assertEqual((expanded['scale'], expanded['rotation'], expanded['height']), (3, 35, 3.5))
        self.assertEqual((contracted['scale'], contracted['rotation'], contracted['height']), (.5, -35, .5))
        self.assertGreater(expanded['opening'], 1)
        self.assertLess(contracted['opening'], 1)
        self.assertEqual(deformation_controls(start, {**start, 'body_centre': [.51, .49]}, 0), NEUTRAL)
        controls = interpolate_controls(NEUTRAL, expanded)
        self.assertEqual(controls['scale'], 1.9)
        self.assertEqual(controls['height'], 2.125)
        self.assertEqual(controls['rotation'], 15.75)
        self.assertEqual(controls['energy'], .45)
        self.assertGreater(interpolate_controls(controls, expanded)['scale'], 2.3)
        self.assertGreater(controls['rotation'], 0)
        self.assertLess(controls['rotation'], expanded['rotation'])
        self.assertEqual(deformation_controls(start, right_up, energy=10)['energy'], 1)
        base = {**NEUTRAL, 'scale': 2.4, 'height': 2}
        self.assertEqual(offset_controls(base, NEUTRAL), base)
        self.assertEqual(offset_controls(base, contracted)['scale'], .5)
        self.assertEqual(offset_controls(base, expanded)['height'], 3.5)

    def test_shoulder_angle_controls_asymmetry(self):
        points = [[20, 30]] * 17
        scores = [0] * 17
        scores[5] = scores[6] = 1
        points[5], points[6] = [30, 30], [70, 30]
        neutral = describe_pose(points, scores, 200, 100, .25)
        points[5], points[6] = [30, 20], [70, 40]
        tilted = describe_pose(points, scores, 200, 100, .25)
        self.assertGreater(deformation_controls(neutral, tilted, 0)['tilt'], .8)

    def test_snapshot_requires_a_frame(self):
        with self.assertRaisesRegex(ValueError, 'camera fallback'):
            snapshot_pose(None)

    def test_changed_aspect_ratio_is_rejected(self):
        start = {'frame_size': [640, 480], 'body_centre': [.2, .5]}
        end = {'frame_size': [480, 640], 'body_centre': [.5, .5]}
        with self.assertRaisesRegex(ValueError, 'framing changed'):
            snapshot_controls(start, end)

    def test_shoulder_midpoint_is_used_when_hips_are_missing(self):
        points = [[20, 30]] * 17
        points[5], points[6] = [40, 20], [80, 40]
        points[11], points[12] = [20, 70], [40, 80]
        scores = [0] * 17
        for index in (5, 6, 11, 12):
            scores[index] = .9
        hips = describe_pose(points, scores, 200, 100, .25)
        self.assertEqual(hips['tracking_mode'], 'Tracking hips')
        np.testing.assert_allclose(hips['body_centre'], [.15, .75])
        scores[11] = 0
        shoulders = describe_pose(points, scores, 200, 100, .25)
        self.assertEqual(shoulders['tracking_mode'], 'Tracking upper body')
        np.testing.assert_allclose(shoulders['body_centre'], [.3, .3])

    def test_weighted_centroid_handles_partial_upper_body(self):
        points = [[0, 0]] * 17
        points[0], points[5], points[7], points[9] = [40, 10], [20, 30], [80, 40], [100, 50]
        scores = [0] * 17
        scores[0], scores[5], scores[7], scores[9] = 1, .8, .5, 1
        pose = describe_pose(points, scores, 200, 100, .25, [0, 0, 200, 100])
        weights = [2, 2.4, 1, 1]
        expected = np.average([[.2, .1], [.1, .3], [.4, .4], [.5, .5]], axis=0, weights=weights)
        self.assertEqual(pose['tracking_mode'], 'Tracking upper body')
        np.testing.assert_allclose(pose['body_centre'], expected)

    def test_live_pose_prefers_confidence_then_tracks_nearest_person(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        points = [[[20, 30]] * 17, [[100, 60]] * 17]
        scores = [[0] * 11 + [1, 1] + [0] * 4] * 2
        result = SimpleNamespace(keypoints=SimpleNamespace(xy=points, conf=scores),
                                 boxes=SimpleNamespace(conf=[.9, .7]))
        pipeline = SimpleNamespace(KEYPOINT_CONFIDENCE=.25, tensor_to_list=lambda value: value)
        with patch('studio_v2.walking._pose_modules', return_value=(pipeline, None)), \
                patch('studio_v2.walking.predict_frame', return_value=result):
            self.assertEqual(snapshot_pose(frame)['body_centre'], [.1, .3])
            self.assertEqual(live_pose(frame, [.51, .6])['body_centre'], [.5, .6])

    def test_bounding_box_fallback_and_lost_tracking(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        result = SimpleNamespace(keypoints=None, boxes=SimpleNamespace(xyxy=[[-10, 20, 80, 60]], conf=[.8]))
        pipeline = SimpleNamespace(KEYPOINT_CONFIDENCE=.25, tensor_to_list=lambda value: value)
        with patch('studio_v2.walking._pose_modules', return_value=(pipeline, None)), \
                patch('studio_v2.walking.predict_frame', return_value=result):
            pose = live_pose(frame, None)
            np.testing.assert_allclose(pose['body_centre'], [.2, .4])
            self.assertEqual(pose['tracking_mode'], 'Tracking person body')
            self.assertEqual(pose['joints'], [None] * 17)
            result.boxes.xyxy = [[-50, 0, -10, 60]]
            with self.assertRaisesRegex(ValueError, TRACKING_LOST):
                live_pose(frame, None)

    def test_live_motion_uses_neutral_frame_and_accepts_camera_edge(self):
        capture = LiveCapture(started_at=0)
        self.assertEqual(capture.track_motion([.5, .5], 0), 0)
        self.assertEqual(capture.track_motion([.98, .5], .25), 1)
        self.assertIsNone(capture.track_motion([.1, .95], .5))
        self.assertEqual(capture.last_centre, [.98, .5])
        self.assertEqual(capture.track_motion([.98, .5], .75), 0)

import json
import unittest
from unittest.mock import patch

from bs4 import BeautifulSoup

from studio_v2.pose_comparison import normalize_pair, pose_comparison, silhouettes, visible_points
from studio_v2.presentation import CSS


POSE = {
    5: (40, 30), 6: (60, 30), 7: (29, 20), 8: (72, 20), 9: (19, 10), 10: (82, 10),
    11: (42, 52), 12: (58, 52), 13: (43, 74), 14: (63, 70), 15: (46, 93), 16: (66, 90),
}


class PoseComparisonTests(unittest.TestCase):
    def test_full_body_uses_one_frame_and_computes_actual_similarity_labels(self):
        shifted = {i: (2 * x + 100, 2 * y + 20) for i, (x, y) in POSE.items()}
        normalized, reference = normalize_pair(POSE, shifted)
        self.assertEqual(normalized, reference)
        self.assertAlmostEqual(normalized[9][0], -31 / 22)
        panel = BeautifulSoup(silhouettes(POSE, shifted), 'html.parser')
        left, right = panel.select('svg')
        self.assertEqual(left['viewbox'], right['viewbox'])
        self.assertEqual(str(left), str(right))
        self.assertEqual(len(left.select('line')), 12)
        self.assertEqual(len(left.select('circle')), 8)
        self.assertIn('Similar shoulder angle', panel.get_text())
        self.assertIn('Similar torso lean', panel.get_text())
        self.assertIn('Similar raised-arm gesture', panel.get_text())
        self.assertNotIn('lower body was not visible', panel.get_text())
        self.assertNotIn('40, 30', panel.get_text())
        self.assertNotIn('pose_00001', str(panel))
        self.assertFalse(panel.select('svg [id]'))
        self.assertIn('.studio-pose-user { --pose-ink: #a34d36; }', CSS)
        self.assertIn('.studio-pose-painting { --pose-ink: #332e2b; }', CSS)

    def test_missing_lower_body_and_arm_joints_are_not_filled_in(self):
        points = [POSE.get(i) for i in range(17)]
        confidence = [0 if i in (7, 9, 13, 14, 15, 16) else .95 for i in range(17)]
        visible = visible_points(points, confidence)
        panel = BeautifulSoup(silhouettes(visible, POSE), 'html.parser')
        left, right = panel.select('svg')
        self.assertIn('Upper-body comparison — lower body was not visible.', panel.get_text())
        self.assertNotIn(7, visible)
        self.assertNotIn(9, visible)
        self.assertEqual(len(left.select('line')), 6)
        self.assertEqual(len(right.select('line')), 8)
        self.assertEqual(len(left.select('circle')), 6)
        self.assertEqual(len(right.select('circle')), 6)

    def test_reuses_the_exact_matched_reference_only(self):
        points = [POSE.get(i, (0, 0)) for i in range(17)]
        confidence = [.9] * 17
        painting = {'filename': 'painting.jpg'}
        participant = {'reference_pose_id': 'right', 'pose_similarity': .8,
                       'keypoints_px': points, 'keypoint_confidences': confidence}
        row = {'filename': painting['filename'], 'pose_id': 'right',
               'keypoints_json': json.dumps(points), 'keypoint_confidences_json': json.dumps(confidence)}
        with patch('studio_v2.pose_comparison._pose_rows', return_value=[{**row, 'pose_id': 'wrong'}, row]):
            match = BeautifulSoup(pose_comparison(painting, participant), 'html.parser')
            self.assertEqual(len(match.select('svg')), 2)
            self.assertEqual(pose_comparison({'filename': 'other.jpg'}, participant), '')
            self.assertEqual(pose_comparison(painting, {**participant, 'pose_similarity': None}), '')

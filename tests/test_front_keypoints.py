"""Contract fixtures only; no image inference or physical motion."""
import sys
from pathlib import Path
from dataclasses import replace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from soarm.perception.front_keypoints import FrontKeypoint, alignment_from_keypoints
from soarm.perception.planar_alignment import PlanarCamera
from soarm.perception.geometry import PerceptionRejected


class FrontKeypointTests(unittest.TestCase):
    def setUp(self):
        transform = np.eye(4); transform[2, 3] = .5
        self.camera = PlanarCamera(640, 480, 500, 500, 320, 240, transform)
        self.gripper = FrontKeypoint('grasp_center', (445, 240), .9, True, 'frame-1', 1.)
        self.cube = FrontKeypoint('cube_top_center', (420, 240), .8, True, 'frame-1', 1.)

    def align(self, g=None, t=None, **kwargs):
        return alignment_from_keypoints(self.camera, g or self.gripper, t or self.cube,
                                        gripper_height_m=.1, target_height_m=0,
                                        now=1.1, **kwargs)

    def test_height_corrected_pair_connects_to_p02(self):
        result = self.align()
        np.testing.assert_allclose(result['error_xy_m'], [0, 0], atol=1e-12)
        self.assertEqual(result['frame_id'], 'frame-1')

    def test_box_opening_is_supported(self):
        self.assertEqual(self.align(t=replace(self.cube, label='box_opening_center'))['target_landmark'],
                         'box_opening_center')

    def test_bbox_or_body_center_cannot_replace_grasp_center(self):
        with self.assertRaises(PerceptionRejected):
            self.align(g=replace(self.gripper, label='gripper_bbox_center'))
        with self.assertRaises(PerceptionRejected):
            self.align(t=replace(self.cube, label='cube_body_center'))

    def test_frame_camera_and_timestamp_mismatch_rejected(self):
        for change in [{'frame_id':'frame-2'}, {'frame_id':''}, {'timestamp':1.01}, {'camera':'wrist'}]:
            with self.subTest(change=change), self.assertRaises(PerceptionRejected):
                self.align(t=replace(self.cube, **change))

    def test_hidden_or_unknown_visibility_rejected(self):
        for visible in [False, None]:
            with self.subTest(visible=visible), self.assertRaises(PerceptionRejected):
                self.align(g=replace(self.gripper, visible=visible))

    def test_low_or_invalid_confidence_rejected(self):
        for confidence in [.1, np.nan, -1, 1.1]:
            with self.subTest(confidence=confidence), self.assertRaises(PerceptionRejected):
                self.align(t=replace(self.cube, confidence=confidence))

    def test_stale_and_outside_image_rejected(self):
        with self.assertRaises(PerceptionRejected):
            self.align(max_age_s=.01)
        with self.assertRaises(PerceptionRejected):
            self.align(g=replace(self.gripper, pixel=(640, 240)))

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            self.align(min_confidence=0)


if __name__ == '__main__':
    unittest.main()

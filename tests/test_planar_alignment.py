"""Analytic fixtures only: these are not image detections or robot rollouts."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from soarm.perception.planar_alignment import PlanarCamera, relative_xy
from soarm.perception.geometry import PerceptionRejected


class PlanarAlignmentTests(unittest.TestCase):
    def camera(self, angle=0.):
        transform = np.eye(4)
        transform[:3, 3] = [0, .21, .54]
        c, s = np.cos(angle), np.sin(angle)
        transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        return PlanarCamera(640, 480, 550, 560, 319.5, 239.5, transform)

    def pixel(self, camera, point):
        # Independent perspective projection of analytic fixture points.
        p = (np.array(point) - camera.camera_to_world[:3, 3]) @ camera.camera_to_world[:3, :3]
        return [camera.cx + camera.fx * p[0] / -p[2], camera.cy - camera.fy * p[1] / -p[2]]

    def test_relative_error_sign_and_tilted_camera(self):
        for angle in [0, .2, -.3]:
            cam = self.camera(angle)
            g, o = [.1, .1, .1], [.12, .08, .025]
            result = relative_xy(cam, self.pixel(cam, g), self.pixel(cam, o),
                                 gripper_height_m=g[2], object_height_m=o[2], timestamp=1, now=1.1)
            np.testing.assert_allclose(result['error_xy_m'], [.02, -.02], atol=1e-12)

    def test_height_correction_removes_false_xy_error(self):
        cam = self.camera()
        g, o = [.12, .1, .12], [.12, .1, .025]
        gp, op = self.pixel(cam, g), self.pixel(cam, o)
        self.assertGreater(np.linalg.norm(np.subtract(gp, op)), 1)
        corrected = relative_xy(cam, gp, op, gripper_height_m=.12,
                                object_height_m=.025, timestamp=0, now=0)
        self.assertLess(corrected['error_norm_m'], 1e-12)
        wrong = cam.point_at_height(gp, 0) - cam.point_at_height(op, 0)
        self.assertGreater(np.linalg.norm(wrong[:2]), .004)

    def test_reject_invalid_or_outside_keypoint_and_height(self):
        for pixel, height in [([np.nan, 0], 0), ([-1, 0], 0), ([640, 0], 0),
                              ([0, 480], 0), ([0], 0), ([320, 240], np.nan)]:
            with self.subTest(pixel=pixel, height=height), self.assertRaises(PerceptionRejected):
                self.camera().point_at_height(pixel, height)

    def test_reject_behind_and_parallel_planes(self):
        with self.assertRaises(PerceptionRejected):
            self.camera().point_at_height([319.5, 239.5], .6)
        with self.assertRaises(PerceptionRejected):
            self.camera(np.pi/2).point_at_height([319.5, 239.5], 0)

    def test_reject_stale_future_and_invalid_clock(self):
        for now, limit in [(2, .5), (.9, .5), (np.nan, .5), (1, 0)]:
            with self.subTest(now=now, limit=limit), self.assertRaises(PerceptionRejected):
                relative_xy(self.camera(), [320, 240], [320, 240],
                            gripper_height_m=.1, object_height_m=.025,
                            timestamp=1, now=now, max_age_s=limit)

    def test_calibration_validation_and_snapshot(self):
        cam = self.camera()
        self.assertFalse(cam.camera_to_world.flags.writeable)
        transform = cam.camera_to_world.copy()
        transform[0, 0] = 2
        with self.assertRaises(ValueError):
            PlanarCamera(640, 480, 550, 560, 319.5, 239.5, transform)
        with self.assertRaises(ValueError):
            PlanarCamera(640, 480, 0, 560, 319.5, 239.5, np.eye(4))


if __name__ == '__main__':
    unittest.main()

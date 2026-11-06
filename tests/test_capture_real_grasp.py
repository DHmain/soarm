import unittest
import numpy as np
from soarm.recording.capture_real_grasp import stationary_real


class GraspCaptureTests(unittest.TestCase):
    def test_stationary_feedback_is_copied(self):
        history = np.zeros((10, 6))
        value = stationary_real(history)
        value[0] = 99
        self.assertEqual(history[-1, 0], 0)

    def test_moving_arm_rejected(self):
        history = np.zeros((10, 6)); history[-1, 2] = .6
        with self.assertRaisesRegex(ValueError, 'moving'):
            stationary_real(history)

    def test_missing_or_nonfinite_feedback_rejected(self):
        for values in [np.zeros((7, 6)), np.full((10, 6), np.nan)]:
            with self.assertRaises(ValueError):
                stationary_real(values)

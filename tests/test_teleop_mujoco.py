import unittest
import numpy as np
from soarm.control.teleop_mujoco import relative_target, vector, KEYS
from soarm.control.replay_hardware import MotionRejected


class TeleoperationTests(unittest.TestCase):
    def test_relative_motion_preserves_initial_posture_offset(self):
        leader = np.array([10, 20, 30, 40, 50, 60.])
        follower = np.array([-10, -20, -30, -40, -50, 40.])
        np.testing.assert_allclose(relative_target(leader, leader, follower, 1/30), follower)
        np.testing.assert_allclose(relative_target(leader+.1, leader, follower, 1/30), follower+.1)

    def test_sudden_leader_movement_is_rejected_without_clipping(self):
        with self.assertRaises(MotionRejected):
            relative_target(np.ones(6)*10, np.zeros(6), np.zeros(6), 1/30)

    def test_gripper_overopening_rejected(self):
        with self.assertRaises(MotionRejected):
            relative_target(np.array([0,0,0,0,0,1.]), np.zeros(6), np.array([0,0,0,0,0,100.]), 1/30)

    def test_nonfinite_feedback_rejected(self):
        with self.assertRaises(ValueError):
            vector(dict(zip(KEYS, [0,0,0,0,0,float('nan')])))

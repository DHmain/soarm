import unittest
import numpy as np
from soarm.control.short_motor_test import make_path


class ShortMotorPathTests(unittest.TestCase):
    def test_only_pan_moves_smoothly_and_returns(self):
        initial=np.array([.1,.2,.3,.4,.5,.6]);path,times=make_path(initial)
        np.testing.assert_allclose(path[0],initial)
        np.testing.assert_allclose(path[-1],initial)
        np.testing.assert_allclose(path[:,1:],np.tile(initial[1:],(241,1)))
        self.assertAlmostEqual(float(np.max(path[:,0]-initial[0])),np.deg2rad(.5))
        self.assertEqual(times[-1],8.)
        self.assertLess(np.max(abs(np.diff(path[:,0])/np.diff(times))),np.deg2rad(.2))

    def test_nonfinite_input_rejected(self):
        with self.assertRaises(ValueError):make_path([np.nan]*6)

    def test_ten_degree_path_keeps_other_joints_fixed_and_returns(self):
        q=np.zeros(6);path,times=make_path(q,10.)
        self.assertAlmostEqual(np.rad2deg(path[:,0].max()),10.)
        self.assertEqual(times[-1],40.)
        np.testing.assert_array_equal(path[-1],q)
        np.testing.assert_array_equal(path[:,1:],0)
        self.assertLess(np.max(np.rad2deg(abs(np.diff(path[:,0])/np.diff(times)))),.76)
        with self.assertRaises(ValueError):make_path(q,20.)

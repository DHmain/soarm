"""Offline geometry regressions; no rendering, detector or USB connection."""
import unittest
import numpy as np
from soarm.sim_to_real.adapted_teacher import RealConditionTeacher
from soarm.recording.generate_motion import SimulatorTeacher


class RealConditionSceneTests(unittest.TestCase):
    def test_bare_fingers_mount_table_and_reset_height(self):
        task=RealConditionTeacher(start_pose='zero');m=task.model
        names=[m.geom(i).name for i in range(m.ngeom)]
        self.assertNotIn('fixed_pad',names);self.assertNotIn('moving_pad',names)
        np.testing.assert_allclose(m.geom('real_mount_fixture').size,[.05,.05,.005])
        self.assertAlmostEqual(m.geom('table').pos[2]+m.geom('table').size[2],-.01)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0025)
        self.assertAlmostEqual(m.camera('front').pos[2],.54)
        task.reset()
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0025)
        self.assertAlmostEqual(m.camera('front').pos[2],.54)

    def test_legacy_geometry_and_motion_thresholds_unchanged(self):
        a=RealConditionTeacher(start_pose='zero');b=SimulatorTeacher(start_pose='zero')
        self.assertGreaterEqual(b.model.geom('fixed_pad').id,0)
        self.assertAlmostEqual(b.model.geom('table').pos[2]+b.model.geom('table').size[2],0)
        np.testing.assert_array_equal(a.model.jnt_range,b.model.jnt_range)
        self.assertEqual(a.MIN_SINGULAR_VALUE,b.MIN_SINGULAR_VALUE)
        self.assertEqual(a.VERTICAL_XY_TOL,b.VERTICAL_XY_TOL)

    def test_measured_start_and_control_limits_use_current_mapping(self):
        task=RealConditionTeacher(start_pose='measured')
        np.testing.assert_allclose(task.data.qpos[:6],task.measured_start)
        self.assertEqual(task.initial_pose['mode'],'archived_measured_real_pose')
        mapped=np.deg2rad(task.runtime_mapping.ranges*task.runtime_mapping.scale[:,None]+task.runtime_mapping.offset[:,None])
        lower=np.min(mapped,axis=1);upper=np.max(mapped,axis=1)
        self.assertTrue(np.all(task.model.actuator_ctrlrange[:,0]>=lower-1e-9))
        self.assertTrue(np.all(task.model.actuator_ctrlrange[:,1]<=upper+1e-9))
        # A wrist command beyond the measured domain must not be admitted.
        self.assertLess(np.rad2deg(task.model.actuator_ctrlrange[3,1]),70)

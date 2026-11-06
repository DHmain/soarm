"""Offline geometry regressions; no rendering, detector or USB connection."""
import unittest
import json
import tempfile
from pathlib import Path
from soarm.pick_place import ROOT, MotionRejected
import numpy as np
import mujoco
from soarm.sim_to_real.adapted_teacher import RealConditionTeacher
from soarm.recording.generate_motion import SimulatorTeacher


class RealConditionSceneTests(unittest.TestCase):
    def test_experimental_candidate_requires_matching_plane(self):
        with self.assertRaisesRegex(ValueError, 'together'):
            RealConditionTeacher(candidate_path='unused')
        candidate=ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json'
        floor=ROOT/'context/floor_plane_refit1234.json'
        task=RealConditionTeacher(candidate_path=candidate,floor_path=floor,start_pose='measured')
        archived=json.loads(task.measured_source.read_text())['latest_real_readback']
        np.testing.assert_allclose(task.measured_start,task.runtime_mapping.convert(archived))
        self.assertGreater(np.rad2deg(task.model.actuator_ctrlrange[3,1]),80)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'wrong_floor.json'
            wrong=json.loads(floor.read_text());wrong['candidate_sha256']='wrong'
            path.write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, 'not bound'):
                RealConditionTeacher(candidate_path=candidate,floor_path=path,start_pose='zero')

    def test_22mm_cube_is_isolated_and_resets_at_surface(self):
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022)
        np.testing.assert_allclose(task.model.geom('cube').size,[.011]*3)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.001)
        task.reset()
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.001)
        self.assertAlmostEqual(SimulatorTeacher(start_pose='zero').model.geom('cube').size[0],.0125)

    def test_plane_aligned_table_and_cube_bottom_match_guard_plane(self):
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        m,d=task.model,task.data
        table=m.geom('table').id
        rotation=d.geom_xmat[table].reshape(3,3)
        np.testing.assert_allclose(rotation[:,2],task.floor.normal,atol=1e-10)
        top=d.geom_xpos[table]+rotation[:,2]*m.geom_size[table,2]
        self.assertAlmostEqual(top@task.floor.normal+task.floor.offset,0.,places=10)
        center=d.body('cube').xpos
        self.assertAlmostEqual(center@task.floor.normal+task.floor.offset,.011,places=9)
        task.reset()
        self.assertAlmostEqual(d.body('cube').xpos@task.floor.normal+task.floor.offset,.011,places=9)

    def test_cube_approach_separate_from_box_rim_only_in_aligned_experiment(self):
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        self.assertAlmostEqual(task.approach_clearance({'top_z_m':.018},{'rim_z_m':.05}),.065)
        legacy=RealConditionTeacher(start_pose='zero')
        self.assertAlmostEqual(legacy.approach_clearance({'top_z_m':.018},{'rim_z_m':.05}),.08)
        place,clearance=task.placement_plan({'center_world':[.32,.09,.02],'rim_z_m':.05},.053)
        self.assertGreater(clearance,.05)

    def test_dropped_cube_stops_transport(self):
        task=RealConditionTeacher(start_pose='zero',cube_size_m=.022,align_table_plane=True)
        with self.assertRaisesRegex(MotionRejected,'Cube lost during transport'):
            task.check_contacts(task,'transfer')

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

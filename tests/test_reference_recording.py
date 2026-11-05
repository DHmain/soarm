"""Reference format and held-action boundary checks for the simulator recorder."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.recording.reference_episode import ReferenceEpisode, reference_schema


class ReferenceRecordingTests(unittest.TestCase):
    def test_real_start_profile_and_legacy_start_remain_distinct(self):
        from soarm.recording.generate_motion import SimulatorTeacher
        task = SimulatorTeacher()
        self.assertLess(task.data.qpos[1],-1.)
        self.assertGreater(task.data.qpos[2],1.)
        self.assertLess(task.data.qpos[5],.05)
        np.testing.assert_array_equal(task.data.qpos[:6],task.data.ctrl)
        task.guard(task.data.qpos[:5])
        task.check_contacts(task,'reset')
        legacy = SimulatorTeacher(start_pose='zero')
        np.testing.assert_array_equal(legacy.data.qpos[:6],[0,0,0,0,0,.8])

    def test_recorded_start_outside_limits_is_rejected_not_clipped(self):
        import soarm.recording.initial_pose as initial
        from soarm.recording.generate_motion import SimulatorTeacher
        task = SimulatorTeacher(start_pose='zero')
        profile = json.loads((initial.ROOT/'context/simulation_start_pose.json').read_text())
        profile['qpos_rad'][2] = float(task.model.actuator_ctrlrange[2,1]+.1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'context').mkdir()
            (root/'context/simulation_start_pose.json').write_text(json.dumps(profile))
            with patch.object(initial,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'limits'):
                    initial.load_initial_pose(task.model)

    def test_floor_cube_has_only_table_support_and_box_is_3cm_farther(self):
        import mujoco
        from soarm.recording.generate_motion import SimulatorTeacher
        from soarm.box_task import BoxTask
        task = SimulatorTeacher()
        np.testing.assert_allclose(task.data.body('cube').xpos,[.22,0,.0125])
        np.testing.assert_allclose(task.data.body('box').xpos,[.32,0,.03])
        self.assertEqual(int(task.model.geom('pick_riser').contype[0]),0)
        for _ in range(250):
            mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0125,delta=.0001)
        contacts = [{task.model.geom(c.geom1).name,task.model.geom(c.geom2).name}
                    for c in task.data.contact]
        self.assertIn({'table','cube'},contacts)
        # Existing detector scenes must retain their old support and camera geometry.
        historical = BoxTask()
        np.testing.assert_allclose(historical.data.body('cube').xpos,[.22,0,.0425])

    def test_relocated_box_floor_physically_supports_cube(self):
        import mujoco
        from soarm.recording.generate_motion import SimulatorTeacher
        task = SimulatorTeacher()
        # Evaluator-only drop probe: not a recorded task demonstration.
        task.data.qpos[6:9] = [.32,0,.065]
        mujoco.mj_forward(task.model,task.data)
        for _ in range(500):
            mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0425,delta=.0001)
        contacts = [{task.model.geom(c.geom1).name,task.model.geom(c.geom2).name}
                    for c in task.data.contact]
        self.assertIn({'place_riser','cube'},contacts)

    def test_rejects_reference_with_different_camera_resolution(self):
        features = {
            'action':{'dtype':'float32','shape':[6]},
            'observation.state':{'dtype':'float32','shape':[6]},
            **{f'observation.images.{c}':{'dtype':'video','shape':[120,160,3]}
               for c in ['front','wrist']},
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'meta').mkdir()
            (root/'meta/info.json').write_text(json.dumps({'codebase_version':'v3.0','fps':30,'features':features}))
            with self.assertRaisesRegex(ValueError,'640x480'):
                reference_schema(root)

    def test_camera_time_advance_is_rejected(self):
        task = SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6)))
        class BadCamera:
            def rgb(self, camera):
                task.data.time += .002
                return np.zeros((480,640,3),np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            recorder = ReferenceEpisode(BadCamera(),Path(temp)/'frames')
            with self.assertRaisesRegex(RuntimeError,'advanced'):
                recorder.capture(task,np.zeros(6),'approach')

    def test_command_change_inside_interval_is_rejected(self):
        task = SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6),ctrl=np.zeros(6)))
        class Images:
            def rgb(self, camera):
                return np.zeros((480,640,3),np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            recorder = ReferenceEpisode(Images(),Path(temp)/'frames')
            recorder.capture(task,np.zeros(6),'approach')
            recorder.after_step(task,'approach')
            task.data.ctrl[0] = .01
            with self.assertRaisesRegex(RuntimeError,'between recording ticks'):
                recorder.after_step(task,'approach')


if __name__ == '__main__':
    unittest.main()

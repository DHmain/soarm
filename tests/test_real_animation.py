"""Recorded-state animation must preserve observations and never integrate physics."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.recording.initial_pose import JOINT_NAMES
from soarm.recording.replay_real import convert_states,display_frame,load_episode
from soarm.recording.generate_motion import SimulatorTeacher


class RealAnimationTests(unittest.TestCase):
    def test_conversion_preserves_source_and_does_not_clip(self):
        raw=np.array([[0.,-103.,98.,100.,0.,50.]])
        original=raw.copy();converted=convert_states(raw)
        np.testing.assert_array_equal(raw,original)
        np.testing.assert_allclose(converted,np.deg2rad([[0,-103,98,100,0,50]]))

    def test_display_has_no_physics_step_or_action(self):
        task=SimulatorTeacher(start_pose='zero');ctrl=task.data.ctrl.copy()
        pose=np.deg2rad([0,-103,98,100,0,1.])
        with patch('mujoco.mj_step',side_effect=AssertionError('Physics integration forbidden')):
            display_frame(task,pose,3.5)
        np.testing.assert_array_equal(task.data.qpos[:6],pose)
        np.testing.assert_array_equal(task.data.ctrl,ctrl)
        self.assertEqual(task.data.time,3.5)

    def test_loader_uses_observation_and_joint_names_not_actions(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'meta').mkdir();(root/'data').mkdir()
            names=[n+'.pos' for n in reversed(JOINT_NAMES)]
            (root/'meta/info.json').write_text(json.dumps({'total_episodes':1,'fps':30,
                'features':{'observation.state':{'names':names}}}))
            pq.write_table(pa.table({'episode_index':[0,0],'frame_index':[0,1],
                'timestamp':[0.,1/30],'observation.state':[[6.,5,4,3,2,1],[7.,6,5,4,3,2]],
                'action':[[999.]*6,[999.]*6]}),root/'data/file.parquet')
            states,times,_=load_episode(root,0)
            np.testing.assert_array_equal(states,[[1,2,3,4,5,6],[2,3,4,5,6,7]])
            np.testing.assert_allclose(times,[0,1/30])


if __name__=='__main__':
    unittest.main()

"""Kinematic camera attachment and physical container geometry checks."""
import sys
import unittest
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.box_task import BoxTask

class BoxCameras(unittest.TestCase):
    def test_wrist_is_rigidly_attached_and_front_is_fixed(self):
        task=BoxTask();m,d=task.model,task.data
        self.assertEqual(m.cam_bodyid[m.camera('wrist').id],m.body('gripper').id)
        np.testing.assert_allclose(m.camera('wrist').pos,[.0161,-.0464,0.])
        front=d.cam('front').xpos.copy();wrist=d.cam('wrist').xmat.copy()
        d.qpos[4]=.3;mujoco.mj_forward(m,d)
        np.testing.assert_allclose(d.cam('front').xpos,front)
        self.assertGreater(np.linalg.norm(d.cam('wrist').xmat-wrist),.1)
        R=d.body('gripper').xmat.reshape(3,3)
        np.testing.assert_allclose(R.T@(d.cam('wrist').xpos-d.body('gripper').xpos),m.camera('wrist').pos,atol=1e-12)

    def test_container_walls_have_collision(self):
        task=BoxTask()
        for n in ['box_left','box_right','box_front','box_back','place_riser']:
            geom=task.model.geom(n)
            self.assertNotEqual(int(geom.contype[0]),0)
            self.assertNotEqual(int(geom.conaffinity[0]),0)

if __name__=='__main__':unittest.main()

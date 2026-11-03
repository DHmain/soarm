"""Failure-path tests for task motion rules; never connects to hardware."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.pick_place import Task, MotionRejected

class MotionGuards(unittest.TestCase):
    def setUp(self):
        self.task=Task()

    def test_singular_configuration_rejected(self):
        # Locate an elbow singularity inside the model's actual joint limits.
        def q(e): return np.array([0,0,e,0,0])
        result=minimize_scalar(lambda e:self.task.metrics(q(e))[0],bounds=(-1.5,-1.1),method='bounded')
        self.assertLess(self.task.metrics(q(result.x))[0],self.task.MIN_SINGULAR_VALUE)
        with self.assertRaises(MotionRejected): self.task.guard(q(result.x))

    def test_branch_change_rejected(self):
        with self.assertRaisesRegex(MotionRejected,'branch'):
            self.task.guard(np.array([0,0,-1.57,0,0]))

    def test_joint_jump_rejected(self):
        with self.assertRaisesRegex(MotionRejected,'jump'):
            self.task.guard_segment(np.zeros(5),np.array([.3,0,0,0,0]))

    def test_descent_before_alignment_rejected_without_stepping(self):
        before=self.task.data.time
        with self.assertRaises(MotionRejected):
            self.task.move('descend',[.195,0,.035],.8)
        self.assertEqual(before,self.task.data.time)

    def test_grip_before_descent_rejected(self):
        with self.assertRaisesRegex(MotionRejected,'descent'):
            self.task.move('close',[.195,0,.035],-.15)
        self.assertEqual(self.task.data.time,0)

if __name__=='__main__': unittest.main()

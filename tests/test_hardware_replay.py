"""Offline mapping and fail-closed checks; never connect a real robot."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.control.replay_hardware import JointMapping,execute
from soarm.pick_place import MotionRejected
from soarm.recording.initial_pose import JOINT_NAMES


def fixture_mapping():
    return JointMapping({'verified':False,'robot_id':'test_arm',
        'arm_sign':[-1,1,1,-1,1],'arm_offset_deg':[5,0,0,0,0],
        'real_min':[-180]*5+[0],'real_max':[180]*5+[100],
        'gripper_sim_closed_open_rad':[0,.8],'gripper_real_closed_open':[0,100]})


class HardwareReplayTests(unittest.TestCase):
    def test_mapping_roundtrip_and_declared_gripper_overclose(self):
        m=fixture_mapping();q=np.array([.1,.2,-.3,.4,.5,.4])
        np.testing.assert_allclose(m.inverse(m.forward(q)),q,atol=1e-12)
        q[5]=-.15
        self.assertEqual(m.forward(q)[5],0)

    def test_arm_limit_violation_is_not_clipped(self):
        m=fixture_mapping()
        with self.assertRaises(MotionRejected):m.forward(np.array([4.,0,0,0,0,.4]))

    def test_unmeasured_gripper_opening_is_rejected(self):
        with self.assertRaisesRegex(MotionRejected,'opening'):
            fixture_mapping().forward(np.array([0,0,0,0,0,.9]))

    def test_model_limit_overshoot_is_rejected(self):
        from soarm.control.replay_hardware import ModelGuard
        guard=ModelGuard();q=np.zeros(6);q[3]=guard.task.model.actuator_ctrlrange[3,1]+.001
        with self.assertRaisesRegex(MotionRejected,'wrist_flex exceeds'):
            guard.check(q,'transfer')

    def test_unverified_mapping_rejected_before_calibration_access(self):
        with self.assertRaisesRegex(ValueError,'verified mapping'):
            fixture_mapping().require_verified('/does/not/exist.json','test_arm')

    def test_wrong_start_pose_sends_no_goals_or_torque_enable(self):
        m=fixture_mapping();q=np.array([.1,0,0,0,0,.8]);real=m.forward(q)
        bus=SimpleNamespace(is_connected=False,connect=MagicMock(),
            sync_read=MagicMock(return_value={name:0 for name in JOINT_NAMES}),
            enable_torque=MagicMock(),disconnect=MagicMock())
        def connect():bus.is_connected=True
        bus.connect.side_effect=connect
        robot=SimpleNamespace(bus=bus,is_calibrated=True,
            get_observation=MagicMock(return_value=dict(zip([n+'.pos' for n in JOINT_NAMES],real))),
            send_action=MagicMock())
        fake=SimpleNamespace(SO101Follower=lambda cfg:robot,
                             SO101FollowerConfig=lambda **kwargs:SimpleNamespace(**kwargs))
        args=SimpleNamespace(calibration=Path('/tmp/test_arm.json'),robot_id='test_arm',port='FAKE',
                             start_tolerance_rad=.05)
        with patch.object(m,'require_verified'),patch.dict(sys.modules,{'lerobot.robots.so_follower':fake}):
            with self.assertRaisesRegex(MotionRejected,'not aligned'):
                execute(args,m,np.array([[0,0,0,0,0,.8]]),None,None,np.array(['approach']),{})
        robot.send_action.assert_not_called();bus.enable_torque.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def test_fake_transport_holds_current_before_enable_and_replays(self):
        m=fixture_mapping();q=np.array([0.,0,0,0,0,.8]);current=m.forward(q)
        calls=[];clock=[100.]
        bus=SimpleNamespace(is_connected=False,connect=MagicMock(),
            sync_read=MagicMock(return_value={n:0 for n in JOINT_NAMES}),
            enable_torque=MagicMock(side_effect=lambda:calls.append('torque')),
            disconnect=MagicMock())
        bus.connect.side_effect=lambda:setattr(bus,'is_connected',True)
        def send(action):
            current[:]=[action[n+'.pos'] for n in JOINT_NAMES];calls.append('goal')
        robot=SimpleNamespace(bus=bus,is_calibrated=True,send_action=send,
            get_observation=lambda:dict(zip([n+'.pos' for n in JOINT_NAMES],current)))
        fake=SimpleNamespace(SO101Follower=lambda cfg:robot,
            SO101FollowerConfig=lambda **kwargs:SimpleNamespace(**kwargs))
        args=SimpleNamespace(calibration=Path('/tmp/test_arm.json'),robot_id='test_arm',port='FAKE',
            start_tolerance_rad=.05,tracking_tolerance_rad=.08,speed=.25)
        goals=np.vstack([q,q+np.array([.001,0,0,0,0,0])]);report={'commands_sent':0}
        with patch.object(m,'require_verified'),patch.dict(sys.modules,{'lerobot.robots.so_follower':fake}), \
             patch('soarm.control.replay_hardware.time.monotonic',side_effect=lambda:clock[0]), \
             patch('soarm.control.replay_hardware.time.sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)):
            execute(args,m,goals,goals,np.array([0,1/30]),np.array(['approach','approach']),report)
        self.assertEqual(calls[:2],['goal','torque'])
        self.assertGreaterEqual(report['commands_sent'],4)
        self.assertEqual(report['commands_sent'],calls.count('goal'))
        np.testing.assert_allclose(m.inverse(current),goals[-1],atol=1e-12)
        bus.disconnect.assert_called_once_with(disable_torque=False)


if __name__=='__main__':unittest.main()

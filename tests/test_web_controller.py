"""Web control service uses fake transport only; never opens a real USB port."""
import json
import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
from soarm.control.web_controller import PoseController
from soarm.control.web_server import handler_for
from soarm.pick_place import MotionRejected


class Transport:
    def __init__(self):self.real=np.array([10.,10.,10.,10.,10.,40.]);self.enabled=False;self.calls=[]
    def connect(self):self.calls.append('connect');return {'port':'FAKE','motor_readback_sha256':None}
    def read(self):return self.real.copy(),[int(self.enabled)]*6
    def position_mode(self):return True
    def send(self,real):self.calls.append(('goal',list(real)));self.real=np.array(real)
    def torque(self,value):self.calls.append(('torque',value));self.enabled=value
    def close(self):self.calls.append('close')


class Guard:
    def check(self,q,phase):pass


class WebControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.transport=Transport()
        candidate={'calibration_sha256':'fixture','motor_readback_sha256':'fixture'}
        self.candidate=self.root/'candidate.json';self.candidate.write_text(json.dumps(candidate))
        self.floor=self.root/'floor.json';self.floor.write_text(json.dumps(dict(candidate,frame='robot_base',normal=[0,0,1],offset_m=0,padding_m=.005,candidate_sha256=hashlib.sha256(self.candidate.read_bytes()).hexdigest())))
        self.mapping=self.root/'mapping.json';self.mapping.write_text(json.dumps(dict(control_scope='saved_pose_controller_v1',verified=False,arm_sign=[1]*5,arm_scale=[1]*5,arm_offset_deg=[0]*5,real_min=[-90]*5+[0],real_max=[90]*5+[100],gripper_sim_closed_open_rad=[0,1],gripper_real_closed_open=[0,100])))
        self.c=PoseController(self.root/'poses.json',self.mapping,self.floor,self.candidate,demo=True,transport_factory=lambda:self.transport,guard_factory=Guard)
        self.c.audit=self.root/'audit.jsonl'

    def tearDown(self):self.c.close();self.temp.cleanup()

    def connect_still(self):
        self.c.connect()
        with self.c.io:
            for _ in range(5):self.c._read()

    def test_startup_does_not_connect_or_enable_torque(self):
        self.assertEqual(self.transport.calls,[]);self.assertFalse(self.c.status()['connected'])

    def test_torque_on_sets_current_goal_before_enable_and_off_cancels(self):
        self.connect_still();self.c.set_torque(True)
        actions=[x for x in self.transport.calls if isinstance(x,tuple)]
        self.assertEqual(actions[0][0],'goal');self.assertEqual(actions[1],('torque',True))
        self.c.set_torque(False);self.assertTrue(self.c.cancel.is_set());self.assertFalse(self.transport.enabled)
        with self.assertRaises(ValueError):self.c.set_torque('false')

    def test_save_three_measured_poses_persist_and_never_send_goal(self):
        self.connect_still()
        for slot in [1,2,3]:self.c.save(slot)
        self.assertFalse(any(isinstance(x,tuple) and x[0]=='goal' for x in self.transport.calls))
        doc=json.loads((self.root/'poses.json').read_text());self.assertEqual(set(doc['poses']),{'1','2','3'})
        c2=PoseController(self.root/'poses.json',self.mapping,self.floor,self.candidate,demo=True,transport_factory=Transport,guard_factory=Guard)
        c2.audit=self.root/'second.jsonl';self.assertEqual(c2.status()['poses'],self.c.status()['poses']);c2.close()

    def test_move_requires_connection_torque_and_saved_slot(self):
        with self.assertRaises(ValueError):self.c.move(1)
        self.connect_still();self.c.save(1)
        with self.assertRaisesRegex(ValueError,'토크 ON'):self.c.move(1)
        with self.assertRaises(ValueError):self.c.save(4)

    def test_guard_rejection_sends_no_motion_command(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        class Reject:
            def check(self,q,phase):raise MotionRejected('test path rejected')
        self.c.guard_factory=Reject;before=self.c.command_count;self.c.move(1);self.c.motion.join(3)
        self.assertFalse(self.c.busy);self.assertIn('test path rejected',self.c.error)
        self.assertEqual(self.c.command_count,before)

    def test_stop_holds_and_preserves_torque(self):
        self.connect_still();self.c.set_torque(True);self.c.stop()
        self.assertTrue(self.transport.enabled);self.assertTrue(self.c.cancel.is_set())

    def test_moving_arm_and_stale_pose_signature_rejected(self):
        self.connect_still();self.c.history[-1][0]+=2
        with self.assertRaisesRegex(MotionRejected,'움직이고'):self.c.save(1)
        self.c.history=[]
        for _ in range(5):self.c._read()
        self.c.save(1);self.c.poses['1']['signature']='changed';self.c.set_torque(True)
        with self.assertRaisesRegex(ValueError,'설정이 바뀌'):self.c.move(1)

    def test_demo_transport_executes_saved_pose(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        self.c.move(1);self.c.motion.join(5)
        self.assertFalse(self.c.busy);self.assertEqual(self.c.phase,'자세 1 이동 완료')
        self.assertGreater(self.c.command_count,2)

    def test_read_failure_does_not_write_goal(self):
        self.connect_still();self.c.save(1)
        before=self.c.command_count
        self.transport.read=lambda:(_ for _ in ()).throw(ConnectionError('unplugged'))
        with self.assertRaises(ConnectionError):self.c.set_torque(True)
        self.assertEqual(self.c.command_count,before)

    def test_torque_off_during_preflight_prevents_later_motion_writes(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        entered=threading.Event();release=threading.Event()
        class WaitGuard:
            def check(self,q,phase):entered.set();release.wait(2)
        self.c.guard_factory=WaitGuard;before=self.c.command_count
        self.c.move(1);self.assertTrue(entered.wait(2))
        self.c.set_torque(False);release.set();self.c.motion.join(3)
        self.assertFalse(self.transport.enabled);self.assertEqual(self.c.command_count,before)

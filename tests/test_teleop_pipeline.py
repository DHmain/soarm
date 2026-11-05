"""No serial/GUI: verify command, feedback, conversion and rendering order."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from soarm.control import teleop_mujoco as teleop
from soarm.control.replay_hardware import JointMapping, MotionRejected


class PipelineTests(unittest.TestCase):
    def exercise(self, execute=True, reject=False, follower_only=False, mismatch=False):
        events = []
        clock = SimpleNamespace(now=0.)
        def now():
            clock.now += .00001
            return clock.now
        def sleep(t):
            clock.now += t
        mapping = JointMapping(dict(arm_sign=[1]*5, arm_offset_deg=[0]*5,
            real_min=[-180]*5+[0], real_max=[180]*5+[100],
            gripper_sim_closed_open_rad=[0,1], gripper_real_closed_open=[0,100]))
        class Bus:
            is_connected = False
            def __init__(self, name):
                self.name = name
                @dataclass
                class Calibration:
                    range_min: int = 0
                    range_max: int = 4095
                self.calibration = {'motor': Calibration()}
            def read_calibration(self): return self.calibration
            def connect(self): self.is_connected=True; events.append(self.name+'_connect')
            def disconnect(self, disable_torque):
                assert disable_torque is False
                self.is_connected=False; events.append(self.name+'_disconnect')
            def sync_read(self, *a, **kw): return {'motor':0}
            def enable_torque(self): events.append(self.name+'_enable')
            def disable_torque(self): events.append(self.name+'_disable')
        class Leader:
            def __init__(self, config): self.bus=Bus('leader'); self.reads=0
            is_calibrated = True
            def get_action(self):
                events.append('leader_read'); self.reads += 1
                # One movement after activation; first two reads anchor at zero.
                value=0 if self.reads<=2 else .1
                return dict(zip(teleop.KEYS,[value]*5+[50]))
        class Follower:
            def __init__(self, config): self.bus=Bus('follower'); self.goal=np.array([0.]*5+[50.])
            is_calibrated = not mismatch
            def get_observation(self):
                events.append('follower_read')
                # Small physical lag: feedback differs from requested target.
                q=self.goal.copy(); q[:5]*=.5
                return dict(zip(teleop.KEYS,q))
            def send_action(self, action):
                events.append('send'); self.goal=np.array([action[k] for k in teleop.KEYS])
        class Guard:
            def __init__(self): self.task=self
            def check(self, *a):
                events.append('guard')
                if reject: raise MotionRejected('fixture violation')
            def guard_segment(self, *a): events.append('segment_guard')
        class Viewer:
            def __init__(self, callback):
                self.callback=callback; self.count=0
                self.cam=SimpleNamespace(lookat=np.zeros(3))
            def __enter__(self):
                if execute: self.callback(32)
                return self
            def __exit__(self,*a): pass
            def lock(self): return nullcontext()
            def is_running(self): self.count+=1; return self.count<=2
            def set_texts(self, *a): pass
            def sync(self, **kw): events.append('sync')
        task=SimpleNamespace(model=SimpleNamespace(geom=lambda n: SimpleNamespace(rgba=np.ones(4))),data=None)
        shown=[]
        def display(task, q, timestamp): events.append('display'); shown.append(q.copy())
        args=SimpleNamespace(execute=execute,check=False,leader_port='leader',follower_port='follower',
            leader_id='leader',follower_id='follower',follower_only=follower_only,inspect_calibration=mismatch)
        from pathlib import Path
        report={'commands_sent':0,'post_command_feedback_reads':0,'frames':0}
        with patch.object(teleop, 'preflight',return_value=(mapping,Path('/tmp/leader.json'),Path('/tmp/follower.json'))), \
             patch('lerobot.teleoperators.so_leader.SO101Leader',Leader), \
             patch('lerobot.robots.so_follower.SO101Follower',Follower), \
             patch('mujoco.viewer.launch_passive',side_effect=lambda m,d,key_callback:Viewer(key_callback)), \
             patch.object(teleop,'SimulatorTeacher',return_value=task), \
             patch.object(teleop,'ModelGuard',Guard), \
             patch.object(teleop,'display_frame',side_effect=display), \
             patch.object(teleop.time,'monotonic',side_effect=now), \
             patch.object(teleop.time,'sleep',side_effect=sleep):
            if reject:
                with self.assertRaises(MotionRejected): teleop.run(args,report)
            else:
                teleop.run(args,report)
        return events,shown,report

    def test_display_uses_feedback_read_after_send_instead_of_command(self):
        events,shown,report=self.exercise()
        self.assertEqual(report['post_command_feedback_reads'],2)
        last_send=max(i for i,e in enumerate(events) if e=='send')
        last_display=max(i for i,e in enumerate(events) if e=='display')
        self.assertIn('follower_read',events[last_send+1:last_display])
        self.assertLess(events.index('send'),events.index('follower_enable'))
        self.assertAlmostEqual(shown[-1][0],np.deg2rad(.05))
        self.assertNotAlmostEqual(shown[-1][0],np.deg2rad(.1))
        self.assertEqual(events[-2:],['follower_disconnect','leader_disconnect'])
        self.assertFalse(report['hardware_connected'])

    def test_observation_only_never_sends_or_changes_torque(self):
        events,shown,report=self.exercise(execute=False)
        self.assertEqual(len(shown),2)
        self.assertEqual(report['commands_sent'],0)
        self.assertFalse(any(e in events for e in ['send','follower_enable','leader_disable']))

    def test_follower_only_diagnostics_does_not_connect_leader_or_control_motors(self):
        events,shown,report=self.exercise(execute=False,follower_only=True,mismatch=True)
        self.assertNotIn('leader_connect',events)
        self.assertNotIn('send',events)
        self.assertNotIn('follower_enable',events)
        self.assertEqual(len(shown),2)
        self.assertTrue(report['calibration_mismatch'])
        self.assertIn('calibration_diagnostics',report)

    def test_diagnostic_modes_cannot_be_combined_with_execute(self):
        for option in ['follower_only','inspect_calibration']:
            args=SimpleNamespace(execute=True,**{option:True})
            with self.assertRaises(ValueError):
                teleop.preflight(args)

    def test_guard_failure_prevents_motor_commands_and_disconnects(self):
        events,shown,report=self.exercise(reject=True)
        self.assertNotIn('send',events)
        self.assertNotIn('follower_enable',events)
        self.assertEqual(events[-2:],['follower_disconnect','leader_disconnect'])

    def test_file_check_does_not_import_or_connect_hardware(self):
        report={}
        args=SimpleNamespace(check=True,execute=True)
        from pathlib import Path
        with patch.object(teleop,'preflight',return_value=(object(),Path('/tmp/l'),Path('/tmp/f'))), \
             patch('lerobot.teleoperators.so_leader.SO101Leader') as leader, \
             patch('lerobot.robots.so_follower.SO101Follower') as follower:
            teleop.run(args,report)
        leader.assert_not_called(); follower.assert_not_called()
        self.assertTrue(report['preflight_passed'])

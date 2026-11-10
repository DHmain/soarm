# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Web control service uses fake transport only; never opens a real USB port."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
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


# === 자료형/동작 묶음: Transport; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Transport:
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):self.real=np.array([10.,10.,10.,10.,10.,40.]);self.enabled=False;self.calls=[]
    # === 처리 단위: connect ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
    def connect(self):self.calls.append('connect');return {'port':'FAKE','motor_readback_sha256':None}
    # === 처리 단위: read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_http.py
    def read(self):return self.real.copy(),[int(self.enabled)]*6
    # === 처리 단위: position_mode ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def position_mode(self):return True
    # === 처리 단위: send ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def send(self,real):self.calls.append(('goal',list(real)));self.real=np.array(real)
    # === 처리 단위: torque ===
    # 입력: self, value (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def torque(self,value):self.calls.append(('torque',value));self.enabled=value
    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):self.calls.append('close')


# === 자료형/동작 묶음: Guard; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Guard:
    # === 처리 단위: check ===
    # 입력: self, q, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
    def check(self,q,phase):pass


# === 자료형/동작 묶음: WebControllerTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class WebControllerTests(unittest.TestCase):
    # === 처리 단위: setUp ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def setUp(self):
        # 값 준비/갱신: tempfile → self.temp. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.transport=Transport()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → candidate. 다음 사용: self.candidate.write_text(json.dumps(candidate)) 에 전달됩니다.
        candidate={'calibration_sha256':'fixture','motor_readback_sha256':'fixture'}
        # 값 준비/갱신: self → self.candidate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'candidate.json' → 나눕니다.
        self.candidate=self.root/'candidate.json';self.candidate.write_text(json.dumps(candidate))
        # 값 준비/갱신: self → self.floor. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'floor.json' → 나눕니다.
        self.floor=self.root/'floor.json';self.floor.write_text(json.dumps(dict(candidate,frame='robot_base',normal=[0,0,1],offset_m=0,padding_m=.005,candidate_sha256=hashlib.sha256(self.candidate.read_bytes()).hexdigest())))
        # 값 준비/갱신: self → self.mapping. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'mapping.json' → 나눕니다.
        self.mapping=self.root/'mapping.json';self.mapping.write_text(json.dumps(dict(control_scope='saved_pose_controller_v1',verified=False,arm_sign=[1]*5,arm_scale=[1]*5,arm_offset_deg=[0]*5,real_min=[-90]*5+[0],real_max=[90]*5+[100],gripper_sim_closed_open_rad=[0,1],gripper_real_closed_open=[0,100])))
        # 값 준비/갱신: Guard, PoseController, self → self.c. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'poses.json' → 나눕니다.
        self.c=PoseController(self.root/'poses.json',self.mapping,self.floor,self.candidate,demo=True,transport_factory=lambda:self.transport,guard_factory=Guard)
        # 값 준비/갱신: self → self.c.audit. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'audit.jsonl' → 나눕니다.
        self.c.audit=self.root/'audit.jsonl'

    # === 처리 단위: tearDown ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def tearDown(self):self.c.close();self.temp.cleanup()

    # === 처리 단위: connect_still ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_controller.py
    def connect_still(self):
        self.c.connect()
        # --- 자원 범위: self.c.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.c.io:
            # --- 반복 처리: range(5)에서 항목을 하나씩 받아 _에 넣습니다. ---
            for _ in range(5):self.c._read()

    # === 처리 단위: test_startup_does_not_connect_or_enable_torque ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_startup_does_not_connect_or_enable_torque(self):
        self.assertEqual(self.transport.calls,[]);self.assertFalse(self.c.status()['connected'])

    # === 처리 단위: test_torque_on_sets_current_goal_before_enable_and_off_cancels ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_torque_on_sets_current_goal_before_enable_and_off_cancels(self):
        self.connect_still();self.c.set_torque(True)
        # 값 준비/갱신: isinstance, self, tuple, x → actions. 다음 사용: self.assertEqual(actions[0][0], 'goal') 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.transport.calls에서 값을 꺼내 x에 대입합니다.
        #      isinstance(x, tuple)가 참인 항목만 남깁니다.
        #   마지막: x를 계산하여 리스트에 순서대로 모읍니다.
        actions=[x for x in self.transport.calls if isinstance(x,tuple)]
        self.assertEqual(actions[0][0],'goal');self.assertEqual(actions[1],('torque',True))
        self.c.set_torque(False);self.assertTrue(self.c.cancel.is_set());self.assertFalse(self.transport.enabled)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):self.c.set_torque('false')

    # === 처리 단위: test_save_three_measured_poses_persist_and_never_send_goal ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_save_three_measured_poses_persist_and_never_send_goal(self):
        self.connect_still()
        # --- 반복 처리: [1, 2, 3]에서 항목을 하나씩 받아 slot에 넣습니다. ---
        for slot in [1,2,3]:self.c.save(slot)
        # 축약 반복 풀어 읽기:
        #   1. self.transport.calls에서 값을 꺼내 x에 대입합니다.
        #   마지막: isinstance(x, tuple) and x[0] == 'goal'를 요청될 때 하나씩 생성합니다.
        self.assertFalse(any(isinstance(x,tuple) and x[0]=='goal' for x in self.transport.calls))
        # 값 준비/갱신: json, self → doc. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        # 계산 순서: self.root 와 'poses.json' → 나눕니다.
        doc=json.loads((self.root/'poses.json').read_text());self.assertEqual(set(doc['poses']),{'1','2','3'})
        # 값 준비/갱신: Guard, PoseController, Transport, self → c2. 다음 사용: c2.audit = self.root / 'second.jsonl' 에 전달됩니다.
        # 계산 순서: self.root 와 'poses.json' → 나눕니다.
        c2=PoseController(self.root/'poses.json',self.mapping,self.floor,self.candidate,demo=True,transport_factory=Transport,guard_factory=Guard)
        # 값 준비/갱신: self → c2.audit. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.root 와 'second.jsonl' → 나눕니다.
        c2.audit=self.root/'second.jsonl';self.assertEqual(c2.status()['poses'],self.c.status()['poses']);c2.close()

    # === 처리 단위: test_move_requires_connection_torque_and_saved_slot ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_move_requires_connection_torque_and_saved_slot(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):self.c.move(1)
        self.connect_still();self.c.save(1)
        # --- 자원 범위: self.assertRaisesRegex(ValueError, '토크 ON')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'토크 ON'):self.c.move(1)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):self.c.save(4)

    # === 처리 단위: test_guard_rejection_sends_no_motion_command ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_guard_rejection_sends_no_motion_command(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        # === 자료형/동작 묶음: Reject; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Reject:
            # === 처리 단위: check ===
            # 입력: self, q, phase (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
            def check(self,q,phase):raise MotionRejected('test path rejected')
        # 값 준비/갱신: Reject → self.c.guard_factory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.c.guard_factory=Reject;before=self.c.command_count;self.c.move(1);self.c.motion.join(3)
        self.assertFalse(self.c.busy);self.assertIn('test path rejected',self.c.error)
        self.assertEqual(self.c.command_count,before)

    # === 처리 단위: test_stop_holds_and_preserves_torque ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stop_holds_and_preserves_torque(self):
        self.connect_still();self.c.set_torque(True);self.c.stop()
        self.assertTrue(self.transport.enabled);self.assertTrue(self.c.cancel.is_set())

    # === 처리 단위: test_moving_arm_and_stale_pose_signature_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_moving_arm_and_stale_pose_signature_rejected(self):
        self.connect_still();self.c.history[-1][0]+=2
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, '움직이고')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'움직이고'):self.c.save(1)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.c.history. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.c.history=[]
        # --- 반복 처리: range(5)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(5):self.c._read()
        self.c.save(1);self.c.poses['1']['signature']='changed';self.c.set_torque(True)
        # --- 자원 범위: self.assertRaisesRegex(ValueError, '설정이 바뀌')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'설정이 바뀌'):self.c.move(1)

    # === 처리 단위: test_demo_transport_executes_saved_pose ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_demo_transport_executes_saved_pose(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        self.c.move(1);self.c.motion.join(5)
        self.assertFalse(self.c.busy);self.assertEqual(self.c.phase,'자세 1 이동 완료')
        self.assertGreater(self.c.command_count,2)

    # === 처리 단위: test_read_failure_does_not_write_goal ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_read_failure_does_not_write_goal(self):
        self.connect_still();self.c.save(1)
        # 값 준비/갱신: self → before. 다음 사용: self.assertEqual(self.c.command_count, before) 에 전달됩니다.
        before=self.c.command_count
        # 값 준비/갱신: ConnectionError, _ → self.transport.read. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. ()에서 값을 꺼내 _에 대입합니다.
        #   마지막: _를 요청될 때 하나씩 생성합니다.
        self.transport.read=lambda:(_ for _ in ()).throw(ConnectionError('unplugged'))
        # --- 자원 범위: self.assertRaises(ConnectionError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ConnectionError):self.c.set_torque(True)
        self.assertEqual(self.c.command_count,before)

    # === 처리 단위: test_torque_off_during_preflight_prevents_later_motion_writes ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_torque_off_during_preflight_prevents_later_motion_writes(self):
        self.connect_still();self.c.save(1);self.c.set_torque(True)
        # 값 준비/갱신: threading → entered. 다음 사용: entered.set() 에 전달됩니다.
        entered=threading.Event();release=threading.Event()
        # === 자료형/동작 묶음: WaitGuard; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class WaitGuard:
            # === 처리 단위: check ===
            # 입력: self, q, phase (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
            def check(self,q,phase):entered.set();release.wait(2)
        # 값 준비/갱신: WaitGuard → self.c.guard_factory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.c.guard_factory=WaitGuard;before=self.c.command_count
        self.c.move(1);self.assertTrue(entered.wait(2))
        self.c.set_torque(False);release.set();self.c.motion.join(3)
        self.assertFalse(self.transport.enabled);self.assertEqual(self.c.command_count,before)

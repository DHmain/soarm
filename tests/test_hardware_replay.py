# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline mapping and fail-closed checks; never connect a real robot."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import numpy as np

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.control.replay_hardware import JointMapping,execute
from soarm.pick_place import MotionRejected
from soarm.recording.initial_pose import JOINT_NAMES


# === 처리 단위: fixture_mapping ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_hardware_replay.py
def fixture_mapping():
    # --- 결과 반환: JointMapping({'verified': False, 'robot_id': 'test_arm', 'arm_sign': [-1, 1, 1, -1, 1], 'arm_offset_deg': [5, 0, 0, 0, 0], 'real_min': [-180] * 5 + [0], 'real_max': [180] * 5 + …를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 계산 순서: [180] 와 5 → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: [180] * 5 와 [100] → 더합니다.
    # 계산 순서: [-180] 와 5 → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: [-180] * 5 와 [0] → 더합니다.
    return JointMapping({'verified':False,'robot_id':'test_arm',
        'arm_sign':[-1,1,1,-1,1],'arm_offset_deg':[5,0,0,0,0],
        'real_min':[-180]*5+[0],'real_max':[180]*5+[100],
        'gripper_sim_closed_open_rad':[0,.8],'gripper_real_closed_open':[0,100]})


# === 자료형/동작 묶음: HardwareReplayTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class HardwareReplayTests(unittest.TestCase):
    # === 처리 단위: test_mapping_roundtrip_and_declared_gripper_overclose ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_mapping_roundtrip_and_declared_gripper_overclose(self):
        # 값 준비/갱신: fixture_mapping → m. 다음 사용: np.testing.assert_allclose(m.inverse(m.forward(q)), q, atol=1e-12) 에 전달됩니다.
        m=fixture_mapping();q=np.array([.1,.2,-.3,.4,.5,.4])
        np.testing.assert_allclose(m.inverse(m.forward(q)),q,atol=1e-12)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → q[5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        q[5]=-.15
        self.assertEqual(m.forward(q)[5],0)

    # === 처리 단위: test_arm_limit_violation_is_not_clipped ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_arm_limit_violation_is_not_clipped(self):
        # 값 준비/갱신: fixture_mapping → m. 다음 사용: m.forward(np.array([4.0, 0, 0, 0, 0, 0.4])) 에 전달됩니다.
        m=fixture_mapping()
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):m.forward(np.array([4.,0,0,0,0,.4]))

    # === 처리 단위: test_unmeasured_gripper_opening_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_unmeasured_gripper_opening_is_rejected(self):
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'opening')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'opening'):
            fixture_mapping().forward(np.array([0,0,0,0,0,.9]))

    # === 처리 단위: test_model_limit_overshoot_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_model_limit_overshoot_is_rejected(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.replay_hardware import ModelGuard
        # 값 준비/갱신: ModelGuard → guard. 다음 사용: guard.check(q, 'transfer') 에 전달됩니다.
        guard=ModelGuard();q=np.zeros(6);q[3]=guard.task.model.actuator_ctrlrange[3,1]+.001
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'wrist_flex exceeds')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'wrist_flex exceeds'):
            guard.check(q,'transfer')

    # === 처리 단위: test_unverified_mapping_rejected_before_calibration_access ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_unverified_mapping_rejected_before_calibration_access(self):
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'verified mapping')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'verified mapping'):
            fixture_mapping().require_verified('/does/not/exist.json','test_arm')

    # === 처리 단위: test_wrong_start_pose_sends_no_goals_or_torque_enable ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_wrong_start_pose_sends_no_goals_or_torque_enable(self):
        # 값 준비/갱신: fixture_mapping → m. 다음 사용: with patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake}): 에 전달됩니다.
        m=fixture_mapping();q=np.array([.1,0,0,0,0,.8]);real=m.forward(q)
        # 값 준비/갱신: JOINT_NAMES, MagicMock, SimpleNamespace, name → bus. 다음 사용: bus.is_connected = True 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 name에 대입합니다.
        #   마지막: name를 키, 0를 값으로 딕셔너리에 저장합니다.
        bus=SimpleNamespace(is_connected=False,connect=MagicMock(),
            sync_read=MagicMock(return_value={name:0 for name in JOINT_NAMES}),
            enable_torque=MagicMock(),disconnect=MagicMock())
        # === 처리 단위: connect ===
        # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
        def connect():bus.is_connected=True
        # 값 준비/갱신: connect → bus.connect.side_effect. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        bus.connect.side_effect=connect
        # 값 준비/갱신: JOINT_NAMES, MagicMock, SimpleNamespace, bus, dict, n, real, zip → robot. 다음 사용: fake = SimpleNamespace(SO101Follower=lambda cfg: robot, SO101FollowerConfig=lambda **kwargs: SimpleNamespace(**kwargs)) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
        # 계산 순서: n 와 '.pos' → 더합니다.
        robot=SimpleNamespace(bus=bus,is_calibrated=True,
            get_observation=MagicMock(return_value=dict(zip([n+'.pos' for n in JOINT_NAMES],real))),
            send_action=MagicMock())
        # 값 준비/갱신: SimpleNamespace, kwargs, robot → fake. 다음 사용: with patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake}): 에 전달됩니다.
        fake=SimpleNamespace(SO101Follower=lambda cfg:robot,
                             SO101FollowerConfig=lambda **kwargs:SimpleNamespace(**kwargs))
        # 값 준비/갱신: Path, SimpleNamespace → args. 다음 사용: execute(args, m, np.array([[0, 0, 0, 0, 0, 0.8]]), None, None, np.array(['approach']), {}) 에 전달됩니다.
        args=SimpleNamespace(calibration=Path('/tmp/test_arm.json'),robot_id='test_arm',port='FAKE',
                             start_tolerance_rad=.05)
        # --- 자원 범위: patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with patch.object(m,'require_verified'),patch.dict(sys.modules,{'lerobot.robots.so_follower':fake}):
            # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'not aligned')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(MotionRejected,'not aligned'):
                execute(args,m,np.array([[0,0,0,0,0,.8]]),None,None,np.array(['approach']),{})
        robot.send_action.assert_not_called();bus.enable_torque.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)

    # === 처리 단위: test_fake_transport_holds_current_before_enable_and_replays ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_fake_transport_holds_current_before_enable_and_replays(self):
        # 값 준비/갱신: fixture_mapping → m. 다음 사용: with patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake}), patch('soarm.control.replay_hardware.time.monotonic'… 에 전달됩니다.
        m=fixture_mapping();q=np.array([0.,0,0,0,0,.8]);current=m.forward(q)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → calls. 다음 사용: bus = SimpleNamespace(is_connected=False, connect=MagicMock(), sync_read=MagicMock(return_value={n: 0 for n in JOINT_NAMES}), enable_torque=MagicMock(side_ef… 에 전달됩니다.
        calls=[];clock=[100.]
        # 값 준비/갱신: JOINT_NAMES, MagicMock, SimpleNamespace, calls, n → bus. 다음 사용: bus.connect.side_effect = lambda: setattr(bus, 'is_connected', True) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: n를 키, 0를 값으로 딕셔너리에 저장합니다.
        bus=SimpleNamespace(is_connected=False,connect=MagicMock(),
            sync_read=MagicMock(return_value={n:0 for n in JOINT_NAMES}),
            enable_torque=MagicMock(side_effect=lambda:calls.append('torque')),
            disconnect=MagicMock())
        # 값 준비/갱신: bus, setattr → bus.connect.side_effect. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        bus.connect.side_effect=lambda:setattr(bus,'is_connected',True)
        # === 처리 단위: send ===
        # 입력: action
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
        def send(action):
            # 값 준비/갱신: JOINT_NAMES, action, n → current[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 축약 반복 풀어 읽기:
            #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
            #   마지막: action[n + '.pos']를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: n 와 '.pos' → 더합니다.
            current[:]=[action[n+'.pos'] for n in JOINT_NAMES];calls.append('goal')
        # 값 준비/갱신: JOINT_NAMES, SimpleNamespace, bus, current, dict, n, send, zip → robot. 다음 사용: fake = SimpleNamespace(SO101Follower=lambda cfg: robot, SO101FollowerConfig=lambda **kwargs: SimpleNamespace(**kwargs)) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
        # 계산 순서: n 와 '.pos' → 더합니다.
        robot=SimpleNamespace(bus=bus,is_calibrated=True,send_action=send,
            get_observation=lambda:dict(zip([n+'.pos' for n in JOINT_NAMES],current)))
        # 값 준비/갱신: SimpleNamespace, kwargs, robot → fake. 다음 사용: with patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake}), patch('soarm.control.replay_hardware.time.monotonic'… 에 전달됩니다.
        fake=SimpleNamespace(SO101Follower=lambda cfg:robot,
            SO101FollowerConfig=lambda **kwargs:SimpleNamespace(**kwargs))
        # 값 준비/갱신: Path, SimpleNamespace → args. 다음 사용: execute(args, m, goals, goals, np.array([0, 1 / 30]), np.array(['approach', 'approach']), report) 에 전달됩니다.
        args=SimpleNamespace(calibration=Path('/tmp/test_arm.json'),robot_id='test_arm',port='FAKE',
            start_tolerance_rad=.05,tracking_tolerance_rad=.08,speed=.25)
        # 값 준비/갱신: np, q → goals. 다음 사용: execute(args, m, goals, goals, np.array([0, 1 / 30]), np.array(['approach', 'approach']), report) 에 전달됩니다.
        # 계산 순서: q 와 np.array([0.001, 0, 0, 0, 0, 0]) → 더합니다.
        goals=np.vstack([q,q+np.array([.001,0,0,0,0,0])]);report={'commands_sent':0}
        # --- 자원 범위: patch.object(m, 'require_verified'), patch.dict(sys.modules, {'lerobot.robots.so_follower': fake}), patch('soarm.control.replay_hardware.time.monotonic', side_effect=lambda: clo…를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        # 계산 순서: clock[0] 와 dt → 더합니다.
        with patch.object(m,'require_verified'),patch.dict(sys.modules,{'lerobot.robots.so_follower':fake}), \
             patch('soarm.control.replay_hardware.time.monotonic',side_effect=lambda:clock[0]), \
             patch('soarm.control.replay_hardware.time.sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)):
            # 계산 순서: 1 와 30 → 나눕니다.
            execute(args,m,goals,goals,np.array([0,1/30]),np.array(['approach','approach']),report)
        self.assertEqual(calls[:2],['goal','torque'])
        self.assertGreaterEqual(report['commands_sent'],4)
        self.assertEqual(report['commands_sent'],calls.count('goal'))
        np.testing.assert_allclose(m.inverse(current),goals[-1],atol=1e-12)
        bus.disconnect.assert_called_once_with(disable_torque=False)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()

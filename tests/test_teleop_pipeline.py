# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""No serial/GUI: verify command, feedback, conversion and rendering order."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from soarm.control import teleop_mujoco as teleop
from soarm.control.replay_hardware import JointMapping, MotionRejected


# === 자료형/동작 묶음: PipelineTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PipelineTests(unittest.TestCase):
    # === 처리 단위: exercise ===
    # 입력: self, execute, reject, follower_only, mismatch (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_teleop_pipeline.py
    def exercise(self, execute=True, reject=False, follower_only=False, mismatch=False):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → events. 다음 사용: events.append(self.name + '_connect') 에 전달됩니다.
        events = []
        # 값 준비/갱신: SimpleNamespace → clock. 다음 사용: clock.now += 1e-05 에 전달됩니다.
        clock = SimpleNamespace(now=0.)
        # === 처리 단위: now ===
        # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/display_alignment.py, src/soarm/control/floor_probe.py, src/soarm/control/pose_pairs.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py
        def now():
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → clock.now. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            clock.now += .00001
            # --- 결과 반환: clock.now를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return clock.now
        # === 처리 단위: sleep ===
        # 입력: t
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py, scripts/preview_scene.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, tests/test_live_monitor.py
        def sleep(t):
            # 값 준비/갱신: t → clock.now. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            clock.now += t
        # 값 준비/갱신: JointMapping, dict → mapping. 다음 사용: with patch.object(teleop, 'preflight', return_value=(mapping, Path('/tmp/leader.json'), Path('/tmp/follower.json'))), patch('lerobot.teleoperators.so_leader.… 에 전달됩니다.
        # 계산 순서: [180] 와 5 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [180] * 5 와 [100] → 더합니다.
        # 계산 순서: [-180] 와 5 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [-180] * 5 와 [0] → 더합니다.
        # 계산 순서: [0] 와 5 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [1] 와 5 → 곱합니다 (배열이면 원소별 곱).
        mapping = JointMapping(dict(arm_sign=[1]*5, arm_offset_deg=[0]*5,
            real_min=[-180]*5+[0], real_max=[180]*5+[100],
            gripper_sim_closed_open_rad=[0,1], gripper_real_closed_open=[0,100]))
        # === 자료형/동작 묶음: Bus; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Bus:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → is_connected. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            is_connected = False
            # === 처리 단위: __init__ ===
            # 입력: self, name (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
            def __init__(self, name):
                # 값 준비/갱신: name → self.name. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.name = name
                # === 자료형/동작 묶음: Calibration; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
                @dataclass
                class Calibration:
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → range_min. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                    range_min: int = 0
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → range_max. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                    range_max: int = 4095
                # 값 준비/갱신: Calibration → self.calibration. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.calibration = {'motor': Calibration()}
            # === 처리 단위: read_calibration ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def read_calibration(self): return self.calibration
            # === 처리 단위: connect ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
            def connect(self): self.is_connected=True; events.append(self.name+'_connect')
            # === 처리 단위: disconnect ===
            # 입력: self, disable_torque (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def disconnect(self, disable_torque):
                # 검증 기준: disable_torque is False가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
                assert disable_torque is False
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.is_connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.is_connected=False; events.append(self.name+'_disconnect')
            # === 처리 단위: sync_read ===
            # 입력: self, *a, **kw (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def sync_read(self, *a, **kw): return {'motor':0}
            # === 처리 단위: enable_torque ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def enable_torque(self): events.append(self.name+'_enable')
            # === 처리 단위: disable_torque ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def disable_torque(self): events.append(self.name+'_disable')
        # === 자료형/동작 묶음: Leader; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Leader:
            # === 처리 단위: __init__ ===
            # 입력: self, config (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
            def __init__(self, config): self.bus=Bus('leader'); self.reads=0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → is_calibrated. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            is_calibrated = True
            # === 처리 단위: get_action ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py
            def get_action(self):
                events.append('leader_read'); self.reads += 1
                # One movement after activation; first two reads anchor at zero.
                # 값 준비/갱신: self → value. 다음 사용: return dict(zip(teleop.KEYS, [value] * 5 + [50])) 에 전달됩니다.
                value=0 if self.reads<=2 else .1
                # --- 결과 반환: dict(zip(teleop.KEYS, [value] * 5 + [50]))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                # 계산 순서: [value] 와 5 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: [value] * 5 와 [50] → 더합니다.
                return dict(zip(teleop.KEYS,[value]*5+[50]))
        # === 자료형/동작 묶음: Follower; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Follower:
            # === 처리 단위: __init__ ===
            # 입력: self, config (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
            def __init__(self, config): self.bus=Bus('follower'); self.goal=np.array([0.]*5+[50.])
            # 값 준비/갱신: mismatch → is_calibrated. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            is_calibrated = not mismatch
            # === 처리 단위: get_observation ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def get_observation(self):
                events.append('follower_read')
                # Small physical lag: feedback differs from requested target.
                # 값 준비/갱신: self → q. 다음 사용: return dict(zip(teleop.KEYS, q)) 에 전달됩니다.
                q=self.goal.copy(); q[:5]*=.5
                # --- 결과 반환: dict(zip(teleop.KEYS, q))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return dict(zip(teleop.KEYS,q))
            # === 처리 단위: send_action ===
            # 입력: self, action (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py
            def send_action(self, action):
                events.append('send'); self.goal=np.array([action[k] for k in teleop.KEYS])
        # === 자료형/동작 묶음: Guard; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Guard:
            # === 처리 단위: __init__ ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
            def __init__(self): self.task=self
            # === 처리 단위: check ===
            # 입력: self, *a (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
            def check(self, *a):
                events.append('guard')
                # --- 조건 분기: reject를 만족할 때 아래 블록을 실행합니다. ---
                if reject: raise MotionRejected('fixture violation')
            # === 처리 단위: guard_segment ===
            # 입력: self, *a (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/replay_hardware.py, src/soarm/control/teleop_mujoco.py, src/soarm/pick_place.py, tests/test_motion_guards.py
            def guard_segment(self, *a): events.append('segment_guard')
        # === 자료형/동작 묶음: Viewer; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Viewer:
            # === 처리 단위: __init__ ===
            # 입력: self, callback (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
            def __init__(self, callback):
                # 값 준비/갱신: callback → self.callback. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.callback=callback; self.count=0
                # 값 준비/갱신: SimpleNamespace, np → self.cam. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.cam=SimpleNamespace(lookat=np.zeros(3))
            # === 처리 단위: __enter__ ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
            def __enter__(self):
                # --- 조건 분기: execute를 만족할 때 아래 블록을 실행합니다. ---
                if execute: self.callback(32)
                # --- 결과 반환: self를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self
            # === 처리 단위: __exit__ ===
            # 입력: self, *a (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
            def __exit__(self,*a): pass
            # === 처리 단위: lock ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
            def lock(self): return nullcontext()
            # === 처리 단위: is_running ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py, scripts/preview_scene.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
            def is_running(self): self.count+=1; return self.count<=2
            # === 처리 단위: set_texts ===
            # 입력: self, *a (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
            def set_texts(self, *a): pass
            # === 처리 단위: sync ===
            # 입력: self, **kw (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py, scripts/preview_scene.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
            def sync(self, **kw): events.append('sync')
        # 값 준비/갱신: SimpleNamespace, np → task. 다음 사용: with patch.object(teleop, 'preflight', return_value=(mapping, Path('/tmp/leader.json'), Path('/tmp/follower.json'))), patch('lerobot.teleoperators.so_leader.… 에 전달됩니다.
        task=SimpleNamespace(model=SimpleNamespace(geom=lambda n: SimpleNamespace(rgba=np.ones(4))),data=None)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → shown. 다음 사용: shown.append(q.copy()) 에 전달됩니다.
        shown=[]
        # === 처리 단위: display ===
        # 입력: task, q, timestamp
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def display(task, q, timestamp): events.append('display'); shown.append(q.copy())
        # 값 준비/갱신: SimpleNamespace, execute, follower_only, mismatch → args. 다음 사용: teleop.run(args, report) 에 전달됩니다.
        args=SimpleNamespace(execute=execute,check=False,leader_port='leader',follower_port='follower',
            leader_id='leader',follower_id='follower',follower_only=follower_only,inspect_calibration=mismatch)
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from pathlib import Path
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report. 다음 사용: teleop.run(args, report) 에 전달됩니다.
        report={'commands_sent':0,'post_command_feedback_reads':0,'frames':0}
        # --- 자원 범위: patch.object(teleop, 'preflight', return_value=(mapping, Path('/tmp/leader.json'), Path('/tmp/follower.json'))), patch('lerobot.teleoperators.so_leader.SO101Leader', Leader), pa…를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with patch.object(teleop, 'preflight',return_value=(mapping,Path('/tmp/leader.json'),Path('/tmp/follower.json'))), \
             patch('lerobot.teleoperators.so_leader.SO101Leader',Leader), \
             patch('lerobot.robots.so_follower.SO101Follower',Follower), \
             patch('mujoco.viewer.launch_passive',side_effect=lambda m,d,key_callback:Viewer(key_callback)), \
             patch.object(teleop,'SimulatorTeacher',return_value=task), \
             patch.object(teleop,'ModelGuard',Guard), \
             patch.object(teleop,'display_frame',side_effect=display), \
             patch.object(teleop.time,'monotonic',side_effect=now), \
             patch.object(teleop.time,'sleep',side_effect=sleep):
            # --- 조건 분기: reject를 만족할 때 아래 블록을 실행합니다. ---
            if reject:
                # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.assertRaises(MotionRejected): teleop.run(args,report)
            else:
                teleop.run(args,report)
        # --- 결과 반환: (events, shown, report)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return events,shown,report

    # === 처리 단위: test_display_uses_feedback_read_after_send_instead_of_command ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_display_uses_feedback_read_after_send_instead_of_command(self):
        # 값 준비/갱신: self → (events, shown, report). 다음 사용: self.assertEqual(report['post_command_feedback_reads'], 2) 에 전달됩니다.
        events,shown,report=self.exercise()
        self.assertEqual(report['post_command_feedback_reads'],2)
        # 값 준비/갱신: e, enumerate, events, i, max → last_send. 다음 사용: self.assertIn('follower_read', events[last_send + 1:last_display]) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. enumerate(events)에서 값을 꺼내 (i, e)에 대입합니다.
        #      e == 'send'가 참인 항목만 남깁니다.
        #   마지막: i를 요청될 때 하나씩 생성합니다.
        last_send=max(i for i,e in enumerate(events) if e=='send')
        # 값 준비/갱신: e, enumerate, events, i, max → last_display. 다음 사용: self.assertIn('follower_read', events[last_send + 1:last_display]) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. enumerate(events)에서 값을 꺼내 (i, e)에 대입합니다.
        #      e == 'display'가 참인 항목만 남깁니다.
        #   마지막: i를 요청될 때 하나씩 생성합니다.
        last_display=max(i for i,e in enumerate(events) if e=='display')
        # 계산 순서: last_send 와 1 → 더합니다.
        self.assertIn('follower_read',events[last_send+1:last_display])
        self.assertLess(events.index('send'),events.index('follower_enable'))
        self.assertAlmostEqual(shown[-1][0],np.deg2rad(.05))
        self.assertNotAlmostEqual(shown[-1][0],np.deg2rad(.1))
        self.assertEqual(events[-2:],['follower_disconnect','leader_disconnect'])
        self.assertFalse(report['hardware_connected'])

    # === 처리 단위: test_observation_only_never_sends_or_changes_torque ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_observation_only_never_sends_or_changes_torque(self):
        # 값 준비/갱신: self → (events, shown, report). 다음 사용: self.assertEqual(len(shown), 2) 에 전달됩니다.
        events,shown,report=self.exercise(execute=False)
        self.assertEqual(len(shown),2)
        self.assertEqual(report['commands_sent'],0)
        # 축약 반복 풀어 읽기:
        #   1. ['send', 'follower_enable', 'leader_disable']에서 값을 꺼내 e에 대입합니다.
        #   마지막: e in events를 요청될 때 하나씩 생성합니다.
        self.assertFalse(any(e in events for e in ['send','follower_enable','leader_disable']))

    # === 처리 단위: test_follower_only_diagnostics_does_not_connect_leader_or_control_motors ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_follower_only_diagnostics_does_not_connect_leader_or_control_motors(self):
        # 값 준비/갱신: self → (events, shown, report). 다음 사용: self.assertNotIn('leader_connect', events) 에 전달됩니다.
        events,shown,report=self.exercise(execute=False,follower_only=True,mismatch=True)
        self.assertNotIn('leader_connect',events)
        self.assertNotIn('send',events)
        self.assertNotIn('follower_enable',events)
        self.assertEqual(len(shown),2)
        self.assertTrue(report['calibration_mismatch'])
        self.assertIn('calibration_diagnostics',report)

    # === 처리 단위: test_diagnostic_modes_cannot_be_combined_with_execute ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_diagnostic_modes_cannot_be_combined_with_execute(self):
        # --- 반복 처리: ['follower_only', 'inspect_calibration']에서 항목을 하나씩 받아 option에 넣습니다. ---
        for option in ['follower_only','inspect_calibration']:
            # 값 준비/갱신: SimpleNamespace, option → args. 다음 사용: teleop.preflight(args) 에 전달됩니다.
            args=SimpleNamespace(execute=True,**{option:True})
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):
                teleop.preflight(args)

    # === 처리 단위: test_guard_failure_prevents_motor_commands_and_disconnects ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_guard_failure_prevents_motor_commands_and_disconnects(self):
        # 값 준비/갱신: self → (events, shown, report). 다음 사용: self.assertNotIn('send', events) 에 전달됩니다.
        events,shown,report=self.exercise(reject=True)
        self.assertNotIn('send',events)
        self.assertNotIn('follower_enable',events)
        self.assertEqual(events[-2:],['follower_disconnect','leader_disconnect'])

    # === 처리 단위: test_file_check_does_not_import_or_connect_hardware ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_file_check_does_not_import_or_connect_hardware(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report. 다음 사용: teleop.run(args, report) 에 전달됩니다.
        report={}
        # 값 준비/갱신: SimpleNamespace → args. 다음 사용: teleop.run(args, report) 에 전달됩니다.
        args=SimpleNamespace(check=True,execute=True)
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from pathlib import Path
        # --- 자원 범위: patch.object(teleop, 'preflight', return_value=(object(), Path('/tmp/l'), Path('/tmp/f'))), patch('lerobot.teleoperators.so_leader.SO101Leader'), patch('lerobot.robots.so_follow…를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with patch.object(teleop,'preflight',return_value=(object(),Path('/tmp/l'),Path('/tmp/f'))), \
             patch('lerobot.teleoperators.so_leader.SO101Leader') as leader, \
             patch('lerobot.robots.so_follower.SO101Follower') as follower:
            teleop.run(args,report)
        leader.assert_not_called(); follower.assert_not_called()
        self.assertTrue(report['preflight_passed'])

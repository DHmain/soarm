# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
import time
import unittest
from unittest.mock import patch

import numpy as np

from soarm.control.live_monitor import LiveMonitor


# === 자료형/동작 묶음: FakeFollower; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FakeFollower:
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.closed. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.closed = False
    # === 처리 단위: connect ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
    def connect(self):
        # --- 결과 반환: {'port': 'TEST'}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return {'port': 'TEST'}
    # === 처리 단위: read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_http.py
    def read(self):
        # --- 결과 반환: (np.arange(6, dtype=float), [0] * 6)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: [0] 와 6 → 곱합니다 (배열이면 원소별 곱).
        return np.arange(6, dtype=float), [0]*6
    # === 처리 단위: send ===
    # 입력: self, *args (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def send(self, *args):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise AssertionError('No position writes allowed')
    # === 처리 단위: torque ===
    # 입력: self, *args (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def torque(self, *args):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise AssertionError('No torque writes allowed')
    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.closed. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.closed = True


# === 자료형/동작 묶음: FakeCamera; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FakeCamera:
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.released. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.released = False
    # === 처리 단위: isOpened ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/recording/capture_real_grasp.py
    def isOpened(self):
        # --- 결과 반환: True를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return True
    # === 처리 단위: set ===
    # 입력: self, *args (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/control_mapping_draft.py, src/soarm/control/live_monitor.py, src/soarm/control/pose_pairs.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/vision_expert.py, src/soarm/control/web_controller.py, src/soarm/perception/observer.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/generate_motion.py, src/soarm/recording/reference_episode.py, src/soarm/recording/replay_real.py, src/soarm/recording/validate_dataset.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/train_act.py, tests/test_training_contract.py, tests/test_web_controller.py
    def set(self, *args):
        # --- 결과 반환: True를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return True
    # === 처리 단위: read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_http.py
    def read(self):
        time.sleep(.01)
        # --- 결과 반환: (True, np.zeros((48, 64, 3), dtype=np.uint8))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return True, np.zeros((48, 64, 3), dtype=np.uint8)
    # === 처리 단위: release ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/recording/capture_real_grasp.py
    def release(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.released. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.released = True


# === 자료형/동작 묶음: LiveMonitorTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class LiveMonitorTests(unittest.TestCase):
    # === 처리 단위: wait_until ===
    # 입력: self, condition (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_live_monitor.py
    def wait_until(self, condition):
        # 값 준비/갱신: time → deadline. 다음 사용: while time.monotonic() < deadline: 에 전달됩니다.
        # 계산 순서: time.monotonic() 와 2 → 더합니다.
        deadline = time.monotonic()+2
        # --- 반복 조건: time.monotonic() < deadline가 참인 동안 실행합니다. ---
        while time.monotonic() < deadline:
            # --- 조건 분기: condition()를 만족할 때 아래 블록을 실행합니다. ---
            if condition():
                # --- 결과 반환: 반환값 없이 현재 함수를 끝냅니다. ---
                return
            time.sleep(.01)
        self.fail('Sampling did not complete')

    # === 처리 단위: test_read_only_samples_cursor_and_camera_close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_read_only_samples_cursor_and_camera_close(self):
        # 값 준비/갱신: FakeCamera, FakeFollower → (follower, camera). 다음 사용: m = LiveMonitor(transport_factory=lambda: follower, camera_factory=lambda path: camera) 에 전달됩니다.
        follower, camera = FakeFollower(), FakeCamera()
        # 값 준비/갱신: LiveMonitor, camera, follower → m. 다음 사용: self.assertFalse(m.status()['running']) 에 전달됩니다.
        m = LiveMonitor(transport_factory=lambda: follower, camera_factory=lambda path: camera)
        self.assertFalse(m.status()['running'])
        self.assertIsNone(m.frame())
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            m.start()
            self.wait_until(lambda: len(m.status()['samples']) >= 2 and m.frame() is not None)
            # 값 준비/갱신: m → state. 다음 사용: self.assertEqual(state['motor_commands_sent'], 0) 에 전달됩니다.
            state = m.status()
            self.assertEqual(state['motor_commands_sent'], 0)
            self.assertEqual(state['last']['real'], list(range(6)))
            self.assertTrue(m.frame().startswith(b'\xff\xd8'))
            # 값 준비/갱신: state → cursor. 다음 사용: self.assertTrue(all((row['seq'] > cursor for row in m.status(cursor)['samples']))) 에 전달됩니다.
            cursor = state['last']['seq']
            # 축약 반복 풀어 읽기:
            #   1. m.status(cursor)['samples']에서 값을 꺼내 row에 대입합니다.
            #   마지막: row['seq'] > cursor를 요청될 때 하나씩 생성합니다.
            self.assertTrue(all(row['seq'] > cursor for row in m.status(cursor)['samples']))
            # 값 준비/갱신: m → thread. 다음 사용: self.assertIs(m.thread, thread) 에 전달됩니다.
            thread = m.thread
            m.start()
            self.assertIs(m.thread, thread)
        finally:
            m.close()
        self.assertTrue(follower.closed)
        self.assertTrue(camera.released)
        self.assertFalse(m.status()['running'])

    # === 처리 단위: test_camera_survives_follower_connect_failure ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_camera_survives_follower_connect_failure(self):
        # === 자료형/동작 묶음: MissingFollower; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class MissingFollower(FakeFollower):
            # === 처리 단위: connect ===
            # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
            def connect(self):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('no USB')
        # 값 준비/갱신: FakeCamera, LiveMonitor, MissingFollower → m. 다음 사용: m.start() 에 전달됩니다.
        m = LiveMonitor(transport_factory=MissingFollower, camera_factory=lambda path: FakeCamera())
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            m.start()
            self.wait_until(lambda: m.frame() is not None)
            self.assertIn('no USB', m.status()['error'])
            self.assertFalse(m.status()['connected'])
        finally:
            m.close()

    # === 처리 단위: test_stale_frame_not_returned ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stale_frame_not_returned(self):
        # 값 준비/갱신: LiveMonitor → m. 다음 사용: m.jpeg = b'old' 에 전달됩니다.
        m = LiveMonitor()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → m.jpeg. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        m.jpeg = b'old'
        # 값 준비/갱신: time → m.frame_at. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: time.time() 와 3 → 뺍니다.
        m.frame_at = time.time()-3
        self.assertIsNone(m.frame())

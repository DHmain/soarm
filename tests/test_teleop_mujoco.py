# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import numpy as np
from soarm.control.teleop_mujoco import relative_target, vector, KEYS
from soarm.control.replay_hardware import MotionRejected


# === 자료형/동작 묶음: TeleoperationTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class TeleoperationTests(unittest.TestCase):
    # === 처리 단위: test_relative_motion_preserves_initial_posture_offset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_relative_motion_preserves_initial_posture_offset(self):
        # 값 준비/갱신: np → leader. 다음 사용: np.testing.assert_allclose(relative_target(leader, leader, follower, 1 / 30), follower) 에 전달됩니다.
        leader = np.array([10, 20, 30, 40, 50, 60.])
        # 값 준비/갱신: np → follower. 다음 사용: np.testing.assert_allclose(relative_target(leader, leader, follower, 1 / 30), follower) 에 전달됩니다.
        follower = np.array([-10, -20, -30, -40, -50, 40.])
        # 계산 순서: 1 와 30 → 나눕니다.
        np.testing.assert_allclose(relative_target(leader, leader, follower, 1/30), follower)
        # 계산 순서: follower 와 0.1 → 더합니다.
        # 계산 순서: 1 와 30 → 나눕니다.
        # 계산 순서: leader 와 0.1 → 더합니다.
        np.testing.assert_allclose(relative_target(leader+.1, leader, follower, 1/30), follower+.1)

    # === 처리 단위: test_sudden_leader_movement_is_rejected_without_clipping ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_sudden_leader_movement_is_rejected_without_clipping(self):
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):
            # 계산 순서: 1 와 30 → 나눕니다.
            # 계산 순서: np.ones(6) 와 10 → 곱합니다 (배열이면 원소별 곱).
            relative_target(np.ones(6)*10, np.zeros(6), np.zeros(6), 1/30)

    # === 처리 단위: test_gripper_overopening_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_gripper_overopening_rejected(self):
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):
            # 계산 순서: 1 와 30 → 나눕니다.
            relative_target(np.array([0,0,0,0,0,1.]), np.zeros(6), np.array([0,0,0,0,0,100.]), 1/30)

    # === 처리 단위: test_nonfinite_feedback_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_nonfinite_feedback_rejected(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):
            vector(dict(zip(KEYS, [0,0,0,0,0,float('nan')])))

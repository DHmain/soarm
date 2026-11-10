# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import numpy as np
from soarm.recording.capture_real_grasp import stationary_real


# === 자료형/동작 묶음: GraspCaptureTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class GraspCaptureTests(unittest.TestCase):
    # === 처리 단위: test_stationary_feedback_is_copied ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stationary_feedback_is_copied(self):
        # 값 준비/갱신: np → history. 다음 사용: value = stationary_real(history) 에 전달됩니다.
        history = np.zeros((10, 6))
        # 값 준비/갱신: history, stationary_real → value. 다음 사용: value[0] = 99 에 전달됩니다.
        value = stationary_real(history)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → value[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        value[0] = 99
        self.assertEqual(history[-1, 0], 0)

    # === 처리 단위: test_moving_arm_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_moving_arm_rejected(self):
        # 값 준비/갱신: np → history. 다음 사용: stationary_real(history) 에 전달됩니다.
        history = np.zeros((10, 6)); history[-1, 2] = .6
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'moving')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError, 'moving'):
            stationary_real(history)

    # === 처리 단위: test_missing_or_nonfinite_feedback_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_missing_or_nonfinite_feedback_rejected(self):
        # --- 반복 처리: [np.zeros((7, 6)), np.full((10, 6), np.nan)]에서 항목을 하나씩 받아 values에 넣습니다. ---
        for values in [np.zeros((7, 6)), np.full((10, 6), np.nan)]:
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):
                stationary_real(values)

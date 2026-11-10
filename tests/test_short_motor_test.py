# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import numpy as np
from soarm.control.short_motor_test import make_path


# === 자료형/동작 묶음: ShortMotorPathTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ShortMotorPathTests(unittest.TestCase):
    # === 처리 단위: test_only_pan_moves_smoothly_and_returns ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_only_pan_moves_smoothly_and_returns(self):
        # 값 준비/갱신: np → initial. 다음 사용: np.testing.assert_allclose(path[0], initial) 에 전달됩니다.
        initial=np.array([.1,.2,.3,.4,.5,.6]);path,times=make_path(initial)
        np.testing.assert_allclose(path[0],initial)
        np.testing.assert_allclose(path[-1],initial)
        np.testing.assert_allclose(path[:,1:],np.tile(initial[1:],(241,1)))
        # 계산 순서: path[:, 0] 와 initial[0] → 뺍니다.
        self.assertAlmostEqual(float(np.max(path[:,0]-initial[0])),np.deg2rad(.5))
        self.assertEqual(times[-1],8.)
        # 계산 순서: np.diff(path[:, 0]) 와 np.diff(times) → 나눕니다.
        self.assertLess(np.max(abs(np.diff(path[:,0])/np.diff(times))),np.deg2rad(.2))

    # === 처리 단위: test_nonfinite_input_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_nonfinite_input_rejected(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):make_path([np.nan]*6)

    # === 처리 단위: test_ten_degree_path_keeps_other_joints_fixed_and_returns ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_ten_degree_path_keeps_other_joints_fixed_and_returns(self):
        # 값 준비/갱신: np → q. 다음 사용: np.testing.assert_array_equal(path[-1], q) 에 전달됩니다.
        q=np.zeros(6);path,times=make_path(q,10.)
        self.assertAlmostEqual(np.rad2deg(path[:,0].max()),10.)
        self.assertEqual(times[-1],40.)
        np.testing.assert_array_equal(path[-1],q)
        np.testing.assert_array_equal(path[:,1:],0)
        # 계산 순서: np.diff(path[:, 0]) 와 np.diff(times) → 나눕니다.
        self.assertLess(np.max(np.rad2deg(abs(np.diff(path[:,0])/np.diff(times)))),.76)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):make_path(q,20.)

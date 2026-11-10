# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Failure-path tests for task motion rules; never connects to hardware."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.pick_place import Task, MotionRejected

# === 자료형/동작 묶음: MotionGuards; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class MotionGuards(unittest.TestCase):
    # === 처리 단위: setUp ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def setUp(self):
        # 값 준비/갱신: Task → self.task. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task=Task()

    # === 처리 단위: test_singular_configuration_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_singular_configuration_rejected(self):
        # Locate an elbow singularity inside the model's actual joint limits.
        # === 처리 단위: q ===
        # 입력: e
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_motion_guards.py
        def q(e): return np.array([0,0,e,0,0])
        # 값 준비/갱신: e, minimize_scalar, q, self → result. 다음 사용: self.assertLess(self.task.metrics(q(result.x))[0], self.task.MIN_SINGULAR_VALUE) 에 전달됩니다.
        result=minimize_scalar(lambda e:self.task.metrics(q(e))[0],bounds=(-1.5,-1.1),method='bounded')
        self.assertLess(self.task.metrics(q(result.x))[0],self.task.MIN_SINGULAR_VALUE)
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected): self.task.guard(q(result.x))

    # === 처리 단위: test_branch_change_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_branch_change_rejected(self):
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'branch')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'branch'):
            self.task.guard(np.array([0,0,-1.57,0,0]))

    # === 처리 단위: test_joint_jump_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_joint_jump_rejected(self):
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'jump')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'jump'):
            self.task.guard_segment(np.zeros(5),np.array([.3,0,0,0,0]))

    # === 처리 단위: test_descent_before_alignment_rejected_without_stepping ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_descent_before_alignment_rejected_without_stepping(self):
        # 값 준비/갱신: self → before. 다음 사용: self.assertEqual(before, self.task.data.time) 에 전달됩니다.
        before=self.task.data.time
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):
            self.task.move('descend',[.195,0,.035],.8)
        self.assertEqual(before,self.task.data.time)

    # === 처리 단위: test_grip_before_descent_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_grip_before_descent_rejected(self):
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'descent')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'descent'):
            self.task.move('close',[.195,0,.035],-.15)
        self.assertEqual(self.task.data.time,0)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__': unittest.main()

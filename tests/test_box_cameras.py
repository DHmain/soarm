# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Kinematic camera attachment and physical container geometry checks."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import sys
import unittest
from pathlib import Path
import mujoco
import numpy as np
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.box_task import BoxTask

# === 자료형/동작 묶음: BoxCameras; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class BoxCameras(unittest.TestCase):
    # === 처리 단위: test_wrist_is_rigidly_attached_and_front_is_fixed ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_wrist_is_rigidly_attached_and_front_is_fixed(self):
        # 값 준비/갱신: BoxTask → task. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        task=BoxTask();m,d=task.model,task.data
        self.assertEqual(m.cam_bodyid[m.camera('wrist').id],m.body('gripper').id)
        np.testing.assert_allclose(m.camera('wrist').pos,[.0161,-.0464,0.])
        # 값 준비/갱신: d → front. 다음 사용: np.testing.assert_allclose(d.cam('front').xpos, front) 에 전달됩니다.
        front=d.cam('front').xpos.copy();wrist=d.cam('wrist').xmat.copy()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → d.qpos[4]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        d.qpos[4]=.3;mujoco.mj_forward(m,d)
        np.testing.assert_allclose(d.cam('front').xpos,front)
        # 계산 순서: d.cam('wrist').xmat 와 wrist → 뺍니다.
        self.assertGreater(np.linalg.norm(d.cam('wrist').xmat-wrist),.1)
        # 값 준비/갱신: d → R. 다음 사용: np.testing.assert_allclose(R.T @ (d.cam('wrist').xpos - d.body('gripper').xpos), m.camera('wrist').pos, atol=1e-12) 에 전달됩니다.
        R=d.body('gripper').xmat.reshape(3,3)
        # 계산 순서: d.cam('wrist').xpos 와 d.body('gripper').xpos → 뺍니다.
        # 계산 순서: R.T 와 d.cam('wrist').xpos - d.body('gripper').xpos → 행렬 곱을 계산합니다.
        np.testing.assert_allclose(R.T@(d.cam('wrist').xpos-d.body('gripper').xpos),m.camera('wrist').pos,atol=1e-12)

    # === 처리 단위: test_container_walls_have_collision ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_container_walls_have_collision(self):
        # 값 준비/갱신: BoxTask → task. 다음 사용: geom = task.model.geom(n) 에 전달됩니다.
        task=BoxTask()
        # --- 반복 처리: ['box_left', 'box_right', 'box_front', 'box_back', 'place_riser']에서 항목을 하나씩 받아 n에 넣습니다. ---
        for n in ['box_left','box_right','box_front','box_back','place_riser']:
            # 값 준비/갱신: n, task → geom. 다음 사용: self.assertNotEqual(int(geom.contype[0]), 0) 에 전달됩니다.
            geom=task.model.geom(n)
            self.assertNotEqual(int(geom.contype[0]),0)
            self.assertNotEqual(int(geom.conaffinity[0]),0)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()

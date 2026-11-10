# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Contract fixtures only; no image inference or physical motion."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import sys
from pathlib import Path
from dataclasses import replace
import unittest
import numpy as np

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.perception.front_keypoints import FrontKeypoint, alignment_from_keypoints
from soarm.perception.planar_alignment import PlanarCamera
from soarm.perception.geometry import PerceptionRejected


# === 자료형/동작 묶음: FrontKeypointTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FrontKeypointTests(unittest.TestCase):
    # === 처리 단위: setUp ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def setUp(self):
        # 값 준비/갱신: np → transform. 다음 사용: self.camera = PlanarCamera(640, 480, 500, 500, 320, 240, transform) 에 전달됩니다.
        transform = np.eye(4); transform[2, 3] = .5
        # 값 준비/갱신: PlanarCamera, transform → self.camera. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.camera = PlanarCamera(640, 480, 500, 500, 320, 240, transform)
        # 값 준비/갱신: FrontKeypoint → self.gripper. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.gripper = FrontKeypoint('grasp_center', (445, 240), .9, True, 'frame-1', 1.)
        # 값 준비/갱신: FrontKeypoint → self.cube. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube = FrontKeypoint('cube_top_center', (420, 240), .8, True, 'frame-1', 1.)

    # === 처리 단위: align ===
    # 입력: self, g, t, **kwargs (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_front_keypoints.py
    def align(self, g=None, t=None, **kwargs):
        # --- 결과 반환: alignment_from_keypoints(self.camera, g or self.gripper, t or self.cube, gripper_height_m=0.1, target_height_m=0, now=1.1, **kwargs)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return alignment_from_keypoints(self.camera, g or self.gripper, t or self.cube,
                                        gripper_height_m=.1, target_height_m=0,
                                        now=1.1, **kwargs)

    # === 처리 단위: test_height_corrected_pair_connects_to_p02 ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_height_corrected_pair_connects_to_p02(self):
        # 값 준비/갱신: self → result. 다음 사용: np.testing.assert_allclose(result['error_xy_m'], [0, 0], atol=1e-12) 에 전달됩니다.
        result = self.align()
        np.testing.assert_allclose(result['error_xy_m'], [0, 0], atol=1e-12)
        self.assertEqual(result['frame_id'], 'frame-1')

    # === 처리 단위: test_box_opening_is_supported ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_box_opening_is_supported(self):
        self.assertEqual(self.align(t=replace(self.cube, label='box_opening_center'))['target_landmark'],
                         'box_opening_center')

    # === 처리 단위: test_bbox_or_body_center_cannot_replace_grasp_center ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_bbox_or_body_center_cannot_replace_grasp_center(self):
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            self.align(g=replace(self.gripper, label='gripper_bbox_center'))
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            self.align(t=replace(self.cube, label='cube_body_center'))

    # === 처리 단위: test_frame_camera_and_timestamp_mismatch_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_frame_camera_and_timestamp_mismatch_rejected(self):
        # --- 반복 처리: [{'frame_id': 'frame-2'}, {'frame_id': ''}, {'timestamp': 1.01}, {'camera': 'wrist'}]에서 항목을 하나씩 받아 change에 넣습니다. ---
        for change in [{'frame_id':'frame-2'}, {'frame_id':''}, {'timestamp':1.01}, {'camera':'wrist'}]:
            # --- 자원 범위: self.subTest(change=change), self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.subTest(change=change), self.assertRaises(PerceptionRejected):
                self.align(t=replace(self.cube, **change))

    # === 처리 단위: test_hidden_or_unknown_visibility_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_hidden_or_unknown_visibility_rejected(self):
        # --- 반복 처리: [False, None]에서 항목을 하나씩 받아 visible에 넣습니다. ---
        for visible in [False, None]:
            # --- 자원 범위: self.subTest(visible=visible), self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.subTest(visible=visible), self.assertRaises(PerceptionRejected):
                self.align(g=replace(self.gripper, visible=visible))

    # === 처리 단위: test_low_or_invalid_confidence_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_low_or_invalid_confidence_rejected(self):
        # --- 반복 처리: [0.1, np.nan, -1, 1.1]에서 항목을 하나씩 받아 confidence에 넣습니다. ---
        for confidence in [.1, np.nan, -1, 1.1]:
            # --- 자원 범위: self.subTest(confidence=confidence), self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.subTest(confidence=confidence), self.assertRaises(PerceptionRejected):
                self.align(t=replace(self.cube, confidence=confidence))

    # === 처리 단위: test_stale_and_outside_image_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stale_and_outside_image_rejected(self):
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            self.align(max_age_s=.01)
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            self.align(g=replace(self.gripper, pixel=(640, 240)))

    # === 처리 단위: test_invalid_threshold_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_invalid_threshold_rejected(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):
            self.align(min_confidence=0)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    unittest.main()

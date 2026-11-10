# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Analytic fixtures only: these are not image detections or robot rollouts."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import sys
from pathlib import Path
import unittest

import numpy as np

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.perception.planar_alignment import PlanarCamera, relative_xy
from soarm.perception.geometry import PerceptionRejected


# === 자료형/동작 묶음: PlanarAlignmentTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PlanarAlignmentTests(unittest.TestCase):
    # === 처리 단위: camera ===
    # 입력: self, angle (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/camera_mount.py, src/soarm/recording/generate_motion.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/vision.py, tests/test_box_cameras.py, tests/test_planar_alignment.py, tests/test_real_condition_scene.py
    def camera(self, angle=0.):
        # 값 준비/갱신: np → transform. 다음 사용: transform[:3, 3] = [0, 0.21, 0.54] 에 전달됩니다.
        transform = np.eye(4)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transform[:3, 3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        transform[:3, 3] = [0, .21, .54]
        # 값 준비/갱신: angle, np → (c, s). 다음 사용: transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]] 에 전달됩니다.
        c, s = np.cos(angle), np.sin(angle)
        # 값 준비/갱신: c, s → transform[:3, :3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        # --- 결과 반환: PlanarCamera(640, 480, 550, 560, 319.5, 239.5, transform)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return PlanarCamera(640, 480, 550, 560, 319.5, 239.5, transform)

    # === 처리 단위: pixel ===
    # 입력: self, camera, point (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_planar_alignment.py
    def pixel(self, camera, point):
        # Independent perspective projection of analytic fixture points.
        # 값 준비/갱신: camera, np, point → p. 다음 사용: return [camera.cx + camera.fx * p[0] / -p[2], camera.cy - camera.fy * p[1] / -p[2]] 에 전달됩니다.
        # 계산 순서: np.array(point) 와 camera.camera_to_world[:3, 3] → 뺍니다.
        # 계산 순서: np.array(point) - camera.camera_to_world[:3, 3] 와 camera.camera_to_world[:3, :3] → 행렬 곱을 계산합니다.
        p = (np.array(point) - camera.camera_to_world[:3, 3]) @ camera.camera_to_world[:3, :3]
        # --- 결과 반환: [camera.cx + camera.fx * p[0] / -p[2], camera.cy - camera.fy * p[1] / -p[2]]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: camera.fy 와 p[1] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: camera.fy * p[1] 와 -p[2] → 나눕니다.
        # 계산 순서: camera.cy 와 camera.fy * p[1] / -p[2] → 뺍니다.
        # 계산 순서: camera.fx 와 p[0] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: camera.fx * p[0] 와 -p[2] → 나눕니다.
        # 계산 순서: camera.cx 와 camera.fx * p[0] / -p[2] → 더합니다.
        return [camera.cx + camera.fx * p[0] / -p[2], camera.cy - camera.fy * p[1] / -p[2]]

    # === 처리 단위: test_relative_error_sign_and_tilted_camera ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_relative_error_sign_and_tilted_camera(self):
        # --- 반복 처리: [0, 0.2, -0.3]에서 항목을 하나씩 받아 angle에 넣습니다. ---
        for angle in [0, .2, -.3]:
            # 값 준비/갱신: angle, self → cam. 다음 사용: result = relative_xy(cam, self.pixel(cam, g), self.pixel(cam, o), gripper_height_m=g[2], object_height_m=o[2], timestamp=1, now=1.1) 에 전달됩니다.
            cam = self.camera(angle)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → (g, o). 다음 사용: result = relative_xy(cam, self.pixel(cam, g), self.pixel(cam, o), gripper_height_m=g[2], object_height_m=o[2], timestamp=1, now=1.1) 에 전달됩니다.
            g, o = [.1, .1, .1], [.12, .08, .025]
            # 값 준비/갱신: cam, g, o, relative_xy, self → result. 다음 사용: np.testing.assert_allclose(result['error_xy_m'], [0.02, -0.02], atol=1e-12) 에 전달됩니다.
            result = relative_xy(cam, self.pixel(cam, g), self.pixel(cam, o),
                                 gripper_height_m=g[2], object_height_m=o[2], timestamp=1, now=1.1)
            np.testing.assert_allclose(result['error_xy_m'], [.02, -.02], atol=1e-12)

    # === 처리 단위: test_height_correction_removes_false_xy_error ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_height_correction_removes_false_xy_error(self):
        # 값 준비/갱신: self → cam. 다음 사용: gp, op = (self.pixel(cam, g), self.pixel(cam, o)) 에 전달됩니다.
        cam = self.camera()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → (g, o). 다음 사용: gp, op = (self.pixel(cam, g), self.pixel(cam, o)) 에 전달됩니다.
        g, o = [.12, .1, .12], [.12, .1, .025]
        # 값 준비/갱신: cam, g, o, self → (gp, op). 다음 사용: self.assertGreater(np.linalg.norm(np.subtract(gp, op)), 1) 에 전달됩니다.
        gp, op = self.pixel(cam, g), self.pixel(cam, o)
        self.assertGreater(np.linalg.norm(np.subtract(gp, op)), 1)
        # 값 준비/갱신: cam, gp, op, relative_xy → corrected. 다음 사용: self.assertLess(corrected['error_norm_m'], 1e-12) 에 전달됩니다.
        corrected = relative_xy(cam, gp, op, gripper_height_m=.12,
                                object_height_m=.025, timestamp=0, now=0)
        self.assertLess(corrected['error_norm_m'], 1e-12)
        # 값 준비/갱신: cam, gp, op → wrong. 다음 사용: self.assertGreater(np.linalg.norm(wrong[:2]), 0.004) 에 전달됩니다.
        # 계산 순서: cam.point_at_height(gp, 0) 와 cam.point_at_height(op, 0) → 뺍니다.
        wrong = cam.point_at_height(gp, 0) - cam.point_at_height(op, 0)
        self.assertGreater(np.linalg.norm(wrong[:2]), .004)

    # === 처리 단위: test_reject_invalid_or_outside_keypoint_and_height ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_reject_invalid_or_outside_keypoint_and_height(self):
        # --- 반복 처리: [([np.nan, 0], 0), ([-1, 0], 0), ([640, 0], 0), ([0, 480], 0), ([0], 0), ([320, 240], np.nan)]에서 항목을 하나씩 받아 (pixel, height)에 넣습니다. ---
        for pixel, height in [([np.nan, 0], 0), ([-1, 0], 0), ([640, 0], 0),
                              ([0, 480], 0), ([0], 0), ([320, 240], np.nan)]:
            # --- 자원 범위: self.subTest(pixel=pixel, height=height), self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.subTest(pixel=pixel, height=height), self.assertRaises(PerceptionRejected):
                self.camera().point_at_height(pixel, height)

    # === 처리 단위: test_reject_behind_and_parallel_planes ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_reject_behind_and_parallel_planes(self):
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            self.camera().point_at_height([319.5, 239.5], .6)
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):
            # 계산 순서: np.pi 와 2 → 나눕니다.
            self.camera(np.pi/2).point_at_height([319.5, 239.5], 0)

    # === 처리 단위: test_reject_stale_future_and_invalid_clock ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_reject_stale_future_and_invalid_clock(self):
        # --- 반복 처리: [(2, 0.5), (0.9, 0.5), (np.nan, 0.5), (1, 0)]에서 항목을 하나씩 받아 (now, limit)에 넣습니다. ---
        for now, limit in [(2, .5), (.9, .5), (np.nan, .5), (1, 0)]:
            # --- 자원 범위: self.subTest(now=now, limit=limit), self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.subTest(now=now, limit=limit), self.assertRaises(PerceptionRejected):
                relative_xy(self.camera(), [320, 240], [320, 240],
                            gripper_height_m=.1, object_height_m=.025,
                            timestamp=1, now=now, max_age_s=limit)

    # === 처리 단위: test_calibration_validation_and_snapshot ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_calibration_validation_and_snapshot(self):
        # 값 준비/갱신: self → cam. 다음 사용: self.assertFalse(cam.camera_to_world.flags.writeable) 에 전달됩니다.
        cam = self.camera()
        self.assertFalse(cam.camera_to_world.flags.writeable)
        # 값 준비/갱신: cam → transform. 다음 사용: transform[0, 0] = 2 에 전달됩니다.
        transform = cam.camera_to_world.copy()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transform[0, 0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        transform[0, 0] = 2
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):
            PlanarCamera(640, 480, 550, 560, 319.5, 239.5, transform)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):
            PlanarCamera(640, 480, 0, 560, 319.5, 239.5, np.eye(4))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    unittest.main()

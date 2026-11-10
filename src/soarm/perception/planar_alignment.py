# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Height-aware front alignment geometry, independent of detectors and simulator truth.

Pixels must already be undistorted. Camera axes follow MuJoCo/OpenGL:
+X right, +Y up, viewing -Z. Heights refer to the measured keypoints,
not an object's body origin. Output is a measurement, never a motion command.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from dataclasses import dataclass

import numpy as np

from .geometry import PerceptionRejected


# === 자료형/동작 묶음: PlanarCamera; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
@dataclass(frozen=True)
class PlanarCamera:
    # 필드 width: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    width: int
    # 필드 height: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    height: int
    # 필드 fx: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    fx: float
    # 필드 fy: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    fy: float
    # 필드 cx: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    cx: float
    # 필드 cy: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    cy: float
    # 필드 camera_to_world: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    camera_to_world: np.ndarray

    # === 처리 단위: __post_init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __post_init__(self):
        # --- 조건 분기: not isinstance(self.width, int) or not isinstance(self.height, int) or self.width <= 0 or (self.height <= 0)를 만족할 때 아래 블록을 실행합니다. ---
        if (not isinstance(self.width, int) or not isinstance(self.height, int)
                or self.width <= 0 or self.height <= 0):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid image dimensions')
        # --- 조건 분기: not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid intrinsics')
        # 값 준비/갱신: float, np, self → transform. 다음 사용: if transform.shape != (4, 4) or not np.isfinite(transform).all() or (not np.allclose(transform[3], [0, 0, 0, 1])) or (not np.allclose(transform[:3, :3].T @ t… 에 전달됩니다.
        transform = np.array(self.camera_to_world, dtype=float, copy=True)
        # --- 조건 분기: transform.shape != (4, 4) or not np.isfinite(transform).all() or (not np.allclose(transform[3], [0, 0, 0, 1])) or (not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.ey…를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: transform[:3, :3].T 와 transform[:3, :3] → 행렬 곱을 계산합니다.
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-6)):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid camera-to-world rigid transform')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transform.flags.writeable. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        transform.flags.writeable = False
        object.__setattr__(self, 'camera_to_world', transform)

    # === 처리 단위: point_at_height ===
    # 입력: self, pixel, height_m (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/planar_alignment.py, tests/test_planar_alignment.py
    def point_at_height(self, pixel, height_m):
        """Intersect a measured pixel ray with world Z=height_m; no depth input."""
        # 값 준비/갱신: float, np, pixel → uv. 다음 사용: if uv.shape != (2,) or not np.isfinite(uv).all() or (not np.isfinite(height_m)): 에 전달됩니다.
        uv = np.asarray(pixel, dtype=float)
        # --- 조건 분기: uv.shape != (2,) or not np.isfinite(uv).all() or (not np.isfinite(height_m))를 만족할 때 아래 블록을 실행합니다. ---
        if uv.shape != (2,) or not np.isfinite(uv).all() or not np.isfinite(height_m):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Invalid keypoint or height')
        # --- 조건 분기: not (0 <= uv[0] < self.width and 0 <= uv[1] < self.height)를 만족할 때 아래 블록을 실행합니다. ---
        if not (0 <= uv[0] < self.width and 0 <= uv[1] < self.height):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Keypoint outside image')
        # 값 준비/갱신: np, self, uv → direction. 다음 사용: if abs(direction[2]) / np.linalg.norm(direction) < 0.001: 에 전달됩니다.
        # 계산 순서: uv[1] 와 self.cy → 뺍니다.
        # 계산 순서: -(uv[1] - self.cy) 와 self.fy → 나눕니다.
        # 계산 순서: uv[0] 와 self.cx → 뺍니다.
        # 계산 순서: uv[0] - self.cx 와 self.fx → 나눕니다.
        # 계산 순서: self.camera_to_world[:3, :3] 와 np.array([(uv[0] - self.cx) / self.fx, -(uv[1] - self.cy) / self.fy, -1.0]) → 행렬 곱을 계산합니다.
        direction = self.camera_to_world[:3, :3] @ np.array([
            (uv[0] - self.cx) / self.fx, -(uv[1] - self.cy) / self.fy, -1.])
        # --- 조건 분기: abs(direction[2]) / np.linalg.norm(direction) < 0.001를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: abs(direction[2]) 와 np.linalg.norm(direction) → 나눕니다.
        if abs(direction[2]) / np.linalg.norm(direction) < 1e-3:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Ray nearly parallel to height plane')
        # 값 준비/갱신: self → origin. 다음 사용: distance = (height_m - origin[2]) / direction[2] 에 전달됩니다.
        origin = self.camera_to_world[:3, 3]
        # 값 준비/갱신: direction, height_m, origin → distance. 다음 사용: if distance <= 0: 에 전달됩니다.
        # 계산 순서: height_m 와 origin[2] → 뺍니다.
        # 계산 순서: height_m - origin[2] 와 direction[2] → 나눕니다.
        distance = (height_m - origin[2]) / direction[2]
        # --- 조건 분기: distance <= 0를 만족할 때 아래 블록을 실행합니다. ---
        if distance <= 0:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Height plane behind camera')
        # --- 결과 반환: origin + distance * direction를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: distance 와 direction → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: origin 와 distance * direction → 더합니다.
        return origin + distance * direction


# === 처리 단위: relative_xy ===
# 입력: camera, gripper_pixel, object_pixel, gripper_height_m, object_height_m, timestamp, now, max_age_s
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/front_keypoints.py, tests/test_planar_alignment.py
def relative_xy(camera, gripper_pixel, object_pixel, *, gripper_height_m,
                object_height_m, timestamp, now, max_age_s=0.5):
    """Return object minus gripper XY from two keypoints in the SAME front frame.

    Caller must supply measured/calibrated heights and a common timestamp clock.
    No detector confidence, convergence, collision or reachability claim is made.
    """
    # --- 조건 분기: not np.isfinite([timestamp, now, max_age_s]).all() or max_age_s <= 0를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite([timestamp, now, max_age_s]).all() or max_age_s <= 0:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise PerceptionRejected('Invalid observation clock or age limit')
    # 값 준비/갱신: now, timestamp → age. 다음 사용: if age < 0 or age > max_age_s: 에 전달됩니다.
    # 계산 순서: now 와 timestamp → 뺍니다.
    age = now - timestamp
    # --- 조건 분기: age < 0 or age > max_age_s를 만족할 때 아래 블록을 실행합니다. ---
    if age < 0 or age > max_age_s:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise PerceptionRejected('Future or stale front observation')
    # 값 준비/갱신: camera, gripper_height_m, gripper_pixel → gripper. 다음 사용: error = target[:2] - gripper[:2] 에 전달됩니다.
    gripper = camera.point_at_height(gripper_pixel, gripper_height_m)
    # 값 준비/갱신: camera, object_height_m, object_pixel → target. 다음 사용: error = target[:2] - gripper[:2] 에 전달됩니다.
    target = camera.point_at_height(object_pixel, object_height_m)
    # 값 준비/갱신: gripper, target → error. 다음 사용: return {'gripper_world': gripper.tolist(), 'object_world': target.tolist(), 'error_xy_m': error.tolist(), 'error_norm_m': float(np.linalg.norm(error)), 'time… 에 전달됩니다.
    # 계산 순서: target[:2] 와 gripper[:2] → 뺍니다.
    error = target[:2] - gripper[:2]
    # --- 결과 반환: {'gripper_world': gripper.tolist(), 'object_world': target.tolist(), 'error_xy_m': error.tolist(), 'error_norm_m': float(np.linalg.norm(error)), 'timestamp': float(timestamp), '…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'gripper_world': gripper.tolist(), 'object_world': target.tolist(),
            'error_xy_m': error.tolist(), 'error_norm_m': float(np.linalg.norm(error)),
            'timestamp': float(timestamp), 'age_s': float(age)}

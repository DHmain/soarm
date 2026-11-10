# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Measured front mount for standalone motion generation, separate from saved training scenes."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import mujoco
import numpy as np


# === 처리 단위: configure_front_camera ===
# 입력: task
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/generate_motion.py
def configure_front_camera(task):
    # +X is forward toward the cube; robot-left is +Y. Lens is under a
    # mount tilted 20 degrees, interpreted as 20 degrees from downward vertical.
    # User-approved simulation world position; yaw projects along +X.
    # Physical lens/pole offsets and optical calibration remain provisional.
    # 값 준비/갱신: np → position. 다음 사용: camera.pos[:] = position 에 전달됩니다.
    position = np.array([-.04, .12, .55])
    # 값 준비/갱신: np → heading. 다음 사용: forward = np.r_[np.sin(tilt) * heading, -np.cos(tilt)] 에 전달됩니다.
    heading = np.array([1., 0.])
    # 값 준비/갱신: np → tilt. 다음 사용: forward = np.r_[np.sin(tilt) * heading, -np.cos(tilt)] 에 전달됩니다.
    tilt = np.deg2rad(20.)
    # 값 준비/갱신: heading, np, tilt → forward. 다음 사용: right = np.cross(forward, [0.0, 0.0, 1.0]) 에 전달됩니다.
    # 계산 순서: np.sin(tilt) 와 heading → 곱합니다 (배열이면 원소별 곱).
    forward = np.r_[np.sin(tilt) * heading, -np.cos(tilt)]
    # 값 준비/갱신: forward, np → right. 다음 사용: right /= np.linalg.norm(right) 에 전달됩니다.
    right = np.cross(forward, [0., 0., 1.])
    # 값 준비/갱신: np, right → right. 다음 사용: up = np.cross(right, forward) 에 전달됩니다.
    right /= np.linalg.norm(right)
    # 값 준비/갱신: forward, np, right → up. 다음 사용: rotation = np.column_stack([right, up, -forward]) 에 전달됩니다.
    up = np.cross(right, forward)
    # 값 준비/갱신: forward, np, right, up → rotation. 다음 사용: mujoco.mju_mat2Quat(camera.quat, rotation.ravel()) 에 전달됩니다.
    rotation = np.column_stack([right, up, -forward])
    # 값 준비/갱신: task → camera. 다음 사용: camera.pos[:] = position 에 전달됩니다.
    camera = task.model.camera('front')
    # 값 준비/갱신: position → camera.pos[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    camera.pos[:] = position
    mujoco.mju_mat2Quat(camera.quat, rotation.ravel())
    mujoco.mj_forward(task.model, task.data)
    # --- 결과 반환: {'position_world_m': position.tolist(), 'forward_world': forward.tolist(), 'mount_tilt_deg': 20.0, 'optical_axis_deg_from_down': 20.0, 'robot_left': '+Y', 'forward': '+X', 'heig…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {
        'position_world_m': position.tolist(), 'forward_world': forward.tolist(),
        'mount_tilt_deg': 20., 'optical_axis_deg_from_down': 20.,
        'robot_left': '+Y', 'forward': '+X', 'height_reference': 'table z=0',
        'assumptions': ['User-approved world position (-0.04, +0.12, +0.55) m; lens/pole offsets unmeasured',
                        'Camera underneath mount: 20 degrees from downward vertical',
                        'XY projection of viewing direction parallel to +X; optical roll keeps world up',
                        'Existing 48 degree vertical FOV retained; intrinsics not measured'],
        'scope': 'Standalone teacher only; historical detector scenes unchanged',
    }

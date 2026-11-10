# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Single-pose display alignment, never a hardware command mapping."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


# === 처리 단위: digest ===
# 입력: path
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/display_alignment.py
def digest(path):
    # --- 결과 반환: hashlib.sha256(Path(path).read_bytes()).hexdigest()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# === 자료형/동작 묶음: DisplayAlignment; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class DisplayAlignment:
    # === 처리 단위: __init__ ===
    # 입력: self, data (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, data):
        # 값 준비/갱신: data → self.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data = data
        # --- 조건 분기: data.get('scope') != 'display_only_single_pose' or data.get('verified') is not False or data.get('joint_names') != JOINT_NAMES를 만족할 때 아래 블록을 실행합니다. ---
        if (data.get('scope') != 'display_only_single_pose' or data.get('verified') is not False
                or data.get('joint_names') != JOINT_NAMES):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Expected unverified single-pose display alignment')
        # 값 준비/갱신: data, float, np → self.real. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real = np.asarray(data['real_anchor'], float)
        # 값 준비/갱신: data, float, np → self.sim. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sim = np.asarray(data['sim_anchor_rad'], float)
        # --- 조건 분기: self.real.shape != (6,) or self.sim.shape != (6,) or (not np.isfinite(self.real).all()) or (not np.isfinite(self.sim).all())를 만족할 때 아래 블록을 실행합니다. ---
        if (self.real.shape != (6,) or self.sim.shape != (6,)
                or not np.isfinite(self.real).all() or not np.isfinite(self.sim).all()):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Malformed alignment anchors')

    # === 처리 단위: convert ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/display_alignment.py, src/soarm/control/reproject_floor.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/capture_real_grasp.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_grasp_reference.py, tests/test_affine_control_mapping.py, tests/test_display_alignment.py, tests/test_fit_display_mapping.py, tests/test_real_condition_scene.py
    def convert(self, real):
        # 값 준비/갱신: float, np, real → real. 다음 사용: if real.shape != (6,) or not np.isfinite(real).all(): 에 전달됩니다.
        real = np.asarray(real, float)
        # --- 조건 분기: real.shape != (6,) or not np.isfinite(real).all()를 만족할 때 아래 블록을 실행합니다. ---
        if real.shape != (6,) or not np.isfinite(real).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Expected finite six-joint feedback')
        # Unit scale and + signs are assumptions; one posture cannot identify them.
        # --- 결과 반환: self.sim + np.deg2rad(real - self.real)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: real 와 self.real → 뺍니다.
        # 계산 순서: self.sim 와 np.deg2rad(real - self.real) → 더합니다.
        return self.sim + np.deg2rad(real-self.real)

    # === 처리 단위: check_context ===
    # 입력: self, robot_id, calibration_file, motor_readback_sha256 (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/capture_real_grasp.py, tests/test_display_alignment.py, tests/test_fit_display_mapping.py
    def check_context(self, robot_id, calibration_file, motor_readback_sha256):
        # 값 준비/갱신: self → d. 다음 사용: if d['robot_id'] != robot_id or d['cached_calibration_sha256'] != digest(calibration_file): 에 전달됩니다.
        d = self.data
        # --- 조건 분기: d['robot_id'] != robot_id or d['cached_calibration_sha256'] != digest(calibration_file)를 만족할 때 아래 블록을 실행합니다. ---
        if d['robot_id'] != robot_id or d['cached_calibration_sha256'] != digest(calibration_file):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Display alignment robot ID/cached calibration changed; recapture')
        # --- 조건 분기: d['motor_readback_sha256'] != motor_readback_sha256를 만족할 때 아래 블록을 실행합니다. ---
        if d['motor_readback_sha256'] != motor_readback_sha256:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Motor calibration changed since alignment; recapture')


# === 처리 단위: calibration_digest ===
# 입력: calibration
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/display_alignment.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, tests/test_display_alignment.py
def calibration_digest(calibration):
    # --- 결과 반환: hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest()


# === 처리 단위: capture_alignment ===
# 입력: samples, profile_path, calibration_file, robot_id, port, motor_calibration
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_display_alignment.py
def capture_alignment(samples, profile_path, calibration_file, robot_id, port, motor_calibration):
    # 값 준비/갱신: float, np, samples → samples. 다음 사용: if samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or (not np.isfinite(samples).all()): 에 전달됩니다.
    samples = np.asarray(samples,float)
    # --- 조건 분기: samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or (not np.isfinite(samples).all())를 만족할 때 아래 블록을 실행합니다. ---
    if samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or not np.isfinite(samples).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Need at least five finite observed poses')
    # --- 조건 분기: np.max(np.ptp(samples, axis=0)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
    if np.max(np.ptp(samples,axis=0)) > .5:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Follower moved during capture (>0.5 degrees / gripper units); hold initial pose and retry')
    # 값 준비/갱신: Path, profile_path → profile_path. 다음 사용: profile = json.loads(profile_path.read_text()) 에 전달됩니다.
    profile_path = Path(profile_path)
    # 값 준비/갱신: json, profile_path → profile. 다음 사용: if profile['joint_names'] != JOINT_NAMES: 에 전달됩니다.
    profile = json.loads(profile_path.read_text())
    # --- 조건 분기: profile['joint_names'] != JOINT_NAMES를 만족할 때 아래 블록을 실행합니다. ---
    if profile['joint_names'] != JOINT_NAMES:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Target simulation profile joint order mismatch')
    # 값 준비/갱신: JOINT_NAMES, calibration_digest, calibration_file, datetime, digest, motor_calibration, port, profile, profile_path, robot_id, samples, str → data. 다음 사용: alignment = DisplayAlignment(data) 에 전달됩니다.
    data = {'schema_version':1,'scope':'display_only_single_pose','verified':False,
        'source':'measured_hardware_single_initial_pose','captured_at':datetime.now().isoformat(),
        'robot_id':robot_id,'port':port,'joint_names':JOINT_NAMES,
        'real_anchor':samples[-1].tolist(),'sim_anchor_rad':profile['qpos_rad'],
        'target_profile':str(profile_path),'target_profile_sha256':digest(profile_path),
        'cached_calibration_sha256':digest(calibration_file),
        'motor_readback_sha256':calibration_digest(motor_calibration),
        'motor_calibration_readback':motor_calibration,'observed_samples':samples.tolist(),
        'assumptions':['All joint directions +1, not identified from one pose',
            'Arm degree -> model rad; gripper 1 normalized unit -> 1 model degree',
            'Offsets match this initial posture only; no full-range/physical calibration proof'],
        'hardware_commands_sent':0,'calibration_modified':False}
    # 값 준비/갱신: DisplayAlignment, data → alignment. 다음 사용: data['offset_deg'] = (np.rad2deg(alignment.sim) - alignment.real).tolist() 에 전달됩니다.
    alignment = DisplayAlignment(data)
    # 값 준비/갱신: alignment, np → data['offset_deg']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: np.rad2deg(alignment.sim) 와 alignment.real → 뺍니다.
    data['offset_deg'] = (np.rad2deg(alignment.sim)-alignment.real).tolist()
    # 값 준비/갱신: alignment, float, np, samples → data['initial_alignment_error_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: alignment.convert(samples[-1]) 와 alignment.sim → 뺍니다.
    data['initial_alignment_error_rad'] = float(np.max(np.abs(alignment.convert(samples[-1])-alignment.sim)))
    # --- 결과 반환: alignment를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return alignment

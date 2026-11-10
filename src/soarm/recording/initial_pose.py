# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Explicit standalone starting-pose profiles, never hardware motor commands."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import hashlib
import json

import numpy as np

from ..pick_place import ROOT

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → JOINT_NAMES. 다음 사용: if profile['joint_names'] != JOINT_NAMES: 에 전달됩니다.
JOINT_NAMES = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']


# === 처리 단위: load_initial_pose ===
# 입력: model, mode, pan_override_deg
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/generate_motion.py, tests/test_reference_recording.py
def load_initial_pose(model, mode='real', pan_override_deg=None):
    # --- 조건 분기: mode == 'real'를 만족할 때 아래 블록을 실행합니다. ---
    if mode == 'real':
        # 값 준비/갱신: ROOT → path. 다음 사용: profile = json.loads(path.read_text()) 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/simulation_start_pose.json' → 나눕니다.
        path = ROOT/'context/simulation_start_pose.json'
        # 값 준비/갱신: json, path → profile. 다음 사용: if profile['joint_names'] != JOINT_NAMES: 에 전달됩니다.
        profile = json.loads(path.read_text())
        # --- 조건 분기: profile['joint_names'] != JOINT_NAMES를 만족할 때 아래 블록을 실행합니다. ---
        if profile['joint_names'] != JOINT_NAMES:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Initial-pose joint order mismatch')
        # 값 준비/갱신: float, np, profile → qpos. 다음 사용: qpos[0] = np.deg2rad(pan_override_deg) 에 전달됩니다.
        qpos = np.asarray(profile['qpos_rad'],dtype=float)
        # 값 준비/갱신: ROOT, hashlib, path, profile, str → metadata. 다음 사용: metadata['source_reference'] = profile['source_reference'] 에 전달됩니다.
        metadata = {'mode':'real_reference_approximation','profile':str(path.relative_to(ROOT)),
                    'profile_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'source_dataset':profile['source_dataset'],'source_episode':profile['source_episode'],
                    'source_raw':profile['source_raw'],
                    'difference_deg':profile['difference_deg'],
                    'physical_calibration_verified':False}
        # --- 조건 분기: 'source_reference' in profile를 만족할 때 아래 블록을 실행합니다. ---
        if 'source_reference' in profile:
            # 값 준비/갱신: profile → metadata['source_reference']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            metadata['source_reference'] = profile['source_reference']
            # 값 준비/갱신: profile → metadata['source_kind']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            metadata['source_kind'] = profile['source_kind']
    # --- 조건 분기: mode == 'zero'를 만족할 때 아래 블록을 실행합니다. ---
    elif mode == 'zero':
        # 값 준비/갱신: np → qpos. 다음 사용: qpos[0] = np.deg2rad(pan_override_deg) 에 전달됩니다.
        qpos = np.array([0.,0.,0.,0.,0.,.8])
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → metadata. 다음 사용: metadata['pan_override_deg'] = pan_override_deg 에 전달됩니다.
        metadata = {'mode':'legacy_zero_arm_open_gripper'}
    else:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError(f'Unknown starting pose: {mode}')
    # --- 조건 분기: pan_override_deg is not None를 만족할 때 아래 블록을 실행합니다. ---
    if pan_override_deg is not None:
        # 값 준비/갱신: np, pan_override_deg → qpos[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        qpos[0] = np.deg2rad(pan_override_deg)
        # 값 준비/갱신: pan_override_deg → metadata['pan_override_deg']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        metadata['pan_override_deg'] = pan_override_deg
    # --- 조건 분기: qpos.shape != (6,) or not np.isfinite(qpos).all()를 만족할 때 아래 블록을 실행합니다. ---
    if qpos.shape != (6,) or not np.isfinite(qpos).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Initial pose must contain six finite radian positions')
    # 값 준비/갱신: model → (lo, hi). 다음 사용: if np.any(qpos < lo) or np.any(qpos > hi): 에 전달됩니다.
    lo,hi = model.actuator_ctrlrange.T
    # --- 조건 분기: np.any(qpos < lo) or np.any(qpos > hi)를 만족할 때 아래 블록을 실행합니다. ---
    if np.any(qpos<lo) or np.any(qpos>hi):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Initial pose exceeds existing actuator limits; no silent clipping')
    # 값 준비/갱신: qpos → metadata['qpos_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    metadata['qpos_rad'] = qpos.tolist()
    # --- 결과 반환: (qpos, metadata)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return qpos,metadata

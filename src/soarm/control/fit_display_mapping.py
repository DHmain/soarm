# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Fit offline display-only affine maps from joint-labeled visual pose pairs.

No hardware driver is imported. Output is deliberately incompatible with the
verified hardware JointMapping format. Training residuals are not validation.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
import copy
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


# === 처리 단위: replace_gripper_endpoints ===
# 입력: candidate, endpoints
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_fit_display_mapping.py
def replace_gripper_endpoints(candidate, endpoints):
    """Two-point display fit only; intermediate aperture accuracy is unknown."""
    DisplayCandidate(candidate)
    # 값 준비/갱신: endpoints → meta. 다음 사용: if meta.get('finger_visualization') != 'bare_fingers_added_pads_hidden': 에 전달됩니다.
    meta=endpoints['metadata']
    # --- 조건 분기: meta.get('finger_visualization') != 'bare_fingers_added_pads_hidden'를 만족할 때 아래 블록을 실행합니다. ---
    if meta.get('finger_visualization') != 'bare_fingers_added_pads_hidden':
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Bare-finger endpoint measurements required')
    # --- 조건 분기: meta['cached_calibration_sha256'] != candidate['calibration_sha256'] or meta['motor_readback_sha256'] != candidate['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
    if (meta['cached_calibration_sha256'] != candidate['calibration_sha256']
            or meta['motor_readback_sha256'] != candidate['motor_readback_sha256']):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Endpoint calibration differs from arm candidate')
    # 값 준비/갱신: endpoints → rows. 다음 사용: if len(rows) != 2 or any((r.get('selected_joint_name') != 'gripper' or r.get('selected_joint_index') != 6 or 'gripper' not in r.get('edited_joint_names', [])… 에 전달됩니다.
    rows=endpoints['paired_joint_samples']
    # --- 조건 분기: len(rows) != 2 or any((r.get('selected_joint_name') != 'gripper' or r.get('selected_joint_index') != 6 or 'gripper' not in r.get('edited_joint_names', []) for r in rows))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r.get('selected_joint_name') != 'gripper' or r.get('selected_joint_index') != 6 or 'gripper' not in r.get('edited_joint_names', [])를 요청될 때 하나씩 생성합니다.
    if len(rows)!=2 or any(r.get('selected_joint_name')!='gripper' or r.get('selected_joint_index')!=6
                          or 'gripper' not in r.get('edited_joint_names',[]) for r in rows):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Need exactly two labeled gripper endpoints')
    # 값 준비/갱신: float, np, r, rows → real. 다음 사용: if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5 or (np.ptp(sim) < 5): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['real_pos'][5]를 계산하여 리스트에 순서대로 모읍니다.
    real=np.array([r['real_pos'][5] for r in rows],float)
    # 값 준비/갱신: np, r, rows → sim. 다음 사용: if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5 or (np.ptp(sim) < 5): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['sim_rad'][5]를 계산하여 리스트에 순서대로 모읍니다.
    sim=np.rad2deg([r['sim_rad'][5] for r in rows])
    # --- 조건 분기: not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5 or (np.ptp(sim) < 5)를 만족할 때 아래 블록을 실행합니다. ---
    if (not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real)<5
            or np.ptp(sim)<5):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Invalid endpoint span')
    # 값 준비/갱신: real, sim → scale. 다음 사용: result['joints'][5] = {'joint': 'gripper', 'count': 2, 'real_unit': 'gripper_0_100', 'sim_deg_per_real_unit': float(scale), 'offset_sim_deg': float(offset), … 에 전달됩니다.
    # 계산 순서: real[1] 와 real[0] → 뺍니다.
    # 계산 순서: sim[1] 와 sim[0] → 뺍니다.
    # 계산 순서: sim[1] - sim[0] 와 real[1] - real[0] → 나눕니다.
    scale=(sim[1]-sim[0])/(real[1]-real[0]);offset=sim[0]-scale*real[0]
    # 값 준비/갱신: candidate, copy → result. 다음 사용: result['joints'][5] = {'joint': 'gripper', 'count': 2, 'real_unit': 'gripper_0_100', 'sim_deg_per_real_unit': float(scale), 'offset_sim_deg': float(offset), … 에 전달됩니다.
    result=copy.deepcopy(candidate)
    # 값 준비/갱신: float, offset, real, scale, sim → result['joints'][5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    result['joints'][5]={'joint':'gripper','count':2,'real_unit':'gripper_0_100',
        'sim_deg_per_real_unit':float(scale),'offset_sim_deg':float(offset),
        'observed_real_range':[float(real.min()),float(real.max())],
        'fit_method':'two_bare_finger_endpoints','endpoint_sim_deg':sim.tolist(),
        'endpoint_real':real.tolist(),'independent_validation':False,
        'note':'Zero endpoint residual by construction; not intermediate gap accuracy'}
    result['limitations'].append('Gripper uses two bare-finger endpoints; independent middle-gap validation pending')
    DisplayCandidate(result)
    # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result


# === 자료형/동작 묶음: DisplayCandidate; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class DisplayCandidate:
    """Read-only conversion; intentionally has no hardware-command inverse."""
    # === 처리 단위: __init__ ===
    # 입력: self, data (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, data):
        # 값 준비/갱신: data → self.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data = data
        # --- 조건 분기: data.get('scope') != 'display_only_affine_candidate' or data.get('verified') is not False를 만족할 때 아래 블록을 실행합니다. ---
        if data.get('scope') != 'display_only_affine_candidate' or data.get('verified') is not False:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Expected unverified display-only candidate')
        # 값 준비/갱신: data → rows. 다음 사용: if [r['joint'] for r in rows] != JOINT_NAMES: 에 전달됩니다.
        rows = data['joints']
        # --- 조건 분기: [r['joint'] for r in rows] != JOINT_NAMES를 만족할 때 아래 블록을 실행합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['joint']를 계산하여 리스트에 순서대로 모읍니다.
        if [r['joint'] for r in rows] != JOINT_NAMES:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Candidate joint order mismatch')
        # 값 준비/갱신: np, r, rows → self.scale. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['sim_deg_per_real_unit']를 계산하여 리스트에 순서대로 모읍니다.
        self.scale = np.array([r['sim_deg_per_real_unit'] for r in rows])
        # 값 준비/갱신: np, r, rows → self.offset. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['offset_sim_deg']를 계산하여 리스트에 순서대로 모읍니다.
        self.offset = np.array([r['offset_sim_deg'] for r in rows])
        # 값 준비/갱신: np, r, rows → self.ranges. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['observed_real_range']를 계산하여 리스트에 순서대로 모읍니다.
        self.ranges = np.array([r['observed_real_range'] for r in rows])
        # --- 조건 분기: self.ranges.shape != (6, 2) or not np.isfinite(self.ranges).all() or (not np.isfinite(self.scale).all()) or (not np.isfinite(self.offset).all()) or np.any(abs(self.scale) < 0.01…를 만족할 때 아래 블록을 실행합니다. ---
        if (self.ranges.shape != (6,2) or not np.isfinite(self.ranges).all()
                or not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all()
                or np.any(abs(self.scale)<.01) or np.any(self.ranges[:,0]>=self.ranges[:,1])):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid candidate coefficients or ranges')

    # === 처리 단위: check_context ===
    # 입력: self, calibration_file, motor_digest (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/capture_real_grasp.py, tests/test_display_alignment.py, tests/test_fit_display_mapping.py
    def check_context(self, calibration_file, motor_digest):
        # --- 조건 분기: hashlib.sha256(Path(calibration_file).read_bytes()).hexdigest() != self.data['calibration_sha256']를 만족할 때 아래 블록을 실행합니다. ---
        if hashlib.sha256(Path(calibration_file).read_bytes()).hexdigest() != self.data['calibration_sha256']:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Candidate cached calibration mismatch')
        # --- 조건 분기: motor_digest != self.data['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
        if motor_digest != self.data['motor_readback_sha256']:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Candidate motor calibration mismatch')

    # === 처리 단위: convert ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/display_alignment.py, src/soarm/control/reproject_floor.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/capture_real_grasp.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_grasp_reference.py, tests/test_affine_control_mapping.py, tests/test_display_alignment.py, tests/test_fit_display_mapping.py, tests/test_real_condition_scene.py
    def convert(self, real):
        # 값 준비/갱신: float, np, real → real. 다음 사용: if real.shape != (6,) or not np.isfinite(real).all(): 에 전달됩니다.
        real=np.asarray(real,float)
        # --- 조건 분기: real.shape != (6,) or not np.isfinite(real).all()를 만족할 때 아래 블록을 실행합니다. ---
        if real.shape != (6,) or not np.isfinite(real).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid display feedback')
        # --- 결과 반환: np.deg2rad(self.scale * real + self.offset)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: self.scale 와 real → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.scale * real 와 self.offset → 더합니다.
        return np.deg2rad(self.scale*real+self.offset)

    # === 처리 단위: range_warning ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/reproject_floor.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/capture_real_grasp.py, src/soarm/sim_to_real/review_grasp_reference.py, tests/test_fit_display_mapping.py
    def range_warning(self, real):
        # 값 준비/갱신: float, np, real → real. 다음 사용: bad = np.flatnonzero((real < self.ranges[:, 0]) | (real > self.ranges[:, 1])) 에 전달됩니다.
        real=np.asarray(real,float)
        # 값 준비/갱신: np, real, self → bad. 다음 사용: return 'OUTSIDE CAPTURE RANGE: ' + ', '.join((JOINT_NAMES[i] for i in bad)) if len(bad) else '' 에 전달됩니다.
        bad=np.flatnonzero((real<self.ranges[:,0]) | (real>self.ranges[:,1]))
        # --- 결과 반환: 'OUTSIDE CAPTURE RANGE: ' + ', '.join((JOINT_NAMES[i] for i in bad)) if len(bad) else ''를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. bad에서 값을 꺼내 i에 대입합니다.
        #   마지막: JOINT_NAMES[i]를 요청될 때 하나씩 생성합니다.
        return 'OUTSIDE CAPTURE RANGE: '+', '.join(JOINT_NAMES[i] for i in bad) if len(bad) else ''


# === 처리 단위: fit ===
# 입력: document
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/fit_display_mapping.py, tests/test_fit_display_mapping.py
def fit(document):
    # 값 준비/갱신: document → samples. 다음 사용: rows = [s for s in samples if s.get('selected_joint_name') == name] 에 전달됩니다.
    samples = document['paired_joint_samples']
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result. 다음 사용: result.append({'joint': name, 'count': len(rows), 'real_unit': 'gripper_0_100' if index == 5 else 'deg', 'sim_deg_per_real_unit': float(scale), 'offset_sim_d… 에 전달됩니다.
    result = []
    # --- 반복 처리: enumerate(JOINT_NAMES)에서 항목을 하나씩 받아 (index, name)에 넣습니다. ---
    for index, name in enumerate(JOINT_NAMES):
        # 값 준비/갱신: name, s, samples → rows. 다음 사용: if len(rows) < 3: 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. samples에서 값을 꺼내 s에 대입합니다.
        #      s.get('selected_joint_name') == name가 참인 항목만 남깁니다.
        #   마지막: s를 계산하여 리스트에 순서대로 모읍니다.
        rows = [s for s in samples if s.get('selected_joint_name') == name]
        # --- 조건 분기: len(rows) < 3를 만족할 때 아래 블록을 실행합니다. ---
        if len(rows) < 3:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'{name}: at least three labeled samples required')
        # --- 조건 분기: any((s.get('selected_joint_index') != index + 1 or name not in s.get('edited_joint_names', []) for s in rows))를 만족할 때 아래 블록을 실행합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 s에 대입합니다.
        #   마지막: s.get('selected_joint_index') != index + 1 or name not in s.get('edited_joint_names', [])를 요청될 때 하나씩 생성합니다.
        # 계산 순서: index 와 1 → 더합니다.
        if any(s.get('selected_joint_index') != index+1 or name not in s.get('edited_joint_names', []) for s in rows):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'{name}: inconsistent joint metadata')
        # 값 준비/갱신: float, index, np, rows, s → real. 다음 사용: if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5: 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 s에 대입합니다.
        #   마지막: s['real_pos'][index]를 계산하여 리스트에 순서대로 모읍니다.
        real = np.array([s['real_pos'][index] for s in rows], float)
        # 값 준비/갱신: index, np, rows, s → sim. 다음 사용: if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5: 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 s에 대입합니다.
        #   마지막: s['sim_rad'][index]를 계산하여 리스트에 순서대로 모읍니다.
        sim = np.rad2deg([s['sim_rad'][index] for s in rows])
        # --- 조건 분기: not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'{name}: invalid or insufficient measurement span')
        # 값 준비/갱신: len, np, real, sim → (scale, offset). 다음 사용: if abs(scale) < 0.01: 에 전달됩니다.
        scale, offset = np.linalg.lstsq(np.column_stack([real, np.ones(len(real))]), sim, rcond=None)[0]
        # --- 조건 분기: abs(scale) < 0.01를 만족할 때 아래 블록을 실행합니다. ---
        if abs(scale) < .01:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'{name}: degenerate mapping')
        # 값 준비/갱신: offset, real, scale, sim → residual. 다음 사용: result.append({'joint': name, 'count': len(rows), 'real_unit': 'gripper_0_100' if index == 5 else 'deg', 'sim_deg_per_real_unit': float(scale), 'offset_sim_d… 에 전달됩니다.
        # 계산 순서: scale 와 real → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: scale * real 와 offset → 더합니다.
        # 계산 순서: sim 와 scale * real + offset → 뺍니다.
        residual = sim - (scale*real+offset)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → loo. 다음 사용: loo.append(float(sim[j] - np.dot([real[j], 1], coef))) 에 전달됩니다.
        loo = []
        # --- 반복 처리: range(len(real))에서 항목을 하나씩 받아 j에 넣습니다. ---
        for j in range(len(real)):
            # 값 준비/갱신: j, len, np, real → keep. 다음 사용: if np.ptp(real[keep]) < 5: 에 전달됩니다.
            keep = np.arange(len(real)) != j
            # --- 조건 분기: np.ptp(real[keep]) < 5를 만족할 때 아래 블록을 실행합니다. ---
            if np.ptp(real[keep]) < 5:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(f'{name}: insufficient leave-one-out span')
            # 값 준비/갱신: keep, np, real, sim, sum → coef. 다음 사용: loo.append(float(sim[j] - np.dot([real[j], 1], coef))) 에 전달됩니다.
            coef = np.linalg.lstsq(np.column_stack([real[keep], np.ones(sum(keep))]), sim[keep], rcond=None)[0]
            # 계산 순서: sim[j] 와 np.dot([real[j], 1], coef) → 뺍니다.
            loo.append(float(sim[j] - np.dot([real[j], 1], coef)))
        # 축약 반복 풀어 읽기:
        #   1. loo에서 값을 꺼내 v에 대입합니다.
        #   마지막: abs(v)를 요청될 때 하나씩 생성합니다.
        result.append({'joint':name, 'count':len(rows), 'real_unit':'gripper_0_100' if index==5 else 'deg',
                       'sim_deg_per_real_unit':float(scale), 'offset_sim_deg':float(offset),
                       'observed_real_range':[float(real.min()), float(real.max())],
                       'max_training_residual_deg':float(np.max(np.abs(residual))),
                       'leave_one_out_residual_deg':loo,
                       'max_leave_one_out_residual_deg':max(abs(v) for v in loo)})
    # --- 결과 반환: {'schema_version': 1, 'scope': 'display_only_affine_candidate', 'verified': False, 'formula': 'sim_rad = radians(scale * real + offset_sim_deg)', 'joints': result, 'calibration_…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'schema_version':1, 'scope':'display_only_affine_candidate', 'verified':False,
            'formula':'sim_rad = radians(scale * real + offset_sim_deg)',
            'joints':result, 'calibration_sha256':document['metadata']['cached_calibration_sha256'],
            'motor_readback_sha256':document['metadata']['motor_readback_sha256'],
            'limitations':['Visual alignment only; no independent physical angle reference',
                           'Leave-one-out reuses collected poses; independent validation still required',
                           'No robot commands; not an execution mapping; do not extrapolate observed ranges']}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--pairs', type=Path, required=True) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Output exists; use a new path')
    # 값 준비/갱신: args → raw. 다음 사용: report = fit(json.loads(raw)) 에 전달됩니다.
    raw = args.pairs.read_bytes()
    # 값 준비/갱신: fit, json, raw → report. 다음 사용: report.update(source=str(args.pairs), source_sha256=hashlib.sha256(raw).hexdigest()) 에 전달됩니다.
    report = fit(json.loads(raw))
    report.update(source=str(args.pairs), source_sha256=hashlib.sha256(raw).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

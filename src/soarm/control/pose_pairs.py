# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Operator-matched independent pose pairs. Read-only measurement, no motor control."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from datetime import datetime
import json
import uuid
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


# === 자료형/동작 묶음: PosePairs; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PosePairs:
    # === 처리 단위: __init__ ===
    # 입력: self, path, metadata, real_bounds (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, path, metadata, real_bounds=None):
        # 값 준비/갱신: Path, path → self.path. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.path = Path(path)
        # --- 조건 분기: self.path.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if self.path.exists():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'Pose-pair output exists; choose a new path: {path}')
        # 값 준비/갱신: metadata → self.document. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.document = {'schema_version':2,'source':'operator_visual_pose_pairs',
            'verified':False,'scene_registration_verified':False,'metadata':metadata,
            'paired_joint_samples':[],'hardware_commands_sent':0}
        # 값 준비/갱신: float, np, real_bounds → self.real_bounds. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real_bounds = None if real_bounds is None else np.asarray(real_bounds, float)
        # --- 조건 분기: self.real_bounds is not None and (self.real_bounds.shape != (6, 2) or not np.isfinite(self.real_bounds).all() or np.any(self.real_bounds[:, 0] > self.real_bounds[:, 1]))를 만족할 때 아래 블록을 실행합니다. ---
        if self.real_bounds is not None and (self.real_bounds.shape != (6, 2) or not np.isfinite(self.real_bounds).all() or np.any(self.real_bounds[:, 0] > self.real_bounds[:, 1])):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError("Expected six finite ordered real calibration ranges")
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.editing. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.editing = False
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.selected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.selected = 0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.status = 'C: freeze stationary real pose; 1..6: joint; F7/F8: virtual -/+0.5deg; ENTER: save; R: cancel'
        self._write()

    # === 처리 단위: _write ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/pose_pairs.py, src/soarm/control/teleop_mujoco.py
    def _write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # 값 준비/갱신: self → temp. 다음 사용: temp.write_text(json.dumps(self.document, indent=2) + '\n') 에 전달됩니다.
        # 계산 순서: self.path.suffix 와 '.tmp' → 더합니다.
        temp = self.path.with_suffix(self.path.suffix+'.tmp')
        # 계산 순서: json.dumps(self.document, indent=2) 와 '\n' → 더합니다.
        temp.write_text(json.dumps(self.document,indent=2)+'\n')
        temp.replace(self.path)

    # === 처리 단위: begin ===
    # 입력: self, history, simulated (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/pose_pairs.py
    def begin(self, history, simulated):
        # 값 준비/갱신: float, history, np → values. 다음 사용: if values.ndim != 2 or values.shape[1] != 6 or len(values) < 5 or (not np.isfinite(values).all()): 에 전달됩니다.
        values = np.asarray(history,float)
        # --- 조건 분기: values.ndim != 2 or values.shape[1] != 6 or len(values) < 5 or (not np.isfinite(values).all())를 만족할 때 아래 블록을 실행합니다. ---
        if values.ndim != 2 or values.shape[1] != 6 or len(values)<5 or not np.isfinite(values).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Wait for at least five real feedback samples')
        # --- 조건 분기: np.max(np.ptp(values, axis=0)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
        if np.max(np.ptp(values,axis=0))>.5:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Real arm moving; hold a stationary pose before C')
        # 값 준비/갱신: values → self.real. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real = values[-1].copy()
        # 값 준비/갱신: float, np, simulated → self.sim. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sim = np.asarray(simulated,float).copy()
        # 값 준비/갱신: self → self.start_sim. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.start_sim = self.sim.copy()
        # 값 준비/갱신: set → self.edited_joints. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.edited_joints = set()
        # 값 준비/갱신: set → self.reviewed_joints. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.reviewed_joints = set()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.edited. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.edited = False
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.editing. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.editing = True
        # 값 준비/갱신: self → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.status = ('Select 1..6, check/correct each then F9; ENTER after six reviews'
                       if self.document['metadata'].get('purpose')=='independent_validation'
                       else 'Adjust virtual arm to actual physical posture; ENTER saves visual confirmation')

    # === 처리 단위: handle ===
    # 입력: self, key, history, simulated, limits (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_pose_pairs.py
    def handle(self, key, history, simulated, limits):
        # --- 조건 분기: key == 67를 만족할 때 아래 블록을 실행합니다. ---
        if key == 67:  # C
            self.begin(history, simulated)
        # --- 조건 분기: key == 82를 만족할 때 아래 블록을 실행합니다. ---
        elif key == 82:  # R
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.editing. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.editing = False
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.status = 'Cancelled; live follower display resumed'
        # --- 조건 분기: 49 <= key <= 54를 만족할 때 아래 블록을 실행합니다. ---
        elif 49 <= key <= 54:
            # 값 준비/갱신: key → self.selected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: key 와 49 → 뺍니다.
            self.selected = key-49
        # --- 조건 분기: self.editing and key == 298 and (self.document['metadata'].get('purpose') == 'independent_validation')를 만족할 때 아래 블록을 실행합니다. ---
        elif self.editing and key==298 and self.document['metadata'].get('purpose')=='independent_validation':  # F9
            self.reviewed_joints.add(self.selected)
            # 값 준비/갱신: len, self → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.status=f'Visually reviewed {len(self.reviewed_joints)}/6 joints; ENTER after all six'
        # --- 조건 분기: self.editing and key in (296, 297)를 만족할 때 아래 블록을 실행합니다. ---
        elif self.editing and key in (296,297):  # GLFW F7 / F8; Q conflicts with viewer camera display.
            # 값 준비/갱신: self → candidate. 다음 사용: candidate[self.selected] += np.deg2rad(-0.5 if key == 296 else 0.5) 에 전달됩니다.
            candidate = self.sim.copy()
            # 값 준비/갱신: key, np → candidate[self.selected]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            candidate[self.selected] += np.deg2rad(-.5 if key==296 else .5)
            # --- 조건 분기: not np.isfinite(candidate).all()를 만족할 때 아래 블록을 실행합니다. ---
            if not np.isfinite(candidate).all():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Nonfinite virtual posture')
            # 값 준비/갱신: self → i. 다음 사용: lo, hi = limits[i] 에 전달됩니다.
            i = self.selected
            # 값 준비/갱신: i, limits → (lo, hi). 다음 사용: violation = lambda value: max(lo - value, value - hi, 0.0) 에 전달됩니다.
            lo, hi = limits[i]
            # 값 준비/갱신: hi, lo, max, value → violation. 다음 사용: if violation(candidate[i]) > 0 and violation(candidate[i]) >= violation(self.sim[i]): 에 전달됩니다.
            # 계산 순서: value 와 hi → 뺍니다.
            # 계산 순서: lo 와 value → 뺍니다.
            violation = lambda value: max(lo-value, value-hi, 0.)
            # --- 조건 분기: violation(candidate[i]) > 0 and violation(candidate[i]) >= violation(self.sim[i])를 만족할 때 아래 블록을 실행합니다. ---
            if violation(candidate[i]) > 0 and violation(candidate[i]) >= violation(self.sim[i]):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(f'{JOINT_NAMES[i]} {np.rad2deg(candidate[i]):.2f} deg outside '
                                 f'[{np.rad2deg(lo):.2f}, {np.rad2deg(hi):.2f}]; reverse F7/F8')
            # 값 준비/갱신: candidate → self.sim. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.sim = candidate
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.edited. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.edited = True
            self.edited_joints.add(self.selected)
            self.reviewed_joints.discard(self.selected)
            # 값 준비/갱신: limits, self → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.status = self.limit_status(limits) or 'Virtual adjustment applied; ENTER saves visual confirmation'
        # --- 조건 분기: self.editing and key in (257, 335)를 만족할 때 아래 블록을 실행합니다. ---
        elif self.editing and key in (257,335):  # ENTER
            # 값 준비/갱신: limits, self → violation. 다음 사용: if violation: 에 전달됩니다.
            violation = self.limit_status(limits)
            # --- 조건 분기: violation를 만족할 때 아래 블록을 실행합니다. ---
            if violation:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(violation)
            # 값 준비/갱신: self → real_violation. 다음 사용: if real_violation: 에 전달됩니다.
            real_violation = self.real_range_status(self.real)
            # --- 조건 분기: real_violation를 만족할 때 아래 블록을 실행합니다. ---
            if real_violation:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(real_violation)
            # 값 준비/갱신: self → validation. 다음 사용: if validation and len(self.reviewed_joints) != 6: 에 전달됩니다.
            validation=self.document['metadata'].get('purpose')=='independent_validation'
            # --- 조건 분기: validation and len(self.reviewed_joints) != 6를 만족할 때 아래 블록을 실행합니다. ---
            if validation and len(self.reviewed_joints)!=6:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Validation: select each joint 1..6 and press F9 after visual review (6 required)')
            # --- 조건 분기: not self.edited and (not validation)를 만족할 때 아래 블록을 실행합니다. ---
            if not self.edited and not validation:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Adjust virtual pose independently with F7/F8 before saving; automatic display is not measurement evidence')
            # --- 조건 분기: self.selected not in self.edited_joints and (not validation)를 만족할 때 아래 블록을 실행합니다. ---
            if self.selected not in self.edited_joints and not validation:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Selected measurement joint was not adjusted; select the intended joint and adjust it before saving')
            # 값 준비/갱신: float, history, np → values. 다음 사용: if len(values) < 5 or np.max(np.abs(values - self.real)) > 0.5: 에 전달됩니다.
            values = np.asarray(history,float)
            # --- 조건 분기: len(values) < 5 or np.max(np.abs(values - self.real)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: values 와 self.real → 뺍니다.
            if len(values)<5 or np.max(np.abs(values-self.real))>.5:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Actual arm moved after freeze; capture again with C')
            # 축약 반복 풀어 읽기:
            #   1. sorted(self.edited_joints)에서 값을 꺼내 i에 대입합니다.
            #   마지막: JOINT_NAMES[i]를 계산하여 리스트에 순서대로 모읍니다.
            # 축약 반복 풀어 읽기:
            #   1. sorted(self.reviewed_joints)에서 값을 꺼내 i에 대입합니다.
            #   마지막: JOINT_NAMES[i]를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: self.sim 와 self.start_sim → 뺍니다.
            # 계산 순서: self.selected 와 1 → 더합니다.
            self.document['paired_joint_samples'].append({'captured_at':datetime.now().isoformat(),
                'sample_id':str(uuid.uuid4()),
                'purpose':self.document['metadata'].get('purpose','fitting'),
                'real_pos':self.real.tolist(),'sim_rad':self.sim.tolist(),
                'selected_joint_index':self.selected+1,
                'selected_joint_name':JOINT_NAMES[self.selected],
                'edited_joint_names':[JOINT_NAMES[i] for i in sorted(self.edited_joints)],
                'visually_reviewed_joint_names':[JOINT_NAMES[i] for i in sorted(self.reviewed_joints)],
                'initial_sim_rad':self.start_sim.tolist(),
                'adjustment_rad':(self.sim-self.start_sim).tolist(),
                'reference_source':'operator_adjusted_virtual_pose_visually_confirmed',
                'measurement_precision_verified':False})
            self._write()
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.editing. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.editing = False
            # 값 준비/갱신: len, self → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.status = f'Saved {len(self.document["paired_joint_samples"])} pose pairs; move to another pose, then C'

    # === 처리 단위: real_range_status ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/pose_pairs.py
    def real_range_status(self, real):
        # --- 조건 분기: self.real_bounds is None or self.document['metadata'].get('purpose') != 'independent_validation'를 만족할 때 아래 블록을 실행합니다. ---
        if self.real_bounds is None or self.document['metadata'].get('purpose') != 'independent_validation':
            # --- 결과 반환: ''를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return ''
        # 값 준비/갱신: np, real, self → bad. 다음 사용: return 'Save blocked; outside REAL calibration range: ' + '; '.join((f'{JOINT_NAMES[i]} {real[i]:.2f} [{self.real_bounds[i, 0]:.2f}, {self.real_bounds[i, 1]:… 에 전달됩니다.
        bad = np.flatnonzero((real < self.real_bounds[:, 0]) | (real > self.real_bounds[:, 1]))
        # --- 결과 반환: 'Save blocked; outside REAL calibration range: ' + '; '.join((f'{JOINT_NAMES[i]} {real[i]:.2f} [{self.real_bounds[i, 0]:.2f}, {self.real_bounds[i, 1]:.2f}]' for i in bad)) if le…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. bad에서 값을 꺼내 i에 대입합니다.
        #   마지막: f'{JOINT_NAMES[i]} {real[i]:.2f} [{self.real_bounds[i, 0]:.2f}, {self.real_bounds[i, 1]:.2f}]'를 요청될 때 하나씩 생성합니다.
        return ('Save blocked; outside REAL calibration range: ' + '; '.join(
            f'{JOINT_NAMES[i]} {real[i]:.2f} [{self.real_bounds[i,0]:.2f}, {self.real_bounds[i,1]:.2f}]'
            for i in bad)) if len(bad) else ''

    # === 처리 단위: panel ===
    # 입력: self, live_real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_pose_pairs.py
    def panel(self, live_real=None):
        # 값 준비/갱신: self → samples. 다음 사용: count = sum((p.get('selected_joint_name') == JOINT_NAMES[self.selected] for p in samples)) 에 전달됩니다.
        samples = self.document['paired_joint_samples']
        # 값 준비/갱신: JOINT_NAMES, p, samples, self, sum → count. 다음 사용: lines = [f'Joint {self.selected + 1}: {JOINT_NAMES[self.selected]} | joint pairs {count} | total {len(samples)}', self.status] 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. samples에서 값을 꺼내 p에 대입합니다.
        #   마지막: p.get('selected_joint_name') == JOINT_NAMES[self.selected]를 요청될 때 하나씩 생성합니다.
        count = sum(p.get('selected_joint_name') == JOINT_NAMES[self.selected] for p in samples)
        # 값 준비/갱신: JOINT_NAMES, count, len, samples, self → lines. 다음 사용: return '\n'.join(lines) 에 전달됩니다.
        # 계산 순서: self.selected 와 1 → 더합니다.
        lines = [f'Joint {self.selected+1}: {JOINT_NAMES[self.selected]} | joint pairs {count} | total {len(samples)}', self.status]
        # --- 조건 분기: self.document['metadata'].get('purpose') != 'independent_validation'를 만족할 때 아래 블록을 실행합니다. ---
        if self.document['metadata'].get('purpose') != 'independent_validation':
            # --- 결과 반환: '\n'.join(lines)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return '\n'.join(lines)
        # 값 준비/갱신: live_real, self → current. 다음 사용: if current is not None: 에 전달됩니다.
        current = self.real if self.editing else live_real
        # --- 조건 분기: current is not None를 만족할 때 아래 블록을 실행합니다. ---
        if current is not None:
            # 값 준비/갱신: current, float, np → current. 다음 사용: excess = max(lo - current[i], current[i] - hi, 0.0) 에 전달됩니다.
            current = np.asarray(current, float)
            lines.append('FROZEN real values' if self.editing else 'LIVE real values')
            # --- 조건 분기: self.real_bounds is not None를 만족할 때 아래 블록을 실행합니다. ---
            if self.real_bounds is not None:
                # --- 반복 처리: enumerate(JOINT_NAMES)에서 항목을 하나씩 받아 (i, name)에 넣습니다. ---
                for i, name in enumerate(JOINT_NAMES):
                    # 값 준비/갱신: i, self → (lo, hi). 다음 사용: excess = max(lo - current[i], current[i] - hi, 0.0) 에 전달됩니다.
                    lo, hi = self.real_bounds[i]
                    # 값 준비/갱신: current, hi, i, lo, max → excess. 다음 사용: lines.append(f'{i + 1} {name}: {current[i]:.2f} [{lo:.2f}, {hi:.2f}]' + (f' OUT by {excess:.2f}' if excess else ' OK')) 에 전달됩니다.
                    # 계산 순서: current[i] 와 hi → 뺍니다.
                    # 계산 순서: lo 와 current[i] → 뺍니다.
                    excess = max(lo-current[i], current[i]-hi, 0.)
                    # 계산 순서: i 와 1 → 더합니다.
                    # 계산 순서: f'{i + 1} {name}: {current[i]:.2f} [{lo:.2f}, {hi:.2f}]' 와 f' OUT by {excess:.2f}' if excess else ' OK' → 더합니다.
                    lines.append(f'{i+1} {name}: {current[i]:.2f} [{lo:.2f}, {hi:.2f}]' + (f' OUT by {excess:.2f}' if excess else ' OK'))
            # 값 준비/갱신: current, self → violation. 다음 사용: if violation: 에 전달됩니다.
            violation = self.real_range_status(current)
            # --- 조건 분기: violation를 만족할 때 아래 블록을 실행합니다. ---
            if violation:
                lines.append(violation)
        # --- 조건 분기: samples를 만족할 때 아래 블록을 실행합니다. ---
        if samples:
            # 값 준비/갱신: np, r, samples → span. 다음 사용: lines.extend((f'{name}: {span[i]:.2f}' + (' NEED MORE' if span[i] < 5 else ' OK') for i, name in enumerate(JOINT_NAMES))) 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. samples에서 값을 꺼내 r에 대입합니다.
            #   마지막: r['real_pos']를 계산하여 리스트에 순서대로 모읍니다.
            span = np.ptp(np.asarray([r['real_pos'] for r in samples]), axis=0)
            lines.append('SAVED span (need >=5 each; arm deg / gripper units):')
            # 축약 반복 풀어 읽기:
            #   1. enumerate(JOINT_NAMES)에서 값을 꺼내 (i, name)에 대입합니다.
            #   마지막: f'{name}: {span[i]:.2f}' + (' NEED MORE' if span[i] < 5 else ' OK')를 요청될 때 하나씩 생성합니다.
            # 계산 순서: f'{name}: {span[i]:.2f}' 와 ' NEED MORE' if span[i] < 5 else ' OK' → 더합니다.
            lines.extend(f'{name}: {span[i]:.2f}' + (' NEED MORE' if span[i] < 5 else ' OK') for i, name in enumerate(JOINT_NAMES))
            # 값 준비/갱신: bool, len, np, samples, span → ready. 다음 사용: lines.append('Coverage ready; run offline validator' if ready else 'Coverage incomplete; vary deficient joints and save more poses') 에 전달됩니다.
            ready = len(samples) >= 3 and bool(np.all(span >= 5))
            lines.append('Coverage ready; run offline validator' if ready else 'Coverage incomplete; vary deficient joints and save more poses')
        else:
            lines.append('Need >=3 poses and span >=5 for all six joints')
        # --- 결과 반환: '\n'.join(lines)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return '\n'.join(lines)

    # === 처리 단위: limit_status ===
    # 입력: self, limits (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/pose_pairs.py
    def limit_status(self, limits):
        # 값 준비/갱신: limits, np, self → bad. 다음 사용: if not len(bad): 에 전달됩니다.
        bad = np.flatnonzero((self.sim < limits[:,0]) | (self.sim > limits[:,1]))
        # --- 조건 분기: not len(bad)를 만족할 때 아래 블록을 실행합니다. ---
        if not len(bad):
            # --- 결과 반환: ''를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return ''
        # 값 준비/갱신: JOINT_NAMES, bad, i, limits, np, self → details. 다음 사용: return 'Save blocked; correct virtual joint limits: ' + details 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. bad에서 값을 꺼내 i에 대입합니다.
        #   마지막: f'{i + 1}:{JOINT_NAMES[i]} {np.rad2deg(self.sim[i]):.2f} [{np.rad2deg(limits[i, 0]):.2f},{np.rad2deg(limits[i, 1]):.2f}] deg'를 요청될 때 하나씩 생성합니다.
        # 계산 순서: i 와 1 → 더합니다.
        details = '; '.join(f'{i+1}:{JOINT_NAMES[i]} {np.rad2deg(self.sim[i]):.2f} '
                            f'[{np.rad2deg(limits[i,0]):.2f},{np.rad2deg(limits[i,1]):.2f}] deg' for i in bad)
        # --- 결과 반환: 'Save blocked; correct virtual joint limits: ' + details를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return 'Save blocked; correct virtual joint limits: ' + details

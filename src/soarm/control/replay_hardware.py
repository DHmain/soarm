# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Explicitly enabled SO101 hardware playback with mapping and model guards.

Default invocation never imports the hardware driver or opens a serial port.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..pick_place import MotionRejected
from ..recording.generate_motion import SimulatorTeacher
from ..recording.initial_pose import JOINT_NAMES


# === 처리 단위: load_episode ===
# 입력: root, episode
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/recording/replay_real.py, tests/test_real_animation.py
def load_episode(root, episode):
    # 값 준비/갱신: Path, root → root. 다음 사용: validation = json.loads((root / 'validation_report.json').read_text()) 에 전달됩니다.
    root=Path(root)
    # 값 준비/갱신: json, root → validation. 다음 사용: if validation.get('passed') is not True: 에 전달됩니다.
    # 계산 순서: root 와 'validation_report.json' → 나눕니다.
    validation=json.loads((root/'validation_report.json').read_text())
    # --- 조건 분기: validation.get('passed') is not True를 만족할 때 아래 블록을 실행합니다. ---
    if validation.get('passed') is not True:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Dataset must have a passing validation report')
    # 값 준비/갱신: root → manifests. 다음 사용: manifest = next((json.loads(p.read_text()) for p in manifests if p.exists()), None) 에 전달됩니다.
    # 계산 순서: root.parent 와 'collection_manifest.json' → 나눕니다.
    # 계산 순서: root.parent 와 'pilot_manifest.json' → 나눕니다.
    manifests=[root.parent/'pilot_manifest.json',root.parent/'collection_manifest.json']
    # 값 준비/갱신: json, manifests, next, p → manifest. 다음 사용: if not manifest or manifest.get('source') != 'privileged_simulator_teacher' or 'rad' not in manifest.get('units', ''): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. manifests에서 값을 꺼내 p에 대입합니다.
    #      p.exists()가 참인 항목만 남깁니다.
    #   마지막: json.loads(p.read_text())를 요청될 때 하나씩 생성합니다.
    manifest=next((json.loads(p.read_text()) for p in manifests if p.exists()),None)
    # --- 조건 분기: not manifest or manifest.get('source') != 'privileged_simulator_teacher' or 'rad' not in manifest.get('units', '')를 만족할 때 아래 블록을 실행합니다. ---
    if not manifest or manifest.get('source')!='privileged_simulator_teacher' or 'rad' not in manifest.get('units',''):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Expected explicitly identified simulator-teacher radian data')
    # 값 준비/갱신: manifest → box. 다음 사용: if box is None or not np.allclose(np.asarray(box)[:2], [0.32, 0], atol=1e-06): 에 전달됩니다.
    box=manifest.get('box_xyz_m',manifest.get('box_xy_m'))
    # --- 조건 분기: box is None or not np.allclose(np.asarray(box)[:2], [0.32, 0], atol=1e-06)를 만족할 때 아래 블록을 실행합니다. ---
    if box is None or not np.allclose(np.asarray(box)[:2],[.32,0],atol=1e-6):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Dataset box layout differs from the registered guard model (0.32,0)')
    # 값 준비/갱신: json, root → info. 다음 사용: if info['fps'] != 30: 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info=json.loads((root/'meta/info.json').read_text())
    # --- 조건 분기: info['fps'] != 30를 만족할 때 아래 블록을 실행합니다. ---
    if info['fps']!=30:raise ValueError('Expected a validated 30Hz simulation recording')
    # --- 조건 분기: not 0 <= episode < info['total_episodes']를 만족할 때 아래 블록을 실행합니다. ---
    if not 0<=episode<info['total_episodes']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Episode index is outside dataset')
    # 값 준비/갱신: JOINT_NAMES, name → expected. 다음 사용: if info['features'][key]['names'] != expected: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. JOINT_NAMES에서 값을 꺼내 name에 대입합니다.
    #   마지막: name + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: name 와 '.pos' → 더합니다.
    expected=[name+'.pos' for name in JOINT_NAMES]
    # --- 반복 처리: ['action', 'observation.state']에서 항목을 하나씩 받아 key에 넣습니다. ---
    for key in ['action','observation.state']:
        # --- 조건 분기: info['features'][key]['names'] != expected를 만족할 때 아래 블록을 실행합니다. ---
        if info['features'][key]['names']!=expected:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Unexpected joint order')
    # 값 준비/갱신: episode, p, pq, root, sorted → tables. 다음 사용: d = pa.concat_tables(tables).sort_by('frame_index').to_pydict() 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p, columns=['action', 'observation.state', 'timestamp', 'frame_index'], filters=[('episode_index', '=', episode)])를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    tables=[pq.read_table(p,columns=['action','observation.state','timestamp','frame_index'],
                          filters=[('episode_index','=',episode)])
            for p in sorted((root/'data').glob('**/*.parquet'))]
    # 값 준비/갱신: pa, tables → d. 다음 사용: action = np.asarray(d['action'], float) 에 전달됩니다.
    d=pa.concat_tables(tables).sort_by('frame_index').to_pydict()
    # 값 준비/갱신: d, float, np → action. 다음 사용: if not np.array_equal(action, proof['action']) or not np.array_equal(state, proof['state']): 에 전달됩니다.
    action=np.asarray(d['action'],float);state=np.asarray(d['observation.state'],float)
    # 값 준비/갱신: d, float, np → timestamps. 다음 사용: if action.shape != state.shape or action.ndim != 2 or action.shape[1] != 6 or (len(action) < 2) or (not np.isfinite(action).all()) or (not np.isfinite(state)… 에 전달됩니다.
    timestamps=np.asarray(d['timestamp'],float)
    # --- 자원 범위: np.load(root / 'simulation' / f'episode_{episode:06d}.npz', allow_pickle=False)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    # 계산 순서: root 와 'simulation' → 나눕니다.
    # 계산 순서: root / 'simulation' 와 f'episode_{episode:06d}.npz' → 나눕니다.
    with np.load(root/'simulation'/f'episode_{episode:06d}.npz',allow_pickle=False) as proof:
        # 값 준비/갱신: proof → phase. 다음 사용: if action.shape != state.shape or action.ndim != 2 or action.shape[1] != 6 or (len(action) < 2) or (not np.isfinite(action).all()) or (not np.isfinite(state)… 에 전달됩니다.
        phase=proof['phase'].copy()
        # --- 조건 분기: not np.array_equal(action, proof['action']) or not np.array_equal(state, proof['state'])를 만족할 때 아래 블록을 실행합니다. ---
        if not np.array_equal(action,proof['action']) or not np.array_equal(state,proof['state']):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Parquet differs from original simulation samples')
    # --- 조건 분기: action.shape != state.shape or action.ndim != 2 or action.shape[1] != 6 or (len(action) < 2) or (not np.isfinite(action).all()) or (not np.isfinite(state).all()) or (not np.isfi…를 만족할 때 아래 블록을 실행합니다. ---
    if (action.shape!=state.shape or action.ndim!=2 or action.shape[1]!=6 or len(action)<2
            or not np.isfinite(action).all() or not np.isfinite(state).all()
            or not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps)>0)
            or not np.array_equal(d['frame_index'],np.arange(len(action))) or len(phase)!=len(action)):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Malformed episode')
    # --- 결과 반환: (state, action, timestamps, phase)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return state,action,timestamps,phase


# === 자료형/동작 묶음: JointMapping; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class JointMapping:
    # === 처리 단위: __init__ ===
    # 입력: self, data (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, data):
        # 값 준비/갱신: data → self.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data=data
        # 값 준비/갱신: data, float, np → self.sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sign=np.asarray(data['arm_sign'],float)
        # 값 준비/갱신: data, float, np → self.scale. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: [1.0] 와 5 → 곱합니다 (배열이면 원소별 곱).
        self.scale=np.asarray(data.get('arm_scale',[1.]*5),float)
        # 값 준비/갱신: data, float, np → self.offset. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.offset=np.asarray(data['arm_offset_deg'],float)
        # 값 준비/갱신: data, float, np → self.real_min. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real_min=np.asarray(data['real_min'],float)
        # 값 준비/갱신: data, float, np → self.real_max. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real_max=np.asarray(data['real_max'],float)
        # 값 준비/갱신: data, float, np → self.sim_grip. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sim_grip=np.asarray(data['gripper_sim_closed_open_rad'],float)
        # 값 준비/갱신: data, float, np → self.real_grip. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real_grip=np.asarray(data['gripper_real_closed_open'],float)
        # --- 조건 분기: self.sign.shape != (5,) or not np.isin(self.sign, [-1, 1]).all() or self.scale.shape != (5,) or (not np.isfinite(self.scale).all()) or np.any(self.scale <= 0) or (self.offset.sh…를 만족할 때 아래 블록을 실행합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. [self.offset, self.real_min, self.real_max, self.sim_grip, self.real_grip]에서 값을 꺼내 a에 대입합니다.
        #   마지막: np.isfinite(a).all()를 요청될 때 하나씩 생성합니다.
        if (self.sign.shape!=(5,) or not np.isin(self.sign,[-1,1]).all()
                or self.scale.shape!=(5,) or not np.isfinite(self.scale).all() or np.any(self.scale<=0)
                or self.offset.shape!=(5,) or self.real_min.shape!=(6,) or self.real_max.shape!=(6,)
                or self.sim_grip.shape!=(2,) or self.real_grip.shape!=(2,)
                or not all(np.isfinite(a).all() for a in [self.offset,self.real_min,self.real_max,self.sim_grip,self.real_grip])
                or np.any(self.real_min>=self.real_max) or self.sim_grip[0]>=self.sim_grip[1]
                or self.real_grip[0]==self.real_grip[1]):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Mapping parameters are missing or invalid')

    # === 처리 단위: forward ===
    # 입력: self, q (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/web_controller.py, tests/test_affine_control_mapping.py, tests/test_hardware_replay.py
    def forward(self,q):
        # 값 준비/갱신: float, np, q → q. 다음 사용: if q.shape != (6,) or not np.isfinite(q).all(): 에 전달됩니다.
        q=np.asarray(q,float)
        # --- 조건 분기: q.shape != (6,) or not np.isfinite(q).all()를 만족할 때 아래 블록을 실행합니다. ---
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Invalid simulator joint vector')
        # --- 조건 분기: q[5] > self.sim_grip[1] + 1e-07를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: self.sim_grip[1] 와 1e-07 → 더합니다.
        if q[5]>self.sim_grip[1]+1e-7:raise MotionRejected('Gripper target exceeds calibrated opening')
        # Saturation is explicit for gripper over-close force targets only.
        # 값 준비/갱신: np, q, self → fraction. 다음 사용: out = np.r_[self.sign * self.scale * np.rad2deg(q[:5]) + self.offset, self.real_grip[0] + fraction * np.diff(self.real_grip)[0]] 에 전달됩니다.
        # 계산 순서: q[5] 와 self.sim_grip[0] → 뺍니다.
        # 계산 순서: q[5] - self.sim_grip[0] 와 np.diff(self.sim_grip)[0] → 나눕니다.
        fraction=np.clip((q[5]-self.sim_grip[0])/np.diff(self.sim_grip)[0],0,1)
        # 값 준비/갱신: fraction, np, q, self → out. 다음 사용: if np.any(out < self.real_min) or np.any(out > self.real_max): 에 전달됩니다.
        # 계산 순서: fraction 와 np.diff(self.real_grip)[0] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.real_grip[0] 와 fraction * np.diff(self.real_grip)[0] → 더합니다.
        # 계산 순서: self.sign 와 self.scale → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.sign * self.scale 와 np.rad2deg(q[:5]) → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.sign * self.scale * np.rad2deg(q[:5]) 와 self.offset → 더합니다.
        out=np.r_[self.sign*self.scale*np.rad2deg(q[:5])+self.offset,
                  self.real_grip[0]+fraction*np.diff(self.real_grip)[0]]
        # --- 조건 분기: np.any(out < self.real_min) or np.any(out > self.real_max)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(out<self.real_min) or np.any(out>self.real_max):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Mapped real target exceeds calibrated limits; arm targets are never clipped')
        # --- 결과 반환: out를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return out

    # === 처리 단위: inverse ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, tests/test_affine_control_mapping.py, tests/test_hardware_replay.py
    def inverse(self,real):
        # 값 준비/갱신: float, np, real → real. 다음 사용: if real.shape != (6,) or not np.isfinite(real).all(): 에 전달됩니다.
        real=np.asarray(real,float)
        # --- 조건 분기: real.shape != (6,) or not np.isfinite(real).all()를 만족할 때 아래 블록을 실행합니다. ---
        if real.shape!=(6,) or not np.isfinite(real).all():raise MotionRejected('Invalid hardware feedback')
        # --- 조건 분기: np.any(real < self.real_min) or np.any(real > self.real_max)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(real<self.real_min) or np.any(real>self.real_max):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Hardware feedback exceeds calibrated limits')
        # 값 준비/갱신: np, real, self → fraction. 다음 사용: if not 0 <= fraction <= 1: 에 전달됩니다.
        # 계산 순서: real[5] 와 self.real_grip[0] → 뺍니다.
        # 계산 순서: real[5] - self.real_grip[0] 와 np.diff(self.real_grip)[0] → 나눕니다.
        fraction=(real[5]-self.real_grip[0])/np.diff(self.real_grip)[0]
        # --- 조건 분기: not 0 <= fraction <= 1를 만족할 때 아래 블록을 실행합니다. ---
        if not 0<=fraction<=1:raise MotionRejected('Gripper feedback outside measured aperture mapping')
        # --- 결과 반환: np.r_[np.deg2rad((real[:5] - self.offset) / (self.sign * self.scale)), self.sim_grip[0] + fraction * np.diff(self.sim_grip)[0]]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: fraction 와 np.diff(self.sim_grip)[0] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.sim_grip[0] 와 fraction * np.diff(self.sim_grip)[0] → 더합니다.
        # 계산 순서: self.sign 와 self.scale → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: real[:5] 와 self.offset → 뺍니다.
        # 계산 순서: real[:5] - self.offset 와 self.sign * self.scale → 나눕니다.
        return np.r_[np.deg2rad((real[:5]-self.offset)/(self.sign*self.scale)),
                     self.sim_grip[0]+fraction*np.diff(self.sim_grip)[0]]

    # === 처리 단위: require_verified ===
    # 입력: self, calibration, robot_id (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, tests/test_affine_control_mapping.py, tests/test_hardware_replay.py
    def require_verified(self,calibration,robot_id):
        # 값 준비/갱신: self → d. 다음 사용: if d.get('verified') is not True or d.get('robot_id') != robot_id: 에 전달됩니다.
        d=self.data
        # --- 조건 분기: d.get('verified') is not True or d.get('robot_id') != robot_id를 만족할 때 아래 블록을 실행합니다. ---
        if d.get('verified') is not True or d.get('robot_id')!=robot_id:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Hardware execution requires a verified mapping for this robot ID')
        # 값 준비/갱신: Path, calibration, hashlib → calibration_sha. 다음 사용: if calibration_sha != d.get('calibration_sha256'): 에 전달됩니다.
        calibration_sha=hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        # --- 조건 분기: calibration_sha != d.get('calibration_sha256')를 만족할 때 아래 블록을 실행합니다. ---
        if calibration_sha!=d.get('calibration_sha256'):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Mapping calibration hash does not match current calibration file')
        # --- 조건 분기: not isinstance(d.get('evidence_file'), str) or not d['evidence_file']를 만족할 때 아래 블록을 실행합니다. ---
        if not isinstance(d.get('evidence_file'),str) or not d['evidence_file']:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Measured mapping evidence_file is required')
        # 값 준비/갱신: Path, d, json → evidence. 다음 사용: if evidence.get('source') != 'measured_hardware' or evidence.get('calibration_sha256') != calibration_sha or evidence.get('scene_registration_verified') is n… 에 전달됩니다.
        evidence=json.loads(Path(d['evidence_file']).read_text())
        # --- 조건 분기: evidence.get('source') != 'measured_hardware' or evidence.get('calibration_sha256') != calibration_sha or evidence.get('scene_registration_verified') is not True를 만족할 때 아래 블록을 실행합니다. ---
        if (evidence.get('source')!='measured_hardware' or evidence.get('calibration_sha256')!=calibration_sha
                or evidence.get('scene_registration_verified') is not True):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Measured joint/scene calibration evidence is required')
        # 값 준비/갱신: evidence → samples. 다음 사용: ids = [s.get('sample_id') for s in samples] 에 전달됩니다.
        samples=evidence.get('paired_joint_samples',[])
        # --- 조건 분기: np.any(self.scale != 1.0) or d.get('mapping_type') == 'affine_v1'를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(self.scale != 1.) or d.get('mapping_type')=='affine_v1':
            # 값 준비/갱신: d → fit_ids. 다음 사용: if evidence.get('independent_validation') is not True or not fit_ids or (not all((isinstance(i, str) and i for i in ids))) or (len(set(ids)) != len(ids)) or … 에 전달됩니다.
            fit_ids=d.get('fit_sample_ids',[])
            # 값 준비/갱신: s, samples → ids. 다음 사용: if evidence.get('independent_validation') is not True or not fit_ids or (not all((isinstance(i, str) and i for i in ids))) or (len(set(ids)) != len(ids)) or … 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. samples에서 값을 꺼내 s에 대입합니다.
            #   마지막: s.get('sample_id')를 계산하여 리스트에 순서대로 모읍니다.
            ids=[s.get('sample_id') for s in samples]
            # --- 조건 분기: evidence.get('independent_validation') is not True or not fit_ids or (not all((isinstance(i, str) and i for i in ids))) or (len(set(ids)) != len(ids)) or set(fit_ids).intersecti…를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. ids에서 값을 꺼내 i에 대입합니다.
            #   마지막: isinstance(i, str) and i를 요청될 때 하나씩 생성합니다.
            if (evidence.get('independent_validation') is not True or not fit_ids
                    or not all(isinstance(i,str) and i for i in ids)
                    or len(set(ids))!=len(ids) or set(fit_ids).intersection(ids)):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Affine mapping requires independent validation samples disjoint from fitting samples')
        # --- 조건 분기: len(samples) < 3를 만족할 때 아래 블록을 실행합니다. ---
        if len(samples)<3:raise ValueError('Need at least three measured paired joint poses')
        # 값 준비/갱신: float, np, s, samples → simulated. 다음 사용: predicted = np.array([self.forward(s) for s in simulated]) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. samples에서 값을 꺼내 s에 대입합니다.
        #   마지막: s['sim_rad']를 계산하여 리스트에 순서대로 모읍니다.
        simulated=np.asarray([s['sim_rad'] for s in samples],float)
        # 값 준비/갱신: float, np, s, samples → measured. 다음 사용: if measured.shape != predicted.shape or not np.isfinite(measured).all(): 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. samples에서 값을 꺼내 s에 대입합니다.
        #   마지막: s['real_pos']를 계산하여 리스트에 순서대로 모읍니다.
        measured=np.asarray([s['real_pos'] for s in samples],float)
        # 값 준비/갱신: np, s, self, simulated → predicted. 다음 사용: if measured.shape != predicted.shape or not np.isfinite(measured).all(): 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. simulated에서 값을 꺼내 s에 대입합니다.
        #   마지막: self.forward(s)를 계산하여 리스트에 순서대로 모읍니다.
        predicted=np.array([self.forward(s) for s in simulated])
        # --- 조건 분기: measured.shape != predicted.shape or not np.isfinite(measured).all()를 만족할 때 아래 블록을 실행합니다. ---
        if measured.shape!=predicted.shape or not np.isfinite(measured).all():raise ValueError('Invalid paired measurements')
        # --- 조건 분기: np.any(np.ptp(measured, axis=0) < 5)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(np.ptp(measured,axis=0)<5):raise ValueError('Measured poses must span each joint (5 degrees / gripper units)')
        # --- 조건 분기: np.any(np.abs(predicted - measured) > np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]))를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: predicted 와 measured → 뺍니다.
        if np.any(np.abs(predicted-measured)>np.array([1.,1.,1.,1.,1.,2.])):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Mapping residual exceeds 1 degree / 2 gripper units')


# === 자료형/동작 묶음: ModelGuard; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ModelGuard:
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):
        # 값 준비/갱신: SimulatorTeacher → self.task. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task=SimulatorTeacher(start_pose='zero')
        # Object truth is unknown during real replay; do not fabricate a cube pose.
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.task.model.geom('cube').contype[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task.model.geom('cube').contype[:]=0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.task.model.geom('cube').conaffinity[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task.model.geom('cube').conaffinity[:]=0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.task.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.task.branch_sign=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.previous. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.previous=None;self.phase=None;self.xy_anchor=None
        # 값 준비/갱신: Path, __file__ → floor_path. 다음 사용: if floor_path.exists(): 에 전달됩니다.
        # 계산 순서: Path(__file__).resolve().parents[3] 와 'context/floor_plane.json' → 나눕니다.
        floor_path=Path(__file__).resolve().parents[3]/'context/floor_plane.json'
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.floor_clearance. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.floor_clearance=None
        # --- 조건 분기: floor_path.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if floor_path.exists():
            # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
            from .floor_clearance import FloorClearance
            # 값 준비/갱신: FloorClearance, floor_path, json → self.floor_clearance. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.floor_clearance=FloorClearance(json.loads(floor_path.read_text()))

    # === 처리 단위: check ===
    # 입력: self, q, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
    def check(self,q,phase):
        # 값 준비/갱신: float, np, q → q. 다음 사용: if q.shape != (6,) or not np.isfinite(q).all(): 에 전달됩니다.
        q=np.asarray(q,float);task=self.task
        # These are physical joint configurations, not MuJoCo servo targets.
        # XML ctrlrange is rounded more coarsely than the actual joint range.
        # 값 준비/갱신: JOINT_NAMES, n, np, task → (lo, hi). 다음 사용: outside = (q < lo - 1e-07) | (q > hi + 1e-07) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: task.model.joint(n).range를 계산하여 리스트에 순서대로 모읍니다.
        lo,hi=np.array([task.model.joint(n).range for n in JOINT_NAMES]).T
        # --- 조건 분기: q.shape != (6,) or not np.isfinite(q).all()를 만족할 때 아래 블록을 실행합니다. ---
        if q.shape!=(6,) or not np.isfinite(q).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Malformed measured/commanded pose')
        # 값 준비/갱신: hi, lo, q → outside. 다음 사용: if np.any(outside): 에 전달됩니다.
        # 계산 순서: hi 와 1e-07 → 더합니다.
        # 계산 순서: lo 와 1e-07 → 뺍니다.
        outside=(q<lo-1e-7)|(q>hi+1e-7)
        # --- 조건 분기: np.any(outside)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(outside):
            # 값 준비/갱신: int, np, outside → j. 다음 사용: raise MotionRejected(f'{JOINT_NAMES[j]} exceeds model limits: {q[j]:.8f} rad outside [{lo[j]:.8f}, {hi[j]:.8f}]') 에 전달됩니다.
            j=int(np.flatnonzero(outside)[0])
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected(f'{JOINT_NAMES[j]} exceeds model limits: '
                f'{q[j]:.8f} rad outside [{lo[j]:.8f}, {hi[j]:.8f}]')
        # --- 조건 분기: self.previous is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.previous is not None:
            task.guard_segment(self.previous[:5],q[:5])
            # --- 조건 분기: self.floor_clearance is not None를 만족할 때 아래 블록을 실행합니다. ---
            if self.floor_clearance is not None:
                # 값 준비/갱신: int, max, np, q, self → count. 다음 사용: for point in np.linspace(self.previous, q, count + 1): 에 전달됩니다.
                # 계산 순서: q 와 self.previous → 뺍니다.
                # 계산 순서: np.max(np.abs(q - self.previous)) 와 0.005 → 나눕니다.
                count=max(1,int(np.ceil(np.max(np.abs(q-self.previous))/.005)))
                # --- 반복 처리: np.linspace(self.previous, q, count + 1)에서 항목을 하나씩 받아 point에 넣습니다. ---
                # 계산 순서: count 와 1 → 더합니다.
                for point in np.linspace(self.previous,q,count+1):
                    self.floor_clearance.check(task.model,task.data,point)
        task.guard(q[:5]);task.data.qpos[:6]=q
        mujoco.mj_forward(task.model,task.data)
        # --- 조건 분기: self.floor_clearance is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.floor_clearance is not None:self.floor_clearance.check(task.model,task.data,q)
        task.check_contacts(task,phase)
        # 값 준비/갱신: task → xy. 다음 사용: self.xy_anchor = xy 에 전달됩니다.
        xy=task.data.site_xpos[task.site,:2].copy()
        # --- 조건 분기: phase != self.phase를 만족할 때 아래 블록을 실행합니다. ---
        if phase!=self.phase:self.xy_anchor=xy;self.phase=phase
        # --- 조건 분기: phase in {'descend', 'lift', 'lower', 'retreat'} and np.linalg.norm(xy - self.xy_anchor) > task.VERTICAL_XY_TOL를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: xy 와 self.xy_anchor → 뺍니다.
        if phase in {'descend','lift','lower','retreat'} and np.linalg.norm(xy-self.xy_anchor)>task.VERTICAL_XY_TOL:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Vertical phase exceeded 2mm XY motion')
        # 값 준비/갱신: q → self.previous. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.previous=q.copy()


# === 처리 단위: execute ===
# 입력: args, mapping, state, actions, timestamps, phases, report
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, tests/test_hardware_replay.py
def execute(args,mapping,state,actions,timestamps,phases,report):
    mapping.require_verified(args.calibration,args.robot_id)
    # --- 조건 분기: mapping.data.get('commissioning_only')를 만족할 때 아래 블록을 실행합니다. ---
    if mapping.data.get('commissioning_only'):
        # 값 준비/갱신: actions, float, np → path. 다음 사용: if path.ndim != 2 or path.shape[1] != 6 or len(path) < 2 or (not np.isfinite(path).all()) or (not np.allclose(path[:, 1:], initial[1:], atol=1e-10)) or (np.m… 에 전달됩니다.
        path=np.asarray(actions,float);initial=np.asarray(state[0],float)
        # 값 준비/갱신: float, mapping → maximum. 다음 사용: if maximum not in [0.5, 10.0]: 에 전달됩니다.
        maximum=float(mapping.data.get('commissioning_max_pan_deg',.5))
        # --- 조건 분기: maximum not in [0.5, 10.0]를 만족할 때 아래 블록을 실행합니다. ---
        if maximum not in [.5,10.]:raise ValueError('Invalid commissioning amplitude scope')
        # --- 조건 분기: path.ndim != 2 or path.shape[1] != 6 or len(path) < 2 or (not np.isfinite(path).all()) or (not np.allclose(path[:, 1:], initial[1:], atol=1e-10)) or (np.max(np.abs(path[:, 0] - …를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: path[:, 0] 와 initial[0] → 뺍니다.
        # 계산 순서: 4 와 float(np.rad2deg(np.max(np.abs(path[:, 0] - initial[0])))) → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: max(8.0, 4 * float(np.rad2deg(np.max(np.abs(path[:, 0] - initial[0]))))) 와 1e-08 → 뺍니다.
        # 계산 순서: timestamps[-1] 와 timestamps[0] → 뺍니다.
        # 계산 순서: np.deg2rad(maximum) 와 1e-10 → 더합니다.
        # 계산 순서: path[:, 0] 와 initial[0] → 뺍니다.
        if (path.ndim!=2 or path.shape[1]!=6 or len(path)<2 or not np.isfinite(path).all()
                or not np.allclose(path[:,1:],initial[1:],atol=1e-10)
                or np.max(np.abs(path[:,0]-initial[0]))>np.deg2rad(maximum)+1e-10
                or not np.allclose(path[0],initial,atol=1e-10)
                or not np.allclose(path[-1],initial,atol=1e-10)
                or float(timestamps[-1]-timestamps[0])<max(8.,4*float(np.rad2deg(np.max(np.abs(path[:,0]-initial[0])))))-1e-8 or args.speed>1.):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Commissioning pan amplitude/duration exceeds authorized scope')
        # --- 조건 분기: not getattr(args, 'registered_commissioning_scene', False)를 만족할 때 아래 블록을 실행합니다. ---
        if not getattr(args,'registered_commissioning_scene',False):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Commissioning requires bound floor and registered fixture guard')
    # --- 조건 분기: args.calibration.name != args.robot_id + '.json'를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: args.robot_id 와 '.json' → 더합니다.
    if args.calibration.name!=args.robot_id+'.json':raise ValueError('Calibration filename must match robot ID')
    # Hardware imports and serial access occur only after all offline checks.
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    # 값 준비/갱신: SO101Follower, SO101FollowerConfig, args → robot. 다음 사용: robot.bus.connect() 에 전달됩니다.
    robot=SO101Follower(SO101FollowerConfig(port=args.port,id=args.robot_id,
        calibration_dir=args.calibration.parent,use_degrees=True,cameras={},
        disable_torque_on_disconnect=False,max_relative_target=None))
    # 값 준비/갱신: ModelGuard, args, getattr → guard_factory. 다음 사용: actual_guard = guard_factory() 에 전달됩니다.
    guard_factory=getattr(args,'guard_factory',ModelGuard)
    # 값 준비/갱신: guard_factory → actual_guard. 다음 사용: actual_guard.check(first, str(phases[0])) 에 전달됩니다.
    actual_guard=guard_factory();command_guard=guard_factory()
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        robot.bus.connect()  # handshake/read only: deliberately avoid auto-calibration/configure
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['hardware_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['hardware_connected']=True
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['hardware_was_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['hardware_was_connected']=True
        # --- 조건 분기: not robot.is_calibrated를 만족할 때 아래 블록을 실행합니다. ---
        if not robot.is_calibrated:raise MotionRejected('Motor calibration does not match cached calibration')
        # --- 조건 분기: mapping.data.get('motor_readback_sha256')를 만족할 때 아래 블록을 실행합니다. ---
        if mapping.data.get('motor_readback_sha256'):
            # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
            from dataclasses import asdict
            from .display_alignment import calibration_digest
            # 값 준비/갱신: asdict, c, calibration_digest, n, robot → digest. 다음 사용: if digest != mapping.data['motor_readback_sha256']: 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. robot.bus.read_calibration().items()에서 값을 꺼내 (n, c)에 대입합니다.
            #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
            digest=calibration_digest({n:asdict(c) for n,c in robot.bus.read_calibration().items()})
            # --- 조건 분기: digest != mapping.data['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
            if digest!=mapping.data['motor_readback_sha256']:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Motor calibration changed since control mapping validation')
        # 값 준비/갱신: robot → modes. 다음 사용: if any((int(v) != 0 for v in modes.values())): 에 전달됩니다.
        modes=robot.bus.sync_read('Operating_Mode',normalize=False)
        # --- 조건 분기: any((int(v) != 0 for v in modes.values()))를 만족할 때 아래 블록을 실행합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. modes.values()에서 값을 꺼내 v에 대입합니다.
        #   마지막: int(v) != 0를 요청될 때 하나씩 생성합니다.
        if any(int(v)!=0 for v in modes.values()):raise MotionRejected('Motors must already be in position mode')
        # === 처리 단위: observe ===
        # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/vision_expert.py
        def observe():
            # 값 준비/갱신: time → began. 다음 사용: if time.monotonic() - began > 0.1: 에 전달됩니다.
            began=time.monotonic()
            # 값 준비/갱신: robot → obs. 다음 사용: return np.array([float(obs[n + '.pos']) for n in JOINT_NAMES]) 에 전달됩니다.
            obs=robot.get_observation()
            # --- 조건 분기: time.monotonic() - began > 0.1를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: time.monotonic() 와 began → 뺍니다.
            if time.monotonic()-began>.1:raise MotionRejected('Hardware feedback older than 100ms')
            # --- 결과 반환: np.array([float(obs[n + '.pos']) for n in JOINT_NAMES])를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
            #   마지막: float(obs[n + '.pos'])를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: n 와 '.pos' → 더합니다.
            return np.array([float(obs[n+'.pos']) for n in JOINT_NAMES])
        # 값 준비/갱신: observe → first_real. 다음 사용: robot.send_action(dict(zip([n + '.pos' for n in JOINT_NAMES], first_real.tolist()))) 에 전달됩니다.
        first_real=observe();first=mapping.inverse(first_real)
        # --- 반복 처리: range(2)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(2):
            time.sleep(.05)
            # 값 준비/갱신: observe → next_real. 다음 사용: first_real = next_real 에 전달됩니다.
            next_real=observe();next_pose=mapping.inverse(next_real)
            # --- 조건 분기: np.max(np.abs(next_pose[:5] - first[:5])) > 0.005를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: next_pose[:5] 와 first[:5] → 뺍니다.
            if np.max(np.abs(next_pose[:5]-first[:5]))>.005:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Arm is moving before replay; no torque/goal commands sent')
            # 값 준비/갱신: next_real → first_real. 다음 사용: robot.send_action(dict(zip([n + '.pos' for n in JOINT_NAMES], first_real.tolist()))) 에 전달됩니다.
            first_real=next_real;first=next_pose
        actual_guard.check(first,str(phases[0]));command_guard.check(first,str(phases[0]))
        # --- 조건 분기: np.max(np.abs(first - state[0])) > args.start_tolerance_rad를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: first 와 state[0] → 뺍니다.
        if np.max(np.abs(first-state[0]))>args.start_tolerance_rad:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Current arm is not aligned with episode initial observation; automatic start jump refused')
        # Set current position as goal before torque enable; no posture jump.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
        # 계산 순서: n 와 '.pos' → 더합니다.
        robot.send_action(dict(zip([n+'.pos' for n in JOINT_NAMES],first_real.tolist())))
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['commands_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['commands_sent']+=1
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['initial_hold_command_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['initial_hold_command_sent']=True
        robot.bus.enable_torque()
        # 값 준비/갱신: time → start. 다음 사용: elapsed = tick - start 에 전달됩니다.
        start=time.monotonic();last_command=first.copy();last_tick=start
        # 값 준비/갱신: args, float, timestamps → duration. 다음 사용: if elapsed > duration + 1 / 30: 에 전달됩니다.
        # 계산 순서: timestamps[-1] 와 timestamps[0] → 뺍니다.
        # 계산 순서: float(timestamps[-1] - timestamps[0]) 와 args.speed → 나눕니다.
        duration=float(timestamps[-1]-timestamps[0])/args.speed
        # --- 반복 조건: True가 참인 동안 실행합니다. ---
        while True:
            # 값 준비/갱신: time → tick. 다음 사용: if tick - last_tick > 0.15: 에 전달됩니다.
            tick=time.monotonic();elapsed=tick-start
            # --- 조건 분기: elapsed > duration + 1 / 30를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: 1 와 30 → 나눕니다.
            # 계산 순서: duration 와 1 / 30 → 더합니다.
            if elapsed>duration+1/30:break
            # --- 조건 분기: tick - last_tick > 0.15를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: tick 와 last_tick → 뺍니다.
            if tick-last_tick>.15:raise MotionRejected('Replay scheduling gap exceeded 150ms')
            # 값 준비/갱신: args, elapsed, min, timestamps → source_time. 다음 사용: index = int(np.clip(np.searchsorted(timestamps, source_time, side='right') - 1, 0, len(actions) - 1)) 에 전달됩니다.
            # 계산 순서: elapsed 와 args.speed → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: timestamps[0] 와 elapsed * args.speed → 더합니다.
            source_time=min(timestamps[-1],timestamps[0]+elapsed*args.speed)
            # 값 준비/갱신: actions, int, len, np, source_time, timestamps → index. 다음 사용: phase = str(phases[index]) 에 전달됩니다.
            # 계산 순서: len(actions) 와 1 → 뺍니다.
            # 계산 순서: np.searchsorted(timestamps, source_time, side='right') 와 1 → 뺍니다.
            index=int(np.clip(np.searchsorted(timestamps,source_time,side='right')-1,0,len(actions)-1))
            # 값 준비/갱신: index, phases, str → phase. 다음 사용: actual_guard.check(observed, phase) 에 전달됩니다.
            phase=str(phases[index]);observed=mapping.inverse(observe())
            # --- 조건 분기: 'feedback_samples' in report를 만족할 때 아래 블록을 실행합니다. ---
            if 'feedback_samples' in report:
                report['feedback_samples'].append({'elapsed_s':elapsed,'sim_rad':observed.tolist()})
            actual_guard.check(observed,phase)
            # --- 조건 분기: np.max(np.abs(observed[:5] - last_command[:5])) > args.tracking_tolerance_rad를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: observed[:5] 와 last_command[:5] → 뺍니다.
            if np.max(np.abs(observed[:5]-last_command[:5]))>args.tracking_tolerance_rad:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Measured arm tracking error exceeded tolerance')
            # 값 준비/갱신: actions, j, np, range, source_time, timestamps → goal. 다음 사용: if np.max(np.abs(goal - last_command)) > 0.5 * dt + 0.002: 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. range(6)에서 값을 꺼내 j에 대입합니다.
            #   마지막: np.interp(source_time, timestamps, actions[:, j])를 계산하여 리스트에 순서대로 모읍니다.
            goal=np.array([np.interp(source_time,timestamps,actions[:,j]) for j in range(6)])
            # 값 준비/갱신: last_tick, max, tick → dt. 다음 사용: if np.max(np.abs(goal - last_command)) > 0.5 * dt + 0.002: 에 전달됩니다.
            # 계산 순서: 1 와 30 → 나눕니다.
            # 계산 순서: tick 와 last_tick → 뺍니다.
            dt=max(tick-last_tick,1/30)
            # --- 조건 분기: np.max(np.abs(goal - last_command)) > 0.5 * dt + 0.002를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: 0.5 와 dt → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: 0.5 * dt 와 0.002 → 더합니다.
            # 계산 순서: goal 와 last_command → 뺍니다.
            if np.max(np.abs(goal-last_command))>.5*dt+.002:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Command rate exceeds 0.5 rad/s; no target clipping')
            actual_guard.task.guard_segment(observed[:5],goal[:5])
            command_guard.check(goal,phase)
            # 값 준비/갱신: goal, mapping → target. 다음 사용: robot.send_action(dict(zip([n + '.pos' for n in JOINT_NAMES], target.tolist()))) 에 전달됩니다.
            target=mapping.forward(goal)
            # --- 조건 분기: time.monotonic() - tick > 0.1를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: time.monotonic() 와 tick → 뺍니다.
            if time.monotonic()-tick>.1:raise MotionRejected('Control computation/feedback deadline exceeded')
            # 축약 반복 풀어 읽기:
            #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
            #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: n 와 '.pos' → 더합니다.
            robot.send_action(dict(zip([n+'.pos' for n in JOINT_NAMES],target.tolist())))
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['commands_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['commands_sent']+=1;last_command=goal.copy();last_tick=tick
            # 계산 순서: time.monotonic() 와 tick → 뺍니다.
            # 계산 순서: 1 와 30 → 나눕니다.
            # 계산 순서: 1 / 30 와 time.monotonic() - tick → 뺍니다.
            time.sleep(max(0,1/30-(time.monotonic()-tick)))
        # --- 조건 분기: 'feedback_samples' in report를 만족할 때 아래 블록을 실행합니다. ---
        if 'feedback_samples' in report:
            # 값 준비/갱신: mapping, observe → final. 다음 사용: report['final_measured_sim_rad'] = final.tolist() 에 전달됩니다.
            final=mapping.inverse(observe());actual_guard.check(final,str(phases[-1]))
            # 값 준비/갱신: final → report['final_measured_sim_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['final_measured_sim_rad']=final.tolist()
            # 값 준비/갱신: final, last_command, np → report['final_target_error_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: final 와 last_command → 뺍니다.
            report['final_target_error_rad']=np.abs(final-last_command).tolist()
            # --- 조건 분기: np.max(np.abs(final - last_command)) > args.tracking_tolerance_rad를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: final 와 last_command → 뺍니다.
            if np.max(np.abs(final-last_command))>args.tracking_tolerance_rad:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Final measured tracking error exceeded tolerance')
    finally:
        # Keep the last goal; torque-off could drop a gravity-loaded arm.
        # A physical stop/power control is still required at the workbench.
        # --- 조건 분기: robot.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
        if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['hardware_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['hardware_connected']=False
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['torque_policy_on_exit']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['torque_policy_on_exit']='last goal retained; torque not disabled automatically'


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--dataset', type=Path, default=Path('data/episodes/so101_floor_pilot50_20261104/dataset')) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/episodes/so101_floor_pilot50_20261104/dataset'))
    parser.add_argument('--episode',type=int,default=0)
    parser.add_argument('--trajectory',choices=['state','action'],default='state',
                        help='Use actual simulated joint motion (default), or original actuator targets')
    parser.add_argument('--mapping',type=Path)
    parser.add_argument('--port',default='/dev/ttyACM1')
    parser.add_argument('--robot-id',default='my_follower_arm')
    # 계산 순서: Path.home() 와 '.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json' → 나눕니다.
    parser.add_argument('--calibration',type=Path,default=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json')
    parser.add_argument('--speed',type=float,default=.25)
    parser.add_argument('--max-frames',type=int,default=150,help='0 selects full episode; default first 150 frames')
    parser.add_argument('--start-tolerance-rad',type=float,default=.05)
    parser.add_argument('--tracking-tolerance-rad',type=float,default=.08)
    parser.add_argument('--execute',action='store_true',help='Enable hardware only after verified mapping and full preflight')
    # 계산 순서: Path('artifacts/control') 와 f'sim_to_real_{datetime.now():%Y%m%d_%H%M%S}.json' → 나눕니다.
    parser.add_argument('--report',type=Path,default=Path('artifacts/control')/f'sim_to_real_{datetime.now():%Y%m%d_%H%M%S}.json')
    # 값 준비/갱신: parser → args. 다음 사용: if not 0 < args.speed <= 1 or args.max_frames < 0 or (not 0 < args.start_tolerance_rad <= 0.05) or (not 0 < args.tracking_tolerance_rad <= 0.08): 에 전달됩니다.
    args=parser.parse_args()
    # --- 조건 분기: not 0 < args.speed <= 1 or args.max_frames < 0 or (not 0 < args.start_tolerance_rad <= 0.05) or (not 0 < args.tracking_tolerance_rad <= 0.08)를 만족할 때 아래 블록을 실행합니다. ---
    if (not 0<args.speed<=1 or args.max_frames<0 or not 0<args.start_tolerance_rad<=.05
            or not 0<args.tracking_tolerance_rad<=.08):parser.error('Invalid speed/frame count/tolerances')
    # 값 준비/갱신: args, str → report. 다음 사용: report.update(preflight_frame=index, preflight_phase=str(phase), preflight_channel='observation.state') 에 전달됩니다.
    report={'mode':'execute' if args.execute else 'dry_run','dataset':str(args.dataset),'episode':args.episode,
            'trajectory':args.trajectory,'hardware_connected':False,'hardware_was_connected':False,
            'commands_sent':0,'speed':args.speed,'completed':False}
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 값 준비/갱신: args, load_episode → (state, actions, timestamps, phases). 다음 사용: actions = state.copy() 에 전달됩니다.
        state,actions,timestamps,phases=load_episode(args.dataset,args.episode)
        # --- 조건 분기: args.trajectory == 'state'를 만족할 때 아래 블록을 실행합니다. ---
        if args.trajectory=='state':actions=state.copy()
        # --- 조건 분기: args.max_frames를 만족할 때 아래 블록을 실행합니다. ---
        if args.max_frames:state,actions,timestamps,phases=(a[:args.max_frames] for a in [state,actions,timestamps,phases])
        # 값 준비/갱신: JointMapping, args, json → mapping. 다음 사용: if mapping is not None: 에 전달됩니다.
        mapping=JointMapping(json.loads(args.mapping.read_text())) if args.mapping else None
        # 값 준비/갱신: ModelGuard → measured_guard. 다음 사용: measured_guard.check(observed, str(phase)) 에 전달됩니다.
        measured_guard=ModelGuard();command_guard=ModelGuard()
        # --- 반복 처리: enumerate(zip(state, actions, phases))에서 항목을 하나씩 받아 (index, (observed, goal, phase))에 넣습니다. ---
        for index,(observed,goal,phase) in enumerate(zip(state,actions,phases)):
            report.update(preflight_frame=index,preflight_phase=str(phase),preflight_channel='observation.state')
            measured_guard.check(observed,str(phase))
            # 값 준비/갱신: args → report['preflight_channel']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['preflight_channel']='state_target' if args.trajectory=='state' else 'action'
            command_guard.check(goal,str(phase))
            # --- 조건 분기: mapping is not None를 만족할 때 아래 블록을 실행합니다. ---
            if mapping is not None:mapping.forward(goal)
        # 계산 순서: timestamps[-1] 와 timestamps[0] → 뺍니다.
        report.update(preflight_passed=True,frames=len(actions),source_duration_s=float(timestamps[-1]-timestamps[0]),
                      mapping_loaded=mapping is not None,model_min_sigma=measured_guard.task.min_sigma,
                      model_max_condition=measured_guard.task.max_condition)
        # --- 조건 분기: args.execute를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute:
            # --- 조건 분기: mapping is None를 만족할 때 아래 블록을 실행합니다. ---
            if mapping is None:raise ValueError('--execute requires a measured mapping file')
            execute(args,mapping,state,actions,timestamps,phases,report)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['completed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['completed']=True
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as error:
        # 값 준비/갱신: error, type → report['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['error']=f'{type(error).__name__}: {error}'
    except KeyboardInterrupt:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['error']='Interrupted: no further targets sent; last goal/torque retained'
    finally:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    # --- 조건 분기: not report['completed']를 만족할 때 아래 블록을 실행합니다. ---
    if not report['completed']:raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

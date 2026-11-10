# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Captured tabletop plane and bare-finger clearance rejection, in base frame."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import numpy as np
import hashlib
import json
from pathlib import Path
from .floor_probe import bare_finger_surface_points
from ..pick_place import MotionRejected


# === 처리 단위: fit_floor_plane ===
# 입력: document, padding_m
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/reproject_floor.py, tests/test_floor_clearance.py
def fit_floor_plane(document, padding_m=0.):
    # 값 준비/갱신: document → rows. 다음 사용: if document['metadata'].get('frame') != 'robot_base' or len(rows) < 3: 에 전달됩니다.
    rows=document['samples']
    # --- 조건 분기: document['metadata'].get('frame') != 'robot_base' or len(rows) < 3를 만족할 때 아래 블록을 실행합니다. ---
    if document['metadata'].get('frame')!='robot_base' or len(rows)<3:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Need three or more robot-base floor contacts')
    # --- 조건 분기: any((r.get('diagnostic_warning') for r in rows))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r.get('diagnostic_warning')를 요청될 때 하나씩 생성합니다.
    if any(r.get('diagnostic_warning') for r in rows):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Floor contacts contain mapping/model warnings')
    # 값 준비/갱신: float, np, r, rows → points. 다음 사용: if points.shape != (len(rows), 3) or not np.isfinite(points).all(): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['point_base_m']를 계산하여 리스트에 순서대로 모읍니다.
    points=np.array([r['point_base_m'] for r in rows],float)
    # --- 조건 분기: points.shape != (len(rows), 3) or not np.isfinite(points).all()를 만족할 때 아래 블록을 실행합니다. ---
    if points.shape!=(len(rows),3) or not np.isfinite(points).all():raise ValueError('Invalid floor points')
    # 값 준비/갱신: points → center. 다음 사용: _, singular, v = np.linalg.svd(points - center, full_matrices=False) 에 전달됩니다.
    center=points.mean(0)
    # 값 준비/갱신: center, np, points → (_, singular, v). 다음 사용: if singular[1] < 0.01: 에 전달됩니다.
    # 계산 순서: points 와 center → 뺍니다.
    _,singular,v=np.linalg.svd(points-center,full_matrices=False)
    # --- 조건 분기: singular[1] < 0.01를 만족할 때 아래 블록을 실행합니다. ---
    if singular[1]<.01:raise ValueError('Floor contacts collinear or poorly spread')
    # 값 준비/갱신: v → normal. 다음 사용: if normal[2] < 0: 에 전달됩니다.
    normal=v[-1]
    # --- 조건 분기: normal[2] < 0를 만족할 때 아래 블록을 실행합니다. ---
    if normal[2]<0:normal=-normal
    # --- 조건 분기: normal[2] < np.cos(np.deg2rad(15))를 만족할 때 아래 블록을 실행합니다. ---
    if normal[2]<np.cos(np.deg2rad(15)):raise ValueError('Floor tilt exceeds 15 degrees; recheck capture')
    # 값 준비/갱신: center, float, normal → offset. 다음 사용: return {'schema_version': 1, 'frame': 'robot_base', 'source': 'operator_contact_model_coordinates', 'normal': normal.tolist(), 'offset_m': offset, 'padding_m… 에 전달됩니다.
    # 계산 순서: normal 와 center → 행렬 곱을 계산합니다.
    offset=-float(normal@center);residual=points@normal+offset
    # --- 조건 분기: np.max(np.abs(residual)) > 0.002를 만족할 때 아래 블록을 실행합니다. ---
    if np.max(np.abs(residual))>.002:raise ValueError('Floor fit residual exceeds 2mm')
    # --- 조건 분기: not np.isfinite(padding_m) or padding_m < 0를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(padding_m) or padding_m<0:raise ValueError('Floor padding must be nonnegative')
    # --- 결과 반환: {'schema_version': 1, 'frame': 'robot_base', 'source': 'operator_contact_model_coordinates', 'normal': normal.tolist(), 'offset_m': offset, 'padding_m': padding_m, 'equation': '…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'schema_version':1,'frame':'robot_base','source':'operator_contact_model_coordinates',
            'normal':normal.tolist(),'offset_m':offset,'padding_m':padding_m,
            'equation':'normal dot point_base_m + offset_m = 0; positive above floor',
            'max_residual_m':float(np.max(np.abs(residual))),
            'tilt_deg':float(np.rad2deg(np.arccos(normal[2]))),'contacts':len(rows),
            'calibration_sha256':document['metadata']['calibration_sha256'],
            'motor_readback_sha256':document['metadata']['motor_readback_sha256'],
            'verified_physical_plane':False,'scope':'Bare-finger surfaces; other robot/environment checks remain required',
            'limitations':['Tight fit does not separate mapping bias from actual floor tilt',
                           'Finite mesh/path sampling; not continuous-path or hardware certification']}


# === 자료형/동작 묶음: FloorClearance; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FloorClearance:
    # === 처리 단위: __init__ ===
    # 입력: self, data (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,data):
        # 값 준비/갱신: data → self.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data=data;self.normal=np.asarray(data['normal'],float)
        # 값 준비/갱신: data, float → self.offset. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.offset=float(data['offset_m']);self.padding=float(data['padding_m'])
        # --- 조건 분기: data.get('frame') != 'robot_base' or self.normal.shape != (3,) or (not np.isfinite(self.normal).all()) or (not np.isclose(np.linalg.norm(self.normal), 1)) or (self.normal[2] <= …를 만족할 때 아래 블록을 실행합니다. ---
        if (data.get('frame')!='robot_base' or self.normal.shape!=(3,)
                or not np.isfinite(self.normal).all() or not np.isclose(np.linalg.norm(self.normal),1)
                or self.normal[2]<=0 or not np.isfinite([self.offset,self.padding]).all() or self.padding<0):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid captured plane/clearance')

    # === 처리 단위: check_candidate ===
    # 입력: self, path (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py
    def check_candidate(self,path):
        # 값 준비/갱신: Path, path → raw. 다음 사용: if self.data.get('candidate_sha256') != hashlib.sha256(raw).hexdigest(): 에 전달됩니다.
        raw=Path(path).read_bytes();candidate=json.loads(raw)
        # --- 조건 분기: self.data.get('candidate_sha256') != hashlib.sha256(raw).hexdigest()를 만족할 때 아래 블록을 실행합니다. ---
        if self.data.get('candidate_sha256')!=hashlib.sha256(raw).hexdigest():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Floor plane is not bound to this mapping candidate')
        # --- 반복 처리: ['calibration_sha256', 'motor_readback_sha256']에서 항목을 하나씩 받아 key에 넣습니다. ---
        for key in ['calibration_sha256','motor_readback_sha256']:
            # --- 조건 분기: self.data.get(key) != candidate.get(key)를 만족할 때 아래 블록을 실행합니다. ---
            if self.data.get(key)!=candidate.get(key):raise ValueError('Floor/candidate calibration mismatch')

    # === 처리 단위: check ===
    # 입력: self, model, data, q (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_floor_clearance.py, tests/test_hardware_replay.py
    def check(self,model,data,q):
        # 값 준비/갱신: bare_finger_surface_points, data, model, q → (points, _). 다음 사용: distance = float(np.min(points @ self.normal + self.offset)) 에 전달됩니다.
        points,_=bare_finger_surface_points(model,data,q)
        # 값 준비/갱신: float, np, points, self → distance. 다음 사용: if distance < self.padding - 1e-09: 에 전달됩니다.
        # 계산 순서: points 와 self.normal → 행렬 곱을 계산합니다.
        # 계산 순서: points @ self.normal 와 self.offset → 더합니다.
        distance=float(np.min(points@self.normal+self.offset))
        # --- 조건 분기: distance < self.padding - 1e-09를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: self.padding 와 1e-09 → 뺍니다.
        if distance<self.padding-1e-9:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            # 계산 순서: self.padding 와 1000 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: distance 와 1000 → 곱합니다 (배열이면 원소별 곱).
            raise MotionRejected(f'Floor clearance {distance*1000:.3f}mm below required {self.padding*1000:.1f}mm')
        # --- 결과 반환: distance를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return distance

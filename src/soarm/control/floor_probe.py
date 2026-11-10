# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Operator-confirmed contact samples; model-based coordinates, not a force sensor."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from datetime import datetime
import json
from pathlib import Path

import mujoco
import numpy as np


# === 처리 단위: bare_finger_surface_points ===
# 입력: model, data, q
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/floor_clearance.py, src/soarm/control/floor_probe.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py
def bare_finger_surface_points(model, data, q):
    # 값 준비/갱신: float, np, q → q. 다음 사용: if q.shape != (6,) or not np.isfinite(q).all(): 에 전달됩니다.
    q=np.asarray(q,float)
    # --- 조건 분기: q.shape != (6,) or not np.isfinite(q).all()를 만족할 때 아래 블록을 실행합니다. ---
    if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Invalid model posture')
    # 값 준비/갱신: q → data.qpos[:6]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    data.qpos[:6]=q
    mujoco.mj_forward(model,data)
    # 값 준비/갱신: model, n → bodies. 다음 사용: if model.geom_bodyid[i] not in bodies or model.geom(i).name in {'fixed_pad', 'moving_pad'}: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. ['gripper', 'moving_jaw_so101_v1']에서 값을 꺼내 n에 대입합니다.
    #   마지막: model.body(n).id를 계산하여 집합에 중복 없이 모읍니다.
    bodies={model.body(n).id for n in ['gripper','moving_jaw_so101_v1']}
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → points. 다음 사용: points.append(world) 에 전달됩니다.
    points=[];geom_ids=[]
    # --- 반복 처리: range(model.ngeom)에서 항목을 하나씩 받아 i에 넣습니다. ---
    for i in range(model.ngeom):
        # --- 조건 분기: model.geom_bodyid[i] not in bodies or model.geom(i).name in {'fixed_pad', 'moving_pad'}를 만족할 때 아래 블록을 실행합니다. ---
        if model.geom_bodyid[i] not in bodies or model.geom(i).name in {'fixed_pad','moving_pad'}:
            continue
        # 값 준비/갱신: i, model → kind. 다음 사용: if kind == mujoco.mjtGeom.mjGEOM_MESH: 에 전달됩니다.
        kind=model.geom_type[i]
        # --- 조건 분기: kind == mujoco.mjtGeom.mjGEOM_MESH를 만족할 때 아래 블록을 실행합니다. ---
        if kind==mujoco.mjtGeom.mjGEOM_MESH:
            # 값 준비/갱신: i, model → mesh. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            mesh=model.geom_dataid[i];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
            # 값 준비/갱신: count, model, start → local. 다음 사용: world = local @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i] 에 전달됩니다.
            # 계산 순서: start 와 count → 더합니다.
            local=model.mesh_vert[start:start+count]
        # --- 조건 분기: kind == mujoco.mjtGeom.mjGEOM_BOX를 만족할 때 아래 블록을 실행합니다. ---
        elif kind==mujoco.mjtGeom.mjGEOM_BOX:
            # 값 준비/갱신: i, model, np, x, y, z → local. 다음 사용: world = local @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i] 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. [-1, 1]에서 값을 꺼내 x에 대입합니다.
            #   2. [-1, 1]에서 값을 꺼내 y에 대입합니다.
            #   3. [-1, 1]에서 값을 꺼내 z에 대입합니다.
            #   마지막: [x, y, z]를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]) 와 model.geom_size[i] → 곱합니다 (배열이면 원소별 곱).
            local=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*model.geom_size[i]
        else:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'Unsupported finger geometry type {kind}; cannot infer surface minimum')
        # 값 준비/갱신: data, i, local → world. 다음 사용: points.append(world) 에 전달됩니다.
        # 계산 순서: local 와 data.geom_xmat[i].reshape(3, 3).T → 행렬 곱을 계산합니다.
        # 계산 순서: local @ data.geom_xmat[i].reshape(3, 3).T 와 data.geom_xpos[i] → 더합니다.
        world=local@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]
        points.append(world);geom_ids.extend([i]*len(world))
    # --- 조건 분기: not points를 만족할 때 아래 블록을 실행합니다. ---
    if not points:raise ValueError('No bare finger geometry')
    # --- 결과 반환: (np.concatenate(points), np.array(geom_ids))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return np.concatenate(points),np.array(geom_ids)


# === 처리 단위: lowest_bare_finger_point ===
# 입력: model, data, q
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/floor_probe.py, src/soarm/control/reproject_floor.py, tests/test_floor_probe.py
def lowest_bare_finger_point(model, data, q):
    # 값 준비/갱신: bare_finger_surface_points, data, model, q → (points, ids). 다음 사용: j = np.argmin(points[:, 2]) 에 전달됩니다.
    points,ids=bare_finger_surface_points(model,data,q)
    # 값 준비/갱신: np, points → j. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    j=np.argmin(points[:,2]);point=points[j];geom=ids[j]
    # --- 결과 반환: {'point_base_m': point.tolist(), 'geom_id': int(geom), 'geom_name': model.geom(geom).name, 'body_name': model.body(model.geom_bodyid[geom]).name, 'definition': 'lowest modeled s…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'point_base_m':point.tolist(),'geom_id':int(geom),
            'geom_name':model.geom(geom).name,'body_name':model.body(model.geom_bodyid[geom]).name,
            'definition':'lowest modeled surface on gripper/moving-jaw bodies, excluding added pads'}


# === 자료형/동작 묶음: FloorProbe; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FloorProbe:
    # === 처리 단위: __init__ ===
    # 입력: self, path, metadata (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,path,metadata):
        # 값 준비/갱신: Path, path → self.path. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.path=Path(path)
        # --- 조건 분기: self.path.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if self.path.exists():raise ValueError('Floor sample file exists; choose a new path')
        # 값 준비/갱신: metadata → self.document. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.document={'schema_version':1,'scope':'operator_contact_model_coordinates',
                       'verified':False,'metadata':metadata,'samples':[],
                       'limitations':['Operator must touch bare finger lowest surface to actual tabletop',
                                      'Contact not sensor-verified; mesh and mapping errors affect coordinates',
                                      'Single point does not determine table tilt or XY/yaw registration'],
                       'hardware_commands_sent':0}
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.status='C: save stationary tabletop contact; no automatic floor update'
        self.write()

    # === 처리 단위: write ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/floor_probe.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/progress.py, src/soarm/training/train_act.py
    def write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # 값 준비/갱신: self → tmp. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.document,indent=2)+'\n');tmp.replace(self.path)

    # === 처리 단위: capture ===
    # 입력: self, model, data, history, q, warning (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
    def capture(self,model,data,history,q,warning=''):
        # 값 준비/갱신: float, history, np → samples. 다음 사용: if samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or (not np.isfinite(samples).all()): 에 전달됩니다.
        samples=np.asarray(history,float)
        # --- 조건 분기: samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or (not np.isfinite(samples).all())를 만족할 때 아래 블록을 실행합니다. ---
        if samples.ndim!=2 or samples.shape[1]!=6 or len(samples)<5 or not np.isfinite(samples).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Wait for stationary feedback samples')
        # --- 조건 분기: np.max(np.ptp(samples, axis=0)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
        if np.max(np.ptp(samples,axis=0))>.5:raise ValueError('Arm moving; hold contact still before C')
        # 값 준비/갱신: data, lowest_bare_finger_point, model, q → point. 다음 사용: self.document['samples'].append(dict(point, captured_at=datetime.now().isoformat(), real_pos=samples[-1].tolist(), sim_rad=np.asarray(q).tolist(), diagnostic… 에 전달됩니다.
        point=lowest_bare_finger_point(model,data,q)
        self.document['samples'].append(dict(point,captured_at=datetime.now().isoformat(),
            real_pos=samples[-1].tolist(),sim_rad=np.asarray(q).tolist(),
            diagnostic_warning=warning,contact_confirmed_by='operator_C_key_not_force_sensor'))
        self.write()
        # 값 준비/갱신: len, point, self, v → self.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. point['point_base_m']에서 값을 꺼내 v에 대입합니다.
        #   마지막: f'{v:.4f}'를 요청될 때 하나씩 생성합니다.
        # 계산 순서: f"Saved {len(self.document['samples'])}; bottom XYZ m: " 와 ', '.join((f'{v:.4f}' for v in point['point_base_m'])) → 더합니다.
        self.status=f'Saved {len(self.document["samples"])}; bottom XYZ m: '+', '.join(f'{v:.4f}' for v in point['point_base_m'])

    # === 처리 단위: panel ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_pose_pairs.py
    def panel(self):return f'Floor samples {len(self.document["samples"])}\n{self.status}'

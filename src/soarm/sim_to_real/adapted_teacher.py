# === 파일 역할: 시뮬레이션과 실물 기준 자료의 오차 분석 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Isolated real-condition teacher experiment; legacy datasets/scenes unchanged.

Geometry facts: no added pads, 100x100x10mm mount, tabletop 10mm below
base mounting plane. Cube size, raised box support/contact parameters and
camera intrinsics remain provisional. Historical state vectors are not replayed.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import mujoco
import numpy as np
from ..recording.generate_motion import SimulatorTeacher
from ..control.floor_clearance import FloorClearance
from ..control.floor_probe import bare_finger_surface_points
from ..control.fit_display_mapping import DisplayCandidate
from ..pick_place import ROOT,MotionRejected


# === 자료형/동작 묶음: RealConditionTeacher; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class RealConditionTeacher(SimulatorTeacher):
    # === 처리 단위: __init__ ===
    # 입력: self, start_pose, candidate_path, floor_path, cube_size_m, align_table_plane, **kwargs (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,*,start_pose='measured',candidate_path=None,floor_path=None,cube_size_m=.025,align_table_plane=False,**kwargs):
        # --- 조건 분기: not np.isfinite(cube_size_m) or not 0.005 <= cube_size_m <= 0.05를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(cube_size_m) or not .005 <= cube_size_m <= .05:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError("Cube side must be between 5 and 50mm")
        # 값 준비/갱신: align_table_plane, bool → self.align_table_plane. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.align_table_plane=bool(align_table_plane)
        # 값 준비/갱신: cube_size_m, float → self.cube_size_m. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_size_m=float(cube_size_m)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.table_z. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.table_z=-.01
        # --- 조건 분기: (candidate_path is None) != (floor_path is None)를 만족할 때 아래 블록을 실행합니다. ---
        if (candidate_path is None) != (floor_path is None):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Specify candidate_path and floor_path together')
        # 값 준비/갱신: Path, ROOT, candidate_path → self.candidate_path. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit123.json' → 나눕니다.
        self.candidate_path=Path(candidate_path) if candidate_path is not None else ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json'
        # 값 준비/갱신: Path, ROOT, floor_path → self.floor_path. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: ROOT 와 'context/floor_plane_refit123.json' → 나눕니다.
        self.floor_path=Path(floor_path) if floor_path is not None else ROOT/'context/floor_plane_refit123.json'
        # 값 준비/갱신: DisplayCandidate, json, self → self.runtime_mapping. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.runtime_mapping=DisplayCandidate(json.loads(self.candidate_path.read_text()))
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.measured_start. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.measured_start=None
        # --- 조건 분기: start_pose == 'measured'를 만족할 때 아래 블록을 실행합니다. ---
        if start_pose=='measured':
            # Archived actual feedback from the completed 10deg real motor test.
            # Never treat an old dataset's unknown-calibration vector as current.
            # 값 준비/갱신: ROOT → self.measured_source. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: ROOT 와 'artifacts/control/short_motor_test_20261105_143026.json' → 나눕니다.
            self.measured_source=ROOT/'artifacts/control/short_motor_test_20261105_143026.json'
            # 값 준비/갱신: json, self → measured. 다음 사용: self.measured_start = self.runtime_mapping.convert(measured['latest_real_readback']) if candidate_path is not None else np.asarray(measured['final_measured_s… 에 전달됩니다.
            measured=json.loads(self.measured_source.read_text())
            # 값 준비/갱신: candidate_path, float, measured, np, self → self.measured_start. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.measured_start=(self.runtime_mapping.convert(measured['latest_real_readback'])
                                 if candidate_path is not None else np.asarray(measured['final_measured_sim_rad'],float))
        # 값 준비/갱신: FloorClearance, json, self → self.floor. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.floor=FloorClearance(json.loads(self.floor_path.read_text()))
        self.floor.check_candidate(self.candidate_path)
        super().__init__(start_pose='zero' if start_pose=='measured' else start_pose,**kwargs)

    # === 처리 단위: configure_scene_spec ===
    # 입력: self, spec (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py
    def configure_scene_spec(self,spec):
        super().configure_scene_spec(spec)
        # 값 준비/갱신: self → spec.geom('cube').size[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.cube_size_m 와 2 → 나눕니다.
        # 계산 순서: [self.cube_size_m / 2] 와 3 → 곱합니다 (배열이면 원소별 곱).
        spec.geom('cube').size[:]=[self.cube_size_m/2]*3
        # --- 반복 처리: ['fixed_pad', 'moving_pad']에서 항목을 하나씩 받아 name에 넣습니다. ---
        for name in ['fixed_pad','moving_pad']:spec.delete(spec.geom(name))
        # Bare fingertip geometry suggests -12.5mm relative to the old padded
        # 25mm-cube reference; retain 2mm side clearance during descent.
        # This task-specific reference is not measured physical TCP calibration.
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → spec.site('grasp_center').pos[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.site('grasp_center').pos[0]-=.0105
        # Training commands must not exceed the ranges actually calibrated on
        # hardware. Keep mechanical joint limits intact; restrict controls only.
        # 값 준비/갱신: np, self → mapped. 다음 사용: low, high = sorted(mapped[i]) 에 전달됩니다.
        # 계산 순서: self.runtime_mapping.ranges 와 self.runtime_mapping.scale[:, None] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.runtime_mapping.ranges * self.runtime_mapping.scale[:, None] 와 self.runtime_mapping.offset[:, None] → 더합니다.
        mapped=np.deg2rad(self.runtime_mapping.ranges*self.runtime_mapping.scale[:,None]+self.runtime_mapping.offset[:,None])
        # --- 반복 처리: enumerate(spec.actuators)에서 항목을 하나씩 받아 (i, actuator)에 넣습니다. ---
        for i,actuator in enumerate(spec.actuators):
            # 값 준비/갱신: i, mapped, sorted → (low, high). 다음 사용: actuator.ctrlrange[:] = [max(actuator.ctrlrange[0], low), min(actuator.ctrlrange[1], high)] 에 전달됩니다.
            low,high=sorted(mapped[i])
            # 값 준비/갱신: actuator, high, low, max, min → actuator.ctrlrange[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            actuator.ctrlrange[:]=[max(actuator.ctrlrange[0],low),min(actuator.ctrlrange[1],high)]
        # 값 준비/갱신: self → spec.geom('table').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.geom('table').pos[2]+=self.table_z
        # 값 준비/갱신: self → spec.geom('place_riser').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.geom('place_riser').pos[2]+=self.table_z
        # 값 준비/갱신: self → spec.body('box').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.body('box').pos[2]+=self.table_z
        # 값 준비/갱신: self → spec.body('cube').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.body('cube').pos[2]+=self.table_z
        # --- 조건 분기: self.align_table_plane를 만족할 때 아래 블록을 실행합니다. ---
        if self.align_table_plane:
            # 값 준비/갱신: self → normal. 다음 사용: mujoco.mju_quatZ2Vec(quat, normal) 에 전달됩니다.
            normal=self.floor.normal
            # 값 준비/갱신: np → quat. 다음 사용: table.quat[:] = quat 에 전달됩니다.
            quat=np.zeros(4);mujoco.mju_quatZ2Vec(quat,normal)
            # === 처리 단위: surface ===
            # 입력: xy
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/geometry.py, src/soarm/sim_to_real/adapted_teacher.py
            def surface(xy):
                # --- 결과 반환: np.r_[xy, -(self.floor.offset + normal[:2] @ xy) / normal[2]]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                # 계산 순서: normal[:2] 와 xy → 행렬 곱을 계산합니다.
                # 계산 순서: self.floor.offset 와 normal[:2] @ xy → 더합니다.
                # 계산 순서: -(self.floor.offset + normal[:2] @ xy) 와 normal[2] → 나눕니다.
                return np.r_[xy,-(self.floor.offset+normal[:2]@xy)/normal[2]]
            # 값 준비/갱신: spec → table. 다음 사용: table.pos[:] = surface(np.asarray(table.pos[:2])) - normal * table.size[2] 에 전달됩니다.
            table=spec.geom('table')
            # 값 준비/갱신: normal, np, surface, table → table.pos[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: normal 와 table.size[2] → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: surface(np.asarray(table.pos[:2])) 와 normal * table.size[2] → 뺍니다.
            table.pos[:]=surface(np.asarray(table.pos[:2]))-normal*table.size[2]
            # 값 준비/갱신: quat → table.quat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            table.quat[:]=quat
            # 값 준비/갱신: spec → riser. 다음 사용: old_riser_z = float(riser.pos[2]) 에 전달됩니다.
            riser=spec.geom('place_riser')
            # 값 준비/갱신: float, riser → old_riser_z. 다음 사용: riser.pos[:] = surface(np.asarray(riser.pos[:2])) + normal * (old_riser_z - self.table_z) 에 전달됩니다.
            old_riser_z=float(riser.pos[2])
            # 값 준비/갱신: normal, np, old_riser_z, riser, self, surface → riser.pos[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: old_riser_z 와 self.table_z → 뺍니다.
            # 계산 순서: normal 와 old_riser_z - self.table_z → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: surface(np.asarray(riser.pos[:2])) 와 normal * (old_riser_z - self.table_z) → 더합니다.
            riser.pos[:]=surface(np.asarray(riser.pos[:2]))+normal*(old_riser_z-self.table_z)
            # 값 준비/갱신: quat → riser.quat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            riser.quat[:]=quat
            # 값 준비/갱신: spec → box. 다음 사용: box.pos[:] = surface(np.asarray(box.pos[:2])) + normal * (float(box.pos[2]) - self.table_z) 에 전달됩니다.
            box=spec.body('box')
            # 값 준비/갱신: box, float, normal, np, self, surface → box.pos[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: float(box.pos[2]) 와 self.table_z → 뺍니다.
            # 계산 순서: normal 와 float(box.pos[2]) - self.table_z → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: surface(np.asarray(box.pos[:2])) 와 normal * (float(box.pos[2]) - self.table_z) → 더합니다.
            box.pos[:]=surface(np.asarray(box.pos[:2]))+normal*(float(box.pos[2])-self.table_z)
            # 값 준비/갱신: quat → box.quat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            box.quat[:]=quat
            # 값 준비/갱신: spec → cube. 다음 사용: cube.pos[:] = surface(np.asarray(cube.pos[:2])) + normal * self.cube_size_m / 2 에 전달됩니다.
            cube=spec.body('cube')
            # 값 준비/갱신: cube, normal, np, self, surface → cube.pos[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: normal 와 self.cube_size_m → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: normal * self.cube_size_m 와 2 → 나눕니다.
            # 계산 순서: surface(np.asarray(cube.pos[:2])) 와 normal * self.cube_size_m / 2 → 더합니다.
            cube.pos[:]=surface(np.asarray(cube.pos[:2]))+normal*self.cube_size_m/2
            # 값 준비/갱신: quat → cube.quat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            cube.quat[:]=quat
        spec.worldbody.add_geom(name='real_mount_fixture',type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0,0,-.005],size=[.05,.05,.005],rgba=[.25,.25,.25,1])

    # === 처리 단위: reset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preflight_pick_place.py, src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py, tests/test_real_condition_scene.py
    def reset(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.bare_grasp_plan. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.bare_grasp_plan=None
        super().reset()
        # Parent floor reset has a legacy absolute z; restore the new support
        # height only at reset, before observations/physics/recording begin.
        # --- 조건 분기: self.align_table_plane를 만족할 때 아래 블록을 실행합니다. ---
        if self.align_table_plane:
            # 값 준비/갱신: self → normal. 다음 사용: surface = np.r_[xy, -(self.floor.offset + normal[:2] @ xy) / normal[2]] 에 전달됩니다.
            normal=self.floor.normal
            # 값 준비/갱신: np → xy. 다음 사용: surface = np.r_[xy, -(self.floor.offset + normal[:2] @ xy) / normal[2]] 에 전달됩니다.
            xy=np.array([.22,0.])
            # 값 준비/갱신: normal, np, self, xy → surface. 다음 사용: self.data.qpos[6:9] = surface + normal * self.cube_size_m / 2 에 전달됩니다.
            # 계산 순서: normal[:2] 와 xy → 행렬 곱을 계산합니다.
            # 계산 순서: self.floor.offset 와 normal[:2] @ xy → 더합니다.
            # 계산 순서: -(self.floor.offset + normal[:2] @ xy) 와 normal[2] → 나눕니다.
            surface=np.r_[xy,-(self.floor.offset+normal[:2]@xy)/normal[2]]
            # 값 준비/갱신: normal, self, surface → self.data.qpos[6:9]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: normal 와 self.cube_size_m → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: normal * self.cube_size_m 와 2 → 나눕니다.
            # 계산 순서: surface 와 normal * self.cube_size_m / 2 → 더합니다.
            self.data.qpos[6:9]=surface+normal*self.cube_size_m/2
            # 값 준비/갱신: np → quat. 다음 사용: self.data.qpos[9:13] = quat 에 전달됩니다.
            quat=np.zeros(4);mujoco.mju_quatZ2Vec(quat,normal)
            # 값 준비/갱신: quat → self.data.qpos[9:13]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.data.qpos[9:13]=quat
        else:
            # 값 준비/갱신: float, self → self.data.qpos[8]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: self.table_z 와 float(self.model.geom('cube').size[2]) → 더합니다.
            self.data.qpos[8]=self.table_z+float(self.model.geom('cube').size[2])
        # --- 조건 분기: self.measured_start is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.measured_start is not None:
            # 값 준비/갱신: self → self.data.qpos[:6]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.data.qpos[:6]=self.measured_start
            # 값 준비/갱신: self → self.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.data.ctrl[:]=self.measured_start
            # 값 준비/갱신: self → self.return_pose. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.return_pose=self.measured_start.copy()
            # 값 준비/갱신: ROOT, self, str → self.initial_pose. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.initial_pose={'mode':'archived_measured_real_pose','source':str(self.measured_source.relative_to(ROOT)),
                'qpos_rad':self.measured_start.tolist(),'scope':'Measured motor feedback in current mapping; not a live pose or old dataset calibration restore'}
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.branch_sign=None
            self.guard(self.data.qpos[:5])
        # 값 준비/갱신: self → self.model.camera('front').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.model.camera('front').pos[2]+=self.table_z
        # 값 준비/갱신: self → self.front_camera_mount['position_world_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.front_camera_mount['position_world_m']=self.model.camera('front').pos.tolist()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.front_camera_mount['height_reference']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.front_camera_mount['height_reference']='robot base z=0; tabletop z=-0.01'
        mujoco.mj_forward(self.model,self.data)
        self.check_contacts(self,'reset_real_conditions')

    # === 처리 단위: approach_clearance ===
    # 입력: self, cube, box (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_real_condition_scene.py
    def approach_clearance(self,cube,box):
        # --- 조건 분기: not self.align_table_plane를 만족할 때 아래 블록을 실행합니다. ---
        if not self.align_table_plane:
            # --- 결과 반환: super().approach_clearance(cube, box)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return super().approach_clearance(cube,box)
        # Cube approach/lift and box transfer are separate clearance tasks.
        # Transfer still uses placement_plan's rim-based clearance unchanged.
        # --- 결과 반환: float(cube['top_z_m']) + 0.047를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: float(cube['top_z_m']) 와 0.047 → 더합니다.
        return float(cube['top_z_m'])+.047

    # === 처리 단위: safe_grasp_target ===
    # 입력: self, xyz, open_grip, closed_grip (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/sim_to_real/adapted_teacher.py
    def safe_grasp_target(self,xyz,open_grip,closed_grip):
        """Plan before descent; 2mm tracking budget is not physical TCP calibration."""
        # 값 준비/갱신: float, np, xyz → desired. 다음 사용: arm = self.ik(desired, seed=self.data.qpos[:5]) 에 전달됩니다.
        desired=np.asarray(xyz,float).copy();probe=mujoco.MjData(self.model)
        # 값 준비/갱신: self → clearance_target. 다음 사용: if minimum >= clearance_target: 에 전달됩니다.
        # 계산 순서: self.floor.padding 와 0.002 → 더합니다.
        clearance_target=self.floor.padding+.002
        # --- 반복 처리: range(12)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(12):
            # 값 준비/갱신: desired, self → arm. 다음 사용: points, _ = bare_finger_surface_points(self.model, probe, np.r_[arm, aperture]) 에 전달됩니다.
            arm=self.ik(desired,seed=self.data.qpos[:5])
            # 값 준비/갱신: float → minimum. 다음 사용: minimum = min(minimum, float(np.min(points @ self.floor.normal + self.floor.offset))) 에 전달됩니다.
            minimum=float('inf')
            # --- 반복 처리: np.linspace(open_grip, closed_grip, 51)에서 항목을 하나씩 받아 aperture에 넣습니다. ---
            for aperture in np.linspace(open_grip,closed_grip,51):
                # 값 준비/갱신: aperture, arm, bare_finger_surface_points, np, probe, self → (points, _). 다음 사용: minimum = min(minimum, float(np.min(points @ self.floor.normal + self.floor.offset))) 에 전달됩니다.
                points,_=bare_finger_surface_points(self.model,probe,np.r_[arm,aperture])
                # 값 준비/갱신: float, min, minimum, np, points, self → minimum. 다음 사용: if minimum >= clearance_target: 에 전달됩니다.
                # 계산 순서: points 와 self.floor.normal → 행렬 곱을 계산합니다.
                # 계산 순서: points @ self.floor.normal 와 self.floor.offset → 더합니다.
                minimum=min(minimum,float(np.min(points@self.floor.normal+self.floor.offset)))
            # --- 조건 분기: minimum >= clearance_target를 만족할 때 아래 블록을 실행합니다. ---
            if minimum>=clearance_target:
                # 값 준비/갱신: desired, minimum, np, xyz → self.bare_grasp_plan. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.bare_grasp_plan={'original_target_m':np.asarray(xyz).tolist(),'planned_target_m':desired.tolist(),
                    'predicted_min_jaw_sweep_clearance_m':minimum,'tracking_budget_m':.002,
                    'jaw_sweep_samples':51,'physical_TCP_calibrated':False}
                # --- 결과 반환: desired를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return desired
            # 값 준비/갱신: clearance_target, minimum, self → desired[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: clearance_target 와 minimum → 뺍니다.
            # 계산 순서: clearance_target - minimum 와 self.floor.normal[2] → 나눕니다.
            # 계산 순서: (clearance_target - minimum) / self.floor.normal[2] 와 0.0005 → 더합니다.
            desired[2]+=(clearance_target-minimum)/self.floor.normal[2]+.0005
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise RuntimeError('Cannot find bare-finger grasp height with floor clearance')

    # === 처리 단위: move ===
    # 입력: self, name, xyz, grip, seconds (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, tests/test_motion_guards.py, tests/test_web_controller.py
    def move(self,name,xyz,grip,seconds=2.):
        # --- 조건 분기: name == 'descend'를 만족할 때 아래 블록을 실행합니다. ---
        if name=='descend':xyz=self.safe_grasp_target(xyz,grip,-.15)
        # --- 조건 분기: name == 'close' and self.bare_grasp_plan is not None를 만족할 때 아래 블록을 실행합니다. ---
        elif name=='close' and self.bare_grasp_plan is not None:
            # 값 준비/갱신: np, self → xyz. 다음 사용: result = super().move(name, xyz, grip, seconds) 에 전달됩니다.
            xyz=np.asarray(self.bare_grasp_plan['planned_target_m'])
        # 값 준비/갱신: grip, name, seconds, super, xyz → result. 다음 사용: return result 에 전달됩니다.
        result=super().move(name,xyz,grip,seconds)
        # --- 조건 분기: name == 'lift' and self.data.body('cube').xpos[2] < self.table_z + 0.04를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: self.table_z 와 0.04 → 더합니다.
        if name=='lift' and self.data.body('cube').xpos[2]<self.table_z+.04:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Bare-finger cube did not lift; do not continue transfer')
        # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return result

    # === 처리 단위: check_contacts ===
    # 입력: self, task, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, tests/test_real_condition_scene.py, tests/test_reference_recording.py
    def check_contacts(self,task,phase):
        super().check_contacts(task,phase)
        self.floor.check(self.model,self.data,self.data.qpos[:6])
        # --- 조건 분기: phase in {'transfer', 'lower'}를 만족할 때 아래 블록을 실행합니다. ---
        if phase in {'transfer','lower'}:
            # Privileged teacher success/loss evaluator only, never student perception.
            # 값 준비/갱신: float, self → cube_height. 다음 사용: if cube_height < self.cube_size_m / 2 + 0.01: 에 전달됩니다.
            # 계산 순서: self.data.body('cube').xpos 와 self.floor.normal → 행렬 곱을 계산합니다.
            # 계산 순서: self.data.body('cube').xpos @ self.floor.normal 와 self.floor.offset → 더합니다.
            cube_height=float(self.data.body('cube').xpos@self.floor.normal+self.floor.offset)
            # --- 조건 분기: cube_height < self.cube_size_m / 2 + 0.01를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: self.cube_size_m 와 2 → 나눕니다.
            # 계산 순서: self.cube_size_m / 2 와 0.01 → 더합니다.
            if cube_height < self.cube_size_m/2+.010:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Cube lost during transport; stop before release')

    # === 처리 단위: success ===
    # 입력: self, require_open_gripper (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py
    def success(self,*,require_open_gripper=True):
        # 값 준비/갱신: self → (d, m). 다음 사용: p = d.body('cube').xpos 에 전달됩니다.
        d,m=self.data,self.model
        # 값 준비/갱신: d → p. 다음 사용: inside = bool(np.all(np.abs(p[:2] - b[:2]) + half[:2] < 0.037)) 에 전달됩니다.
        p=d.body('cube').xpos;half=np.abs(d.body('cube').xmat.reshape(3,3))@m.geom('cube').size
        # 값 준비/갱신: d → b. 다음 사용: inside = bool(np.all(np.abs(p[:2] - b[:2]) + half[:2] < 0.037)) 에 전달됩니다.
        b=d.body('box').xpos
        # 값 준비/갱신: b, bool, half, np, p → inside. 다음 사용: return bool(inside and stable and lifted and released) 에 전달됩니다.
        # 계산 순서: p[:2] 와 b[:2] → 뺍니다.
        # 계산 순서: np.abs(p[:2] - b[:2]) 와 half[:2] → 더합니다.
        inside=bool(np.all(np.abs(p[:2]-b[:2])+half[:2]<.037))
        # 값 준비/갱신: d, float, m → floor_z. 다음 사용: stable = bool(abs(p[2] - (floor_z + half[2])) < 0.004 and np.linalg.norm(d.qvel[6:]) < 0.01) 에 전달됩니다.
        # 계산 순서: d.geom('place_riser').xpos[2] 와 m.geom('place_riser').size[2] → 더합니다.
        floor_z=float(d.geom('place_riser').xpos[2]+m.geom('place_riser').size[2])
        # 값 준비/갱신: abs, bool, d, floor_z, half, np, p → stable. 다음 사용: return bool(inside and stable and lifted and released) 에 전달됩니다.
        # 계산 순서: floor_z 와 half[2] → 더합니다.
        # 계산 순서: p[2] 와 floor_z + half[2] → 뺍니다.
        stable=bool(abs(p[2]-(floor_z+half[2]))<.004 and np.linalg.norm(d.qvel[6:])<.01)
        # 값 준비/갱신: any, self, t → lifted. 다음 사용: return bool(inside and stable and lifted and released) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.trace에서 값을 꺼내 t에 대입합니다.
        #   마지막: t['phase'] == 'lift' and t['cube'][2] > self.table_z + 0.055를 요청될 때 하나씩 생성합니다.
        # 계산 순서: self.table_z 와 0.055 → 더합니다.
        lifted=any(t['phase']=='lift' and t['cube'][2]>self.table_z+.055 for t in self.trace)
        # 값 준비/갱신: bool, d, require_open_gripper → released. 다음 사용: return bool(inside and stable and lifted and released) 에 전달됩니다.
        released=bool(d.qpos[5]>.65) or not require_open_gripper
        # --- 결과 반환: bool(inside and stable and lifted and released)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return bool(inside and stable and lifted and released)

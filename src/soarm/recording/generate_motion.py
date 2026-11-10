# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Standalone privileged MuJoCo teacher episodes; no vision gates or hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

import mujoco
import numpy as np

from ..control.vision_expert import VisionExpert
from .camera_mount import configure_front_camera
from .initial_pose import load_initial_pose
from ..control.initial_transition import unfold_initial_pose, return_joint_pose


# === 자료형/동작 묶음: SimulatorTeacher; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class SimulatorTeacher(VisionExpert):
    """Reuse guarded task motion with explicitly privileged simulator measurements."""

    # === 처리 단위: __init__ ===
    # 입력: self, start_pan_deg, start_pose, cube_on_floor, **kwargs (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, *, start_pan_deg=None, start_pose='real', cube_on_floor=True, **kwargs):
        # 값 준비/갱신: start_pan_deg → self.start_pan_deg. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.start_pan_deg = start_pan_deg
        # 값 준비/갱신: start_pose → self.start_pose. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.start_pose = start_pose
        # 값 준비/갱신: cube_on_floor → self.cube_on_floor. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_on_floor = cube_on_floor
        kwargs.setdefault('box_delta', (.10, -.09))
        super().__init__(**kwargs)

    # === 처리 단위: configure_scene_spec ===
    # 입력: self, spec (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py
    def configure_scene_spec(self, spec):
        # MuJoCo's static-world collision BVH must be compiled at the actual
        # support position. Changing geom.pos only after compile moves its
        # rendering but can leave its collision broad-phase at the old pose.
        # 값 준비/갱신: np, self → box_xy. 다음 사용: spec.body('box').pos[:2] = box_xy 에 전달됩니다.
        # 계산 순서: np.array([0.22, 0.09]) 와 self.box_delta → 더합니다.
        box_xy = np.array([.22,.09]) + self.box_delta
        # 값 준비/갱신: box_xy → spec.body('box').pos[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.body('box').pos[:2] = box_xy
        # 값 준비/갱신: box_xy → spec.geom('place_riser').pos[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        spec.geom('place_riser').pos[:2] = box_xy
        # --- 조건 분기: self.cube_on_floor를 만족할 때 아래 블록을 실행합니다. ---
        if self.cube_on_floor:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → spec.body('cube').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            spec.body('cube').pos[2] = .0125
            # 값 준비/갱신: spec → support. 다음 사용: support.contype = 0 에 전달됩니다.
            support = spec.geom('pick_riser')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.contype. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.contype = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.conaffinity. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.conaffinity = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.rgba[3] = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.pos[2] = -1.

    # === 처리 단위: reset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preflight_pick_place.py, src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py, tests/test_real_condition_scene.py
    def reset(self):
        super().reset()
        # Initial placement is a reset, never a teleport during an episode.
        # 값 준비/갱신: load_initial_pose, self → (self.data.qpos[:6], self.initial_pose). 다음 사용: if self.cube_on_floor: 에 전달됩니다.
        self.data.qpos[:6],self.initial_pose = load_initial_pose(
            self.model,self.start_pose,self.start_pan_deg)
        # --- 조건 분기: self.cube_on_floor를 만족할 때 아래 블록을 실행합니다. ---
        if self.cube_on_floor:
            # 값 준비/갱신: self → support. 다음 사용: support.contype[:] = 0 에 전달됩니다.
            support = self.model.geom('pick_riser')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.contype[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.contype[:] = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.conaffinity[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.conaffinity[:] = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.rgba[3] = 0
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → support.pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            support.pos[2] = -1.
            # 값 준비/갱신: float, self → self.data.qpos[8]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.data.qpos[8] = float(self.model.geom('cube').size[2])
        # 값 준비/갱신: self → self.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data.ctrl[:] = self.data.qpos[:6]
        # 값 준비/갱신: self → self.return_pose. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.return_pose = self.data.qpos[:6].copy()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.branch_sign = None
        mujoco.mj_forward(self.model, self.data)
        self.guard(self.data.qpos[:5])
        self.check_contacts(self,'reset')
        # 값 준비/갱신: configure_front_camera, self → self.front_camera_mount. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.front_camera_mount = configure_front_camera(self)

    # === 처리 단위: _fresh ===
    # 입력: self, camera, required (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py
    def _fresh(self, camera, required):
        # 값 준비/갱신: self → (d, m). 다음 사용: cube = d.body('cube').xpos.copy() 에 전달됩니다.
        d, m = self.data, self.model
        # 값 준비/갱신: d → cube. 다음 사용: poses = {'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])}, 'box': {'center_world': box.tolist(), 'rim_z_m': rim}} 에 전달됩니다.
        cube = d.body('cube').xpos.copy()
        # 값 준비/갱신: d → rotation. 다음 사용: half = np.abs(rotation) @ m.geom('cube').size 에 전달됩니다.
        rotation = d.body('cube').xmat.reshape(3, 3)
        # 값 준비/갱신: m, np, rotation → half. 다음 사용: poses = {'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])}, 'box': {'center_world': box.tolist(), 'rim_z_m': rim}} 에 전달됩니다.
        # 계산 순서: np.abs(rotation) 와 m.geom('cube').size → 행렬 곱을 계산합니다.
        half = np.abs(rotation) @ m.geom('cube').size
        # 값 준비/갱신: d → box. 다음 사용: poses = {'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])}, 'box': {'center_world': box.tolist(), 'rim_z_m': rim}} 에 전달됩니다.
        box = d.body('box').xpos.copy()
        # 값 준비/갱신: d, float, m, max, name → rim. 다음 사용: poses = {'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])}, 'box': {'center_world': box.tolist(), 'rim_z_m': rim}} 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. ('box_left', 'box_right', 'box_back', 'box_front')에서 값을 꺼내 name에 대입합니다.
        #   마지막: float(d.geom(name).xpos[2] + m.geom(name).size[2])를 요청될 때 하나씩 생성합니다.
        # 계산 순서: d.geom(name).xpos[2] 와 m.geom(name).size[2] → 더합니다.
        rim = max(float(d.geom(name).xpos[2] + m.geom(name).size[2])
                  for name in ('box_left', 'box_right', 'box_back', 'box_front'))
        # 값 준비/갱신: box, cube, float, half, rim → poses. 다음 사용: return {key: poses[key] for key in required} 에 전달됩니다.
        # 계산 순서: cube[2] 와 half[2] → 더합니다.
        poses = {
            'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])},
            'box': {'center_world': box.tolist(), 'rim_z_m': rim},
        }
        # --- 결과 반환: {key: poses[key] for key in required}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. required에서 값을 꺼내 key에 대입합니다.
        #   마지막: key를 키, poses[key]를 값으로 딕셔너리에 저장합니다.
        return {key: poses[key] for key in required}

    # === 처리 단위: placement_plan ===
    # 입력: self, box, clearance (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py, tests/test_real_condition_scene.py
    def placement_plan(self, box, clearance):
        # Explicit teacher: choose a point near the robot-facing inner edge.
        # At x=0.30 in the x=0.32 box, a 25mm cube has 4.5mm wall margin.
        # 값 준비/갱신: box, np → centre. 다음 사용: near = centre.copy() 에 전달됩니다.
        centre = np.asarray(box['center_world'])[:2]
        # 값 준비/갱신: centre → near. 다음 사용: near[0] -= 0.02 에 전달됩니다.
        near = centre.copy()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → near[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        near[0] -= .02
        # 값 준비/갱신: self → rotation. 다음 사용: half = (np.abs(rotation) @ self.model.geom('cube').size)[0] 에 전달됩니다.
        rotation = self.data.body('cube').xmat.reshape(3,3)
        # 값 준비/갱신: np, rotation, self → half. 다음 사용: if abs(near[0] - centre[0]) + half + 0.001 >= 0.037: 에 전달됩니다.
        # 계산 순서: np.abs(rotation) 와 self.model.geom('cube').size → 행렬 곱을 계산합니다.
        half = (np.abs(rotation) @ self.model.geom('cube').size)[0]
        # --- 조건 분기: abs(near[0] - centre[0]) + half + 0.001 >= 0.037를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: near[0] 와 centre[0] → 뺍니다.
        # 계산 순서: abs(near[0] - centre[0]) 와 half → 더합니다.
        # 계산 순서: abs(near[0] - centre[0]) + half 와 0.001 → 더합니다.
        if abs(near[0]-centre[0]) + half + .001 >= .037:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('Teacher release target lacks cube footprint clearance')
        # 값 준비/갱신: box, float → release_z. 다음 사용: return (np.r_[near, release_z], release_z + 0.004) 에 전달됩니다.
        # 계산 순서: float(box['rim_z_m']) 와 0.015 → 더합니다.
        release_z = float(box['rim_z_m']) + .015
        # Cube bottom is grasp-site Z minus ~5mm; at 67mm it clears the
        # 48mm rim by ~14mm. First lift is completed before lateral transfer.
        # --- 결과 반환: (np.r_[near, release_z], release_z + 0.004)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: release_z 와 0.004 → 더합니다.
        return np.r_[near, release_z], release_z + .004

    # === 처리 단위: run ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_training_environment.py, scripts/install_yolo_runtime.py, scripts/preflight_pick_place.py, scripts/preview_scene.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_teleop_pipeline.py, tests/test_vision_recording.py
    def run(self):
        # 값 준비/갱신: self, unfold_initial_pose → preparation. 다음 사용: if preparation is not None: 에 전달됩니다.
        preparation = unfold_initial_pose(self) if self.start_pose == 'real' else None
        # 값 준비/갱신: super → result. 다음 사용: result['trace'] = self.trace 에 전달됩니다.
        result = super().run()
        # --- 조건 분기: preparation is not None를 만족할 때 아래 블록을 실행합니다. ---
        if preparation is not None:
            self.trace.insert(0,preparation)
            # 값 준비/갱신: self → result['trace']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['trace'] = self.trace
        # --- 조건 분기: result['success']를 만족할 때 아래 블록을 실행합니다. ---
        if result['success']:
            # Return above the now empty pick location before folding the arm.
            # 값 준비/갱신: next, self, t → approach. 다음 사용: return_joint_pose(self, approach['qpos'], 'return_clearance') 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. self.trace에서 값을 꺼내 t에 대입합니다.
            #      t['phase'] == 'approach'가 참인 항목만 남깁니다.
            #   마지막: t를 요청될 때 하나씩 생성합니다.
            approach = next(t for t in self.trace if t['phase'] == 'approach')
            return_joint_pose(self, approach['qpos'], 'return_clearance')
            # --- 조건 분기: preparation is not None를 만족할 때 아래 블록을 실행합니다. ---
            if preparation is not None:
                # Reuse the validated command, not the settled measurement:
                # physics tracking error can put qpos just outside ctrlrange.
                # 값 준비/갱신: np, preparation → unfolded. 다음 사용: unfolded[5] = approach['qpos'][5] 에 전달됩니다.
                unfolded = np.asarray(preparation['target']).copy()
                # 값 준비/갱신: approach → unfolded[5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                unfolded[5] = approach['qpos'][5]
                return_joint_pose(self, unfolded, 'return_unfolded')
                # 값 준비/갱신: self → folded. 다음 사용: folded[5] = unfolded[5] 에 전달됩니다.
                folded = self.return_pose.copy()
                # 값 준비/갱신: unfolded → folded[5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                folded[5] = unfolded[5]
                return_joint_pose(self, folded, 'return_fold')
            return_joint_pose(self, self.return_pose, 'return_start')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result['return_completed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['return_completed'] = True
            # Release was verified before return; the fixed start pose has a
            # closed gripper, away from the placed cube.
            # 값 준비/갱신: self → result['success']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['success'] = self.success(require_open_gripper=False)
            # 값 준비/갱신: self → result['min_sigma']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['min_sigma'] = self.min_sigma
            # 값 준비/갱신: self → result['max_condition']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['max_condition'] = self.max_condition
            # 값 준비/갱신: self → result['collision_checks']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['collision_checks'] = self.collision_checks
        # 값 준비/갱신: self → result['initial_pose']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        result['initial_pose'] = self.initial_pose
        # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return result


# === 자료형/동작 묶음: MotionRecorder; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class MotionRecorder:
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.rows. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.rows = []

    # === 처리 단위: capture ===
    # 입력: self, task, command, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
    def capture(self, task, command, phase):
        # 값 준비/갱신: task → d. 다음 사용: self.rows.append((float(d.time), d.qpos[:6].copy(), d.qvel[:6].copy(), command.copy(), phase, d.body('cube').xpos.copy(), d.body('box').xpos.copy())) 에 전달됩니다.
        d = task.data
        self.rows.append((float(d.time), d.qpos[:6].copy(), d.qvel[:6].copy(),
                          command.copy(), phase, d.body('cube').xpos.copy(),
                          d.body('box').xpos.copy()))

    # === 처리 단위: save ===
    # 입력: self, path, task (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preview_scene.py, src/soarm/control/validate_vision.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/generate_motion.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_web_controller.py
    def save(self, path, task):
        # 값 준비/갱신: map, np, self, zip → (times, state, velocity, action, phase, cube, box). 다음 사용: next_state = np.vstack([state[1:], task.data.qpos[:6]]) 에 전달됩니다.
        times, state, velocity, action, phase, cube, box = map(np.asarray, zip(*self.rows))
        # Each row is a complete transition, including the final held-action interval.
        # 값 준비/갱신: np, state, task → next_state. 다음 사용: arrays = dict(timestamp=times, next_timestamp=next_times, state=state, velocity=velocity, action=action, next_state=next_state, phase=phase, teacher_cube_pos… 에 전달됩니다.
        next_state = np.vstack([state[1:], task.data.qpos[:6]])
        # 값 준비/갱신: np, task, times → next_times. 다음 사용: arrays = dict(timestamp=times, next_timestamp=next_times, state=state, velocity=velocity, action=action, next_state=next_state, phase=phase, teacher_cube_pos… 에 전달됩니다.
        next_times = np.r_[times[1:], task.data.time]
        # 값 준비/갱신: action, box, cube, dict, next_state, next_times, phase, state, times, velocity → arrays. 다음 사용: if not all((np.isfinite(v).all() for k, v in arrays.items() if k != 'phase')): 에 전달됩니다.
        arrays = dict(timestamp=times, next_timestamp=next_times,
                      state=state, velocity=velocity, action=action,
                      next_state=next_state, phase=phase,
                      teacher_cube_position=cube, teacher_box_position=box)
        # --- 조건 분기: not all((np.isfinite(v).all() for k, v in arrays.items() if k != 'phase'))를 만족할 때 아래 블록을 실행합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. arrays.items()에서 값을 꺼내 (k, v)에 대입합니다.
        #      k != 'phase'가 참인 항목만 남깁니다.
        #   마지막: np.isfinite(v).all()를 요청될 때 하나씩 생성합니다.
        if not all(np.isfinite(v).all() for k, v in arrays.items() if k != 'phase'):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('Nonfinite episode data')
        # --- 조건 분기: not np.all((next_times - times > 0) & (next_times - times <= 1 / 30 + 0.002 + 1e-09))를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: 1 와 30 → 나눕니다.
        # 계산 순서: 1 / 30 와 0.002 → 더합니다.
        # 계산 순서: 1 / 30 + 0.002 와 1e-09 → 더합니다.
        # 계산 순서: next_times 와 times → 뺍니다.
        # 계산 순서: next_times 와 times → 뺍니다.
        if not np.all((next_times-times > 0) & (next_times-times <= 1/30 + .002 + 1e-9)):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('Invalid held-action interval')
        # --- 조건 분기: np.any(task.data.warning.number)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(task.data.warning.number):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('MuJoCo physics warning')
        np.savez_compressed(path, **arrays)
        # --- 자원 범위: np.load(path, allow_pickle=False)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with np.load(path, allow_pickle=False) as loaded:
            # --- 반복 처리: arrays.items()에서 항목을 하나씩 받아 (key, value)에 넣습니다. ---
            for key, value in arrays.items():
                # --- 조건 분기: not np.array_equal(loaded[key], value)를 만족할 때 아래 블록을 실행합니다. ---
                if not np.array_equal(loaded[key], value):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise RuntimeError(f'Episode reload mismatch: {key}')
        # --- 결과 반환: len(times)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return len(times)


# === 자료형/동작 묶음: ViewerClosed; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ViewerClosed(RuntimeError):
    """User stopped collection by closing the viewer."""


# === 처리 단위: visible_collection ===
# 입력: task, recorder, view
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py
@contextmanager
def visible_collection(task, recorder, view='free'):
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import mujoco.viewer

    # 값 준비/갱신: threading → start. 다음 사용: start.set() 에 전달됩니다.
    start = threading.Event()
    # === 처리 단위: key_callback ===
    # 입력: key
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def key_callback(key):
        # --- 조건 분기: key == 32를 만족할 때 아래 블록을 실행합니다. ---
        if key == 32:  # Space
            start.set()

    # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data, key_callback=key_callback)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with mujoco.viewer.launch_passive(task.model, task.data,
                                     key_callback=key_callback) as viewer:
        # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with viewer.lock():
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.lookat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.lookat[:] = [.17, .04, .12]
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.distance. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.distance = .65
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.azimuth. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.azimuth = 135
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.elevation. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.elevation = -25
            # --- 조건 분기: view == 'front'를 만족할 때 아래 블록을 실행합니다. ---
            if view == 'front':
                # 값 준비/갱신: mujoco → viewer.cam.type. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                # 값 준비/갱신: task → viewer.cam.fixedcamid. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.fixedcamid = task.model.camera('front').id
            # Mouse perturbations must not apply external forces to demonstrations.
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
        print('MuJoCo ready. Focus the simulator and press SPACE to start recording. '
              'Close the window to stop.', flush=True)
        # --- 반복 조건: not start.is_set()가 참인 동안 실행합니다. ---
        while not start.is_set():
            # --- 조건 분기: not viewer.is_running()를 만족할 때 아래 블록을 실행합니다. ---
            if not viewer.is_running():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ViewerClosed('Viewer closed before collection')
            viewer.sync(state_only=True)
            time.sleep(.02)
        # 값 준비/갱신: time → wall_start. 다음 사용: time.sleep(max(0.0, wall_start + current.data.time - time.monotonic())) 에 전달됩니다.
        wall_start = time.monotonic()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase_before. 다음 사용: if phase != phase_before: 에 전달됩니다.
        phase_before = None
        # === 처리 단위: capture ===
        # 입력: current, command, phase
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
        def capture(current, command, phase):
            nonlocal phase_before
            # --- 조건 분기: not viewer.is_running()를 만족할 때 아래 블록을 실행합니다. ---
            if not viewer.is_running():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ViewerClosed('Viewer closed during collection; incomplete episode discarded')
            # --- 조건 분기: phase != phase_before를 만족할 때 아래 블록을 실행합니다. ---
            if phase != phase_before:
                print(f'RECORDING | {phase} | sim {current.data.time:.2f}s | '
                      f'{len(recorder.rows)} samples', flush=True)
                # 값 준비/갱신: phase → phase_before. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                phase_before = phase
            # Render actual physics state; do not import interactive controls/perturbations.
            viewer.sync(state_only=True)
            # 계산 순서: wall_start 와 current.data.time → 더합니다.
            # 계산 순서: wall_start + current.data.time 와 time.monotonic() → 뺍니다.
            time.sleep(max(0., wall_start + current.data.time - time.monotonic()))
            recorder.capture(current, command, phase)
        # 값 준비/갱신: capture → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.on_control = capture
        yield


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--episodes', type=int, default=10) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-attempts', type=int, default=30)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--box-xy', type=float, nargs=2, default=[.32, 0.],
                        metavar=('X', 'Y'), help='Box centre in world metres; support moves with box')
    parser.add_argument('--start-pose', choices=['real','zero'], default='real',
                        help='Approximate real episode-0 pose, or legacy zero arm/open gripper')
    parser.add_argument('--start-pan-deg', type=float, default=None,
                        help='Optional override of initial shoulder pan in degrees')
    parser.add_argument('--viewer', action='store_true',
                        help='Watch collection in MuJoCo; press Space in the window to start')
    parser.add_argument('--view', choices=['free', 'front'], default='free',
                        help='Viewer starts in free orbit or measured front camera view')
    parser.add_argument('--jitter-mm', type=float, default=0.,
                        help='Cube X randomization along the aligned row (0–2 mm); Y stays zero')
    parser.add_argument('--root', type=Path, default=Path('data/motion/so101_teacher_'
                        + datetime.now().strftime('%Y%m%d_%H%M%S')))
    # 값 준비/갱신: parser → args. 다음 사용: if args.episodes < 1 or args.max_attempts < args.episodes or (not 0 <= args.jitter_mm <= 2): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.episodes < 1 or args.max_attempts < args.episodes or (not 0 <= args.jitter_mm <= 2)를 만족할 때 아래 블록을 실행합니다. ---
    if args.episodes < 1 or args.max_attempts < args.episodes or not 0 <= args.jitter_mm <= 2:
        parser.error('Require episodes >= 1, max-attempts >= episodes, jitter-mm in [0, 2]')
    # --- 조건 분기: not np.isfinite(args.box_xy).all() or (args.start_pan_deg is not None and (not np.isfinite(args.start_pan_deg)))를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(args.box_xy).all() or (args.start_pan_deg is not None and not np.isfinite(args.start_pan_deg)):
        parser.error('Box position and starting angle must be finite')
    # --- 조건 분기: args.start_pan_deg is not None and abs(args.start_pan_deg) > 30를 만족할 때 아래 블록을 실행합니다. ---
    if args.start_pan_deg is not None and abs(args.start_pan_deg) > 30:
        parser.error('Initial pan is limited to [-30, 30] degrees')
    args.root.mkdir(parents=True, exist_ok=False)
    # 값 준비/갱신: args, np → rng. 다음 사용: delta = rng.uniform(-args.jitter_mm, args.jitter_mm, 2) / 1000 에 전달됩니다.
    rng = np.random.default_rng(args.seed)
    # 값 준비/갱신: args, datetime, timezone → report. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    report = {
        'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'source': 'privileged_simulator_teacher', 'task': 'SO101 cube into box',
        'scene': 'scenes/cube_box.xml', 'seed': args.seed, 'jitter_mm': args.jitter_mm,
        'fps': 30, 'physics_timestep_s': .002,
        'viewer': args.viewer,
        'box_xy_m': args.box_xy, 'start_pan_deg': args.start_pan_deg,
        'cube_support': 'table directly; no pick riser',
        'joint_names': ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
                        'wrist_flex', 'wrist_roll', 'gripper'],
        'units': {'state': 'rad', 'velocity': 'rad/s', 'action': 'target rad',
                  'timestamp': 'sim seconds', 'teacher_positions': 'world metres'},
        'action_semantics': 'Command applied after state observation and held until next_timestamp',
        'vision_training_contract': False, 'requested_episodes': args.episodes,
        'episodes': [], 'attempts': [], 'complete': False,
    }
    # 값 준비/갱신: args → manifest. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: args.root 와 'manifest.json' → 나눕니다.
    manifest = args.root / 'manifest.json'
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    manifest.write_text(json.dumps(report, indent=2) + '\n')
    # --- 반복 처리: range(args.max_attempts)에서 항목을 하나씩 받아 attempt에 넣습니다. ---
    for attempt in range(args.max_attempts):
        # 값 준비/갱신: args, rng → delta. 다음 사용: delta[1] = 0.0 에 전달됩니다.
        # 계산 순서: rng.uniform(-args.jitter_mm, args.jitter_mm, 2) 와 1000 → 나눕니다.
        delta = rng.uniform(-args.jitter_mm, args.jitter_mm, 2) / 1000
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → delta[1]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        delta[1] = 0.  # Preserve robot/cube/box alignment across episodes.
        # 값 준비/갱신: SimulatorTeacher, args, delta, np → task. 다음 사용: task.on_control = recorder.capture 에 전달됩니다.
        # 계산 순서: np.asarray(args.box_xy) 와 [0.22, 0.09] → 뺍니다.
        task = SimulatorTeacher(cube_delta=delta,
                                box_delta=np.asarray(args.box_xy) - [.22, .09],
                                start_pan_deg=args.start_pan_deg,start_pose=args.start_pose)
        # 값 준비/갱신: MotionRecorder → recorder. 다음 사용: task.on_control = recorder.capture 에 전달됩니다.
        recorder = MotionRecorder()
        # 값 준비/갱신: recorder → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.on_control = recorder.capture
        # 값 준비/갱신: attempt, delta → record. 다음 사용: record.update(success=True, result=result) 에 전달됩니다.
        record = {'attempt': attempt, 'cube_delta_m': delta.tolist()}
        # 값 준비/갱신: task → report['front_camera_mount']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['front_camera_mount'] = task.front_camera_mount
        # 값 준비/갱신: task → report['initial_pose']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['initial_pose'] = task.initial_pose
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # --- 조건 분기: args.viewer를 만족할 때 아래 블록을 실행합니다. ---
            if args.viewer:
                # --- 자원 범위: visible_collection(task, recorder, args.view)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with visible_collection(task, recorder, args.view):
                    # 값 준비/갱신: task → result. 다음 사용: result['input_source'] = 'privileged_simulator_teacher' 에 전달됩니다.
                    result = task.run()
            else:
                # 값 준비/갱신: task → result. 다음 사용: result['input_source'] = 'privileged_simulator_teacher' 에 전달됩니다.
                result = task.run()
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result['input_source']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            result['input_source'] = 'privileged_simulator_teacher'
            # --- 조건 분기: not result['success']를 만족할 때 아래 블록을 실행합니다. ---
            if not result['success']:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise RuntimeError('Physical cube-in-box success criteria failed')
            # 값 준비/갱신: len, report → filename. 다음 사용: frames = recorder.save(args.root / filename, task) 에 전달됩니다.
            filename = f'episode_{len(report["episodes"]):06d}.npz'
            # 값 준비/갱신: args, filename, recorder, task → frames. 다음 사용: report['episodes'].append({'file': filename, 'frames': frames, 'attempt': attempt}) 에 전달됩니다.
            # 계산 순서: args.root 와 filename → 나눕니다.
            frames = recorder.save(args.root / filename, task)
            report['episodes'].append({'file': filename, 'frames': frames, 'attempt': attempt})
            record.update(success=True, result=result)
        except (RuntimeError, ValueError) as error:
            record.update(success=False, error=f'{type(error).__name__}: {error}', trace=task.trace)
        report['attempts'].append(record)
        # 값 준비/갱신: args, len, report → report['complete']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['complete'] = len(report['episodes']) == args.episodes
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        manifest.write_text(json.dumps(report, indent=2) + '\n')
        print(f'Attempt {attempt}: success={record["success"]}; '
              f'episodes={len(report["episodes"])}/{args.episodes}', flush=True)
        # --- 조건 분기: not record['success']를 만족할 때 아래 블록을 실행합니다. ---
        if not record['success']:
            print(record['error'], flush=True)
        # --- 조건 분기: record.get('error', '').startswith('ViewerClosed:')를 만족할 때 아래 블록을 실행합니다. ---
        if record.get('error', '').startswith('ViewerClosed:'):
            break
        # --- 조건 분기: report['complete']를 만족할 때 아래 블록을 실행합니다. ---
        if report['complete']:
            break
    print(f'Manifest: {manifest.resolve()}', flush=True)
    # --- 조건 분기: not report['complete']를 만족할 때 아래 블록을 실행합니다. ---
    if not report['complete']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

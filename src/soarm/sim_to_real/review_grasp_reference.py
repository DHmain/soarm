# === 파일 역할: 시뮬레이션과 실물 기준 자료의 오차 분석 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline FK/render of a real grasp reference; no inferred object pose or actuation."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .adapted_teacher import RealConditionTeacher
from ..control.fit_display_mapping import DisplayCandidate
from ..control.floor_probe import bare_finger_surface_points
from ..pick_place import ROOT
from ..vision import Cameras


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--capture', type=Path, required=True) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--cube-size-mm', type=float, default=25.)
    parser.add_argument('--output', type=Path, required=True)
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Choose a new output directory')
    # 값 준비/갱신: args, json → row. 다음 사용: q = candidate.convert(row['real_pos']) 에 전달됩니다.
    row = json.loads(args.capture.read_text())
    # 값 준비/갱신: ROOT → candidate_path. 다음 사용: candidate = DisplayCandidate(json.loads(candidate_path.read_text())) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit1234.json' → 나눕니다.
    candidate_path = ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json'
    # 값 준비/갱신: ROOT → floor_path. 다음 사용: task = RealConditionTeacher(start_pose='zero', candidate_path=candidate_path, floor_path=floor_path, cube_size_m=args.cube_size_mm / 1000) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/floor_plane_refit1234.json' → 나눕니다.
    floor_path = ROOT/'context/floor_plane_refit1234.json'
    # 값 준비/갱신: DisplayCandidate, candidate_path, json → candidate. 다음 사용: q = candidate.convert(row['real_pos']) 에 전달됩니다.
    candidate = DisplayCandidate(json.loads(candidate_path.read_text()))
    # 값 준비/갱신: candidate, row → q. 다음 사용: d.qpos[:6] = q 에 전달됩니다.
    q = candidate.convert(row['real_pos'])
    # 값 준비/갱신: RealConditionTeacher, args, candidate_path, floor_path → task. 다음 사용: m, d = (task.model, task.data) 에 전달됩니다.
    # 계산 순서: args.cube_size_mm 와 1000 → 나눕니다.
    task = RealConditionTeacher(start_pose='zero', candidate_path=candidate_path, floor_path=floor_path, cube_size_m=args.cube_size_mm/1000)
    # 값 준비/갱신: task → (m, d). 다음 사용: d.qpos[:6] = q 에 전달됩니다.
    m, d = task.model, task.data
    # 값 준비/갱신: q → d.qpos[:6]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    d.qpos[:6] = q
    # 값 준비/갱신: q → d.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    d.ctrl[:] = q
    mujoco.mj_forward(m, d)
    # 값 준비/갱신: bare_finger_surface_points, d, m, q → (points, _). 다음 사용: report = {'scope': 'offline_static_model_projection_of_operator_grasp_reference', 'command': f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.revie… 에 전달됩니다.
    points, _ = bare_finger_surface_points(m, d, q)
    # 값 준비/갱신: m → bounds. 다음 사용: report = {'scope': 'offline_static_model_projection_of_operator_grasp_reference', 'command': f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.revie… 에 전달됩니다.
    bounds = m.jnt_range[:6]
    # 값 준비/갱신: d → axis. 다음 사용: report = {'scope': 'offline_static_model_projection_of_operator_grasp_reference', 'command': f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.revie… 에 전달됩니다.
    axis = d.site('gripperframe').xmat.reshape(3, 3)[:, 0]
    # 값 준비/갱신: args, axis, bounds, candidate, d, float, hashlib, m, np, points, q, row, str, task → report. 다음 사용: (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: m.geom('cube').size 와 2 → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: args.cube_size_mm 와 1000 → 나눕니다.
    # 계산 순서: points 와 task.floor.normal → 행렬 곱을 계산합니다.
    # 계산 순서: points @ task.floor.normal 와 task.floor.offset → 더합니다.
    # 계산 순서: axis 와 [0, 0, -1] → 행렬 곱을 계산합니다.
    report = {'scope': 'offline_static_model_projection_of_operator_grasp_reference',
              'command': f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.review_grasp_reference --capture {args.capture} --output {args.output} --cube-size-mm {args.cube_size_mm}',
              'capture': str(args.capture), 'capture_sha256': hashlib.sha256(args.capture.read_bytes()).hexdigest(),
              'real_pos': row['real_pos'], 'sim_deg': np.rad2deg(q).tolist(),
              'candidate_range_warning': candidate.range_warning(row['real_pos']),
              'outside_model_joint_indices': np.flatnonzero((q<bounds[:,0]) | (q>bounds[:,1])).tolist(),
              'grasp_center_base_m': d.site('grasp_center').xpos.tolist(),
              'downward_axis_angle_deg': float(np.rad2deg(np.arccos(np.clip(axis @ [0,0,-1], -1., 1.)))),
              'bare_finger_min_plane_distance_m': float(np.min(points@task.floor.normal+task.floor.offset)),
              'real_cube_size_m': args.cube_size_mm/1000, 'cube_size_source': 'User approximate assumption, not measured', 'real_cube_pose_base': None,
              'sim_cube_assumed_size_m': (m.geom('cube').size*2).tolist(),
              'reference_gripper_sim_deg': float(np.rad2deg(q[5])),
              'previous_teacher_closed_gripper_deg': float(np.rad2deg(-.15)),
              'physical_grasp_success_verified': False, 'physics_steps': 0, 'motor_commands_sent': 0,
              'limitations': ['Single operator-supported static pose, not force-verified grasp',
                              'Physical cube dimensions and camera calibration not yet established',
                              'Model-based TCP, axis and clearance are estimates, not measured physical coordinates',
                              'Static renders hide cube/box because actual object pose is unknown']}
    # Preserve robot and camera transforms; never invent a ground-truth object placement.
    # --- 반복 처리: ['cube', 'box_left', 'box_right', 'box_front', 'box_back', 'place_riser']에서 항목을 하나씩 받아 name에 넣습니다. ---
    for name in ['cube','box_left','box_right','box_front','box_back','place_riser']:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → m.geom(name).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        m.geom(name).rgba[3] = 0
    args.output.mkdir(parents=True)
    # 값 준비/갱신: Cameras, task → cams. 다음 사용: Image.fromarray(cams.rgb(camera)).save(args.output / f'model_{camera}.png') 에 전달됩니다.
    cams = Cameras(task, width=640, height=480)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in ['front', 'wrist']:
            # 계산 순서: args.output 와 f'model_{camera}.png' → 나눕니다.
            Image.fromarray(cams.rgb(camera)).save(args.output/f'model_{camera}.png')
    finally:
        cams.close()
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: args.output 와 'report.json' → 나눕니다.
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

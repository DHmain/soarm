"""Offline FK/render of a real grasp reference; no inferred object pose or actuation."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--cube-size-mm', type=float, default=25.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new output directory')
    row = json.loads(args.capture.read_text())
    candidate_path = ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json'
    floor_path = ROOT/'context/floor_plane_refit1234.json'
    candidate = DisplayCandidate(json.loads(candidate_path.read_text()))
    q = candidate.convert(row['real_pos'])
    task = RealConditionTeacher(start_pose='zero', candidate_path=candidate_path, floor_path=floor_path, cube_size_m=args.cube_size_mm/1000)
    m, d = task.model, task.data
    d.qpos[:6] = q
    d.ctrl[:] = q
    mujoco.mj_forward(m, d)
    points, _ = bare_finger_surface_points(m, d, q)
    bounds = m.jnt_range[:6]
    axis = d.site('gripperframe').xmat.reshape(3, 3)[:, 0]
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
    for name in ['cube','box_left','box_right','box_front','box_back','place_riser']:
        m.geom(name).rgba[3] = 0
    args.output.mkdir(parents=True)
    cams = Cameras(task, width=640, height=480)
    try:
        for camera in ['front', 'wrist']:
            Image.fromarray(cams.rgb(camera)).save(args.output/f'model_{camera}.png')
    finally:
        cams.close()
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

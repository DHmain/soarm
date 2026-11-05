"""Display saved follower reference and separately projected physics start. No hardware IO."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from ..pick_place import ROOT
from .generate_motion import SimulatorTeacher
from .initial_pose import JOINT_NAMES
from .replay_real import display_frame


def load_reference(path):
    profile = json.loads(Path(path).read_text())
    q = np.asarray(profile['qpos_rad'], float)
    if profile['joint_names'] != JOINT_NAMES or q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Saved follower pose must contain six finite radians in model joint order')
    return q, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=ROOT/'context/follower_initial_pose.json')
    parser.add_argument('--check', action='store_true', help='Validate saved pose display without opening GUI')
    parser.add_argument('--adjust', action='store_true', help='Edit virtual pose only: 1..6 joint, Q/E +/-0.5deg, ENTER save draft')
    args = parser.parse_args()
    reference, profile = load_reference(args.profile)
    physics = json.loads((ROOT/'context/simulation_start_pose.json').read_text())
    projected = np.asarray(physics['qpos_rad'], float)
    task = SimulatorTeacher(start_pose='zero')
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        task.model.geom(name).rgba[3] = 0
    edited = projected.copy()
    selected = 0
    status = 'ENTER saves a virtual pose draft; no motor commands'
    limits = np.array([task.model.joint(n).range for n in JOINT_NAMES])
    initial = edited if args.adjust else reference
    display_frame(task, initial, 0.)
    if args.check:
        assert np.array_equal(task.data.qpos[:6], initial)
        assert np.isfinite(task.data.site_xpos).all()
        print(json.dumps({'saved_pose_display_passed':True,'values_clipped':False,
            'physics_steps':0,'hardware_connected':False,'adjust_mode':args.adjust,'qpos_deg':np.rad2deg(initial).tolist()},indent=2))
        return
    import mujoco.viewer
    events = SimpleQueue()
    show_reference = True
    with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.17,0,.15]
            viewer.cam.distance = .72
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25
        print('Virtual pose adjustment ready. 1..6 joint; Q/E +/-0.5deg; ENTER save draft. No hardware IO.' if args.adjust else 'Saved follower initial pose ready. TAB toggles exact saved reference / projected physics start. No hardware IO.',flush=True)
        while viewer.is_running():
            while True:
                try:
                    key = events.get_nowait()
                    if not args.adjust and key == 258:
                        show_reference = not show_reference
                    elif args.adjust:
                        if 49 <= key <= 54:
                            selected = key-49
                        elif key in (81,69):
                            candidate = edited.copy()
                            candidate[selected] += np.deg2rad(-.5 if key==81 else .5)
                            if np.any(candidate<limits[:,0]) or np.any(candidate>limits[:,1]):
                                status = 'Model joint limit reached; target rejected'
                            else:
                                edited = candidate
                                status = 'Virtual pose edited; physics/collisions not validated'
                        elif key == 82:
                            edited = projected.copy()
                            status = 'Reset to saved physics initial pose'
                        elif key in (257,335):
                            output = ROOT/'artifacts/control'/f'virtual_pose_draft_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
                            output.parent.mkdir(parents=True,exist_ok=True)
                            output.write_text(json.dumps({'joint_names':JOINT_NAMES,'qpos_rad':edited.tolist(),
                                'source':'operator_adjusted_virtual_pose_only','verified':False,
                                'physical_calibration_verified':False,'physics_validated':False,
                                'hardware_connected':False,'motor_commands_sent':0},indent=2)+'\n')
                            status = f'Saved {output.name}'
                            print(f'Saved virtual pose draft: {output}',flush=True)
                except Empty:
                    break
            q = edited if args.adjust else reference if show_reference else projected
            with viewer.lock():
                display_frame(task,q,0.)
            viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls',
                f'{"VIRTUAL ADJUSTMENT ONLY" if args.adjust else "Exact saved reference (outside model limits)" if show_reference else "Projected physics start"}\n'
                'Physics OFF | no hardware connection\n'
                + ', '.join(f'{v:.2f}' for v in np.rad2deg(q)) + '\n'
                + ('No real arm connected; virtual draft is not calibrated' if args.adjust else 'MISMATCH: cached conversion unverified' if profile.get('calibration_mismatch') else 'Physical mapping unverified') + '\n'
                + (f'1..6 select ({JOINT_NAMES[selected]}) | Q/E +/-0.5deg | ENTER save | R reset\n{status}' if args.adjust else 'TAB compare reference / physics start | close window exit'))])
            viewer.sync(state_only=True)
            time.sleep(1/30)


if __name__ == '__main__':
    main()

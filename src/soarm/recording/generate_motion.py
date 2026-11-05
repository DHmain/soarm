"""Standalone privileged MuJoCo teacher episodes; no vision gates or hardware IO."""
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


class SimulatorTeacher(VisionExpert):
    """Reuse guarded task motion with explicitly privileged simulator measurements."""

    def __init__(self, *, start_pan_deg=None, start_pose='real', cube_on_floor=True, **kwargs):
        self.start_pan_deg = start_pan_deg
        self.start_pose = start_pose
        self.cube_on_floor = cube_on_floor
        kwargs.setdefault('box_delta', (.10, -.09))
        super().__init__(**kwargs)

    def configure_scene_spec(self, spec):
        # MuJoCo's static-world collision BVH must be compiled at the actual
        # support position. Changing geom.pos only after compile moves its
        # rendering but can leave its collision broad-phase at the old pose.
        box_xy = np.array([.22,.09]) + self.box_delta
        spec.body('box').pos[:2] = box_xy
        spec.geom('place_riser').pos[:2] = box_xy
        if self.cube_on_floor:
            spec.body('cube').pos[2] = .0125
            support = spec.geom('pick_riser')
            support.contype = 0
            support.conaffinity = 0
            support.rgba[3] = 0
            support.pos[2] = -1.

    def reset(self):
        super().reset()
        # Initial placement is a reset, never a teleport during an episode.
        self.data.qpos[:6],self.initial_pose = load_initial_pose(
            self.model,self.start_pose,self.start_pan_deg)
        if self.cube_on_floor:
            support = self.model.geom('pick_riser')
            support.contype[:] = 0
            support.conaffinity[:] = 0
            support.rgba[3] = 0
            support.pos[2] = -1.
            self.data.qpos[8] = float(self.model.geom('cube').size[2])
        self.data.ctrl[:] = self.data.qpos[:6]
        self.return_pose = self.data.qpos[:6].copy()
        self.branch_sign = None
        mujoco.mj_forward(self.model, self.data)
        self.guard(self.data.qpos[:5])
        self.check_contacts(self,'reset')
        self.front_camera_mount = configure_front_camera(self)

    def _fresh(self, camera, required):
        d, m = self.data, self.model
        cube = d.body('cube').xpos.copy()
        rotation = d.body('cube').xmat.reshape(3, 3)
        half = np.abs(rotation) @ m.geom('cube').size
        box = d.body('box').xpos.copy()
        rim = max(float(d.geom(name).xpos[2] + m.geom(name).size[2])
                  for name in ('box_left', 'box_right', 'box_back', 'box_front'))
        poses = {
            'cube': {'center_world': cube.tolist(), 'top_z_m': float(cube[2] + half[2])},
            'box': {'center_world': box.tolist(), 'rim_z_m': rim},
        }
        return {key: poses[key] for key in required}

    def placement_plan(self, box, clearance):
        # Explicit teacher: choose a point near the robot-facing inner edge.
        # At x=0.30 in the x=0.32 box, a 25mm cube has 4.5mm wall margin.
        centre = np.asarray(box['center_world'])[:2]
        near = centre.copy()
        near[0] -= .02
        rotation = self.data.body('cube').xmat.reshape(3,3)
        half = (np.abs(rotation) @ self.model.geom('cube').size)[0]
        if abs(near[0]-centre[0]) + half + .001 >= .037:
            raise RuntimeError('Teacher release target lacks cube footprint clearance')
        release_z = float(box['rim_z_m']) + .015
        # Cube bottom is grasp-site Z minus ~5mm; at 67mm it clears the
        # 48mm rim by ~14mm. First lift is completed before lateral transfer.
        return np.r_[near, release_z], release_z + .004

    def run(self):
        preparation = unfold_initial_pose(self) if self.start_pose == 'real' else None
        result = super().run()
        if preparation is not None:
            self.trace.insert(0,preparation)
            result['trace'] = self.trace
        if result['success']:
            # Return above the now empty pick location before folding the arm.
            approach = next(t for t in self.trace if t['phase'] == 'approach')
            return_joint_pose(self, approach['qpos'], 'return_clearance')
            if preparation is not None:
                # Reuse the validated command, not the settled measurement:
                # physics tracking error can put qpos just outside ctrlrange.
                unfolded = np.asarray(preparation['target']).copy()
                unfolded[5] = approach['qpos'][5]
                return_joint_pose(self, unfolded, 'return_unfolded')
                folded = self.return_pose.copy()
                folded[5] = unfolded[5]
                return_joint_pose(self, folded, 'return_fold')
            return_joint_pose(self, self.return_pose, 'return_start')
            result['return_completed'] = True
            # Release was verified before return; the fixed start pose has a
            # closed gripper, away from the placed cube.
            result['success'] = self.success(require_open_gripper=False)
            result['min_sigma'] = self.min_sigma
            result['max_condition'] = self.max_condition
            result['collision_checks'] = self.collision_checks
        result['initial_pose'] = self.initial_pose
        return result


class MotionRecorder:
    def __init__(self):
        self.rows = []

    def capture(self, task, command, phase):
        d = task.data
        self.rows.append((float(d.time), d.qpos[:6].copy(), d.qvel[:6].copy(),
                          command.copy(), phase, d.body('cube').xpos.copy(),
                          d.body('box').xpos.copy()))

    def save(self, path, task):
        times, state, velocity, action, phase, cube, box = map(np.asarray, zip(*self.rows))
        # Each row is a complete transition, including the final held-action interval.
        next_state = np.vstack([state[1:], task.data.qpos[:6]])
        next_times = np.r_[times[1:], task.data.time]
        arrays = dict(timestamp=times, next_timestamp=next_times,
                      state=state, velocity=velocity, action=action,
                      next_state=next_state, phase=phase,
                      teacher_cube_position=cube, teacher_box_position=box)
        if not all(np.isfinite(v).all() for k, v in arrays.items() if k != 'phase'):
            raise RuntimeError('Nonfinite episode data')
        if not np.all((next_times-times > 0) & (next_times-times <= 1/30 + .002 + 1e-9)):
            raise RuntimeError('Invalid held-action interval')
        if np.any(task.data.warning.number):
            raise RuntimeError('MuJoCo physics warning')
        np.savez_compressed(path, **arrays)
        with np.load(path, allow_pickle=False) as loaded:
            for key, value in arrays.items():
                if not np.array_equal(loaded[key], value):
                    raise RuntimeError(f'Episode reload mismatch: {key}')
        return len(times)


class ViewerClosed(RuntimeError):
    """User stopped collection by closing the viewer."""


@contextmanager
def visible_collection(task, recorder, view='free'):
    import mujoco.viewer

    start = threading.Event()
    def key_callback(key):
        if key == 32:  # Space
            start.set()

    with mujoco.viewer.launch_passive(task.model, task.data,
                                     key_callback=key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.17, .04, .12]
            viewer.cam.distance = .65
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25
            if view == 'front':
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = task.model.camera('front').id
            # Mouse perturbations must not apply external forces to demonstrations.
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
        print('MuJoCo ready. Focus the simulator and press SPACE to start recording. '
              'Close the window to stop.', flush=True)
        while not start.is_set():
            if not viewer.is_running():
                raise ViewerClosed('Viewer closed before collection')
            viewer.sync(state_only=True)
            time.sleep(.02)
        wall_start = time.monotonic()
        phase_before = None
        def capture(current, command, phase):
            nonlocal phase_before
            if not viewer.is_running():
                raise ViewerClosed('Viewer closed during collection; incomplete episode discarded')
            if phase != phase_before:
                print(f'RECORDING | {phase} | sim {current.data.time:.2f}s | '
                      f'{len(recorder.rows)} samples', flush=True)
                phase_before = phase
            # Render actual physics state; do not import interactive controls/perturbations.
            viewer.sync(state_only=True)
            time.sleep(max(0., wall_start + current.data.time - time.monotonic()))
            recorder.capture(current, command, phase)
        task.on_control = capture
        yield


def main():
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
    args = parser.parse_args()
    if args.episodes < 1 or args.max_attempts < args.episodes or not 0 <= args.jitter_mm <= 2:
        parser.error('Require episodes >= 1, max-attempts >= episodes, jitter-mm in [0, 2]')
    if not np.isfinite(args.box_xy).all() or (args.start_pan_deg is not None and not np.isfinite(args.start_pan_deg)):
        parser.error('Box position and starting angle must be finite')
    if args.start_pan_deg is not None and abs(args.start_pan_deg) > 30:
        parser.error('Initial pan is limited to [-30, 30] degrees')
    args.root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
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
    manifest = args.root / 'manifest.json'
    manifest.write_text(json.dumps(report, indent=2) + '\n')
    for attempt in range(args.max_attempts):
        delta = rng.uniform(-args.jitter_mm, args.jitter_mm, 2) / 1000
        delta[1] = 0.  # Preserve robot/cube/box alignment across episodes.
        task = SimulatorTeacher(cube_delta=delta,
                                box_delta=np.asarray(args.box_xy) - [.22, .09],
                                start_pan_deg=args.start_pan_deg,start_pose=args.start_pose)
        recorder = MotionRecorder()
        task.on_control = recorder.capture
        record = {'attempt': attempt, 'cube_delta_m': delta.tolist()}
        report['front_camera_mount'] = task.front_camera_mount
        report['initial_pose'] = task.initial_pose
        try:
            if args.viewer:
                with visible_collection(task, recorder, args.view):
                    result = task.run()
            else:
                result = task.run()
            result['input_source'] = 'privileged_simulator_teacher'
            if not result['success']:
                raise RuntimeError('Physical cube-in-box success criteria failed')
            filename = f'episode_{len(report["episodes"]):06d}.npz'
            frames = recorder.save(args.root / filename, task)
            report['episodes'].append({'file': filename, 'frames': frames, 'attempt': attempt})
            record.update(success=True, result=result)
        except (RuntimeError, ValueError) as error:
            record.update(success=False, error=f'{type(error).__name__}: {error}', trace=task.trace)
        report['attempts'].append(record)
        report['complete'] = len(report['episodes']) == args.episodes
        manifest.write_text(json.dumps(report, indent=2) + '\n')
        print(f'Attempt {attempt}: success={record["success"]}; '
              f'episodes={len(report["episodes"])}/{args.episodes}', flush=True)
        if not record['success']:
            print(record['error'], flush=True)
        if record.get('error', '').startswith('ViewerClosed:'):
            break
        if report['complete']:
            break
    print(f'Manifest: {manifest.resolve()}', flush=True)
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Leader command -> follower control -> measured follower joints -> MuJoCo display."""
import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from .replay_hardware import JointMapping, ModelGuard, MotionRejected
from .display_alignment import DisplayAlignment, capture_alignment, calibration_digest
from .pose_pairs import PosePairs
from .fit_display_mapping import DisplayCandidate
from .floor_probe import FloorProbe
from ..recording.initial_pose import JOINT_NAMES
from ..recording.replay_real import convert_states, display_frame
from ..recording.generate_motion import SimulatorTeacher
from ..pick_place import ROOT


KEYS = [n+'.pos' for n in JOINT_NAMES]


def vector(values):
    q = np.array([values[k] for k in KEYS], float)
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite joint feedback')
    return q


def relative_target(leader, leader_anchor, follower_anchor, dt):
    """Calibrated degrees on arms, normalized aperture on gripper; no jumps/clipping."""
    delta = np.asarray(leader)-np.asarray(leader_anchor)
    if np.max(np.abs(delta[:5])) > np.rad2deg(.5)*dt:
        raise MotionRejected('Leader movement exceeds 0.5 rad/s; pause and re-arm')
    if abs(delta[5]) > 100*dt:
        raise MotionRejected('Leader gripper movement exceeds 100 units/s')
    goal = np.asarray(follower_anchor)+delta
    if not 0 <= goal[5] <= 100:
        raise MotionRejected('Relative gripper target outside 0..100; pause and re-arm')
    return goal


def preflight(args):
    """Check files and mapping without importing drivers or opening serial ports."""
    follower_only = getattr(args, 'follower_only', False)
    display_alignment = getattr(args, 'display_alignment', None)
    align_initial = getattr(args, 'align_initial', None)
    pose_pairs = getattr(args, 'pose_pairs', None)
    candidate_path = getattr(args, 'display_candidate', None)
    floor_path = getattr(args, 'floor_samples', None)
    if getattr(args,'independent_validation',False) and (not pose_pairs or not candidate_path or args.execute):
        raise ValueError('--independent-validation requires display-candidate pose-pairs observation')
    if floor_path:
        if args.execute or not follower_only or not candidate_path or pose_pairs or not getattr(args,'bare_fingers',False):
            raise ValueError('--floor-samples requires follower-only bare-fingers display-candidate without pose-pairs or control')
        if floor_path.exists():raise ValueError('Floor sample output exists; choose a new path')
    if getattr(args, 'bare_fingers', False) and (args.execute or not follower_only):
        raise ValueError('--bare-fingers is follower-only read-only visualization')
    if candidate_path:
        if (args.execute or not follower_only or args.mapping or display_alignment or align_initial
                or getattr(args, 'inspect_calibration', False)):
            raise ValueError('--display-candidate requires follower-only observation without other mappings')
        DisplayCandidate(json.loads(candidate_path.read_text()))
    if pose_pairs:
        if args.execute or not follower_only or not (display_alignment or align_initial or candidate_path) or getattr(args, 'inspect_calibration', False):
            raise ValueError('--pose-pairs requires --follower-only and --display-alignment or --align-initial with matching calibration; no --execute/--inspect-calibration')
        if pose_pairs.exists():
            raise ValueError('Pose-pair output already exists; select a new path')
    if display_alignment or align_initial:
        if args.execute or args.mapping:
            raise ValueError('Initial display alignment cannot be used with --execute or --mapping')
        if display_alignment and align_initial:
            raise ValueError('Choose --align-initial to capture OR --display-alignment to reuse')
        for path in [display_alignment, align_initial]:
            if path and not path.is_file():
                raise ValueError(f'Alignment/profile file does not exist: {path}')
    if getattr(args, 'inspect_calibration', False) and args.execute:
        raise ValueError('--inspect-calibration is read-only diagnostics; remove --execute')
    if follower_only and args.execute:
        raise ValueError('--follower-only is observation only; remove --execute')
    if not follower_only and args.leader_port == args.follower_port:
        raise ValueError('Leader and follower require separate ports')
    for robot_id in [args.leader_id, args.follower_id]:
        if not robot_id or Path(robot_id).name != robot_id or robot_id in {'.', '..'}:
            raise ValueError('Robot IDs must be calibration names, not paths')
    if args.mapping and not args.mapping.is_file():
        raise ValueError(f'Measured mapping file does not exist: {args.mapping}. '
                         'See docs/leader_follower_mujoco.md; the unverified template cannot enable control.')
    mapping = JointMapping(json.loads(args.mapping.read_text())) if args.mapping else None
    cache = Path.home()/'.cache/huggingface/lerobot/calibration'
    leader_cal = cache/'teleoperators/so_leader'/f'{args.leader_id}.json'
    follower_cal = cache/'robots/so_follower'/f'{args.follower_id}.json'
    for p in ([follower_cal] if follower_only else [leader_cal, follower_cal]):
        if not p.is_file():
            raise ValueError(f'Existing calibration required: {p}')
    if args.execute:
        if mapping is None:
            raise ValueError('--execute requires --mapping with measured verified mapping')
        mapping.require_verified(follower_cal, args.follower_id)
    return mapping, leader_cal, follower_cal


def run(args, report):
    mapping, leader_cal, follower_cal = preflight(args)
    report['preflight_passed'] = True
    report['mapping_verified'] = bool(args.execute)
    report['coordinate_interpretation'] = 'configured_mapping' if mapping else 'approximate_degrees_gripper_100deg'
    if args.check:
        return
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    import mujoco.viewer
    leader = None if getattr(args, 'follower_only', False) else SO101Leader(
        SO101LeaderConfig(port=args.leader_port, id=args.leader_id,
        calibration_dir=leader_cal.parent, use_degrees=True))
    follower = SO101Follower(SO101FollowerConfig(port=args.follower_port, id=args.follower_id,
        calibration_dir=follower_cal.parent, use_degrees=True, cameras={},
        disable_torque_on_disconnect=False, max_relative_target=None))
    task = SimulatorTeacher(start_pose='zero')
    if getattr(args, 'bare_fingers', False):
        # Local visualization instance only; physics is OFF in observation mode.
        # Keep geometry/mass/contact parameters unchanged for reproducibility.
        for name in ['fixed_pad','moving_pad']:
            task.model.geom(name).rgba[3] = 0
        report['finger_visualization'] = 'bare_fingers_added_pads_hidden_physics_off'
    for n in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        task.model.geom(n).rgba[3] = 0
    actual_guard = ModelGuard() if args.execute else None
    command_guard = ModelGuard() if args.execute else None
    events = SimpleQueue()
    active = False
    calibration_mismatch = False
    try:
        # Avoid connect()/configure(): these can calibrate, change PID and torque.
        for device in [d for d in [leader, follower] if d is not None]:
            device.bus.connect()
            report['hardware_was_connected'] = True
            matches = device.is_calibrated
            if not matches:
                if not getattr(args, 'inspect_calibration', False):
                    raise ValueError(f'Cached calibration does not match {device}')
                calibration_mismatch = True
                report.setdefault('calibration_diagnostics', {})[str(device)] = {
                    'matches_cache': False,
                    'cached': {n: asdict(c) for n, c in device.bus.calibration.items()},
                    'motor_readback': {n: asdict(c) for n, c in device.bus.read_calibration().items()}}
                print(f'CALIBRATION MISMATCH: {device}; read-only cached coordinate preview, not verified joint angles.', flush=True)
        report['calibration_mismatch'] = calibration_mismatch
        report['hardware_connected'] = True
        alignment = None
        display_candidate = None
        if getattr(args, 'display_candidate', None):
            display_candidate = DisplayCandidate(json.loads(args.display_candidate.read_text()))
            motor_calibration = {n: asdict(c) for n,c in follower.bus.read_calibration().items()}
            display_candidate.check_context(follower_cal, calibration_digest(motor_calibration))
            report['display_candidate'] = str(args.display_candidate)
            report['coordinate_interpretation'] = 'display_only_affine_candidate_unverified'
            report['initial_torque_state'] = follower.bus.sync_read('Torque_Enable', normalize=False)
            if any(int(v) != 0 for v in report['initial_torque_state'].values()):
                raise ValueError('Manual display validation requires torque already OFF')
        if getattr(args, 'align_initial', None) or getattr(args, 'display_alignment', None):
            motor_calibration = {n: asdict(c) for n, c in follower.bus.read_calibration().items()}
            if getattr(args, 'align_initial', None):
                samples = []
                for _ in range(10):
                    samples.append(vector(follower.get_observation()))
                    time.sleep(.05)
                alignment = capture_alignment(samples, args.align_initial, follower_cal,
                    args.follower_id, args.follower_port, motor_calibration)
                args.save_alignment.parent.mkdir(parents=True, exist_ok=True)
                if args.save_alignment.exists():
                    raise ValueError(f'Alignment already exists; choose a new --save-alignment path: {args.save_alignment}')
                args.save_alignment.write_text(json.dumps(alignment.data,indent=2)+'\n')
                report['captured_display_alignment'] = str(args.save_alignment)
                print(f'Initial-pose display alignment saved: {args.save_alignment}',flush=True)
            else:
                alignment = DisplayAlignment(json.loads(args.display_alignment.read_text()))
                alignment.check_context(args.follower_id, follower_cal, calibration_digest(motor_calibration))
            report['coordinate_interpretation'] = 'single_initial_pose_display_alignment_unverified'
            report['display_alignment'] = alignment.data
        if args.execute:
            modes = follower.bus.sync_read('Operating_Mode', normalize=False)
            if any(int(v) != 0 for v in modes.values()):
                raise ValueError('Follower must already be configured in position mode')
        pairs = None
        floor_probe = None
        if getattr(args,'floor_samples',None):
            floor_probe=FloorProbe(args.floor_samples,{
                'candidate':str(args.display_candidate),
                'calibration_sha256':display_candidate.data['calibration_sha256'],
                'motor_readback_sha256':display_candidate.data['motor_readback_sha256'],
                'frame':'robot_base','expected_tabletop_z_m':-.01})
            report['floor_sample_file']=str(args.floor_samples)
        history = deque(maxlen=10)
        if getattr(args, 'pose_pairs', None):
            if any(int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()):
                raise ValueError('Pose measurement requires follower torque already OFF; no torque changes are made by this tool')
            pairs = PosePairs(args.pose_pairs, {'robot_id':args.follower_id,
                'cached_calibration_sha256':display_candidate.data['calibration_sha256'] if display_candidate else alignment.data['cached_calibration_sha256'],
                'motor_readback_sha256':display_candidate.data['motor_readback_sha256'] if display_candidate else alignment.data['motor_readback_sha256'],
                'starting_display_alignment':str(args.display_candidate if display_candidate else args.display_alignment or args.save_alignment)},
                real_bounds=[j['observed_real_range'] for j in display_candidate.data['joints']]
                if getattr(args, 'independent_validation', False) else None)
            pairs.document['metadata']['finger_visualization'] = 'bare_fingers_added_pads_hidden' if getattr(args,'bare_fingers',False) else 'teacher_added_pads'
            if getattr(args,'independent_validation',False):
                pairs.document['metadata']['purpose']='independent_validation'
                pairs.status='C: freeze NEW pose; 1..6 then F9: review each; F7/F8: correct; ENTER: save validation'
            pairs._write()
            report['pose_pair_file'] = str(args.pose_pairs)
        with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [.17, 0, .15]
                viewer.cam.distance = .72
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -25
            print('Follower feedback mirror ready. SPACE arm/pause (--execute only). Close window to stop.', flush=True)
            previous_tick = time.monotonic()
            started = previous_tick
            while viewer.is_running():
                tick = time.monotonic()
                dt = tick-previous_tick
                if active and dt > .15:
                    raise MotionRejected('Control scheduling gap exceeds 150ms')
                lq = vector(leader.get_action()) if leader is not None else None
                fq = vector(follower.get_observation())
                history.append(fq.copy())
                if time.monotonic()-tick > .1:
                    raise MotionRejected('Feedback read exceeds 100ms')
                # Pre-command read is needed for start alignment, tracking and path guards.
                # The displayed feedback is read AGAIN after each actual motor command.
                sim = alignment.convert(fq) if alignment else mapping.inverse(fq) if mapping else convert_states(fq[None, :])[0]
                candidate_warning = ''
                if display_candidate is not None:
                    sim = display_candidate.convert(fq)
                    candidate_warning = display_candidate.range_warning(fq)
                    bounds = np.array([task.model.joint(n).range for n in JOINT_NAMES])
                    bad = np.flatnonzero((sim<bounds[:,0]) | (sim>bounds[:,1]))
                    if len(bad):
                        candidate_warning += ' MODEL LIMIT: '+', '.join(JOINT_NAMES[i] for i in bad)
                    report['last_candidate_warning'] = candidate_warning
                if args.execute:
                    actual_guard.check(sim, 'teleop')
                toggle = False
                while True:
                    try:
                        key = events.get_nowait()
                        if floor_probe is not None and key==67:
                            try:
                                if any(follower.bus.sync_read('Torque_Enable',normalize=False).values()):
                                    raise ValueError('Torque ON; no contact sampling')
                                floor_probe.capture(task.model,task.data,list(history),sim,candidate_warning)
                                report['floor_samples_saved']=len(floor_probe.document['samples'])
                            except ValueError as exc:floor_probe.status=str(exc)
                        if pairs is not None:
                            try:
                                if key == 67 and any(int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()):
                                    raise ValueError('Torque is ON; stop external controller before manual measurement')
                                pairs.handle(key,list(history),sim,np.array([task.model.joint(n).range for n in JOINT_NAMES]))
                            except ValueError as exc:
                                pairs.status = str(exc)
                        if key == 32:
                            toggle = not toggle
                    except Empty:
                        break
                if toggle and args.execute:
                    active = not active
                    if active:
                        for _ in range(2):
                            time.sleep(.05)
                            stationary = vector(follower.get_observation())
                            stationary_sim = mapping.inverse(stationary)
                            if np.max(np.abs(stationary_sim[:5]-sim[:5])) > .005:
                                raise MotionRejected('Follower moving before activation; no new goals sent')
                        fq = stationary
                        sim = stationary_sim
                        actual_guard.check(sim, 'teleop')
                        lq = vector(leader.get_action())
                        tick = time.monotonic()
                        dt = 1/30
                        # Anchor both arms at activation: no automatic posture matching.
                        leader_previous = lq.copy()
                        target_previous = fq.copy()
                        command_guard.check(sim, 'teleop')
                        follower.send_action(dict(zip(KEYS, fq.tolist())))
                        report['commands_sent'] += 1
                        follower.bus.enable_torque()
                        leader.bus.disable_torque()
                if active:
                    current_target_sim = mapping.inverse(target_previous)
                    if np.max(np.abs(sim[:5]-current_target_sim[:5])) > .08:
                        raise MotionRejected('Follower tracking error exceeds 0.08 rad')
                    target = relative_target(lq, leader_previous, target_previous, min(dt, 1/30))
                    target_sim = mapping.inverse(target)
                    actual_guard.task.guard_segment(sim[:5], target_sim[:5])
                    command_guard.check(target_sim, 'teleop')
                    if time.monotonic()-tick > .1:
                        raise MotionRejected('Control calculation exceeds 100ms')
                    follower.send_action(dict(zip(KEYS, target.tolist())))
                    report['commands_sent'] += 1
                    target_previous = target
                    leader_previous = lq
                    # Never display the leader or requested target as measured motion.
                    fq = vector(follower.get_observation())
                    if time.monotonic()-tick > .1:
                        raise MotionRejected('Post-command feedback/control exceeds 100ms')
                    sim = mapping.inverse(fq)
                    actual_guard.check(sim, 'teleop')
                    if np.max(np.abs(sim[:5]-target_sim[:5])) > .08:
                        raise MotionRejected('Post-command follower tracking error exceeds 0.08 rad')
                    report['post_command_feedback_reads'] += 1
                with viewer.lock():
                    displayed = pairs.sim if pairs is not None and pairs.editing else sim
                    display_frame(task, displayed, tick-started)
                report['last_follower_state'] = fq.tolist()
                report['last_displayed_qpos_rad'] = displayed.tolist()
                report['display_mode'] = 'operator_adjusted_reference' if pairs is not None and pairs.editing else 'measured_follower_conversion'
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'FOLLOWER FEEDBACK\nMode\nCoordinates\nControls\nJoints\nReal (deg / grip units)\nModel (deg)\nPose measurement\nInstructions',
                    f'Live measured joints | physics OFF\n{"ACTIVE relative teleop" if active else "OBSERVE / PAUSED"}\n'
                    f'{"AFFINE CANDIDATE: display only, UNVERIFIED" if display_candidate else "Initial pose aligned; sign/scale UNVERIFIED" if alignment else "Verified mapping" if args.execute else "Configured mapping (unverified)" if mapping else "Approximate degrees + gripper 0..100 -> 0..100deg"}\n'
                    f'{"CALIBRATION MISMATCH: read-only, cached angles unverified" if calibration_mismatch else "SPACE arm/pause | close window stop"}\n'
                    'pan, lift, elbow, wrist_flex, wrist_roll, gripper\n'
                    + ', '.join(f'{v:.1f}' for v in fq) + '\n'
                    + ', '.join(f'{v:.1f}' for v in np.rad2deg(displayed)) + '\n'
                    + (pairs.panel(fq) if pairs is not None else floor_probe.panel() if floor_probe else 'Inactive\n'+(candidate_warning or 'Live follower feedback display')))])
                if pairs is not None:
                    report['saved_pose_pairs'] = len(pairs.document['paired_joint_samples'])
                viewer.sync(state_only=True)
                report['frames'] += 1
                previous_tick = tick
                time.sleep(max(0, 1/30-(time.monotonic()-tick)))
    finally:
        try:
            if follower.bus.is_connected:
                follower.bus.disconnect(disable_torque=False)
        finally:
            try:
                if leader is not None and leader.bus.is_connected:
                    leader.bus.disconnect(disable_torque=False)
            finally:
                report['hardware_connected'] = bool(follower.bus.is_connected or (leader is not None and leader.bus.is_connected))
                report['exit_policy'] = 'Follower retains last goal and torque; leader torque remains disabled if teleoperation was armed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leader-port', default='/dev/ttyACM0')
    parser.add_argument('--follower-port', default='/dev/ttyACM1')
    parser.add_argument('--leader-id', default='my_leader_arm')
    parser.add_argument('--follower-id', default='my_follower_arm')
    parser.add_argument('--mapping', type=Path)
    parser.add_argument('--display-candidate', type=Path, help='Unverified affine candidate for follower-only read-only visualization/capture; no control')
    parser.add_argument('--align-initial', type=Path, help='Capture current real pose as a read-only display anchor for this simulation initial profile')
    parser.add_argument('--save-alignment', type=Path, default=ROOT/'context/follower_display_alignment.json')
    parser.add_argument('--display-alignment', type=Path, help='Reuse saved initial-pose display alignment (read-only)')
    parser.add_argument('--pose-pairs', type=Path, help='Save independent operator-matched pose pairs to a NEW file; read-only follower with torque already off')
    parser.add_argument('--execute', action='store_true', help='Enable guarded follower control with SPACE')
    parser.add_argument('--follower-only', action='store_true', help='Observe only follower; no leader connection or motor commands')
    parser.add_argument('--bare-fingers', action='store_true', help='Hide added contact pads in the read-only display instance; physics model unchanged')
    parser.add_argument('--floor-samples',type=Path,help='C saves operator-contact bare finger surface coordinates; read-only, no automatic floor update')
    parser.add_argument('--independent-validation',action='store_true',help='Separate visual validation captures: F9 confirms each of six joints; no refitting')
    parser.add_argument('--inspect-calibration', action='store_true', help='Read-only diagnostics despite calibration mismatch; displayed cached angles are unverified')
    parser.add_argument('--check', action='store_true', help='Check calibration/mapping files only; no ports or GUI opened')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = {'created_at': datetime.now().isoformat(), 'mode': 'teleop' if args.execute else 'observe_only',
              'hardware_connected': False, 'hardware_was_connected': False, 'hardware_control_verified': False,
              'pipeline': 'leader -> guarded follower command -> post-command follower feedback -> coordinate conversion -> MuJoCo follower display',
              'control_mode': 'relative joint changes from activation anchors',
              'follower_only': args.follower_only,
              'check_only': args.check, 'commands_sent': 0, 'post_command_feedback_reads': 0,
              'frames': 0, 'physics_steps': 0, 'completed': False}
    try:
        run(args, report)
        report['completed'] = True
    except KeyboardInterrupt:
        report['error'] = 'Interrupted'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    output = args.report or Path('artifacts/control')/f'teleop_mujoco_{datetime.now():%Y%m%d_%H%M%S}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['completed']:
        raise SystemExit(1)

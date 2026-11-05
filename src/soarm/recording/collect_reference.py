"""Collect actual MuJoCo movements and two videos in the user's LeRobot v3 format."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .generate_motion import SimulatorTeacher, ViewerClosed, visible_collection
from .reference_episode import (ReferenceEpisode, create_reference_dataset,
                                reference_schema, validate_reference_dataset)
from ..vision import Cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('so101_task001_20261104_111247'))
    parser.add_argument('--root', type=Path, default=Path('data/episodes/so101_sim_'
                        + datetime.now().strftime('%Y%m%d_%H%M%S')))
    parser.add_argument('--repo-id', default='local/so101_sim_dual_camera')
    parser.add_argument('--episodes', type=int, default=1, help='Requested successful episodes')
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--box-xy', type=float, nargs=2, default=[.32,0.])
    parser.add_argument('--start-pose', choices=['real','zero'], default='real')
    parser.add_argument('--start-pan-deg', type=float, default=None)
    parser.add_argument('--jitter-mm', type=float, default=0.)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--view', choices=['free','front'], default='front')
    args = parser.parse_args()
    if args.episodes < 1 or args.max_attempts < args.episodes:
        parser.error('Require 1 <= episodes <= max-attempts')
    if (not 0 <= args.jitter_mm <= 2 or not np.isfinite(args.box_xy).all()
            or (args.start_pan_deg is not None and not -30 <= args.start_pan_deg <= 30)):
        parser.error('Invalid box position, jitter [0,2] mm or start pan [-30,30] degrees')
    reference, _ = reference_schema(args.reference)
    args.root.mkdir(parents=True, exist_ok=False)
    datasets = {}
    counts = {'accepted':0,'rejected':0}
    report = {
        'created_at':datetime.now(timezone.utc).isoformat(),
        'reference':str(args.reference.resolve()),
        'reference_info_sha256':hashlib.sha256((args.reference/'meta/info.json').read_bytes()).hexdigest(),
        'reference_summary':{'episodes':reference['total_episodes'],'frames':reference['total_frames'],
                             'version':reference['codebase_version'],'fps':reference['fps']},
        'source':'privileged_simulator_teacher','units':'arm_rad_gripper_rad',
        'real_dataset_unit_equivalence_verified':False,
        'action_semantics':'joint_position_targets_next_control_interval',
        'task':'Pick up the cube and place it inside the box',
        'box_xy_m':args.box_xy,'start_pan_deg':args.start_pan_deg,'seed':args.seed,
        'cube_support':'table directly; no pick riser',
        'cameras':['front','wrist'],'camera_shape':[480,640,3],
        'training_contract_created':False,'attempts':[],'complete':False,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__),Path(__file__).with_name('reference_episode.py'),
                                   Path(__file__).with_name('generate_motion.py')]},
        'temporary_png_compression':1,
        'policy':'Only physically successful trials in accepted/; failed or rejected trials in rejected/ for diagnostics only',
    }
    manifest = args.root/'collection_manifest.json'
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    rng = np.random.default_rng(args.seed)
    try:
        for attempt in range(args.max_attempts):
            delta = [rng.uniform(-args.jitter_mm,args.jitter_mm)/1000,0.]
            task = SimulatorTeacher(cube_delta=delta,box_delta=np.asarray(args.box_xy)-[.22,.09],
                                    start_pan_deg=args.start_pan_deg,start_pose=args.start_pose)
            report['front_camera_mount'] = task.front_camera_mount
            report['initial_pose'] = task.initial_pose
            item = {'attempt':attempt,'cube_delta_m':delta,'success':False}
            print(f'Attempt {attempt}: recording front + wrist RGB 640x480 at 30 Hz',flush=True)
            with tempfile.TemporaryDirectory(prefix='frames_', dir=args.root) as temp:
                cameras = Cameras(task,640,480)
                recorder = ReferenceEpisode(cameras,Path(temp)/'frames')
                contact_guard = task.after_step
                def after_step(current, phase):
                    contact_guard(current,phase)
                    recorder.after_step(current,phase)
                task.after_step = after_step
                task.on_control = recorder.capture
                try:
                    if args.viewer:
                        with visible_collection(task,recorder,args.view):
                            result = task.run()
                    else:
                        result = task.run()
                    item['success'] = result['success'] is True
                    item['result'] = result
                    item['result']['input_source'] = 'privileged_simulator_teacher'
                    if not item['success']:
                        item['error'] = 'Physical cube-in-box success criteria failed'
                except (RuntimeError,ValueError) as error:
                    item['error'] = f'{type(error).__name__}: {error}'
                    item['trace'] = task.trace
                finally:
                    cameras.close()
                if len(recorder.rows) >= 2:
                    category = 'accepted' if item['success'] else 'rejected'
                    root = args.root/category
                    repo_id = args.repo_id+'_'+category
                    if category not in datasets:
                        datasets[category] = create_reference_dataset(root,repo_id,args.reference)
                        (root/'simulation').mkdir()
                    episode = counts[category]
                    sidecar = root/'simulation'/f'episode_{episode:06d}.npz'
                    proof = recorder.export(datasets[category],report['task'],sidecar)
                    item.update(category=category,episode_index=episode,recording=proof,
                                trainable_success=item['success'])
                    counts[category] += 1
            report['attempts'].append(item)
            report['counts'] = counts.copy()
            report['complete'] = counts['accepted'] >= args.episodes
            manifest.write_text(json.dumps(report,indent=2)+'\n')
            print(f'Attempt {attempt}: success={item["success"]}; '
                  f'accepted={counts["accepted"]}; rejected={counts["rejected"]}',flush=True)
            if report['complete'] or item.get('error','').startswith('ViewerClosed:'):
                break
    finally:
        for dataset in datasets.values():
            dataset.finalize()
    report['validation'] = {}
    for category in datasets:
        root = args.root/category
        try:
            report['validation'][category] = validate_reference_dataset(root,args.repo_id+'_'+category,args.reference)
        except (ValueError,RuntimeError,OSError) as error:
            report['validation'][category] = {'passed':False,'error':f'{type(error).__name__}: {error}'}
            manifest.write_text(json.dumps(report,indent=2)+'\n')
            raise
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Collection manifest: {manifest.resolve()}',flush=True)
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

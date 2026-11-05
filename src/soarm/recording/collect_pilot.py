"""Collect a successful dual-camera pilot batch using isolated simulator processes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .reference_episode import validate_reference_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--max-attempts',type=int,default=75)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=110400)
    parser.add_argument('--start-pose',choices=['real','zero'],default='real')
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('so101_task001_20261104_111247'))
    args = parser.parse_args()
    if not 1 <= args.episodes <= args.max_attempts or not 1 <= args.workers <= 4:
        parser.error('Require 1 <= episodes <= max-attempts and workers in [1,4]')
    args.root.mkdir(parents=True,exist_ok=False)
    jobs = args.root/'attempts';jobs.mkdir()
    repo_root = Path(__file__).resolve().parents[3]
    report = {
        'created_at':datetime.now(timezone.utc).isoformat(),
        'requested_successes':args.episodes,'max_attempts':args.max_attempts,
        'workers':args.workers,'seed':args.seed,'source':'privileged_simulator_teacher',
        'start_pose':args.start_pose,
        'camera_keys':['front','wrist'],'resolution_wh':[640,480],'fps':30,
        'cube_on_floor':True,'cube_base_xyz_m':[.22,0,.0125],
        'box_xyz_m':[.32,0,.03],'cube_x_jitter_mm':1,
        'lectures':{'Day2':[12,19,22,25,30],'Day4':[18,20]},
        'units':'MuJoCo radians; not real calibrated motor coordinates',
        'training_started':False,'live_vision_verified':False,
        'source_sha256':{str(p.relative_to(repo_root)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__),repo_root/'src/soarm/recording/generate_motion.py',
                                   repo_root/'src/soarm/recording/collect_reference.py',
                                   repo_root/'src/soarm/recording/reference_episode.py',
                                   repo_root/'src/soarm/pick_place.py',
                                   repo_root/'src/soarm/control/vision_expert.py']},
        'attempts':[],'accepted':0,'complete':False,
    }
    manifest = args.root/'pilot_manifest.json'
    def save():
        manifest.write_text(json.dumps(report,indent=2)+'\n')
    save()
    running = {};next_attempt = 0;accepted = []
    try:
        while running or (len(accepted)<args.episodes and next_attempt<args.max_attempts):
            while (len(running)<args.workers and next_attempt<args.max_attempts
                   and len(accepted)+len(running)<args.episodes):
                index = next_attempt;next_attempt += 1
                root = jobs/f'attempt_{index:04d}'
                log = (jobs/f'attempt_{index:04d}.log').open('w')
                cmd = [sys.executable,'-u',str(repo_root/'scripts/collect_reference_sim.py'),
                       '--episodes','1','--max-attempts','1','--jitter-mm','1',
                       '--start-pose',args.start_pose,
                       '--seed',str(args.seed+index),'--root',str(root),
                       '--reference',str(args.reference),
                       '--repo-id',f'local/so101_pilot_attempt_{index:04d}']
                proc = subprocess.Popen(cmd,cwd=repo_root,stdout=log,stderr=subprocess.STDOUT)
                running[index] = (proc,log,root)
            for index,(proc,log,root) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close();del running[index]
                entry = {'attempt':index,'seed':args.seed+index,'exit_code':code,
                         'root':str(root),'log':str(jobs/f'attempt_{index:04d}.log')}
                p = root/'collection_manifest.json'
                if p.exists():
                    child = json.loads(p.read_text())
                    entry['counts'] = child.get('counts',{})
                    entry['errors'] = [a.get('error') for a in child.get('attempts',[]) if a.get('error')]
                    valid = child.get('validation',{}).get('accepted',{}).get('passed')
                    if code==0 and child.get('counts',{}).get('accepted')==1 and valid is True:
                        accepted.append((index,root/'accepted'))
                        entry['accepted'] = True
                report['attempts'].append(entry);report['accepted'] = len(accepted);save()
                print(f'Pilot: {len(accepted)}/{args.episodes} successful episodes; '
                      f'{len(report["attempts"])} attempts finished; {len(running)} running',flush=True)
            if running:
                time.sleep(1)
    finally:
        for proc,log,root in running.values():
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
            log.close()
    if len(accepted)!=args.episodes:
        report['failure'] = 'Insufficient successful validated episodes; individual attempts preserved'
        save();raise SystemExit(1)
    accepted.sort()
    from lerobot.datasets import aggregate_datasets
    target = args.root/'dataset';repo_id = 'local/so101_sim_pilot50'
    print('Aggregating validated successful episodes...',flush=True)
    aggregate_datasets(
        repo_ids=[f'local/so101_pilot_attempt_{i:04d}_accepted' for i,_ in accepted],
        roots=[p for _,p in accepted],aggr_repo_id=repo_id,aggr_root=target,
        concatenate_videos=False,concatenate_data=False)
    (target/'simulation').mkdir()
    report['episode_provenance'] = []
    for episode,(index,root) in enumerate(accepted):
        shutil.copy2(root/'simulation/episode_000000.npz',target/'simulation'/f'episode_{episode:06d}.npz')
        report['episode_provenance'].append({'episode':episode,'attempt':index,'source':str(root)})
    save()
    print('Validating merged table, videos and LeRobot readback...',flush=True)
    report['validation'] = validate_reference_dataset(target,repo_id,args.reference)
    report['dataset'] = str(target);report['repo_id'] = repo_id
    report['complete'] = True;save()
    print(f'Completed {len(accepted)} successful episodes: {target.resolve()}',flush=True)


if __name__ == '__main__':
    main()

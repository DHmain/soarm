"""Collect successful live-YOLO simulation demonstrations only after explicit validation gates."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT,require_cuda
from soarm.control.validate_vision import run_trial,pipeline_hashes
from soarm.perception.observer import ENVIRONMENT_FEATURE_NAMES
from soarm.recording.episode import create_dataset
from soarm.recording.validate_dataset import validate
import numpy as np


def gates(weights):
    w_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
    positions=json.loads((ROOT/'artifacts/perception/latest_positions.json').read_text())
    pose_report=json.loads((ROOT/positions['report']).read_text())
    if pose_report['mode']!='live' or not pose_report['summary']['passed'] or pose_report['checkpoint_sha256']!=w_hash:
        raise ValueError('First pass live GPU position validation with this checkpoint')
    summary=pose_report['summary']
    if summary['groups']['front_cube']['expected']<30 or summary['groups']['front_box']['expected']<30 or summary['xy_tolerance_m']>.004 or summary['z_tolerance_m']>.002:
        raise ValueError('Require 30-scene live position validation at <=4mm XY and <=2mm Z')
    for path,digest in pose_report['source_hashes'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:raise ValueError('Position validation source has changed; revalidate')
    pointer=json.loads((ROOT/'artifacts/control/latest_live_vision.json').read_text())
    report=json.loads((ROOT/pointer['report']).read_text())
    if not report['passed'] or report['trials']<3 or report['checkpoint_sha256']!=w_hash or not all(r.get('input_source')=='official_ultralytics_cuda' for r in report['results']):
        raise ValueError('First pass at least three live vision-controlled trials')
    if report['pipeline_hashes']!=pipeline_hashes():raise ValueError('Controller code changed; rerun live control validation')
    return {'positions':positions['report'],'control':pointer['report'],'weights_sha256':w_hash}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=10);p.add_argument('--max-attempts',type=int,default=30)
    p.add_argument('--root',type=Path,default=ROOT/'data/episodes/cube_box_v1')
    p.add_argument('--repo-id',default='local/so101_cube_box_v1');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--weights',type=Path)
    a=p.parse_args();a.root=a.root.resolve()
    if a.episodes<1 or a.max_attempts<a.episodes:p.error('Require positive episodes and max-attempts >= episodes')
    if a.root.exists():p.error('Dataset root exists; no implicit overwrite/resume. Choose a new root.')
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    require_cuda();gate_evidence=gates(a.weights)
    rng=np.random.default_rng(a.seed)
    out=ROOT/'artifacts/control'/datetime.datetime.now().strftime('collection_%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    from soarm.progress import update_phase,write_json
    update_phase('V06','in_progress',[],['Collecting only successful live-vision trials; data not yet validated'])
    attempts=[];accepted=[];dataset=None
    try:
        for i in range(a.max_attempts):
            cube_delta=rng.uniform(-.002,.002,2);box_delta=rng.uniform(-.001,.001,2)
            result,buffer=run_trial(a.weights,cube_delta,box_delta,record=True,artifact_dir=out/f'attempt_{i:03d}')
            result.update(attempt=i,cube_initial_delta_m=cube_delta.tolist(),box_initial_delta_m=box_delta.tolist())
            if result['success']:
                if dataset is None:dataset=create_dataset(a.root,a.repo_id)
                proof=buffer.export(dataset,result);accepted.append({'attempt':i,'recording':proof})
                print(f'Accepted {len(accepted)}/{a.episodes} (attempt {i+1})',flush=True)
            else:print(f'Rejected attempt {i+1}: {result.get("error","physical success predicate failed")}',flush=True)
            attempts.append(result)
            (out/'attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
            del buffer
            if len(accepted)==a.episodes:break
    except BaseException as error:
        update_phase('V06','implemented_unverified',[str(out.relative_to(ROOT))],[str(error),'Any partial dataset lacks a validated training contract'])
        raise
    finally:
        if dataset is not None:dataset.finalize()
    if len(accepted)<a.episodes:
        update_phase('V06','implemented_unverified',[str((out/'attempts.json').relative_to(ROOT))],['Insufficient successful episodes; no validated training contract'])
        raise RuntimeError(f'Only {len(accepted)} of {a.episodes} successful episodes collected; partial dataset has no training contract')
    validation=validate(a.root,a.repo_id)
    contract={'schema_version':1,'fps':30,'perception_source':'image_estimates','box_pose_source':'front_image_estimate',
              'synchronization_verified':validation['passed'],'action_semantics':'joint_position_targets_next_control_interval',
              'units':'arm_rad_gripper_rad','environment_feature_names':ENVIRONMENT_FEATURE_NAMES,
              'validation_report':'validation_report.json','gate_evidence':gate_evidence,
              'input_mode':'simulated RGB-D + official CUDA YOLO + known red/blue geometry',
              'environment_feature_note':'Last visual measurements retained with explicit age and validity masks; not dense YOLO inference at 30Hz',
              'hold_verification':accepted,'seed':a.seed,'limits':'Small XY variations, fixed initial object yaw; no hardware transfer claim'}
    (a.root/'training_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    (a.root/'collection_manifest.json').write_text(json.dumps({'root':str(a.root),'repo_id':a.repo_id,'accepted':accepted,'gate_evidence':gate_evidence,'attempts_report':str((out/'attempts.json').relative_to(ROOT))},indent=2)+'\n')
    (ROOT/'artifacts/control/latest_simulation_dataset.json').write_text(json.dumps({'root':str(a.root.relative_to(ROOT)),'repo_id':a.repo_id,'episodes':len(accepted),'validated':True},indent=2)+'\n')
    update_phase('V06','verified',[str(a.root/'training_contract.json'),str(a.root/'validation_report.json')],['Ten-episode pilot only; larger-scale robustness remains unverified'])
    state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
    state['collection_boundary'].update(status='simulation_action_dataset_validated',dataset_created=True,simulation_episodes=len(accepted),validation_rollouts_only=False)
    state['training_extension']['simulation_dataset']={'root':str(a.root),'repo_id':a.repo_id,'episodes':len(accepted)}
    write_json(state_path,state)
    print(f'Validated dataset ready for ACT: {a.root}',flush=True)

if __name__=='__main__':main()

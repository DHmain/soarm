# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Collect successful live-YOLO simulation demonstrations only after explicit validation gates."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT,require_cuda
from soarm.control.validate_vision import run_trial,pipeline_hashes
from soarm.perception.observer import ENVIRONMENT_FEATURE_NAMES
from soarm.recording.episode import create_dataset
from soarm.recording.validate_dataset import validate
import numpy as np


# === 처리 단위: gates ===
# 입력: weights
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/collect.py, tests/test_vision_recording.py
def gates(weights,task_mode="cube_box"):
    # 값 준비/갱신: hashlib, weights → w_hash. 다음 사용: if pose_report['mode'] != 'live' or not pose_report['summary']['passed'] or pose_report['checkpoint_sha256'] != w_hash: 에 전달됩니다.
    w_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
    # 값 준비/갱신: ROOT, json → positions. 다음 사용: pose_report = json.loads((ROOT / positions['report']).read_text()) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/perception/latest_positions.json' → 나눕니다.
    positions=json.loads((ROOT/'artifacts/perception'/('latest_grasp_positions.json' if task_mode=='cube_grasp' else 'latest_positions.json')).read_text())
    # 값 준비/갱신: ROOT, json, positions → pose_report. 다음 사용: if pose_report['mode'] != 'live' or not pose_report['summary']['passed'] or pose_report['checkpoint_sha256'] != w_hash: 에 전달됩니다.
    # 계산 순서: ROOT 와 positions['report'] → 나눕니다.
    pose_report=json.loads((ROOT/positions['report']).read_text())
    # --- 조건 분기: pose_report['mode'] != 'live' or not pose_report['summary']['passed'] or pose_report['checkpoint_sha256'] != w_hash를 만족할 때 아래 블록을 실행합니다. ---
    if pose_report.get('task_mode','cube_box') != task_mode:raise ValueError('Position gate task mismatch')
    if pose_report['mode']!='live' or not pose_report['summary']['passed'] or pose_report['checkpoint_sha256']!=w_hash:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('First pass live GPU position validation with this checkpoint')
    # 값 준비/갱신: pose_report → summary. 다음 사용: if summary['groups']['front_cube']['expected'] < 30 or summary['groups']['front_box']['expected'] < 30 or summary['xy_tolerance_m'] > 0.004 or (summary['z_to… 에 전달됩니다.
    summary=pose_report['summary']
    # --- 조건 분기: summary['groups']['front_cube']['expected'] < 30 or summary['groups']['front_box']['expected'] < 30 or summary['xy_tolerance_m'] > 0.004 or (summary['z_tolerance_m'] > 0.002)를 만족할 때 아래 블록을 실행합니다. ---
    if summary['groups']['front_cube']['expected']<30 or (task_mode=='cube_box' and summary['groups']['front_box']['expected']<30) or summary['xy_tolerance_m']>.004 or summary['z_tolerance_m']>.002:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Require 30-scene live position validation at <=4mm XY and <=2mm Z')
    # --- 반복 처리: pose_report['source_hashes'].items()에서 항목을 하나씩 받아 (path, digest)에 넣습니다. ---
    for path,digest in pose_report['source_hashes'].items():
        # --- 조건 분기: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: ROOT 와 path → 나눕니다.
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:raise ValueError('Position validation source has changed; revalidate')
    # 값 준비/갱신: ROOT, json → pointer. 다음 사용: report = json.loads((ROOT / pointer['report']).read_text()) 에 전달됩니다.
    # 계산 순서: ROOT 와 ('artifacts/control/latest_live_grasp.json' if task_mode=='cube_grasp' else 'artifacts/control/latest_live_vision.json') → 나눕니다.
    pointer=json.loads((ROOT/('artifacts/control/latest_live_grasp.json' if task_mode=='cube_grasp' else 'artifacts/control/latest_live_vision.json')).read_text())
    # 값 준비/갱신: ROOT, json, pointer → report. 다음 사용: if report.get('task_mode','cube_box') != task_mode:raise ValueError('Control gate task mismatch')
    # 계산 순서: ROOT 와 pointer['report'] → 나눕니다.
    report=json.loads((ROOT/pointer['report']).read_text())
    # --- 조건 분기: not report['passed'] or report['trials'] < 3 or report['checkpoint_sha256'] != w_hash or (not all((r.get('input_source') == 'official_ultralytics_cuda' for r in report['results'…를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. report['results']에서 값을 꺼내 r에 대입합니다.
    #   마지막: r.get('input_source') == 'official_ultralytics_cuda'를 요청될 때 하나씩 생성합니다.
    if report.get('task_mode','cube_box') != task_mode:raise ValueError('Control gate task mismatch')
    if not report['passed'] or report['trials']<3 or report['checkpoint_sha256']!=w_hash or not all(r.get('input_source')=='official_ultralytics_cuda' for r in report['results']):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('First pass at least three live vision-controlled trials')
    # --- 조건 분기: report['pipeline_hashes'] != pipeline_hashes()를 만족할 때 아래 블록을 실행합니다. ---
    if report['pipeline_hashes']!=pipeline_hashes():raise ValueError('Controller code changed; rerun live control validation')
    # --- 결과 반환: {'positions': positions['report'], 'control': pointer['report'], 'weights_sha256': w_hash}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'positions':positions['report'],'control':pointer['report'],'weights_sha256':w_hash}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--episodes', type=int, default=10) 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=10);p.add_argument('--max-attempts',type=int,default=30)
    # 계산 순서: ROOT 와 'data/episodes/cube_box_v1' → 나눕니다.
    p.add_argument('--root',type=Path,default=ROOT/'data/episodes/cube_box_v1')
    p.add_argument('--repo-id',default='local/so101_cube_box_v1');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--weights',type=Path)
    # 값 준비/갱신: p → a. 다음 사용: if a.episodes < 1 or a.max_attempts < a.episodes: 에 전달됩니다.
    p.add_argument("--task",choices=["cube_box","cube_grasp"],default="cube_box")
    a=p.parse_args();a.root=a.root.resolve()
    # --- 조건 분기: a.episodes < 1 or a.max_attempts < a.episodes를 만족할 때 아래 블록을 실행합니다. ---
    if a.episodes<1 or a.max_attempts<a.episodes:p.error('Require positive episodes and max-attempts >= episodes')
    # --- 조건 분기: a.root.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if a.root.exists():p.error('Dataset root exists; no implicit overwrite/resume. Choose a new root.')
    # --- 조건 분기: a.weights is None를 만족할 때 아래 블록을 실행합니다. ---
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    require_cuda();gate_evidence=gates(a.weights,a.task)
    # 값 준비/갱신: a, np → rng. 다음 사용: cube_delta = rng.uniform(-0.002, 0.002, 2) 에 전달됩니다.
    rng=np.random.default_rng(a.seed)
    # 값 준비/갱신: ROOT, datetime → out. 다음 사용: result, buffer = run_trial(a.weights, cube_delta, box_delta, record=True, artifact_dir=out / f'attempt_{i:03d}') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/control' 와 datetime.datetime.now().strftime('collection_%Y%m%d_%H%M%S') → 나눕니다.
    out=ROOT/'artifacts/control'/datetime.datetime.now().strftime('collection_%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from soarm.progress import update_phase,write_json
    update_phase('V06','in_progress',[],['Collecting only successful live-vision trials; data not yet validated'])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → attempts. 다음 사용: attempts.append(result) 에 전달됩니다.
    attempts=[];accepted=[];dataset=None
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: range(a.max_attempts)에서 항목을 하나씩 받아 i에 넣습니다. ---
        for i in range(a.max_attempts):
            # 값 준비/갱신: rng → cube_delta. 다음 사용: result, buffer = run_trial(a.weights, cube_delta, box_delta, record=True, artifact_dir=out / f'attempt_{i:03d}') 에 전달됩니다.
            cube_delta=rng.uniform(-.002,.002,2);box_delta=rng.uniform(-.001,.001,2)
            # 값 준비/갱신: a, box_delta, cube_delta, i, out, run_trial → (result, buffer). 다음 사용: result.update(attempt=i, cube_initial_delta_m=cube_delta.tolist(), box_initial_delta_m=box_delta.tolist()) 에 전달됩니다.
            # 계산 순서: out 와 f'attempt_{i:03d}' → 나눕니다.
            result,buffer=run_trial(a.weights,cube_delta,box_delta,record=True,artifact_dir=out/f'attempt_{i:03d}',task_mode=a.task)
            result.update(attempt=i,cube_initial_delta_m=cube_delta.tolist(),box_initial_delta_m=box_delta.tolist())
            # --- 조건 분기: result['success']를 만족할 때 아래 블록을 실행합니다. ---
            if result['success']:
                # --- 조건 분기: dataset is None를 만족할 때 아래 블록을 실행합니다. ---
                if dataset is None:dataset=create_dataset(a.root,a.repo_id)
                # 값 준비/갱신: buffer, dataset, result → proof. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                proof=buffer.export(dataset,result);accepted.append({'attempt':i,'recording':proof})
                # 계산 순서: i 와 1 → 더합니다.
                print(f'Accepted {len(accepted)}/{a.episodes} (attempt {i+1})',flush=True)
            else:print(f'Rejected attempt {i+1}: {result.get("error","physical success predicate failed")}',flush=True)
            attempts.append(result)
            # 계산 순서: json.dumps(attempts, indent=2) 와 '\n' → 더합니다.
            # 계산 순서: out 와 'attempts.json' → 나눕니다.
            (out/'attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
            del buffer
            # --- 조건 분기: len(accepted) == a.episodes를 만족할 때 아래 블록을 실행합니다. ---
            if len(accepted)==a.episodes:break
    except BaseException as error:
        update_phase('V06','implemented_unverified',[str(out.relative_to(ROOT))],[str(error),'Any partial dataset lacks a validated training contract'])
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise
    finally:
        # --- 조건 분기: dataset is not None를 만족할 때 아래 블록을 실행합니다. ---
        if dataset is not None:dataset.finalize()
    # --- 조건 분기: len(accepted) < a.episodes를 만족할 때 아래 블록을 실행합니다. ---
    if len(accepted)<a.episodes:
        # 계산 순서: out 와 'attempts.json' → 나눕니다.
        update_phase('V06','implemented_unverified',[str((out/'attempts.json').relative_to(ROOT))],['Insufficient successful episodes; no validated training contract'])
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise RuntimeError(f'Only {len(accepted)} of {a.episodes} successful episodes collected; partial dataset has no training contract')
    # 값 준비/갱신: a, validate → validation. 다음 사용: contract = {'schema_version': 1, 'fps': 30, 'perception_source': 'image_estimates', 'box_pose_source': 'front_image_estimate', 'synchronization_verified': va… 에 전달됩니다.
    validation=validate(a.root,a.repo_id)
    # 값 준비/갱신: ENVIRONMENT_FEATURE_NAMES, a, accepted, gate_evidence, validation → contract. 다음 사용: (a.root / 'training_contract.json').write_text(json.dumps(contract, indent=2) + '\n') 에 전달됩니다.
    contract={'task_mode':a.task,'schema_version':1,'fps':30,'perception_source':'image_estimates','box_pose_source':'front_image_estimate',
              'synchronization_verified':validation['passed'],'action_semantics':'joint_position_targets_next_control_interval',
              'units':'arm_rad_gripper_rad','environment_feature_names':ENVIRONMENT_FEATURE_NAMES,
              'validation_report':'validation_report.json','gate_evidence':gate_evidence,
              'input_mode':'simulated RGB-D + official CUDA YOLO + known red/blue geometry',
              'environment_feature_note':'Last visual measurements retained with explicit age and validity masks; not dense YOLO inference at 30Hz',
              'hold_verification':accepted,'seed':a.seed,'limits':'Small XY variations, fixed initial object yaw; no hardware transfer claim'}
    # 계산 순서: json.dumps(contract, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: a.root 와 'training_contract.json' → 나눕니다.
    (a.root/'training_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    # 계산 순서: out 와 'attempts.json' → 나눕니다.
    # 계산 순서: json.dumps({'root': str(a.root), 'repo_id': a.repo_id, 'accepted': accepted, 'gate_evidence': gate_evidence, 'attempts_report': str((out / 'attempts.json').relative_to(ROOT))}, … 와 '\n' → 더합니다.
    # 계산 순서: a.root 와 'collection_manifest.json' → 나눕니다.
    (a.root/'collection_manifest.json').write_text(json.dumps({'root':str(a.root),'repo_id':a.repo_id,'accepted':accepted,'gate_evidence':gate_evidence,'attempts_report':str((out/'attempts.json').relative_to(ROOT))},indent=2)+'\n')
    # 계산 순서: json.dumps({'root': str(a.root.relative_to(ROOT)), 'repo_id': a.repo_id, 'episodes': len(accepted), 'validated': True}, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: ROOT 와 'artifacts/control/latest_simulation_dataset.json' → 나눕니다.
    (ROOT/'artifacts/control/latest_simulation_dataset.json').write_text(json.dumps({'root':str(a.root.relative_to(ROOT)),'repo_id':a.repo_id,'episodes':len(accepted),'validated':True},indent=2)+'\n')
    # 계산 순서: a.root 와 'validation_report.json' → 나눕니다.
    # 계산 순서: a.root 와 'training_contract.json' → 나눕니다.
    update_phase('V06','verified' if a.task=='cube_box' else 'implemented_unverified',[str(a.root/'training_contract.json'),str(a.root/'validation_report.json')],['Grasp-only data does not verify full cube-in-box V06' if a.task=='cube_grasp' else 'Ten-episode pilot only; larger-scale robustness remains unverified'])
    # 값 준비/갱신: ROOT → state_path. 다음 사용: write_json(state_path, state) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/state.json' → 나눕니다.
    state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
    state['collection_boundary'].update(status='simulation_action_dataset_validated',dataset_created=True,simulation_episodes=len(accepted),validation_rollouts_only=False)
    # 값 준비/갱신: a, accepted, len, str → state['training_extension']['simulation_dataset']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    state['training_extension']['simulation_dataset']={'root':str(a.root),'repo_id':a.repo_id,'episodes':len(accepted)}
    write_json(state_path,state)
    print(f'Validated dataset ready for ACT: {a.root}',flush=True)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

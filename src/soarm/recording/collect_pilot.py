# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Collect a successful dual-camera pilot batch using isolated simulator processes."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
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


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--episodes', type=int, default=50) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--max-attempts',type=int,default=75)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=110400)
    parser.add_argument('--start-pose',choices=['real','zero'],default='real')
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('so101_task001_20261104_111247'))
    # 값 준비/갱신: parser → args. 다음 사용: if not 1 <= args.episodes <= args.max_attempts or not 1 <= args.workers <= 4: 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: not 1 <= args.episodes <= args.max_attempts or not 1 <= args.workers <= 4를 만족할 때 아래 블록을 실행합니다. ---
    if not 1 <= args.episodes <= args.max_attempts or not 1 <= args.workers <= 4:
        parser.error('Require 1 <= episodes <= max-attempts and workers in [1,4]')
    args.root.mkdir(parents=True,exist_ok=False)
    # 값 준비/갱신: args → jobs. 다음 사용: root = jobs / f'attempt_{index:04d}' 에 전달됩니다.
    # 계산 순서: args.root 와 'attempts' → 나눕니다.
    jobs = args.root/'attempts';jobs.mkdir()
    # 값 준비/갱신: Path, __file__ → repo_root. 다음 사용: report = {'created_at': datetime.now(timezone.utc).isoformat(), 'requested_successes': args.episodes, 'max_attempts': args.max_attempts, 'workers': args.work… 에 전달됩니다.
    repo_root = Path(__file__).resolve().parents[3]
    # 값 준비/갱신: Path, __file__, args, datetime, hashlib, p, repo_root, str, timezone → report. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. [Path(__file__), repo_root / 'src/soarm/recording/generate_motion.py', repo_root / 'src/soarm/recording/collect_reference.py', repo_root / 'src/soarm/recording/reference_episode…에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p.relative_to(repo_root))를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: repo_root 와 'src/soarm/control/vision_expert.py' → 나눕니다.
    # 계산 순서: repo_root 와 'src/soarm/pick_place.py' → 나눕니다.
    # 계산 순서: repo_root 와 'src/soarm/recording/reference_episode.py' → 나눕니다.
    # 계산 순서: repo_root 와 'src/soarm/recording/collect_reference.py' → 나눕니다.
    # 계산 순서: repo_root 와 'src/soarm/recording/generate_motion.py' → 나눕니다.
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
    # 값 준비/갱신: args → manifest. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: args.root 와 'pilot_manifest.json' → 나눕니다.
    manifest = args.root/'pilot_manifest.json'
    # === 처리 단위: save ===
    # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preview_scene.py, src/soarm/control/validate_vision.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/generate_motion.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_web_controller.py
    def save():
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        manifest.write_text(json.dumps(report,indent=2)+'\n')
    save()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → running. 다음 사용: while running or (len(accepted) < args.episodes and next_attempt < args.max_attempts): 에 전달됩니다.
    running = {};next_attempt = 0;accepted = []
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 조건: running or (len(accepted) < args.episodes and next_attempt < args.max_attempts)가 참인 동안 실행합니다. ---
        while running or (len(accepted)<args.episodes and next_attempt<args.max_attempts):
            # --- 반복 조건: len(running) < args.workers and next_attempt < args.max_attempts and (len(accepted) + len(running) < args.episodes)가 참인 동안 실행합니다. ---
            # 계산 순서: len(accepted) 와 len(running) → 더합니다.
            while (len(running)<args.workers and next_attempt<args.max_attempts
                   and len(accepted)+len(running)<args.episodes):
                # 값 준비/갱신: next_attempt → index. 다음 사용: root = jobs / f'attempt_{index:04d}' 에 전달됩니다.
                index = next_attempt;next_attempt += 1
                # 값 준비/갱신: index, jobs → root. 다음 사용: cmd = [sys.executable, '-u', str(repo_root / 'scripts/collect_reference_sim.py'), '--episodes', '1', '--max-attempts', '1', '--jitter-mm', '1', '--start-pose… 에 전달됩니다.
                # 계산 순서: jobs 와 f'attempt_{index:04d}' → 나눕니다.
                root = jobs/f'attempt_{index:04d}'
                # 값 준비/갱신: index, jobs → log. 다음 사용: proc = subprocess.Popen(cmd, cwd=repo_root, stdout=log, stderr=subprocess.STDOUT) 에 전달됩니다.
                # 계산 순서: jobs 와 f'attempt_{index:04d}.log' → 나눕니다.
                log = (jobs/f'attempt_{index:04d}.log').open('w')
                # 값 준비/갱신: args, index, repo_root, root, str, sys → cmd. 다음 사용: proc = subprocess.Popen(cmd, cwd=repo_root, stdout=log, stderr=subprocess.STDOUT) 에 전달됩니다.
                # 계산 순서: args.seed 와 index → 더합니다.
                # 계산 순서: repo_root 와 'scripts/collect_reference_sim.py' → 나눕니다.
                cmd = [sys.executable,'-u',str(repo_root/'scripts/collect_reference_sim.py'),
                       '--episodes','1','--max-attempts','1','--jitter-mm','1',
                       '--start-pose',args.start_pose,
                       '--seed',str(args.seed+index),'--root',str(root),
                       '--reference',str(args.reference),
                       '--repo-id',f'local/so101_pilot_attempt_{index:04d}']
                # 값 준비/갱신: cmd, log, repo_root, subprocess → proc. 다음 사용: running[index] = (proc, log, root) 에 전달됩니다.
                proc = subprocess.Popen(cmd,cwd=repo_root,stdout=log,stderr=subprocess.STDOUT)
                # 값 준비/갱신: log, proc, root → running[index]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                running[index] = (proc,log,root)
            # --- 반복 처리: list(running.items())에서 항목을 하나씩 받아 (index, (proc, log, root))에 넣습니다. ---
            for index,(proc,log,root) in list(running.items()):
                # 값 준비/갱신: proc → code. 다음 사용: if code is None: 에 전달됩니다.
                code = proc.poll()
                # --- 조건 분기: code is None를 만족할 때 아래 블록을 실행합니다. ---
                if code is None:
                    continue
                log.close();del running[index]
                # 값 준비/갱신: args, code, index, jobs, root, str → entry. 다음 사용: entry['counts'] = child.get('counts', {}) 에 전달됩니다.
                # 계산 순서: jobs 와 f'attempt_{index:04d}.log' → 나눕니다.
                # 계산 순서: args.seed 와 index → 더합니다.
                entry = {'attempt':index,'seed':args.seed+index,'exit_code':code,
                         'root':str(root),'log':str(jobs/f'attempt_{index:04d}.log')}
                # 값 준비/갱신: root → p. 다음 사용: if p.exists(): 에 전달됩니다.
                # 계산 순서: root 와 'collection_manifest.json' → 나눕니다.
                p = root/'collection_manifest.json'
                # --- 조건 분기: p.exists()를 만족할 때 아래 블록을 실행합니다. ---
                if p.exists():
                    # 값 준비/갱신: json, p → child. 다음 사용: entry['counts'] = child.get('counts', {}) 에 전달됩니다.
                    child = json.loads(p.read_text())
                    # 값 준비/갱신: child → entry['counts']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    entry['counts'] = child.get('counts',{})
                    # 값 준비/갱신: a, child → entry['errors']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    # 축약 반복 풀어 읽기:
                    #   1. child.get('attempts', [])에서 값을 꺼내 a에 대입합니다.
                    #      a.get('error')가 참인 항목만 남깁니다.
                    #   마지막: a.get('error')를 계산하여 리스트에 순서대로 모읍니다.
                    entry['errors'] = [a.get('error') for a in child.get('attempts',[]) if a.get('error')]
                    # 값 준비/갱신: child → valid. 다음 사용: if code == 0 and child.get('counts', {}).get('accepted') == 1 and (valid is True): 에 전달됩니다.
                    valid = child.get('validation',{}).get('accepted',{}).get('passed')
                    # --- 조건 분기: code == 0 and child.get('counts', {}).get('accepted') == 1 and (valid is True)를 만족할 때 아래 블록을 실행합니다. ---
                    if code==0 and child.get('counts',{}).get('accepted')==1 and valid is True:
                        # 계산 순서: root 와 'accepted' → 나눕니다.
                        accepted.append((index,root/'accepted'))
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → entry['accepted']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                        entry['accepted'] = True
                report['attempts'].append(entry);report['accepted'] = len(accepted);save()
                print(f'Pilot: {len(accepted)}/{args.episodes} successful episodes; '
                      f'{len(report["attempts"])} attempts finished; {len(running)} running',flush=True)
            # --- 조건 분기: running를 만족할 때 아래 블록을 실행합니다. ---
            if running:
                time.sleep(1)
    finally:
        # --- 반복 처리: running.values()에서 항목을 하나씩 받아 (proc, log, root)에 넣습니다. ---
        for proc,log,root in running.values():
            proc.terminate()
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
            log.close()
    # --- 조건 분기: len(accepted) != args.episodes를 만족할 때 아래 블록을 실행합니다. ---
    if len(accepted)!=args.episodes:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['failure']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['failure'] = 'Insufficient successful validated episodes; individual attempts preserved'
        save();raise SystemExit(1)
    accepted.sort()
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.datasets import aggregate_datasets
    # 값 준비/갱신: args → target. 다음 사용: aggregate_datasets(repo_ids=[f'local/so101_pilot_attempt_{i:04d}_accepted' for i, _ in accepted], roots=[p for _, p in accepted], aggr_repo_id=repo_id, aggr_… 에 전달됩니다.
    # 계산 순서: args.root 와 'dataset' → 나눕니다.
    target = args.root/'dataset';repo_id = 'local/so101_sim_pilot50'
    print('Aggregating validated successful episodes...',flush=True)
    # 축약 반복 풀어 읽기:
    #   1. accepted에서 값을 꺼내 (i, _)에 대입합니다.
    #   마지막: f'local/so101_pilot_attempt_{i:04d}_accepted'를 계산하여 리스트에 순서대로 모읍니다.
    # 축약 반복 풀어 읽기:
    #   1. accepted에서 값을 꺼내 (_, p)에 대입합니다.
    #   마지막: p를 계산하여 리스트에 순서대로 모읍니다.
    aggregate_datasets(
        repo_ids=[f'local/so101_pilot_attempt_{i:04d}_accepted' for i,_ in accepted],
        roots=[p for _,p in accepted],aggr_repo_id=repo_id,aggr_root=target,
        concatenate_videos=False,concatenate_data=False)
    # 계산 순서: target 와 'simulation' → 나눕니다.
    (target/'simulation').mkdir()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['episode_provenance']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['episode_provenance'] = []
    # --- 반복 처리: enumerate(accepted)에서 항목을 하나씩 받아 (episode, (index, root))에 넣습니다. ---
    for episode,(index,root) in enumerate(accepted):
        # 계산 순서: target 와 'simulation' → 나눕니다.
        # 계산 순서: target / 'simulation' 와 f'episode_{episode:06d}.npz' → 나눕니다.
        # 계산 순서: root 와 'simulation/episode_000000.npz' → 나눕니다.
        shutil.copy2(root/'simulation/episode_000000.npz',target/'simulation'/f'episode_{episode:06d}.npz')
        report['episode_provenance'].append({'episode':episode,'attempt':index,'source':str(root)})
    save()
    print('Validating merged table, videos and LeRobot readback...',flush=True)
    # 값 준비/갱신: args, repo_id, target, validate_reference_dataset → report['validation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['validation'] = validate_reference_dataset(target,repo_id,args.reference)
    # 값 준비/갱신: str, target → report['dataset']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['dataset'] = str(target);report['repo_id'] = repo_id
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['complete']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['complete'] = True;save()
    print(f'Completed {len(accepted)} successful episodes: {target.resolve()}',flush=True)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

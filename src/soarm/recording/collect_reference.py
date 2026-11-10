# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Collect actual MuJoCo movements and two videos in the user's LeRobot v3 format."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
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


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--reference', type=Path, default=Path('so101_task001_20261104_111247')) 에 전달됩니다.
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
    # 값 준비/갱신: parser → args. 다음 사용: if args.episodes < 1 or args.max_attempts < args.episodes: 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.episodes < 1 or args.max_attempts < args.episodes를 만족할 때 아래 블록을 실행합니다. ---
    if args.episodes < 1 or args.max_attempts < args.episodes:
        parser.error('Require 1 <= episodes <= max-attempts')
    # --- 조건 분기: not 0 <= args.jitter_mm <= 2 or not np.isfinite(args.box_xy).all() or (args.start_pan_deg is not None and (not -30 <= args.start_pan_deg <= 30))를 만족할 때 아래 블록을 실행합니다. ---
    if (not 0 <= args.jitter_mm <= 2 or not np.isfinite(args.box_xy).all()
            or (args.start_pan_deg is not None and not -30 <= args.start_pan_deg <= 30)):
        parser.error('Invalid box position, jitter [0,2] mm or start pan [-30,30] degrees')
    # 값 준비/갱신: args, reference_schema → (reference, _). 다음 사용: report = {'created_at': datetime.now(timezone.utc).isoformat(), 'reference': str(args.reference.resolve()), 'reference_info_sha256': hashlib.sha256((args.ref… 에 전달됩니다.
    reference, _ = reference_schema(args.reference)
    args.root.mkdir(parents=True, exist_ok=False)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → datasets. 다음 사용: if category not in datasets: 에 전달됩니다.
    datasets = {}
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → counts. 다음 사용: episode = counts[category] 에 전달됩니다.
    counts = {'accepted':0,'rejected':0}
    # 값 준비/갱신: Path, __file__, args, datetime, hashlib, p, reference, str, timezone → report. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. [Path(__file__), Path(__file__).with_name('reference_episode.py'), Path(__file__).with_name('generate_motion.py')]에서 값을 꺼내 p에 대입합니다.
    #   마지막: p.name를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: args.reference 와 'meta/info.json' → 나눕니다.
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
    # 값 준비/갱신: args → manifest. 다음 사용: manifest.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: args.root 와 'collection_manifest.json' → 나눕니다.
    manifest = args.root/'collection_manifest.json'
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    # 값 준비/갱신: args, np → rng. 다음 사용: delta = [rng.uniform(-args.jitter_mm, args.jitter_mm) / 1000, 0.0] 에 전달됩니다.
    rng = np.random.default_rng(args.seed)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: range(args.max_attempts)에서 항목을 하나씩 받아 attempt에 넣습니다. ---
        for attempt in range(args.max_attempts):
            # 값 준비/갱신: args, rng → delta. 다음 사용: task = SimulatorTeacher(cube_delta=delta, box_delta=np.asarray(args.box_xy) - [0.22, 0.09], start_pan_deg=args.start_pan_deg, start_pose=args.start_pose) 에 전달됩니다.
            # 계산 순서: rng.uniform(-args.jitter_mm, args.jitter_mm) 와 1000 → 나눕니다.
            delta = [rng.uniform(-args.jitter_mm,args.jitter_mm)/1000,0.]
            # 값 준비/갱신: SimulatorTeacher, args, delta, np → task. 다음 사용: report['front_camera_mount'] = task.front_camera_mount 에 전달됩니다.
            # 계산 순서: np.asarray(args.box_xy) 와 [0.22, 0.09] → 뺍니다.
            task = SimulatorTeacher(cube_delta=delta,box_delta=np.asarray(args.box_xy)-[.22,.09],
                                    start_pan_deg=args.start_pan_deg,start_pose=args.start_pose)
            # 값 준비/갱신: task → report['front_camera_mount']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['front_camera_mount'] = task.front_camera_mount
            # 값 준비/갱신: task → report['initial_pose']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['initial_pose'] = task.initial_pose
            # 값 준비/갱신: attempt, delta → item. 다음 사용: item['success'] = result['success'] is True 에 전달됩니다.
            item = {'attempt':attempt,'cube_delta_m':delta,'success':False}
            print(f'Attempt {attempt}: recording front + wrist RGB 640x480 at 30 Hz',flush=True)
            # --- 자원 범위: tempfile.TemporaryDirectory(prefix='frames_', dir=args.root)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with tempfile.TemporaryDirectory(prefix='frames_', dir=args.root) as temp:
                # 값 준비/갱신: Cameras, task → cameras. 다음 사용: recorder = ReferenceEpisode(cameras, Path(temp) / 'frames') 에 전달됩니다.
                cameras = Cameras(task,640,480)
                # 값 준비/갱신: Path, ReferenceEpisode, cameras, temp → recorder. 다음 사용: recorder.after_step(current, phase) 에 전달됩니다.
                # 계산 순서: Path(temp) 와 'frames' → 나눕니다.
                recorder = ReferenceEpisode(cameras,Path(temp)/'frames')
                # 값 준비/갱신: task → contact_guard. 다음 사용: contact_guard(current, phase) 에 전달됩니다.
                contact_guard = task.after_step
                # === 처리 단위: after_step ===
                # 입력: current, phase
                # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/validate_vision.py, src/soarm/pick_place.py, src/soarm/recording/check_api.py, src/soarm/recording/collect_reference.py, tests/test_reference_recording.py
                def after_step(current, phase):
                    contact_guard(current,phase)
                    recorder.after_step(current,phase)
                # 값 준비/갱신: after_step → task.after_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                task.after_step = after_step
                # 값 준비/갱신: recorder → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                task.on_control = recorder.capture
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    # --- 조건 분기: args.viewer를 만족할 때 아래 블록을 실행합니다. ---
                    if args.viewer:
                        # --- 자원 범위: visible_collection(task, recorder, args.view)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                        with visible_collection(task,recorder,args.view):
                            # 값 준비/갱신: task → result. 다음 사용: item['success'] = result['success'] is True 에 전달됩니다.
                            result = task.run()
                    else:
                        # 값 준비/갱신: task → result. 다음 사용: item['success'] = result['success'] is True 에 전달됩니다.
                        result = task.run()
                    # 값 준비/갱신: result → item['success']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    item['success'] = result['success'] is True
                    # 값 준비/갱신: result → item['result']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    item['result'] = result
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → item['result']['input_source']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    item['result']['input_source'] = 'privileged_simulator_teacher'
                    # --- 조건 분기: not item['success']를 만족할 때 아래 블록을 실행합니다. ---
                    if not item['success']:
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → item['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                        item['error'] = 'Physical cube-in-box success criteria failed'
                except (RuntimeError,ValueError) as error:
                    # 값 준비/갱신: error, type → item['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    item['error'] = f'{type(error).__name__}: {error}'
                    # 값 준비/갱신: task → item['trace']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    item['trace'] = task.trace
                finally:
                    cameras.close()
                # --- 조건 분기: len(recorder.rows) >= 2를 만족할 때 아래 블록을 실행합니다. ---
                if len(recorder.rows) >= 2:
                    # 값 준비/갱신: item → category. 다음 사용: root = args.root / category 에 전달됩니다.
                    category = 'accepted' if item['success'] else 'rejected'
                    # 값 준비/갱신: args, category → root. 다음 사용: datasets[category] = create_reference_dataset(root, repo_id, args.reference) 에 전달됩니다.
                    # 계산 순서: args.root 와 category → 나눕니다.
                    root = args.root/category
                    # 값 준비/갱신: args, category → repo_id. 다음 사용: datasets[category] = create_reference_dataset(root, repo_id, args.reference) 에 전달됩니다.
                    # 계산 순서: args.repo_id 와 '_' → 더합니다.
                    # 계산 순서: args.repo_id + '_' 와 category → 더합니다.
                    repo_id = args.repo_id+'_'+category
                    # --- 조건 분기: category not in datasets를 만족할 때 아래 블록을 실행합니다. ---
                    if category not in datasets:
                        # 값 준비/갱신: args, create_reference_dataset, repo_id, root → datasets[category]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                        datasets[category] = create_reference_dataset(root,repo_id,args.reference)
                        # 계산 순서: root 와 'simulation' → 나눕니다.
                        (root/'simulation').mkdir()
                    # 값 준비/갱신: category, counts → episode. 다음 사용: sidecar = root / 'simulation' / f'episode_{episode:06d}.npz' 에 전달됩니다.
                    episode = counts[category]
                    # 값 준비/갱신: episode, root → sidecar. 다음 사용: proof = recorder.export(datasets[category], report['task'], sidecar) 에 전달됩니다.
                    # 계산 순서: root 와 'simulation' → 나눕니다.
                    # 계산 순서: root / 'simulation' 와 f'episode_{episode:06d}.npz' → 나눕니다.
                    sidecar = root/'simulation'/f'episode_{episode:06d}.npz'
                    # 값 준비/갱신: category, datasets, recorder, report, sidecar → proof. 다음 사용: item.update(category=category, episode_index=episode, recording=proof, trainable_success=item['success']) 에 전달됩니다.
                    proof = recorder.export(datasets[category],report['task'],sidecar)
                    item.update(category=category,episode_index=episode,recording=proof,
                                trainable_success=item['success'])
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → counts[category]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    counts[category] += 1
            report['attempts'].append(item)
            # 값 준비/갱신: counts → report['counts']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['counts'] = counts.copy()
            # 값 준비/갱신: args, counts → report['complete']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['complete'] = counts['accepted'] >= args.episodes
            # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
            manifest.write_text(json.dumps(report,indent=2)+'\n')
            print(f'Attempt {attempt}: success={item["success"]}; '
                  f'accepted={counts["accepted"]}; rejected={counts["rejected"]}',flush=True)
            # --- 조건 분기: report['complete'] or item.get('error', '').startswith('ViewerClosed:')를 만족할 때 아래 블록을 실행합니다. ---
            if report['complete'] or item.get('error','').startswith('ViewerClosed:'):
                break
    finally:
        # --- 반복 처리: datasets.values()에서 항목을 하나씩 받아 dataset에 넣습니다. ---
        for dataset in datasets.values():
            dataset.finalize()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['validation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['validation'] = {}
    # --- 반복 처리: datasets에서 항목을 하나씩 받아 category에 넣습니다. ---
    for category in datasets:
        # 값 준비/갱신: args, category → root. 다음 사용: report['validation'][category] = validate_reference_dataset(root, args.repo_id + '_' + category, args.reference) 에 전달됩니다.
        # 계산 순서: args.root 와 category → 나눕니다.
        root = args.root/category
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: args, category, root, validate_reference_dataset → report['validation'][category]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: args.repo_id 와 '_' → 더합니다.
            # 계산 순서: args.repo_id + '_' 와 category → 더합니다.
            report['validation'][category] = validate_reference_dataset(root,args.repo_id+'_'+category,args.reference)
        except (ValueError,RuntimeError,OSError) as error:
            # 값 준비/갱신: error, type → report['validation'][category]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['validation'][category] = {'passed':False,'error':f'{type(error).__name__}: {error}'}
            # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
            manifest.write_text(json.dumps(report,indent=2)+'\n')
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Collection manifest: {manifest.resolve()}',flush=True)
    # --- 조건 분기: not report['complete']를 만족할 때 아래 블록을 실행합니다. ---
    if not report['complete']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

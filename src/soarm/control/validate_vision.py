# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Validate complete vision-driven physical pick/place using official live CUDA YOLO."""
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
from soarm.training.common import ROOT
from soarm.control.vision_expert import VisionExpert
from soarm.vision import Cameras
from soarm.perception.observer import VisionObserver


# === 처리 단위: pipeline_hashes ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/collect.py
def pipeline_hashes():
    # 값 준비/갱신: ROOT → paths. 다음 사용: paths.extend((ROOT / 'src/soarm' / folder).glob('*.py')) 에 전달됩니다.
    # 계산 순서: ROOT 와 'scenes/cube_box.xml' → 나눕니다.
    # 계산 순서: ROOT 와 'src/soarm/vision.py' → 나눕니다.
    # 계산 순서: ROOT 와 'src/soarm/box_task.py' → 나눕니다.
    # 계산 순서: ROOT 와 'src/soarm/pick_place.py' → 나눕니다.
    paths=[ROOT/'src/soarm/pick_place.py',ROOT/'src/soarm/box_task.py',ROOT/'src/soarm/vision.py',ROOT/'scenes/cube_box.xml']
    # --- 반복 처리: ['perception', 'control']에서 항목을 하나씩 받아 folder에 넣습니다. ---
    for folder in ['perception','control']:
        # 계산 순서: ROOT 와 'src/soarm' → 나눕니다.
        # 계산 순서: ROOT / 'src/soarm' 와 folder → 나눕니다.
        paths.extend((ROOT/'src/soarm'/folder).glob('*.py'))
    # --- 결과 반환: {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. paths에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p.relative_to(ROOT))를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


# === 처리 단위: run_trial ===
# 입력: weights, cube_delta, box_delta, record, artifact_dir
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/collect.py
def run_trial(weights,cube_delta=(0.,0.),box_delta=(0.,0.),record=False,artifact_dir=None,task_mode="cube_box"):
    # 값 준비/갱신: VisionExpert, box_delta, cube_delta → task. 다음 사용: task.observer = observer 에 전달됩니다.
    task=VisionExpert(cube_delta=cube_delta,box_delta=box_delta,task_mode=task_mode);cameras=Cameras(task)
    # 값 준비/갱신: VisionObserver, cameras, weights → observer. 다음 사용: buffer = EpisodeBuffer(cameras, observer) 에 전달됩니다.
    observer=VisionObserver(cameras,weights);task.observer=observer
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → buffer. 다음 사용: task.on_control = buffer.on_control 에 전달됩니다.
    buffer=None
    # --- 조건 분기: record를 만족할 때 아래 블록을 실행합니다. ---
    if record:
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.recording.episode import EpisodeBuffer
        # 값 준비/갱신: EpisodeBuffer, cameras, observer → buffer. 다음 사용: task.on_control = buffer.on_control 에 전달됩니다.
        buffer=EpisodeBuffer(cameras,observer)
        # 값 준비/갱신: buffer → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.on_control=buffer.on_control
        # 값 준비/갱신: task → collision_guard. 다음 사용: collision_guard(task, phase) 에 전달됩니다.
        collision_guard=task.after_step
        # === 처리 단위: guarded_step ===
        # 입력: task, phase
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def guarded_step(task,phase):
            collision_guard(task,phase);buffer.after_step(task,phase)
        # 값 준비/갱신: guarded_step → task.after_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.after_step=guarded_step
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 값 준비/갱신: task → result. 다음 사용: result['recording_validation'] = buffer.validate() 에 전달됩니다.
        result=task.run_vision()
        # --- 조건 분기: buffer is not None를 만족할 때 아래 블록을 실행합니다. ---
        if buffer is not None:result['recording_validation']=buffer.validate()
    except Exception as e:
        # 값 준비/갱신: e, float, observer, task, type → result. 다음 사용: if artifact_dir is not None and (not result.get('success', False)): 에 전달됩니다.
        result={'success':False,'input_source':observer.source,'error':f'{type(e).__name__}: {e}',
                'sim_time':float(task.data.time),'trace':task.trace,'perception_events':observer.events}
    finally:
        # --- 조건 분기: artifact_dir is not None and (not result.get('success', False))를 만족할 때 아래 블록을 실행합니다. ---
        if artifact_dir is not None and not result.get('success',False):
            # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
            from PIL import Image
            # 값 준비/갱신: Path, artifact_dir → folder. 다음 사용: Image.fromarray(cameras.rgb(camera)).save(folder / (camera + '.png')) 에 전달됩니다.
            folder=Path(artifact_dir);folder.mkdir(parents=True,exist_ok=True)
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
                for camera in ['front','wrist']:Image.fromarray(cameras.rgb(camera)).save(folder/(camera+'.png'))
                # 값 준비/갱신: folder, str → result['failure_images']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                result['failure_images']=str(folder)
            except Exception as error:result['failure_capture_error']=str(error)
        cameras.close()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.on_control=None;task.after_step=None;task.observer=None
    # --- 결과 반환: (result, buffer)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result,buffer


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: a = p.parse_args() 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trials',type=int,default=3);p.add_argument('--weights',type=Path)
    # 값 준비/갱신: p → a. 다음 사용: if a.trials < 1: 에 전달됩니다.
    p.add_argument("--task",choices=["cube_box","cube_grasp"],default="cube_box")
    a=p.parse_args()
    # --- 조건 분기: a.trials < 1를 만족할 때 아래 블록을 실행합니다. ---
    if a.trials<1:p.error('trials must be positive')
    # --- 조건 분기: a.weights is None를 만족할 때 아래 블록을 실행합니다. ---
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    # Fail before opening a trial when no real CUDA device is accessible.
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from soarm.training.common import require_cuda
    require_cuda()
    # 값 준비/갱신: ROOT, datetime → out. 다음 사용: result, _ = run_trial(a.weights, cube_delta=offsets[i % len(offsets)], record=False, artifact_dir=out / f'trial_{i:03d}') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/control' 와 datetime.datetime.now().strftime('live_vision_%Y%m%d_%H%M%S') → 나눕니다.
    out=ROOT/'artifacts/control'/datetime.datetime.now().strftime('live_vision_%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from soarm.progress import update_phase
    update_phase('V05','in_progress',[],['Live vision-controlled trials running'])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → results. 다음 사용: results.append(result) 에 전달됩니다.
    results=[];hashes=pipeline_hashes()
    # --- 반복 처리: range(a.trials)에서 항목을 하나씩 받아 i에 넣습니다. ---
    for i in range(a.trials):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → offsets. 다음 사용: result, _ = run_trial(a.weights, cube_delta=offsets[i % len(offsets)], record=False, artifact_dir=out / f'trial_{i:03d}') 에 전달됩니다.
        offsets=[(0.,0.),(.001,0.),(-.001,.001)]
        # 값 준비/갱신: a, i, len, offsets, out, run_trial → (result, _). 다음 사용: results.append(result) 에 전달됩니다.
        # 계산 순서: out 와 f'trial_{i:03d}' → 나눕니다.
        # 계산 순서: i 와 len(offsets) → 나머지를 구합니다.
        result,_=run_trial(a.weights,cube_delta=offsets[i%len(offsets)],record=False,artifact_dir=out/f'trial_{i:03d}',task_mode=a.task)
        results.append(result)
        # 계산 순서: json.dumps(results, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: out 와 'trials.json' → 나눕니다.
        (out/'trials.json').write_text(json.dumps(results,indent=2)+'\n')
        # 계산 순서: i 와 1 → 더합니다.
        print(f'Trial {i+1}/{a.trials}: success={result["success"]} {result.get("error","")}',flush=True)
    # 값 준비/갱신: a, all, hashes, hashlib, r, results → report. 다음 사용: report['source_unchanged'] = pipeline_hashes() == hashes 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['success']를 요청될 때 하나씩 생성합니다.
    report={'task_mode':a.task,'passed':all(r['success'] for r in results),'trials':a.trials,'results':results,
            'checkpoint_sha256':hashlib.sha256(a.weights.read_bytes()).hexdigest(),'pipeline_hashes':hashes,
            'limitations':['Small position variation only; cube and box yaw fixed','No real robot IO','No action dataset generated by this validation']}
    # 값 준비/갱신: hashes, pipeline_hashes → report['source_unchanged']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['source_unchanged']=pipeline_hashes()==hashes
    # 값 준비/갱신: report → report['passed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['passed'] &= report['source_unchanged']
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'report.json' → 나눕니다.
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # 계산 순서: out 와 'report.json' → 나눕니다.
    update_phase('V05','verified' if report['passed'] and a.task=='cube_box' else 'implemented_unverified',
                 [str((out/'report.json').relative_to(ROOT))],
                 ['Limited small-position variation; not a randomized large-scale success-rate claim'])
    # --- 조건 분기: report['passed']를 만족할 때 아래 블록을 실행합니다. ---
    if report['passed']:
        # 계산 순서: out 와 'report.json' → 나눕니다.
        # 계산 순서: json.dumps({'report': str((out / 'report.json').relative_to(ROOT))}, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: ROOT 와 'artifacts/control/('latest_live_grasp.json' if a.task=='cube_grasp' else 'latest_live_vision.json') → 나눕니다.
        (ROOT/'artifacts/control'/('latest_live_grasp.json' if a.task=='cube_grasp' else 'latest_live_vision.json')).write_text(json.dumps({'report':str((out/'report.json').relative_to(ROOT))},indent=2)+'\n')
    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
    raise SystemExit(0 if report['passed'] else 1)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

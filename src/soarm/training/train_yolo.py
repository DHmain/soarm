# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""GPU-only official Ultralytics training on generated cube/box data."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
# 계산 순서: ROOT 와 '.deps' → 나눕니다.
sys.path.insert(0,str(ROOT/'.deps'))
# 계산 순서: ROOT 와 'artifacts/environment/ultralytics' → 나눕니다.
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'artifacts/environment/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
os.environ.setdefault('WANDB_MODE','disabled')
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import torch
from ultralytics import YOLO
import ultralytics


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--epochs', type=int, default=40) 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch',type=int,default=8)
    # 계산 순서: ROOT 와 'data/detection/cube_box_v1/dataset.yaml' → 나눕니다.
    p.add_argument('--data',type=Path,default=ROOT/'data/detection/cube_box_v1/dataset.yaml')
    p.add_argument('--model',default='yolo11n.pt',help='Official pretrained checkpoint; YAML may be used for explicit from-scratch training')
    p.add_argument('--run-name',default=None)
    # 값 준비/갱신: p → a. 다음 사용: a.data = a.data.resolve() 에 전달됩니다.
    a=p.parse_args()
    # 값 준비/갱신: a → a.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    a.data=a.data.resolve()
    # --- 조건 분기: Path(a.model).is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if Path(a.model).is_file():a.model=str(Path(a.model).resolve())
    # --- 조건 분기: a.epochs < 1 or a.batch < 1를 만족할 때 아래 블록을 실행합니다. ---
    if a.epochs<1 or a.batch<1:p.error("epochs and batch must be positive")
    # --- 조건 분기: not torch.cuda.is_available()를 만족할 때 아래 블록을 실행합니다. ---
    if not torch.cuda.is_available():
        p.error('CUDA is required by user; CPU fallback is disabled. Run in a GPU-enabled terminal.')
    # --- 조건 분기: not a.data.is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if not a.data.is_file():p.error('Generate dataset with prepare_detection_data.py first')
    # 값 준비/갱신: a → validation_path. 다음 사용: if not validation_path.is_file(): 에 전달됩니다.
    validation_path=a.data.with_name('validation.json')
    # --- 조건 분기: not validation_path.is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if not validation_path.is_file():p.error('Run validate_detection.py for this dataset first')
    # 값 준비/갱신: json, validation_path → validation. 다음 사용: if not validation.get('valid') or validation.get('manifest_sha256') != digest: 에 전달됩니다.
    validation=json.loads(validation_path.read_text())
    # 값 준비/갱신: a, hashlib → digest. 다음 사용: if not validation.get('valid') or validation.get('manifest_sha256') != digest: 에 전달됩니다.
    digest=hashlib.sha256(a.data.with_name('manifest.json').read_bytes()).hexdigest()
    # --- 조건 분기: not validation.get('valid') or validation.get('manifest_sha256') != digest를 만족할 때 아래 블록을 실행합니다. ---
    if not validation.get('valid') or validation.get('manifest_sha256')!=digest:
        p.error('Dataset validation is missing or stale; run validate_detection.py again')
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import polars as pl
    # 검증 기준: pl.DataFrame({'x': [1]}).height == 1가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
    assert pl.DataFrame({'x':[1]}).height==1
    # 값 준비/갱신: a, datetime → name. 다음 사용: out = ROOT / 'artifacts/training' / name 에 전달됩니다.
    name=a.run_name or datetime.datetime.now().strftime('yolo_cube_box_%Y%m%d_%H%M%S')
    # 값 준비/갱신: ROOT, name → out. 다음 사용: if out.exists(): 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/training' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/training' 와 name → 나눕니다.
    out=ROOT/'artifacts/training'/name
    # --- 조건 분기: out.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if out.exists():p.error('Run directory exists; use a fresh run name to preserve evidence')
    out.mkdir(parents=True)
    # 값 준비/갱신: a, hashlib, str, torch, ultralytics → report. 다음 사용: manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
    report={'status':'running','model':a.model,'device':'cuda:0','gpu':torch.cuda.get_device_name(0),
            'torch':torch.__version__,'ultralytics':ultralytics.__version__,'epochs_requested':a.epochs,
            'dataset':str(a.data),'manifest_sha256':hashlib.sha256(a.data.with_name('manifest.json').read_bytes()).hexdigest(),
            'scope':'simulated object detector only; no ACT policy or hardware motion',
            'initial_weights':'pretrained' if a.model.endswith('.pt') else 'from_scratch'}
    # 값 준비/갱신: out → manifest. 다음 사용: manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: out 와 'run.json' → 나눕니다.
    manifest=out/'run.json'
    # === 처리 단위: save ===
    # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preview_scene.py, src/soarm/control/validate_vision.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/generate_motion.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_web_controller.py
    def save():manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save()
    # === 처리 단위: update_context ===
    # 입력: status
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py, src/soarm/training/train_yolo.py
    def update_context(status):
        # 값 준비/갱신: ROOT → plan_path. 다음 사용: plan = json.loads(plan_path.read_text()) 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/training_plan.json' → 나눕니다.
        plan_path=ROOT/'context/training_plan.json'
        # 값 준비/갱신: json, plan_path → plan. 다음 사용: plan['status'] = 'yolo_training_' + status 에 전달됩니다.
        plan=json.loads(plan_path.read_text())
        # 값 준비/갱신: status → plan['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        plan['status']='yolo_training_'+status
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → plan['active_phase']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        plan['active_phase']='V03'
        # --- 반복 처리: plan['phases']에서 항목을 하나씩 받아 phase에 넣습니다. ---
        for phase in plan['phases']:
            # --- 조건 분기: phase['id'] == 'V03'를 만족할 때 아래 블록을 실행합니다. ---
            if phase['id']=='V03':
                # 값 준비/갱신: status → phase['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                phase['status']='in_progress' if status=='running' else 'implemented_unverified'
                # 값 준비/갱신: ROOT, a, manifest, str → phase['evidence']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                phase['evidence']=[str(manifest.relative_to(ROOT)),str(a.data.with_name('validation.json').relative_to(ROOT))]
                # 값 준비/갱신: report, status → phase['unresolved']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                phase['unresolved']=['Review held-out detector metrics and complete V04/V05 before action episode collection'] if status=='completed' else ['Training in progress' if status=='running' else report.get('error','Training failed')]
        # 계산 순서: json.dumps(plan, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
        plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
        # 값 준비/갱신: ROOT → state_path. 다음 사용: state = json.loads(state_path.read_text()) 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/state.json' → 나눕니다.
        state_path=ROOT/'context/state.json'
        # 값 준비/갱신: json, state_path → state. 다음 사용: state['current_stage'] = 'V03_yolo_training_' + status 에 전달됩니다.
        state=json.loads(state_path.read_text())
        # 값 준비/갱신: status → state['current_stage']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['current_stage']='V03_yolo_training_'+status
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → state['collection_boundary']['training_started']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['collection_boundary']['training_started']=True
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → state['environment']['training_gate']['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['environment']['training_gate']['status']='host_cuda_and_yolo_verified'
        # 값 준비/갱신: status → state['training_extension']['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['training_extension']['status']='yolo_training_'+status
        # 값 준비/갱신: ROOT, manifest, str → state['training_extension']['latest_detector_run']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['training_extension']['latest_detector_run']=str(manifest.relative_to(ROOT))
        # 계산 순서: json.dumps(state, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    update_context('running')
    # Keep auto-downloaded official pretrained weights inside the workspace.
    # 값 준비/갱신: ROOT → weights. 다음 사용: os.chdir(weights) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/training/pretrained' → 나눕니다.
    weights=ROOT/'artifacts/training/pretrained';weights.mkdir(parents=True,exist_ok=True)
    os.chdir(weights)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 값 준비/갱신: YOLO, a → model. 다음 사용: model.train(data=str(a.data), epochs=a.epochs, imgsz=320, batch=a.batch, device=0, workers=0, project=str(out.parent), name=out.name, exist_ok=True, seed=101… 에 전달됩니다.
        model=YOLO(a.model)
        model.train(data=str(a.data),epochs=a.epochs,imgsz=320,batch=a.batch,device=0,
                    workers=0,project=str(out.parent),name=out.name,exist_ok=True,
                    seed=101,deterministic=True,patience=12,amp=True,cache=False,
                    plots=True,save=True,verbose=True,close_mosaic=5)
        # 값 준비/갱신: out → best. 다음 사용: if not best.is_file(): 에 전달됩니다.
        # 계산 순서: out 와 'weights/best.pt' → 나눕니다.
        best=out/'weights/best.pt'
        # --- 조건 분기: not best.is_file()를 만족할 때 아래 블록을 실행합니다. ---
        if not best.is_file():raise RuntimeError('Training did not produce best.pt')
        # 값 준비/갱신: YOLO, best, str → final. 다음 사용: metrics = final.val(data=str(a.data), split='test', imgsz=320, batch=a.batch, device=0, workers=0, project=str(out), name='test', plots=True) 에 전달됩니다.
        final=YOLO(str(best))
        # 값 준비/갱신: a, final, out, str → metrics. 다음 사용: report.update(status='completed', best_checkpoint=str(best.relative_to(ROOT)), test_metrics={k: float(v) for k, v in metrics.results_dict.items()}, best_chec… 에 전달됩니다.
        metrics=final.val(data=str(a.data),split='test',imgsz=320,batch=a.batch,device=0,
                          workers=0,project=str(out),name='test',plots=True)
        # 축약 반복 풀어 읽기:
        #   1. metrics.results_dict.items()에서 값을 꺼내 (k, v)에 대입합니다.
        #   마지막: k를 키, float(v)를 값으로 딕셔너리에 저장합니다.
        report.update(status='completed',best_checkpoint=str(best.relative_to(ROOT)),
                      test_metrics={k:float(v) for k,v in metrics.results_dict.items()},
                      best_checkpoint_sha256=hashlib.sha256(best.read_bytes()).hexdigest())
        save()
        update_context('completed')
        # 값 준비/갱신: ROOT, best, manifest, out, str → pointer. 다음 사용: (ROOT / 'artifacts/training/latest_yolo.json').write_text(json.dumps(pointer, indent=2) + '\n') 에 전달됩니다.
        pointer={'run':str(out.relative_to(ROOT)),'checkpoint':str(best.relative_to(ROOT)),
                 'report':str(manifest.relative_to(ROOT)),'status':'trained_requires_3d_and_closed_loop_validation'}
        # 계산 순서: json.dumps(pointer, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: ROOT 와 'artifacts/training/latest_yolo.json' → 나눕니다.
        (ROOT/'artifacts/training/latest_yolo.json').write_text(json.dumps(pointer,indent=2)+'\n')
        print(json.dumps(report,indent=2,ensure_ascii=False))
    except BaseException as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}');save();update_context('failed');raise

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

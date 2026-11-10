# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""GPU detector evaluation and held-out prediction images; no robot control."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT,require_cuda


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--weights', type=Path) 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    # 계산 순서: ROOT 와 'data/detection/cube_box_v1/dataset.yaml' → 나눕니다.
    p.add_argument('--data',type=Path,default=ROOT/'data/detection/cube_box_v1/dataset.yaml')
    p.add_argument('--source',type=Path,help='Optional image or image directory; otherwise held-out dataset evaluation')
    p.add_argument('--split',choices=['val','test'],default='test')
    # 값 준비/갱신: p → a. 다음 사용: if a.weights is None: 에 전달됩니다.
    a=p.parse_args()
    # --- 조건 분기: a.weights is None를 만족할 때 아래 블록을 실행합니다. ---
    if a.weights is None:
        # 값 준비/갱신: ROOT → pointer. 다음 사용: if not pointer.is_file(): 에 전달됩니다.
        # 계산 순서: ROOT 와 'artifacts/training/latest_yolo.json' → 나눕니다.
        pointer=ROOT/'artifacts/training/latest_yolo.json'
        # --- 조건 분기: not pointer.is_file()를 만족할 때 아래 블록을 실행합니다. ---
        if not pointer.is_file():p.error('No completed detector run; train YOLO or supply --weights first')
        # 값 준비/갱신: ROOT, json, pointer → a.weights. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: ROOT 와 json.loads(pointer.read_text())['checkpoint'] → 나눕니다.
        a.weights=ROOT/json.loads(pointer.read_text())['checkpoint']
    # 값 준비/갱신: a → a.weights. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    a.weights=a.weights.resolve()
    # --- 조건 분기: not a.weights.is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if not a.weights.is_file():p.error(f'Checkpoint does not exist: {a.weights}')
    # --- 조건 분기: not a.data.is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if not a.data.is_file():p.error('Dataset YAML does not exist')
    require_cuda()
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from ultralytics import YOLO
    # 값 준비/갱신: YOLO, a, str → model. 다음 사용: results = model.predict(source=str(a.source.resolve()), device=0, imgsz=320, conf=0.25, save=True, save_txt=True, project=str(out), name='predictions', exist… 에 전달됩니다.
    model=YOLO(str(a.weights))
    # 값 준비/갱신: ROOT, datetime → out. 다음 사용: out.mkdir(parents=True, exist_ok=False) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/training' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/training' 와 datetime.datetime.now().strftime('yolo_evaluation_%Y%m%d_%H%M%S') → 나눕니다.
    out=ROOT/'artifacts/training'/datetime.datetime.now().strftime('yolo_evaluation_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    # --- 조건 분기: a.source를 만족할 때 아래 블록을 실행합니다. ---
    if a.source:
        # --- 조건 분기: not a.source.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if not a.source.exists():p.error('Prediction source does not exist')
        # 값 준비/갱신: a, model, out, str → results. 다음 사용: report = {'checkpoint': str(a.weights), 'source': str(a.source), 'predicted_images': len(results)} 에 전달됩니다.
        results=model.predict(source=str(a.source.resolve()),device=0,imgsz=320,conf=.25,
                              save=True,save_txt=True,project=str(out),name='predictions',exist_ok=True)
        # 값 준비/갱신: a, len, results, str → report. 다음 사용: (out / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
        report={'checkpoint':str(a.weights),'source':str(a.source),'predicted_images':len(results)}
    else:
        # 값 준비/갱신: a, model, out, str → metrics. 다음 사용: report = {'checkpoint': str(a.weights), 'split': a.split, 'metrics': {k: float(v) for k, v in metrics.results_dict.items()}} 에 전달됩니다.
        metrics=model.val(data=str(a.data.resolve()),split=a.split,device=0,imgsz=320,batch=4,
                          workers=0,plots=True,project=str(out),name=a.split,exist_ok=True)
        # 값 준비/갱신: a, float, k, metrics, str, v → report. 다음 사용: (out / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. metrics.results_dict.items()에서 값을 꺼내 (k, v)에 대입합니다.
        #   마지막: k를 키, float(v)를 값으로 딕셔너리에 저장합니다.
        report={'checkpoint':str(a.weights),'split':a.split,'metrics':{k:float(v) for k,v in metrics.results_dict.items()}}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'evaluation.json' → 나눕니다.
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

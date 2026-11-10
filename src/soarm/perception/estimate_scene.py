# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Live CUDA YOLO + simulated RGB-D position estimate in a static scene. No robot rollout."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
from soarm.perception.detector import YoloDetector
from soarm.perception.geometry import PositionEstimator,GeometryConfig


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--weights', type=Path) 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    p.add_argument('--camera',choices=['front','wrist','both'],default='both')
    p.add_argument('--pose',choices=['initial','approach'],default='approach')
    p.add_argument('--confidence',type=float,default=.25)
    # 값 준비/갱신: p → a. 다음 사용: if not 0 < a.confidence < 1: 에 전달됩니다.
    a=p.parse_args()
    # --- 조건 분기: not 0 < a.confidence < 1를 만족할 때 아래 블록을 실행합니다. ---
    if not 0<a.confidence<1:p.error('confidence must be between 0 and 1')
    # --- 조건 분기: a.weights is None를 만족할 때 아래 블록을 실행합니다. ---
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    # 값 준비/갱신: YoloDetector, a → detector. 다음 사용: report = {'mode': 'live_cuda_yolo_simulated_rgbd', 'checkpoint_sha256': detector.sha256, 'initial_pose': a.pose, 'robot_rollout': False, 'results': []} 에 전달됩니다.
    detector=YoloDetector(a.weights,a.confidence)
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from soarm.box_task import BoxTask
    from soarm.vision import Cameras
    from PIL import Image,ImageDraw
    import mujoco
    # 값 준비/갱신: BoxTask → task. 다음 사용: task.data.qpos[:5] = task.ik([0.195, 0, 0.07]) 에 전달됩니다.
    task=BoxTask()
    # --- 조건 분기: a.pose == 'approach'를 만족할 때 아래 블록을 실행합니다. ---
    if a.pose=='approach':
        # Set initial render pose only, not physics motion or a vision-control action.
        # 값 준비/갱신: task → task.data.qpos[:5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.qpos[:5]=task.ik([.195,0,.07]);task.data.qpos[5]=.8
        mujoco.mj_forward(task.model,task.data)
    # 값 준비/갱신: Cameras, task → cameras. 다음 사용: frame = cameras.capture(camera) 에 전달됩니다.
    cameras=Cameras(task);estimator=PositionEstimator(GeometryConfig(confidence_threshold=a.confidence))
    # 값 준비/갱신: ROOT, datetime → out. 다음 사용: out.mkdir(parents=True, exist_ok=False) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/perception' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/perception' 와 datetime.datetime.now().strftime('live_positions_%Y%m%d_%H%M%S') → 나눕니다.
    out=ROOT/'artifacts/perception'/datetime.datetime.now().strftime('live_positions_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    # 값 준비/갱신: a, detector → report. 다음 사용: report['results'].append(result) 에 전달됩니다.
    report={'mode':'live_cuda_yolo_simulated_rgbd','checkpoint_sha256':detector.sha256,'initial_pose':a.pose,
            'robot_rollout':False,'results':[]}
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: ['front', 'wrist'] if a.camera == 'both' else [a.camera]에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in (['front','wrist'] if a.camera=='both' else [a.camera]):
            # 값 준비/갱신: camera, cameras → frame. 다음 사용: result = estimator.estimate(frame, detections) 에 전달됩니다.
            frame=cameras.capture(camera);detections=detector(frame.rgb)
            # 값 준비/갱신: detections, estimator, frame → result. 다음 사용: for name, pose in result['poses'].items(): 에 전달됩니다.
            result=estimator.estimate(frame,detections);report['results'].append(result)
            # 값 준비/갱신: Image, frame → image. 다음 사용: image.save(out / (camera + '.png')) 에 전달됩니다.
            image=Image.fromarray(frame.rgb);draw=ImageDraw.Draw(image)
            # --- 반복 처리: detections에서 항목을 하나씩 받아 d에 넣습니다. ---
            for d in detections:draw.rectangle(d.xyxy,outline='yellow',width=1)
            # --- 반복 처리: result['poses'].items()에서 항목을 하나씩 받아 (name, pose)에 넣습니다. ---
            for name,pose in result['poses'].items():
                # 값 준비/갱신: frame, pose → uv. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                uv=frame.project([pose['center_world']])[0];u,v=map(float,uv)
                # 계산 순서: v 와 3 → 더합니다.
                # 계산 순서: u 와 3 → 더합니다.
                # 계산 순서: v 와 3 → 뺍니다.
                # 계산 순서: u 와 3 → 뺍니다.
                draw.ellipse([u-3,v-3,u+3,v+3],fill='white')
                # 계산 순서: u 와 4 → 더합니다.
                draw.text((u+4,v),name,fill='white')
            # 계산 순서: camera 와 '.png' → 더합니다.
            # 계산 순서: out 와 camera + '.png' → 나눕니다.
            image.save(out/(camera+'.png'))
    finally:cameras.close()
    # 계산 순서: json.dumps(report, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'positions.json' → 나눕니다.
    (out/'positions.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    # --- 조건 분기: any((r['status'] != 'valid' for r in report['results']))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. report['results']에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['status'] != 'valid'를 요청될 때 하나씩 생성합니다.
    if any(r['status']!='valid' for r in report['results']):raise SystemExit(1)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

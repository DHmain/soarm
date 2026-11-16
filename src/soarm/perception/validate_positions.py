# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Validate static RGB-D positions using live GPU YOLO or exact-image cached GPU detections.

Object truth is read only by this evaluator after estimation, never by PositionEstimator.
No physics rollout, action collection or hardware motion is performed.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
from soarm.training.prepare_detection import configure_scene
from soarm.box_task import BoxTask
from soarm.vision import Cameras
from soarm.perception.geometry import Detection,PositionEstimator,square_yaw
import numpy as np
from PIL import Image,ImageDraw


# === 처리 단위: cached_detections ===
# 입력: path, width, height
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/validate_positions.py
def cached_detections(path,width,height):
    # No confidence was saved by the earlier predict(save_txt=True) run.
    # --- 조건 분기: not path.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if not path.exists():return []
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result. 다음 사용: result.append(Detection(['cube', 'box'][int(cls)], xyxy, values[5] if len(values) == 6 else None, 'cached_official_gpu_prediction')) 에 전달됩니다.
    result=[]
    # --- 반복 처리: path.read_text().splitlines()에서 항목을 하나씩 받아 row에 넣습니다. ---
    for row in path.read_text().splitlines():
        # 값 준비/갱신: float, list, map, row → values. 다음 사용: if len(values) not in (5, 6) or values[0] not in (0, 1): 에 전달됩니다.
        values=list(map(float,row.split()))
        # --- 조건 분기: len(values) not in (5, 6) or values[0] not in (0, 1)를 만족할 때 아래 블록을 실행합니다. ---
        if len(values) not in (5,6) or values[0] not in (0,1):raise ValueError('Invalid cached YOLO label')
        # 값 준비/갱신: values → (cls, cx, cy, w, h). 다음 사용: xyxy = ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height) 에 전달됩니다.
        cls,cx,cy,w,h=values[:5]
        # 값 준비/갱신: cx, cy, h, height, w, width → xyxy. 다음 사용: result.append(Detection(['cube', 'box'][int(cls)], xyxy, values[5] if len(values) == 6 else None, 'cached_official_gpu_prediction')) 에 전달됩니다.
        # 계산 순서: h 와 2 → 나눕니다.
        # 계산 순서: cy 와 h / 2 → 더합니다.
        # 계산 순서: cy + h / 2 와 height → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: w 와 2 → 나눕니다.
        # 계산 순서: cx 와 w / 2 → 더합니다.
        # 계산 순서: cx + w / 2 와 width → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: h 와 2 → 나눕니다.
        # 계산 순서: cy 와 h / 2 → 뺍니다.
        # 계산 순서: cy - h / 2 와 height → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: w 와 2 → 나눕니다.
        # 계산 순서: cx 와 w / 2 → 뺍니다.
        # 계산 순서: cx - w / 2 와 width → 곱합니다 (배열이면 원소별 곱).
        xyxy=((cx-w/2)*width,(cy-h/2)*height,(cx+w/2)*width,(cy+h/2)*height)
        result.append(Detection(['cube','box'][int(cls)],xyxy,values[5] if len(values)==6 else None,'cached_official_gpu_prediction'))
    # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result


# === 처리 단위: summarize ===
# 입력: records, xy_limit, z_limit
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/validate_positions.py
def summarize(records,xy_limit,z_limit,task_mode="cube_box"):
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → groups. 다음 사용: groups[f'{camera}_{label}'] = {'expected': len(selected), 'estimated': len(measured), 'within_tolerance': len(passed), 'max_xy_m': max((e['xy_m'] for e in me… 에 전달됩니다.
    groups={}
    # --- 반복 처리: [('front', 'cube'), ('front', 'box'), ('wrist', 'cube')]에서 항목을 하나씩 받아 (camera, label)에 넣습니다. ---
    for camera,label in [('front','cube'),('front','box'),('wrist','cube')]:
        # 값 준비/갱신: camera, label, r, records → selected. 다음 사용: measured = [r['errors'][label] for r in selected if label in r['errors']] 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. records에서 값을 꺼내 r에 대입합니다.
        #      r['camera'] == camera and label in r['expected_classes']가 참인 항목만 남깁니다.
        #   마지막: r를 계산하여 리스트에 순서대로 모읍니다.
        selected=[r for r in records if r['camera']==camera and label in r['expected_classes']]
        # 값 준비/갱신: label, r, selected → measured. 다음 사용: passed = [e for e in measured if e['xy_m'] <= xy_limit and e['z_m'] <= z_limit] 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. selected에서 값을 꺼내 r에 대입합니다.
        #      label in r['errors']가 참인 항목만 남깁니다.
        #   마지막: r['errors'][label]를 계산하여 리스트에 순서대로 모읍니다.
        measured=[r['errors'][label] for r in selected if label in r['errors']]
        # 값 준비/갱신: e, measured, xy_limit, z_limit → passed. 다음 사용: groups[f'{camera}_{label}'] = {'expected': len(selected), 'estimated': len(measured), 'within_tolerance': len(passed), 'max_xy_m': max((e['xy_m'] for e in me… 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #      e['xy_m'] <= xy_limit and e['z_m'] <= z_limit가 참인 항목만 남깁니다.
        #   마지막: e를 계산하여 리스트에 순서대로 모읍니다.
        passed=[e for e in measured if e['xy_m']<=xy_limit and e['z_m']<=z_limit]
        # 값 준비/갱신: all, e, float, len, max, measured, np, passed, selected → groups[f'{camera}_{label}']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e['xy_m']를 요청될 때 하나씩 생성합니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e['xyz_m']를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e['xyz_m']를 요청될 때 하나씩 생성합니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e['z_m']를 요청될 때 하나씩 생성합니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e['yaw_deg_mod90']를 요청될 때 하나씩 생성합니다.
        # 축약 반복 풀어 읽기:
        #   1. measured에서 값을 꺼내 e에 대입합니다.
        #   마지막: e.get('safe_region_contained_with_clearance', True)를 요청될 때 하나씩 생성합니다.
        groups[f'{camera}_{label}']={'expected':len(selected),'estimated':len(measured),'within_tolerance':len(passed),
            'max_xy_m':max((e['xy_m'] for e in measured),default=None),
            'mean_3d_m':float(np.mean([e['xyz_m'] for e in measured])) if measured else None,
            'max_3d_m':max((e['xyz_m'] for e in measured),default=None),
            'max_z_m':max((e['z_m'] for e in measured),default=None),
            'max_yaw_deg_mod90':max((e['yaw_deg_mod90'] for e in measured),default=None),
            'safe_regions_contained':all(e.get('safe_region_contained_with_clearance',True) for e in measured)}
    # 값 준비/갱신: r, records → negatives. 다음 사용: false_positive = sum(('cube' in r['estimate']['poses'] for r in negatives)) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. records에서 값을 꺼내 r에 대입합니다.
    #      r['camera'] == 'wrist' and 'cube' not in r['expected_classes']가 참인 항목만 남깁니다.
    #   마지막: r를 계산하여 리스트에 순서대로 모읍니다.
    negatives=[r for r in records if r['camera']=='wrist' and 'cube' not in r['expected_classes']]
    # 값 준비/갱신: negatives, r, sum → false_positive. 다음 사용: passed = all((g['expected'] > 0 and g['within_tolerance'] == g['expected'] and g['safe_regions_contained'] and (g['max_yaw_deg_mod90'] <= 5.0) for g in group… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. negatives에서 값을 꺼내 r에 대입합니다.
    #   마지막: 'cube' in r['estimate']['poses']를 요청될 때 하나씩 생성합니다.
    false_positive=sum('cube' in r['estimate']['poses'] for r in negatives)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → paired. 다음 사용: paired.setdefault(r['scene'], {})[r['camera']] = r['estimate']['poses']['cube']['center_world'] 에 전달됩니다.
    paired={}
    # --- 반복 처리: records에서 항목을 하나씩 받아 r에 넣습니다. ---
    for r in records:
        # --- 조건 분기: 'cube' in r['estimate']['poses']를 만족할 때 아래 블록을 실행합니다. ---
        if 'cube' in r['estimate']['poses']:paired.setdefault(r['scene'],{})[r['camera']]=r['estimate']['poses']['cube']['center_world']
    # 값 준비/갱신: float, np, paired, v → disagreements. 다음 사용: passed = all((g['expected'] > 0 and g['within_tolerance'] == g['expected'] and g['safe_regions_contained'] and (g['max_yaw_deg_mod90'] <= 5.0) for g in group… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. paired.values()에서 값을 꺼내 v에 대입합니다.
    #      'front' in v and 'wrist' in v가 참인 항목만 남깁니다.
    #   마지막: float(np.linalg.norm(np.array(v['front'])[:2] - np.array(v['wrist'])[:2]))를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: np.array(v['front'])[:2] 와 np.array(v['wrist'])[:2] → 뺍니다.
    disagreements=[float(np.linalg.norm(np.array(v['front'])[:2]-np.array(v['wrist'])[:2])) for v in paired.values() if 'front' in v and 'wrist' in v]
    # 값 준비/갱신: all, bool, disagreements, false_positive, g, groups, max, xy_limit → passed. 다음 사용: return {'passed': passed, 'groups': groups, 'negative_wrist_frames': len(negatives), 'negative_wrist_false_poses': false_positive, 'paired_camera_count': len… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. groups.values()에서 값을 꺼내 g에 대입합니다.
    #   마지막: g['expected'] > 0 and g['within_tolerance'] == g['expected'] and g['safe_regions_contained'] and (g['max_yaw_deg_mod90'] <= 5.0)를 요청될 때 하나씩 생성합니다.
    passed=all(g['expected']>0 and g['within_tolerance']==g['expected'] and g['safe_regions_contained'] and g['max_yaw_deg_mod90']<=5. for key,g in groups.items() if task_mode=='cube_box' or key!='front_box') and false_positive==0 and bool(disagreements) and max(disagreements)<=xy_limit
    # --- 결과 반환: {'passed': passed, 'groups': groups, 'negative_wrist_frames': len(negatives), 'negative_wrist_false_poses': false_positive, 'paired_camera_count': len(disagreements), 'max_front…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'passed':passed,'groups':groups,'negative_wrist_frames':len(negatives),
            'negative_wrist_false_poses':false_positive,'paired_camera_count':len(disagreements),
            'max_front_wrist_xy_disagreement_m':max(disagreements,default=None),
            'xy_tolerance_m':xy_limit,'z_tolerance_m':z_limit}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--mode', choices=['replay', 'live'], default='replay') 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['replay','live'],default='replay')
    # 계산 순서: ROOT 와 'data/detection/cube_box_v1' → 나눕니다.
    p.add_argument('--dataset',type=Path,default=ROOT/'data/detection/cube_box_v1')
    # 계산 순서: ROOT 와 'artifacts/training/yolo_evaluation_20261103_153323/predictions' → 나눕니다.
    p.add_argument('--predictions',type=Path,default=ROOT/'artifacts/training/yolo_evaluation_20261103_153323/predictions')
    p.add_argument('--weights',type=Path)
    p.add_argument('--scenes',type=int,default=30)
    p.add_argument('--xy-tolerance-mm',type=float,default=4.)
    p.add_argument('--z-tolerance-mm',type=float,default=2.)
    p.add_argument('--output',type=Path)
    # 값 준비/갱신: p → a. 다음 사용: if a.scenes < 1 or a.xy_tolerance_mm <= 0 or a.z_tolerance_mm <= 0: 에 전달됩니다.
    p.add_argument("--task",choices=["cube_box","cube_grasp"],default="cube_box")
    a=p.parse_args()
    # --- 조건 분기: a.scenes < 1 or a.xy_tolerance_mm <= 0 or a.z_tolerance_mm <= 0를 만족할 때 아래 블록을 실행합니다. ---
    if a.scenes<1 or a.xy_tolerance_mm<=0 or a.z_tolerance_mm<=0:p.error('Scene count and tolerances must be positive')
    # 값 준비/갱신: a → dataset. 다음 사용: if Path(prediction_report['source']).resolve() != (dataset / 'images/test').resolve(): 에 전달됩니다.
    dataset=a.dataset.resolve();manifest=json.loads((dataset/'manifest.json').read_text())
    # --- 조건 분기: a.weights is None를 만족할 때 아래 블록을 실행합니다. ---
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    # 값 준비/갱신: a → a.weights. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    a.weights=a.weights.resolve();weight_hash=hashlib.sha256(a.weights.read_bytes()).hexdigest()
    # 값 준비/갱신: ROOT, hashlib → model_hash. 다음 사용: if model_hash != manifest['model_hash']: 에 전달됩니다.
    # 계산 순서: ROOT 와 'scenes/cube_box.xml' → 나눕니다.
    model_hash=hashlib.sha256((ROOT/'scenes/cube_box.xml').read_bytes()).hexdigest()
    # --- 조건 분기: model_hash != manifest['model_hash']를 만족할 때 아래 블록을 실행합니다. ---
    if model_hash!=manifest['model_hash']:p.error('Scene model changed; cached image replay is invalid')
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → detector. 다음 사용: detections = detector(frame.rgb) if detector else cached_detections(a.predictions / 'labels' / (name + '.txt'), cameras.width, cameras.height) 에 전달됩니다.
    detector=None
    # --- 조건 분기: a.mode == 'live'를 만족할 때 아래 블록을 실행합니다. ---
    if a.mode=='live':
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.perception.detector import YoloDetector
        # 값 준비/갱신: YoloDetector, a → detector. 다음 사용: detections = detector(frame.rgb) if detector else cached_detections(a.predictions / 'labels' / (name + '.txt'), cameras.width, cameras.height) 에 전달됩니다.
        detector=YoloDetector(a.weights)
    else:
        # 값 준비/갱신: a, json → prediction_report. 다음 사용: checkpoint = Path(prediction_report['checkpoint']) 에 전달됩니다.
        # 계산 순서: a.predictions.parent 와 'evaluation.json' → 나눕니다.
        prediction_report=json.loads((a.predictions.parent/'evaluation.json').read_text())
        # 값 준비/갱신: Path, prediction_report → checkpoint. 다음 사용: if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != weight_hash: 에 전달됩니다.
        checkpoint=Path(prediction_report['checkpoint'])
        # --- 조건 분기: hashlib.sha256(checkpoint.read_bytes()).hexdigest() != weight_hash를 만족할 때 아래 블록을 실행합니다. ---
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=weight_hash:p.error('Cached predictions come from a different checkpoint')
        # --- 조건 분기: Path(prediction_report['source']).resolve() != (dataset / 'images/test').resolve()를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: dataset 와 'images/test' → 나눕니다.
        if Path(prediction_report['source']).resolve()!=(dataset/'images/test').resolve():p.error('Cached prediction source is not this dataset test split')
    # 값 준비/갱신: ROOT, a, datetime → out. 다음 사용: out = out.resolve() 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/perception' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/perception' 와 datetime.datetime.now().strftime('positions_%Y%m%d_%H%M%S') → 나눕니다.
    out=a.output or ROOT/'artifacts/perception'/datetime.datetime.now().strftime('positions_%Y%m%d_%H%M%S')
    # 값 준비/갱신: out → out. 다음 사용: image.save(out / (name + '.png')) 에 전달됩니다.
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    # 값 준비/갱신: BoxTask → task. 다음 사용: configure_scene(task, rng, scene) 에 전달됩니다.
    task=BoxTask();cameras=Cameras(task);estimator=PositionEstimator()
    # 값 준비/갱신: manifest, np → rng. 다음 사용: configure_scene(task, rng, scene) 에 전달됩니다.
    rng=np.random.default_rng(manifest['seed'])
    # 값 준비/갱신: manifest, r → expected. 다음 사용: selected = sorted({scene for scene, _ in expected})[:a.scenes] 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. manifest['samples']에서 값을 꺼내 r에 대입합니다.
    #      r['split'] == 'test'가 참인 항목만 남깁니다.
    #   마지막: (r['scene'], r['camera'])를 키, r를 값으로 딕셔너리에 저장합니다.
    expected={(r['scene'],r['camera']):r for r in manifest['samples'] if r['split']=='test'}
    # 값 준비/갱신: a, expected, scene, sorted → selected. 다음 사용: for scene in range(max(selected) + 1): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. expected에서 값을 꺼내 (scene, _)에 대입합니다.
    #   마지막: scene를 계산하여 집합에 중복 없이 모읍니다.
    selected=sorted({scene for scene,_ in expected})[:a.scenes]
    # 값 준비/갱신: ROOT, hashlib, p, str → source_hashes. 다음 사용: summary['source_unchanged_during_validation'] = all((hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value for name, value in source_hashes.items())) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. (ROOT / 'src/soarm/perception').glob('*.py')에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p.relative_to(ROOT))를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: ROOT 와 'src/soarm/perception' → 나눕니다.
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"src/soarm/perception").glob("*.py")}
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → records. 다음 사용: records.append(row) 에 전달됩니다.
    records=[]
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: range(max(selected) + 1)에서 항목을 하나씩 받아 scene에 넣습니다. ---
        # 계산 순서: max(selected) 와 1 → 더합니다.
        for scene in range(max(selected)+1):
            configure_scene(task,rng,scene)
            # --- 조건 분기: scene not in selected를 만족할 때 아래 블록을 실행합니다. ---
            if scene not in selected:continue
            # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 cam에 넣습니다. ---
            for cam in ['front','wrist']:
                # 값 준비/갱신: cam, expected, scene → sample. 다음 사용: row = {'scene': scene, 'camera': cam, 'expected_classes': [['cube', 'box'][i] for i in sample['classes']], 'rgb_hash_verified': True, 'estimate': estimate, '… 에 전달됩니다.
                sample=expected[(scene,cam)];name=f'{scene:05d}_{cam}'
                # 값 준비/갱신: cam, cameras → frame. 다음 사용: Image.fromarray(frame.rgb).save(encoded, format='JPEG', quality=95) 에 전달됩니다.
                frame=cameras.capture(cam)
                # Require exact JPEG equality before applying stored GPU detections to depth.
                # 값 준비/갱신: io → encoded. 다음 사용: if hashlib.sha256(encoded.getvalue()).hexdigest() != hashlib.sha256((dataset / 'images/test' / (name + '.jpg')).read_bytes()).hexdigest(): 에 전달됩니다.
                encoded=io.BytesIO();Image.fromarray(frame.rgb).save(encoded,format='JPEG',quality=95)
                # --- 조건 분기: hashlib.sha256(encoded.getvalue()).hexdigest() != hashlib.sha256((dataset / 'images/test' / (name + '.jpg')).read_bytes()).hexdigest()를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: name 와 '.jpg' → 더합니다.
                # 계산 순서: dataset 와 'images/test' → 나눕니다.
                # 계산 순서: dataset / 'images/test' 와 name + '.jpg' → 나눕니다.
                rgb_hash_verified = hashlib.sha256(encoded.getvalue()).hexdigest()==hashlib.sha256((dataset/'images/test'/(name+'.jpg')).read_bytes()).hexdigest()
                # Cached detections require exact pixels; live detections use this frame directly.
                if a.mode == 'replay' and not rgb_hash_verified:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise RuntimeError(f'Rendered image does not match cached dataset snapshot: {name}')
                # 값 준비/갱신: a, cached_detections, cameras, detector, frame, name → detections. 다음 사용: estimate = estimator.estimate(frame, detections) 에 전달됩니다.
                # 계산 순서: name 와 '.txt' → 더합니다.
                # 계산 순서: a.predictions 와 'labels' → 나눕니다.
                # 계산 순서: a.predictions / 'labels' 와 name + '.txt' → 나눕니다.
                detections=detector(frame.rgb) if detector else cached_detections(a.predictions/'labels'/(name+'.txt'),cameras.width,cameras.height)
                # 값 준비/갱신: detections, estimator, frame → estimate. 다음 사용: for label, pose in estimate['poses'].items(): 에 전달됩니다.
                estimate=estimator.estimate(frame,detections)
                # Evaluation truth starts here; never passed to the estimator.
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → errors. 다음 사용: errors[label] = {'xy_m': float(np.linalg.norm(delta[:2])), 'z_m': float(abs(delta[2])), 'xyz_m': float(np.linalg.norm(delta)), 'yaw_deg_mod90': float(abs(np.… 에 전달됩니다.
                errors={}
                # --- 반복 처리: estimate['poses'].items()에서 항목을 하나씩 받아 (label, pose)에 넣습니다. ---
                for label,pose in estimate['poses'].items():
                    # 값 준비/갱신: label, task → truth. 다음 사용: delta = np.array(pose['center_world']) - truth 에 전달됩니다.
                    truth=task.data.body(label).xpos.copy()
                    # 값 준비/갱신: label, task → R. 다음 사용: truth_yaw = np.arctan2(R[1, 0], R[0, 0]) 에 전달됩니다.
                    R=task.data.body(label).xmat.reshape(3,3)
                    # 값 준비/갱신: R, np → truth_yaw. 다음 사용: errors[label] = {'xy_m': float(np.linalg.norm(delta[:2])), 'z_m': float(abs(delta[2])), 'xyz_m': float(np.linalg.norm(delta)), 'yaw_deg_mod90': float(abs(np.… 에 전달됩니다.
                    truth_yaw=np.arctan2(R[1,0],R[0,0])
                    # 값 준비/갱신: np, pose, truth → delta. 다음 사용: errors[label] = {'xy_m': float(np.linalg.norm(delta[:2])), 'z_m': float(abs(delta[2])), 'xyz_m': float(np.linalg.norm(delta)), 'yaw_deg_mod90': float(abs(np.… 에 전달됩니다.
                    # 계산 순서: np.array(pose['center_world']) 와 truth → 뺍니다.
                    delta=np.array(pose['center_world'])-truth
                    # 값 준비/갱신: abs, delta, float, np, pose, square_yaw, truth_yaw → errors[label]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    # 계산 순서: pose['yaw_rad'] 와 truth_yaw → 뺍니다.
                    errors[label]={'xy_m':float(np.linalg.norm(delta[:2])),'z_m':float(abs(delta[2])),
                                   'xyz_m':float(np.linalg.norm(delta)),
                                   'yaw_deg_mod90':float(abs(np.rad2deg(square_yaw(pose['yaw_rad']-truth_yaw))))}
                    # --- 조건 분기: label == 'box'를 만족할 때 아래 블록을 실행합니다. ---
                    if label=='box':
                        # 값 준비/갱신: R, np, pose, truth → local. 다음 사용: required = np.abs(local) + estimator.config.cube_size / np.sqrt(2) + estimator.config.clearance 에 전달됩니다.
                        # 계산 순서: np.array(pose['safe_center_polygon_world_xy']) 와 truth[:2] → 뺍니다.
                        # 계산 순서: np.array(pose['safe_center_polygon_world_xy']) - truth[:2] 와 R[:2, :2] → 행렬 곱을 계산합니다.
                        local=(np.array(pose['safe_center_polygon_world_xy'])-truth[:2])@R[:2,:2]
                        # 값 준비/갱신: estimator, local, np → required. 다음 사용: errors[label]['safe_region_contained_with_clearance'] = bool(np.all(required <= estimator.config.box_inner_size / 2 + 1e-09)) 에 전달됩니다.
                        # 계산 순서: estimator.config.cube_size 와 np.sqrt(2) → 나눕니다.
                        # 계산 순서: np.abs(local) 와 estimator.config.cube_size / np.sqrt(2) → 더합니다.
                        # 계산 순서: np.abs(local) + estimator.config.cube_size / np.sqrt(2) 와 estimator.config.clearance → 더합니다.
                        required=np.abs(local)+estimator.config.cube_size/np.sqrt(2)+estimator.config.clearance
                        # 값 준비/갱신: bool, estimator, np, required → errors[label]['safe_region_contained_with_clearance']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                        # 계산 순서: estimator.config.box_inner_size 와 2 → 나눕니다.
                        # 계산 순서: estimator.config.box_inner_size / 2 와 1e-09 → 더합니다.
                        errors[label]['safe_region_contained_with_clearance']=bool(np.all(required<=estimator.config.box_inner_size/2+1e-9))
                # 값 준비/갱신: cam, errors, estimate, i, sample, scene → row. 다음 사용: records.append(row) 에 전달됩니다.
                # 축약 반복 풀어 읽기:
                #   1. sample['classes']에서 값을 꺼내 i에 대입합니다.
                #   마지막: ['cube', 'box'][i]를 계산하여 리스트에 순서대로 모읍니다.
                row={'scene':scene,'camera':cam,'expected_classes':[['cube','box'][i] for i in sample['classes']],
                     'rgb_hash_verified':rgb_hash_verified,'estimate':estimate,'errors':errors}
                records.append(row)
                # --- 조건 분기: len(records) <= 4를 만족할 때 아래 블록을 실행합니다. ---
                if len(records)<=4:
                    # 값 준비/갱신: Image, frame → image. 다음 사용: image.save(out / (name + '.png')) 에 전달됩니다.
                    image=Image.fromarray(frame.rgb);draw=ImageDraw.Draw(image)
                    # --- 반복 처리: detections에서 항목을 하나씩 받아 d에 넣습니다. ---
                    for d in detections:draw.rectangle(d.xyxy,outline='yellow',width=1)
                    # 계산 순서: name 와 '.png' → 더합니다.
                    # 계산 순서: out 와 name + '.png' → 나눕니다.
                    image.save(out/(name+'.png'))
                # 축약 반복 풀어 읽기:
                #   1. errors.items()에서 값을 꺼내 (k, e)에 대입합니다.
                #   마지막: k를 키, round(e['xyz_m'] * 1000, 3)를 값으로 딕셔너리에 저장합니다.
                # 계산 순서: e['xyz_m'] 와 1000 → 곱합니다 (배열이면 원소별 곱).
                print(name,{k:round(e['xyz_m']*1000,3) for k,e in errors.items()},estimate['rejected'],flush=True)
    finally:cameras.close()
    # 값 준비/갱신: a, records, summarize → summary. 다음 사용: summary['source_unchanged_during_validation'] = all((hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value for name, value in source_hashes.items())) 에 전달됩니다.
    # 계산 순서: a.z_tolerance_mm 와 1000 → 나눕니다.
    # 계산 순서: a.xy_tolerance_mm 와 1000 → 나눕니다.
    summary=summarize(records,a.xy_tolerance_mm/1000,a.z_tolerance_mm/1000,a.task)
    # 값 준비/갱신: ROOT, all, hashlib, name, source_hashes, value → summary['source_unchanged_during_validation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 축약 반복 풀어 읽기:
    #   1. source_hashes.items()에서 값을 꺼내 (name, value)에 대입합니다.
    #   마지막: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value를 요청될 때 하나씩 생성합니다.
    # 계산 순서: ROOT 와 name → 나눕니다.
    summary['source_unchanged_during_validation']=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in source_hashes.items())
    # 값 준비/갱신: summary → summary['passed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    summary['passed'] &= summary['source_unchanged_during_validation']
    # 값 준비/갱신: a, dataset, hashlib, records, source_hashes, summary, weight_hash → report. 다음 사용: (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: dataset 와 'manifest.json' → 나눕니다.
    report={'task_mode':a.task,'schema_version':1,'mode':a.mode,'summary':summary,'checkpoint_sha256':weight_hash,
            'dataset_manifest_sha256':hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest(),
            'source_hashes':source_hashes,
            'assumptions':['Simulated RGB-D, red cube and blue container, known dimensions','Calibrated simulated camera extrinsics; provisional real wrist calibration'],
            'limitations':['Static scenes only; no vision-controlled robot rollout','Replay uses exact-image stored GPU predictions without rerunning YOLO in this session' if a.mode=='replay' else 'Live CUDA detections on reconstructed static test scenes','Cached labels have no saved confidence; no confidence values are fabricated','Detector held-out scenes reused for geometry development; independent new-seed testing remains pending'],
            'records':records}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'report.json' → 나눕니다.
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    # --- 조건 분기: summary['passed']를 만족할 때 아래 블록을 실행합니다. ---
    if summary['passed']:
        # 계산 순서: out 와 'report.json' → 나눕니다.
        # 계산 순서: json.dumps({'report': str((out / 'report.json').relative_to(ROOT)), 'mode': a.mode, 'status': 'passed_static_geometry_only'}, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: ROOT 와 'artifacts/perception/latest_positions.json' → 나눕니다.
        (ROOT/'artifacts/perception'/('latest_grasp_positions.json' if a.task=='cube_grasp' else 'latest_positions.json')).write_text(json.dumps({'report':str((out/'report.json').relative_to(ROOT)),'mode':a.mode,'status':'passed_static_geometry_only'},indent=2)+'\n')
    # --- 조건 분기: a.mode == 'live'를 만족할 때 아래 블록을 실행합니다. ---
    if a.mode=='live':
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.progress import update_phase
        # 계산 순서: out 와 'report.json' → 나눕니다.
        update_phase('V04','verified' if summary['passed'] and a.task=='cube_box' else 'implemented_unverified',
                     [str((out/'report.json').relative_to(ROOT))],
                     ['Static live RGB-D check only; independent seeds and V05 motion remain separate'])
    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
    raise SystemExit(0 if summary['passed'] else 1)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

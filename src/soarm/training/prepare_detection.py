# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Generate official YOLO image/label dataset; no model training or hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
# 계산 순서: ROOT 와 'src' → 나눕니다.
sys.path.insert(0,str(ROOT/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.box_task import BoxTask
from soarm.vision import Cameras
import mujoco
import numpy as np
from PIL import Image


# === 처리 단위: configure_scene ===
# 입력: task, rng, idx
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/validate_positions.py, src/soarm/training/prepare_detection.py
def configure_scene(task, rng, idx):
    # 값 준비/갱신: rng → task.cube_delta. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.cube_delta=rng.uniform([-.012,-.012],[.012,.012])
    # 값 준비/갱신: rng → task.box_delta. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.box_delta=rng.uniform([-.01,-.008],[.01,.008])
    task.reset()
    # Clear, valid static poses: overhead observation and varied approach poses.
    # --- 조건 분기: idx % 4를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: idx 와 4 → 나머지를 구합니다.
    if idx%4:
        # 값 준비/갱신: np, rng, task → xyz. 다음 사용: task.data.qpos[:5] = task.ik(xyz) 에 전달됩니다.
        # 계산 순서: task.data.body('cube').xpos[:2] 와 [0.025, 0] → 뺍니다.
        xyz=np.r_[task.data.body('cube').xpos[:2]-[.025,0],rng.uniform(.06,.077)]
        # 값 준비/갱신: task, xyz → task.data.qpos[:5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.qpos[:5]=task.ik(xyz)
        # 값 준비/갱신: rng → task.data.qpos[5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.qpos[5]=rng.uniform(.5,1.)
    # 값 준비/갱신: rng → yaw. 다음 사용: task.data.qpos[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)] 에 전달됩니다.
    yaw=rng.uniform(-.3,.3)
    # 값 준비/갱신: np, yaw → task.data.qpos[9:13]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: yaw 와 2 → 나눕니다.
    # 계산 순서: yaw 와 2 → 나눕니다.
    task.data.qpos[9:13]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    # 값 준비/갱신: rng → task.model.light_diffuse[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.model.light_diffuse[0]=rng.uniform(.55,1.,3)
    # 값 준비/갱신: rng → task.model.geom('table').rgba[:3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.model.geom('table').rgba[:3]=rng.uniform(.25,.55,3)
    mujoco.mj_forward(task.model,task.data)


# === 처리 단위: generate ===
# 입력: root, scenes, seed
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/prepare_detection.py
def generate(root, scenes, seed):
    root.mkdir(parents=True,exist_ok=True)
    # 값 준비/갱신: np, seed → rng. 다음 사용: configure_scene(task, rng, idx) 에 전달됩니다.
    rng=np.random.default_rng(seed)
    # 값 준비/갱신: BoxTask → task. 다음 사용: cameras = Cameras(task) 에 전달됩니다.
    task=BoxTask()
    # 값 준비/갱신: Cameras, task → cameras. 다음 사용: rgb = cameras.rgb(cam) 에 전달됩니다.
    cameras=Cameras(task)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → manifest. 다음 사용: manifest.append({'scene': idx, 'camera': cam, 'split': split, 'classes': [int(x[0]) for x in labels]}) 에 전달됩니다.
    manifest=[]
    # 값 준비/갱신: np, scenes, seed → order. 다음 사용: split_by_scene = {int(idx): 'train' if rank < round(0.7 * scenes) else 'val' if rank < round(0.9 * scenes) else 'test' for rank, idx in enumerate(order)} 에 전달됩니다.
    # 계산 순서: seed 와 991 → 더합니다.
    order=np.random.default_rng(seed+991).permutation(scenes)
    # 값 준비/갱신: enumerate, idx, int, order, rank, round, scenes → split_by_scene. 다음 사용: split = split_by_scene[idx] 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. enumerate(order)에서 값을 꺼내 (rank, idx)에 대입합니다.
    #   마지막: int(idx)를 키, 'train' if rank < round(0.7 * scenes) else 'val' if rank < round(0.9 * scenes) else 'test'를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: 0.9 와 scenes → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: 0.7 와 scenes → 곱합니다 (배열이면 원소별 곱).
    split_by_scene={int(idx): ("train" if rank<round(.7*scenes) else ("val" if rank<round(.9*scenes) else "test")) for rank,idx in enumerate(order)}
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 반복 처리: range(scenes)에서 항목을 하나씩 받아 idx에 넣습니다. ---
        for idx in range(scenes):
            # Split by scene ID: two views of one scene never leak across splits.
            # 값 준비/갱신: idx, split_by_scene → split. 다음 사용: imgdir = root / 'images' / split 에 전달됩니다.
            split=split_by_scene[idx]
            configure_scene(task,rng,idx)
            # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 cam에 넣습니다. ---
            for cam in ['front','wrist']:
                # 값 준비/갱신: cam, idx → name. 다음 사용: Image.fromarray(rgb).save(imgdir / (name + '.jpg'), quality=95) 에 전달됩니다.
                name=f'{idx:05d}_{cam}'
                # 값 준비/갱신: root, split → imgdir. 다음 사용: imgdir.mkdir(parents=True, exist_ok=True) 에 전달됩니다.
                # 계산 순서: root 와 'images' → 나눕니다.
                # 계산 순서: root / 'images' 와 split → 나눕니다.
                imgdir=root/'images'/split;labeldir=root/'labels'/split
                imgdir.mkdir(parents=True,exist_ok=True);labeldir.mkdir(parents=True,exist_ok=True)
                # 값 준비/갱신: cam, cameras → rgb. 다음 사용: Image.fromarray(rgb).save(imgdir / (name + '.jpg'), quality=95) 에 전달됩니다.
                rgb=cameras.rgb(cam);labels=cameras.labels(cam)
                # 계산 순서: name 와 '.jpg' → 더합니다.
                # 계산 순서: imgdir 와 name + '.jpg' → 나눕니다.
                Image.fromarray(rgb).save(imgdir/(name+'.jpg'),quality=95)
                # 축약 반복 풀어 읽기:
                #   1. labels에서 값을 꺼내 row에 대입합니다.
                #   마지막: ' '.join(map(str, row)) + '\n'를 요청될 때 하나씩 생성합니다.
                # 계산 순서: ' '.join(map(str, row)) 와 '\n' → 더합니다.
                # 계산 순서: name 와 '.txt' → 더합니다.
                # 계산 순서: labeldir 와 name + '.txt' → 나눕니다.
                (labeldir/(name+'.txt')).write_text(''.join(' '.join(map(str,row))+'\n' for row in labels))
                # 축약 반복 풀어 읽기:
                #   1. labels에서 값을 꺼내 x에 대입합니다.
                #   마지막: int(x[0])를 계산하여 리스트에 순서대로 모읍니다.
                manifest.append({'scene':idx,'camera':cam,'split':split,'classes':[int(x[0]) for x in labels]})
            # --- 조건 분기: idx % 25 == 0를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: idx 와 25 → 나머지를 구합니다.
            if idx%25==0:print(f'rendered {idx+1}/{scenes} scenes',flush=True)
    finally:cameras.close()
    # 계산 순서: root 와 'dataset.yaml' → 나눕니다.
    (root/'dataset.yaml').write_text(f'path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cube\n  1: box\n')
    # 값 준비/갱신: ROOT, c, hashlib, len, manifest, p, s, scenes, seed, str, sum, x → report. 다음 사용: (root / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. [0, 1]에서 값을 꺼내 c에 대입합니다.
    #   마지막: str(c)를 키, sum((c in x['classes'] for x in manifest))를 값으로 딕셔너리에 저장합니다.
    # 축약 반복 풀어 읽기:
    #   1. manifest에서 값을 꺼내 x에 대입합니다.
    #   마지막: c in x['classes']를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. ['train', 'val', 'test']에서 값을 꺼내 s에 대입합니다.
    #   마지막: s를 키, sum((x['split'] == s for x in manifest))를 값으로 딕셔너리에 저장합니다.
    # 축약 반복 풀어 읽기:
    #   1. manifest에서 값을 꺼내 x에 대입합니다.
    #   마지막: x['split'] == s를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. [ROOT / 'src/soarm/pick_place.py', ROOT / 'src/soarm/vision.py']에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p.relative_to(ROOT))를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: ROOT 와 'scenes/cube_box.xml' → 나눕니다.
    # 계산 순서: ROOT 와 'src/soarm/vision.py' → 나눕니다.
    # 계산 순서: ROOT 와 'src/soarm/pick_place.py' → 나눕니다.
    report={'seed':seed,'scenes':scenes,'images':len(manifest),'image_size':[320,240],
            'class_counts':{str(c):sum(c in x['classes'] for x in manifest) for c in [0,1]},
            'split_counts':{s:sum(x['split']==s for x in manifest) for s in ['train','val','test']},
            'labels':'Visible MuJoCo segmentation geometry, minimum 12 pixels; teacher labels only',
            'camera_mount':'provisional local-frame mapping; not calibrated real mount',
            'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/soarm/pick_place.py',ROOT/'src/soarm/vision.py']},
            'split_method':'seeded scene permutation independent of camera pose schedule',
            'model_hash':hashlib.sha256((ROOT/'scenes/cube_box.xml').read_bytes()).hexdigest(),
            'samples':manifest}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: root 와 'manifest.json' → 나눕니다.
    (root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    # 축약 반복 풀어 읽기:
    #   1. report.items()에서 값을 꺼내 (k, v)에 대입합니다.
    #      k != 'samples'가 참인 항목만 남깁니다.
    #   마지막: k를 키, v를 값으로 딕셔너리에 저장합니다.
    print({k:v for k,v in report.items() if k!='samples'})

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.error('At least 10 scenes required for grouped train/val/test split') 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenes',type=int,default=300);p.add_argument('--seed',type=int,default=101);p.add_argument('--root',type=Path,default=ROOT/'data/detection/cube_box_v1');a=p.parse_args()
    # --- 조건 분기: a.scenes < 10를 만족할 때 아래 블록을 실행합니다. ---
    if a.scenes<10:p.error('At least 10 scenes required for grouped train/val/test split')
    # --- 조건 분기: (a.root / 'manifest.json').exists()를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: a.root 와 'manifest.json' → 나눕니다.
    if (a.root/'manifest.json').exists():p.error('Dataset already exists; use another --root to preserve split/version')
    generate(a.root,a.scenes,a.seed)

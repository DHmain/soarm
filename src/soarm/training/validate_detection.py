# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Check YOLO labels, image sizes, class presence and grouped split isolation."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
from PIL import Image
# 값 준비/갱신: __doc__, argparse → p. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
# 값 준비/갱신: a, json → m. 다음 사용: for sample in m['samples']: 에 전달됩니다.
# 계산 순서: a.root 와 'manifest.json' → 나눕니다.
m=json.loads((a.root/'manifest.json').read_text());seen={};counts={};hashes={}
# --- 반복 처리: m['samples']에서 항목을 하나씩 받아 sample에 넣습니다. ---
for sample in m['samples']:
    # 값 준비/갱신: sample → (idx, cam, split). 다음 사용: assert seen.setdefault(idx, split) == split, 'Scene split leakage' 에 전달됩니다.
    idx,cam,split=sample['scene'],sample['camera'],sample['split']
    # 검증 기준: seen.setdefault(idx, split) == split가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
    assert seen.setdefault(idx,split)==split,'Scene split leakage'
    # 값 준비/갱신: cam, idx → name. 다음 사용: img = a.root / 'images' / split / (name + '.jpg') 에 전달됩니다.
    name=f'{idx:05d}_{cam}'
    # 값 준비/갱신: a, name, split → img. 다음 사용: with Image.open(img) as im: 에 전달됩니다.
    # 계산 순서: name 와 '.jpg' → 더합니다.
    # 계산 순서: a.root 와 'images' → 나눕니다.
    # 계산 순서: a.root / 'images' 와 split → 나눕니다.
    # 계산 순서: a.root / 'images' / split 와 name + '.jpg' → 나눕니다.
    img=a.root/'images'/split/(name+'.jpg');label=a.root/'labels'/split/(name+'.txt')
    # --- 자원 범위: Image.open(img)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with Image.open(img) as im:assert list(im.size)==m['image_size']
    # --- 반복 처리: label.read_text().splitlines()에서 항목을 하나씩 받아 row에 넣습니다. ---
    for row in label.read_text().splitlines():
        # 값 준비/갱신: float, map, row → (cls, x, y, w, h). 다음 사용: assert x - w / 2 >= -1e-06 and x + w / 2 <= 1 + 1e-06 and (y - h / 2 >= -1e-06) and (y + h / 2 <= 1 + 1e-06) 에 전달됩니다.
        cls,x,y,w,h=map(float,row.split());assert cls in [0,1] and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1
        # 검증 기준: x - w / 2 >= -1e-06 and x + w / 2 <= 1 + 1e-06 and (y - h / 2 >= -1e-06) and (y + h / 2 <= 1 + 1e-06)가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
        # 계산 순서: 1 와 1e-06 → 더합니다.
        # 계산 순서: h 와 2 → 나눕니다.
        # 계산 순서: y 와 h / 2 → 더합니다.
        # 계산 순서: h 와 2 → 나눕니다.
        # 계산 순서: y 와 h / 2 → 뺍니다.
        # 계산 순서: 1 와 1e-06 → 더합니다.
        # 계산 순서: w 와 2 → 나눕니다.
        # 계산 순서: x 와 w / 2 → 더합니다.
        # 계산 순서: w 와 2 → 나눕니다.
        # 계산 순서: x 와 w / 2 → 뺍니다.
        assert x-w/2>=-1e-6 and x+w/2<=1+1e-6 and y-h/2>=-1e-6 and y+h/2<=1+1e-6
        # 값 준비/갱신: cls, counts, int, split → counts[split, int(cls)]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: counts.get((split, int(cls)), 0) 와 1 → 더합니다.
        counts[(split,int(cls))]=counts.get((split,int(cls)),0)+1
    # 값 준비/갱신: hashlib, img → digest. 다음 사용: if digest in hashes: 에 전달됩니다.
    digest=hashlib.sha256(img.read_bytes()).hexdigest()
    # --- 조건 분기: digest in hashes를 만족할 때 아래 블록을 실행합니다. ---
    if digest in hashes:assert hashes[digest]==split,'Exact image duplicate crosses splits'
    # 값 준비/갱신: split → hashes[digest]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    hashes[digest]=split
# 검증 기준: len(m['samples']) == m['images']가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
assert len(m['samples'])==m['images']
# 검증 기준: len(list((a.root / 'images').glob('*/*.jpg'))) == m['images']가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
# 계산 순서: a.root 와 'images' → 나눕니다.
assert len(list((a.root/'images').glob('*/*.jpg')))==m['images']
# 검증 기준: len(list((a.root / 'labels').glob('*/*.txt'))) == m['images']가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
# 계산 순서: a.root 와 'labels' → 나눕니다.
assert len(list((a.root/'labels').glob('*/*.txt')))==m['images']
# --- 반복 처리: ['train', 'val', 'test']에서 항목을 하나씩 받아 split에 넣습니다. ---
for split in ['train','val','test']:
    # --- 반복 처리: [0, 1]에서 항목을 하나씩 받아 cls에 넣습니다. ---
    for cls in [0,1]:assert counts.get((split,cls),0)>0
# 값 준비/갱신: a, counts, hashlib, k, len, m, seen, str, v → report. 다음 사용: (a.root / 'validation.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
# 축약 반복 풀어 읽기:
#   1. counts.items()에서 값을 꺼내 (k, v)에 대입합니다.
#   마지막: str(k)를 키, v를 값으로 딕셔너리에 저장합니다.
# 계산 순서: a.root 와 'manifest.json' → 나눕니다.
report={'manifest_sha256':hashlib.sha256((a.root/'manifest.json').read_bytes()).hexdigest(),'valid':True,'images':m['images'],'scenes':len(seen),'counts':{str(k):v for k,v in counts.items()},'scene_split_leakage':False,'image_duplicate_split_leakage':False}
# 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
# 계산 순서: a.root 와 'validation.json' → 나눕니다.
(a.root/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

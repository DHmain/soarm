# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Validate 30Hz action-table clocks, held-action evidence, video counts and decoder readback."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
import numpy as np


# === 처리 단위: validate ===
# 입력: root, repo_id
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/check_api.py, src/soarm/recording/collect.py, src/soarm/recording/episode.py, src/soarm/recording/validate_dataset.py
def validate(root,repo_id):
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import av
    import pyarrow.parquet as pq
    # 값 준비/갱신: Path, root → root. 다음 사용: info = json.loads((root / 'meta/info.json').read_text()) 에 전달됩니다.
    root=Path(root)
    # 값 준비/갱신: json, root → info. 다음 사용: if info['fps'] != 30: 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info=json.loads((root/'meta/info.json').read_text())
    # 값 준비/갱신: p, pq, root, sorted → tables. 다음 사용: if not tables: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p)를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    tables=[pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]
    # --- 조건 분기: not tables를 만족할 때 아래 블록을 실행합니다. ---
    if not tables:raise ValueError('No action parquet data')
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import pyarrow as pa
    # 값 준비/갱신: pa, tables → data. 다음 사용: if any((key not in data for key in required)): 에 전달됩니다.
    data=pa.concat_tables(tables).to_pydict()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → required. 다음 사용: if any((key not in data for key in required)): 에 전달됩니다.
    required=['observation.environment_state','observation.sim_timestamp','observation.camera_timestamps',
              'observation.rgb_mean','observation.state','action','episode_index','frame_index','timestamp']
    # --- 조건 분기: any((key not in data for key in required))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. required에서 값을 꺼내 key에 대입합니다.
    #   마지막: key not in data를 요청될 때 하나씩 생성합니다.
    if any(key not in data for key in required):raise ValueError('Dataset lacks simulation recording contract features')
    # --- 조건 분기: info['fps'] != 30를 만족할 때 아래 블록을 실행합니다. ---
    if info['fps']!=30:raise ValueError('Expected 30 fps')
    # 값 준비/갱신: data, np → episodes. 다음 사용: if state.shape != (len(episodes), 6) or action.shape != state.shape: 에 전달됩니다.
    episodes=np.array(data['episode_index']);nominal=np.array(data['timestamp']);frames=np.array(data['frame_index'])
    # 값 준비/갱신: data, np → sim. 다음 사용: if not all((np.isfinite(a).all() for a in [nominal, sim, camera, state, action, env])): 에 전달됩니다.
    sim=np.array(data['observation.sim_timestamp']).reshape(-1)
    # 값 준비/갱신: data, np → camera. 다음 사용: if not all((np.isfinite(a).all() for a in [nominal, sim, camera, state, action, env])): 에 전달됩니다.
    camera=np.array(data['observation.camera_timestamps'])
    # 값 준비/갱신: data, np → state. 다음 사용: if not all((np.isfinite(a).all() for a in [nominal, sim, camera, state, action, env])): 에 전달됩니다.
    state=np.array(data['observation.state']);action=np.array(data['action']);env=np.array(data['observation.environment_state'])
    # --- 조건 분기: not all((np.isfinite(a).all() for a in [nominal, sim, camera, state, action, env]))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. [nominal, sim, camera, state, action, env]에서 값을 꺼내 a에 대입합니다.
    #   마지막: np.isfinite(a).all()를 요청될 때 하나씩 생성합니다.
    if not all(np.isfinite(a).all() for a in [nominal,sim,camera,state,action,env]):raise ValueError('Nonfinite dataset values')
    # --- 조건 분기: state.shape != (len(episodes), 6) or action.shape != state.shape를 만족할 때 아래 블록을 실행합니다. ---
    if state.shape!=(len(episodes),6) or action.shape!=state.shape:raise ValueError('Invalid state/action shape')
    # --- 조건 분기: len(episodes) != info['total_frames'] or len(np.unique(episodes)) != info['total_episodes']를 만족할 때 아래 블록을 실행합니다. ---
    if len(episodes)!=info['total_frames'] or len(np.unique(episodes))!=info['total_episodes']:raise ValueError('Metadata count mismatch')
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report_episodes. 다음 사용: report_episodes.append({'episode': int(episode), 'frames': n, 'max_quantization_s': error}) 에 전달됩니다.
    report_episodes=[]
    # --- 반복 처리: np.unique(episodes)에서 항목을 하나씩 받아 episode에 넣습니다. ---
    for episode in np.unique(episodes):
        # 값 준비/갱신: episode, episodes → mask. 다음 사용: if not np.allclose(nominal[mask], np.arange(n) / 30, atol=2e-05, rtol=0): 에 전달됩니다.
        mask=episodes==episode;n=int(mask.sum());idx=frames[mask]
        # --- 조건 분기: not np.array_equal(idx, np.arange(n))를 만족할 때 아래 블록을 실행합니다. ---
        if not np.array_equal(idx,np.arange(n)):raise ValueError('Frame index discontinuity')
        # --- 조건 분기: not np.allclose(nominal[mask], np.arange(n) / 30, atol=2e-05, rtol=0)를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.arange(n) 와 30 → 나눕니다.
        if not np.allclose(nominal[mask],np.arange(n)/30,atol=2e-5,rtol=0):raise ValueError('Nominal timestamp mismatch')
        # --- 조건 분기: not np.all(np.diff(sim[mask]) > 0)를 만족할 때 아래 블록을 실행합니다. ---
        if not np.all(np.diff(sim[mask])>0):raise ValueError('Simulator clock not strictly increasing')
        # 값 준비/갱신: float, mask, nominal, np, sim → error. 다음 사용: if error > 0.0021: 에 전달됩니다.
        # 계산 순서: sim[mask] 와 nominal[mask] → 뺍니다.
        error=float(np.max(np.abs(sim[mask]-nominal[mask])))
        # --- 조건 분기: error > 0.0021를 만족할 때 아래 블록을 실행합니다. ---
        if error>.0021:raise ValueError('Sampling clock exceeds one physics-step quantization')
        # --- 조건 분기: not np.allclose(camera[mask], sim[mask, None], atol=1e-06)를 만족할 때 아래 블록을 실행합니다. ---
        if not np.allclose(camera[mask],sim[mask,None],atol=1e-6):raise ValueError('Cross-camera/state timestamp mismatch')
        report_episodes.append({'episode':int(episode),'frames':n,'max_quantization_s':error})
    # 값 준비/갱신: data, np → fingerprints. 다음 사용: if fingerprints.shape != (len(episodes), 6) or not np.isfinite(fingerprints).all(): 에 전달됩니다.
    fingerprints=np.asarray(data['observation.rgb_mean'])
    # --- 조건 분기: fingerprints.shape != (len(episodes), 6) or not np.isfinite(fingerprints).all()를 만족할 때 아래 블록을 실행합니다. ---
    if fingerprints.shape!=(len(episodes),6) or not np.isfinite(fingerprints).all():raise ValueError('Invalid RGB fingerprint data')
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → video_checks. 다음 사용: video_checks[name] = {'decoded_frames': len(decoded), 'max_mean_rgb_compression_difference': difference} 에 전달됩니다.
    video_checks={}
    # --- 반복 처리: enumerate(['front', 'wrist'])에서 항목을 하나씩 받아 (column, name)에 넣습니다. ---
    for column,name in enumerate(['front','wrist']):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → decoded. 다음 사용: decoded.append(frame.to_ndarray(format='rgb24').mean((0, 1))) 에 전달됩니다.
        decoded=[]
        # --- 반복 처리: sorted((root / 'videos' / ('observation.images.' + name)).glob('**/*.mp4'))에서 항목을 하나씩 받아 path에 넣습니다. ---
        # 계산 순서: root 와 'videos' → 나눕니다.
        # 계산 순서: root / 'videos' 와 'observation.images.' + name → 나눕니다.
        for path in sorted((root/'videos'/('observation.images.'+name)).glob('**/*.mp4')):
            # --- 자원 범위: av.open(str(path))를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with av.open(str(path)) as container:
                # --- 반복 처리: container.decode(video=0)에서 항목을 하나씩 받아 frame에 넣습니다. ---
                for frame in container.decode(video=0):decoded.append(frame.to_ndarray(format='rgb24').mean((0,1)))
        # 값 준비/갱신: decoded, np → decoded. 다음 사용: if len(decoded) != len(episodes): 에 전달됩니다.
        decoded=np.asarray(decoded)
        # --- 조건 분기: len(decoded) != len(episodes)를 만족할 때 아래 블록을 실행합니다. ---
        if len(decoded)!=len(episodes):raise ValueError(f'{name} video frame count mismatch: {len(decoded)} versus {len(episodes)}')
        # 값 준비/갱신: column, decoded, fingerprints, float, np → difference. 다음 사용: if difference > 8.0: 에 전달됩니다.
        # 계산 순서: column 와 1 → 더합니다.
        # 계산 순서: column + 1 와 3 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: column 와 3 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: decoded 와 fingerprints[:, column * 3:(column + 1) * 3] → 뺍니다.
        difference=float(np.max(np.abs(decoded-fingerprints[:,column*3:(column+1)*3])))
        # --- 조건 분기: difference > 8.0를 만족할 때 아래 블록을 실행합니다. ---
        if difference>8.:raise ValueError(f'{name} decoded RGB fingerprint differs: {difference}')
        # 값 준비/갱신: decoded, difference, len → video_checks[name]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        video_checks[name]={'decoded_frames':len(decoded),'max_mean_rgb_compression_difference':difference}
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → os.environ['HF_HUB_OFFLINE']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    os.environ['HF_HUB_OFFLINE']='1'
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.datasets import LeRobotDataset
    # 값 준비/갱신: LeRobotDataset, repo_id, root → ds. 다음 사용: for idx in sorted(set([0, len(ds) // 2, len(ds) - 1])): 에 전달됩니다.
    ds=LeRobotDataset(repo_id,root=root,video_backend='pyav')
    # --- 반복 처리: sorted(set([0, len(ds) // 2, len(ds) - 1]))에서 항목을 하나씩 받아 idx에 넣습니다. ---
    # 계산 순서: len(ds) 와 1 → 뺍니다.
    # 계산 순서: len(ds) 와 2 → 나눈 몫을 내림합니다.
    for idx in sorted(set([0,len(ds)//2,len(ds)-1])):
        # 값 준비/갱신: ds, idx → item. 다음 사용: image = item['observation.images.' + camera_name] 에 전달됩니다.
        item=ds[idx]
        # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera_name에 넣습니다. ---
        for camera_name in ['front','wrist']:
            # 값 준비/갱신: camera_name, item → image. 다음 사용: if image.shape[0] != 3 or not np.isfinite(image.numpy()).all(): 에 전달됩니다.
            image=item['observation.images.'+camera_name]
            # --- 조건 분기: image.shape[0] != 3 or not np.isfinite(image.numpy()).all()를 만족할 때 아래 블록을 실행합니다. ---
            if image.shape[0]!=3 or not np.isfinite(image.numpy()).all():raise ValueError('Image readback invalid')
        # --- 조건 분기: not np.isfinite(item['action'].numpy()).all()를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(item['action'].numpy()).all():raise ValueError('Action readback invalid')
    # 값 준비/갱신: ds, episodes, len, report_episodes, set, sorted, video_checks → report. 다음 사용: (root / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: len(ds) 와 1 → 뺍니다.
    # 계산 순서: len(ds) 와 2 → 나눈 몫을 내림합니다.
    report={'passed':True,'fps':30,'episodes':report_episodes,'total_frames':len(episodes),
            'videos':video_checks,'lerobot_readback_samples':sorted(set([0,len(ds)//2,len(ds)-1])),
            'scope':'Simulator acquisition clock and encoded-video consistency, not physical-camera hardware synchronization'}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: root 와 'validation_report.json' → 나눕니다.
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    # --- 결과 반환: report를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return report

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':
    # 값 준비/갱신: __doc__, argparse → p. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--repo-id',required=True);a=p.parse_args()
    print(json.dumps(validate(a.root.resolve(),a.repo_id),indent=2))

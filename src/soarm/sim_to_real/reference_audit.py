# === 파일 역할: 시뮬레이션과 실물 기준 자료의 오차 분석 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Read-only reference audit; never connects USB or changes recorded data."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image,ImageDraw

from ..pick_place import ROOT
from ..recording.initial_pose import JOINT_NAMES
from ..recording.generate_motion import SimulatorTeacher


# === 처리 단위: video_sample ===
# 입력: path, seconds
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/sim_to_real/reference_audit.py
def video_sample(path,seconds):
    # --- 자원 범위: av.open(str(path))를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with av.open(str(path)) as container:
        # 값 준비/갱신: container → stream. 다음 사용: container.seek(max(0, int(seconds / float(stream.time_base))), stream=stream, backward=True) 에 전달됩니다.
        stream=container.streams.video[0]
        # 계산 순서: seconds 와 float(stream.time_base) → 나눕니다.
        container.seek(max(0,int(seconds/float(stream.time_base))),stream=stream,backward=True)
        # --- 반복 처리: container.decode(stream)에서 항목을 하나씩 받아 frame에 넣습니다. ---
        for frame in container.decode(stream):
            # 값 준비/갱신: float, frame, stream → timestamp. 다음 사용: if timestamp >= seconds - 1e-06: 에 전달됩니다.
            # 계산 순서: frame.pts 와 stream.time_base → 곱합니다 (배열이면 원소별 곱).
            timestamp=float(frame.pts*stream.time_base)
            # --- 조건 분기: timestamp >= seconds - 1e-06를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: seconds 와 1e-06 → 뺍니다.
            if timestamp>=seconds-1e-6:return frame.to_ndarray(format='rgb24'),timestamp
    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
    raise ValueError(f'No decoded frame at {path}:{seconds}')


# === 처리 단위: audit_full_videos ===
# 입력: root
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
def audit_full_videos(root):
    """Decode every frame and verify metadata clip lengths against video PTS."""
    # 값 준비/갱신: Path, root → root. 다음 사용: episodes = pa.concat_tables([pq.read_table(p) for p in sorted((root / 'meta/episodes').glob('**/*.parquet'))]).to_pylist() 에 전달됩니다.
    root=Path(root);info=json.loads((root/'meta/info.json').read_text())
    # 값 준비/갱신: p, pa, pq, root, sorted → episodes. 다음 사용: for ep in episodes: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'meta/episodes').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p)를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'meta/episodes' → 나눕니다.
    episodes=pa.concat_tables([pq.read_table(p) for p in sorted((root/'meta/episodes').glob('**/*.parquet'))]).to_pylist()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → cache. 다음 사용: if path not in cache: 에 전달됩니다.
    cache={};clips=[]
    # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
    for camera in ['front','wrist']:
        # 값 준비/갱신: camera → prefix. 다음 사용: path = root / info['video_path'].format(video_key=f'observation.images.{camera}', chunk_index=ep[prefix + '/chunk_index'], file_index=ep[prefix + '/file_inde… 에 전달됩니다.
        prefix=f'videos/observation.images.{camera}'
        # --- 반복 처리: episodes에서 항목을 하나씩 받아 ep에 넣습니다. ---
        for ep in episodes:
            # 값 준비/갱신: camera, ep, info, prefix, root → path. 다음 사용: if path not in cache: 에 전달됩니다.
            # 계산 순서: prefix 와 '/file_index' → 더합니다.
            # 계산 순서: prefix 와 '/chunk_index' → 더합니다.
            # 계산 순서: root 와 info['video_path'].format(video_key=f'observation.images.{camera}', chunk_index=ep[prefix + '/chunk_index'], file_index=ep[prefix + '/file_index']) → 나눕니다.
            path=root/info['video_path'].format(video_key=f'observation.images.{camera}',chunk_index=ep[prefix+'/chunk_index'],file_index=ep[prefix+'/file_index'])
            # --- 조건 분기: path not in cache를 만족할 때 아래 블록을 실행합니다. ---
            if path not in cache:
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → timestamps. 다음 사용: timestamps.append(float(frame.pts * stream.time_base)) 에 전달됩니다.
                timestamps=[];shapes=set()
                # --- 자원 범위: av.open(str(path))를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with av.open(str(path)) as container:
                    # 값 준비/갱신: container → stream. 다음 사용: for frame in container.decode(stream): 에 전달됩니다.
                    stream=container.streams.video[0]
                    # --- 반복 처리: container.decode(stream)에서 항목을 하나씩 받아 frame에 넣습니다. ---
                    for frame in container.decode(stream):
                        # --- 조건 분기: frame.pts is None를 만족할 때 아래 블록을 실행합니다. ---
                        if frame.pts is None:raise ValueError(f'Missing video PTS: {path}')
                        # 계산 순서: frame.pts 와 stream.time_base → 곱합니다 (배열이면 원소별 곱).
                        timestamps.append(float(frame.pts*stream.time_base));shapes.add((frame.width,frame.height))
                # 값 준비/갱신: np, timestamps → pts. 다음 사용: if not len(pts) or not np.all(np.diff(pts) > 0): 에 전달됩니다.
                pts=np.array(timestamps)
                # --- 조건 분기: not len(pts) or not np.all(np.diff(pts) > 0)를 만족할 때 아래 블록을 실행합니다. ---
                if not len(pts) or not np.all(np.diff(pts)>0):raise ValueError(f'Invalid video timestamps: {path}')
                # 값 준비/갱신: list, pts, shapes, v → cache[path]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                # 축약 반복 풀어 읽기:
                #   1. shapes에서 값을 꺼내 v에 대입합니다.
                #   마지막: list(v)를 계산하여 리스트에 순서대로 모읍니다.
                cache[path]={'pts':pts,'dimensions':[list(v) for v in shapes]}
            # 값 준비/갱신: cache, path → pts. 다음 사용: count = int(np.count_nonzero((pts >= start - 1e-05) & (pts < end - 1e-05))) 에 전달됩니다.
            pts=cache[path]['pts'];start=ep[prefix+'/from_timestamp'];end=ep[prefix+'/to_timestamp']
            # 값 준비/갱신: end, int, np, pts, start → count. 다음 사용: clips.append({'camera': camera, 'episode': ep['episode_index'], 'expected': ep['length'], 'decoded_clip_frames': count, 'passed': count == ep['length']}) 에 전달됩니다.
            # 계산 순서: end 와 1e-05 → 뺍니다.
            # 계산 순서: start 와 1e-05 → 뺍니다.
            count=int(np.count_nonzero((pts>=start-1e-5)&(pts<end-1e-5)))
            clips.append({'camera':camera,'episode':ep['episode_index'],'expected':ep['length'],'decoded_clip_frames':count,'passed':count==ep['length']})
    # --- 결과 반환: {'dataset': str(root), 'scope': 'Full video decoding and episode clip/frame-count validation; not action causality or behavioral success', 'files': [{'path': str(path), 'frames'…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. cache.items()에서 값을 꺼내 (path, v)에 대입합니다.
    #   마지막: {'path': str(path), 'frames': len(v['pts']), 'dimensions': v['dimensions']}를 계산하여 리스트에 순서대로 모읍니다.
    # 축약 반복 풀어 읽기:
    #   1. cache.values()에서 값을 꺼내 v에 대입합니다.
    #   마지막: len(v['pts'])를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. clips에서 값을 꺼내 c에 대입합니다.
    #   마지막: c['passed']를 요청될 때 하나씩 생성합니다.
    return {'dataset':str(root),'scope':'Full video decoding and episode clip/frame-count validation; not action causality or behavioral success',
        'files':[{'path':str(path),'frames':len(v['pts']),'dimensions':v['dimensions']} for path,v in cache.items()],
        'decoded_frames':sum(len(v['pts']) for v in cache.values()),'clips':clips,
        'passed':all(c['passed'] for c in clips),'hardware_connected':False,'motor_commands_sent':0}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--dataset', type=Path, default=ROOT / 'so101_task001_20261104_111247') 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    # 계산 순서: ROOT 와 'so101_task001_20261104_111247' → 나눕니다.
    parser.add_argument('--dataset',type=Path,default=ROOT/'so101_task001_20261104_111247')
    parser.add_argument('--output',type=Path,required=True)
    # 값 준비/갱신: parser → args. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    args=parser.parse_args();root=args.dataset;out=args.output
    # --- 조건 분기: out.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if out.exists():raise ValueError('Choose a new audit directory')
    out.mkdir(parents=True)
    # 값 준비/갱신: json, root → info. 다음 사용: checks.append({'episode': ep['episode_index'], 'frames': int(mask.sum()), 'length_matches': int(mask.sum()) == ep['length'], 'frame_indices_contiguous': bool… 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info=json.loads((root/'meta/info.json').read_text())
    # 값 준비/갱신: pq, root → tasks. 다음 사용: report = {'dataset': str(root), 'task_metadata': tasks, 'episodes': len(episodes), 'frames': len(states), 'fps': info['fps'], 'joint_names': info['features']… 에 전달됩니다.
    # 계산 순서: root 와 'meta/tasks.parquet' → 나눕니다.
    tasks=pq.read_table(root/'meta/tasks.parquet').to_pylist()
    # 값 준비/갱신: p, pa, pq, root, sorted → table. 다음 사용: states = np.asarray(table['observation.state']) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p)를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    table=pa.concat_tables([pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]).sort_by('index').to_pydict()
    # 값 준비/갱신: p, pa, pq, root, sorted → episodes. 다음 사용: for ep in episodes: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'meta/episodes').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p)를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'meta/episodes' → 나눕니다.
    episodes=pa.concat_tables([pq.read_table(p) for p in sorted((root/'meta/episodes').glob('**/*.parquet'))]).to_pylist()
    # 값 준비/갱신: np, table → states. 다음 사용: converted = np.deg2rad(states * scale + offset) 에 전달됩니다.
    states=np.asarray(table['observation.state']);actions=np.asarray(table['action'])
    # 값 준비/갱신: np, table → episode_ids. 다음 사용: mask = episode_ids == ep['episode_index'] 에 전달됩니다.
    episode_ids=np.asarray(table['episode_index']);times=np.asarray(table['timestamp']);frames=np.asarray(table['frame_index'])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → checks. 다음 사용: checks.append({'episode': ep['episode_index'], 'frames': int(mask.sum()), 'length_matches': int(mask.sum()) == ep['length'], 'frame_indices_contiguous': bool… 에 전달됩니다.
    checks=[]
    # --- 반복 처리: episodes에서 항목을 하나씩 받아 ep에 넣습니다. ---
    for ep in episodes:
        # 값 준비/갱신: ep, episode_ids → mask. 다음 사용: checks.append({'episode': ep['episode_index'], 'frames': int(mask.sum()), 'length_matches': int(mask.sum()) == ep['length'], 'frame_indices_contiguous': bool… 에 전달됩니다.
        mask=episode_ids==ep['episode_index'];t=times[mask]
        # 계산 순서: np.arange(len(t)) 와 info['fps'] → 나눕니다.
        # 계산 순서: t 와 np.arange(len(t)) / info['fps'] → 뺍니다.
        checks.append({'episode':ep['episode_index'],'frames':int(mask.sum()),
            'length_matches':int(mask.sum())==ep['length'],
            'frame_indices_contiguous':bool(np.array_equal(frames[mask],np.arange(mask.sum()))),
            'time_max_error_s':float(np.max(abs(t-np.arange(len(t))/info['fps'])))})
    # 값 준비/갱신: ROOT, json → candidate. 다음 사용: scale = np.array([r['sim_deg_per_real_unit'] for r in candidate['joints']]) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit123.json' → 나눕니다.
    candidate=json.loads((ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json').read_text())
    # 값 준비/갱신: candidate, np, r → scale. 다음 사용: converted = np.deg2rad(states * scale + offset) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. candidate['joints']에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['sim_deg_per_real_unit']를 계산하여 리스트에 순서대로 모읍니다.
    scale=np.array([r['sim_deg_per_real_unit'] for r in candidate['joints']]);offset=np.array([r['offset_sim_deg'] for r in candidate['joints']])
    # 값 준비/갱신: np, offset, scale, states → converted. 다음 사용: outside = (converted < bounds[:, 0]) | (converted > bounds[:, 1]) 에 전달됩니다.
    # 계산 순서: states 와 scale → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: states * scale 와 offset → 더합니다.
    converted=np.deg2rad(states*scale+offset)
    # 값 준비/갱신: SimulatorTeacher → task. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    task=SimulatorTeacher(start_pose='zero');bounds=np.array([task.model.joint(n).range for n in JOINT_NAMES])
    # 값 준비/갱신: bounds, converted → outside. 다음 사용: report = {'dataset': str(root), 'task_metadata': tasks, 'episodes': len(episodes), 'frames': len(states), 'fps': info['fps'], 'joint_names': info['features']… 에 전달됩니다.
    outside=(converted<bounds[:,0])|(converted>bounds[:,1])
    # 값 준비/갱신: candidate, np, r → mins. 다음 사용: report = {'dataset': str(root), 'task_metadata': tasks, 'episodes': len(episodes), 'frames': len(states), 'fps': info['fps'], 'joint_names': info['features']… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. candidate['joints']에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['observed_real_range'][0]를 계산하여 리스트에 순서대로 모읍니다.
    mins=np.array([r['observed_real_range'][0] for r in candidate['joints']]);maxs=np.array([r['observed_real_range'][1] for r in candidate['joints']])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → panels. 다음 사용: panels.append(row) 에 전달됩니다.
    panels=[];samples=[];(out/'frames').mkdir()
    # --- 반복 처리: [0, len(episodes) // 2, len(episodes) - 1]에서 항목을 하나씩 받아 ep_index에 넣습니다. ---
    # 계산 순서: len(episodes) 와 1 → 뺍니다.
    # 계산 순서: len(episodes) 와 2 → 나눈 몫을 내림합니다.
    for ep_index in [0,len(episodes)//2,len(episodes)-1]:
        # 값 준비/갱신: ep_index, episodes → ep. 다음 사용: path = root / info['video_path'].format(video_key=f'observation.images.{camera}', chunk_index=ep[prefix + '/chunk_index'], file_index=ep[prefix + '/file_inde… 에 전달됩니다.
        ep=episodes[ep_index]
        # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in ['front','wrist']:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → row. 다음 사용: row.append(tile) 에 전달됩니다.
            row=[];prefix=f'videos/observation.images.{camera}'
            # 값 준비/갱신: camera, ep, info, prefix, root → path. 다음 사용: image, pts = video_sample(path, seconds) 에 전달됩니다.
            # 계산 순서: prefix 와 '/file_index' → 더합니다.
            # 계산 순서: prefix 와 '/chunk_index' → 더합니다.
            # 계산 순서: root 와 info['video_path'].format(video_key=f'observation.images.{camera}', chunk_index=ep[prefix + '/chunk_index'], file_index=ep[prefix + '/file_index']) → 나눕니다.
            path=root/info['video_path'].format(video_key=f'observation.images.{camera}',chunk_index=ep[prefix+'/chunk_index'],file_index=ep[prefix+'/file_index'])
            # --- 반복 처리: [0, 0.25, 0.5, 0.75, 0.97]에서 항목을 하나씩 받아 fraction에 넣습니다. ---
            for fraction in [0,.25,.5,.75,.97]:
                # 값 준비/갱신: ep, fraction, info, prefix → seconds. 다음 사용: image, pts = video_sample(path, seconds) 에 전달됩니다.
                # 계산 순서: ep['length'] 와 1 → 뺍니다.
                # 계산 순서: fraction 와 ep['length'] - 1 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: fraction * (ep['length'] - 1) 와 info['fps'] → 나눕니다.
                # 계산 순서: prefix 와 '/from_timestamp' → 더합니다.
                # 계산 순서: ep[prefix + '/from_timestamp'] 와 fraction * (ep['length'] - 1) / info['fps'] → 더합니다.
                seconds=ep[prefix+'/from_timestamp']+fraction*(ep['length']-1)/info['fps']
                # 값 준비/갱신: path, seconds, video_sample → (image, pts). 다음 사용: Image.fromarray(image).save(out / 'frames' / filename) 에 전달됩니다.
                image,pts=video_sample(path,seconds)
                # 값 준비/갱신: camera, ep_index, fraction, int → filename. 다음 사용: Image.fromarray(image).save(out / 'frames' / filename) 에 전달됩니다.
                # 계산 순서: fraction 와 100 → 곱합니다 (배열이면 원소별 곱).
                filename=f'episode_{ep_index:03d}_{camera}_{int(fraction*100):02d}.png'
                # 계산 순서: out 와 'frames' → 나눕니다.
                # 계산 순서: out / 'frames' 와 filename → 나눕니다.
                Image.fromarray(image).save(out/'frames'/filename)
                # 값 준비/갱신: Image → tile. 다음 사용: ImageDraw.Draw(tile).text((7, 6), f'REAL ep{ep_index} {camera} {fraction:.0%}', fill='black') 에 전달됩니다.
                tile=Image.new('RGB',(320,264),'white');tile.paste(Image.fromarray(image).resize((320,240)),(0,24))
                ImageDraw.Draw(tile).text((7,6),f'REAL ep{ep_index} {camera} {fraction:.0%}',fill='black');row.append(tile)
                # 계산 순서: out 와 'frames' → 나눕니다.
                # 계산 순서: out / 'frames' 와 filename → 나눕니다.
                samples.append({'episode':ep_index,'camera':camera,'fraction':fraction,'video':str(path),'requested_s':seconds,'decoded_s':pts,'image':str(out/'frames'/filename)})
            panels.append(row)
    # 값 준비/갱신: Image, len, panels → sheet. 다음 사용: sheet.paste(tile, (i * 320, j * 264)) 에 전달됩니다.
    # 계산 순서: 264 와 len(panels) → 곱합니다 (배열이면 원소별 곱).
    sheet=Image.new('RGB',(1600,264*len(panels)))
    # --- 반복 처리: enumerate(panels)에서 항목을 하나씩 받아 (j, row)에 넣습니다. ---
    for j,row in enumerate(panels):
        # --- 반복 처리: enumerate(row)에서 항목을 하나씩 받아 (i, tile)에 넣습니다. ---
        for i,tile in enumerate(row):sheet.paste(tile,(i*320,j*264))
    # 계산 순서: out 와 'real_contact_sheet.jpg' → 나눕니다.
    sheet.save(out/'real_contact_sheet.jpg',quality=90)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → quantum. 다음 사용: normalized_steps = (states[:, :5] - states[0, :5]) / quantum 에 전달됩니다.
    # 계산 순서: 360 와 4095 → 나눕니다.
    quantum=360/4095
    # Calibrated angle zeros can lie between encoder ticks; test increments,
    # not an unjustified absolute zero-anchored lattice.
    # 값 준비/갱신: quantum, states → normalized_steps. 다음 사용: report = {'dataset': str(root), 'task_metadata': tasks, 'episodes': len(episodes), 'frames': len(states), 'fps': info['fps'], 'joint_names': info['features']… 에 전달됩니다.
    # 계산 순서: states[:, :5] 와 states[0, :5] → 뺍니다.
    # 계산 순서: states[:, :5] - states[0, :5] 와 quantum → 나눕니다.
    normalized_steps=(states[:,:5]-states[0,:5])/quantum
    # 값 준비/갱신: all, checks, r → timing_ok. 다음 사용: report = {'dataset': str(root), 'task_metadata': tasks, 'episodes': len(episodes), 'frames': len(states), 'fps': info['fps'], 'joint_names': info['features']… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. checks에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['length_matches'] and r['frame_indices_contiguous'] and (r['time_max_error_s'] < 0.0001)를 요청될 때 하나씩 생성합니다.
    timing_ok=all(r['length_matches'] and r['frame_indices_contiguous'] and r['time_max_error_s']<1e-4 for r in checks)
    # 값 준비/갱신: JOINT_NAMES, abs, actions, bool, checks, dict, episodes, hashlib, info, int, len, max, maxs, min, mins, normalized_steps, np, out, outside, p, r, root, samples, sorted, states, … → report. 다음 사용: (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. episodes에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['length']를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. episodes에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['length']를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p)를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    # 계산 순서: out 와 'real_contact_sheet.jpg' → 나눕니다.
    # 계산 순서: normalized_steps 와 np.round(normalized_steps) → 뺍니다.
    # 계산 순서: max((r['length'] for r in episodes)) 와 info['fps'] → 나눕니다.
    # 계산 순서: min((r['length'] for r in episodes)) 와 info['fps'] → 나눕니다.
    # 계산 순서: actions 와 states → 뺍니다.
    report={'dataset':str(root),'task_metadata':tasks,'episodes':len(episodes),'frames':len(states),'fps':info['fps'],
        'joint_names':info['features']['observation.state']['names'],
        'state_min':states.min(0).tolist(),'state_max':states.max(0).tolist(),
        'action_min':actions.min(0).tolist(),'action_max':actions.max(0).tolist(),
        'action_state_abs_difference_p95':np.quantile(abs(actions-states),.95,axis=0).tolist(),
        'finite':bool(np.isfinite(states).all() and np.isfinite(actions).all()),'episode_timing_checks_passed':timing_ok,
        'episode_checks':checks,'durations_seconds':{'min':min(r['length'] for r in episodes)/info['fps'],'max':max(r['length'] for r in episodes)/info['fps']},
        'arm_quantization_consistent_with_deg_360_over_4095':bool(np.max(abs(normalized_steps-np.round(normalized_steps)))<.002),
        'quantization_method':'Differences from first observed state per joint, allowing calibrated zero offset',
        'historical_calibration_in_metadata':False,'historical_unit_contract_in_metadata':False,
        'hypothetical_current_mapping_only':{'note':'Diagnostic only; dataset-time calibration unknown. Do not use as restored physical coordinates.',
            'model_limit_violations_per_joint':dict(zip(JOINT_NAMES,outside.sum(0).tolist())),
            'frames_with_model_limit_violation':int(np.any(outside,axis=1).sum()),
            'outside_current_fit_range_per_joint':dict(zip(JOINT_NAMES,((states<mins)|(states>maxs)).sum(0).tolist()))},
        'reference_images':samples,'contact_sheet':str(out/'real_contact_sheet.jpg'),
        'source_info_sha256':hashlib.sha256((root/'meta/info.json').read_bytes()).hexdigest(),
        'source_data_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'data').glob('**/*.parquet'))},
        'limitations':['Task metadata says ball, current simulation task remains cube','Degree quantization is supporting evidence, not proof of dataset-time calibration','No RGB camera calibration, contact friction or action/state causal alignment established','Only 30 representative frames visually sampled; no all-episode success audit'],
        'hardware_connected':False,'motor_commands_sent':0}
    # 계산 순서: json.dumps(report, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'report.json' → 나눕니다.
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    # 축약 반복 풀어 읽기:
    #   1. ['episodes', 'frames', 'task_metadata', 'episode_timing_checks_passed', 'arm_quantization_consistent_with_deg_360_over_4095', 'hypothetical_current_mapping_only', 'contact_sheet']에서 값을 꺼내 k에 대입합니다.
    #   마지막: k를 키, report[k]를 값으로 딕셔너리에 저장합니다.
    print(json.dumps({k:report[k] for k in ['episodes','frames','task_metadata','episode_timing_checks_passed','arm_quantization_consistent_with_deg_360_over_4095','hypothetical_current_mapping_only','contact_sheet']},indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

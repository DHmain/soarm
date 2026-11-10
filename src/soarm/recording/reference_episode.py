# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Disk-backed dual-camera recorder matching an inspected LeRobot v3 schema."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → CAMERAS. 다음 사용: USER_FEATURES = ('action', 'observation.state', *(f'observation.images.{c}' for c in CAMERAS)) 에 전달됩니다.
CAMERAS = ('front', 'wrist')
# 값 준비/갱신: CAMERAS, c → USER_FEATURES. 다음 사용: features = {k: copy.deepcopy(info['features'][k]) for k in USER_FEATURES} 에 전달됩니다.
# 축약 반복 풀어 읽기:
#   1. CAMERAS에서 값을 꺼내 c에 대입합니다.
#   마지막: f'observation.images.{c}'를 요청될 때 하나씩 생성합니다.
USER_FEATURES = ('action', 'observation.state', *(f'observation.images.{c}' for c in CAMERAS))


# === 처리 단위: reference_schema ===
# 입력: root
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/collect_reference.py, src/soarm/recording/reference_episode.py, tests/test_reference_recording.py
def reference_schema(root):
    # 값 준비/갱신: Path, root → root. 다음 사용: info = json.loads((root / 'meta/info.json').read_text()) 에 전달됩니다.
    root = Path(root)
    # 값 준비/갱신: json, root → info. 다음 사용: if info['codebase_version'] != 'v3.0' or info['fps'] != 30: 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info = json.loads((root / 'meta/info.json').read_text())
    # --- 조건 분기: info['codebase_version'] != 'v3.0' or info['fps'] != 30를 만족할 때 아래 블록을 실행합니다. ---
    if info['codebase_version'] != 'v3.0' or info['fps'] != 30:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Expected a 30 FPS LeRobot v3 reference')
    # 값 준비/갱신: USER_FEATURES, copy, info, k → features. 다음 사용: if features[key]['dtype'] != 'float32' or features[key]['shape'] != [6]: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. USER_FEATURES에서 값을 꺼내 k에 대입합니다.
    #   마지막: k를 키, copy.deepcopy(info['features'][k])를 값으로 딕셔너리에 저장합니다.
    features = {k: copy.deepcopy(info['features'][k]) for k in USER_FEATURES}
    # --- 반복 처리: ('action', 'observation.state')에서 항목을 하나씩 받아 key에 넣습니다. ---
    for key in ('action', 'observation.state'):
        # --- 조건 분기: features[key]['dtype'] != 'float32' or features[key]['shape'] != [6]를 만족할 때 아래 블록을 실행합니다. ---
        if features[key]['dtype'] != 'float32' or features[key]['shape'] != [6]:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'Unsupported reference feature: {key}')
    # --- 반복 처리: CAMERAS에서 항목을 하나씩 받아 camera에 넣습니다. ---
    for camera in CAMERAS:
        # 값 준비/갱신: camera, features → f. 다음 사용: if f['dtype'] != 'video' or f['shape'] != [480, 640, 3]: 에 전달됩니다.
        f = features[f'observation.images.{camera}']
        # --- 조건 분기: f['dtype'] != 'video' or f['shape'] != [480, 640, 3]를 만족할 때 아래 블록을 실행합니다. ---
        if f['dtype'] != 'video' or f['shape'] != [480, 640, 3]:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Expected two RGB 640x480 video cameras')
    # --- 결과 반환: (info, features)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return info, features


# === 처리 단위: create_reference_dataset ===
# 입력: root, repo_id, reference
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/collect_reference.py
def create_reference_dataset(root, repo_id, reference):
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.datasets import LeRobotDataset
    from lerobot.configs.video import encoder_config_from_video_info
    # 값 준비/갱신: reference, reference_schema → (_, features). 다음 사용: encoder = encoder_config_from_video_info(features['observation.images.front'].pop('info', {})) 에 전달됩니다.
    _, features = reference_schema(reference)
    # 값 준비/갱신: encoder_config_from_video_info, features → encoder. 다음 사용: return LeRobotDataset.create(repo_id=repo_id, root=Path(root), fps=30, features=features, robot_type='so101_simulation', use_videos=True, video_backend='pyav… 에 전달됩니다.
    encoder = encoder_config_from_video_info(features['observation.images.front'].pop('info', {}))
    features['observation.images.wrist'].pop('info', None)
    # --- 결과 반환: LeRobotDataset.create(repo_id=repo_id, root=Path(root), fps=30, features=features, robot_type='so101_simulation', use_videos=True, video_backend='pyav', image_writer_threads=2, …를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return LeRobotDataset.create(
        repo_id=repo_id, root=Path(root), fps=30, features=features,
        robot_type='so101_simulation', use_videos=True, video_backend='pyav',
        image_writer_threads=2, encoder_threads=2, rgb_encoder=encoder,
    )


# === 자료형/동작 묶음: ReferenceEpisode; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ReferenceEpisode:
    # === 처리 단위: __init__ ===
    # 입력: self, cameras, directory (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, cameras, directory):
        # 값 준비/갱신: cameras → self.cameras. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cameras = cameras
        # 값 준비/갱신: Path, directory → self.directory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.rows. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.rows = []
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.last_action. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.last_action = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.held_steps. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.held_steps = 0

    # === 처리 단위: capture ===
    # 입력: self, task, action, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
    def capture(self, task, action, phase):
        # 값 준비/갱신: float, task → timestamp. 다음 사용: if task.data.time != timestamp or not np.array_equal(task.data.qpos[:6].astype(np.float32), state): 에 전달됩니다.
        timestamp = float(task.data.time)
        # 값 준비/갱신: np, task → state. 다음 사용: if task.data.time != timestamp or not np.array_equal(task.data.qpos[:6].astype(np.float32), state): 에 전달됩니다.
        state = task.data.qpos[:6].astype(np.float32).copy()
        # 값 준비/갱신: len, self → index. 다음 사용: Image.fromarray(rgb).save(self.directory / f'{index:06d}_{camera}.png', compress_level=1) 에 전달됩니다.
        index = len(self.rows)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → means. 다음 사용: means.extend(rgb.mean((0, 1)).tolist()) 에 전달됩니다.
        means = []
        # --- 반복 처리: CAMERAS에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in CAMERAS:
            # 값 준비/갱신: camera, self → rgb. 다음 사용: if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8: 에 전달됩니다.
            rgb = self.cameras.rgb(camera)
            # --- 조건 분기: rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8를 만족할 때 아래 블록을 실행합니다. ---
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Camera frame does not match reference schema')
            # --- 조건 분기: task.data.time != timestamp or not np.array_equal(task.data.qpos[:6].astype(np.float32), state)를 만족할 때 아래 블록을 실행합니다. ---
            if task.data.time != timestamp or not np.array_equal(task.data.qpos[:6].astype(np.float32), state):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise RuntimeError('Simulator advanced during camera/state acquisition')
            # 계산 순서: self.directory 와 f'{index:06d}_{camera}.png' → 나눕니다.
            Image.fromarray(rgb).save(self.directory / f'{index:06d}_{camera}.png', compress_level=1)
            means.extend(rgb.mean((0, 1)).tolist())
        self.rows.append({'time': timestamp, 'state': state,
                          'action': np.asarray(action, np.float32).copy(),
                          'phase': phase, 'rgb_mean': means})
        # 값 준비/갱신: action, np → self.last_action. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.last_action = np.asarray(action).copy()

    # === 처리 단위: after_step ===
    # 입력: self, task, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/validate_vision.py, src/soarm/pick_place.py, src/soarm/recording/check_api.py, src/soarm/recording/collect_reference.py, tests/test_reference_recording.py
    def after_step(self, task, phase):
        # --- 조건 분기: self.last_action is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.last_action is not None:
            # --- 조건 분기: not np.array_equal(task.data.ctrl, self.last_action)를 만족할 때 아래 블록을 실행합니다. ---
            if not np.array_equal(task.data.ctrl, self.last_action):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise RuntimeError('Action changed between recording ticks')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.held_steps. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.held_steps += 1

    # === 처리 단위: export ===
    # 입력: self, dataset, task_label, sidecar (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/check_api.py, src/soarm/recording/collect.py, src/soarm/recording/collect_reference.py, tests/test_vision_recording.py
    def export(self, dataset, task_label, sidecar):
        # --- 조건 분기: len(self.rows) < 2 or self.held_steps == 0를 만족할 때 아래 블록을 실행합니다. ---
        if len(self.rows) < 2 or self.held_steps == 0:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Insufficient recording or missing held-action evidence')
        # 값 준비/갱신: np, r, self → times. 다음 사용: if not np.all(np.diff(times) > 0) or np.max(np.abs(times - np.arange(len(times)) / 30)) > 0.00201: 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['time']를 계산하여 리스트에 순서대로 모읍니다.
        times = np.array([r['time'] for r in self.rows])
        # --- 조건 분기: not np.all(np.diff(times) > 0) or np.max(np.abs(times - np.arange(len(times)) / 30)) > 0.00201를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.arange(len(times)) 와 30 → 나눕니다.
        # 계산 순서: times 와 np.arange(len(times)) / 30 → 뺍니다.
        if not np.all(np.diff(times) > 0) or np.max(np.abs(times - np.arange(len(times))/30)) > .00201:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid 30 Hz capture clock')
        # --- 반복 처리: enumerate(self.rows)에서 항목을 하나씩 받아 (index, row)에 넣습니다. ---
        for index, row in enumerate(self.rows):
            # --- 조건 분기: not np.isfinite(row['state']).all() or not np.isfinite(row['action']).all()를 만족할 때 아래 블록을 실행합니다. ---
            if not np.isfinite(row['state']).all() or not np.isfinite(row['action']).all():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Nonfinite joint values')
            # 값 준비/갱신: row, task_label → frame. 다음 사용: frame[f'observation.images.{camera}'] = np.asarray(image).copy() 에 전달됩니다.
            frame = {'observation.state': row['state'], 'action': row['action'], 'task': task_label}
            # --- 반복 처리: CAMERAS에서 항목을 하나씩 받아 camera에 넣습니다. ---
            for camera in CAMERAS:
                # --- 자원 범위: Image.open(self.directory / f'{index:06d}_{camera}.png')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                # 계산 순서: self.directory 와 f'{index:06d}_{camera}.png' → 나눕니다.
                with Image.open(self.directory / f'{index:06d}_{camera}.png') as image:
                    # 값 준비/갱신: image, np → frame[f'observation.images.{camera}']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    frame[f'observation.images.{camera}'] = np.asarray(image).copy()
            dataset.add_frame(frame)
        dataset.save_episode(parallel_encoding=False)
        # 값 준비/갱신: Path, sidecar → sidecar. 다음 사용: np.savez_compressed(sidecar, sim_timestamp=times, camera_timestamps=np.column_stack([times, times]), state=np.array([r['state'] for r in self.rows]), action=… 에 전달됩니다.
        sidecar = Path(sidecar)
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['state']를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['action']를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['phase']를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['rgb_mean']를 계산하여 리스트에 순서대로 모읍니다.
        np.savez_compressed(sidecar, sim_timestamp=times,
                           camera_timestamps=np.column_stack([times, times]),
                           state=np.array([r['state'] for r in self.rows]),
                           action=np.array([r['action'] for r in self.rows]),
                           phase=np.array([r['phase'] for r in self.rows]),
                           rgb_mean=np.array([r['rgb_mean'] for r in self.rows]))
        # --- 결과 반환: {'frames': len(self.rows), 'held_action_steps': self.held_steps, 'max_sampling_quantization_s': float(np.max(np.abs(times - np.arange(len(times)) / 30)))}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: np.arange(len(times)) 와 30 → 나눕니다.
        # 계산 순서: times 와 np.arange(len(times)) / 30 → 뺍니다.
        return {'frames': len(self.rows), 'held_action_steps': self.held_steps,
                'max_sampling_quantization_s': float(np.max(np.abs(times-np.arange(len(times))/30)))}


# === 처리 단위: validate_reference_dataset ===
# 입력: root, repo_id, reference
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py
def validate_reference_dataset(root, repo_id, reference):
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets import LeRobotDataset
    # 값 준비/갱신: Path, root → root. 다음 사용: info = json.loads((root / 'meta/info.json').read_text()) 에 전달됩니다.
    root = Path(root)
    # 값 준비/갱신: reference, reference_schema → (ref, _). 다음 사용: for key, feature in ref['features'].items(): 에 전달됩니다.
    ref, _ = reference_schema(reference)
    # 값 준비/갱신: json, root → info. 다음 사용: actual = info['features'][key] 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info = json.loads((root / 'meta/info.json').read_text())
    # --- 반복 처리: ref['features'].items()에서 항목을 하나씩 받아 (key, feature)에 넣습니다. ---
    for key, feature in ref['features'].items():
        # 값 준비/갱신: info, key → actual. 다음 사용: if actual.get(field) != feature.get(field): 에 전달됩니다.
        actual = info['features'][key]
        # --- 반복 처리: ('dtype', 'shape', 'names')에서 항목을 하나씩 받아 field에 넣습니다. ---
        for field in ('dtype', 'shape', 'names'):
            # --- 조건 분기: actual.get(field) != feature.get(field)를 만족할 때 아래 블록을 실행합니다. ---
            if actual.get(field) != feature.get(field):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(f'Reference mismatch: {key}.{field}')
    # --- 조건 분기: set(info['features']) != set(ref['features']) or info['fps'] != ref['fps'] or info['codebase_version'] != ref['codebase_version']를 만족할 때 아래 블록을 실행합니다. ---
    if (set(info['features']) != set(ref['features']) or info['fps'] != ref['fps']
            or info['codebase_version'] != ref['codebase_version']):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Reference feature keys or FPS mismatch')
    # 값 준비/갱신: p, pa, pq, root, sorted → data. 다음 사용: n = len(data['index']) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p)를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    data = pa.concat_tables([pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]).to_pydict()
    # 값 준비/갱신: data, len → n. 다음 사용: if n != info['total_frames'] or not np.array_equal(data['index'], np.arange(n)): 에 전달됩니다.
    n = len(data['index'])
    # --- 조건 분기: n != info['total_frames'] or not np.array_equal(data['index'], np.arange(n))를 만족할 때 아래 블록을 실행합니다. ---
    if n != info['total_frames'] or not np.array_equal(data['index'], np.arange(n)):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Global frame count/index mismatch')
    # --- 조건 분기: not np.isfinite(data['action']).all() or not np.isfinite(data['observation.state']).all()를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(data['action']).all() or not np.isfinite(data['observation.state']).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Nonfinite saved joint data')
    # --- 반복 처리: range(info['total_episodes'])에서 항목을 하나씩 받아 episode에 넣습니다. ---
    for episode in range(info['total_episodes']):
        # 값 준비/갱신: data, episode, np → mask. 다음 사용: length = int(mask.sum()) 에 전달됩니다.
        mask = np.asarray(data['episode_index']) == episode
        # 값 준비/갱신: int, mask → length. 다음 사용: if not np.array_equal(np.asarray(data['frame_index'])[mask], np.arange(length)): 에 전달됩니다.
        length = int(mask.sum())
        # --- 조건 분기: not np.array_equal(np.asarray(data['frame_index'])[mask], np.arange(length))를 만족할 때 아래 블록을 실행합니다. ---
        if not np.array_equal(np.asarray(data['frame_index'])[mask], np.arange(length)):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Episode frame index mismatch')
        # --- 조건 분기: not np.allclose(np.asarray(data['timestamp'])[mask], np.arange(length) / 30, atol=2e-05, rtol=0)를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.arange(length) 와 30 → 나눕니다.
        if not np.allclose(np.asarray(data['timestamp'])[mask], np.arange(length)/30, atol=2e-5, rtol=0):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Episode clock mismatch')
        # --- 자원 범위: np.load(root / 'simulation' / f'episode_{episode:06d}.npz', allow_pickle=False)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        # 계산 순서: root 와 'simulation' → 나눕니다.
        # 계산 순서: root / 'simulation' 와 f'episode_{episode:06d}.npz' → 나눕니다.
        with np.load(root/'simulation'/f'episode_{episode:06d}.npz', allow_pickle=False) as proof:
            # --- 반복 처리: [('state', 'observation.state'), ('action', 'action')]에서 항목을 하나씩 받아 (saved, key)에 넣습니다. ---
            for saved, key in [('state', 'observation.state'), ('action', 'action')]:
                # --- 조건 분기: not np.array_equal(proof[saved], np.asarray(data[key])[mask])를 만족할 때 아래 블록을 실행합니다. ---
                if not np.array_equal(proof[saved], np.asarray(data[key])[mask]):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('Saved state/action differs from acquired sample')
            # --- 조건 분기: not np.array_equal(proof['camera_timestamps'], np.repeat(proof['sim_timestamp'][:, None], 2, axis=1))를 만족할 때 아래 블록을 실행합니다. ---
            if not np.array_equal(proof['camera_timestamps'], np.repeat(proof['sim_timestamp'][:, None],2,axis=1)):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Cross-camera acquisition times differ')
    # Full decode of every video, plus fingerprint comparison in table order.
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → means. 다음 사용: means.extend(proof['rgb_mean']) 에 전달됩니다.
    means = []
    # --- 반복 처리: range(info['total_episodes'])에서 항목을 하나씩 받아 episode에 넣습니다. ---
    for episode in range(info['total_episodes']):
        # --- 자원 범위: np.load(root / 'simulation' / f'episode_{episode:06d}.npz', allow_pickle=False)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        # 계산 순서: root 와 'simulation' → 나눕니다.
        # 계산 순서: root / 'simulation' 와 f'episode_{episode:06d}.npz' → 나눕니다.
        with np.load(root/'simulation'/f'episode_{episode:06d}.npz', allow_pickle=False) as proof:
            means.extend(proof['rgb_mean'])
    # 값 준비/갱신: means, np → means. 다음 사용: error = float(np.max(np.abs(np.asarray(decoded) - means[:, column * 3:(column + 1) * 3]))) 에 전달됩니다.
    means = np.asarray(means)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → video_checks. 다음 사용: video_checks[camera] = {'frames': len(decoded), 'codec': 'av1', 'max_rgb_mean_error': error} 에 전달됩니다.
    video_checks = {}
    # --- 반복 처리: enumerate(CAMERAS)에서 항목을 하나씩 받아 (column, camera)에 넣습니다. ---
    for column, camera in enumerate(CAMERAS):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → decoded. 다음 사용: decoded.append(frame.to_ndarray(format='rgb24').mean((0, 1))) 에 전달됩니다.
        decoded = []
        # --- 반복 처리: sorted((root / 'videos' / f'observation.images.{camera}').glob('**/*.mp4'))에서 항목을 하나씩 받아 path에 넣습니다. ---
        # 계산 순서: root 와 'videos' → 나눕니다.
        # 계산 순서: root / 'videos' 와 f'observation.images.{camera}' → 나눕니다.
        for path in sorted((root/'videos'/f'observation.images.{camera}').glob('**/*.mp4')):
            # --- 자원 범위: av.open(str(path))를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with av.open(str(path)) as container:
                # 값 준비/갱신: container → stream. 다음 사용: if stream.codec_context.codec.id != av.Codec('av1', 'r').id or (stream.width, stream.height) != (640, 480) or stream.average_rate != 30: 에 전달됩니다.
                stream = container.streams.video[0]
                # Decoder names can be libdav1d/libaom-av1 rather than "av1".
                # --- 조건 분기: stream.codec_context.codec.id != av.Codec('av1', 'r').id or (stream.width, stream.height) != (640, 480) or stream.average_rate != 30를 만족할 때 아래 블록을 실행합니다. ---
                if (stream.codec_context.codec.id != av.Codec('av1','r').id
                        or (stream.width,stream.height)!=(640,480)
                        or stream.average_rate != 30):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('Encoded video differs from reference AV1/640x480')
                # --- 반복 처리: container.decode(video=0)에서 항목을 하나씩 받아 frame에 넣습니다. ---
                for frame in container.decode(video=0):
                    decoded.append(frame.to_ndarray(format='rgb24').mean((0,1)))
        # --- 조건 분기: len(decoded) != n를 만족할 때 아래 블록을 실행합니다. ---
        if len(decoded) != n:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'{camera}: video/table length mismatch')
        # 값 준비/갱신: column, decoded, float, means, np → error. 다음 사용: if error > 8: 에 전달됩니다.
        # 계산 순서: column 와 1 → 더합니다.
        # 계산 순서: column + 1 와 3 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: column 와 3 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: np.asarray(decoded) 와 means[:, column * 3:(column + 1) * 3] → 뺍니다.
        error = float(np.max(np.abs(np.asarray(decoded)-means[:,column*3:(column+1)*3])))
        # --- 조건 분기: error > 8를 만족할 때 아래 블록을 실행합니다. ---
        if error > 8:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Encoded RGB fingerprint mismatch')
        # 값 준비/갱신: decoded, error, len → video_checks[camera]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        video_checks[camera] = {'frames':len(decoded),'codec':'av1','max_rgb_mean_error':error}
    # 값 준비/갱신: LeRobotDataset, repo_id, root → ds. 다음 사용: item = ds[index] 에 전달됩니다.
    ds = LeRobotDataset(repo_id, root=root, video_backend='pyav')
    # --- 반복 처리: sorted({0, n // 2, n - 1})에서 항목을 하나씩 받아 index에 넣습니다. ---
    # 계산 순서: n 와 1 → 뺍니다.
    # 계산 순서: n 와 2 → 나눈 몫을 내림합니다.
    for index in sorted({0,n//2,n-1}):
        # 값 준비/갱신: ds, index → item. 다음 사용: if tuple(item[f'observation.images.{camera}'].shape) != (3, 480, 640): 에 전달됩니다.
        item = ds[index]
        # --- 반복 처리: CAMERAS에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in CAMERAS:
            # --- 조건 분기: tuple(item[f'observation.images.{camera}'].shape) != (3, 480, 640)를 만족할 때 아래 블록을 실행합니다. ---
            if tuple(item[f'observation.images.{camera}'].shape) != (3,480,640):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('LeRobot video readback shape mismatch')
    # 값 준비/갱신: info, n, reference, str, video_checks → report. 다음 사용: (root / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    report = {'passed':True, 'reference':str(reference), 'frames':n,
              'episodes':info['total_episodes'],'fps':30,'videos':video_checks,
              'schema_matches_reference':True,'units':'MuJoCo radians, not verified real-motor calibration',
              'scope':'Serialization/synchronization only; success is separately recorded in collection manifest'}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: root 와 'validation_report.json' → 나눕니다.
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    # --- 결과 반환: report를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return report

"""Disk-backed dual-camera recorder matching an inspected LeRobot v3 schema."""
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ('front', 'wrist')
USER_FEATURES = ('action', 'observation.state', *(f'observation.images.{c}' for c in CAMERAS))


def reference_schema(root):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != 30:
        raise ValueError('Expected a 30 FPS LeRobot v3 reference')
    features = {k: copy.deepcopy(info['features'][k]) for k in USER_FEATURES}
    for key in ('action', 'observation.state'):
        if features[key]['dtype'] != 'float32' or features[key]['shape'] != [6]:
            raise ValueError(f'Unsupported reference feature: {key}')
    for camera in CAMERAS:
        f = features[f'observation.images.{camera}']
        if f['dtype'] != 'video' or f['shape'] != [480, 640, 3]:
            raise ValueError('Expected two RGB 640x480 video cameras')
    return info, features


def create_reference_dataset(root, repo_id, reference):
    from lerobot.datasets import LeRobotDataset
    from lerobot.configs.video import encoder_config_from_video_info
    _, features = reference_schema(reference)
    encoder = encoder_config_from_video_info(features['observation.images.front'].pop('info', {}))
    features['observation.images.wrist'].pop('info', None)
    return LeRobotDataset.create(
        repo_id=repo_id, root=Path(root), fps=30, features=features,
        robot_type='so101_simulation', use_videos=True, video_backend='pyav',
        image_writer_threads=2, encoder_threads=2, rgb_encoder=encoder,
    )


class ReferenceEpisode:
    def __init__(self, cameras, directory):
        self.cameras = cameras
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.rows = []
        self.last_action = None
        self.held_steps = 0

    def capture(self, task, action, phase):
        timestamp = float(task.data.time)
        state = task.data.qpos[:6].astype(np.float32).copy()
        index = len(self.rows)
        means = []
        for camera in CAMERAS:
            rgb = self.cameras.rgb(camera)
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError('Camera frame does not match reference schema')
            if task.data.time != timestamp or not np.array_equal(task.data.qpos[:6].astype(np.float32), state):
                raise RuntimeError('Simulator advanced during camera/state acquisition')
            Image.fromarray(rgb).save(self.directory / f'{index:06d}_{camera}.png', compress_level=1)
            means.extend(rgb.mean((0, 1)).tolist())
        self.rows.append({'time': timestamp, 'state': state,
                          'action': np.asarray(action, np.float32).copy(),
                          'phase': phase, 'rgb_mean': means})
        self.last_action = np.asarray(action).copy()

    def after_step(self, task, phase):
        if self.last_action is not None:
            if not np.array_equal(task.data.ctrl, self.last_action):
                raise RuntimeError('Action changed between recording ticks')
            self.held_steps += 1

    def export(self, dataset, task_label, sidecar):
        if len(self.rows) < 2 or self.held_steps == 0:
            raise ValueError('Insufficient recording or missing held-action evidence')
        times = np.array([r['time'] for r in self.rows])
        if not np.all(np.diff(times) > 0) or np.max(np.abs(times - np.arange(len(times))/30)) > .00201:
            raise ValueError('Invalid 30 Hz capture clock')
        for index, row in enumerate(self.rows):
            if not np.isfinite(row['state']).all() or not np.isfinite(row['action']).all():
                raise ValueError('Nonfinite joint values')
            frame = {'observation.state': row['state'], 'action': row['action'], 'task': task_label}
            for camera in CAMERAS:
                with Image.open(self.directory / f'{index:06d}_{camera}.png') as image:
                    frame[f'observation.images.{camera}'] = np.asarray(image).copy()
            dataset.add_frame(frame)
        dataset.save_episode(parallel_encoding=False)
        sidecar = Path(sidecar)
        np.savez_compressed(sidecar, sim_timestamp=times,
                           camera_timestamps=np.column_stack([times, times]),
                           state=np.array([r['state'] for r in self.rows]),
                           action=np.array([r['action'] for r in self.rows]),
                           phase=np.array([r['phase'] for r in self.rows]),
                           rgb_mean=np.array([r['rgb_mean'] for r in self.rows]))
        return {'frames': len(self.rows), 'held_action_steps': self.held_steps,
                'max_sampling_quantization_s': float(np.max(np.abs(times-np.arange(len(times))/30)))}


def validate_reference_dataset(root, repo_id, reference):
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets import LeRobotDataset
    root = Path(root)
    ref, _ = reference_schema(reference)
    info = json.loads((root / 'meta/info.json').read_text())
    for key, feature in ref['features'].items():
        actual = info['features'][key]
        for field in ('dtype', 'shape', 'names'):
            if actual.get(field) != feature.get(field):
                raise ValueError(f'Reference mismatch: {key}.{field}')
    if (set(info['features']) != set(ref['features']) or info['fps'] != ref['fps']
            or info['codebase_version'] != ref['codebase_version']):
        raise ValueError('Reference feature keys or FPS mismatch')
    data = pa.concat_tables([pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]).to_pydict()
    n = len(data['index'])
    if n != info['total_frames'] or not np.array_equal(data['index'], np.arange(n)):
        raise ValueError('Global frame count/index mismatch')
    if not np.isfinite(data['action']).all() or not np.isfinite(data['observation.state']).all():
        raise ValueError('Nonfinite saved joint data')
    for episode in range(info['total_episodes']):
        mask = np.asarray(data['episode_index']) == episode
        length = int(mask.sum())
        if not np.array_equal(np.asarray(data['frame_index'])[mask], np.arange(length)):
            raise ValueError('Episode frame index mismatch')
        if not np.allclose(np.asarray(data['timestamp'])[mask], np.arange(length)/30, atol=2e-5, rtol=0):
            raise ValueError('Episode clock mismatch')
        with np.load(root/'simulation'/f'episode_{episode:06d}.npz', allow_pickle=False) as proof:
            for saved, key in [('state', 'observation.state'), ('action', 'action')]:
                if not np.array_equal(proof[saved], np.asarray(data[key])[mask]):
                    raise ValueError('Saved state/action differs from acquired sample')
            if not np.array_equal(proof['camera_timestamps'], np.repeat(proof['sim_timestamp'][:, None],2,axis=1)):
                raise ValueError('Cross-camera acquisition times differ')
    # Full decode of every video, plus fingerprint comparison in table order.
    means = []
    for episode in range(info['total_episodes']):
        with np.load(root/'simulation'/f'episode_{episode:06d}.npz', allow_pickle=False) as proof:
            means.extend(proof['rgb_mean'])
    means = np.asarray(means)
    video_checks = {}
    for column, camera in enumerate(CAMERAS):
        decoded = []
        for path in sorted((root/'videos'/f'observation.images.{camera}').glob('**/*.mp4')):
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                # Decoder names can be libdav1d/libaom-av1 rather than "av1".
                if (stream.codec_context.codec.id != av.Codec('av1','r').id
                        or (stream.width,stream.height)!=(640,480)
                        or stream.average_rate != 30):
                    raise ValueError('Encoded video differs from reference AV1/640x480')
                for frame in container.decode(video=0):
                    decoded.append(frame.to_ndarray(format='rgb24').mean((0,1)))
        if len(decoded) != n:
            raise ValueError(f'{camera}: video/table length mismatch')
        error = float(np.max(np.abs(np.asarray(decoded)-means[:,column*3:(column+1)*3])))
        if error > 8:
            raise ValueError('Encoded RGB fingerprint mismatch')
        video_checks[camera] = {'frames':len(decoded),'codec':'av1','max_rgb_mean_error':error}
    ds = LeRobotDataset(repo_id, root=root, video_backend='pyav')
    for index in sorted({0,n//2,n-1}):
        item = ds[index]
        for camera in CAMERAS:
            if tuple(item[f'observation.images.{camera}'].shape) != (3,480,640):
                raise ValueError('LeRobot video readback shape mismatch')
    report = {'passed':True, 'reference':str(reference), 'frames':n,
              'episodes':info['total_episodes'],'fps':30,'videos':video_checks,
              'schema_matches_reference':True,'units':'MuJoCo radians, not verified real-motor calibration',
              'scope':'Serialization/synchronization only; success is separately recorded in collection manifest'}
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

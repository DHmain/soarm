"""Capture D435i aligned RGB-D and selected RGB nodes; no motor access."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def main():
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--rgb-nodes', nargs='*', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'scope': 'Individual camera snapshots; synchronization and extrinsics unverified',
              'serial': args.serial, 'rgb_nodes': {}, 'motor_commands_sent': 0}
    pipeline = rs.pipeline()
    started = False
    try:
        config = rs.config()
        config.enable_device(args.serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = pipeline.start(config)
        started = True
        align = rs.align(rs.stream.color)
        for _ in range(30):
            frames = pipeline.wait_for_frames(5000)
        aligned = align.process(frames)
        color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        rgb_array, depth_array = np.asanyarray(color.get_data()), np.asanyarray(depth.get_data())
        if not cv2.imwrite(str(args.output / 'rgbd_color.png'), rgb_array):
            raise RuntimeError('RGB image write failed')
        np.save(args.output / 'rgbd_depth_aligned_z16.npy', depth_array)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intr = depth.profile.as_video_stream_profile().get_intrinsics()
        report['rgbd'] = {'capture_passed': True, 'depth_scale_m': scale,
                          'depth_valid_fraction': float(np.mean(depth_array > 0)),
                          'aligned_to': 'color',
                          'intrinsics': {k: getattr(intr, k) for k in ('width','height','fx','fy','ppx','ppy','coeffs')},
                          'distortion_model': str(intr.model),
                          'color_timestamp_ms': color.get_timestamp(),
                          'depth_timestamp_ms': depth.get_timestamp(),
                          'color_timestamp_domain': str(color.get_frame_timestamp_domain()),
                          'depth_timestamp_domain': str(depth.get_frame_timestamp_domain())}
    except Exception as exc:
        report['rgbd'] = {'capture_passed': False, 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        if started:
            pipeline.stop()
    for node in args.rgb_nodes:
        capture = cv2.VideoCapture(node, cv2.CAP_V4L2)
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = False, None
            for _ in range(10):
                ok, frame = capture.read()
                if not ok:
                    break
            saved = bool(ok and cv2.imwrite(str(args.output / (Path(node).name + '.jpg')), frame))
            report['rgb_nodes'][node] = {'capture_passed': saved,
                                         'shape': list(frame.shape) if ok else None,
                                         'role': 'unassigned_front_or_wrist'}
        finally:
            capture.release()
    report['collection_ready'] = False
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

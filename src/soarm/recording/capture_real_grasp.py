"""Operator-triggered grasp reference: joint feedback + wrist RGB, no actuation."""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from ..control.web_controller import USBFollower
from ..control.live_monitor import WRIST_PATH
from ..control.fit_display_mapping import DisplayCandidate
from .initial_pose import JOINT_NAMES
from ..pick_place import ROOT


def stationary_real(history):
    values = np.asarray(history, float)
    if values.ndim != 2 or values.shape[1] != 6 or len(values) < 8 or not np.isfinite(values).all():
        raise ValueError('Wait for eight valid feedback samples')
    if np.max(np.ptp(values, axis=0)) > .5:
        raise ValueError('Arm moving; hold stationary before C')
    return values[-1].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera', default=WRIST_PATH)
    parser.add_argument('--candidate', type=Path, default=ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new output directory')
    raw = args.candidate.read_bytes()
    candidate = DisplayCandidate(json.loads(raw))
    args.output.mkdir(parents=True)
    follower = USBFollower()
    camera = None
    report = {'date': datetime.now().isoformat(), 'mode': 'real_grasp_reference_read_only',
              'motor_commands_sent': 0, 'captures': [], 'camera_path': args.camera,
              'candidate': str(args.candidate), 'candidate_sha256': hashlib.sha256(raw).hexdigest(),
              'scope': 'Operator-triggered static references; not force-verified grasp or trainable demonstration'}
    try:
        identity = follower.connect()
        candidate.check_context(follower.robot.calibration_fpath, identity['motor_readback_sha256'])
        report['identity'] = identity
        real, torque = follower.read()
        if any(torque):
            raise ValueError('Torque must already be OFF; no torque settings are changed')
        camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        if not camera.isOpened():
            raise ValueError('Wrist camera unavailable')
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        history = deque(maxlen=10)
        title = 'SO101 real grasp reference | C capture | Q quit'
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        status = 'Support arm, manually grasp cube, hold still, then C'
        print('READY: wrist preview open. C saves stationary grasp reference; Q closes. Torque/position writes: 0.', flush=True)
        while True:
            real, torque = follower.read()
            read_at = time.time()
            if any(torque):
                raise ValueError('Torque became ON; capture stopped without changing torque')
            history.append(real.copy())
            ok, image = camera.read()
            if not ok:
                raise ValueError('Camera frame read failed')
            frame_at = time.time()
            display = image.copy()
            lines = [status, 'REAL: '+', '.join(f'{v:.1f}' for v in real),
                     candidate.range_warning(real) or 'C: capture | Q: close | TORQUE OFF',
                     f'Saved {len(report["captures"])} | operator reference, not grasp success proof']
            for i, line in enumerate(lines):
                cv2.putText(display, line, (8, 22+i*22), cv2.FONT_HERSHEY_SIMPLEX, .42, (0,0,0), 3)
                cv2.putText(display, line, (8, 22+i*22), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,255,230), 1)
            cv2.imshow(title, display)
            key = cv2.waitKey(15) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('c'), ord('C')):
                try:
                    frozen = stationary_real(history)
                    # Confirm that the arm did not move during frame read.
                    after, torque = follower.read()
                    if any(torque) or np.max(np.abs(after-frozen)) > .5:
                        raise ValueError('Pose changed during frame capture; retry')
                    number = len(report['captures'])+1
                    jpg = args.output/f'grasp_{number:03d}.jpg'
                    if not cv2.imwrite(str(jpg), image):
                        raise ValueError('Image write failed')
                    row = {'captured_at': datetime.now().isoformat(), 'joint_names': JOINT_NAMES,
                           'real_pos': frozen.tolist(), 'torque': torque,
                           'display_sim_rad': candidate.convert(frozen).tolist(),
                           'range_warning': candidate.range_warning(frozen),
                           'image': str(jpg), 'feedback_time_unix': read_at, 'frame_read_time_unix': frame_at,
                           'timestamp_scope': 'Host read times; camera exposure timestamp not available',
                           'operator_trigger': 'C key', 'physical_grasp_success_verified': False}
                    (args.output/f'grasp_{number:03d}.json').write_text(json.dumps(row, indent=2)+'\n')
                    report['captures'].append(row)
                    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
                    status = f'Saved grasp {number}; change reference pose or Q to finish'
                    print(status, flush=True)
                except ValueError as exc:
                    status = str(exc)
                    print('Capture rejected:', status, flush=True)
    except KeyboardInterrupt:
        report['exit'] = 'interrupted'
    except Exception as exc:
        report['error'] = str(exc)
        print('ERROR:', exc, flush=True)
    finally:
        if camera is not None:
            camera.release()
        follower.close()
        cv2.destroyAllWindows()
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if report.get('error'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

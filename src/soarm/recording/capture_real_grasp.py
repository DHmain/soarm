# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Operator-triggered grasp reference: joint feedback + wrist RGB, no actuation."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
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


# === 처리 단위: stationary_real ===
# 입력: history
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/capture_real_grasp.py, tests/test_capture_real_grasp.py
def stationary_real(history):
    # 값 준비/갱신: float, history, np → values. 다음 사용: if values.ndim != 2 or values.shape[1] != 6 or len(values) < 8 or (not np.isfinite(values).all()): 에 전달됩니다.
    values = np.asarray(history, float)
    # --- 조건 분기: values.ndim != 2 or values.shape[1] != 6 or len(values) < 8 or (not np.isfinite(values).all())를 만족할 때 아래 블록을 실행합니다. ---
    if values.ndim != 2 or values.shape[1] != 6 or len(values) < 8 or not np.isfinite(values).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Wait for eight valid feedback samples')
    # --- 조건 분기: np.max(np.ptp(values, axis=0)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
    if np.max(np.ptp(values, axis=0)) > .5:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Arm moving; hold stationary before C')
    # --- 결과 반환: values[-1].copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return values[-1].copy()


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--output', type=Path, required=True) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera', default=WRIST_PATH)
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit1234.json' → 나눕니다.
    parser.add_argument('--candidate', type=Path, default=ROOT/'artifacts/control/2026-11-05-display-mapping-refit1234.json')
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Choose a new output directory')
    # 값 준비/갱신: args → raw. 다음 사용: candidate = DisplayCandidate(json.loads(raw)) 에 전달됩니다.
    raw = args.candidate.read_bytes()
    # 값 준비/갱신: DisplayCandidate, json, raw → candidate. 다음 사용: candidate.check_context(follower.robot.calibration_fpath, identity['motor_readback_sha256']) 에 전달됩니다.
    candidate = DisplayCandidate(json.loads(raw))
    args.output.mkdir(parents=True)
    # 값 준비/갱신: USBFollower → follower. 다음 사용: identity = follower.connect() 에 전달됩니다.
    follower = USBFollower()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → camera. 다음 사용: if not camera.isOpened(): 에 전달됩니다.
    camera = None
    # 값 준비/갱신: args, datetime, hashlib, raw, str → report. 다음 사용: report['identity'] = identity 에 전달됩니다.
    report = {'date': datetime.now().isoformat(), 'mode': 'real_grasp_reference_read_only',
              'motor_commands_sent': 0, 'captures': [], 'camera_path': args.camera,
              'candidate': str(args.candidate), 'candidate_sha256': hashlib.sha256(raw).hexdigest(),
              'scope': 'Operator-triggered static references; not force-verified grasp or trainable demonstration'}
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 값 준비/갱신: follower → identity. 다음 사용: candidate.check_context(follower.robot.calibration_fpath, identity['motor_readback_sha256']) 에 전달됩니다.
        identity = follower.connect()
        candidate.check_context(follower.robot.calibration_fpath, identity['motor_readback_sha256'])
        # 값 준비/갱신: identity → report['identity']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['identity'] = identity
        # 값 준비/갱신: follower → (real, torque). 다음 사용: if any(torque): 에 전달됩니다.
        real, torque = follower.read()
        # --- 조건 분기: any(torque)를 만족할 때 아래 블록을 실행합니다. ---
        if any(torque):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Torque must already be OFF; no torque settings are changed')
        # 값 준비/갱신: args, cv2 → camera. 다음 사용: if not camera.isOpened(): 에 전달됩니다.
        camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        # --- 조건 분기: not camera.isOpened()를 만족할 때 아래 블록을 실행합니다. ---
        if not camera.isOpened():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Wrist camera unavailable')
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # 값 준비/갱신: deque → history. 다음 사용: history.append(real.copy()) 에 전달됩니다.
        history = deque(maxlen=10)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → title. 다음 사용: cv2.namedWindow(title, cv2.WINDOW_NORMAL) 에 전달됩니다.
        title = 'SO101 real grasp reference | C capture | Q quit'
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → status. 다음 사용: lines = [status, 'REAL: ' + ', '.join((f'{v:.1f}' for v in real)), candidate.range_warning(real) or 'C: capture | Q: close | TORQUE OFF', f"Saved {len(report… 에 전달됩니다.
        status = 'Support arm, manually grasp cube, hold still, then C'
        print('READY: wrist preview open. C saves stationary grasp reference; Q closes. Torque/position writes: 0.', flush=True)
        # --- 반복 조건: True가 참인 동안 실행합니다. ---
        while True:
            # 값 준비/갱신: follower → (real, torque). 다음 사용: if any(torque): 에 전달됩니다.
            real, torque = follower.read()
            # 값 준비/갱신: time → read_at. 다음 사용: row = {'captured_at': datetime.now().isoformat(), 'joint_names': JOINT_NAMES, 'real_pos': frozen.tolist(), 'torque': torque, 'display_sim_rad': candidate.con… 에 전달됩니다.
            read_at = time.time()
            # --- 조건 분기: any(torque)를 만족할 때 아래 블록을 실행합니다. ---
            if any(torque):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Torque became ON; capture stopped without changing torque')
            history.append(real.copy())
            # 값 준비/갱신: camera → (ok, image). 다음 사용: if not ok: 에 전달됩니다.
            ok, image = camera.read()
            # --- 조건 분기: not ok를 만족할 때 아래 블록을 실행합니다. ---
            if not ok:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Camera frame read failed')
            # 값 준비/갱신: time → frame_at. 다음 사용: row = {'captured_at': datetime.now().isoformat(), 'joint_names': JOINT_NAMES, 'real_pos': frozen.tolist(), 'torque': torque, 'display_sim_rad': candidate.con… 에 전달됩니다.
            frame_at = time.time()
            # 값 준비/갱신: image → display. 다음 사용: cv2.putText(display, line, (8, 22 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3) 에 전달됩니다.
            display = image.copy()
            # 값 준비/갱신: candidate, len, real, report, status, v → lines. 다음 사용: for i, line in enumerate(lines): 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. real에서 값을 꺼내 v에 대입합니다.
            #   마지막: f'{v:.1f}'를 요청될 때 하나씩 생성합니다.
            lines = [status, 'REAL: '+', '.join(f'{v:.1f}' for v in real),
                     candidate.range_warning(real) or 'C: capture | Q: close | TORQUE OFF',
                     f'Saved {len(report["captures"])} | operator reference, not grasp success proof']
            # --- 반복 처리: enumerate(lines)에서 항목을 하나씩 받아 (i, line)에 넣습니다. ---
            for i, line in enumerate(lines):
                # 계산 순서: i 와 22 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: 22 와 i * 22 → 더합니다.
                cv2.putText(display, line, (8, 22+i*22), cv2.FONT_HERSHEY_SIMPLEX, .42, (0,0,0), 3)
                # 계산 순서: i 와 22 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: 22 와 i * 22 → 더합니다.
                cv2.putText(display, line, (8, 22+i*22), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,255,230), 1)
            cv2.imshow(title, display)
            # 값 준비/갱신: cv2 → key. 다음 사용: if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: 에 전달됩니다.
            key = cv2.waitKey(15) & 0xff
            # --- 조건 분기: key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1를 만족할 때 아래 블록을 실행합니다. ---
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            # --- 조건 분기: key in (ord('c'), ord('C'))를 만족할 때 아래 블록을 실행합니다. ---
            if key in (ord('c'), ord('C')):
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    # 값 준비/갱신: history, stationary_real → frozen. 다음 사용: if any(torque) or np.max(np.abs(after - frozen)) > 0.5: 에 전달됩니다.
                    frozen = stationary_real(history)
                    # Confirm that the arm did not move during frame read.
                    # 값 준비/갱신: follower → (after, torque). 다음 사용: if any(torque) or np.max(np.abs(after - frozen)) > 0.5: 에 전달됩니다.
                    after, torque = follower.read()
                    # --- 조건 분기: any(torque) or np.max(np.abs(after - frozen)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: after 와 frozen → 뺍니다.
                    if any(torque) or np.max(np.abs(after-frozen)) > .5:
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise ValueError('Pose changed during frame capture; retry')
                    # 값 준비/갱신: len, report → number. 다음 사용: jpg = args.output / f'grasp_{number:03d}.jpg' 에 전달됩니다.
                    # 계산 순서: len(report['captures']) 와 1 → 더합니다.
                    number = len(report['captures'])+1
                    # 값 준비/갱신: args, number → jpg. 다음 사용: if not cv2.imwrite(str(jpg), image): 에 전달됩니다.
                    # 계산 순서: args.output 와 f'grasp_{number:03d}.jpg' → 나눕니다.
                    jpg = args.output/f'grasp_{number:03d}.jpg'
                    # --- 조건 분기: not cv2.imwrite(str(jpg), image)를 만족할 때 아래 블록을 실행합니다. ---
                    if not cv2.imwrite(str(jpg), image):
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise ValueError('Image write failed')
                    # 값 준비/갱신: JOINT_NAMES, candidate, datetime, frame_at, frozen, jpg, read_at, str, torque → row. 다음 사용: (args.output / f'grasp_{number:03d}.json').write_text(json.dumps(row, indent=2) + '\n') 에 전달됩니다.
                    row = {'captured_at': datetime.now().isoformat(), 'joint_names': JOINT_NAMES,
                           'real_pos': frozen.tolist(), 'torque': torque,
                           'display_sim_rad': candidate.convert(frozen).tolist(),
                           'range_warning': candidate.range_warning(frozen),
                           'image': str(jpg), 'feedback_time_unix': read_at, 'frame_read_time_unix': frame_at,
                           'timestamp_scope': 'Host read times; camera exposure timestamp not available',
                           'operator_trigger': 'C key', 'physical_grasp_success_verified': False}
                    # 계산 순서: json.dumps(row, indent=2) 와 '\n' → 더합니다.
                    # 계산 순서: args.output 와 f'grasp_{number:03d}.json' → 나눕니다.
                    (args.output/f'grasp_{number:03d}.json').write_text(json.dumps(row, indent=2)+'\n')
                    report['captures'].append(row)
                    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
                    # 계산 순서: args.output 와 'report.json' → 나눕니다.
                    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
                    # 값 준비/갱신: number → status. 다음 사용: print(status, flush=True) 에 전달됩니다.
                    status = f'Saved grasp {number}; change reference pose or Q to finish'
                    print(status, flush=True)
                except ValueError as exc:
                    # 값 준비/갱신: exc, str → status. 다음 사용: print('Capture rejected:', status, flush=True) 에 전달됩니다.
                    status = str(exc)
                    print('Capture rejected:', status, flush=True)
    except KeyboardInterrupt:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['exit']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['exit'] = 'interrupted'
    except Exception as exc:
        # 값 준비/갱신: exc, str → report['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['error'] = str(exc)
        print('ERROR:', exc, flush=True)
    finally:
        # --- 조건 분기: camera is not None를 만족할 때 아래 블록을 실행합니다. ---
        if camera is not None:
            camera.release()
        follower.close()
        cv2.destroyAllWindows()
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: args.output 와 'report.json' → 나눕니다.
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    # --- 조건 분기: report.get('error')를 만족할 때 아래 블록을 실행합니다. ---
    if report.get('error'):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

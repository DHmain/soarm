# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Display saved follower reference and separately projected physics start. No hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from ..pick_place import ROOT
from .generate_motion import SimulatorTeacher
from .initial_pose import JOINT_NAMES
from .replay_real import display_frame


# === 처리 단위: load_reference ===
# 입력: path
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/initial_pose_viewer.py
def load_reference(path):
    # 값 준비/갱신: Path, json, path → profile. 다음 사용: q = np.asarray(profile['qpos_rad'], float) 에 전달됩니다.
    profile = json.loads(Path(path).read_text())
    # 값 준비/갱신: float, np, profile → q. 다음 사용: if profile['joint_names'] != JOINT_NAMES or q.shape != (6,) or (not np.isfinite(q).all()): 에 전달됩니다.
    q = np.asarray(profile['qpos_rad'], float)
    # --- 조건 분기: profile['joint_names'] != JOINT_NAMES or q.shape != (6,) or (not np.isfinite(q).all())를 만족할 때 아래 블록을 실행합니다. ---
    if profile['joint_names'] != JOINT_NAMES or q.shape != (6,) or not np.isfinite(q).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Saved follower pose must contain six finite radians in model joint order')
    # --- 결과 반환: (q, profile)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return q, profile


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--profile', type=Path, default=ROOT / 'context/follower_initial_pose.json') 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    # 계산 순서: ROOT 와 'context/follower_initial_pose.json' → 나눕니다.
    parser.add_argument('--profile', type=Path, default=ROOT/'context/follower_initial_pose.json')
    parser.add_argument('--check', action='store_true', help='Validate saved pose display without opening GUI')
    parser.add_argument('--adjust', action='store_true', help='Edit virtual pose only: 1..6 joint, Q/E +/-0.5deg, ENTER save draft')
    # 값 준비/갱신: parser → args. 다음 사용: reference, profile = load_reference(args.profile) 에 전달됩니다.
    args = parser.parse_args()
    # 값 준비/갱신: args, load_reference → (reference, profile). 다음 사용: initial = edited if args.adjust else reference 에 전달됩니다.
    reference, profile = load_reference(args.profile)
    # 값 준비/갱신: ROOT, json → physics. 다음 사용: projected = np.asarray(physics['qpos_rad'], float) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/simulation_start_pose.json' → 나눕니다.
    physics = json.loads((ROOT/'context/simulation_start_pose.json').read_text())
    # 값 준비/갱신: float, np, physics → projected. 다음 사용: edited = projected.copy() 에 전달됩니다.
    projected = np.asarray(physics['qpos_rad'], float)
    # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: task.model.geom(name).rgba[3] = 0 에 전달됩니다.
    task = SimulatorTeacher(start_pose='zero')
    # --- 반복 처리: ['cube', 'pick_riser', 'place_riser', 'box_left', 'box_right', 'box_back', 'box_front']에서 항목을 하나씩 받아 name에 넣습니다. ---
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.model.geom(name).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.model.geom(name).rgba[3] = 0
    # 값 준비/갱신: projected → edited. 다음 사용: initial = edited if args.adjust else reference 에 전달됩니다.
    edited = projected.copy()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → selected. 다음 사용: candidate[selected] += np.deg2rad(-0.5 if key == 81 else 0.5) 에 전달됩니다.
    selected = 0
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → status. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls', f"{('VI… 에 전달됩니다.
    status = 'ENTER saves a virtual pose draft; no motor commands'
    # 값 준비/갱신: JOINT_NAMES, n, np, task → limits. 다음 사용: if np.any(candidate < limits[:, 0]) or np.any(candidate > limits[:, 1]): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
    #   마지막: task.model.joint(n).range를 계산하여 리스트에 순서대로 모읍니다.
    limits = np.array([task.model.joint(n).range for n in JOINT_NAMES])
    # 값 준비/갱신: args, edited, reference → initial. 다음 사용: display_frame(task, initial, 0.0) 에 전달됩니다.
    initial = edited if args.adjust else reference
    display_frame(task, initial, 0.)
    # --- 조건 분기: args.check를 만족할 때 아래 블록을 실행합니다. ---
    if args.check:
        # 검증 기준: np.array_equal(task.data.qpos[:6], initial)가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
        assert np.array_equal(task.data.qpos[:6], initial)
        # 검증 기준: np.isfinite(task.data.site_xpos).all()가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
        assert np.isfinite(task.data.site_xpos).all()
        print(json.dumps({'saved_pose_display_passed':True,'values_clipped':False,
            'physics_steps':0,'hardware_connected':False,'adjust_mode':args.adjust,'qpos_deg':np.rad2deg(initial).tolist()},indent=2))
        # --- 결과 반환: 반환값 없이 현재 함수를 끝냅니다. ---
        return
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import mujoco.viewer
    # 값 준비/갱신: SimpleQueue → events. 다음 사용: with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer: 에 전달됩니다.
    events = SimpleQueue()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → show_reference. 다음 사용: show_reference = not show_reference 에 전달됩니다.
    show_reference = True
    # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer:
        # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with viewer.lock():
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.lookat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.lookat[:] = [.17,0,.15]
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.distance. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.distance = .72
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.azimuth. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.azimuth = 135
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.elevation. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.elevation = -25
        print('Virtual pose adjustment ready. 1..6 joint; Q/E +/-0.5deg; ENTER save draft. No hardware IO.' if args.adjust else 'Saved follower initial pose ready. TAB toggles exact saved reference / projected physics start. No hardware IO.',flush=True)
        # --- 반복 조건: viewer.is_running()가 참인 동안 실행합니다. ---
        while viewer.is_running():
            # --- 반복 조건: True가 참인 동안 실행합니다. ---
            while True:
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    # 값 준비/갱신: events → key. 다음 사용: if not args.adjust and key == 258: 에 전달됩니다.
                    key = events.get_nowait()
                    # --- 조건 분기: not args.adjust and key == 258를 만족할 때 아래 블록을 실행합니다. ---
                    if not args.adjust and key == 258:
                        # 값 준비/갱신: show_reference → show_reference. 다음 사용: q = edited if args.adjust else reference if show_reference else projected 에 전달됩니다.
                        show_reference = not show_reference
                    # --- 조건 분기: args.adjust를 만족할 때 아래 블록을 실행합니다. ---
                    elif args.adjust:
                        # --- 조건 분기: 49 <= key <= 54를 만족할 때 아래 블록을 실행합니다. ---
                        if 49 <= key <= 54:
                            # 값 준비/갱신: key → selected. 다음 사용: candidate[selected] += np.deg2rad(-0.5 if key == 81 else 0.5) 에 전달됩니다.
                            # 계산 순서: key 와 49 → 뺍니다.
                            selected = key-49
                        # --- 조건 분기: key in (81, 69)를 만족할 때 아래 블록을 실행합니다. ---
                        elif key in (81,69):
                            # 값 준비/갱신: edited → candidate. 다음 사용: candidate[selected] += np.deg2rad(-0.5 if key == 81 else 0.5) 에 전달됩니다.
                            candidate = edited.copy()
                            # 값 준비/갱신: key, np → candidate[selected]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                            candidate[selected] += np.deg2rad(-.5 if key==81 else .5)
                            # --- 조건 분기: np.any(candidate < limits[:, 0]) or np.any(candidate > limits[:, 1])를 만족할 때 아래 블록을 실행합니다. ---
                            if np.any(candidate<limits[:,0]) or np.any(candidate>limits[:,1]):
                                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → status. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls', f"{('VI… 에 전달됩니다.
                                status = 'Model joint limit reached; target rejected'
                            else:
                                # 값 준비/갱신: candidate → edited. 다음 사용: output.write_text(json.dumps({'joint_names': JOINT_NAMES, 'qpos_rad': edited.tolist(), 'source': 'operator_adjusted_virtual_pose_only', 'verified': False, 'p… 에 전달됩니다.
                                edited = candidate
                                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → status. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls', f"{('VI… 에 전달됩니다.
                                status = 'Virtual pose edited; physics/collisions not validated'
                        # --- 조건 분기: key == 82를 만족할 때 아래 블록을 실행합니다. ---
                        elif key == 82:
                            # 값 준비/갱신: projected → edited. 다음 사용: output.write_text(json.dumps({'joint_names': JOINT_NAMES, 'qpos_rad': edited.tolist(), 'source': 'operator_adjusted_virtual_pose_only', 'verified': False, 'p… 에 전달됩니다.
                            edited = projected.copy()
                            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → status. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls', f"{('VI… 에 전달됩니다.
                            status = 'Reset to saved physics initial pose'
                        # --- 조건 분기: key in (257, 335)를 만족할 때 아래 블록을 실행합니다. ---
                        elif key in (257,335):
                            # 값 준비/갱신: ROOT, datetime → output. 다음 사용: output.parent.mkdir(parents=True, exist_ok=True) 에 전달됩니다.
                            # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
                            # 계산 순서: ROOT / 'artifacts/control' 와 f'virtual_pose_draft_{datetime.now():%Y%m%d_%H%M%S_%f}.json' → 나눕니다.
                            output = ROOT/'artifacts/control'/f'virtual_pose_draft_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
                            output.parent.mkdir(parents=True,exist_ok=True)
                            # 계산 순서: json.dumps({'joint_names': JOINT_NAMES, 'qpos_rad': edited.tolist(), 'source': 'operator_adjusted_virtual_pose_only', 'verified': False, 'physical_calibration_verified': False, … 와 '\n' → 더합니다.
                            output.write_text(json.dumps({'joint_names':JOINT_NAMES,'qpos_rad':edited.tolist(),
                                'source':'operator_adjusted_virtual_pose_only','verified':False,
                                'physical_calibration_verified':False,'physics_validated':False,
                                'hardware_connected':False,'motor_commands_sent':0},indent=2)+'\n')
                            # 값 준비/갱신: output → status. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls', f"{('VI… 에 전달됩니다.
                            status = f'Saved {output.name}'
                            print(f'Saved virtual pose draft: {output}',flush=True)
                except Empty:
                    break
            # 값 준비/갱신: args, edited, projected, reference, show_reference → q. 다음 사용: display_frame(task, q, 0.0) 에 전달됩니다.
            q = edited if args.adjust else reference if show_reference else projected
            # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with viewer.lock():
                display_frame(task,q,0.)
            # 축약 반복 풀어 읽기:
            #   1. np.rad2deg(q)에서 값을 꺼내 v에 대입합니다.
            #   마지막: f'{v:.2f}'를 요청될 때 하나씩 생성합니다.
            # 계산 순서: f"{('VIRTUAL ADJUSTMENT ONLY' if args.adjust else 'Exact saved reference (outside model limits)' if show_reference else 'Projected physics start')}\nPhysics OFF | no hardware co… 와 ', '.join((f'{v:.2f}' for v in np.rad2deg(q))) → 더합니다.
            # 계산 순서: f"{('VIRTUAL ADJUSTMENT ONLY' if args.adjust else 'Exact saved reference (outside model limits)' if show_reference else 'Projected physics start')}\nPhysics OFF | no hardware co… 와 '\n' → 더합니다.
            # 계산 순서: f"{('VIRTUAL ADJUSTMENT ONLY' if args.adjust else 'Exact saved reference (outside model limits)' if show_reference else 'Projected physics start')}\nPhysics OFF | no hardware co… 와 'No real arm connected; virtual draft is not calibrated' if args.adjust else 'MISMATCH: cached conversion unverified' if profile.get('calibration_mismatch') else 'Physical mappi… → 더합니다.
            # 계산 순서: f"{('VIRTUAL ADJUSTMENT ONLY' if args.adjust else 'Exact saved reference (outside model limits)' if show_reference else 'Projected physics start')}\nPhysics OFF | no hardware co… 와 '\n' → 더합니다.
            # 계산 순서: f"{('VIRTUAL ADJUSTMENT ONLY' if args.adjust else 'Exact saved reference (outside model limits)' if show_reference else 'Projected physics start')}\nPhysics OFF | no hardware co… 와 f'1..6 select ({JOINT_NAMES[selected]}) | Q/E +/-0.5deg | ENTER save | R reset\n{status}' if args.adjust else 'TAB compare reference / physics start | close window exit' → 더합니다.
            viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                'FOLLOWER INITIAL POSE\nMode\nCoordinates\nCalibration\nControls',
                f'{"VIRTUAL ADJUSTMENT ONLY" if args.adjust else "Exact saved reference (outside model limits)" if show_reference else "Projected physics start"}\n'
                'Physics OFF | no hardware connection\n'
                + ', '.join(f'{v:.2f}' for v in np.rad2deg(q)) + '\n'
                + ('No real arm connected; virtual draft is not calibrated' if args.adjust else 'MISMATCH: cached conversion unverified' if profile.get('calibration_mismatch') else 'Physical mapping unverified') + '\n'
                + (f'1..6 select ({JOINT_NAMES[selected]}) | Q/E +/-0.5deg | ENTER save | R reset\n{status}' if args.adjust else 'TAB compare reference / physics start | close window exit'))])
            viewer.sync(state_only=True)
            # 계산 순서: 1 와 30 → 나눕니다.
            time.sleep(1/30)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

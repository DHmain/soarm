# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Recorded-state animation only: no physics stepping, actions, or hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .generate_motion import SimulatorTeacher
from .initial_pose import JOINT_NAMES


# === 처리 단위: load_episode ===
# 입력: root, episode
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/recording/replay_real.py, tests/test_real_animation.py
def load_episode(root, episode):
    # 값 준비/갱신: Path, root → root. 다음 사용: info = json.loads((root / 'meta/info.json').read_text()) 에 전달됩니다.
    root = Path(root)
    # 값 준비/갱신: json, root → info. 다음 사용: if not 0 <= episode < info['total_episodes']: 에 전달됩니다.
    # 계산 순서: root 와 'meta/info.json' → 나눕니다.
    info = json.loads((root/'meta/info.json').read_text())
    # --- 조건 분기: not 0 <= episode < info['total_episodes']를 만족할 때 아래 블록을 실행합니다. ---
    if not 0 <= episode < info['total_episodes']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        # 계산 순서: info['total_episodes'] 와 1 → 뺍니다.
        raise ValueError(f'Episode must be in [0, {info["total_episodes"]-1}]')
    # 값 준비/갱신: info → names. 다음 사용: if set(names) != set(expected): 에 전달됩니다.
    names = info['features']['observation.state']['names']
    # 값 준비/갱신: JOINT_NAMES, n → expected. 다음 사용: if set(names) != set(expected): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
    #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: n 와 '.pos' → 더합니다.
    expected = [n+'.pos' for n in JOINT_NAMES]
    # --- 조건 분기: set(names) != set(expected)를 만족할 때 아래 블록을 실행합니다. ---
    if set(names) != set(expected):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Dataset joint names do not match SO101')
    # 값 준비/갱신: episode, p, pq, root, sorted → tables. 다음 사용: if not tables: 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. sorted((root / 'data').glob('**/*.parquet'))에서 값을 꺼내 p에 대입합니다.
    #   마지막: pq.read_table(p, columns=['observation.state', 'timestamp', 'frame_index'], filters=[('episode_index', '=', episode)])를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: root 와 'data' → 나눕니다.
    tables = [pq.read_table(p,columns=['observation.state','timestamp','frame_index'],
                           filters=[('episode_index','=',episode)])
              for p in sorted((root/'data').glob('**/*.parquet'))]
    # --- 조건 분기: not tables를 만족할 때 아래 블록을 실행합니다. ---
    if not tables:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('No Parquet data files')
    # 값 준비/갱신: pa, tables → table. 다음 사용: states = np.asarray(table['observation.state'], dtype=float) 에 전달됩니다.
    table = pa.concat_tables(tables).sort_by('frame_index').to_pydict()
    # 값 준비/갱신: float, np, table → states. 다음 사용: if states.ndim != 2 or states.shape[1] != 6 or len(states) < 2: 에 전달됩니다.
    states = np.asarray(table['observation.state'],dtype=float)
    # 값 준비/갱신: float, np, table → timestamps. 다음 사용: if not np.isfinite(states).all() or not np.isfinite(timestamps).all(): 에 전달됩니다.
    timestamps = np.asarray(table['timestamp'],dtype=float)
    # --- 조건 분기: states.ndim != 2 or states.shape[1] != 6 or len(states) < 2를 만족할 때 아래 블록을 실행합니다. ---
    if states.ndim != 2 or states.shape[1] != 6 or len(states)<2:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Episode has insufficient or malformed states')
    # --- 조건 분기: not np.isfinite(states).all() or not np.isfinite(timestamps).all()를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(states).all() or not np.isfinite(timestamps).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Nonfinite recorded states/timestamps')
    # --- 조건 분기: not np.array_equal(table['frame_index'], np.arange(len(states)))를 만족할 때 아래 블록을 실행합니다. ---
    if not np.array_equal(table['frame_index'],np.arange(len(states))):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Recorded frame indices are discontinuous')
    # --- 조건 분기: not np.all(np.diff(timestamps) > 0)를 만족할 때 아래 블록을 실행합니다. ---
    if not np.all(np.diff(timestamps)>0):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Recorded timestamps must increase')
    # --- 결과 반환: (states[:, [names.index(n) for n in expected]], timestamps, info)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. expected에서 값을 꺼내 n에 대입합니다.
    #   마지막: names.index(n)를 계산하여 리스트에 순서대로 모읍니다.
    return states[:,[names.index(n) for n in expected]],timestamps,info


# === 처리 단위: convert_states ===
# 입력: states, arm_units, gripper_open_deg
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/recording/replay_real.py, tests/test_real_animation.py
def convert_states(states, arm_units='degrees', gripper_open_deg=100.):
    """Explicit provisional coordinate interpretation, without bounds clipping."""
    # 값 준비/갱신: float, np, states → states. 다음 사용: if states.ndim != 2 or states.shape[1] != 6 or (not np.isfinite(states).all()): 에 전달됩니다.
    states = np.asarray(states,dtype=float)
    # --- 조건 분기: states.ndim != 2 or states.shape[1] != 6 or (not np.isfinite(states).all())를 만족할 때 아래 블록을 실행합니다. ---
    if states.ndim!=2 or states.shape[1]!=6 or not np.isfinite(states).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Expected finite Nx6 observations')
    # 값 준비/갱신: states → converted. 다음 사용: converted[:, :5] = np.deg2rad(states[:, :5]) 에 전달됩니다.
    converted = states.copy()
    # --- 조건 분기: arm_units == 'degrees'를 만족할 때 아래 블록을 실행합니다. ---
    if arm_units == 'degrees':
        # 값 준비/갱신: np, states → converted[:, :5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        converted[:,:5] = np.deg2rad(states[:,:5])
    # --- 조건 분기: arm_units != 'radians'를 만족할 때 아래 블록을 실행합니다. ---
    elif arm_units != 'radians':
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Unknown arm unit')
    # Recorded SO follower gripper uses a 0–100 aperture; model closed=0.
    # 값 준비/갱신: gripper_open_deg, np, states → converted[:, 5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: states[:, 5] 와 100 → 나눕니다.
    # 계산 순서: states[:, 5] / 100 와 gripper_open_deg → 곱합니다 (배열이면 원소별 곱).
    converted[:,5] = np.deg2rad(states[:,5]/100*gripper_open_deg)
    # --- 결과 반환: converted를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return converted


# === 처리 단위: display_frame ===
# 입력: task, qpos, timestamp
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, tests/test_real_animation.py
def display_frame(task, qpos, timestamp):
    """Forward kinematics only. Never integrate or apply recorded actions."""
    # 값 준비/갱신: qpos → task.data.qpos[:6]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.data.qpos[:6] = qpos
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.data.qvel[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.data.qvel[:] = 0
    # 값 준비/갱신: timestamp → task.data.time. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.data.time = timestamp
    mujoco.mj_kinematics(task.model,task.data)
    mujoco.mj_comPos(task.model,task.data)
    mujoco.mj_camlight(task.model,task.data)


# === 처리 단위: diagnose ===
# 입력: task, states, qpos, timestamps
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/replay_real.py
def diagnose(task, states, qpos, timestamps):
    # 값 준비/갱신: task → (lo, hi). 다음 사용: outside = (qpos < lo) | (qpos > hi) 에 전달됩니다.
    lo,hi = task.model.actuator_ctrlrange.T
    # 값 준비/갱신: hi, lo, qpos → outside. 다음 사용: return {'frames': len(qpos), 'duration_s': float(timestamps[-1] - timestamps[0]), 'first_recorded_state': states[0].tolist(), 'first_model_qpos_rad': qpos[0]… 에 전달됩니다.
    outside = (qpos<lo)|(qpos>hi)
    # 값 준비/갱신: hi, lo, np, qpos → excess. 다음 사용: return {'frames': len(qpos), 'duration_s': float(timestamps[-1] - timestamps[0]), 'first_recorded_state': states[0].tolist(), 'first_model_qpos_rad': qpos[0]… 에 전달됩니다.
    # 계산 순서: qpos 와 hi → 뺍니다.
    # 계산 순서: lo 와 qpos → 뺍니다.
    excess = np.maximum(np.maximum(lo-qpos,qpos-hi),0.)
    # --- 결과 반환: {'frames': len(qpos), 'duration_s': float(timestamps[-1] - timestamps[0]), 'first_recorded_state': states[0].tolist(), 'first_model_qpos_rad': qpos[0].tolist(), 'out_of_limit_fr…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 계산 순서: timestamps[-1] 와 timestamps[0] → 뺍니다.
    return {'frames':len(qpos),'duration_s':float(timestamps[-1]-timestamps[0]),
            'first_recorded_state':states[0].tolist(),'first_model_qpos_rad':qpos[0].tolist(),
            'out_of_limit_frames':int(np.any(outside,axis=1).sum()),
            'out_of_limit_by_joint':dict(zip(JOINT_NAMES,outside.sum(0).astype(int).tolist())),
            'maximum_limit_excess_deg':dict(zip(JOINT_NAMES,np.rad2deg(excess.max(0)).tolist())),
            'source_states_sha256':hashlib.sha256(states.tobytes()).hexdigest(),
            'values_clipped':False,'physics_steps':0,'actions_applied':False}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--dataset', type=Path, default=Path('so101_task001_20261104_111247')) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('so101_task001_20261104_111247'))
    parser.add_argument('--episode',type=int,default=0)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--camera',choices=['free','front','wrist'],default='free')
    parser.add_argument('--arm-units',choices=['degrees','radians'],default='degrees')
    parser.add_argument('--gripper-open-deg',type=float,default=100.)
    parser.add_argument('--loop',action='store_true')
    parser.add_argument('--check',action='store_true',help='Verify all animation frames without opening a window')
    parser.add_argument('--report',type=Path)
    # 값 준비/갱신: parser → args. 다음 사용: if not np.isfinite(args.speed) or args.speed <= 0 or (not 0 < args.gripper_open_deg <= 180): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: not np.isfinite(args.speed) or args.speed <= 0 or (not 0 < args.gripper_open_deg <= 180)를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(args.speed) or args.speed<=0 or not 0<args.gripper_open_deg<=180:
        parser.error('Require positive finite speed and gripper-open-deg in (0,180]')
    # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: task.model.geom(name).rgba[3] = 0.0 에 전달됩니다.
    task = SimulatorTeacher(start_pose='zero')
    # --- 반복 처리: ['cube', 'pick_riser', 'place_riser', 'box_left', 'box_right', 'box_back', 'box_front']에서 항목을 하나씩 받아 name에 넣습니다. ---
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.model.geom(name).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.model.geom(name).rgba[3] = 0.
    # 값 준비/갱신: args, load_episode → (states, timestamps, info). 다음 사용: qpos = convert_states(states, args.arm_units, args.gripper_open_deg) 에 전달됩니다.
    states,timestamps,info = load_episode(args.dataset,args.episode)
    # 값 준비/갱신: args, convert_states, states → qpos. 다음 사용: report = {'created_at': datetime.now().isoformat(), 'dataset': str(args.dataset.resolve()), 'episode': args.episode, 'mode': 'recorded_state_animation_NOT_ph… 에 전달됩니다.
    qpos = convert_states(states,args.arm_units,args.gripper_open_deg)
    # 값 준비/갱신: args, datetime, diagnose, qpos, states, str, task, timestamps → report. 다음 사용: report['all_frames_display_checked'] = True 에 전달됩니다.
    report = {'created_at':datetime.now().isoformat(),'dataset':str(args.dataset.resolve()),
              'episode':args.episode,'mode':'recorded_state_animation_NOT_physics_replay',
              'source_feature':'observation.state, not action',
              'arm_units_interpretation':args.arm_units,'gripper_open_model_deg':args.gripper_open_deg,
              'physical_coordinate_mapping_verified':False,'objects_hidden':True,
              'task_motion_guards':'Not a controller: recorded poses may violate limits/collide; no physics integration or trainable export',
              'diagnostics':diagnose(task,states,qpos,timestamps)}
    # --- 조건 분기: args.check를 만족할 때 아래 블록을 실행합니다. ---
    if args.check:
        # --- 반복 처리: zip(qpos, timestamps)에서 항목을 하나씩 받아 (pose, timestamp)에 넣습니다. ---
        for pose,timestamp in zip(qpos,timestamps):
            display_frame(task,pose,float(timestamp))
            # --- 조건 분기: not np.array_equal(task.data.qpos[:6], pose) or not np.isfinite(task.data.site_xpos).all()를 만족할 때 아래 블록을 실행합니다. ---
            if not np.array_equal(task.data.qpos[:6],pose) or not np.isfinite(task.data.site_xpos).all():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise RuntimeError('Forward-kinematic display mismatch')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['all_frames_display_checked']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['all_frames_display_checked'] = True
    else:
        import mujoco.viewer
        # 값 준비/갱신: SimpleQueue → events. 다음 사용: with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer: 에 전달됩니다.
        events = SimpleQueue()
        # 값 준비/갱신: args → current_episode. 다음 사용: visited = {current_episode} 에 전달됩니다.
        current_episode = args.episode
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → frame. 다음 사용: frame = int(np.clip(frame + (1 if key == 262 else -1), 0, len(qpos) - 1)) 에 전달됩니다.
        frame = 0;playing = False;speed = args.speed;loop = args.loop
        # 값 준비/갱신: current_episode → visited. 다음 사용: visited.add(current_episode) 에 전달됩니다.
        visited = {current_episode}
        # 값 준비/갱신: time → anchor_wall. 다음 사용: target = anchor_time + (now - anchor_wall) * speed 에 전달됩니다.
        anchor_wall = time.monotonic();anchor_time = float(timestamps[0])
        # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with mujoco.viewer.launch_passive(task.model,task.data,key_callback=events.put) as viewer:
            # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with viewer.lock():
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.lookat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.lookat[:] = [.17,0,.15];viewer.cam.distance=.72
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.azimuth. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.azimuth=135;viewer.cam.elevation=-25
                # --- 조건 분기: args.camera != 'free'를 만족할 때 아래 블록을 실행합니다. ---
                if args.camera!='free':
                    # 값 준비/갱신: mujoco → viewer.cam.type. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED
                    # 값 준비/갱신: args, task → viewer.cam.fixedcamid. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    viewer.cam.fixedcamid=task.model.camera(args.camera).id
            print('Recorded-state animation ready; physics OFF. SPACE play/pause; '
                  'LEFT/RIGHT step; HOME restart; N/P episode; UP/DOWN speed; L loop.',flush=True)
            # --- 반복 조건: viewer.is_running()가 참인 동안 실행합니다. ---
            while viewer.is_running():
                # 값 준비/갱신: time → now. 다음 사용: anchor_wall = now 에 전달됩니다.
                now = time.monotonic()
                # --- 반복 조건: True가 참인 동안 실행합니다. ---
                while True:
                    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                    try:key = events.get_nowait()
                    except Empty:break
                    # --- 조건 분기: key == 32를 만족할 때 아래 블록을 실행합니다. ---
                    if key==32:playing=not playing
                    # --- 조건 분기: key in (263, 262)를 만족할 때 아래 블록을 실행합니다. ---
                    elif key in (263,262):frame=int(np.clip(frame+(1 if key==262 else -1),0,len(qpos)-1));playing=False
                    # --- 조건 분기: key in (268, 82)를 만족할 때 아래 블록을 실행합니다. ---
                    elif key in (268,82):frame=0;playing=False
                    # --- 조건 분기: key in (265, 264)를 만족할 때 아래 블록을 실행합니다. ---
                    elif key in (265,264):speed=float(np.clip(speed*(2 if key==265 else .5),.125,8))
                    # --- 조건 분기: key == 76를 만족할 때 아래 블록을 실행합니다. ---
                    elif key==76:loop=not loop
                    # --- 조건 분기: key in (78, 80)를 만족할 때 아래 블록을 실행합니다. ---
                    elif key in (78,80):
                        # 값 준비/갱신: current_episode, key → next_episode. 다음 사용: if 0 <= next_episode < info['total_episodes']: 에 전달됩니다.
                        # 계산 순서: current_episode 와 1 if key == 78 else -1 → 더합니다.
                        next_episode=current_episode+(1 if key==78 else -1)
                        # --- 조건 분기: 0 <= next_episode < info['total_episodes']를 만족할 때 아래 블록을 실행합니다. ---
                        if 0<=next_episode<info['total_episodes']:
                            # 값 준비/갱신: args, load_episode, next_episode → (states, timestamps, info). 다음 사용: qpos = convert_states(states, args.arm_units, args.gripper_open_deg) 에 전달됩니다.
                            states,timestamps,info=load_episode(args.dataset,next_episode)
                            # 값 준비/갱신: args, convert_states, states → qpos. 다음 사용: frame = len(qpos) - 1 에 전달됩니다.
                            qpos=convert_states(states,args.arm_units,args.gripper_open_deg)
                            # 값 준비/갱신: next_episode → current_episode. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'RECORDED STATE ANIMATION\nEpisode / frame\nPlayback\nModel limits\nContro… 에 전달됩니다.
                            current_episode=next_episode;visited.add(current_episode);frame=0;playing=False
                    # 값 준비/갱신: now → anchor_wall. 다음 사용: target = anchor_time + (now - anchor_wall) * speed 에 전달됩니다.
                    anchor_wall=now;anchor_time=float(timestamps[frame])
                # --- 조건 분기: playing를 만족할 때 아래 블록을 실행합니다. ---
                if playing:
                    # 값 준비/갱신: anchor_time, anchor_wall, now, speed → target. 다음 사용: if target > timestamps[-1] + 1 / info['fps']: 에 전달됩니다.
                    # 계산 순서: now 와 anchor_wall → 뺍니다.
                    # 계산 순서: now - anchor_wall 와 speed → 곱합니다 (배열이면 원소별 곱).
                    # 계산 순서: anchor_time 와 (now - anchor_wall) * speed → 더합니다.
                    target=anchor_time+(now-anchor_wall)*speed
                    # --- 조건 분기: target > timestamps[-1] + 1 / info['fps']를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: 1 와 info['fps'] → 나눕니다.
                    # 계산 순서: timestamps[-1] 와 1 / info['fps'] → 더합니다.
                    if target>timestamps[-1]+1/info['fps']:
                        # --- 조건 분기: loop를 만족할 때 아래 블록을 실행합니다. ---
                        if loop:frame=0;anchor_wall=now;anchor_time=float(timestamps[0])
                        else:frame=len(qpos)-1;playing=False
                    else:frame=int(np.clip(np.searchsorted(timestamps,target,side='right')-1,0,len(qpos)-1))
                display_frame(task,qpos[frame],float(timestamps[frame]))
                # 값 준비/갱신: bool, frame, np, qpos, task → outside. 다음 사용: viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, 'RECORDED STATE ANIMATION\nEpisode / frame\nPlayback\nModel limits\nContro… 에 전달됩니다.
                outside=bool(np.any(qpos[frame]<task.model.actuator_ctrlrange[:,0]) or np.any(qpos[frame]>task.model.actuator_ctrlrange[:,1]))
                # 계산 순서: frame 와 1 → 더합니다.
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'RECORDED STATE ANIMATION\nEpisode / frame\nPlayback\nModel limits\nControls',
                    f'Physics OFF | no motor commands\n{current_episode} / {frame+1} of {len(qpos)}\n'
                    f'{"PLAY" if playing else "PAUSED"} {speed:g}x | loop {loop}\n'
                    f'{"OUTSIDE (raw pose shown)" if outside else "in range; collisions not validated"}\n'
                    'SPACE play | arrows step/speed | N/P episode | HOME restart')])
                viewer.sync(state_only=True)
                # 계산 순서: 1 와 60 → 나눕니다.
                time.sleep(1/60)
        # 값 준비/갱신: sorted, visited → report['episodes_viewed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['episodes_viewed']=sorted(visited)
        # 값 준비/갱신: current_episode → report['last_episode']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['last_episode']=current_episode;report['last_frame']=frame
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['viewer_closed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['viewer_closed']=True
    # 값 준비/갱신: Path, args, datetime → output. 다음 사용: output.parent.mkdir(parents=True, exist_ok=True) 에 전달됩니다.
    # 계산 순서: Path('artifacts/control') 와 f'real_animation_{datetime.now():%Y%m%d_%H%M%S}_ep{args.episode:03d}.json' → 나눕니다.
    output=args.report or Path('artifacts/control')/f'real_animation_{datetime.now():%Y%m%d_%H%M%S}_ep{args.episode:03d}.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Report: {output.resolve()}',flush=True)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':
    main()

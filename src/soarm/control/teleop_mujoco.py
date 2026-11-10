# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Leader command -> follower control -> measured follower joints -> MuJoCo display."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from .replay_hardware import JointMapping, ModelGuard, MotionRejected
from .display_alignment import DisplayAlignment, capture_alignment, calibration_digest
from .pose_pairs import PosePairs
from .fit_display_mapping import DisplayCandidate
from .floor_probe import FloorProbe
from ..recording.initial_pose import JOINT_NAMES
from ..recording.replay_real import convert_states, display_frame
from ..recording.generate_motion import SimulatorTeacher
from ..pick_place import ROOT


# 값 준비/갱신: JOINT_NAMES, n → KEYS. 다음 사용: q = np.array([values[k] for k in KEYS], float) 에 전달됩니다.
# 축약 반복 풀어 읽기:
#   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
#   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
# 계산 순서: n 와 '.pos' → 더합니다.
KEYS = [n+'.pos' for n in JOINT_NAMES]


# === 처리 단위: vector ===
# 입력: values
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_teleop_mujoco.py
def vector(values):
    # 값 준비/갱신: KEYS, float, k, np, values → q. 다음 사용: if not np.isfinite(q).all(): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. KEYS에서 값을 꺼내 k에 대입합니다.
    #   마지막: values[k]를 계산하여 리스트에 순서대로 모읍니다.
    q = np.array([values[k] for k in KEYS], float)
    # --- 조건 분기: not np.isfinite(q).all()를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(q).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Nonfinite joint feedback')
    # --- 결과 반환: q를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return q


# === 처리 단위: relative_target ===
# 입력: leader, leader_anchor, follower_anchor, dt
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_teleop_mujoco.py
def relative_target(leader, leader_anchor, follower_anchor, dt):
    """Calibrated degrees on arms, normalized aperture on gripper; no jumps/clipping."""
    # 값 준비/갱신: leader, leader_anchor, np → delta. 다음 사용: if np.max(np.abs(delta[:5])) > np.rad2deg(0.5) * dt: 에 전달됩니다.
    # 계산 순서: np.asarray(leader) 와 np.asarray(leader_anchor) → 뺍니다.
    delta = np.asarray(leader)-np.asarray(leader_anchor)
    # --- 조건 분기: np.max(np.abs(delta[:5])) > np.rad2deg(0.5) * dt를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: np.rad2deg(0.5) 와 dt → 곱합니다 (배열이면 원소별 곱).
    if np.max(np.abs(delta[:5])) > np.rad2deg(.5)*dt:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Leader movement exceeds 0.5 rad/s; pause and re-arm')
    # --- 조건 분기: abs(delta[5]) > 100 * dt를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: 100 와 dt → 곱합니다 (배열이면 원소별 곱).
    if abs(delta[5]) > 100*dt:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Leader gripper movement exceeds 100 units/s')
    # 값 준비/갱신: delta, follower_anchor, np → goal. 다음 사용: if not 0 <= goal[5] <= 100: 에 전달됩니다.
    # 계산 순서: np.asarray(follower_anchor) 와 delta → 더합니다.
    goal = np.asarray(follower_anchor)+delta
    # --- 조건 분기: not 0 <= goal[5] <= 100를 만족할 때 아래 블록을 실행합니다. ---
    if not 0 <= goal[5] <= 100:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Relative gripper target outside 0..100; pause and re-arm')
    # --- 결과 반환: goal를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return goal


# === 처리 단위: preflight ===
# 입력: args
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, tests/test_display_alignment.py, tests/test_fit_display_mapping.py, tests/test_floor_probe.py, tests/test_pose_pairs.py, tests/test_teleop_pipeline.py
def preflight(args):
    """Check files and mapping without importing drivers or opening serial ports."""
    # 값 준비/갱신: args, getattr → follower_only. 다음 사용: if args.execute or not follower_only or (not candidate_path) or pose_pairs or (not getattr(args, 'bare_fingers', False)): 에 전달됩니다.
    follower_only = getattr(args, 'follower_only', False)
    # 값 준비/갱신: args, getattr → display_alignment. 다음 사용: if args.execute or not follower_only or args.mapping or display_alignment or align_initial or getattr(args, 'inspect_calibration', False): 에 전달됩니다.
    display_alignment = getattr(args, 'display_alignment', None)
    # 값 준비/갱신: args, getattr → align_initial. 다음 사용: if args.execute or not follower_only or args.mapping or display_alignment or align_initial or getattr(args, 'inspect_calibration', False): 에 전달됩니다.
    align_initial = getattr(args, 'align_initial', None)
    # 값 준비/갱신: args, getattr → pose_pairs. 다음 사용: if getattr(args, 'independent_validation', False) and (not pose_pairs or not candidate_path or args.execute): 에 전달됩니다.
    pose_pairs = getattr(args, 'pose_pairs', None)
    # 값 준비/갱신: args, getattr → candidate_path. 다음 사용: if getattr(args, 'independent_validation', False) and (not pose_pairs or not candidate_path or args.execute): 에 전달됩니다.
    candidate_path = getattr(args, 'display_candidate', None)
    # 값 준비/갱신: args, getattr → floor_path. 다음 사용: if floor_path: 에 전달됩니다.
    floor_path = getattr(args, 'floor_samples', None)
    # --- 조건 분기: getattr(args, 'independent_validation', False) and (not pose_pairs or not candidate_path or args.execute)를 만족할 때 아래 블록을 실행합니다. ---
    if getattr(args,'independent_validation',False) and (not pose_pairs or not candidate_path or args.execute):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('--independent-validation requires display-candidate pose-pairs observation')
    # --- 조건 분기: floor_path를 만족할 때 아래 블록을 실행합니다. ---
    if floor_path:
        # --- 조건 분기: args.execute or not follower_only or (not candidate_path) or pose_pairs or (not getattr(args, 'bare_fingers', False))를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute or not follower_only or not candidate_path or pose_pairs or not getattr(args,'bare_fingers',False):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('--floor-samples requires follower-only bare-fingers display-candidate without pose-pairs or control')
        # --- 조건 분기: floor_path.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if floor_path.exists():raise ValueError('Floor sample output exists; choose a new path')
    # --- 조건 분기: getattr(args, 'bare_fingers', False) and (args.execute or not follower_only)를 만족할 때 아래 블록을 실행합니다. ---
    if getattr(args, 'bare_fingers', False) and (args.execute or not follower_only):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('--bare-fingers is follower-only read-only visualization')
    # --- 조건 분기: candidate_path를 만족할 때 아래 블록을 실행합니다. ---
    if candidate_path:
        # --- 조건 분기: args.execute or not follower_only or args.mapping or display_alignment or align_initial or getattr(args, 'inspect_calibration', False)를 만족할 때 아래 블록을 실행합니다. ---
        if (args.execute or not follower_only or args.mapping or display_alignment or align_initial
                or getattr(args, 'inspect_calibration', False)):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('--display-candidate requires follower-only observation without other mappings')
        DisplayCandidate(json.loads(candidate_path.read_text()))
    # --- 조건 분기: pose_pairs를 만족할 때 아래 블록을 실행합니다. ---
    if pose_pairs:
        # --- 조건 분기: args.execute or not follower_only or (not (display_alignment or align_initial or candidate_path)) or getattr(args, 'inspect_calibration', False)를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute or not follower_only or not (display_alignment or align_initial or candidate_path) or getattr(args, 'inspect_calibration', False):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('--pose-pairs requires --follower-only and --display-alignment or --align-initial with matching calibration; no --execute/--inspect-calibration')
        # --- 조건 분기: pose_pairs.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if pose_pairs.exists():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Pose-pair output already exists; select a new path')
    # --- 조건 분기: display_alignment or align_initial를 만족할 때 아래 블록을 실행합니다. ---
    if display_alignment or align_initial:
        # --- 조건 분기: args.execute or args.mapping를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute or args.mapping:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Initial display alignment cannot be used with --execute or --mapping')
        # --- 조건 분기: display_alignment and align_initial를 만족할 때 아래 블록을 실행합니다. ---
        if display_alignment and align_initial:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Choose --align-initial to capture OR --display-alignment to reuse')
        # --- 반복 처리: [display_alignment, align_initial]에서 항목을 하나씩 받아 path에 넣습니다. ---
        for path in [display_alignment, align_initial]:
            # --- 조건 분기: path and (not path.is_file())를 만족할 때 아래 블록을 실행합니다. ---
            if path and not path.is_file():
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError(f'Alignment/profile file does not exist: {path}')
    # --- 조건 분기: getattr(args, 'inspect_calibration', False) and args.execute를 만족할 때 아래 블록을 실행합니다. ---
    if getattr(args, 'inspect_calibration', False) and args.execute:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('--inspect-calibration is read-only diagnostics; remove --execute')
    # --- 조건 분기: follower_only and args.execute를 만족할 때 아래 블록을 실행합니다. ---
    if follower_only and args.execute:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('--follower-only is observation only; remove --execute')
    # --- 조건 분기: not follower_only and args.leader_port == args.follower_port를 만족할 때 아래 블록을 실행합니다. ---
    if not follower_only and args.leader_port == args.follower_port:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Leader and follower require separate ports')
    # --- 반복 처리: [args.leader_id, args.follower_id]에서 항목을 하나씩 받아 robot_id에 넣습니다. ---
    for robot_id in [args.leader_id, args.follower_id]:
        # --- 조건 분기: not robot_id or Path(robot_id).name != robot_id or robot_id in {'.', '..'}를 만족할 때 아래 블록을 실행합니다. ---
        if not robot_id or Path(robot_id).name != robot_id or robot_id in {'.', '..'}:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Robot IDs must be calibration names, not paths')
    # --- 조건 분기: args.mapping and (not args.mapping.is_file())를 만족할 때 아래 블록을 실행합니다. ---
    if args.mapping and not args.mapping.is_file():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError(f'Measured mapping file does not exist: {args.mapping}. '
                         'See docs/leader_follower_mujoco.md; the unverified template cannot enable control.')
    # 값 준비/갱신: JointMapping, args, json → mapping. 다음 사용: if mapping is None: 에 전달됩니다.
    mapping = JointMapping(json.loads(args.mapping.read_text())) if args.mapping else None
    # 값 준비/갱신: Path → cache. 다음 사용: leader_cal = cache / 'teleoperators/so_leader' / f'{args.leader_id}.json' 에 전달됩니다.
    # 계산 순서: Path.home() 와 '.cache/huggingface/lerobot/calibration' → 나눕니다.
    cache = Path.home()/'.cache/huggingface/lerobot/calibration'
    # 값 준비/갱신: args, cache → leader_cal. 다음 사용: for p in [follower_cal] if follower_only else [leader_cal, follower_cal]: 에 전달됩니다.
    # 계산 순서: cache 와 'teleoperators/so_leader' → 나눕니다.
    # 계산 순서: cache / 'teleoperators/so_leader' 와 f'{args.leader_id}.json' → 나눕니다.
    leader_cal = cache/'teleoperators/so_leader'/f'{args.leader_id}.json'
    # 값 준비/갱신: args, cache → follower_cal. 다음 사용: for p in [follower_cal] if follower_only else [leader_cal, follower_cal]: 에 전달됩니다.
    # 계산 순서: cache 와 'robots/so_follower' → 나눕니다.
    # 계산 순서: cache / 'robots/so_follower' 와 f'{args.follower_id}.json' → 나눕니다.
    follower_cal = cache/'robots/so_follower'/f'{args.follower_id}.json'
    # --- 반복 처리: [follower_cal] if follower_only else [leader_cal, follower_cal]에서 항목을 하나씩 받아 p에 넣습니다. ---
    for p in ([follower_cal] if follower_only else [leader_cal, follower_cal]):
        # --- 조건 분기: not p.is_file()를 만족할 때 아래 블록을 실행합니다. ---
        if not p.is_file():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'Existing calibration required: {p}')
    # --- 조건 분기: args.execute를 만족할 때 아래 블록을 실행합니다. ---
    if args.execute:
        # --- 조건 분기: mapping is None를 만족할 때 아래 블록을 실행합니다. ---
        if mapping is None:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('--execute requires --mapping with measured verified mapping')
        mapping.require_verified(follower_cal, args.follower_id)
    # --- 결과 반환: (mapping, leader_cal, follower_cal)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return mapping, leader_cal, follower_cal


# === 처리 단위: run ===
# 입력: args, report
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_training_environment.py, scripts/install_yolo_runtime.py, scripts/preflight_pick_place.py, scripts/preview_scene.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_teleop_pipeline.py, tests/test_vision_recording.py
def run(args, report):
    # 값 준비/갱신: args, preflight → (mapping, leader_cal, follower_cal). 다음 사용: report['coordinate_interpretation'] = 'configured_mapping' if mapping else 'approximate_degrees_gripper_100deg' 에 전달됩니다.
    mapping, leader_cal, follower_cal = preflight(args)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['preflight_passed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['preflight_passed'] = True
    # 값 준비/갱신: args, bool → report['mapping_verified']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['mapping_verified'] = bool(args.execute)
    # 값 준비/갱신: mapping → report['coordinate_interpretation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['coordinate_interpretation'] = 'configured_mapping' if mapping else 'approximate_degrees_gripper_100deg'
    # --- 조건 분기: args.check를 만족할 때 아래 블록을 실행합니다. ---
    if args.check:
        # --- 결과 반환: 반환값 없이 현재 함수를 끝냅니다. ---
        return
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    import mujoco.viewer
    # 값 준비/갱신: SO101Leader, SO101LeaderConfig, args, getattr, leader_cal → leader. 다음 사용: for device in [d for d in [leader, follower] if d is not None]: 에 전달됩니다.
    leader = None if getattr(args, 'follower_only', False) else SO101Leader(
        SO101LeaderConfig(port=args.leader_port, id=args.leader_id,
        calibration_dir=leader_cal.parent, use_degrees=True))
    # 값 준비/갱신: SO101Follower, SO101FollowerConfig, args, follower_cal → follower. 다음 사용: for device in [d for d in [leader, follower] if d is not None]: 에 전달됩니다.
    follower = SO101Follower(SO101FollowerConfig(port=args.follower_port, id=args.follower_id,
        calibration_dir=follower_cal.parent, use_degrees=True, cameras={},
        disable_torque_on_disconnect=False, max_relative_target=None))
    # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: task.model.geom(name).rgba[3] = 0 에 전달됩니다.
    task = SimulatorTeacher(start_pose='zero')
    # --- 조건 분기: getattr(args, 'bare_fingers', False)를 만족할 때 아래 블록을 실행합니다. ---
    if getattr(args, 'bare_fingers', False):
        # Local visualization instance only; physics is OFF in observation mode.
        # Keep geometry/mass/contact parameters unchanged for reproducibility.
        # --- 반복 처리: ['fixed_pad', 'moving_pad']에서 항목을 하나씩 받아 name에 넣습니다. ---
        for name in ['fixed_pad','moving_pad']:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.model.geom(name).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.model.geom(name).rgba[3] = 0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['finger_visualization']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['finger_visualization'] = 'bare_fingers_added_pads_hidden_physics_off'
    # --- 반복 처리: ['cube', 'pick_riser', 'place_riser', 'box_left', 'box_right', 'box_back', 'box_front']에서 항목을 하나씩 받아 n에 넣습니다. ---
    for n in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.model.geom(n).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.model.geom(n).rgba[3] = 0
    # 값 준비/갱신: ModelGuard, args → actual_guard. 다음 사용: actual_guard.check(sim, 'teleop') 에 전달됩니다.
    actual_guard = ModelGuard() if args.execute else None
    # 값 준비/갱신: ModelGuard, args → command_guard. 다음 사용: command_guard.check(sim, 'teleop') 에 전달됩니다.
    command_guard = ModelGuard() if args.execute else None
    # 값 준비/갱신: SimpleQueue → events. 다음 사용: with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer: 에 전달됩니다.
    events = SimpleQueue()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → active. 다음 사용: if active and dt > 0.15: 에 전달됩니다.
    active = False
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → calibration_mismatch. 다음 사용: report['calibration_mismatch'] = calibration_mismatch 에 전달됩니다.
    calibration_mismatch = False
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # Avoid connect()/configure(): these can calibrate, change PID and torque.
        # --- 반복 처리: [d for d in [leader, follower] if d is not None]에서 항목을 하나씩 받아 device에 넣습니다. ---
        # 축약 반복 풀어 읽기:
        #   1. [leader, follower]에서 값을 꺼내 d에 대입합니다.
        #      d is not None가 참인 항목만 남깁니다.
        #   마지막: d를 계산하여 리스트에 순서대로 모읍니다.
        for device in [d for d in [leader, follower] if d is not None]:
            device.bus.connect()
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['hardware_was_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['hardware_was_connected'] = True
            # 값 준비/갱신: device → matches. 다음 사용: if not matches: 에 전달됩니다.
            matches = device.is_calibrated
            # --- 조건 분기: not matches를 만족할 때 아래 블록을 실행합니다. ---
            if not matches:
                # --- 조건 분기: not getattr(args, 'inspect_calibration', False)를 만족할 때 아래 블록을 실행합니다. ---
                if not getattr(args, 'inspect_calibration', False):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError(f'Cached calibration does not match {device}')
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → calibration_mismatch. 다음 사용: report['calibration_mismatch'] = calibration_mismatch 에 전달됩니다.
                calibration_mismatch = True
                # 값 준비/갱신: asdict, c, device, n → report.setdefault('calibration_diagnostics', {})[str(device)]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                # 축약 반복 풀어 읽기:
                #   1. device.bus.calibration.items()에서 값을 꺼내 (n, c)에 대입합니다.
                #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
                # 축약 반복 풀어 읽기:
                #   1. device.bus.read_calibration().items()에서 값을 꺼내 (n, c)에 대입합니다.
                #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
                report.setdefault('calibration_diagnostics', {})[str(device)] = {
                    'matches_cache': False,
                    'cached': {n: asdict(c) for n, c in device.bus.calibration.items()},
                    'motor_readback': {n: asdict(c) for n, c in device.bus.read_calibration().items()}}
                print(f'CALIBRATION MISMATCH: {device}; read-only cached coordinate preview, not verified joint angles.', flush=True)
        # 값 준비/갱신: calibration_mismatch → report['calibration_mismatch']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['calibration_mismatch'] = calibration_mismatch
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['hardware_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['hardware_connected'] = True
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → alignment. 다음 사용: args.save_alignment.write_text(json.dumps(alignment.data, indent=2) + '\n') 에 전달됩니다.
        alignment = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → display_candidate. 다음 사용: display_candidate.check_context(follower_cal, calibration_digest(motor_calibration)) 에 전달됩니다.
        display_candidate = None
        # --- 조건 분기: getattr(args, 'display_candidate', None)를 만족할 때 아래 블록을 실행합니다. ---
        if getattr(args, 'display_candidate', None):
            # 값 준비/갱신: DisplayCandidate, args, json → display_candidate. 다음 사용: display_candidate.check_context(follower_cal, calibration_digest(motor_calibration)) 에 전달됩니다.
            display_candidate = DisplayCandidate(json.loads(args.display_candidate.read_text()))
            # 값 준비/갱신: asdict, c, follower, n → motor_calibration. 다음 사용: display_candidate.check_context(follower_cal, calibration_digest(motor_calibration)) 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. follower.bus.read_calibration().items()에서 값을 꺼내 (n, c)에 대입합니다.
            #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
            motor_calibration = {n: asdict(c) for n,c in follower.bus.read_calibration().items()}
            display_candidate.check_context(follower_cal, calibration_digest(motor_calibration))
            # 값 준비/갱신: args, str → report['display_candidate']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['display_candidate'] = str(args.display_candidate)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['coordinate_interpretation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['coordinate_interpretation'] = 'display_only_affine_candidate_unverified'
            # 값 준비/갱신: follower → report['initial_torque_state']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['initial_torque_state'] = follower.bus.sync_read('Torque_Enable', normalize=False)
            # --- 조건 분기: any((int(v) != 0 for v in report['initial_torque_state'].values()))를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. report['initial_torque_state'].values()에서 값을 꺼내 v에 대입합니다.
            #   마지막: int(v) != 0를 요청될 때 하나씩 생성합니다.
            if any(int(v) != 0 for v in report['initial_torque_state'].values()):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Manual display validation requires torque already OFF')
        # --- 조건 분기: getattr(args, 'align_initial', None) or getattr(args, 'display_alignment', None)를 만족할 때 아래 블록을 실행합니다. ---
        if getattr(args, 'align_initial', None) or getattr(args, 'display_alignment', None):
            # 값 준비/갱신: asdict, c, follower, n → motor_calibration. 다음 사용: alignment = capture_alignment(samples, args.align_initial, follower_cal, args.follower_id, args.follower_port, motor_calibration) 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. follower.bus.read_calibration().items()에서 값을 꺼내 (n, c)에 대입합니다.
            #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
            motor_calibration = {n: asdict(c) for n, c in follower.bus.read_calibration().items()}
            # --- 조건 분기: getattr(args, 'align_initial', None)를 만족할 때 아래 블록을 실행합니다. ---
            if getattr(args, 'align_initial', None):
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → samples. 다음 사용: samples.append(vector(follower.get_observation())) 에 전달됩니다.
                samples = []
                # --- 반복 처리: range(10)에서 항목을 하나씩 받아 _에 넣습니다. ---
                for _ in range(10):
                    samples.append(vector(follower.get_observation()))
                    time.sleep(.05)
                # 값 준비/갱신: args, capture_alignment, follower_cal, motor_calibration, samples → alignment. 다음 사용: args.save_alignment.write_text(json.dumps(alignment.data, indent=2) + '\n') 에 전달됩니다.
                alignment = capture_alignment(samples, args.align_initial, follower_cal,
                    args.follower_id, args.follower_port, motor_calibration)
                args.save_alignment.parent.mkdir(parents=True, exist_ok=True)
                # --- 조건 분기: args.save_alignment.exists()를 만족할 때 아래 블록을 실행합니다. ---
                if args.save_alignment.exists():
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError(f'Alignment already exists; choose a new --save-alignment path: {args.save_alignment}')
                # 계산 순서: json.dumps(alignment.data, indent=2) 와 '\n' → 더합니다.
                args.save_alignment.write_text(json.dumps(alignment.data,indent=2)+'\n')
                # 값 준비/갱신: args, str → report['captured_display_alignment']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['captured_display_alignment'] = str(args.save_alignment)
                print(f'Initial-pose display alignment saved: {args.save_alignment}',flush=True)
            else:
                # 값 준비/갱신: DisplayAlignment, args, json → alignment. 다음 사용: alignment.check_context(args.follower_id, follower_cal, calibration_digest(motor_calibration)) 에 전달됩니다.
                alignment = DisplayAlignment(json.loads(args.display_alignment.read_text()))
                alignment.check_context(args.follower_id, follower_cal, calibration_digest(motor_calibration))
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['coordinate_interpretation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['coordinate_interpretation'] = 'single_initial_pose_display_alignment_unverified'
            # 값 준비/갱신: alignment → report['display_alignment']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['display_alignment'] = alignment.data
        # --- 조건 분기: args.execute를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute:
            # 값 준비/갱신: follower → modes. 다음 사용: if any((int(v) != 0 for v in modes.values())): 에 전달됩니다.
            modes = follower.bus.sync_read('Operating_Mode', normalize=False)
            # --- 조건 분기: any((int(v) != 0 for v in modes.values()))를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. modes.values()에서 값을 꺼내 v에 대입합니다.
            #   마지막: int(v) != 0를 요청될 때 하나씩 생성합니다.
            if any(int(v) != 0 for v in modes.values()):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Follower must already be configured in position mode')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → pairs. 다음 사용: pairs.document['metadata']['finger_visualization'] = 'bare_fingers_added_pads_hidden' if getattr(args, 'bare_fingers', False) else 'teacher_added_pads' 에 전달됩니다.
        pairs = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → floor_probe. 다음 사용: if floor_probe is not None and key == 67: 에 전달됩니다.
        floor_probe = None
        # --- 조건 분기: getattr(args, 'floor_samples', None)를 만족할 때 아래 블록을 실행합니다. ---
        if getattr(args,'floor_samples',None):
            # 값 준비/갱신: FloorProbe, args, display_candidate, str → floor_probe. 다음 사용: if floor_probe is not None and key == 67: 에 전달됩니다.
            floor_probe=FloorProbe(args.floor_samples,{
                'candidate':str(args.display_candidate),
                'calibration_sha256':display_candidate.data['calibration_sha256'],
                'motor_readback_sha256':display_candidate.data['motor_readback_sha256'],
                'frame':'robot_base','expected_tabletop_z_m':-.01})
            # 값 준비/갱신: args, str → report['floor_sample_file']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['floor_sample_file']=str(args.floor_samples)
        # 값 준비/갱신: deque → history. 다음 사용: history.append(fq.copy()) 에 전달됩니다.
        history = deque(maxlen=10)
        # --- 조건 분기: getattr(args, 'pose_pairs', None)를 만족할 때 아래 블록을 실행합니다. ---
        if getattr(args, 'pose_pairs', None):
            # --- 조건 분기: any((int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()))를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. follower.bus.sync_read('Torque_Enable', normalize=False).values()에서 값을 꺼내 v에 대입합니다.
            #   마지막: int(v) != 0를 요청될 때 하나씩 생성합니다.
            if any(int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Pose measurement requires follower torque already OFF; no torque changes are made by this tool')
            # 값 준비/갱신: PosePairs, alignment, args, display_candidate, getattr, j, str → pairs. 다음 사용: pairs.document['metadata']['finger_visualization'] = 'bare_fingers_added_pads_hidden' if getattr(args, 'bare_fingers', False) else 'teacher_added_pads' 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. display_candidate.data['joints']에서 값을 꺼내 j에 대입합니다.
            #   마지막: j['observed_real_range']를 계산하여 리스트에 순서대로 모읍니다.
            pairs = PosePairs(args.pose_pairs, {'robot_id':args.follower_id,
                'cached_calibration_sha256':display_candidate.data['calibration_sha256'] if display_candidate else alignment.data['cached_calibration_sha256'],
                'motor_readback_sha256':display_candidate.data['motor_readback_sha256'] if display_candidate else alignment.data['motor_readback_sha256'],
                'starting_display_alignment':str(args.display_candidate if display_candidate else args.display_alignment or args.save_alignment)},
                real_bounds=[j['observed_real_range'] for j in display_candidate.data['joints']]
                if getattr(args, 'independent_validation', False) else None)
            # 값 준비/갱신: args, getattr → pairs.document['metadata']['finger_visualization']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            pairs.document['metadata']['finger_visualization'] = 'bare_fingers_added_pads_hidden' if getattr(args,'bare_fingers',False) else 'teacher_added_pads'
            # --- 조건 분기: getattr(args, 'independent_validation', False)를 만족할 때 아래 블록을 실행합니다. ---
            if getattr(args,'independent_validation',False):
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → pairs.document['metadata']['purpose']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                pairs.document['metadata']['purpose']='independent_validation'
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → pairs.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                pairs.status='C: freeze NEW pose; 1..6 then F9: review each; F7/F8: correct; ENTER: save validation'
            pairs._write()
            # 값 준비/갱신: args, str → report['pose_pair_file']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['pose_pair_file'] = str(args.pose_pairs)
        # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with mujoco.viewer.launch_passive(task.model, task.data, key_callback=events.put) as viewer:
            # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with viewer.lock():
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.lookat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.lookat[:] = [.17, 0, .15]
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.distance. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.distance = .72
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.azimuth. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.azimuth = 135
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.elevation. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                viewer.cam.elevation = -25
            print('Follower feedback mirror ready. SPACE arm/pause (--execute only). Close window to stop.', flush=True)
            # 값 준비/갱신: time → previous_tick. 다음 사용: started = previous_tick 에 전달됩니다.
            previous_tick = time.monotonic()
            # 값 준비/갱신: previous_tick → started. 다음 사용: display_frame(task, displayed, tick - started) 에 전달됩니다.
            started = previous_tick
            # --- 반복 조건: viewer.is_running()가 참인 동안 실행합니다. ---
            while viewer.is_running():
                # 값 준비/갱신: time → tick. 다음 사용: dt = tick - previous_tick 에 전달됩니다.
                tick = time.monotonic()
                # 값 준비/갱신: previous_tick, tick → dt. 다음 사용: if active and dt > 0.15: 에 전달됩니다.
                # 계산 순서: tick 와 previous_tick → 뺍니다.
                dt = tick-previous_tick
                # --- 조건 분기: active and dt > 0.15를 만족할 때 아래 블록을 실행합니다. ---
                if active and dt > .15:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise MotionRejected('Control scheduling gap exceeds 150ms')
                # 값 준비/갱신: leader, vector → lq. 다음 사용: leader_previous = lq.copy() 에 전달됩니다.
                lq = vector(leader.get_action()) if leader is not None else None
                # 값 준비/갱신: follower, vector → fq. 다음 사용: history.append(fq.copy()) 에 전달됩니다.
                fq = vector(follower.get_observation())
                history.append(fq.copy())
                # --- 조건 분기: time.monotonic() - tick > 0.1를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                if time.monotonic()-tick > .1:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise MotionRejected('Feedback read exceeds 100ms')
                # Pre-command read is needed for start alignment, tracking and path guards.
                # The displayed feedback is read AGAIN after each actual motor command.
                # 값 준비/갱신: alignment, convert_states, fq, mapping → sim. 다음 사용: bad = np.flatnonzero((sim < bounds[:, 0]) | (sim > bounds[:, 1])) 에 전달됩니다.
                sim = alignment.convert(fq) if alignment else mapping.inverse(fq) if mapping else convert_states(fq[None, :])[0]
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → candidate_warning. 다음 사용: report['last_candidate_warning'] = candidate_warning 에 전달됩니다.
                candidate_warning = ''
                # --- 조건 분기: display_candidate is not None를 만족할 때 아래 블록을 실행합니다. ---
                if display_candidate is not None:
                    # 값 준비/갱신: display_candidate, fq → sim. 다음 사용: bad = np.flatnonzero((sim < bounds[:, 0]) | (sim > bounds[:, 1])) 에 전달됩니다.
                    sim = display_candidate.convert(fq)
                    # 값 준비/갱신: display_candidate, fq → candidate_warning. 다음 사용: report['last_candidate_warning'] = candidate_warning 에 전달됩니다.
                    candidate_warning = display_candidate.range_warning(fq)
                    # 값 준비/갱신: JOINT_NAMES, n, np, task → bounds. 다음 사용: bad = np.flatnonzero((sim < bounds[:, 0]) | (sim > bounds[:, 1])) 에 전달됩니다.
                    # 축약 반복 풀어 읽기:
                    #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
                    #   마지막: task.model.joint(n).range를 계산하여 리스트에 순서대로 모읍니다.
                    bounds = np.array([task.model.joint(n).range for n in JOINT_NAMES])
                    # 값 준비/갱신: bounds, np, sim → bad. 다음 사용: if len(bad): 에 전달됩니다.
                    bad = np.flatnonzero((sim<bounds[:,0]) | (sim>bounds[:,1]))
                    # --- 조건 분기: len(bad)를 만족할 때 아래 블록을 실행합니다. ---
                    if len(bad):
                        # 값 준비/갱신: JOINT_NAMES, bad, i → candidate_warning. 다음 사용: report['last_candidate_warning'] = candidate_warning 에 전달됩니다.
                        # 축약 반복 풀어 읽기:
                        #   1. bad에서 값을 꺼내 i에 대입합니다.
                        #   마지막: JOINT_NAMES[i]를 요청될 때 하나씩 생성합니다.
                        candidate_warning += ' MODEL LIMIT: '+', '.join(JOINT_NAMES[i] for i in bad)
                    # 값 준비/갱신: candidate_warning → report['last_candidate_warning']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    report['last_candidate_warning'] = candidate_warning
                # --- 조건 분기: args.execute를 만족할 때 아래 블록을 실행합니다. ---
                if args.execute:
                    actual_guard.check(sim, 'teleop')
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → toggle. 다음 사용: toggle = not toggle 에 전달됩니다.
                toggle = False
                # --- 반복 조건: True가 참인 동안 실행합니다. ---
                while True:
                    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                    try:
                        # 값 준비/갱신: events → key. 다음 사용: if floor_probe is not None and key == 67: 에 전달됩니다.
                        key = events.get_nowait()
                        # --- 조건 분기: floor_probe is not None and key == 67를 만족할 때 아래 블록을 실행합니다. ---
                        if floor_probe is not None and key==67:
                            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                            try:
                                # --- 조건 분기: any(follower.bus.sync_read('Torque_Enable', normalize=False).values())를 만족할 때 아래 블록을 실행합니다. ---
                                if any(follower.bus.sync_read('Torque_Enable',normalize=False).values()):
                                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                                    raise ValueError('Torque ON; no contact sampling')
                                floor_probe.capture(task.model,task.data,list(history),sim,candidate_warning)
                                # 값 준비/갱신: floor_probe, len → report['floor_samples_saved']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                                report['floor_samples_saved']=len(floor_probe.document['samples'])
                            except ValueError as exc:floor_probe.status=str(exc)
                        # --- 조건 분기: pairs is not None를 만족할 때 아래 블록을 실행합니다. ---
                        if pairs is not None:
                            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                            try:
                                # --- 조건 분기: key == 67 and any((int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()))를 만족할 때 아래 블록을 실행합니다. ---
                                # 축약 반복 풀어 읽기:
                                #   1. follower.bus.sync_read('Torque_Enable', normalize=False).values()에서 값을 꺼내 v에 대입합니다.
                                #   마지막: int(v) != 0를 요청될 때 하나씩 생성합니다.
                                if key == 67 and any(int(v) != 0 for v in follower.bus.sync_read('Torque_Enable', normalize=False).values()):
                                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                                    raise ValueError('Torque is ON; stop external controller before manual measurement')
                                # 축약 반복 풀어 읽기:
                                #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
                                #   마지막: task.model.joint(n).range를 계산하여 리스트에 순서대로 모읍니다.
                                pairs.handle(key,list(history),sim,np.array([task.model.joint(n).range for n in JOINT_NAMES]))
                            except ValueError as exc:
                                # 값 준비/갱신: exc, str → pairs.status. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                                pairs.status = str(exc)
                        # --- 조건 분기: key == 32를 만족할 때 아래 블록을 실행합니다. ---
                        if key == 32:
                            # 값 준비/갱신: toggle → toggle. 다음 사용: if toggle and args.execute: 에 전달됩니다.
                            toggle = not toggle
                    except Empty:
                        break
                # --- 조건 분기: toggle and args.execute를 만족할 때 아래 블록을 실행합니다. ---
                if toggle and args.execute:
                    # 값 준비/갱신: active → active. 다음 사용: if active: 에 전달됩니다.
                    active = not active
                    # --- 조건 분기: active를 만족할 때 아래 블록을 실행합니다. ---
                    if active:
                        # --- 반복 처리: range(2)에서 항목을 하나씩 받아 _에 넣습니다. ---
                        for _ in range(2):
                            time.sleep(.05)
                            # 값 준비/갱신: follower, vector → stationary. 다음 사용: stationary_sim = mapping.inverse(stationary) 에 전달됩니다.
                            stationary = vector(follower.get_observation())
                            # 값 준비/갱신: mapping, stationary → stationary_sim. 다음 사용: if np.max(np.abs(stationary_sim[:5] - sim[:5])) > 0.005: 에 전달됩니다.
                            stationary_sim = mapping.inverse(stationary)
                            # --- 조건 분기: np.max(np.abs(stationary_sim[:5] - sim[:5])) > 0.005를 만족할 때 아래 블록을 실행합니다. ---
                            # 계산 순서: stationary_sim[:5] 와 sim[:5] → 뺍니다.
                            if np.max(np.abs(stationary_sim[:5]-sim[:5])) > .005:
                                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                                raise MotionRejected('Follower moving before activation; no new goals sent')
                        # 값 준비/갱신: stationary → fq. 다음 사용: target_previous = fq.copy() 에 전달됩니다.
                        fq = stationary
                        # 값 준비/갱신: stationary_sim → sim. 다음 사용: actual_guard.check(sim, 'teleop') 에 전달됩니다.
                        sim = stationary_sim
                        actual_guard.check(sim, 'teleop')
                        # 값 준비/갱신: leader, vector → lq. 다음 사용: leader_previous = lq.copy() 에 전달됩니다.
                        lq = vector(leader.get_action())
                        # 값 준비/갱신: time → tick. 다음 사용: if time.monotonic() - tick > 0.1: 에 전달됩니다.
                        tick = time.monotonic()
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → dt. 다음 사용: target = relative_target(lq, leader_previous, target_previous, min(dt, 1 / 30)) 에 전달됩니다.
                        # 계산 순서: 1 와 30 → 나눕니다.
                        dt = 1/30
                        # Anchor both arms at activation: no automatic posture matching.
                        # 값 준비/갱신: lq → leader_previous. 다음 사용: target = relative_target(lq, leader_previous, target_previous, min(dt, 1 / 30)) 에 전달됩니다.
                        leader_previous = lq.copy()
                        # 값 준비/갱신: fq → target_previous. 다음 사용: current_target_sim = mapping.inverse(target_previous) 에 전달됩니다.
                        target_previous = fq.copy()
                        command_guard.check(sim, 'teleop')
                        follower.send_action(dict(zip(KEYS, fq.tolist())))
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['commands_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                        report['commands_sent'] += 1
                        follower.bus.enable_torque()
                        leader.bus.disable_torque()
                # --- 조건 분기: active를 만족할 때 아래 블록을 실행합니다. ---
                if active:
                    # 값 준비/갱신: mapping, target_previous → current_target_sim. 다음 사용: if np.max(np.abs(sim[:5] - current_target_sim[:5])) > 0.08: 에 전달됩니다.
                    current_target_sim = mapping.inverse(target_previous)
                    # --- 조건 분기: np.max(np.abs(sim[:5] - current_target_sim[:5])) > 0.08를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: sim[:5] 와 current_target_sim[:5] → 뺍니다.
                    if np.max(np.abs(sim[:5]-current_target_sim[:5])) > .08:
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise MotionRejected('Follower tracking error exceeds 0.08 rad')
                    # 값 준비/갱신: dt, leader_previous, lq, min, relative_target, target_previous → target. 다음 사용: target_sim = mapping.inverse(target) 에 전달됩니다.
                    # 계산 순서: 1 와 30 → 나눕니다.
                    target = relative_target(lq, leader_previous, target_previous, min(dt, 1/30))
                    # 값 준비/갱신: mapping, target → target_sim. 다음 사용: actual_guard.task.guard_segment(sim[:5], target_sim[:5]) 에 전달됩니다.
                    target_sim = mapping.inverse(target)
                    actual_guard.task.guard_segment(sim[:5], target_sim[:5])
                    command_guard.check(target_sim, 'teleop')
                    # --- 조건 분기: time.monotonic() - tick > 0.1를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                    if time.monotonic()-tick > .1:
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise MotionRejected('Control calculation exceeds 100ms')
                    follower.send_action(dict(zip(KEYS, target.tolist())))
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['commands_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    report['commands_sent'] += 1
                    # 값 준비/갱신: target → target_previous. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                    target_previous = target
                    # 값 준비/갱신: lq → leader_previous. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                    leader_previous = lq
                    # Never display the leader or requested target as measured motion.
                    # 값 준비/갱신: follower, vector → fq. 다음 사용: sim = mapping.inverse(fq) 에 전달됩니다.
                    fq = vector(follower.get_observation())
                    # --- 조건 분기: time.monotonic() - tick > 0.1를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                    if time.monotonic()-tick > .1:
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise MotionRejected('Post-command feedback/control exceeds 100ms')
                    # 값 준비/갱신: fq, mapping → sim. 다음 사용: actual_guard.check(sim, 'teleop') 에 전달됩니다.
                    sim = mapping.inverse(fq)
                    actual_guard.check(sim, 'teleop')
                    # --- 조건 분기: np.max(np.abs(sim[:5] - target_sim[:5])) > 0.08를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: sim[:5] 와 target_sim[:5] → 뺍니다.
                    if np.max(np.abs(sim[:5]-target_sim[:5])) > .08:
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise MotionRejected('Post-command follower tracking error exceeds 0.08 rad')
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['post_command_feedback_reads']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    report['post_command_feedback_reads'] += 1
                # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with viewer.lock():
                    # 값 준비/갱신: pairs, sim → displayed. 다음 사용: display_frame(task, displayed, tick - started) 에 전달됩니다.
                    displayed = pairs.sim if pairs is not None and pairs.editing else sim
                    # 계산 순서: tick 와 started → 뺍니다.
                    display_frame(task, displayed, tick-started)
                # 값 준비/갱신: fq → report['last_follower_state']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['last_follower_state'] = fq.tolist()
                # 값 준비/갱신: displayed → report['last_displayed_qpos_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['last_displayed_qpos_rad'] = displayed.tolist()
                # 값 준비/갱신: pairs → report['display_mode']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['display_mode'] = 'operator_adjusted_reference' if pairs is not None and pairs.editing else 'measured_follower_conversion'
                # 축약 반복 풀어 읽기:
                #   1. fq에서 값을 꺼내 v에 대입합니다.
                #   마지막: f'{v:.1f}'를 요청될 때 하나씩 생성합니다.
                # 축약 반복 풀어 읽기:
                #   1. np.rad2deg(displayed)에서 값을 꺼내 v에 대입합니다.
                #   마지막: f'{v:.1f}'를 요청될 때 하나씩 생성합니다.
                # 계산 순서: f"Live measured joints | physics OFF\n{('ACTIVE relative teleop' if active else 'OBSERVE / PAUSED')}\n{('AFFINE CANDIDATE: display only, UNVERIFIED' if display_candidate else 'I… 와 ', '.join((f'{v:.1f}' for v in fq)) → 더합니다.
                # 계산 순서: f"Live measured joints | physics OFF\n{('ACTIVE relative teleop' if active else 'OBSERVE / PAUSED')}\n{('AFFINE CANDIDATE: display only, UNVERIFIED' if display_candidate else 'I… 와 '\n' → 더합니다.
                # 계산 순서: f"Live measured joints | physics OFF\n{('ACTIVE relative teleop' if active else 'OBSERVE / PAUSED')}\n{('AFFINE CANDIDATE: display only, UNVERIFIED' if display_candidate else 'I… 와 ', '.join((f'{v:.1f}' for v in np.rad2deg(displayed))) → 더합니다.
                # 계산 순서: f"Live measured joints | physics OFF\n{('ACTIVE relative teleop' if active else 'OBSERVE / PAUSED')}\n{('AFFINE CANDIDATE: display only, UNVERIFIED' if display_candidate else 'I… 와 '\n' → 더합니다.
                # 계산 순서: f"Live measured joints | physics OFF\n{('ACTIVE relative teleop' if active else 'OBSERVE / PAUSED')}\n{('AFFINE CANDIDATE: display only, UNVERIFIED' if display_candidate else 'I… 와 pairs.panel(fq) if pairs is not None else floor_probe.panel() if floor_probe else 'Inactive\n' + (candidate_warning or 'Live follower feedback display') → 더합니다.
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'FOLLOWER FEEDBACK\nMode\nCoordinates\nControls\nJoints\nReal (deg / grip units)\nModel (deg)\nPose measurement\nInstructions',
                    f'Live measured joints | physics OFF\n{"ACTIVE relative teleop" if active else "OBSERVE / PAUSED"}\n'
                    f'{"AFFINE CANDIDATE: display only, UNVERIFIED" if display_candidate else "Initial pose aligned; sign/scale UNVERIFIED" if alignment else "Verified mapping" if args.execute else "Configured mapping (unverified)" if mapping else "Approximate degrees + gripper 0..100 -> 0..100deg"}\n'
                    f'{"CALIBRATION MISMATCH: read-only, cached angles unverified" if calibration_mismatch else "SPACE arm/pause | close window stop"}\n'
                    'pan, lift, elbow, wrist_flex, wrist_roll, gripper\n'
                    + ', '.join(f'{v:.1f}' for v in fq) + '\n'
                    + ', '.join(f'{v:.1f}' for v in np.rad2deg(displayed)) + '\n'
                    + (pairs.panel(fq) if pairs is not None else floor_probe.panel() if floor_probe else 'Inactive\n'+(candidate_warning or 'Live follower feedback display')))])
                # --- 조건 분기: pairs is not None를 만족할 때 아래 블록을 실행합니다. ---
                if pairs is not None:
                    # 값 준비/갱신: len, pairs → report['saved_pose_pairs']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    report['saved_pose_pairs'] = len(pairs.document['paired_joint_samples'])
                viewer.sync(state_only=True)
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['frames']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['frames'] += 1
                # 값 준비/갱신: tick → previous_tick. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                previous_tick = tick
                # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                # 계산 순서: 1 와 30 → 나눕니다.
                # 계산 순서: 1 / 30 와 time.monotonic() - tick → 뺍니다.
                time.sleep(max(0, 1/30-(time.monotonic()-tick)))
    finally:
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # --- 조건 분기: follower.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
            if follower.bus.is_connected:
                follower.bus.disconnect(disable_torque=False)
        finally:
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # --- 조건 분기: leader is not None and leader.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
                if leader is not None and leader.bus.is_connected:
                    leader.bus.disconnect(disable_torque=False)
            finally:
                # 값 준비/갱신: bool, follower, leader → report['hardware_connected']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['hardware_connected'] = bool(follower.bus.is_connected or (leader is not None and leader.bus.is_connected))
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['exit_policy']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['exit_policy'] = 'Follower retains last goal and torque; leader torque remains disabled if teleoperation was armed'


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--leader-port', default='/dev/ttyACM0') 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leader-port', default='/dev/ttyACM0')
    parser.add_argument('--follower-port', default='/dev/ttyACM1')
    parser.add_argument('--leader-id', default='my_leader_arm')
    parser.add_argument('--follower-id', default='my_follower_arm')
    parser.add_argument('--mapping', type=Path)
    parser.add_argument('--display-candidate', type=Path, help='Unverified affine candidate for follower-only read-only visualization/capture; no control')
    parser.add_argument('--align-initial', type=Path, help='Capture current real pose as a read-only display anchor for this simulation initial profile')
    # 계산 순서: ROOT 와 'context/follower_display_alignment.json' → 나눕니다.
    parser.add_argument('--save-alignment', type=Path, default=ROOT/'context/follower_display_alignment.json')
    parser.add_argument('--display-alignment', type=Path, help='Reuse saved initial-pose display alignment (read-only)')
    parser.add_argument('--pose-pairs', type=Path, help='Save independent operator-matched pose pairs to a NEW file; read-only follower with torque already off')
    parser.add_argument('--execute', action='store_true', help='Enable guarded follower control with SPACE')
    parser.add_argument('--follower-only', action='store_true', help='Observe only follower; no leader connection or motor commands')
    parser.add_argument('--bare-fingers', action='store_true', help='Hide added contact pads in the read-only display instance; physics model unchanged')
    parser.add_argument('--floor-samples',type=Path,help='C saves operator-contact bare finger surface coordinates; read-only, no automatic floor update')
    parser.add_argument('--independent-validation',action='store_true',help='Separate visual validation captures: F9 confirms each of six joints; no refitting')
    parser.add_argument('--inspect-calibration', action='store_true', help='Read-only diagnostics despite calibration mismatch; displayed cached angles are unverified')
    parser.add_argument('--check', action='store_true', help='Check calibration/mapping files only; no ports or GUI opened')
    parser.add_argument('--report', type=Path)
    # 값 준비/갱신: parser → args. 다음 사용: report = {'created_at': datetime.now().isoformat(), 'mode': 'teleop' if args.execute else 'observe_only', 'hardware_connected': False, 'hardware_was_connecte… 에 전달됩니다.
    args = parser.parse_args()
    # 값 준비/갱신: args, datetime → report. 다음 사용: run(args, report) 에 전달됩니다.
    report = {'created_at': datetime.now().isoformat(), 'mode': 'teleop' if args.execute else 'observe_only',
              'hardware_connected': False, 'hardware_was_connected': False, 'hardware_control_verified': False,
              'pipeline': 'leader -> guarded follower command -> post-command follower feedback -> coordinate conversion -> MuJoCo follower display',
              'control_mode': 'relative joint changes from activation anchors',
              'follower_only': args.follower_only,
              'check_only': args.check, 'commands_sent': 0, 'post_command_feedback_reads': 0,
              'frames': 0, 'physics_steps': 0, 'completed': False}
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        run(args, report)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['completed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['completed'] = True
    except KeyboardInterrupt:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['error'] = 'Interrupted'
    except Exception as exc:
        # 값 준비/갱신: exc, type → report['error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['error'] = f'{type(exc).__name__}: {exc}'
    # 값 준비/갱신: Path, args, datetime → output. 다음 사용: output.parent.mkdir(parents=True, exist_ok=True) 에 전달됩니다.
    # 계산 순서: Path('artifacts/control') 와 f'teleop_mujoco_{datetime.now():%Y%m%d_%H%M%S}.json' → 나눕니다.
    output = args.report or Path('artifacts/control')/f'teleop_mujoco_{datetime.now():%Y%m%d_%H%M%S}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    # --- 조건 분기: not report['completed']를 만족할 때 아래 블록을 실행합니다. ---
    if not report['completed']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise SystemExit(1)

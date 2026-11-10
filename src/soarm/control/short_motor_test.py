# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Restricted +0.5 degree shoulder-pan and return; verified mapping required."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from .replay_hardware import JointMapping,execute
from .audit_display_mapping import diagnostic_guard
from .floor_clearance import FloorClearance
from .display_alignment import calibration_digest
from ..recording.initial_pose import JOINT_NAMES
from ..pick_place import ROOT,MotionRejected


# === 처리 단위: make_path ===
# 입력: initial, delta_deg
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/short_motor_test.py, tests/test_short_motor_test.py
def make_path(initial,delta_deg=.5):
    # 값 준비/갱신: float, initial, np → initial. 다음 사용: if initial.shape != (6,) or not np.isfinite(initial).all(): 에 전달됩니다.
    initial=np.asarray(initial,float)
    # --- 조건 분기: initial.shape != (6,) or not np.isfinite(initial).all()를 만족할 때 아래 블록을 실행합니다. ---
    if initial.shape!=(6,) or not np.isfinite(initial).all():raise ValueError('Invalid initial pose')
    # --- 조건 분기: delta_deg not in [0.5, 10.0]를 만족할 때 아래 블록을 실행합니다. ---
    if delta_deg not in [.5,10.]:raise ValueError('Only authorized 0.5 or 10 degree pan tests supported')
    # 값 준비/갱신: delta_deg, max → half. 다음 사용: fraction = np.where(times <= half, times / half, (duration - times) / half) 에 전달됩니다.
    # 계산 순서: 2 와 delta_deg → 곱합니다 (배열이면 원소별 곱).
    half=max(4.,2*delta_deg);duration=2*half
    # 값 준비/갱신: duration, int, np → times. 다음 사용: fraction = np.where(times <= half, times / half, (duration - times) / half) 에 전달됩니다.
    # 계산 순서: duration 와 30 → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: int(duration * 30) 와 1 → 더합니다.
    # 계산 순서: np.arange(int(duration * 30) + 1) 와 30 → 나눕니다.
    times=np.arange(int(duration*30)+1)/30
    # 값 준비/갱신: duration, half, np, times → fraction. 다음 사용: blend = fraction * fraction * (3 - 2 * fraction) 에 전달됩니다.
    # 계산 순서: duration 와 times → 뺍니다.
    # 계산 순서: duration - times 와 half → 나눕니다.
    # 계산 순서: times 와 half → 나눕니다.
    fraction=np.where(times<=half,times/half,(duration-times)/half)
    # 값 준비/갱신: fraction → blend. 다음 사용: path[:, 0] += np.deg2rad(delta_deg) * blend 에 전달됩니다.
    # 계산 순서: 2 와 fraction → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: 3 와 2 * fraction → 뺍니다.
    # 계산 순서: fraction 와 fraction → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: fraction * fraction 와 3 - 2 * fraction → 곱합니다 (배열이면 원소별 곱).
    blend=fraction*fraction*(3-2*fraction)
    # 값 준비/갱신: initial, len, np, times → path. 다음 사용: return (path, times) 에 전달됩니다.
    path=np.tile(initial,(len(times),1));path[:,0]+=np.deg2rad(delta_deg)*blend
    # --- 결과 반환: (path, times)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return path,times


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--execute', action='store_true') 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--delta-deg',type=float,choices=[.5,10.],default=.5)
    # 값 준비/갱신: parser → args. 다음 사용: report = {'created_at': datetime.now().isoformat(), 'mode': 'execute_short_pan' if args.execute else 'read_only_preflight', 'commands_sent': 0, 'motor_comman… 에 전달됩니다.
    args=parser.parse_args()
    # 값 준비/갱신: ROOT → mapping_path. 다음 사용: mapping = JointMapping(json.loads(mapping_path.read_text())) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/sim_to_real_mapping_commissioning.json' → 나눕니다.
    mapping_path=ROOT/'context/sim_to_real_mapping_commissioning.json'
    # 값 준비/갱신: ROOT → candidate_path. 다음 사용: floor.check_candidate(candidate_path) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit123.json' → 나눕니다.
    candidate_path=ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json'
    # 값 준비/갱신: JointMapping, json, mapping_path → mapping. 다음 사용: mapping.require_verified(calibration, 'my_follower_arm') 에 전달됩니다.
    mapping=JointMapping(json.loads(mapping_path.read_text()))
    # 값 준비/갱신: Path → calibration. 다음 사용: mapping.require_verified(calibration, 'my_follower_arm') 에 전달됩니다.
    # 계산 순서: Path.home() 와 '.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json' → 나눕니다.
    calibration=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
    mapping.require_verified(calibration,'my_follower_arm')
    # 값 준비/갱신: FloorClearance, ROOT, json → floor. 다음 사용: floor.check_candidate(candidate_path) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/floor_plane_refit123.json' → 나눕니다.
    floor=FloorClearance(json.loads((ROOT/'context/floor_plane_refit123.json').read_text()))
    floor.check_candidate(candidate_path)
    # === 처리 단위: make_guard ===
    # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/short_motor_test.py
    def make_guard():
        # 값 준비/갱신: diagnostic_guard → guard. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        guard=diagnostic_guard(.01,True,[.1,.1]);guard.floor_clearance=floor;return guard
    # 값 준비/갱신: ROOT, args, datetime, mapping_path, max, str → report. 다음 사용: report['initial_torque'] = torque 에 전달됩니다.
    # 계산 순서: 2 와 args.delta_deg → 곱합니다 (배열이면 원소별 곱).
    report={'created_at':datetime.now().isoformat(),'mode':'execute_short_pan' if args.execute else 'read_only_preflight',
            'commands_sent':0,'motor_commands_sent':0,'hardware_connected':False,
            'feedback_samples':[],
            'mapping':str(mapping_path.relative_to(ROOT)),'floor':'context/floor_plane_refit123.json',
            'motion':f'joint1 +{args.delta_deg}deg over{max(4.,2*args.delta_deg)}s, then return; other targets fixed',
            'scope':'Limited commissioning test; not episode replay, trained policy or general hardware validation'}
    # 값 준비/갱신: ROOT, datetime → output. 다음 사용: output.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/control' 와 f'short_motor_test_{datetime.now():%Y%m%d_%H%M%S}.json' → 나눕니다.
    output=ROOT/'artifacts/control'/f'short_motor_test_{datetime.now():%Y%m%d_%H%M%S}.json'
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from serial.tools import list_ports
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
        # 값 준비/갱신: list_ports, p → ports. 다음 사용: port = ports.get('5B14111556') 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. list_ports.comports()에서 값을 꺼내 p에 대입합니다.
        #      p.serial_number가 참인 항목만 남깁니다.
        #   마지막: p.serial_number를 키, p.device를 값으로 딕셔너리에 저장합니다.
        ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
        # 값 준비/갱신: ports → port. 다음 사용: if not port: 에 전달됩니다.
        port=ports.get('5B14111556')
        # --- 조건 분기: not port를 만족할 때 아래 블록을 실행합니다. ---
        if not port:raise ValueError('Follower USB serial absent')
        # 값 준비/갱신: SO101Follower, SO101FollowerConfig, port → robot. 다음 사용: robot.bus.connect() 에 전달됩니다.
        robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,cameras={},disable_torque_on_disconnect=False))
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            robot.bus.connect()
            # --- 조건 분기: not robot.is_calibrated를 만족할 때 아래 블록을 실행합니다. ---
            if not robot.is_calibrated:raise MotionRejected('Calibration mismatch')
            # --- 조건 분기: calibration_digest({n: asdict(v) for n, v in robot.bus.read_calibration().items()}) != mapping.data['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. robot.bus.read_calibration().items()에서 값을 꺼내 (n, v)에 대입합니다.
            #   마지막: n를 키, asdict(v)를 값으로 딕셔너리에 저장합니다.
            if calibration_digest({n:asdict(v) for n,v in robot.bus.read_calibration().items()})!=mapping.data['motor_readback_sha256']:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Motor calibration digest mismatch')
            # 값 준비/갱신: robot → torque. 다음 사용: report['initial_torque'] = torque 에 전달됩니다.
            torque=robot.bus.sync_read('Torque_Enable',normalize=False)
            # 값 준비/갱신: torque → report['initial_torque']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['initial_torque']=torque
            # --- 조건 분기: len(set((int(v) for v in torque.values()))) != 1를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. torque.values()에서 값을 꺼내 v에 대입합니다.
            #   마지막: int(v)를 요청될 때 하나씩 생성합니다.
            if len(set(int(v) for v in torque.values()))!=1:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Mixed torque state; require all motors consistently ON or OFF')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → states. 다음 사용: states.append(mapping.inverse(real)) 에 전달됩니다.
            states=[]
            # --- 반복 처리: range(5)에서 항목을 하나씩 받아 _에 넣습니다. ---
            for _ in range(5):
                # 값 준비/갱신: time → began. 다음 사용: if time.monotonic() - began > 0.1: 에 전달됩니다.
                began=time.monotonic();obs=robot.get_observation()
                # --- 조건 분기: time.monotonic() - began > 0.1를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: time.monotonic() 와 began → 뺍니다.
                if time.monotonic()-began>.1:raise MotionRejected('Feedback timeout')
                # 값 준비/갱신: JOINT_NAMES, n, np, obs → real. 다음 사용: report['latest_real_readback'] = real.tolist() 에 전달됩니다.
                # 축약 반복 풀어 읽기:
                #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
                #   마지막: obs[n + '.pos']를 계산하여 리스트에 순서대로 모읍니다.
                # 계산 순서: n 와 '.pos' → 더합니다.
                real=np.array([obs[n+'.pos'] for n in JOINT_NAMES])
                # 값 준비/갱신: real → report['latest_real_readback']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                report['latest_real_readback']=real.tolist()
                # 값 준비/갱신: mapping, np, real → bad. 다음 사용: if len(bad): 에 전달됩니다.
                bad=np.flatnonzero((real<mapping.real_min)|(real>mapping.real_max))
                # --- 조건 분기: len(bad)를 만족할 때 아래 블록을 실행합니다. ---
                if len(bad):
                    # 값 준비/갱신: JOINT_NAMES, bad, float, i, mapping, real → report['out_of_range_joints']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    # 축약 반복 풀어 읽기:
                    #   1. bad에서 값을 꺼내 i에 대입합니다.
                    #   마지막: {'joint': JOINT_NAMES[i], 'real': float(real[i]), 'range': [float(mapping.real_min[i]), float(mapping.real_max[i])]}를 계산하여 리스트에 순서대로 모읍니다.
                    report['out_of_range_joints']=[{'joint':JOINT_NAMES[i],'real':float(real[i]),
                        'range':[float(mapping.real_min[i]),float(mapping.real_max[i])]} for i in bad]
                states.append(mapping.inverse(real));time.sleep(.05)
            # --- 조건 분기: np.max(np.ptp(states, axis=0)) > np.deg2rad(0.1)를 만족할 때 아래 블록을 실행합니다. ---
            if np.max(np.ptp(states,axis=0))>np.deg2rad(.1):raise MotionRejected('Arm moving before test')
            # 값 준비/갱신: states → initial. 다음 사용: path, times = make_path(initial, args.delta_deg) 에 전달됩니다.
            initial=states[-1]
        finally:
            # --- 조건 분기: robot.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
            if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
        # 값 준비/갱신: args, initial, make_path → (path, times). 다음 사용: for pose in path: 에 전달됩니다.
        path,times=make_path(initial,args.delta_deg);guard=make_guard()
        # --- 반복 처리: path에서 항목을 하나씩 받아 pose에 넣습니다. ---
        for pose in path:mapping.forward(pose);guard.check(pose,'commissioning')
        report.update(preflight_passed=True,initial_sim_rad=initial.tolist(),trajectory_points=len(path))
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        output.write_text(json.dumps(report,indent=2)+'\n')
        # --- 조건 분기: args.execute를 만족할 때 아래 블록을 실행합니다. ---
        if args.execute:
            # 값 준비/갱신: SimpleNamespace, calibration, make_guard, np, port → options. 다음 사용: execute(options, mapping, path, path, times, np.full(len(path), 'commissioning'), report) 에 전달됩니다.
            options=SimpleNamespace(calibration=calibration,robot_id='my_follower_arm',port=port,
                start_tolerance_rad=np.deg2rad(.1),tracking_tolerance_rad=np.deg2rad(1.),
                speed=1.,guard_factory=make_guard,registered_commissioning_scene=True)
            execute(options,mapping,path,path,times,np.full(len(path),'commissioning'),report)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['completed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['completed']=True
    except BaseException as exc:
        report.update(completed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        # 값 준비/갱신: report → report['motor_commands_sent']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['motor_commands_sent']=report['commands_sent']
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        output.write_text(json.dumps(report,indent=2)+'\n')
        print('Report:',output,flush=True);print(json.dumps({k:v for k,v in report.items() if k!='feedback_samples'},indent=2),flush=True)
    # --- 조건 분기: report.get('error')를 만족할 때 아래 블록을 실행합니다. ---
    if report.get('error'):raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

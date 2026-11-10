# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Read-only follower snapshot followed by offline hypothetical path checks."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
import argparse

import numpy as np
from .fit_display_mapping import DisplayCandidate
from .audit_display_mapping import diagnostic_guard, inverse_for_audit
from .display_alignment import calibration_digest
from ..recording.initial_pose import JOINT_NAMES
from ..pick_place import ROOT
from .floor_clearance import FloorClearance


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--candidate', type=Path, default=ROOT / 'artifacts/control/2026-11-05-display-mapping-bare-gripper.json') 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-bare-gripper.json' → 나눕니다.
    parser.add_argument('--candidate',type=Path,default=ROOT/'artifacts/control/2026-11-05-display-mapping-bare-gripper.json')
    parser.add_argument('--floor-plane',type=Path)
    # 값 준비/갱신: parser → args. 다음 사용: candidate_path = args.candidate.resolve() 에 전달됩니다.
    args=parser.parse_args()
    # 값 준비/갱신: args → candidate_path. 다음 사용: floor.check_candidate(candidate_path) 에 전달됩니다.
    candidate_path=args.candidate.resolve()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → floor. 다음 사용: floor.check_candidate(candidate_path) 에 전달됩니다.
    floor=None
    # --- 조건 분기: args.floor_plane를 만족할 때 아래 블록을 실행합니다. ---
    if args.floor_plane:
        # 값 준비/갱신: FloorClearance, args, json → floor. 다음 사용: floor.check_candidate(candidate_path) 에 전달됩니다.
        floor=FloorClearance(json.loads(args.floor_plane.read_text()))
        floor.check_candidate(candidate_path)
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from serial.tools import list_ports
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    # 값 준비/갱신: list_ports, p → ports. 다음 사용: port = ports.get('5B14111556') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. list_ports.comports()에서 값을 꺼내 p에 대입합니다.
    #      p.serial_number가 참인 항목만 남깁니다.
    #   마지막: p.serial_number를 키, p.device를 값으로 딕셔너리에 저장합니다.
    ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
    # 값 준비/갱신: ports → port. 다음 사용: if not port: 에 전달됩니다.
    port=ports.get('5B14111556')
    # --- 조건 분기: not port를 만족할 때 아래 블록을 실행합니다. ---
    if not port:raise RuntimeError('Follower USB absent')
    # 값 준비/갱신: DisplayCandidate, candidate_path, json → candidate. 다음 사용: candidate.check_context(cal, calibration_digest({n: asdict(v) for n, v in robot.bus.read_calibration().items()})) 에 전달됩니다.
    candidate=DisplayCandidate(json.loads(candidate_path.read_text()))
    # 값 준비/갱신: Path → cal. 다음 사용: candidate.check_context(cal, calibration_digest({n: asdict(v) for n, v in robot.bus.read_calibration().items()})) 에 전달됩니다.
    # 계산 순서: Path.home() 와 '.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json' → 나눕니다.
    cal=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
    # 값 준비/갱신: SO101Follower, SO101FollowerConfig, port → robot. 다음 사용: robot.bus.connect() 에 전달됩니다.
    robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    # 값 준비/갱신: ROOT, candidate_path, datetime, port, str → report. 다음 사용: report['floor_plane'] = str(args.floor_plane) 에 전달됩니다.
    report={'checked_at':datetime.now().isoformat(),'port':port,'motor_commands_sent':0,
            'candidate':str(candidate_path.relative_to(ROOT)),'mode':'read_only_then_offline_audit','paths':[]}
    # --- 조건 분기: floor를 만족할 때 아래 블록을 실행합니다. ---
    if floor:
        # 값 준비/갱신: args, str → report['floor_plane']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['floor_plane']=str(args.floor_plane)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['floor_candidate_binding_checked']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['floor_candidate_binding_checked']=True
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        robot.bus.connect()
        # 값 준비/갱신: bool, robot → report['calibration_matches_cache']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['calibration_matches_cache']=bool(robot.is_calibrated)
        # 축약 반복 풀어 읽기:
        #   1. robot.bus.read_calibration().items()에서 값을 꺼내 (n, v)에 대입합니다.
        #   마지막: n를 키, asdict(v)를 값으로 딕셔너리에 저장합니다.
        candidate.check_context(cal,calibration_digest({n:asdict(v) for n,v in robot.bus.read_calibration().items()}))
        # 값 준비/갱신: robot → report['torque']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['torque']=robot.bus.sync_read('Torque_Enable',normalize=False)
        # 값 준비/갱신: robot → report['operating_mode']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['operating_mode']=robot.bus.sync_read('Operating_Mode',normalize=False)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → values. 다음 사용: values.append([obs[n + '.pos'] for n in JOINT_NAMES]) 에 전달됩니다.
        values=[];durations=[]
        # --- 반복 처리: range(10)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(10):
            # 값 준비/갱신: time → began. 다음 사용: durations.append(time.monotonic() - began) 에 전달됩니다.
            began=time.monotonic();obs=robot.get_observation()
            # 축약 반복 풀어 읽기:
            #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
            #   마지막: obs[n + '.pos']를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: n 와 '.pos' → 더합니다.
            values.append([obs[n+'.pos'] for n in JOINT_NAMES]);durations.append(time.monotonic()-began);time.sleep(.05)
        report.update(samples=values,max_sample_drift=float(np.max(np.ptp(values,axis=0))),max_read_seconds=max(durations))
    finally:
        # --- 조건 분기: robot.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
        if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
    # 값 준비/갱신: np, values → real. 다음 사용: report.update(real=real.tolist(), sim_deg=np.rad2deg(q).tolist(), capture_range_warning=candidate.range_warning(real)) 에 전달됩니다.
    real=np.array(values[-1]);q=candidate.convert(real)
    report.update(real=real.tolist(),sim_deg=np.rad2deg(q).tolist(),capture_range_warning=candidate.range_warning(real))
    # === 처리 단위: make_guard ===
    # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/short_motor_test.py
    def make_guard():
        # 값 준비/갱신: diagnostic_guard → guard. 다음 사용: guard.floor_clearance = floor 에 전달됩니다.
        guard=diagnostic_guard(.01,True,[.1,.1])
        # --- 조건 분기: floor is not None를 만족할 때 아래 블록을 실행합니다. ---
        if floor is not None:guard.floor_clearance=floor
        # --- 결과 반환: guard를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return guard
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 조건 분기: not report['calibration_matches_cache'] or any(report['torque'].values()) or any(report['operating_mode'].values())를 만족할 때 아래 블록을 실행합니다. ---
        if not report['calibration_matches_cache'] or any(report['torque'].values()) or any(report['operating_mode'].values()):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Readback prerequisites failed')
        # --- 조건 분기: report['max_sample_drift'] > 0.5 or report['max_read_seconds'] > 0.1를 만족할 때 아래 블록을 실행합니다. ---
        if report['max_sample_drift']>.5 or report['max_read_seconds']>.1:raise ValueError('Moving or delayed observation')
        # 값 준비/갱신: make_guard → guard. 다음 사용: guard.check(q, 'offline_current') 에 전달됩니다.
        guard=make_guard();guard.check(q,'offline_current');report['current_guard']='passed'
    except Exception as exc:
        report.update(current_guard='rejected',current_guard_error=str(exc))
    # --- 반복 처리: enumerate(JOINT_NAMES)에서 항목을 하나씩 받아 (i, name)에 넣습니다. ---
    for i,name in enumerate(JOINT_NAMES):
        # --- 반복 처리: [-1, 1]에서 항목을 하나씩 받아 sign에 넣습니다. ---
        for sign in [-1,1]:
            # 값 준비/갱신: name, sign → path. 다음 사용: path.update(result='passed_offline_only', target_real=inverse_for_audit(candidate, target).tolist()) 에 전달됩니다.
            # 계산 순서: sign 와 0.5 → 곱합니다 (배열이면 원소별 곱).
            path={'joint':name,'delta_sim_deg':sign*.5,'nominal_seconds_each_way':2.,'result':'rejected'}
            # 값 준비/갱신: q → target. 다음 사용: for point in list(np.linspace(q, target, 21))[1:] + list(np.linspace(target, q, 21))[1:]: 에 전달됩니다.
            target=q.copy();target[i]+=np.deg2rad(sign*.5)
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # --- 조건 분기: report['current_guard'] != 'passed'를 만족할 때 아래 블록을 실행합니다. ---
                if report['current_guard']!='passed':raise ValueError(report['current_guard_error'])
                # 값 준비/갱신: make_guard → guard. 다음 사용: guard.check(point, 'offline_current') 에 전달됩니다.
                guard=make_guard();guard.check(q,'offline_current');inverse_for_audit(candidate,q)
                # --- 반복 처리: list(np.linspace(q, target, 21))[1:] + list(np.linspace(target, q, 21))[1:]에서 항목을 하나씩 받아 point에 넣습니다. ---
                # 계산 순서: list(np.linspace(q, target, 21))[1:] 와 list(np.linspace(target, q, 21))[1:] → 더합니다.
                for point in list(np.linspace(q,target,21))[1:]+list(np.linspace(target,q,21))[1:]:
                    inverse_for_audit(candidate,point);guard.check(point,'offline_current')
                path.update(result='passed_offline_only',target_real=inverse_for_audit(candidate,target).tolist())
            except Exception as exc:path['error']=str(exc)
            report['paths'].append(path)
    # 값 준비/갱신: p, report, sum → report['passing_paths']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 축약 반복 풀어 읽기:
    #   1. report['paths']에서 값을 꺼내 p에 대입합니다.
    #   마지막: p['result'] == 'passed_offline_only'를 요청될 때 하나씩 생성합니다.
    report['passing_paths']=sum(p['result']=='passed_offline_only' for p in report['paths'])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['limitations']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['limitations']=['Fixture centered assumption; physical scene registration pending','Display candidate not verified for hardware control','Snapshot valid only at measured time; no motion executed']
    # 값 준비/갱신: ROOT, datetime → output. 다음 사용: output.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/control' 와 f'current_pose_recheck_{datetime.now():%Y%m%d_%H%M%S}.json' → 나눕니다.
    output=ROOT/'artifacts/control'/f'current_pose_recheck_{datetime.now():%Y%m%d_%H%M%S}.json'
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('Evidence:',output)
    # 축약 반복 풀어 읽기:
    #   1. ['sim_deg', 'capture_range_warning', 'current_guard', 'passing_paths']에서 값을 꺼내 k에 대입합니다.
    #   마지막: k를 키, report[k]를 값으로 딕셔너리에 저장합니다.
    print(json.dumps({k:report[k] for k in ['sim_deg','capture_range_warning','current_guard','passing_paths']},indent=2))
    # --- 조건 분기: 'current_guard_error' in report를 만족할 때 아래 블록을 실행합니다. ---
    if 'current_guard_error' in report:print(report['current_guard_error'])


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

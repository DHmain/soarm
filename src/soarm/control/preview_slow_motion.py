# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline guarded kinematic preview from an archived pose. No hardware imports."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from .audit_display_mapping import diagnostic_guard, inverse_for_audit
from .fit_display_mapping import DisplayCandidate
from ..pick_place import ROOT


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--check-only', action='store_true') 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    # 값 준비/갱신: parser → args. 다음 사용: if args.check_only: 에 전달됩니다.
    args=parser.parse_args()
    # 값 준비/갱신: ROOT → source. 다음 사용: q = np.deg2rad(json.loads(source.read_text())['sim_deg']) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/current_pose_recheck_20261105_121608.json' → 나눕니다.
    source=ROOT/'artifacts/control/current_pose_recheck_20261105_121608.json'
    # 값 준비/갱신: ROOT → candidate. 다음 사용: mapping = DisplayCandidate(json.loads(candidate.read_text())) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-bare-gripper.json' → 나눕니다.
    candidate=ROOT/'artifacts/control/2026-11-05-display-mapping-bare-gripper.json'
    # 값 준비/갱신: json, np, source → q. 다음 사용: for a, b in [(q, target), (target, q)]: 에 전달됩니다.
    q=np.deg2rad(json.loads(source.read_text())['sim_deg']);target=q.copy();target[0]+=np.deg2rad(.5)
    # 값 준비/갱신: DisplayCandidate, candidate, json → mapping. 다음 사용: inverse_for_audit(mapping, pose) 에 전달됩니다.
    mapping=DisplayCandidate(json.loads(candidate.read_text()))
    # Smooth 4-second outward and 4-second return segments, checked before GUI.
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → trajectory. 다음 사용: trajectory.append(a + fraction * (b - a)) 에 전달됩니다.
    trajectory=[]
    # --- 반복 처리: [(q, target), (target, q)]에서 항목을 하나씩 받아 (a, b)에 넣습니다. ---
    for a,b in [(q,target),(target,q)]:
        # --- 반복 처리: np.linspace(0, 1, 121)에서 항목을 하나씩 받아 t에 넣습니다. ---
        for t in np.linspace(0,1,121):
            # 값 준비/갱신: t → fraction. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            # 계산 순서: 2 와 t → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: 3 와 2 * t → 뺍니다.
            # 계산 순서: t 와 t → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: t * t 와 3 - 2 * t → 곱합니다 (배열이면 원소별 곱).
            fraction=t*t*(3-2*t);trajectory.append(a+fraction*(b-a))
    # 값 준비/갱신: diagnostic_guard → guard. 다음 사용: guard.check(pose, 'preview_only') 에 전달됩니다.
    guard=diagnostic_guard(.01,True,[.1,.1]);clearances=[]
    # --- 반복 처리: trajectory에서 항목을 하나씩 받아 pose에 넣습니다. ---
    for pose in trajectory:
        inverse_for_audit(mapping,pose);guard.check(pose,'preview_only')
        clearances.append(guard.floor_clearance.check(guard.task.model,guard.task.data,pose))
    # 값 준비/갱신: ROOT, datetime → output. 다음 사용: output.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/control' 와 f'slow_sim_preview_{datetime.now():%Y%m%d_%H%M%S}.json' → 나눕니다.
    output=ROOT/'artifacts/control'/f'slow_sim_preview_{datetime.now():%Y%m%d_%H%M%S}.json'
    # 값 준비/갱신: ROOT, clearances, len, min, source, str, trajectory → report. 다음 사용: output.write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    report={'mode':'simulation_only_kinematic_preview','source_pose':str(source.relative_to(ROOT)),
            'guard_passed':True,'sample_count':len(trajectory),'joint':'shoulder_pan',
            'delta_deg':.5,'outward_seconds':4,'return_seconds':4,
            'min_floor_clearance_m':min(clearances),'physics_steps':0,
            'hardware_connected':False,'motor_commands_sent':0,'gui_launched':False,
            'scope':'Archived pose, not current hardware; animation, not physical actuation or physics success'}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('Offline guards passed. Report:',output,flush=True)
    # --- 조건 분기: args.check_only를 만족할 때 아래 블록을 실행합니다. ---
    if args.check_only:return
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import mujoco.viewer
    # 값 준비/갱신: guard → task. 다음 사용: task.model.geom(name).rgba[3] = 0 에 전달됩니다.
    task=guard.task
    # --- 반복 처리: ['cube', 'pick_riser', 'place_riser', 'box_left', 'box_right', 'box_back', 'box_front']에서 항목을 하나씩 받아 name에 넣습니다. ---
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.model.geom(name).rgba[3]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.model.geom(name).rgba[3]=0
    # Keep world/geometry unchanged; camera simply frames the diagnostic model.
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with mujoco.viewer.launch_passive(task.model,task.data) as viewer:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['gui_launched']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['gui_launched']=True;output.write_text(json.dumps(report,indent=2)+'\n')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.lookat[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.lookat[:]=[.17,0,.12];viewer.cam.distance=.65
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → viewer.cam.azimuth. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            viewer.cam.azimuth=135;viewer.cam.elevation=-25
            # 값 준비/갱신: time → start. 다음 사용: phase = (time.monotonic() - start) % 8 에 전달됩니다.
            start=time.monotonic()
            print('SIMULATION ONLY: 0.5deg pan out-and-return, 8sec per cycle. No robot connection.',flush=True)
            # --- 반복 조건: viewer.is_running()가 참인 동안 실행합니다. ---
            while viewer.is_running():
                # 값 준비/갱신: start, time → phase. 다음 사용: t = phase / 4 if phase < 4 else (8 - phase) / 4 에 전달됩니다.
                # 계산 순서: time.monotonic() 와 start → 뺍니다.
                # 계산 순서: time.monotonic() - start 와 8 → 나머지를 구합니다.
                phase=(time.monotonic()-start)%8
                # 값 준비/갱신: phase → t. 다음 사용: pose = q + t * t * (3 - 2 * t) * (target - q) 에 전달됩니다.
                # 계산 순서: 8 와 phase → 뺍니다.
                # 계산 순서: 8 - phase 와 4 → 나눕니다.
                # 계산 순서: phase 와 4 → 나눕니다.
                t=phase/4 if phase<4 else (8-phase)/4
                # 값 준비/갱신: q, t, target → pose. 다음 사용: guard.check(pose, 'preview_only') 에 전달됩니다.
                # 계산 순서: target 와 q → 뺍니다.
                # 계산 순서: 2 와 t → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: 3 와 2 * t → 뺍니다.
                # 계산 순서: t 와 t → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: t * t 와 3 - 2 * t → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: t * t * (3 - 2 * t) 와 target - q → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: q 와 t * t * (3 - 2 * t) * (target - q) → 더합니다.
                pose=q+(t*t*(3-2*t))*(target-q)
                guard.check(pose,'preview_only')
                # --- 자원 범위: viewer.lock()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with viewer.lock():
                    # 값 준비/갱신: pose → task.data.qpos[:6]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    task.data.qpos[:6]=pose;mujoco.mj_forward(task.model,task.data)
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'SIMULATION ONLY\nMotion\nHardware\nPhysics',
                    'Archived pose preview\nJoint 1: +0.5deg and return / 8sec\nDISCONNECTED; commands=0\nOFF; kinematic animation')])
                viewer.sync(state_only=True);time.sleep(1/30)
    finally:
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['viewer_closed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['viewer_closed']=True;output.write_text(json.dumps(report,indent=2)+'\n')


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

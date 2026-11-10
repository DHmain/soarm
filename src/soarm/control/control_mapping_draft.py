# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Convert a display candidate into an UNVERIFIED hardware mapping draft offline."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .fit_display_mapping import DisplayCandidate
from .replay_hardware import JointMapping


# === 처리 단위: make_draft ===
# 입력: candidate, robot_id, fit_ids
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/control_mapping_draft.py, tests/test_affine_control_mapping.py
def make_draft(candidate, robot_id, fit_ids):
    # 값 준비/갱신: DisplayCandidate, candidate → display. 다음 사용: factors = 1 / display.scale[:5] 에 전달됩니다.
    display=DisplayCandidate(candidate)
    # --- 조건 분기: not robot_id or not fit_ids or len(set(fit_ids)) != len(fit_ids)를 만족할 때 아래 블록을 실행합니다. ---
    if not robot_id or not fit_ids or len(set(fit_ids))!=len(fit_ids):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Robot identity and unique fitting sample IDs required')
    # 값 준비/갱신: display → factors. 다음 사용: data = {'schema_version': 2, 'mapping_type': 'affine_v1', 'robot_id': robot_id, 'verified': False, 'calibration_sha256': candidate['calibration_sha256'], 'mo… 에 전달됩니다.
    # 계산 순서: 1 와 display.scale[:5] → 나눕니다.
    factors=1/display.scale[:5]
    # 값 준비/갱신: display → real_grip. 다음 사용: sim_grip = np.deg2rad(display.scale[5] * real_grip + display.offset[5]) 에 전달됩니다.
    real_grip=display.ranges[5].copy()
    # 값 준비/갱신: display, np, real_grip → sim_grip. 다음 사용: order = np.argsort(sim_grip) 에 전달됩니다.
    # 계산 순서: display.scale[5] 와 real_grip → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: display.scale[5] * real_grip 와 display.offset[5] → 더합니다.
    sim_grip=np.deg2rad(display.scale[5]*real_grip+display.offset[5])
    # 값 준비/갱신: np, sim_grip → order. 다음 사용: data = {'schema_version': 2, 'mapping_type': 'affine_v1', 'robot_id': robot_id, 'verified': False, 'calibration_sha256': candidate['calibration_sha256'], 'mo… 에 전달됩니다.
    order=np.argsort(sim_grip)
    # 값 준비/갱신: candidate, display, factors, fit_ids, np, order, real_grip, robot_id, sim_grip → data. 다음 사용: JointMapping(data) 에 전달됩니다.
    # 계산 순서: -display.offset[:5] 와 display.scale[:5] → 나눕니다.
    data={'schema_version':2,'mapping_type':'affine_v1','robot_id':robot_id,'verified':False,
          'calibration_sha256':candidate['calibration_sha256'],
          'motor_readback_sha256':candidate['motor_readback_sha256'],
          'evidence_file':None,'fit_sample_ids':fit_ids,
          'arm_sign':np.sign(factors).tolist(),'arm_scale':np.abs(factors).tolist(),
          'arm_offset_deg':(-display.offset[:5]/display.scale[:5]).tolist(),
          'real_min':display.ranges[:,0].tolist(),'real_max':display.ranges[:,1].tolist(),
          'gripper_sim_closed_open_rad':sim_grip[order].tolist(),
          'gripper_real_closed_open':real_grip[order].tolist(),
          'note':'Offline draft only. Requires independent measured evidence and scene registration; never set verified from fitting residuals.'}
    JointMapping(data)
    # --- 결과 반환: data를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return data


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--candidate', type=Path, required=True) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--robot-id',default='my_follower_arm')
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args=parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():raise ValueError('Output exists; choose a new path')
    # 값 준비/갱신: args → raw. 다음 사용: result.update(source_candidate=str(args.candidate), source_candidate_sha256=hashlib.sha256(raw).hexdigest()) 에 전달됩니다.
    raw=args.candidate.read_bytes();candidate=json.loads(raw)
    # 값 준비/갱신: candidate → sources. 다음 사용: for source in sources: 에 전달됩니다.
    sources=candidate.get('fit_source_files') or [candidate.get('source'),candidate.get('gripper_endpoint_source')]
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → ids. 다음 사용: ids.extend((f'{prefix}:{i}' for i in range(len(rows)))) 에 전달됩니다.
    ids=[]
    # --- 반복 처리: sources에서 항목을 하나씩 받아 source에 넣습니다. ---
    for source in sources:
        # --- 조건 분기: not source를 만족할 때 아래 블록을 실행합니다. ---
        if not source:raise ValueError('Candidate must identify fitting source files')
        # 값 준비/갱신: Path, source → blob. 다음 사용: rows = json.loads(blob)['paired_joint_samples'] 에 전달됩니다.
        blob=Path(source).read_bytes();prefix=hashlib.sha256(blob).hexdigest()
        # 값 준비/갱신: blob, json → rows. 다음 사용: ids.extend((f'{prefix}:{i}' for i in range(len(rows)))) 에 전달됩니다.
        rows=json.loads(blob)['paired_joint_samples']
        # 축약 반복 풀어 읽기:
        #   1. range(len(rows))에서 값을 꺼내 i에 대입합니다.
        #   마지막: f'{prefix}:{i}'를 요청될 때 하나씩 생성합니다.
        ids.extend(f'{prefix}:{i}' for i in range(len(rows)))
    # 값 준비/갱신: args, candidate, ids, make_draft → result. 다음 사용: result.update(source_candidate=str(args.candidate), source_candidate_sha256=hashlib.sha256(raw).hexdigest()) 에 전달됩니다.
    result=make_draft(candidate,args.robot_id,ids)
    result.update(source_candidate=str(args.candidate),source_candidate_sha256=hashlib.sha256(raw).hexdigest())
    # 계산 순서: json.dumps(result, indent=2) 와 '\n' → 더합니다.
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Unverified draft saved:',args.output)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

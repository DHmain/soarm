# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Evaluate held-out visual poses without refitting or enabling hardware."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import json
from pathlib import Path
import numpy as np
from .replay_hardware import JointMapping
from ..recording.initial_pose import JOINT_NAMES


# === 처리 단위: evaluate ===
# 입력: mapping_data, document
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/install_yolo_runtime.py, src/soarm/control/validate_mapping_poses.py, tests/test_affine_control_mapping.py
def evaluate(mapping_data, document):
    # 값 준비/갱신: JointMapping, mapping_data → mapping. 다음 사용: predicted[:, :5] = mapping.sign * mapping.scale * np.rad2deg(sim[:, :5]) + mapping.offset 에 전달됩니다.
    mapping=JointMapping(mapping_data);rows=document['paired_joint_samples']
    # --- 조건 분기: len(rows) < 3를 만족할 때 아래 블록을 실행합니다. ---
    if len(rows)<3:raise ValueError('At least three independent poses required')
    # 값 준비/갱신: document → metadata. 다음 사용: if metadata.get('purpose') != 'independent_validation' or metadata.get('cached_calibration_sha256') != mapping_data['calibration_sha256']: 에 전달됩니다.
    metadata=document['metadata']
    # --- 조건 분기: metadata.get('purpose') != 'independent_validation' or metadata.get('cached_calibration_sha256') != mapping_data['calibration_sha256']를 만족할 때 아래 블록을 실행합니다. ---
    if metadata.get('purpose')!='independent_validation' or metadata.get('cached_calibration_sha256')!=mapping_data['calibration_sha256']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Independent purpose/calibration mismatch')
    # --- 조건 분기: metadata.get('motor_readback_sha256') != mapping_data['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
    if metadata.get('motor_readback_sha256')!=mapping_data['motor_readback_sha256']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Motor calibration mismatch')
    # 값 준비/갱신: r, rows → ids. 다음 사용: if not all((isinstance(i, str) and i for i in ids)) or len(set(ids)) != len(ids) or set(ids).intersection(mapping_data['fit_sample_ids']): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r.get('sample_id')를 계산하여 리스트에 순서대로 모읍니다.
    ids=[r.get('sample_id') for r in rows]
    # --- 조건 분기: not all((isinstance(i, str) and i for i in ids)) or len(set(ids)) != len(ids) or set(ids).intersection(mapping_data['fit_sample_ids'])를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. ids에서 값을 꺼내 i에 대입합니다.
    #   마지막: isinstance(i, str) and i를 요청될 때 하나씩 생성합니다.
    if not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids) or set(ids).intersection(mapping_data['fit_sample_ids']):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Validation IDs missing, duplicated or overlapping fitting IDs')
    # --- 반복 처리: rows에서 항목을 하나씩 받아 row에 넣습니다. ---
    for row in rows:
        # --- 조건 분기: row.get('purpose') != 'independent_validation' or row.get('visually_reviewed_joint_names') != JOINT_NAMES를 만족할 때 아래 블록을 실행합니다. ---
        if row.get('purpose')!='independent_validation' or row.get('visually_reviewed_joint_names')!=JOINT_NAMES:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('All six joints must be explicitly reviewed for each pose')
    # 값 준비/갱신: float, np, r, rows → real. 다음 사용: if real.shape != (len(rows), 6) or sim.shape != real.shape or (not np.isfinite(real).all()) or (not np.isfinite(sim).all()): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['real_pos']를 계산하여 리스트에 순서대로 모읍니다.
    real=np.asarray([r['real_pos'] for r in rows],float)
    # 값 준비/갱신: float, np, r, rows → sim. 다음 사용: if real.shape != (len(rows), 6) or sim.shape != real.shape or (not np.isfinite(real).all()) or (not np.isfinite(sim).all()): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['sim_rad']를 계산하여 리스트에 순서대로 모읍니다.
    sim=np.asarray([r['sim_rad'] for r in rows],float)
    # --- 조건 분기: real.shape != (len(rows), 6) or sim.shape != real.shape or (not np.isfinite(real).all()) or (not np.isfinite(sim).all())를 만족할 때 아래 블록을 실행합니다. ---
    if real.shape!=(len(rows),6) or sim.shape!=real.shape or not np.isfinite(real).all() or not np.isfinite(sim).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Malformed pose vectors')
    # Unclipped algebraic prediction for diagnosis even if an execution gate rejects.
    # 값 준비/갱신: np, real → predicted. 다음 사용: predicted[:, :5] = mapping.sign * mapping.scale * np.rad2deg(sim[:, :5]) + mapping.offset 에 전달됩니다.
    predicted=np.empty_like(real)
    # 값 준비/갱신: mapping, np, sim → predicted[:, :5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: mapping.sign 와 mapping.scale → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: mapping.sign * mapping.scale 와 np.rad2deg(sim[:, :5]) → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: mapping.sign * mapping.scale * np.rad2deg(sim[:, :5]) 와 mapping.offset → 더합니다.
    predicted[:,:5]=mapping.sign*mapping.scale*np.rad2deg(sim[:,:5])+mapping.offset
    # 값 준비/갱신: mapping, np, sim → predicted[:, 5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: sim[:, 5] 와 mapping.sim_grip[0] → 뺍니다.
    # 계산 순서: sim[:, 5] - mapping.sim_grip[0] 와 np.diff(mapping.sim_grip)[0] → 나눕니다.
    # 계산 순서: (sim[:, 5] - mapping.sim_grip[0]) / np.diff(mapping.sim_grip)[0] 와 np.diff(mapping.real_grip)[0] → 곱합니다 (배열이면 원소별 곱).
    # 계산 순서: mapping.real_grip[0] 와 (sim[:, 5] - mapping.sim_grip[0]) / np.diff(mapping.sim_grip)[0] * np.diff(mapping.real_grip)[0] → 더합니다.
    predicted[:,5]=mapping.real_grip[0]+(sim[:,5]-mapping.sim_grip[0])/np.diff(mapping.sim_grip)[0]*np.diff(mapping.real_grip)[0]
    # 값 준비/갱신: predicted, real → error. 다음 사용: joint_results.append(dict(joint=name, max_abs_real_error=float(np.max(abs(error[:, i]))), tolerance_real_units=float(tolerance[i]), real_span=float(span[i]),… 에 전달됩니다.
    # 계산 순서: predicted 와 real → 뺍니다.
    error=predicted-real;tolerance=np.array([1.]*5+[2.])
    # 값 준비/갱신: np, real → span. 다음 사용: joint_results.append(dict(joint=name, max_abs_real_error=float(np.max(abs(error[:, i]))), tolerance_real_units=float(tolerance[i]), real_span=float(span[i]),… 에 전달됩니다.
    span=np.ptp(real,axis=0);joint_results=[]
    # --- 반복 처리: enumerate(JOINT_NAMES)에서 항목을 하나씩 받아 (i, name)에 넣습니다. ---
    for i,name in enumerate(JOINT_NAMES):
        # 값 준비/갱신: i, mapping, real → outside. 다음 사용: joint_results.append(dict(joint=name, max_abs_real_error=float(np.max(abs(error[:, i]))), tolerance_real_units=float(tolerance[i]), real_span=float(span[i]),… 에 전달됩니다.
        outside=(real[:,i]<mapping.real_min[i]) | (real[:,i]>mapping.real_max[i])
        # 계산 순서: np.flatnonzero(outside) 와 1 → 더합니다.
        joint_results.append(dict(joint=name,max_abs_real_error=float(np.max(abs(error[:,i]))),
            tolerance_real_units=float(tolerance[i]),real_span=float(span[i]),
            span_sufficient=bool(span[i]>=5),outside_fit_range_samples=(np.flatnonzero(outside)+1).tolist(),
            residual_passed=bool(np.all(abs(error[:,i])<=tolerance[i]))))
    # --- 결과 반환: dict(scope='held_out_visual_pose_validation_no_refit', poses=len(rows), joint_results=joint_results, signed_real_errors=error.tolist(), passed=all((j['residual_passed'] and j['s…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. joint_results에서 값을 꺼내 j에 대입합니다.
    #   마지막: j['residual_passed'] and j['span_sufficient'] and (not j['outside_fit_range_samples'])를 요청될 때 하나씩 생성합니다.
    return dict(scope='held_out_visual_pose_validation_no_refit',poses=len(rows),joint_results=joint_results,
        signed_real_errors=error.tolist(),passed=all(j['residual_passed'] and j['span_sufficient'] and not j['outside_fit_range_samples'] for j in joint_results),
        verified_for_hardware=False,motor_commands_sent=0,
        limitations=['Operator visual references, not independent angle metrology','Physical scene registration is a separate gate','No candidate coefficients modified'])


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--mapping', type=Path, required=True) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping',type=Path,required=True);parser.add_argument('--poses',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args=parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():raise ValueError('Choose a new report path')
    # 값 준비/갱신: args, evaluate, json → result. 다음 사용: result.update(mapping=str(args.mapping), poses_file=str(args.poses)) 에 전달됩니다.
    result=evaluate(json.loads(args.mapping.read_text()),json.loads(args.poses.read_text()))
    result.update(mapping=str(args.mapping),poses_file=str(args.poses))
    # 계산 순서: json.dumps(result, indent=2) 와 '\n' → 더합니다.
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

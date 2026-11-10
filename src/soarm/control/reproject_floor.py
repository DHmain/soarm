# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Recompute archived contacts with a new display candidate; no hardware access."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .fit_display_mapping import DisplayCandidate
from .floor_clearance import fit_floor_plane, FloorClearance
from .floor_probe import lowest_bare_finger_point
from ..recording.generate_motion import SimulatorTeacher


# === 처리 단위: reproject ===
# 입력: document, candidate_data, model, data
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/reproject_floor.py, tests/test_reproject_floor.py
def reproject(document, candidate_data, model, data):
    # 값 준비/갱신: DisplayCandidate, candidate_data → candidate. 다음 사용: warning = candidate.range_warning(real) 에 전달됩니다.
    candidate = DisplayCandidate(candidate_data)
    # --- 반복 처리: ('calibration_sha256', 'motor_readback_sha256')에서 항목을 하나씩 받아 key에 넣습니다. ---
    for key in ('calibration_sha256', 'motor_readback_sha256'):
        # --- 조건 분기: document['metadata'].get(key) != candidate_data.get(key)를 만족할 때 아래 블록을 실행합니다. ---
        if document['metadata'].get(key) != candidate_data.get(key):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(f'Archived contact calibration mismatch: {key}')
    # 값 준비/갱신: copy, document → result. 다음 사용: for row in result['samples']: 에 전달됩니다.
    result = copy.deepcopy(document)
    # --- 반복 처리: result['samples']에서 항목을 하나씩 받아 row에 넣습니다. ---
    for row in result['samples']:
        # 값 준비/갱신: float, np, row → real. 다음 사용: warning = candidate.range_warning(real) 에 전달됩니다.
        real = np.asarray(row['real_pos'], float)
        # 값 준비/갱신: candidate, real → warning. 다음 사용: if warning: 에 전달됩니다.
        warning = candidate.range_warning(real)
        # --- 조건 분기: warning를 만족할 때 아래 블록을 실행합니다. ---
        if warning:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError(warning)
        # --- 조건 분기: row.get('diagnostic_warning')를 만족할 때 아래 블록을 실행합니다. ---
        if row.get('diagnostic_warning'):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Archived contact has diagnostic warning')
        # 값 준비/갱신: candidate, real → q. 다음 사용: row.update(lowest_bare_finger_point(model, data, q)) 에 전달됩니다.
        q = candidate.convert(real)
        # 값 준비/갱신: row → row['archived_point_base_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        row['archived_point_base_m'] = row['point_base_m']
        # 값 준비/갱신: row → row['archived_sim_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        row['archived_sim_rad'] = row['sim_rad']
        row.update(lowest_bare_finger_point(model, data, q))
        # 값 준비/갱신: q → row['sim_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        row['sim_rad'] = q.tolist()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → row['diagnostic_warning']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        row['diagnostic_warning'] = ''
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result['verified']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    result['verified'] = False
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result['scope']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    result['scope'] = 'archived_contacts_reprojected_not_new_physical_measurements'
    # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--contacts', type=Path, required=True) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contacts', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    # 값 준비/갱신: parser → args. 다음 사용: if args.output_dir.exists(): 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.output_dir.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output_dir.exists():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Choose a new output directory; original evidence is preserved')
    # 값 준비/갱신: args → raw. 다음 사용: result = reproject(document, json.loads(raw), task.model, task.data) 에 전달됩니다.
    raw = args.candidate.read_bytes()
    # 값 준비/갱신: args, json → document. 다음 사용: result = reproject(document, json.loads(raw), task.model, task.data) 에 전달됩니다.
    document = json.loads(args.contacts.read_text())
    # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: result = reproject(document, json.loads(raw), task.model, task.data) 에 전달됩니다.
    task = SimulatorTeacher(start_pose='zero')
    # 값 준비/갱신: document, json, raw, reproject, task → result. 다음 사용: result['metadata']['candidate'] = str(args.candidate) 에 전달됩니다.
    result = reproject(document, json.loads(raw), task.model, task.data)
    # 값 준비/갱신: args, str → result['metadata']['candidate']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    result['metadata']['candidate'] = str(args.candidate)
    # 값 준비/갱신: fit_floor_plane, result → plane. 다음 사용: plane.update(candidate=str(args.candidate), candidate_sha256=hashlib.sha256(raw).hexdigest(), source_file=str(args.contacts), source_sha256=hashlib.sha256(ar… 에 전달됩니다.
    plane = fit_floor_plane(result, padding_m=0.)
    plane.update(candidate=str(args.candidate), candidate_sha256=hashlib.sha256(raw).hexdigest(),
                 source_file=str(args.contacts), source_sha256=hashlib.sha256(args.contacts.read_bytes()).hexdigest(),
                 status='offline_reprojected_candidate_not_active_physical_verification_pending')
    FloorClearance(plane).check_candidate(args.candidate)
    # 값 준비/갱신: np, r, result → points. 다음 사용: for i in range(len(points)): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. result['samples']에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['point_base_m']를 계산하여 리스트에 순서대로 모읍니다.
    points = np.asarray([r['point_base_m'] for r in result['samples']])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → loo. 다음 사용: loo.append({'held_out_contact': i + 1, 'distance_m': float(points[i] @ np.asarray(fitted['normal']) + fitted['offset_m'])}) 에 전달됩니다.
    loo = []
    # --- 반복 처리: range(len(points))에서 항목을 하나씩 받아 i에 넣습니다. ---
    for i in range(len(points)):
        # 값 준비/갱신: copy, result → subset. 다음 사용: subset['samples'].pop(i) 에 전달됩니다.
        subset = copy.deepcopy(result)
        subset['samples'].pop(i)
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: fit_floor_plane, subset → fitted. 다음 사용: loo.append({'held_out_contact': i + 1, 'distance_m': float(points[i] @ np.asarray(fitted['normal']) + fitted['offset_m'])}) 에 전달됩니다.
            fitted = fit_floor_plane(subset)
            # 계산 순서: points[i] 와 np.asarray(fitted['normal']) → 행렬 곱을 계산합니다.
            # 계산 순서: points[i] @ np.asarray(fitted['normal']) 와 fitted['offset_m'] → 더합니다.
            # 계산 순서: i 와 1 → 더합니다.
            loo.append({'held_out_contact': i+1, 'distance_m': float(points[i] @ np.asarray(fitted['normal']) + fitted['offset_m'])})
        except ValueError as exc:
            # 계산 순서: i 와 1 → 더합니다.
            loo.append({'held_out_contact': i+1, 'error': str(exc)})
    # 값 준비/갱신: args, len, loo, plane, points → report. 다음 사용: for name, content in [('contacts.json', result), ('plane.json', plane), ('report.json', report)]: 에 전달됩니다.
    report = {'scope': 'offline_geometry_only_no_hardware_no_scene_activation',
              'command': f'PYTHONPATH=src python -m soarm.control.reproject_floor --contacts {args.contacts} --candidate {args.candidate} --output-dir {args.output_dir}',
              'contacts': len(points), 'max_residual_m': plane['max_residual_m'],
              'tilt_deg': plane['tilt_deg'], 'padding_m': 0., 'candidate_binding_checked': True,
              'leave_one_out': loo, 'independent_physical_validation': False,
              'motor_commands_sent': 0, 'active_profiles_modified': False,
              'limitations': ['Reuses archived operator contacts; not new measurements',
                              'Leave-one-out reuses the same contact set, not independent physical verification',
                              'Lowest-Z modeled surface assumes horizontal contact; mesh and mapping bias remain']}
    args.output_dir.mkdir(parents=True)
    # --- 반복 처리: [('contacts.json', result), ('plane.json', plane), ('report.json', report)]에서 항목을 하나씩 받아 (name, content)에 넣습니다. ---
    for name, content in [('contacts.json', result), ('plane.json', plane), ('report.json', report)]:
        # 계산 순서: json.dumps(content, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: args.output_dir 와 name → 나눕니다.
        (args.output_dir/name).write_text(json.dumps(content, indent=2)+'\n')
    print(json.dumps(report, indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

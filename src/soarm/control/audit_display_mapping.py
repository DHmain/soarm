# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline inverse/guard diagnostics only. Never imports or commands hardware."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import json
from pathlib import Path

import numpy as np
import mujoco

from .fit_display_mapping import DisplayCandidate
from .replay_hardware import ModelGuard
from ..recording.initial_pose import JOINT_NAMES
from ..recording.generate_motion import SimulatorTeacher


# === 처리 단위: diagnostic_guard ===
# 입력: mount_height_m, bare_fingers, fixture_xy_m
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/short_motor_test.py, src/soarm/control/web_controller.py, tests/test_fit_display_mapping.py
def diagnostic_guard(mount_height_m=0., bare_fingers=False, fixture_xy_m=None):
    """Local model hypothesis only; no upstream or hardware guard edits."""
    # --- 조건 분기: not np.isfinite(mount_height_m) or not 0 <= mount_height_m <= 0.1를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(mount_height_m) or not 0 <= mount_height_m <= .1:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Invalid mounting height')
    # --- 조건 분기: fixture_xy_m is not None를 만족할 때 아래 블록을 실행합니다. ---
    if fixture_xy_m is not None:
        # 값 준비/갱신: fixture_xy_m, float, np → size. 다음 사용: if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0) or (mount_height_m <= 0): 에 전달됩니다.
        size=np.asarray(fixture_xy_m,float)
        # --- 조건 분기: size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0) or (mount_height_m <= 0)를 만족할 때 아래 블록을 실행합니다. ---
        if size.shape!=(2,) or not np.isfinite(size).all() or np.any(size<=0) or mount_height_m<=0:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Fixture requires positive XY dimensions and thickness')
    # === 자료형/동작 묶음: DiagnosticTeacher; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
    class DiagnosticTeacher(SimulatorTeacher):
        # === 처리 단위: configure_scene_spec ===
        # 입력: self, spec (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py
        def configure_scene_spec(self, spec):
            super().configure_scene_spec(spec)
            # Compile static collision BVH at corrected positions, not just rendering.
            # --- 반복 처리: ['table', 'pick_riser', 'place_riser']에서 항목을 하나씩 받아 name에 넣습니다. ---
            for name in ['table','pick_riser','place_riser']:
                # 값 준비/갱신: mount_height_m → spec.geom(name).pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                spec.geom(name).pos[2] -= mount_height_m
            # 값 준비/갱신: mount_height_m → spec.body('box').pos[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            spec.body('box').pos[2] -= mount_height_m
            # --- 조건 분기: bare_fingers를 만족할 때 아래 블록을 실행합니다. ---
            if bare_fingers:
                # --- 반복 처리: ['fixed_pad', 'moving_pad']에서 항목을 하나씩 받아 name에 넣습니다. ---
                for name in ['fixed_pad','moving_pad']:
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → spec.geom(name).contype. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    spec.geom(name).contype=0;spec.geom(name).conaffinity=0;spec.geom(name).rgba[3]=0
            # --- 조건 분기: fixture_xy_m is not None를 만족할 때 아래 블록을 실행합니다. ---
            if fixture_xy_m is not None:
                # 계산 순서: mount_height_m 와 2 → 나눕니다.
                # 계산 순서: size[1] 와 2 → 나눕니다.
                # 계산 순서: size[0] 와 2 → 나눕니다.
                # 계산 순서: -mount_height_m 와 2 → 나눕니다.
                spec.worldbody.add_geom(name='real_mount_fixture',type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0,0,-mount_height_m/2],size=[size[0]/2,size[1]/2,mount_height_m/2],
                    rgba=[.3,.3,.3,1])
    # 값 준비/갱신: ModelGuard → guard. 다음 사용: guard.task = DiagnosticTeacher(start_pose='zero') 에 전달됩니다.
    guard=ModelGuard()
    # 값 준비/갱신: DiagnosticTeacher → guard.task. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    guard.task=DiagnosticTeacher(start_pose='zero')
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → guard.task.model.geom('cube').contype[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    guard.task.model.geom('cube').contype[:]=0
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → guard.task.model.geom('cube').conaffinity[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    guard.task.model.geom('cube').conaffinity[:]=0
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → guard.task.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    guard.task.branch_sign=None
    # --- 결과 반환: guard를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return guard


# === 처리 단위: inverse_for_audit ===
# 입력: candidate, simulated
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/preview_slow_motion.py, tests/test_fit_display_mapping.py
def inverse_for_audit(candidate, simulated):
    # 값 준비/갱신: float, np, simulated → q. 다음 사용: if q.shape != (6,) or not np.isfinite(q).all(): 에 전달됩니다.
    q = np.asarray(simulated, float)
    # --- 조건 분기: q.shape != (6,) or not np.isfinite(q).all()를 만족할 때 아래 블록을 실행합니다. ---
    if q.shape != (6,) or not np.isfinite(q).all():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Expected finite simulated pose')
    # 값 준비/갱신: candidate, np, q → real. 다음 사용: if candidate.range_warning(real): 에 전달됩니다.
    # 계산 순서: np.rad2deg(q) 와 candidate.offset → 뺍니다.
    # 계산 순서: np.rad2deg(q) - candidate.offset 와 candidate.scale → 나눕니다.
    real = (np.rad2deg(q) - candidate.offset) / candidate.scale
    # --- 조건 분기: candidate.range_warning(real)를 만족할 때 아래 블록을 실행합니다. ---
    if candidate.range_warning(real):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError(candidate.range_warning(real))
    # --- 결과 반환: real를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return real


# === 처리 단위: audit ===
# 입력: data, pairs, mount_height_m, bare_fingers, fixture_xy_m
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py
def audit(data, pairs, mount_height_m=0., bare_fingers=False, fixture_xy_m=None):
    # 값 준비/갱신: DisplayCandidate, data → candidate. 다음 사용: real = inverse_for_audit(candidate, q) 에 전달됩니다.
    candidate = DisplayCandidate(data)
    # 값 준비/갱신: bare_fingers, diagnostic_guard, fixture_xy_m, mount_height_m → make_guard. 다음 사용: bounds_guard = make_guard() 에 전달됩니다.
    make_guard=lambda: diagnostic_guard(mount_height_m,bare_fingers,fixture_xy_m)
    # 값 준비/갱신: make_guard → bounds_guard. 다음 사용: bounds = np.array([bounds_guard.task.model.joint(n).range for n in JOINT_NAMES]) 에 전달됩니다.
    bounds_guard = make_guard()
    # 값 준비/갱신: JOINT_NAMES, bounds_guard, n, np → bounds. 다음 사용: if np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
    #   마지막: bounds_guard.task.model.joint(n).range를 계산하여 리스트에 순서대로 모읍니다.
    bounds = np.array([bounds_guard.task.model.joint(n).range for n in JOINT_NAMES])
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → results. 다음 사용: results.append(record) 에 전달됩니다.
    results = []
    # --- 반복 처리: enumerate(pairs['paired_joint_samples'])에서 항목을 하나씩 받아 (index, row)에 넣습니다. ---
    for index, row in enumerate(pairs['paired_joint_samples']):
        # 값 준비/갱신: float, np, row → q. 다음 사용: real = inverse_for_audit(candidate, q) 에 전달됩니다.
        q = np.array(row['sim_rad'], float)
        # 값 준비/갱신: index, row → record. 다음 사용: record['roundtrip_error_rad'] = float(np.max(np.abs(candidate.convert(real) - q))) 에 전달됩니다.
        # 계산 순서: index 와 1 → 더합니다.
        record = {'sample':index+1, 'selected_joint':row['selected_joint_name']}
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: candidate, inverse_for_audit, q → real. 다음 사용: record['roundtrip_error_rad'] = float(np.max(np.abs(candidate.convert(real) - q))) 에 전달됩니다.
            real = inverse_for_audit(candidate, q)
            # 값 준비/갱신: candidate, float, np, q, real → record['roundtrip_error_rad']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: candidate.convert(real) 와 q → 뺍니다.
            record['roundtrip_error_rad'] = float(np.max(np.abs(candidate.convert(real)-q)))
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → record['inverse_within_observed_ranges']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            record['inverse_within_observed_ranges'] = True
        except ValueError as exc:
            record.update(inverse_within_observed_ranges=False, inverse_error=str(exc))
        # Independent captured postures do not define a safe transition between them.
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: make_guard → guard. 다음 사용: guard.check(q, 'offline_pose') 에 전달됩니다.
            guard = make_guard()
            guard.check(q, 'offline_pose')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → record['static_model_guard']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            record['static_model_guard'] = 'passed'
        except Exception as exc:
            record.update(static_model_guard='rejected', guard_error=f'{type(exc).__name__}: {exc}')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → paths. 다음 사용: paths.append({'delta_deg': sign * 0.5, 'result': 'passed_offline_only'}) 에 전달됩니다.
        paths = []
        # --- 조건 분기: record['static_model_guard'] == 'passed'를 만족할 때 아래 블록을 실행합니다. ---
        if record['static_model_guard'] == 'passed':
            # --- 반복 처리: [-1, 1]에서 항목을 하나씩 받아 sign에 넣습니다. ---
            for sign in [-1, 1]:
                # 값 준비/갱신: q → target. 다음 사용: target[row['selected_joint_index'] - 1] += sign * np.deg2rad(0.5) 에 전달됩니다.
                target = q.copy()
                # 값 준비/갱신: np, sign → target[row['selected_joint_index'] - 1]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                # 계산 순서: sign 와 np.deg2rad(0.5) → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: row['selected_joint_index'] 와 1 → 뺍니다.
                target[row['selected_joint_index']-1] += sign*np.deg2rad(.5)
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    inverse_for_audit(candidate, target)
                    # --- 조건 분기: np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1])를 만족할 때 아래 블록을 실행합니다. ---
                    if np.any(target<bounds[:,0]) or np.any(target>bounds[:,1]):
                        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                        raise ValueError('Target outside model limits')
                    # 값 준비/갱신: make_guard → guard. 다음 사용: guard.check(q, 'offline_pose') 에 전달됩니다.
                    guard = make_guard()
                    guard.check(q, 'offline_pose')
                    # Include actual intermediate states in collision/Jacobian checks.
                    # --- 반복 처리: np.linspace(0, 1, 11)[1:]에서 항목을 하나씩 받아 t에 넣습니다. ---
                    for t in np.linspace(0,1,11)[1:]:
                        # 계산 순서: target 와 q → 뺍니다.
                        # 계산 순서: t 와 target - q → 곱합니다 (배열이면 원소별 곱).
                        # 계산 순서: q 와 t * (target - q) → 더합니다.
                        guard.check(q+t*(target-q), 'offline_pose')
                    # 계산 순서: sign 와 0.5 → 곱합니다 (배열이면 원소별 곱).
                    paths.append({'delta_deg':sign*.5, 'result':'passed_offline_only'})
                except Exception as exc:
                    # 계산 순서: sign 와 0.5 → 곱합니다 (배열이면 원소별 곱).
                    paths.append({'delta_deg':sign*.5, 'result':'rejected', 'error':str(exc)})
        # 값 준비/갱신: paths → record['hypothetical_small_paths']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        record['hypothetical_small_paths'] = paths
        results.append(record)
    # --- 결과 반환: {'scope': 'offline_inverse_and_model_guard_diagnostics', 'hardware_commands_sent': 0, 'scene_hypothesis': {'mount_height_m': mount_height_m, 'bare_fingers': bare_fingers, 'frame…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['inverse_within_observed_ranges']를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['static_model_guard'] == 'passed'를 요청될 때 하나씩 생성합니다.
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   2. r['hypothetical_small_paths']에서 값을 꺼내 p에 대입합니다.
    #   마지막: p['result'] == 'passed_offline_only'를 요청될 때 하나씩 생성합니다.
    return {'scope':'offline_inverse_and_model_guard_diagnostics', 'hardware_commands_sent':0,
            'scene_hypothesis':{'mount_height_m':mount_height_m,'bare_fingers':bare_fingers,
                                'frame':'robot_base','tabletop_z_m':-mount_height_m,
                                'fixture_footprint_modeled':fixture_xy_m is not None,
                                'fixture_xy_m':fixture_xy_m,
                                'fixture_center_xy_m':[0,0] if fixture_xy_m is not None else None,
                                'static_collision_geometry':'configured before model compilation',
                                'teacher_box_and_risers':'retained provisional; lowered with table'},
            'verified_for_hardware':False, 'samples':results,
            'summary':{'samples':len(results),
                       'inverse_in_range':sum(r['inverse_within_observed_ranges'] for r in results),
                       'static_guard_passed':sum(r['static_model_guard']=='passed' for r in results),
                       'small_paths_passed':sum(p['result']=='passed_offline_only' for r in results for p in r['hypothetical_small_paths'])},
            'limitations':['Captured poses are not the current real pose',
                           'No physical scene registration or independent angle validation',
                           'No transitions between separate captures are approved',
                           'Offline paths are hypothetical; no motion or physics rollout executed']}


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--candidate', type=Path, required=True) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mount-height-m',type=float,default=0.)
    parser.add_argument('--bare-fingers',action='store_true')
    parser.add_argument('--fixture-xy-m',type=float,nargs=2)
    # 값 준비/갱신: parser → args. 다음 사용: if args.output.exists(): 에 전달됩니다.
    args=parser.parse_args()
    # --- 조건 분기: args.output.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if args.output.exists():raise ValueError('Choose a new output path')
    # 값 준비/갱신: args, json → data. 다음 사용: result = audit(data, pairs, args.mount_height_m, args.bare_fingers, args.fixture_xy_m) 에 전달됩니다.
    data=json.loads(args.candidate.read_text());pairs=json.loads(args.pairs.read_text())
    # 값 준비/갱신: args, audit, data, pairs → result. 다음 사용: result.update(candidate=str(args.candidate), pairs=str(args.pairs)) 에 전달됩니다.
    result=audit(data,pairs,args.mount_height_m,args.bare_fingers,args.fixture_xy_m)
    result.update(candidate=str(args.candidate),pairs=str(args.pairs))
    # 계산 순서: json.dumps(result, indent=2) 와 '\n' → 더합니다.
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2))


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

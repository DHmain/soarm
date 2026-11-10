# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Validate resets and contact-based pick/place without collecting training episodes."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import hashlib
import json
import sys
from pathlib import Path

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.pick_place import Task, ROOT
import mujoco
import numpy as np


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--repeats', type=int, default=3) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    # 값 준비/갱신: parser → args. 다음 사용: if args.repeats < 1: 에 전달됩니다.
    args = parser.parse_args()
    # --- 조건 분기: args.repeats < 1를 만족할 때 아래 블록을 실행합니다. ---
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    # 값 준비/갱신: Task → task. 다음 사용: initial = task.data.qpos.copy() 에 전달됩니다.
    task = Task()
    # 값 준비/갱신: task → initial. 다음 사용: assert np.array_equal(task.data.qpos, initial) 에 전달됩니다.
    initial = task.data.qpos.copy()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → results. 다음 사용: results.append(result) 에 전달됩니다.
    results = []
    # --- 반복 처리: range(args.repeats)에서 항목을 하나씩 받아 _에 넣습니다. ---
    for _ in range(args.repeats):
        task.reset()
        # 검증 기준: np.array_equal(task.data.qpos, initial)가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
        assert np.array_equal(task.data.qpos, initial)
        # 값 준비/갱신: task → result. 다음 사용: result['settled_cube'] = p.tolist() 에 전달됩니다.
        result = task.run()
        # A released cube must remain at the target after an additional second.
        # --- 반복 처리: range(500)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(500):
            mujoco.mj_step(task.model, task.data)
        # 값 준비/갱신: task → p. 다음 사용: result['settled_cube'] = p.tolist() 에 전달됩니다.
        p = task.data.body('cube').xpos
        # 값 준비/갱신: p → result['settled_cube']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        result['settled_cube'] = p.tolist()
        # 값 준비/갱신: float, np, task → result['settled_speed']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        result['settled_speed'] = float(np.linalg.norm(task.data.qvel[6:]))
        # 값 준비/갱신: abs, bool, np, p, result → result['success']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: p[2] 와 0.0425 → 뺍니다.
        # 계산 순서: p[:2] 와 [0.22, 0.09] → 뺍니다.
        result['success'] &= bool(np.linalg.norm(p[:2]-[0.22,0.09]) < 0.025 and abs(p[2]-0.0425)<0.008 and result['settled_speed'] < 0.01)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → result['reset_exact']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        result['reset_exact'] = True
        results.append(result)
    # 값 준비/갱신: ROOT, hashlib, p, str → vendor. 다음 사용: report = {'schema_version': 1, 'command': 'python scripts/preflight_pick_place.py --repeats ' + str(args.repeats), 'purpose': 'Validation rollouts only; no o… 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. (ROOT / 'SO-ARM100').rglob('*')에서 값을 꺼내 p에 대입합니다.
    #      p.is_file()가 참인 항목만 남깁니다.
    #   마지막: str(p.relative_to(ROOT))를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: ROOT 와 'SO-ARM100' → 나눕니다.
    vendor = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (ROOT/'SO-ARM100').rglob('*') if p.is_file()}
    # 값 준비/갱신: ROOT, json → baseline. 다음 사용: report = {'schema_version': 1, 'command': 'python scripts/preflight_pick_place.py --repeats ' + str(args.repeats), 'purpose': 'Validation rollouts only; no o… 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/preflight/vendor-before.json' → 나눕니다.
    baseline = json.loads((ROOT/'artifacts/preflight/vendor-before.json').read_text())
    # 값 준비/갱신: args, baseline, len, r, results, str, sum, vendor → report. 다음 사용: (out / 'pick-place.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['success']를 요청될 때 하나씩 생성합니다.
    report = {'schema_version':1, 'command':'python scripts/preflight_pick_place.py --repeats '+str(args.repeats),
              'purpose':'Validation rollouts only; no observation/action/video dataset saved',
              'successes':sum(r['success'] for r in results), 'trials':len(results),
              'vendor_unchanged':vendor==baseline, 'results':results,
              'limitations':['Fixed initial cube pose only; no randomization robustness claim',
                            'Project-only rubber contact pads and reduced gripper force; real hardware unverified',
                            'Interactive X11 viewer unavailable; offscreen render checked separately']}
    # 값 준비/갱신: ROOT → out. 다음 사용: (out / 'pick-place.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/preflight' → 나눕니다.
    out=ROOT/'artifacts/preflight';out.mkdir(parents=True,exist_ok=True)
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'pick-place.json' → 나눕니다.
    (out/'pick-place.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Success: {report['successes']}/{report['trials']}; vendor unchanged: {report['vendor_unchanged']}")
    # --- 조건 분기: report['successes'] != report['trials'] or not report['vendor_unchanged']를 만족할 때 아래 블록을 실행합니다. ---
    if report['successes'] != report['trials'] or not report['vendor_unchanged']:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise SystemExit(1)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

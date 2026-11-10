# === 파일 역할: 시뮬레이션과 실물 기준 자료의 오차 분석 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline bounded workspace search and guarded pick probes; never hardware IO.

Endpoint feasibility is reported separately from physical guarded motion.
Cube relocation is reset-only and diagnostic, never an admitted demonstration.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .adapted_teacher import RealConditionTeacher
from ..pick_place import ROOT
from ..recording.generate_motion import MotionRecorder
from ..control.floor_probe import bare_finger_surface_points


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--output', type=Path, required=True) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    # 값 준비/갱신: parser → args. 다음 사용: args.output.mkdir(parents=True, exist_ok=False) 에 전달됩니다.
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: report = {'created_at': datetime.now().isoformat(), 'hardware_connected': False, 'motor_commands_sent': 0, 'accepted_demonstrations': 0, 'scope': 'Bounded IK… 에 전달됩니다.
    task=RealConditionTeacher()
    # 값 준비/갱신: Path, __file__, args, datetime, hashlib, task → report. 다음 사용: report['endpoints'].append(row) 에 전달됩니다.
    report={'created_at':datetime.now().isoformat(), 'hardware_connected':False,
            'motor_commands_sent':0,'accepted_demonstrations':0,
            'scope':'Bounded IK endpoints then guarded physical pick probes; privileged teacher only',
            'floor_padding_m':task.floor.padding,'downward_orientation_preserved':True,
            'ctrlrange_rad':task.model.actuator_ctrlrange.tolist(),
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'command_context':f'PYTHONPATH=src python -m soarm.sim_to_real.review_workspace --output {args.output}',
            'endpoints':[], 'physical_probes':[]}
    # Include original x and low clearances that still leave >=20mm above cube.
    # --- 반복 처리: [0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32]에서 항목을 하나씩 받아 x에 넣습니다. ---
    for x in [.08,.10,.12,.14,.16,.18,.20,.22,.24,.26,.28,.30,.32]:
        # --- 반복 처리: [0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.068, 0.08, 0.1, 0.12, 0.16, 0.2]에서 항목을 하나씩 받아 z에 넣습니다. ---
        for z in [.025,.03,.035,.04,.05,.06,.068,.08,.10,.12,.16,.20]:
            task.reset()
            # 값 준비/갱신: x, z → row. 다음 사용: q = task.ik(np.array(row['target_m'])) 에 전달됩니다.
            row={'target_m':[x,0.,z]}
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: np, row, task → q. 다음 사용: row.update(ik_accepted=True, qpos_rad=q.tolist(), position_error_m=error, downward_error_rad=angle, strict_endpoint=bool(error <= 0.002 and angle <= 0.03)) 에 전달됩니다.
                q=task.ik(np.array(row['target_m']))
                # 값 준비/갱신: task → d. 다음 사용: mujoco.mj_forward(task.model, d) 에 전달됩니다.
                d=task.ik_data
                mujoco.mj_forward(task.model,d)
                # 값 준비/갱신: d, task → axis. 다음 사용: angle = float(np.arccos(np.clip(axis @ [0, 0, -1], -1, 1))) 에 전달됩니다.
                axis=d.site_xmat[task.orientation_site].reshape(3,3)[:,0]
                # 값 준비/갱신: d, float, np, row, task → error. 다음 사용: row.update(ik_accepted=True, qpos_rad=q.tolist(), position_error_m=error, downward_error_rad=angle, strict_endpoint=bool(error <= 0.002 and angle <= 0.03)) 에 전달됩니다.
                # 계산 순서: d.site_xpos[task.site] 와 row['target_m'] → 뺍니다.
                error=float(np.linalg.norm(d.site_xpos[task.site]-row['target_m']))
                # 값 준비/갱신: axis, float, np → angle. 다음 사용: row.update(ik_accepted=True, qpos_rad=q.tolist(), position_error_m=error, downward_error_rad=angle, strict_endpoint=bool(error <= 0.002 and angle <= 0.03)) 에 전달됩니다.
                # 계산 순서: axis 와 [0, 0, -1] → 행렬 곱을 계산합니다.
                angle=float(np.arccos(np.clip(axis@[0,0,-1],-1,1)))
                row.update(ik_accepted=True,qpos_rad=q.tolist(),position_error_m=error,
                           downward_error_rad=angle,
                           strict_endpoint=bool(error<=.002 and angle<=.03))
            except Exception as exc:row.update(ik_accepted=False,error=str(exc))
            report['endpoints'].append(row)
    # 값 준비/갱신: r, report → candidates. 다음 사용: candidates.sort(key=lambda r: (abs(r['target_m'][0] - 0.22), abs(r['target_m'][2] - 0.068))) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. report['endpoints']에서 값을 꺼내 r에 대입합니다.
    #      r.get('strict_endpoint')가 참인 항목만 남깁니다.
    #   마지막: r를 계산하여 리스트에 순서대로 모읍니다.
    candidates=[r for r in report['endpoints'] if r.get('strict_endpoint')]
    # 계산 순서: r['target_m'][2] 와 0.068 → 뺍니다.
    # 계산 순서: r['target_m'][0] 와 0.22 → 뺍니다.
    candidates.sort(key=lambda r:(abs(r['target_m'][0]-.22),abs(r['target_m'][2]-.068)))
    # Test original placement first if any strict solution; then distinct x's.
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → selected. 다음 사용: selected.append(row) 에 전달됩니다.
    selected=[];seen=set()
    # --- 반복 처리: candidates에서 항목을 하나씩 받아 row에 넣습니다. ---
    for row in candidates:
        # 값 준비/갱신: row → x. 다음 사용: if x not in seen: 에 전달됩니다.
        x=row['target_m'][0]
        # --- 조건 분기: x not in seen를 만족할 때 아래 블록을 실행합니다. ---
        if x not in seen: selected.append(row);seen.add(x)
        # --- 조건 분기: len(selected) >= 5를 만족할 때 아래 블록을 실행합니다. ---
        if len(selected)>=5:break
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: args.output 와 'report.json' → 나눕니다.
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # --- 반복 처리: enumerate(selected)에서 항목을 하나씩 받아 (index, row)에 넣습니다. ---
    for index,row in enumerate(selected):
        # 값 준비/갱신: RealConditionTeacher → task. 다음 사용: task.data.qpos[6:9] = [x, 0.0, task.table_z + 0.0125] 에 전달됩니다.
        task=RealConditionTeacher()
        # 값 준비/갱신: row → (x, _, z). 다음 사용: task.data.qpos[6:9] = [x, 0.0, task.table_z + 0.0125] 에 전달됩니다.
        x,_,z=row['target_m']
        # Reset-only placement change. Original baseline remains untouched.
        # 값 준비/갱신: task, x → task.data.qpos[6:9]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: task.table_z 와 0.0125 → 더합니다.
        task.data.qpos[6:9]=[x,0.,task.table_z+.0125]
        mujoco.mj_forward(task.model,task.data)
        task.check_contacts(task,'diagnostic_reset')
        # 값 준비/갱신: MotionRecorder → recorder. 다음 사용: probe.update(sim_time_s=float(task.data.time), trace=task.trace, cube_final_m=task.data.body('cube').xpos.tolist(), bare_grasp_plan=task.bare_grasp_plan, min… 에 전달됩니다.
        recorder=MotionRecorder();task.on_control=recorder.capture
        # 값 준비/갱신: row, task → probe. 다음 사용: probe['outcome'] = 'guarded_pick_completed' 에 전달됩니다.
        probe={'target_m':row['target_m'],'cube_reset_m':task.data.body('cube').xpos.tolist()}
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: probe.update(outcome='rejected', failed_phase=phase, error=str(exc)) 에 전달됩니다.
        phase='approach'
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: task → task.cube_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.cube_estimate=task.data.body('cube').xpos.copy()
            task.move('approach',[x,0,z],.8,6)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: probe.update(outcome='rejected', failed_phase=phase, error=str(exc)) 에 전달됩니다.
            phase='align';task.move('align',[x,0,z],.8,2)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: probe.update(outcome='rejected', failed_phase=phase, error=str(exc)) 에 전달됩니다.
            phase='descend';task.move('descend',[x,0,-.005],.8,6)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: probe.update(outcome='rejected', failed_phase=phase, error=str(exc)) 에 전달됩니다.
            phase='close';task.move('close',[x,0,-.005],-.15,10)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: probe.update(outcome='rejected', failed_phase=phase, error=str(exc)) 에 전달됩니다.
            phase='lift';task.move('lift',[x,0,max(z,.065)],-.15,4)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → probe['outcome']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            probe['outcome']='guarded_pick_completed'
        except Exception as exc:
            probe.update(outcome='rejected',failed_phase=phase,error=str(exc))
        probe.update(sim_time_s=float(task.data.time),trace=task.trace,
                     cube_final_m=task.data.body('cube').xpos.tolist(),bare_grasp_plan=task.bare_grasp_plan,
                     min_sigma=task.min_sigma,max_condition=task.max_condition,
                     frames=len(recorder.rows))
        # --- 조건 분기: recorder.rows를 만족할 때 아래 블록을 실행합니다. ---
        if recorder.rows:
            # 값 준비/갱신: mujoco, task → probe_data. 다음 사용: points, _ = bare_finger_surface_points(task.model, probe_data, q) 에 전달됩니다.
            probe_data=mujoco.MjData(task.model)
            # 값 준비/갱신: float → minimum. 다음 사용: minimum = min(minimum, float(np.min(points @ task.floor.normal + task.floor.offset))) 에 전달됩니다.
            minimum=float('inf')
            # --- 반복 처리: [r[1] for r in recorder.rows] + [task.data.qpos[:6].copy()]에서 항목을 하나씩 받아 q에 넣습니다. ---
            # 축약 반복 풀어 읽기:
            #   1. recorder.rows에서 값을 꺼내 r에 대입합니다.
            #   마지막: r[1]를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: [r[1] for r in recorder.rows] 와 [task.data.qpos[:6].copy()] → 더합니다.
            for q in [r[1] for r in recorder.rows]+[task.data.qpos[:6].copy()]:
                # 값 준비/갱신: bare_finger_surface_points, probe_data, q, task → (points, _). 다음 사용: minimum = min(minimum, float(np.min(points @ task.floor.normal + task.floor.offset))) 에 전달됩니다.
                points,_=bare_finger_surface_points(task.model,probe_data,q)
                # 값 준비/갱신: float, min, minimum, np, points, task → minimum. 다음 사용: probe['sampled_min_floor_clearance_m'] = minimum 에 전달됩니다.
                # 계산 순서: points 와 task.floor.normal → 행렬 곱을 계산합니다.
                # 계산 순서: points @ task.floor.normal 와 task.floor.offset → 더합니다.
                minimum=min(minimum,float(np.min(points@task.floor.normal+task.floor.offset)))
            # 값 준비/갱신: minimum → probe['sampled_min_floor_clearance_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            probe['sampled_min_floor_clearance_m']=minimum
            # 값 준비/갱신: float, max, r, recorder → probe['cube_max_z_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 축약 반복 풀어 읽기:
            #   1. recorder.rows에서 값을 꺼내 r에 대입합니다.
            #   마지막: float(r[5][2])를 요청될 때 하나씩 생성합니다.
            probe['cube_max_z_m']=max(float(r[5][2]) for r in recorder.rows)
        # --- 조건 분기: recorder.rows를 만족할 때 아래 블록을 실행합니다. ---
        if recorder.rows:recorder.save(args.output/f'probe_{index}_diagnostic.npz',task)
        report['physical_probes'].append(probe)
        # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: args.output 와 'report.json' → 나눕니다.
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        # 축약 반복 풀어 읽기:
        #   1. probe.items()에서 값을 꺼내 (k, v)에 대입합니다.
        #      k != 'trace'가 참인 항목만 남깁니다.
        #   마지막: k를 키, v를 값으로 딕셔너리에 저장합니다.
        print(json.dumps({k:v for k,v in probe.items() if k!='trace'}),flush=True)
    print(f"Strict endpoints: {len(candidates)}/{len(report['endpoints'])}; physical probes: {len(selected)}",flush=True)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

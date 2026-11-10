# === 파일 역할: 시뮬레이션과 실물 기준 자료의 오차 분석 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Render and physically test an isolated bare-finger/mount teacher variant."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from .adapted_teacher import RealConditionTeacher
from ..recording.generate_motion import SimulatorTeacher,MotionRecorder
from ..vision import Cameras
from ..pick_place import ROOT


# === 처리 단위: contact_diagnostic_callback ===
# 입력: original_after_step, contact_summary
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_contact_diagnostics.py
def contact_diagnostic_callback(original_after_step,contact_summary):
    # === 처리 단위: diagnose ===
    # 입력: task, phase
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/replay_real.py
    def diagnose(task,phase):
        # --- 조건 분기: original_after_step is not None를 만족할 때 아래 블록을 실행합니다. ---
        if original_after_step is not None:original_after_step(task,phase)
        # 값 준비/갱신: contact_summary, phase → summary. 다음 사용: summary['steps'] += 1 에 전달됩니다.
        summary=contact_summary.setdefault(phase,{'steps':0,'bilateral_cube_contact_steps':0,'pairs':[]})
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → summary['steps']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        summary['steps']+=1
        # 값 준비/갱신: task → cube. 다음 사용: if cube not in (contact.geom1, contact.geom2): 에 전달됩니다.
        cube=task.model.geom('cube').id
        # 값 준비/갱신: set → fingers. 다음 사용: fingers.add(body) 에 전달됩니다.
        fingers=set()
        # --- 반복 처리: task.data.contact에서 항목을 하나씩 받아 contact에 넣습니다. ---
        for contact in task.data.contact:
            # --- 조건 분기: cube not in (contact.geom1, contact.geom2)를 만족할 때 아래 블록을 실행합니다. ---
            if cube not in (contact.geom1,contact.geom2):continue
            # 값 준비/갱신: contact, cube → other. 다음 사용: body = task.model.body(task.model.geom_bodyid[other]).name 에 전달됩니다.
            other=contact.geom2 if contact.geom1==cube else contact.geom1
            # 값 준비/갱신: other, task → body. 다음 사용: if body not in ['gripper', 'moving_jaw_so101_v1']: 에 전달됩니다.
            body=task.model.body(task.model.geom_bodyid[other]).name
            # --- 조건 분기: body not in ['gripper', 'moving_jaw_so101_v1']를 만족할 때 아래 블록을 실행합니다. ---
            if body not in ['gripper','moving_jaw_so101_v1']:continue
            fingers.add(body)
            # --- 조건 분기: body not in summary['pairs']를 만족할 때 아래 블록을 실행합니다. ---
            if body not in summary['pairs']:summary['pairs'].append(body)
        # --- 조건 분기: len(fingers) == 2를 만족할 때 아래 블록을 실행합니다. ---
        if len(fingers)==2:summary['bilateral_cube_contact_steps']+=1
    # --- 결과 반환: diagnose를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return diagnose


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--output', type=Path, required=True) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--align-table-plane',action='store_true',help='Align isolated support geometry to reused captured plane; physical registration remains unverified')
    parser.add_argument('--box-delta',nargs=2,type=float,default=[.10,-.09],help='Experimental box XY offset from legacy .22,.09')
    parser.add_argument('--cube-size-mm',type=float,default=25.,help='Assumed cube side; mass/friction remain provisional')
    parser.add_argument('--start-pose',choices=['measured','real','zero'],default='measured')
    parser.add_argument('--candidate',type=Path,help='Experimental display candidate; must be paired with --floor')
    parser.add_argument('--floor',type=Path,help='Plane bound to the experimental candidate')
    parser.add_argument('--render-only',action='store_true')
    # 값 준비/갱신: parser → args. 다음 사용: if (args.candidate is None) != (args.floor is None): 에 전달됩니다.
    args=parser.parse_args();out=args.output
    # --- 조건 분기: (args.candidate is None) != (args.floor is None)를 만족할 때 아래 블록을 실행합니다. ---
    if (args.candidate is None)!=(args.floor is None):parser.error('--candidate and --floor must be supplied together')
    # --- 조건 분기: out.exists()를 만족할 때 아래 블록을 실행합니다. ---
    if out.exists():raise ValueError('Use a new output directory')
    out.mkdir(parents=True)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → preserved. 다음 사용: before = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in preserved} 에 전달됩니다.
    preserved=['scenes/cube_box.xml','context/simulation_start_pose.json','data/episodes/so101_floor_pilot50_20261104/pilot_manifest.json']
    # 값 준비/갱신: ROOT, hashlib, p, preserved → before. 다음 사용: report['originals_unchanged'] = all((hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in before.items())) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. preserved에서 값을 꺼내 p에 대입합니다.
    #   마지막: p를 키, hashlib.sha256((ROOT / p).read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: ROOT 와 p → 나눕니다.
    before={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in preserved}
    # 값 준비/갱신: ROOT, args, datetime, hashlib, out, p → report. 다음 사용: report['configuration'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [task.candidate_path, task.floor_path]} 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. ['src/soarm/sim_to_real/adapted_teacher.py', 'src/soarm/sim_to_real/validate_adapted_scene.py']에서 값을 꺼내 p에 대입합니다.
    #   마지막: p를 키, hashlib.sha256((ROOT / p).read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
    # 계산 순서: ROOT 와 p → 나눕니다.
    # 계산 순서: f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --start-pose {args.start_pose} --output {out}' 와 ' --render-only' if args.render_only else '' → 더합니다.
    # 계산 순서: f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --start-pose {args.start_pose} --output {out}' + (' --render-only' if args.render_only else '') 와 f' --candidate {args.candidate} --floor {args.floor}' if args.candidate else '' → 더합니다.
    # 계산 순서: f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --start-pose {args.start_pose} --output {out}' + (' --render-only' if args.render_only else '')… 와 f' --cube-size-mm {args.cube_size_mm} --box-delta {args.box_delta[0]} {args.box_delta[1]}' → 더합니다.
    # 계산 순서: f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --start-pose {args.start_pose} --output {out}' + (' --render-only' if args.render_only else '')… 와 ' --align-table-plane' if args.align_table_plane else '' → 더합니다.
    report={'created_at':datetime.now().isoformat(),'source':'privileged_simulator_teacher',
        'command_context':f'MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --start-pose {args.start_pose} --output {out}'+(' --render-only' if args.render_only else '')+(f' --candidate {args.candidate} --floor {args.floor}' if args.candidate else '')+f' --cube-size-mm {args.cube_size_mm} --box-delta {args.box_delta[0]} {args.box_delta[1]}'+(' --align-table-plane' if args.align_table_plane else ''),
        'implementation_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ['src/soarm/sim_to_real/adapted_teacher.py','src/soarm/sim_to_real/validate_adapted_scene.py']},
        'scope':'Isolated real-condition experiment; no USB, training or live detector',
        'hardware_connected':False,'motor_commands_sent':0,'start_pose':args.start_pose,
        'changes':['Added pads removed from compiled geometry','Mount100x100x10mm, table z=-.01 in base frame',
                   'Bare grasp reference -10.5mm local X; experimental model reference, not real TCP calibration',
                   'Cube support and provisional raised box support shifted with table',
                   'Front height interpreted relative to tabletop; shifted by -10mm',
                   'Actuator target ranges intersect calibrated real ranges; mechanical joint limits unchanged',
                   'Captured-plane clearance loaded from current configuration'],
        'unresolved':['Real camera intrinsics/extrinsics unmeasured','Historical dataset calibration not stored',
                      'Cube side is an explicit approximate assumption; mass/friction and box support remain provisional',
                      'Bare-finger grasp TCP/contact friction and camera housing/cables not calibrated'],
        'successful_trainable_episodes':0}
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task. 다음 사용: report['configuration'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [task.candidate_path, task.floor_path]} 에 전달됩니다.
    task=None;recorder=MotionRecorder()
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 값 준비/갱신: RealConditionTeacher, args → task. 다음 사용: report['configuration'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [task.candidate_path, task.floor_path]} 에 전달됩니다.
        # 계산 순서: args.cube_size_mm 와 1000 → 나눕니다.
        task=RealConditionTeacher(start_pose=args.start_pose,candidate_path=args.candidate,floor_path=args.floor,cube_size_m=args.cube_size_mm/1000,box_delta=args.box_delta,align_table_plane=args.align_table_plane)
        # 값 준비/갱신: hashlib, p, str, task → report['configuration']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. [task.candidate_path, task.floor_path]에서 값을 꺼내 p에 대입합니다.
        #   마지막: str(p)를 키, hashlib.sha256(p.read_bytes()).hexdigest()를 값으로 딕셔너리에 저장합니다.
        report['configuration']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [task.candidate_path,task.floor_path]}
        # 값 준비/갱신: args → report['assumed_cube_side_mm']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['assumed_cube_side_mm']=args.cube_size_mm
        # 값 준비/갱신: args → report['box_delta_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['box_delta_m']=args.box_delta
        # 값 준비/갱신: args → report['table_aligned_to_captured_plane']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['table_aligned_to_captured_plane']=args.align_table_plane
        # 값 준비/갱신: task → report['floor_padding_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['floor_padding_m']=task.floor.padding
        # 값 준비/갱신: any, float, i, n, range, task → report['geometry']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. ['fixed_pad', 'moving_pad']에서 값을 꺼내 n에 대입합니다.
        #      any((task.model.geom(i).name == n for i in range(task.model.ngeom)))가 참인 항목만 남깁니다.
        #   마지막: n를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. range(task.model.ngeom)에서 값을 꺼내 i에 대입합니다.
        #   마지막: task.model.geom(i).name == n를 요청될 때 하나씩 생성합니다.
        # 계산 순서: task.data.geom('table').xmat.reshape(3, 3)[:, 2] 와 task.model.geom('table').size[2] → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: task.data.geom('table').xpos 와 task.data.geom('table').xmat.reshape(3, 3)[:, 2] * task.model.geom('table').size[2] → 더합니다.
        report['geometry']={'table_top_z_m':float((task.data.geom('table').xpos+task.data.geom('table').xmat.reshape(3,3)[:,2]*task.model.geom('table').size[2])[2]),
            'cube_center_z_m':float(task.data.body('cube').xpos[2]),
            'box_floor_z_m':float(task.data.body('box').xpos[2]),
            'added_pad_geoms':[n for n in ['fixed_pad','moving_pad'] if any(task.model.geom(i).name==n for i in range(task.model.ngeom))]}
        # --- 반복 처리: [('legacy', SimulatorTeacher(start_pose='real' if args.start_pose == 'measured' else args.start_pose)), ('adapted', task)]에서 항목을 하나씩 받아 (name, obj)에 넣습니다. ---
        for name,obj in [('legacy',SimulatorTeacher(start_pose='real' if args.start_pose=='measured' else args.start_pose)),('adapted',task)]:
            # 값 준비/갱신: Cameras, obj → cams. 다음 사용: Image.fromarray(cams.rgb(camera)).save(out / f'{name}_{camera}.png') 에 전달됩니다.
            cams=Cameras(obj,width=640,height=480)
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
                for camera in ['front','wrist']:Image.fromarray(cams.rgb(camera)).save(out/f'{name}_{camera}.png')
            finally:cams.close()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['rendered']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['rendered']=True
        # --- 조건 분기: not args.render_only를 만족할 때 아래 블록을 실행합니다. ---
        if not args.render_only:
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → current_phase. 다음 사용: if current_phase[0] != phase: 에 전달됩니다.
            current_phase=[None]
            # === 처리 단위: capture ===
            # 입력: task, command, phase
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/teleop_mujoco.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/observer.py, src/soarm/perception/validate_positions.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_floor_probe.py, tests/test_reference_recording.py
            def capture(task,command,phase):
                recorder.capture(task,command,phase)
                # --- 조건 분기: current_phase[0] != phase를 만족할 때 아래 블록을 실행합니다. ---
                if current_phase[0]!=phase:
                    # 값 준비/갱신: phase → current_phase[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    current_phase[0]=phase
                    print(f'Phase {phase}: sim_time={task.data.time:.3f}s',flush=True)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → contact_summary. 다음 사용: task.after_step = contact_diagnostic_callback(task.after_step, contact_summary) 에 전달됩니다.
            contact_summary={}
            # 값 준비/갱신: contact_diagnostic_callback, contact_summary, task → task.after_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.after_step=contact_diagnostic_callback(task.after_step,contact_summary)
            # 값 준비/갱신: contact_summary → report['cube_finger_contacts']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['cube_finger_contacts']=contact_summary
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['contact_diagnostics_preserve_original_after_step_guard']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['contact_diagnostics_preserve_original_after_step_guard']=True
            # 값 준비/갱신: capture → task.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.on_control=capture
            # 값 준비/갱신: task → result. 다음 사용: if not result['success']: 에 전달됩니다.
            result=task.run();report['rollout']=result
            # --- 조건 분기: not result['success']를 만족할 때 아래 블록을 실행합니다. ---
            if not result['success']:raise RuntimeError('Physical cube-in-box success evaluator rejected rollout')
            # 값 준비/갱신: out, recorder, task → report['frames']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 계산 순서: out 와 'diagnostic_teacher_episode.npz' → 나눕니다.
            report['frames']=recorder.save(out/'diagnostic_teacher_episode.npz',task)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['outcome']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            report['outcome']='physical_teacher_success_diagnostic_only'
        else:report['outcome']='render_only'
    except Exception as exc:
        report.update(outcome='rejected',error=f'{type(exc).__name__}: {exc}')
        # --- 조건 분기: task is not None를 만족할 때 아래 블록을 실행합니다. ---
        if task is not None:
            report.update(trace=task.trace,sim_time_s=float(task.data.time),recorded_diagnostic_frames=len(recorder.rows),
                          qpos_rad=task.data.qpos[:6].tolist(),min_sigma=task.min_sigma,max_condition=task.max_condition)
            # 축약 반복 풀어 읽기:
            #   1. recorder.rows에서 값을 꺼내 r에 대입합니다.
            #   마지막: r[1]를 계산하여 리스트에 순서대로 모읍니다.
            # 축약 반복 풀어 읽기:
            #   1. recorder.rows에서 값을 꺼내 r에 대입합니다.
            #   마지막: r[3]를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: out 와 'rejected_diagnostic.npz' → 나눕니다.
            np.savez_compressed(out/'rejected_diagnostic.npz',
                state=np.array([r[1] for r in recorder.rows]),action=np.array([r[3] for r in recorder.rows]))
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: Cameras, task → cams. 다음 사용: Image.fromarray(cams.rgb(camera)).save(out / f'rejected_{camera}.png') 에 전달됩니다.
                cams=Cameras(task,width=640,height=480)
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
                    for camera in ['front','wrist']:Image.fromarray(cams.rgb(camera)).save(out/f'rejected_{camera}.png')
                finally:cams.close()
            except Exception as render_error:report['failure_render_error']=str(render_error)
    # 값 준비/갱신: ROOT, all, before, h, hashlib, p → report['originals_unchanged']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 축약 반복 풀어 읽기:
    #   1. before.items()에서 값을 꺼내 (p, h)에 대입합니다.
    #   마지막: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h를 요청될 때 하나씩 생성합니다.
    # 계산 순서: ROOT 와 p → 나눕니다.
    report['originals_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in before.items())
    # --- 조건 분기: task is not None를 만족할 때 아래 블록을 실행합니다. ---
    if task is not None:report['bare_grasp_plan']=task.bare_grasp_plan
    # 값 준비/갱신: before → report['preserved_source_hashes']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['preserved_source_hashes']=before
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: out 와 'report.json' → 나눕니다.
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # 축약 반복 풀어 읽기:
    #   1. report.items()에서 값을 꺼내 (k, v)에 대입합니다.
    #      k not in ['trace', 'rollout']가 참인 항목만 남깁니다.
    #   마지막: k를 키, v를 값으로 딕셔너리에 저장합니다.
    print(json.dumps({k:v for k,v in report.items() if k not in ['trace','rollout']},indent=2))
    # --- 조건 분기: report['outcome'] == 'rejected'를 만족할 때 아래 블록을 실행합니다. ---
    if report['outcome']=='rejected':raise SystemExit(1)


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

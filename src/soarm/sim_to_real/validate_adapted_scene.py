"""Render and physically test an isolated bare-finger/mount teacher variant."""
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


def contact_diagnostic_callback(original_after_step,contact_summary):
    def diagnose(task,phase):
        if original_after_step is not None:original_after_step(task,phase)
        summary=contact_summary.setdefault(phase,{'steps':0,'bilateral_cube_contact_steps':0,'pairs':[]})
        summary['steps']+=1
        cube=task.model.geom('cube').id
        fingers=set()
        for contact in task.data.contact:
            if cube not in (contact.geom1,contact.geom2):continue
            other=contact.geom2 if contact.geom1==cube else contact.geom1
            body=task.model.body(task.model.geom_bodyid[other]).name
            if body not in ['gripper','moving_jaw_so101_v1']:continue
            fingers.add(body)
            if body not in summary['pairs']:summary['pairs'].append(body)
        if len(fingers)==2:summary['bilateral_cube_contact_steps']+=1
    return diagnose


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--align-table-plane',action='store_true',help='Align isolated support geometry to reused captured plane; physical registration remains unverified')
    parser.add_argument('--box-delta',nargs=2,type=float,default=[.10,-.09],help='Experimental box XY offset from legacy .22,.09')
    parser.add_argument('--cube-size-mm',type=float,default=25.,help='Assumed cube side; mass/friction remain provisional')
    parser.add_argument('--start-pose',choices=['measured','real','zero'],default='measured')
    parser.add_argument('--candidate',type=Path,help='Experimental display candidate; must be paired with --floor')
    parser.add_argument('--floor',type=Path,help='Plane bound to the experimental candidate')
    parser.add_argument('--render-only',action='store_true')
    args=parser.parse_args();out=args.output
    if (args.candidate is None)!=(args.floor is None):parser.error('--candidate and --floor must be supplied together')
    if out.exists():raise ValueError('Use a new output directory')
    out.mkdir(parents=True)
    preserved=['scenes/cube_box.xml','context/simulation_start_pose.json','data/episodes/so101_floor_pilot50_20261104/pilot_manifest.json']
    before={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in preserved}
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
    task=None;recorder=MotionRecorder()
    try:
        task=RealConditionTeacher(start_pose=args.start_pose,candidate_path=args.candidate,floor_path=args.floor,cube_size_m=args.cube_size_mm/1000,box_delta=args.box_delta,align_table_plane=args.align_table_plane)
        report['configuration']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [task.candidate_path,task.floor_path]}
        report['assumed_cube_side_mm']=args.cube_size_mm
        report['box_delta_m']=args.box_delta
        report['table_aligned_to_captured_plane']=args.align_table_plane
        report['floor_padding_m']=task.floor.padding
        report['geometry']={'table_top_z_m':float((task.data.geom('table').xpos+task.data.geom('table').xmat.reshape(3,3)[:,2]*task.model.geom('table').size[2])[2]),
            'cube_center_z_m':float(task.data.body('cube').xpos[2]),
            'box_floor_z_m':float(task.data.body('box').xpos[2]),
            'added_pad_geoms':[n for n in ['fixed_pad','moving_pad'] if any(task.model.geom(i).name==n for i in range(task.model.ngeom))]}
        for name,obj in [('legacy',SimulatorTeacher(start_pose='real' if args.start_pose=='measured' else args.start_pose)),('adapted',task)]:
            cams=Cameras(obj,width=640,height=480)
            try:
                for camera in ['front','wrist']:Image.fromarray(cams.rgb(camera)).save(out/f'{name}_{camera}.png')
            finally:cams.close()
        report['rendered']=True
        if not args.render_only:
            current_phase=[None]
            def capture(task,command,phase):
                recorder.capture(task,command,phase)
                if current_phase[0]!=phase:
                    current_phase[0]=phase
                    print(f'Phase {phase}: sim_time={task.data.time:.3f}s',flush=True)
            contact_summary={}
            task.after_step=contact_diagnostic_callback(task.after_step,contact_summary)
            report['cube_finger_contacts']=contact_summary
            report['contact_diagnostics_preserve_original_after_step_guard']=True
            task.on_control=capture
            result=task.run();report['rollout']=result
            if not result['success']:raise RuntimeError('Physical cube-in-box success evaluator rejected rollout')
            report['frames']=recorder.save(out/'diagnostic_teacher_episode.npz',task)
            report['outcome']='physical_teacher_success_diagnostic_only'
        else:report['outcome']='render_only'
    except Exception as exc:
        report.update(outcome='rejected',error=f'{type(exc).__name__}: {exc}')
        if task is not None:
            report.update(trace=task.trace,sim_time_s=float(task.data.time),recorded_diagnostic_frames=len(recorder.rows),
                          qpos_rad=task.data.qpos[:6].tolist(),min_sigma=task.min_sigma,max_condition=task.max_condition)
            np.savez_compressed(out/'rejected_diagnostic.npz',
                state=np.array([r[1] for r in recorder.rows]),action=np.array([r[3] for r in recorder.rows]))
            try:
                cams=Cameras(task,width=640,height=480)
                try:
                    for camera in ['front','wrist']:Image.fromarray(cams.rgb(camera)).save(out/f'rejected_{camera}.png')
                finally:cams.close()
            except Exception as render_error:report['failure_render_error']=str(render_error)
    report['originals_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in before.items())
    if task is not None:report['bare_grasp_plan']=task.bare_grasp_plan
    report['preserved_source_hashes']=before
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['trace','rollout']},indent=2))
    if report['outcome']=='rejected':raise SystemExit(1)


if __name__=='__main__':main()

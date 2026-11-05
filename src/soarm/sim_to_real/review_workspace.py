"""Offline bounded workspace search and guarded pick probes; never hardware IO.

Endpoint feasibility is reported separately from physical guarded motion.
Cube relocation is reset-only and diagnostic, never an admitted demonstration.
"""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    task=RealConditionTeacher()
    report={'created_at':datetime.now().isoformat(), 'hardware_connected':False,
            'motor_commands_sent':0,'accepted_demonstrations':0,
            'scope':'Bounded IK endpoints then guarded physical pick probes; privileged teacher only',
            'floor_padding_m':task.floor.padding,'downward_orientation_preserved':True,
            'ctrlrange_rad':task.model.actuator_ctrlrange.tolist(),
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'command_context':f'PYTHONPATH=src python -m soarm.sim_to_real.review_workspace --output {args.output}',
            'endpoints':[], 'physical_probes':[]}
    # Include original x and low clearances that still leave >=20mm above cube.
    for x in [.08,.10,.12,.14,.16,.18,.20,.22,.24,.26,.28,.30,.32]:
        for z in [.025,.03,.035,.04,.05,.06,.068,.08,.10,.12,.16,.20]:
            task.reset()
            row={'target_m':[x,0.,z]}
            try:
                q=task.ik(np.array(row['target_m']))
                d=task.ik_data
                mujoco.mj_forward(task.model,d)
                axis=d.site_xmat[task.orientation_site].reshape(3,3)[:,0]
                error=float(np.linalg.norm(d.site_xpos[task.site]-row['target_m']))
                angle=float(np.arccos(np.clip(axis@[0,0,-1],-1,1)))
                row.update(ik_accepted=True,qpos_rad=q.tolist(),position_error_m=error,
                           downward_error_rad=angle,
                           strict_endpoint=bool(error<=.002 and angle<=.03))
            except Exception as exc:row.update(ik_accepted=False,error=str(exc))
            report['endpoints'].append(row)
    candidates=[r for r in report['endpoints'] if r.get('strict_endpoint')]
    candidates.sort(key=lambda r:(abs(r['target_m'][0]-.22),abs(r['target_m'][2]-.068)))
    # Test original placement first if any strict solution; then distinct x's.
    selected=[];seen=set()
    for row in candidates:
        x=row['target_m'][0]
        if x not in seen: selected.append(row);seen.add(x)
        if len(selected)>=5:break
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for index,row in enumerate(selected):
        task=RealConditionTeacher()
        x,_,z=row['target_m']
        # Reset-only placement change. Original baseline remains untouched.
        task.data.qpos[6:9]=[x,0.,task.table_z+.0125]
        mujoco.mj_forward(task.model,task.data)
        task.check_contacts(task,'diagnostic_reset')
        recorder=MotionRecorder();task.on_control=recorder.capture
        probe={'target_m':row['target_m'],'cube_reset_m':task.data.body('cube').xpos.tolist()}
        phase='approach'
        try:
            task.cube_estimate=task.data.body('cube').xpos.copy()
            task.move('approach',[x,0,z],.8,6)
            phase='align';task.move('align',[x,0,z],.8,2)
            phase='descend';task.move('descend',[x,0,-.005],.8,6)
            phase='close';task.move('close',[x,0,-.005],-.15,10)
            phase='lift';task.move('lift',[x,0,max(z,.065)],-.15,4)
            probe['outcome']='guarded_pick_completed'
        except Exception as exc:
            probe.update(outcome='rejected',failed_phase=phase,error=str(exc))
        probe.update(sim_time_s=float(task.data.time),trace=task.trace,
                     cube_final_m=task.data.body('cube').xpos.tolist(),bare_grasp_plan=task.bare_grasp_plan,
                     min_sigma=task.min_sigma,max_condition=task.max_condition,
                     frames=len(recorder.rows))
        if recorder.rows:
            probe_data=mujoco.MjData(task.model)
            minimum=float('inf')
            for q in [r[1] for r in recorder.rows]+[task.data.qpos[:6].copy()]:
                points,_=bare_finger_surface_points(task.model,probe_data,q)
                minimum=min(minimum,float(np.min(points@task.floor.normal+task.floor.offset)))
            probe['sampled_min_floor_clearance_m']=minimum
            probe['cube_max_z_m']=max(float(r[5][2]) for r in recorder.rows)
        if recorder.rows:recorder.save(args.output/f'probe_{index}_diagnostic.npz',task)
        report['physical_probes'].append(probe)
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in probe.items() if k!='trace'}),flush=True)
    print(f"Strict endpoints: {len(candidates)}/{len(report['endpoints'])}; physical probes: {len(selected)}",flush=True)


if __name__=='__main__':main()

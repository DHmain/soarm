"""Offline guarded kinematic preview from an archived pose. No hardware imports."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    source=ROOT/'artifacts/control/current_pose_recheck_20261105_121608.json'
    candidate=ROOT/'artifacts/control/2026-11-05-display-mapping-bare-gripper.json'
    q=np.deg2rad(json.loads(source.read_text())['sim_deg']);target=q.copy();target[0]+=np.deg2rad(.5)
    mapping=DisplayCandidate(json.loads(candidate.read_text()))
    # Smooth 4-second outward and 4-second return segments, checked before GUI.
    trajectory=[]
    for a,b in [(q,target),(target,q)]:
        for t in np.linspace(0,1,121):
            fraction=t*t*(3-2*t);trajectory.append(a+fraction*(b-a))
    guard=diagnostic_guard(.01,True,[.1,.1]);clearances=[]
    for pose in trajectory:
        inverse_for_audit(mapping,pose);guard.check(pose,'preview_only')
        clearances.append(guard.floor_clearance.check(guard.task.model,guard.task.data,pose))
    output=ROOT/'artifacts/control'/f'slow_sim_preview_{datetime.now():%Y%m%d_%H%M%S}.json'
    report={'mode':'simulation_only_kinematic_preview','source_pose':str(source.relative_to(ROOT)),
            'guard_passed':True,'sample_count':len(trajectory),'joint':'shoulder_pan',
            'delta_deg':.5,'outward_seconds':4,'return_seconds':4,
            'min_floor_clearance_m':min(clearances),'physics_steps':0,
            'hardware_connected':False,'motor_commands_sent':0,'gui_launched':False,
            'scope':'Archived pose, not current hardware; animation, not physical actuation or physics success'}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('Offline guards passed. Report:',output,flush=True)
    if args.check_only:return
    import mujoco.viewer
    task=guard.task
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        task.model.geom(name).rgba[3]=0
    # Keep world/geometry unchanged; camera simply frames the diagnostic model.
    try:
        with mujoco.viewer.launch_passive(task.model,task.data) as viewer:
            report['gui_launched']=True;output.write_text(json.dumps(report,indent=2)+'\n')
            viewer.cam.lookat[:]=[.17,0,.12];viewer.cam.distance=.65
            viewer.cam.azimuth=135;viewer.cam.elevation=-25
            start=time.monotonic()
            print('SIMULATION ONLY: 0.5deg pan out-and-return, 8sec per cycle. No robot connection.',flush=True)
            while viewer.is_running():
                phase=(time.monotonic()-start)%8
                t=phase/4 if phase<4 else (8-phase)/4
                pose=q+(t*t*(3-2*t))*(target-q)
                guard.check(pose,'preview_only')
                with viewer.lock():
                    task.data.qpos[:6]=pose;mujoco.mj_forward(task.model,task.data)
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'SIMULATION ONLY\nMotion\nHardware\nPhysics',
                    'Archived pose preview\nJoint 1: +0.5deg and return / 8sec\nDISCONNECTED; commands=0\nOFF; kinematic animation')])
                viewer.sync(state_only=True);time.sleep(1/30)
    finally:
        report['viewer_closed']=True;output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

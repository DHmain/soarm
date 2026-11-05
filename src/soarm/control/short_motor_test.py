"""Restricted +0.5 degree shoulder-pan and return; verified mapping required."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from .replay_hardware import JointMapping,execute
from .audit_display_mapping import diagnostic_guard
from .floor_clearance import FloorClearance
from .display_alignment import calibration_digest
from ..recording.initial_pose import JOINT_NAMES
from ..pick_place import ROOT,MotionRejected


def make_path(initial,delta_deg=.5):
    initial=np.asarray(initial,float)
    if initial.shape!=(6,) or not np.isfinite(initial).all():raise ValueError('Invalid initial pose')
    if delta_deg not in [.5,10.]:raise ValueError('Only authorized 0.5 or 10 degree pan tests supported')
    half=max(4.,2*delta_deg);duration=2*half
    times=np.arange(int(duration*30)+1)/30
    fraction=np.where(times<=half,times/half,(duration-times)/half)
    blend=fraction*fraction*(3-2*fraction)
    path=np.tile(initial,(len(times),1));path[:,0]+=np.deg2rad(delta_deg)*blend
    return path,times


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--delta-deg',type=float,choices=[.5,10.],default=.5)
    args=parser.parse_args()
    mapping_path=ROOT/'context/sim_to_real_mapping_commissioning.json'
    candidate_path=ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json'
    mapping=JointMapping(json.loads(mapping_path.read_text()))
    calibration=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
    mapping.require_verified(calibration,'my_follower_arm')
    floor=FloorClearance(json.loads((ROOT/'context/floor_plane_refit123.json').read_text()))
    floor.check_candidate(candidate_path)
    def make_guard():
        guard=diagnostic_guard(.01,True,[.1,.1]);guard.floor_clearance=floor;return guard
    report={'created_at':datetime.now().isoformat(),'mode':'execute_short_pan' if args.execute else 'read_only_preflight',
            'commands_sent':0,'motor_commands_sent':0,'hardware_connected':False,
            'feedback_samples':[],
            'mapping':str(mapping_path.relative_to(ROOT)),'floor':'context/floor_plane_refit123.json',
            'motion':f'joint1 +{args.delta_deg}deg over{max(4.,2*args.delta_deg)}s, then return; other targets fixed',
            'scope':'Limited commissioning test; not episode replay, trained policy or general hardware validation'}
    output=ROOT/'artifacts/control'/f'short_motor_test_{datetime.now():%Y%m%d_%H%M%S}.json'
    try:
        from serial.tools import list_ports
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
        ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
        port=ports.get('5B14111556')
        if not port:raise ValueError('Follower USB serial absent')
        robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,cameras={},disable_torque_on_disconnect=False))
        try:
            robot.bus.connect()
            if not robot.is_calibrated:raise MotionRejected('Calibration mismatch')
            if calibration_digest({n:asdict(v) for n,v in robot.bus.read_calibration().items()})!=mapping.data['motor_readback_sha256']:
                raise MotionRejected('Motor calibration digest mismatch')
            torque=robot.bus.sync_read('Torque_Enable',normalize=False)
            report['initial_torque']=torque
            if len(set(int(v) for v in torque.values()))!=1:
                raise MotionRejected('Mixed torque state; require all motors consistently ON or OFF')
            states=[]
            for _ in range(5):
                began=time.monotonic();obs=robot.get_observation()
                if time.monotonic()-began>.1:raise MotionRejected('Feedback timeout')
                real=np.array([obs[n+'.pos'] for n in JOINT_NAMES])
                report['latest_real_readback']=real.tolist()
                bad=np.flatnonzero((real<mapping.real_min)|(real>mapping.real_max))
                if len(bad):
                    report['out_of_range_joints']=[{'joint':JOINT_NAMES[i],'real':float(real[i]),
                        'range':[float(mapping.real_min[i]),float(mapping.real_max[i])]} for i in bad]
                states.append(mapping.inverse(real));time.sleep(.05)
            if np.max(np.ptp(states,axis=0))>np.deg2rad(.1):raise MotionRejected('Arm moving before test')
            initial=states[-1]
        finally:
            if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
        path,times=make_path(initial,args.delta_deg);guard=make_guard()
        for pose in path:mapping.forward(pose);guard.check(pose,'commissioning')
        report.update(preflight_passed=True,initial_sim_rad=initial.tolist(),trajectory_points=len(path))
        output.write_text(json.dumps(report,indent=2)+'\n')
        if args.execute:
            options=SimpleNamespace(calibration=calibration,robot_id='my_follower_arm',port=port,
                start_tolerance_rad=np.deg2rad(.1),tracking_tolerance_rad=np.deg2rad(1.),
                speed=1.,guard_factory=make_guard,registered_commissioning_scene=True)
            execute(options,mapping,path,path,times,np.full(len(path),'commissioning'),report)
            report['completed']=True
    except BaseException as exc:
        report.update(completed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        report['motor_commands_sent']=report['commands_sent']
        output.write_text(json.dumps(report,indent=2)+'\n')
        print('Report:',output,flush=True);print(json.dumps({k:v for k,v in report.items() if k!='feedback_samples'},indent=2),flush=True)
    if report.get('error'):raise SystemExit(1)


if __name__=='__main__':main()

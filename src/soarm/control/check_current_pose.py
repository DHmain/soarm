"""Read-only follower snapshot followed by offline hypothetical path checks."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
import argparse

import numpy as np
from .fit_display_mapping import DisplayCandidate
from .audit_display_mapping import diagnostic_guard, inverse_for_audit
from .display_alignment import calibration_digest
from ..recording.initial_pose import JOINT_NAMES
from ..pick_place import ROOT
from .floor_clearance import FloorClearance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'artifacts/control/2026-11-05-display-mapping-bare-gripper.json')
    parser.add_argument('--floor-plane',type=Path)
    args=parser.parse_args()
    candidate_path=args.candidate.resolve()
    floor=None
    if args.floor_plane:
        floor=FloorClearance(json.loads(args.floor_plane.read_text()))
        floor.check_candidate(candidate_path)
    from serial.tools import list_ports
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
    port=ports.get('5B14111556')
    if not port:raise RuntimeError('Follower USB absent')
    candidate=DisplayCandidate(json.loads(candidate_path.read_text()))
    cal=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
    robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    report={'checked_at':datetime.now().isoformat(),'port':port,'motor_commands_sent':0,
            'candidate':str(candidate_path.relative_to(ROOT)),'mode':'read_only_then_offline_audit','paths':[]}
    if floor:
        report['floor_plane']=str(args.floor_plane)
        report['floor_candidate_binding_checked']=True
    try:
        robot.bus.connect()
        report['calibration_matches_cache']=bool(robot.is_calibrated)
        candidate.check_context(cal,calibration_digest({n:asdict(v) for n,v in robot.bus.read_calibration().items()}))
        report['torque']=robot.bus.sync_read('Torque_Enable',normalize=False)
        report['operating_mode']=robot.bus.sync_read('Operating_Mode',normalize=False)
        values=[];durations=[]
        for _ in range(10):
            began=time.monotonic();obs=robot.get_observation()
            values.append([obs[n+'.pos'] for n in JOINT_NAMES]);durations.append(time.monotonic()-began);time.sleep(.05)
        report.update(samples=values,max_sample_drift=float(np.max(np.ptp(values,axis=0))),max_read_seconds=max(durations))
    finally:
        if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
    real=np.array(values[-1]);q=candidate.convert(real)
    report.update(real=real.tolist(),sim_deg=np.rad2deg(q).tolist(),capture_range_warning=candidate.range_warning(real))
    def make_guard():
        guard=diagnostic_guard(.01,True,[.1,.1])
        if floor is not None:guard.floor_clearance=floor
        return guard
    try:
        if not report['calibration_matches_cache'] or any(report['torque'].values()) or any(report['operating_mode'].values()):
            raise ValueError('Readback prerequisites failed')
        if report['max_sample_drift']>.5 or report['max_read_seconds']>.1:raise ValueError('Moving or delayed observation')
        guard=make_guard();guard.check(q,'offline_current');report['current_guard']='passed'
    except Exception as exc:
        report.update(current_guard='rejected',current_guard_error=str(exc))
    for i,name in enumerate(JOINT_NAMES):
        for sign in [-1,1]:
            path={'joint':name,'delta_sim_deg':sign*.5,'nominal_seconds_each_way':2.,'result':'rejected'}
            target=q.copy();target[i]+=np.deg2rad(sign*.5)
            try:
                if report['current_guard']!='passed':raise ValueError(report['current_guard_error'])
                guard=make_guard();guard.check(q,'offline_current');inverse_for_audit(candidate,q)
                for point in list(np.linspace(q,target,21))[1:]+list(np.linspace(target,q,21))[1:]:
                    inverse_for_audit(candidate,point);guard.check(point,'offline_current')
                path.update(result='passed_offline_only',target_real=inverse_for_audit(candidate,target).tolist())
            except Exception as exc:path['error']=str(exc)
            report['paths'].append(path)
    report['passing_paths']=sum(p['result']=='passed_offline_only' for p in report['paths'])
    report['limitations']=['Fixture centered assumption; physical scene registration pending','Display candidate not verified for hardware control','Snapshot valid only at measured time; no motion executed']
    output=ROOT/'artifacts/control'/f'current_pose_recheck_{datetime.now():%Y%m%d_%H%M%S}.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('Evidence:',output)
    print(json.dumps({k:report[k] for k in ['sim_deg','capture_range_warning','current_guard','passing_paths']},indent=2))
    if 'current_guard_error' in report:print(report['current_guard_error'])


if __name__=='__main__':main()

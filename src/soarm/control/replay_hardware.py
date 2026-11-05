"""Explicitly enabled SO101 hardware playback with mapping and model guards.

Default invocation never imports the hardware driver or opens a serial port.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..pick_place import MotionRejected
from ..recording.generate_motion import SimulatorTeacher
from ..recording.initial_pose import JOINT_NAMES


def load_episode(root, episode):
    root=Path(root)
    validation=json.loads((root/'validation_report.json').read_text())
    if validation.get('passed') is not True:
        raise ValueError('Dataset must have a passing validation report')
    manifests=[root.parent/'pilot_manifest.json',root.parent/'collection_manifest.json']
    manifest=next((json.loads(p.read_text()) for p in manifests if p.exists()),None)
    if not manifest or manifest.get('source')!='privileged_simulator_teacher' or 'rad' not in manifest.get('units',''):
        raise ValueError('Expected explicitly identified simulator-teacher radian data')
    box=manifest.get('box_xyz_m',manifest.get('box_xy_m'))
    if box is None or not np.allclose(np.asarray(box)[:2],[.32,0],atol=1e-6):
        raise ValueError('Dataset box layout differs from the registered guard model (0.32,0)')
    info=json.loads((root/'meta/info.json').read_text())
    if info['fps']!=30:raise ValueError('Expected a validated 30Hz simulation recording')
    if not 0<=episode<info['total_episodes']:
        raise ValueError('Episode index is outside dataset')
    expected=[name+'.pos' for name in JOINT_NAMES]
    for key in ['action','observation.state']:
        if info['features'][key]['names']!=expected:
            raise ValueError('Unexpected joint order')
    tables=[pq.read_table(p,columns=['action','observation.state','timestamp','frame_index'],
                          filters=[('episode_index','=',episode)])
            for p in sorted((root/'data').glob('**/*.parquet'))]
    d=pa.concat_tables(tables).sort_by('frame_index').to_pydict()
    action=np.asarray(d['action'],float);state=np.asarray(d['observation.state'],float)
    timestamps=np.asarray(d['timestamp'],float)
    with np.load(root/'simulation'/f'episode_{episode:06d}.npz',allow_pickle=False) as proof:
        phase=proof['phase'].copy()
        if not np.array_equal(action,proof['action']) or not np.array_equal(state,proof['state']):
            raise ValueError('Parquet differs from original simulation samples')
    if (action.shape!=state.shape or action.ndim!=2 or action.shape[1]!=6 or len(action)<2
            or not np.isfinite(action).all() or not np.isfinite(state).all()
            or not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps)>0)
            or not np.array_equal(d['frame_index'],np.arange(len(action))) or len(phase)!=len(action)):
        raise ValueError('Malformed episode')
    return state,action,timestamps,phase


class JointMapping:
    def __init__(self, data):
        self.data=data
        self.sign=np.asarray(data['arm_sign'],float)
        self.scale=np.asarray(data.get('arm_scale',[1.]*5),float)
        self.offset=np.asarray(data['arm_offset_deg'],float)
        self.real_min=np.asarray(data['real_min'],float)
        self.real_max=np.asarray(data['real_max'],float)
        self.sim_grip=np.asarray(data['gripper_sim_closed_open_rad'],float)
        self.real_grip=np.asarray(data['gripper_real_closed_open'],float)
        if (self.sign.shape!=(5,) or not np.isin(self.sign,[-1,1]).all()
                or self.scale.shape!=(5,) or not np.isfinite(self.scale).all() or np.any(self.scale<=0)
                or self.offset.shape!=(5,) or self.real_min.shape!=(6,) or self.real_max.shape!=(6,)
                or self.sim_grip.shape!=(2,) or self.real_grip.shape!=(2,)
                or not all(np.isfinite(a).all() for a in [self.offset,self.real_min,self.real_max,self.sim_grip,self.real_grip])
                or np.any(self.real_min>=self.real_max) or self.sim_grip[0]>=self.sim_grip[1]
                or self.real_grip[0]==self.real_grip[1]):
            raise ValueError('Mapping parameters are missing or invalid')

    def forward(self,q):
        q=np.asarray(q,float)
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Invalid simulator joint vector')
        if q[5]>self.sim_grip[1]+1e-7:raise MotionRejected('Gripper target exceeds calibrated opening')
        # Saturation is explicit for gripper over-close force targets only.
        fraction=np.clip((q[5]-self.sim_grip[0])/np.diff(self.sim_grip)[0],0,1)
        out=np.r_[self.sign*self.scale*np.rad2deg(q[:5])+self.offset,
                  self.real_grip[0]+fraction*np.diff(self.real_grip)[0]]
        if np.any(out<self.real_min) or np.any(out>self.real_max):
            raise MotionRejected('Mapped real target exceeds calibrated limits; arm targets are never clipped')
        return out

    def inverse(self,real):
        real=np.asarray(real,float)
        if real.shape!=(6,) or not np.isfinite(real).all():raise MotionRejected('Invalid hardware feedback')
        if np.any(real<self.real_min) or np.any(real>self.real_max):
            raise MotionRejected('Hardware feedback exceeds calibrated limits')
        fraction=(real[5]-self.real_grip[0])/np.diff(self.real_grip)[0]
        if not 0<=fraction<=1:raise MotionRejected('Gripper feedback outside measured aperture mapping')
        return np.r_[np.deg2rad((real[:5]-self.offset)/(self.sign*self.scale)),
                     self.sim_grip[0]+fraction*np.diff(self.sim_grip)[0]]

    def require_verified(self,calibration,robot_id):
        d=self.data
        if d.get('verified') is not True or d.get('robot_id')!=robot_id:
            raise ValueError('Hardware execution requires a verified mapping for this robot ID')
        calibration_sha=hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        if calibration_sha!=d.get('calibration_sha256'):
            raise ValueError('Mapping calibration hash does not match current calibration file')
        if not isinstance(d.get('evidence_file'),str) or not d['evidence_file']:
            raise ValueError('Measured mapping evidence_file is required')
        evidence=json.loads(Path(d['evidence_file']).read_text())
        if (evidence.get('source')!='measured_hardware' or evidence.get('calibration_sha256')!=calibration_sha
                or evidence.get('scene_registration_verified') is not True):
            raise ValueError('Measured joint/scene calibration evidence is required')
        samples=evidence.get('paired_joint_samples',[])
        if np.any(self.scale != 1.) or d.get('mapping_type')=='affine_v1':
            fit_ids=d.get('fit_sample_ids',[])
            ids=[s.get('sample_id') for s in samples]
            if (evidence.get('independent_validation') is not True or not fit_ids
                    or not all(isinstance(i,str) and i for i in ids)
                    or len(set(ids))!=len(ids) or set(fit_ids).intersection(ids)):
                raise ValueError('Affine mapping requires independent validation samples disjoint from fitting samples')
        if len(samples)<3:raise ValueError('Need at least three measured paired joint poses')
        simulated=np.asarray([s['sim_rad'] for s in samples],float)
        measured=np.asarray([s['real_pos'] for s in samples],float)
        predicted=np.array([self.forward(s) for s in simulated])
        if measured.shape!=predicted.shape or not np.isfinite(measured).all():raise ValueError('Invalid paired measurements')
        if np.any(np.ptp(measured,axis=0)<5):raise ValueError('Measured poses must span each joint (5 degrees / gripper units)')
        if np.any(np.abs(predicted-measured)>np.array([1.,1.,1.,1.,1.,2.])):
            raise ValueError('Mapping residual exceeds 1 degree / 2 gripper units')


class ModelGuard:
    def __init__(self):
        self.task=SimulatorTeacher(start_pose='zero')
        # Object truth is unknown during real replay; do not fabricate a cube pose.
        self.task.model.geom('cube').contype[:]=0
        self.task.model.geom('cube').conaffinity[:]=0
        self.task.branch_sign=None
        self.previous=None;self.phase=None;self.xy_anchor=None
        floor_path=Path(__file__).resolve().parents[3]/'context/floor_plane.json'
        self.floor_clearance=None
        if floor_path.exists():
            from .floor_clearance import FloorClearance
            self.floor_clearance=FloorClearance(json.loads(floor_path.read_text()))

    def check(self,q,phase):
        q=np.asarray(q,float);task=self.task
        # These are physical joint configurations, not MuJoCo servo targets.
        # XML ctrlrange is rounded more coarsely than the actual joint range.
        lo,hi=np.array([task.model.joint(n).range for n in JOINT_NAMES]).T
        if q.shape!=(6,) or not np.isfinite(q).all():
            raise MotionRejected('Malformed measured/commanded pose')
        outside=(q<lo-1e-7)|(q>hi+1e-7)
        if np.any(outside):
            j=int(np.flatnonzero(outside)[0])
            raise MotionRejected(f'{JOINT_NAMES[j]} exceeds model limits: '
                f'{q[j]:.8f} rad outside [{lo[j]:.8f}, {hi[j]:.8f}]')
        if self.previous is not None:
            task.guard_segment(self.previous[:5],q[:5])
            if self.floor_clearance is not None:
                count=max(1,int(np.ceil(np.max(np.abs(q-self.previous))/.005)))
                for point in np.linspace(self.previous,q,count+1):
                    self.floor_clearance.check(task.model,task.data,point)
        task.guard(q[:5]);task.data.qpos[:6]=q
        mujoco.mj_forward(task.model,task.data)
        if self.floor_clearance is not None:self.floor_clearance.check(task.model,task.data,q)
        task.check_contacts(task,phase)
        xy=task.data.site_xpos[task.site,:2].copy()
        if phase!=self.phase:self.xy_anchor=xy;self.phase=phase
        if phase in {'descend','lift','lower','retreat'} and np.linalg.norm(xy-self.xy_anchor)>task.VERTICAL_XY_TOL:
            raise MotionRejected('Vertical phase exceeded 2mm XY motion')
        self.previous=q.copy()


def execute(args,mapping,state,actions,timestamps,phases,report):
    mapping.require_verified(args.calibration,args.robot_id)
    if mapping.data.get('commissioning_only'):
        path=np.asarray(actions,float);initial=np.asarray(state[0],float)
        maximum=float(mapping.data.get('commissioning_max_pan_deg',.5))
        if maximum not in [.5,10.]:raise ValueError('Invalid commissioning amplitude scope')
        if (path.ndim!=2 or path.shape[1]!=6 or len(path)<2 or not np.isfinite(path).all()
                or not np.allclose(path[:,1:],initial[1:],atol=1e-10)
                or np.max(np.abs(path[:,0]-initial[0]))>np.deg2rad(maximum)+1e-10
                or not np.allclose(path[0],initial,atol=1e-10)
                or not np.allclose(path[-1],initial,atol=1e-10)
                or float(timestamps[-1]-timestamps[0])<max(8.,4*float(np.rad2deg(np.max(np.abs(path[:,0]-initial[0])))))-1e-8 or args.speed>1.):
            raise ValueError('Commissioning pan amplitude/duration exceeds authorized scope')
        if not getattr(args,'registered_commissioning_scene',False):
            raise ValueError('Commissioning requires bound floor and registered fixture guard')
    if args.calibration.name!=args.robot_id+'.json':raise ValueError('Calibration filename must match robot ID')
    # Hardware imports and serial access occur only after all offline checks.
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=args.port,id=args.robot_id,
        calibration_dir=args.calibration.parent,use_degrees=True,cameras={},
        disable_torque_on_disconnect=False,max_relative_target=None))
    guard_factory=getattr(args,'guard_factory',ModelGuard)
    actual_guard=guard_factory();command_guard=guard_factory()
    try:
        robot.bus.connect()  # handshake/read only: deliberately avoid auto-calibration/configure
        report['hardware_connected']=True
        report['hardware_was_connected']=True
        if not robot.is_calibrated:raise MotionRejected('Motor calibration does not match cached calibration')
        if mapping.data.get('motor_readback_sha256'):
            from dataclasses import asdict
            from .display_alignment import calibration_digest
            digest=calibration_digest({n:asdict(c) for n,c in robot.bus.read_calibration().items()})
            if digest!=mapping.data['motor_readback_sha256']:
                raise MotionRejected('Motor calibration changed since control mapping validation')
        modes=robot.bus.sync_read('Operating_Mode',normalize=False)
        if any(int(v)!=0 for v in modes.values()):raise MotionRejected('Motors must already be in position mode')
        def observe():
            began=time.monotonic()
            obs=robot.get_observation()
            if time.monotonic()-began>.1:raise MotionRejected('Hardware feedback older than 100ms')
            return np.array([float(obs[n+'.pos']) for n in JOINT_NAMES])
        first_real=observe();first=mapping.inverse(first_real)
        for _ in range(2):
            time.sleep(.05)
            next_real=observe();next_pose=mapping.inverse(next_real)
            if np.max(np.abs(next_pose[:5]-first[:5]))>.005:
                raise MotionRejected('Arm is moving before replay; no torque/goal commands sent')
            first_real=next_real;first=next_pose
        actual_guard.check(first,str(phases[0]));command_guard.check(first,str(phases[0]))
        if np.max(np.abs(first-state[0]))>args.start_tolerance_rad:
            raise MotionRejected('Current arm is not aligned with episode initial observation; automatic start jump refused')
        # Set current position as goal before torque enable; no posture jump.
        robot.send_action(dict(zip([n+'.pos' for n in JOINT_NAMES],first_real.tolist())))
        report['commands_sent']+=1
        report['initial_hold_command_sent']=True
        robot.bus.enable_torque()
        start=time.monotonic();last_command=first.copy();last_tick=start
        duration=float(timestamps[-1]-timestamps[0])/args.speed
        while True:
            tick=time.monotonic();elapsed=tick-start
            if elapsed>duration+1/30:break
            if tick-last_tick>.15:raise MotionRejected('Replay scheduling gap exceeded 150ms')
            source_time=min(timestamps[-1],timestamps[0]+elapsed*args.speed)
            index=int(np.clip(np.searchsorted(timestamps,source_time,side='right')-1,0,len(actions)-1))
            phase=str(phases[index]);observed=mapping.inverse(observe())
            if 'feedback_samples' in report:
                report['feedback_samples'].append({'elapsed_s':elapsed,'sim_rad':observed.tolist()})
            actual_guard.check(observed,phase)
            if np.max(np.abs(observed[:5]-last_command[:5]))>args.tracking_tolerance_rad:
                raise MotionRejected('Measured arm tracking error exceeded tolerance')
            goal=np.array([np.interp(source_time,timestamps,actions[:,j]) for j in range(6)])
            dt=max(tick-last_tick,1/30)
            if np.max(np.abs(goal-last_command))>.5*dt+.002:
                raise MotionRejected('Command rate exceeds 0.5 rad/s; no target clipping')
            actual_guard.task.guard_segment(observed[:5],goal[:5])
            command_guard.check(goal,phase)
            target=mapping.forward(goal)
            if time.monotonic()-tick>.1:raise MotionRejected('Control computation/feedback deadline exceeded')
            robot.send_action(dict(zip([n+'.pos' for n in JOINT_NAMES],target.tolist())))
            report['commands_sent']+=1;last_command=goal.copy();last_tick=tick
            time.sleep(max(0,1/30-(time.monotonic()-tick)))
        if 'feedback_samples' in report:
            final=mapping.inverse(observe());actual_guard.check(final,str(phases[-1]))
            report['final_measured_sim_rad']=final.tolist()
            report['final_target_error_rad']=np.abs(final-last_command).tolist()
            if np.max(np.abs(final-last_command))>args.tracking_tolerance_rad:
                raise MotionRejected('Final measured tracking error exceeded tolerance')
    finally:
        # Keep the last goal; torque-off could drop a gravity-loaded arm.
        # A physical stop/power control is still required at the workbench.
        if robot.bus.is_connected:robot.bus.disconnect(disable_torque=False)
        report['hardware_connected']=False
        report['torque_policy_on_exit']='last goal retained; torque not disabled automatically'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/episodes/so101_floor_pilot50_20261104/dataset'))
    parser.add_argument('--episode',type=int,default=0)
    parser.add_argument('--trajectory',choices=['state','action'],default='state',
                        help='Use actual simulated joint motion (default), or original actuator targets')
    parser.add_argument('--mapping',type=Path)
    parser.add_argument('--port',default='/dev/ttyACM1')
    parser.add_argument('--robot-id',default='my_follower_arm')
    parser.add_argument('--calibration',type=Path,default=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json')
    parser.add_argument('--speed',type=float,default=.25)
    parser.add_argument('--max-frames',type=int,default=150,help='0 selects full episode; default first 150 frames')
    parser.add_argument('--start-tolerance-rad',type=float,default=.05)
    parser.add_argument('--tracking-tolerance-rad',type=float,default=.08)
    parser.add_argument('--execute',action='store_true',help='Enable hardware only after verified mapping and full preflight')
    parser.add_argument('--report',type=Path,default=Path('artifacts/control')/f'sim_to_real_{datetime.now():%Y%m%d_%H%M%S}.json')
    args=parser.parse_args()
    if (not 0<args.speed<=1 or args.max_frames<0 or not 0<args.start_tolerance_rad<=.05
            or not 0<args.tracking_tolerance_rad<=.08):parser.error('Invalid speed/frame count/tolerances')
    report={'mode':'execute' if args.execute else 'dry_run','dataset':str(args.dataset),'episode':args.episode,
            'trajectory':args.trajectory,'hardware_connected':False,'hardware_was_connected':False,
            'commands_sent':0,'speed':args.speed,'completed':False}
    try:
        state,actions,timestamps,phases=load_episode(args.dataset,args.episode)
        if args.trajectory=='state':actions=state.copy()
        if args.max_frames:state,actions,timestamps,phases=(a[:args.max_frames] for a in [state,actions,timestamps,phases])
        mapping=JointMapping(json.loads(args.mapping.read_text())) if args.mapping else None
        measured_guard=ModelGuard();command_guard=ModelGuard()
        for index,(observed,goal,phase) in enumerate(zip(state,actions,phases)):
            report.update(preflight_frame=index,preflight_phase=str(phase),preflight_channel='observation.state')
            measured_guard.check(observed,str(phase))
            report['preflight_channel']='state_target' if args.trajectory=='state' else 'action'
            command_guard.check(goal,str(phase))
            if mapping is not None:mapping.forward(goal)
        report.update(preflight_passed=True,frames=len(actions),source_duration_s=float(timestamps[-1]-timestamps[0]),
                      mapping_loaded=mapping is not None,model_min_sigma=measured_guard.task.min_sigma,
                      model_max_condition=measured_guard.task.max_condition)
        if args.execute:
            if mapping is None:raise ValueError('--execute requires a measured mapping file')
            execute(args,mapping,state,actions,timestamps,phases,report)
        report['completed']=True
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as error:
        report['error']=f'{type(error).__name__}: {error}'
    except KeyboardInterrupt:
        report['error']='Interrupted: no further targets sent; last goal/torque retained'
    finally:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['completed']:raise SystemExit(1)


if __name__=='__main__':main()

"""Recorded-state animation only: no physics stepping, actions, or hardware IO."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .generate_motion import SimulatorTeacher
from .initial_pose import JOINT_NAMES


def load_episode(root, episode):
    root = Path(root)
    info = json.loads((root/'meta/info.json').read_text())
    if not 0 <= episode < info['total_episodes']:
        raise ValueError(f'Episode must be in [0, {info["total_episodes"]-1}]')
    names = info['features']['observation.state']['names']
    expected = [n+'.pos' for n in JOINT_NAMES]
    if set(names) != set(expected):
        raise ValueError('Dataset joint names do not match SO101')
    tables = [pq.read_table(p,columns=['observation.state','timestamp','frame_index'],
                           filters=[('episode_index','=',episode)])
              for p in sorted((root/'data').glob('**/*.parquet'))]
    if not tables:
        raise ValueError('No Parquet data files')
    table = pa.concat_tables(tables).sort_by('frame_index').to_pydict()
    states = np.asarray(table['observation.state'],dtype=float)
    timestamps = np.asarray(table['timestamp'],dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or len(states)<2:
        raise ValueError('Episode has insufficient or malformed states')
    if not np.isfinite(states).all() or not np.isfinite(timestamps).all():
        raise ValueError('Nonfinite recorded states/timestamps')
    if not np.array_equal(table['frame_index'],np.arange(len(states))):
        raise ValueError('Recorded frame indices are discontinuous')
    if not np.all(np.diff(timestamps)>0):
        raise ValueError('Recorded timestamps must increase')
    return states[:,[names.index(n) for n in expected]],timestamps,info


def convert_states(states, arm_units='degrees', gripper_open_deg=100.):
    """Explicit provisional coordinate interpretation, without bounds clipping."""
    states = np.asarray(states,dtype=float)
    if states.ndim!=2 or states.shape[1]!=6 or not np.isfinite(states).all():
        raise ValueError('Expected finite Nx6 observations')
    converted = states.copy()
    if arm_units == 'degrees':
        converted[:,:5] = np.deg2rad(states[:,:5])
    elif arm_units != 'radians':
        raise ValueError('Unknown arm unit')
    # Recorded SO follower gripper uses a 0–100 aperture; model closed=0.
    converted[:,5] = np.deg2rad(states[:,5]/100*gripper_open_deg)
    return converted


def display_frame(task, qpos, timestamp):
    """Forward kinematics only. Never integrate or apply recorded actions."""
    task.data.qpos[:6] = qpos
    task.data.qvel[:] = 0
    task.data.time = timestamp
    mujoco.mj_kinematics(task.model,task.data)
    mujoco.mj_comPos(task.model,task.data)
    mujoco.mj_camlight(task.model,task.data)


def diagnose(task, states, qpos, timestamps):
    lo,hi = task.model.actuator_ctrlrange.T
    outside = (qpos<lo)|(qpos>hi)
    excess = np.maximum(np.maximum(lo-qpos,qpos-hi),0.)
    return {'frames':len(qpos),'duration_s':float(timestamps[-1]-timestamps[0]),
            'first_recorded_state':states[0].tolist(),'first_model_qpos_rad':qpos[0].tolist(),
            'out_of_limit_frames':int(np.any(outside,axis=1).sum()),
            'out_of_limit_by_joint':dict(zip(JOINT_NAMES,outside.sum(0).astype(int).tolist())),
            'maximum_limit_excess_deg':dict(zip(JOINT_NAMES,np.rad2deg(excess.max(0)).tolist())),
            'source_states_sha256':hashlib.sha256(states.tobytes()).hexdigest(),
            'values_clipped':False,'physics_steps':0,'actions_applied':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('so101_task001_20261104_111247'))
    parser.add_argument('--episode',type=int,default=0)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--camera',choices=['free','front','wrist'],default='free')
    parser.add_argument('--arm-units',choices=['degrees','radians'],default='degrees')
    parser.add_argument('--gripper-open-deg',type=float,default=100.)
    parser.add_argument('--loop',action='store_true')
    parser.add_argument('--check',action='store_true',help='Verify all animation frames without opening a window')
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed<=0 or not 0<args.gripper_open_deg<=180:
        parser.error('Require positive finite speed and gripper-open-deg in (0,180]')
    task = SimulatorTeacher(start_pose='zero')
    for name in ['cube','pick_riser','place_riser','box_left','box_right','box_back','box_front']:
        task.model.geom(name).rgba[3] = 0.
    states,timestamps,info = load_episode(args.dataset,args.episode)
    qpos = convert_states(states,args.arm_units,args.gripper_open_deg)
    report = {'created_at':datetime.now().isoformat(),'dataset':str(args.dataset.resolve()),
              'episode':args.episode,'mode':'recorded_state_animation_NOT_physics_replay',
              'source_feature':'observation.state, not action',
              'arm_units_interpretation':args.arm_units,'gripper_open_model_deg':args.gripper_open_deg,
              'physical_coordinate_mapping_verified':False,'objects_hidden':True,
              'task_motion_guards':'Not a controller: recorded poses may violate limits/collide; no physics integration or trainable export',
              'diagnostics':diagnose(task,states,qpos,timestamps)}
    if args.check:
        for pose,timestamp in zip(qpos,timestamps):
            display_frame(task,pose,float(timestamp))
            if not np.array_equal(task.data.qpos[:6],pose) or not np.isfinite(task.data.site_xpos).all():
                raise RuntimeError('Forward-kinematic display mismatch')
        report['all_frames_display_checked'] = True
    else:
        import mujoco.viewer
        events = SimpleQueue()
        current_episode = args.episode
        frame = 0;playing = False;speed = args.speed;loop = args.loop
        visited = {current_episode}
        anchor_wall = time.monotonic();anchor_time = float(timestamps[0])
        with mujoco.viewer.launch_passive(task.model,task.data,key_callback=events.put) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [.17,0,.15];viewer.cam.distance=.72
                viewer.cam.azimuth=135;viewer.cam.elevation=-25
                if args.camera!='free':
                    viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid=task.model.camera(args.camera).id
            print('Recorded-state animation ready; physics OFF. SPACE play/pause; '
                  'LEFT/RIGHT step; HOME restart; N/P episode; UP/DOWN speed; L loop.',flush=True)
            while viewer.is_running():
                now = time.monotonic()
                while True:
                    try:key = events.get_nowait()
                    except Empty:break
                    if key==32:playing=not playing
                    elif key in (263,262):frame=int(np.clip(frame+(1 if key==262 else -1),0,len(qpos)-1));playing=False
                    elif key in (268,82):frame=0;playing=False
                    elif key in (265,264):speed=float(np.clip(speed*(2 if key==265 else .5),.125,8))
                    elif key==76:loop=not loop
                    elif key in (78,80):
                        next_episode=current_episode+(1 if key==78 else -1)
                        if 0<=next_episode<info['total_episodes']:
                            states,timestamps,info=load_episode(args.dataset,next_episode)
                            qpos=convert_states(states,args.arm_units,args.gripper_open_deg)
                            current_episode=next_episode;visited.add(current_episode);frame=0;playing=False
                    anchor_wall=now;anchor_time=float(timestamps[frame])
                if playing:
                    target=anchor_time+(now-anchor_wall)*speed
                    if target>timestamps[-1]+1/info['fps']:
                        if loop:frame=0;anchor_wall=now;anchor_time=float(timestamps[0])
                        else:frame=len(qpos)-1;playing=False
                    else:frame=int(np.clip(np.searchsorted(timestamps,target,side='right')-1,0,len(qpos)-1))
                display_frame(task,qpos[frame],float(timestamps[frame]))
                outside=bool(np.any(qpos[frame]<task.model.actuator_ctrlrange[:,0]) or np.any(qpos[frame]>task.model.actuator_ctrlrange[:,1]))
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'RECORDED STATE ANIMATION\nEpisode / frame\nPlayback\nModel limits\nControls',
                    f'Physics OFF | no motor commands\n{current_episode} / {frame+1} of {len(qpos)}\n'
                    f'{"PLAY" if playing else "PAUSED"} {speed:g}x | loop {loop}\n'
                    f'{"OUTSIDE (raw pose shown)" if outside else "in range; collisions not validated"}\n'
                    'SPACE play | arrows step/speed | N/P episode | HOME restart')])
                viewer.sync(state_only=True)
                time.sleep(1/60)
        report['episodes_viewed']=sorted(visited)
        report['last_episode']=current_episode;report['last_frame']=frame
        report['viewer_closed']=True
    output=args.report or Path('artifacts/control')/f'real_animation_{datetime.now():%Y%m%d_%H%M%S}_ep{args.episode:03d}.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Report: {output.resolve()}',flush=True)


if __name__=='__main__':
    main()

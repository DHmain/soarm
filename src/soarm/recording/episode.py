"""Synchronized, held-action 30Hz recording. Export only successful live-vision trials."""
import json
from pathlib import Path
import cv2
import numpy as np
from ..perception.observer import ENVIRONMENT_FEATURE_NAMES

PHASES=['approach','align','descend','close','lift','transfer','lower','release','retreat','settle']
JOINT_NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']

class EpisodeBuffer:
    def __init__(self,cameras,observer,width=160,height=120):
        self.cameras=cameras;self.observer=observer;self.width=width;self.height=height
        self.rows=[];self.held_steps=0;self.last_action=None

    def on_control(self,task,action,phase):
        timestamp=float(task.data.time)
        rgb={}
        for camera in ['front','wrist']:
            rgb[camera]=cv2.resize(self.cameras.rgb(camera),(self.width,self.height),interpolation=cv2.INTER_AREA)
            if task.data.time!=timestamp:raise RuntimeError('Physics advanced between camera frames')
        row={'observation.state':task.data.qpos[:6].astype(np.float32).copy(),
             'observation.environment_state':self.observer.features(timestamp),
             'observation.sim_timestamp':np.array([timestamp],np.float32),
             'observation.camera_timestamps':np.array([timestamp,timestamp],np.float32),
             'observation.phase':np.array([PHASES.index(phase)],np.int64),
             'action':np.asarray(action,np.float32).copy(),
             'observation.rgb_mean':np.concatenate([rgb['front'].mean((0,1)),rgb['wrist'].mean((0,1))]).astype(np.float32),
             'observation.images.front':rgb['front'],'observation.images.wrist':rgb['wrist'],
             'task':'Pick up the cube and place it inside the box'}
        self.rows.append(row);self.last_action=np.asarray(action).copy()

    def after_step(self,task,phase):
        if self.last_action is not None:
            if not np.array_equal(task.data.ctrl,self.last_action):raise RuntimeError('Action changed inside held control interval')
            self.held_steps+=1

    def validate(self):
        if len(self.rows)<2:raise ValueError('Not enough recorded frames')
        sim=np.array([float(r['observation.sim_timestamp'][0]) for r in self.rows])
        nominal=np.arange(len(sim))/30
        if not np.all(np.diff(sim)>0):raise ValueError('Nonmonotonic simulator timestamps')
        if np.max(np.abs(sim-nominal))>.00201:raise ValueError('30Hz sample clock deviates by more than one physics step')
        for row in self.rows:
            for key in ['observation.state','observation.environment_state','action']:
                if not np.isfinite(row[key]).all():raise ValueError(f'Nonfinite {key}')
            if not np.allclose(row['observation.camera_timestamps'],row['observation.sim_timestamp'][0],atol=1e-6):
                raise ValueError('Camera/state acquisition time mismatch')
        if self.held_steps<1:raise ValueError('Held-action verification was not exercised')
        return {'frames':len(sim),'nominal_fps':30,'physics_hz':500,'max_sampling_quantization_s':float(np.max(np.abs(sim-nominal))),
                'camera_state_sim_time_matched':True,'held_action_steps_verified':self.held_steps}

    def export(self,dataset,result):
        if getattr(self.observer,'source',None)!='official_ultralytics_cuda':
            raise ValueError('Fixture/replay observations cannot be exported as live-vision action demonstrations')
        if result.get('success') is not True:raise ValueError('Only successful episodes are admitted')
        validation=self.validate()
        for row in self.rows:dataset.add_frame(row)
        dataset.save_episode(parallel_encoding=False)
        return validation


def features(width=160,height=120):
    f={
      'observation.state':{'dtype':'float32','shape':(6,),'names':JOINT_NAMES},
      'action':{'dtype':'float32','shape':(6,),'names':JOINT_NAMES},
      'observation.environment_state':{'dtype':'float32','shape':(len(ENVIRONMENT_FEATURE_NAMES),),'names':ENVIRONMENT_FEATURE_NAMES},
      'observation.sim_timestamp':{'dtype':'float32','shape':(1,),'names':['sim_time_s']},
      'observation.camera_timestamps':{'dtype':'float32','shape':(2,),'names':['front_sim_s','wrist_sim_s']},
      'observation.rgb_mean':{'dtype':'float32','shape':(6,),'names':['front_r','front_g','front_b','wrist_r','wrist_g','wrist_b']},
      'observation.phase':{'dtype':'int64','shape':(1,),'names':['state_machine_phase']}}
    for camera in ['front','wrist']:
        f['observation.images.'+camera]={'dtype':'video','shape':(height,width,3),'names':['height','width','channels']}
    return f


def create_dataset(root,repo_id,width=160,height=120):
    from lerobot.datasets import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    return LeRobotDataset.create(repo_id=repo_id,root=Path(root),fps=30,features=features(width,height),
             robot_type='so101_simulation',use_videos=True,video_backend='pyav',image_writer_threads=2,
             encoder_threads=2,rgb_encoder=RGBEncoderConfig(vcodec='h264',crf=18,preset='fast'))

# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Synchronized, held-action 30Hz recording. Export only successful live-vision trials."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import cv2
import numpy as np
from ..perception.observer import ENVIRONMENT_FEATURE_NAMES

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → PHASES. 다음 사용: row = {'observation.state': task.data.qpos[:6].astype(np.float32).copy(), 'observation.environment_state': self.observer.features(timestamp), 'observation.si… 에 전달됩니다.
PHASES=['approach','align','descend','close','lift','transfer','lower','release','retreat','settle']
PHASES.append('grasp_hold')
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → JOINT_NAMES. 다음 사용: f = {'observation.state': {'dtype': 'float32', 'shape': (6,), 'names': JOINT_NAMES}, 'action': {'dtype': 'float32', 'shape': (6,), 'names': JOINT_NAMES}, 'ob… 에 전달됩니다.
JOINT_NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']

# === 자료형/동작 묶음: EpisodeBuffer; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class EpisodeBuffer:
    # === 처리 단위: __init__ ===
    # 입력: self, cameras, observer, width, height (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,cameras,observer,width=160,height=120):
        # 값 준비/갱신: cameras → self.cameras. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cameras=cameras;self.observer=observer;self.width=width;self.height=height
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.rows. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.rows=[];self.held_steps=0;self.last_action=None

    # === 처리 단위: on_control ===
    # 입력: self, task, action, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/pick_place.py, src/soarm/recording/check_api.py, tests/test_vision_recording.py
    def on_control(self,task,action,phase):
        # 값 준비/갱신: float, task → timestamp. 다음 사용: if task.data.time != timestamp: 에 전달됩니다.
        timestamp=float(task.data.time)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → rgb. 다음 사용: rgb[camera] = cv2.resize(self.cameras.rgb(camera), (self.width, self.height), interpolation=cv2.INTER_AREA) 에 전달됩니다.
        rgb={}
        # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
        for camera in ['front','wrist']:
            # 값 준비/갱신: camera, cv2, self → rgb[camera]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            rgb[camera]=cv2.resize(self.cameras.rgb(camera),(self.width,self.height),interpolation=cv2.INTER_AREA)
            # --- 조건 분기: task.data.time != timestamp를 만족할 때 아래 블록을 실행합니다. ---
            if task.data.time!=timestamp:raise RuntimeError('Physics advanced between camera frames')
        # 값 준비/갱신: PHASES, action, np, phase, rgb, self, task, timestamp → row. 다음 사용: self.rows.append(row) 에 전달됩니다.
        row={'observation.state':task.data.qpos[:6].astype(np.float32).copy(),
             'observation.environment_state':self.observer.features(timestamp),
             'observation.sim_timestamp':np.array([timestamp],np.float32),
             'observation.camera_timestamps':np.array([timestamp,timestamp],np.float32),
             'observation.phase':np.array([PHASES.index(phase)],np.int64),
             'action':np.asarray(action,np.float32).copy(),
             'observation.rgb_mean':np.concatenate([rgb['front'].mean((0,1)),rgb['wrist'].mean((0,1))]).astype(np.float32),
             'observation.images.front':rgb['front'],'observation.images.wrist':rgb['wrist'],
             'task':('Pick up the red cube and hold it above the support'
                     if getattr(task,'task_mode',None)=='cube_grasp'
                     else 'Pick up the cube and place it inside the box')}
        self.rows.append(row);self.last_action=np.asarray(action).copy()

    # === 처리 단위: after_step ===
    # 입력: self, task, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/validate_vision.py, src/soarm/pick_place.py, src/soarm/recording/check_api.py, src/soarm/recording/collect_reference.py, tests/test_reference_recording.py
    def after_step(self,task,phase):
        # --- 조건 분기: self.last_action is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.last_action is not None:
            # --- 조건 분기: not np.array_equal(task.data.ctrl, self.last_action)를 만족할 때 아래 블록을 실행합니다. ---
            if not np.array_equal(task.data.ctrl,self.last_action):raise RuntimeError('Action changed inside held control interval')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.held_steps. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.held_steps+=1

    # === 처리 단위: validate ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/check_api.py, src/soarm/recording/collect.py, src/soarm/recording/episode.py, src/soarm/recording/validate_dataset.py
    def validate(self):
        # --- 조건 분기: len(self.rows) < 2를 만족할 때 아래 블록을 실행합니다. ---
        if len(self.rows)<2:raise ValueError('Not enough recorded frames')
        # 값 준비/갱신: float, np, r, self → sim. 다음 사용: nominal = np.arange(len(sim)) / 30 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: float(r['observation.sim_timestamp'][0])를 계산하여 리스트에 순서대로 모읍니다.
        sim=np.array([float(r['observation.sim_timestamp'][0]) for r in self.rows])
        # 값 준비/갱신: len, np, sim → nominal. 다음 사용: if np.max(np.abs(sim - nominal)) > 0.00201: 에 전달됩니다.
        # 계산 순서: np.arange(len(sim)) 와 30 → 나눕니다.
        nominal=np.arange(len(sim))/30
        # --- 조건 분기: not np.all(np.diff(sim) > 0)를 만족할 때 아래 블록을 실행합니다. ---
        if not np.all(np.diff(sim)>0):raise ValueError('Nonmonotonic simulator timestamps')
        # --- 조건 분기: np.max(np.abs(sim - nominal)) > 0.00201를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: sim 와 nominal → 뺍니다.
        if np.max(np.abs(sim-nominal))>.00201:raise ValueError('30Hz sample clock deviates by more than one physics step')
        # --- 반복 처리: self.rows에서 항목을 하나씩 받아 row에 넣습니다. ---
        for row in self.rows:
            # --- 반복 처리: ['observation.state', 'observation.environment_state', 'action']에서 항목을 하나씩 받아 key에 넣습니다. ---
            for key in ['observation.state','observation.environment_state','action']:
                # --- 조건 분기: not np.isfinite(row[key]).all()를 만족할 때 아래 블록을 실행합니다. ---
                if not np.isfinite(row[key]).all():raise ValueError(f'Nonfinite {key}')
            # --- 조건 분기: not np.allclose(row['observation.camera_timestamps'], row['observation.sim_timestamp'][0], atol=1e-06)를 만족할 때 아래 블록을 실행합니다. ---
            if not np.allclose(row['observation.camera_timestamps'],row['observation.sim_timestamp'][0],atol=1e-6):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise ValueError('Camera/state acquisition time mismatch')
        # --- 조건 분기: self.held_steps < 1를 만족할 때 아래 블록을 실행합니다. ---
        if self.held_steps<1:raise ValueError('Held-action verification was not exercised')
        # --- 결과 반환: {'frames': len(sim), 'nominal_fps': 30, 'physics_hz': 500, 'max_sampling_quantization_s': float(np.max(np.abs(sim - nominal))), 'camera_state_sim_time_matched': True, 'held_acti…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: sim 와 nominal → 뺍니다.
        return {'frames':len(sim),'nominal_fps':30,'physics_hz':500,'max_sampling_quantization_s':float(np.max(np.abs(sim-nominal))),
                'camera_state_sim_time_matched':True,'held_action_steps_verified':self.held_steps}

    # === 처리 단위: export ===
    # 입력: self, dataset, result (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/check_api.py, src/soarm/recording/collect.py, src/soarm/recording/collect_reference.py, tests/test_vision_recording.py
    def export(self,dataset,result):
        # --- 조건 분기: getattr(self.observer, 'source', None) != 'official_ultralytics_cuda'를 만족할 때 아래 블록을 실행합니다. ---
        if getattr(self.observer,'source',None)!='official_ultralytics_cuda':
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Fixture/replay observations cannot be exported as live-vision action demonstrations')
        # --- 조건 분기: result.get('success') is not True를 만족할 때 아래 블록을 실행합니다. ---
        if result.get('success') is not True:raise ValueError('Only successful episodes are admitted')
        # 값 준비/갱신: self → validation. 다음 사용: return validation 에 전달됩니다.
        validation=self.validate()
        # --- 반복 처리: self.rows에서 항목을 하나씩 받아 row에 넣습니다. ---
        for row in self.rows:dataset.add_frame(row)
        dataset.save_episode(parallel_encoding=False)
        # --- 결과 반환: validation를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return validation


# === 처리 단위: features ===
# 입력: width, height
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/episode.py, tests/test_vision_recording.py
def features(width=160,height=120):
    # 값 준비/갱신: ENVIRONMENT_FEATURE_NAMES, JOINT_NAMES, len → f. 다음 사용: f['observation.images.' + camera] = {'dtype': 'video', 'shape': (height, width, 3), 'names': ['height', 'width', 'channels']} 에 전달됩니다.
    f={
      'observation.state':{'dtype':'float32','shape':(6,),'names':JOINT_NAMES},
      'action':{'dtype':'float32','shape':(6,),'names':JOINT_NAMES},
      'observation.environment_state':{'dtype':'float32','shape':(len(ENVIRONMENT_FEATURE_NAMES),),'names':ENVIRONMENT_FEATURE_NAMES},
      'observation.sim_timestamp':{'dtype':'float32','shape':(1,),'names':['sim_time_s']},
      'observation.camera_timestamps':{'dtype':'float32','shape':(2,),'names':['front_sim_s','wrist_sim_s']},
      'observation.rgb_mean':{'dtype':'float32','shape':(6,),'names':['front_r','front_g','front_b','wrist_r','wrist_g','wrist_b']},
      'observation.phase':{'dtype':'int64','shape':(1,),'names':['state_machine_phase']}}
    # --- 반복 처리: ['front', 'wrist']에서 항목을 하나씩 받아 camera에 넣습니다. ---
    for camera in ['front','wrist']:
        # 값 준비/갱신: height, width → f['observation.images.' + camera]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        f['observation.images.'+camera]={'dtype':'video','shape':(height,width,3),'names':['height','width','channels']}
    # --- 결과 반환: f를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return f


# === 처리 단위: create_dataset ===
# 입력: root, repo_id, width, height
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/check_api.py, src/soarm/recording/collect.py
def create_dataset(root,repo_id,width=160,height=120):
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    from lerobot.datasets import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    # --- 결과 반환: LeRobotDataset.create(repo_id=repo_id, root=Path(root), fps=30, features=features(width, height), robot_type='so101_simulation', use_videos=True, video_backend='pyav', image_wri…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return LeRobotDataset.create(repo_id=repo_id,root=Path(root),fps=30,features=features(width,height),
             robot_type='so101_simulation',use_videos=True,video_backend='pyav',image_writer_threads=2,
             encoder_threads=2,rgb_encoder=RGBEncoderConfig(vcodec='h264',crf=18,preset='fast'))

# === 파일 역할: 관측·동작 기록과 에피소드 파일 관리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Temporary synthetic serialization/clock check; never writes a training contract or real demonstrations."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import os
from pathlib import Path
import sys,tempfile,json
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
# 계산 순서: ROOT 와 'artifacts/environment/hf_datasets_cache' → 나눕니다.
os.environ.setdefault('HF_DATASETS_CACHE',str(ROOT/'artifacts/environment/hf_datasets_cache'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.pick_place import Task
from soarm.recording.episode import EpisodeBuffer,create_dataset
from soarm.recording.validate_dataset import validate
# === 자료형/동작 묶음: Fixture; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Fixture:
 # 값 준비/갱신: 코드에 적힌 리터럴 상수 → source. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
 source='unit_test_fixture'
 # === 처리 단위: features ===
 # 입력: self, t (self는 호출한 객체에 저장된 상태입니다.)
 # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/episode.py, tests/test_vision_recording.py
 def features(self,t):return np.zeros(14,np.float32)
# === 자료형/동작 묶음: Images; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Images:
 # === 처리 단위: __init__ ===
 # 입력: self, task (self는 호출한 객체에 저장된 상태입니다.)
 # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
 def __init__(self,task):self.task=task
 # === 처리 단위: rgb ===
 # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
 # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/episode.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py
 def rgb(self,camera):
  # 값 준비/갱신: int, round, self → v. 다음 사용: im[:] = [v + 20, 50, 100] 에 전달됩니다.
  # 계산 순서: self.task.data.time 와 100 → 곱합니다 (배열이면 원소별 곱).
  # 계산 순서: int(round(self.task.data.time * 100)) 와 255 → 나머지를 구합니다.
  v=int(round(self.task.data.time*100))%255
  # 값 준비/갱신: np → im. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
  im=np.zeros((48,64,3),np.uint8);im[:]=[v+20,50,100];return im
# --- 자원 범위: tempfile.TemporaryDirectory(prefix='soarm_recorder_')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
with tempfile.TemporaryDirectory(prefix='soarm_recorder_') as temp:
 # 값 준비/갱신: Path, temp → root. 다음 사용: report = validate(root, 'local/recording_api_test') 에 전달됩니다.
 # 계산 순서: Path(temp) 와 'dataset' → 나눕니다.
 root=Path(temp)/'dataset';dataset=create_dataset(root,'local/recording_api_test',64,48)
 # 값 준비/갱신: 코드에 적힌 리터럴 상수 → proofs. 다음 사용: proofs.append(buf.validate()) 에 전달됩니다.
 proofs=[]
 # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
 try:
  # --- 반복 처리: range(2)에서 항목을 하나씩 받아 ep에 넣습니다. ---
  for ep in range(2):
   # 값 준비/갱신: Task → task. 다음 사용: cmd, due = task.control_command(np.array([0.05, 0, 0, 0, 0, 0.1])) 에 전달됩니다.
   task=Task();task.control_fps=30;buf=EpisodeBuffer(Images(task),Fixture(),64,48)
   # --- 반복 처리: range(250)에서 항목을 하나씩 받아 _에 넣습니다. ---
   for _ in range(250):
    # 값 준비/갱신: np, task → (cmd, due). 다음 사용: if due: 에 전달됩니다.
    cmd,due=task.control_command(np.array([.05,0,0,0,0,.1]))
    # --- 조건 분기: due를 만족할 때 아래 블록을 실행합니다. ---
    if due:buf.on_control(task,cmd,'approach')
    # 값 준비/갱신: cmd → task.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    task.data.ctrl[:]=cmd;mujoco.mj_step(task.model,task.data);buf.after_step(task,'approach')
   proofs.append(buf.validate())
   # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
   try:buf.export(dataset,{'success':True});raise AssertionError('Fixture incorrectly exported')
   except ValueError as e:assert 'Fixture' in str(e)
   # API-only serialization test. No training contract is generated and all data is temporary.
   # --- 반복 처리: buf.rows에서 항목을 하나씩 받아 row에 넣습니다. ---
   for row in buf.rows:dataset.add_frame(row)
   dataset.save_episode(parallel_encoding=False)
 finally:dataset.finalize()
 # 값 준비/갱신: root, validate → report. 다음 사용: (ROOT / 'artifacts/control/recorder-api-test.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
 report=validate(root,'local/recording_api_test');report['scope']='Temporary synthetic recorder API test only, NOT a vision-controlled demonstration';report['proofs']=proofs
 # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
 # 계산 순서: ROOT 와 'artifacts/control/recorder-api-test.json' → 나눕니다.
 (ROOT/'artifacts/control/recorder-api-test.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))

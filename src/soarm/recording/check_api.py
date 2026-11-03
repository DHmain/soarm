"""Temporary synthetic serialization/clock check; never writes a training contract or real demonstrations."""
import os
from pathlib import Path
import sys,tempfile,json
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
os.environ.setdefault('HF_DATASETS_CACHE',str(ROOT/'artifacts/environment/hf_datasets_cache'))
from soarm.pick_place import Task
from soarm.recording.episode import EpisodeBuffer,create_dataset
from soarm.recording.validate_dataset import validate
class Fixture:
 source='unit_test_fixture'
 def features(self,t):return np.zeros(14,np.float32)
class Images:
 def __init__(self,task):self.task=task
 def rgb(self,camera):
  v=int(round(self.task.data.time*100))%255
  im=np.zeros((48,64,3),np.uint8);im[:]=[v+20,50,100];return im
with tempfile.TemporaryDirectory(prefix='soarm_recorder_') as temp:
 root=Path(temp)/'dataset';dataset=create_dataset(root,'local/recording_api_test',64,48)
 proofs=[]
 try:
  for ep in range(2):
   task=Task();task.control_fps=30;buf=EpisodeBuffer(Images(task),Fixture(),64,48)
   for _ in range(250):
    cmd,due=task.control_command(np.array([.05,0,0,0,0,.1]))
    if due:buf.on_control(task,cmd,'approach')
    task.data.ctrl[:]=cmd;mujoco.mj_step(task.model,task.data);buf.after_step(task,'approach')
   proofs.append(buf.validate())
   try:buf.export(dataset,{'success':True});raise AssertionError('Fixture incorrectly exported')
   except ValueError as e:assert 'Fixture' in str(e)
   # API-only serialization test. No training contract is generated and all data is temporary.
   for row in buf.rows:dataset.add_frame(row)
   dataset.save_episode(parallel_encoding=False)
 finally:dataset.finalize()
 report=validate(root,'local/recording_api_test');report['scope']='Temporary synthetic recorder API test only, NOT a vision-controlled demonstration';report['proofs']=proofs
 (ROOT/'artifacts/control/recorder-api-test.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))

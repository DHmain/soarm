import contextlib, io, json, runpy, time
from pathlib import Path
from unittest.mock import patch
import mujoco
import mujoco.viewer
import numpy as np
root=Path(__file__).resolve().parents[1]
original_step=mujoco.mj_step
stats={'steps':0,'finite':True,'commands_within_ctrlrange':True,'max_abs_qvel':0.0}
def step(model,data):
    original_step(model,data)
    stats['steps']+=1
    stats['finite'] &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    stats['commands_within_ctrlrange'] &= bool(((data.ctrl >= model.actuator_ctrlrange[:,0]) & (data.ctrl <= model.actuator_ctrlrange[:,1])).all())
    stats['max_abs_qvel']=max(stats['max_abs_qvel'],float(np.max(np.abs(data.qvel))))
class Viewer:
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def is_running(self): return True
    def sync(self): pass
out=io.StringIO()
with patch.object(mujoco.viewer,'launch_passive',return_value=Viewer()),patch.object(time,'sleep'),patch.object(mujoco,'mj_step',side_effect=step),contextlib.redirect_stdout(out):
    ns=runpy.run_path(str(root/'scripts/control_robot.py'))
(root/'artifacts/control/2026-11-03-headless.txt').write_text(out.getvalue())
stats['final_qpos']=ns['data'].qpos.tolist()
stats['mujoco_warning_counts']=ns['data'].warning.number.tolist()
stats['method']='Execute unchanged control_robot.py with viewer and sleep mocked; mj_step wrapped for numerical checks.'
stats['limitations']=['No GUI observation','No full per-pose tracking-error or oscillation acceptance threshold evaluated','Gripper open/close direction not visually verified']
(root/'artifacts/control/2026-11-03-headless.json').write_text(json.dumps(stats,indent=2)+'\n')
print(out.getvalue()); print(json.dumps(stats,indent=2))

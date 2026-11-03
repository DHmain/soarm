"""Render initial scene and final pick/place state, or show the initial scene in a GUI."""
import argparse
import os
import sys
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gui', action='store_true')
args=parser.parse_args()
if not args.gui:
    os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.pick_place import Task, ROOT
import mujoco
from PIL import Image

task=Task()
if args.gui:
    import time
    import mujoco.viewer
    with mujoco.viewer.launch_passive(task.model,task.data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(task.model,task.data)
            viewer.sync()
            time.sleep(task.model.opt.timestep)
else:
    out=ROOT/'artifacts/preflight';out.mkdir(parents=True,exist_ok=True)
    with mujoco.Renderer(task.model,256,256) as renderer:
        renderer.update_scene(task.data,camera='overview')
        Image.fromarray(renderer.render()).save(out/'initial.png')
        result=task.run()
        renderer.update_scene(task.data,camera='overview')
        Image.fromarray(renderer.render()).save(out/'placed.png')
    print('Rendered initial.png and placed.png; physical success:',result['success'])

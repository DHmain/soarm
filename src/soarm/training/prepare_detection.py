"""Generate official YOLO image/label dataset; no model training or hardware IO."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
sys.path.insert(0,str(ROOT/'src'))
from soarm.box_task import BoxTask
from soarm.vision import Cameras
import mujoco
import numpy as np
from PIL import Image


def configure_scene(task, rng, idx):
    task.cube_delta=rng.uniform([-.012,-.012],[.012,.012])
    task.box_delta=rng.uniform([-.01,-.008],[.01,.008])
    task.reset()
    # Clear, valid static poses: overhead observation and varied approach poses.
    if idx%4:
        xyz=np.r_[task.data.body('cube').xpos[:2]-[.025,0],rng.uniform(.06,.077)]
        task.data.qpos[:5]=task.ik(xyz)
        task.data.qpos[5]=rng.uniform(.5,1.)
    yaw=rng.uniform(-.3,.3)
    task.data.qpos[9:13]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    task.model.light_diffuse[0]=rng.uniform(.55,1.,3)
    task.model.geom('table').rgba[:3]=rng.uniform(.25,.55,3)
    mujoco.mj_forward(task.model,task.data)


def generate(root, scenes, seed):
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    task=BoxTask()
    cameras=Cameras(task)
    manifest=[]
    order=np.random.default_rng(seed+991).permutation(scenes)
    split_by_scene={int(idx): ("train" if rank<round(.7*scenes) else ("val" if rank<round(.9*scenes) else "test")) for rank,idx in enumerate(order)}
    try:
        for idx in range(scenes):
            # Split by scene ID: two views of one scene never leak across splits.
            split=split_by_scene[idx]
            configure_scene(task,rng,idx)
            for cam in ['front','wrist']:
                name=f'{idx:05d}_{cam}'
                imgdir=root/'images'/split;labeldir=root/'labels'/split
                imgdir.mkdir(parents=True,exist_ok=True);labeldir.mkdir(parents=True,exist_ok=True)
                rgb=cameras.rgb(cam);labels=cameras.labels(cam)
                Image.fromarray(rgb).save(imgdir/(name+'.jpg'),quality=95)
                (labeldir/(name+'.txt')).write_text(''.join(' '.join(map(str,row))+'\n' for row in labels))
                manifest.append({'scene':idx,'camera':cam,'split':split,'classes':[int(x[0]) for x in labels]})
            if idx%25==0:print(f'rendered {idx+1}/{scenes} scenes',flush=True)
    finally:cameras.close()
    (root/'dataset.yaml').write_text(f'path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cube\n  1: box\n')
    report={'seed':seed,'scenes':scenes,'images':len(manifest),'image_size':[320,240],
            'class_counts':{str(c):sum(c in x['classes'] for x in manifest) for c in [0,1]},
            'split_counts':{s:sum(x['split']==s for x in manifest) for s in ['train','val','test']},
            'labels':'Visible MuJoCo segmentation geometry, minimum 12 pixels; teacher labels only',
            'camera_mount':'provisional local-frame mapping; not calibrated real mount',
            'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/soarm/pick_place.py',ROOT/'src/soarm/vision.py']},
            'split_method':'seeded scene permutation independent of camera pose schedule',
            'model_hash':hashlib.sha256((ROOT/'scenes/cube_box.xml').read_bytes()).hexdigest(),
            'samples':manifest}
    (root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='samples'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenes',type=int,default=300);p.add_argument('--seed',type=int,default=101);p.add_argument('--root',type=Path,default=ROOT/'data/detection/cube_box_v1');a=p.parse_args()
    if a.scenes<10:p.error('At least 10 scenes required for grouped train/val/test split')
    if (a.root/'manifest.json').exists():p.error('Dataset already exists; use another --root to preserve split/version')
    generate(a.root,a.scenes,a.seed)

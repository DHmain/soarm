"""Live CUDA YOLO + simulated RGB-D position estimate in a static scene. No robot rollout."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
from soarm.perception.detector import YoloDetector
from soarm.perception.geometry import PositionEstimator,GeometryConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    p.add_argument('--camera',choices=['front','wrist','both'],default='both')
    p.add_argument('--pose',choices=['initial','approach'],default='approach')
    p.add_argument('--confidence',type=float,default=.25)
    a=p.parse_args()
    if not 0<a.confidence<1:p.error('confidence must be between 0 and 1')
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    detector=YoloDetector(a.weights,a.confidence)
    from soarm.box_task import BoxTask
    from soarm.vision import Cameras
    from PIL import Image,ImageDraw
    import mujoco
    task=BoxTask()
    if a.pose=='approach':
        # Set initial render pose only, not physics motion or a vision-control action.
        task.data.qpos[:5]=task.ik([.195,0,.07]);task.data.qpos[5]=.8
        mujoco.mj_forward(task.model,task.data)
    cameras=Cameras(task);estimator=PositionEstimator(GeometryConfig(confidence_threshold=a.confidence))
    out=ROOT/'artifacts/perception'/datetime.datetime.now().strftime('live_positions_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    report={'mode':'live_cuda_yolo_simulated_rgbd','checkpoint_sha256':detector.sha256,'initial_pose':a.pose,
            'robot_rollout':False,'results':[]}
    try:
        for camera in (['front','wrist'] if a.camera=='both' else [a.camera]):
            frame=cameras.capture(camera);detections=detector(frame.rgb)
            result=estimator.estimate(frame,detections);report['results'].append(result)
            image=Image.fromarray(frame.rgb);draw=ImageDraw.Draw(image)
            for d in detections:draw.rectangle(d.xyxy,outline='yellow',width=1)
            for name,pose in result['poses'].items():
                uv=frame.project([pose['center_world']])[0];u,v=map(float,uv)
                draw.ellipse([u-3,v-3,u+3,v+3],fill='white')
                draw.text((u+4,v),name,fill='white')
            image.save(out/(camera+'.png'))
    finally:cameras.close()
    (out/'positions.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if any(r['status']!='valid' for r in report['results']):raise SystemExit(1)

if __name__=='__main__':main()

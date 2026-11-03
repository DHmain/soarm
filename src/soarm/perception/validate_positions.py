"""Validate static RGB-D positions using live GPU YOLO or exact-image cached GPU detections.

Object truth is read only by this evaluator after estimation, never by PositionEstimator.
No physics rollout, action collection or hardware motion is performed.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
from soarm.training.prepare_detection import configure_scene
from soarm.box_task import BoxTask
from soarm.vision import Cameras
from soarm.perception.geometry import Detection,PositionEstimator,square_yaw
import numpy as np
from PIL import Image,ImageDraw


def cached_detections(path,width,height):
    # No confidence was saved by the earlier predict(save_txt=True) run.
    if not path.exists():return []
    result=[]
    for row in path.read_text().splitlines():
        values=list(map(float,row.split()))
        if len(values) not in (5,6) or values[0] not in (0,1):raise ValueError('Invalid cached YOLO label')
        cls,cx,cy,w,h=values[:5]
        xyxy=((cx-w/2)*width,(cy-h/2)*height,(cx+w/2)*width,(cy+h/2)*height)
        result.append(Detection(['cube','box'][int(cls)],xyxy,values[5] if len(values)==6 else None,'cached_official_gpu_prediction'))
    return result


def summarize(records,xy_limit,z_limit):
    groups={}
    for camera,label in [('front','cube'),('front','box'),('wrist','cube')]:
        selected=[r for r in records if r['camera']==camera and label in r['expected_classes']]
        measured=[r['errors'][label] for r in selected if label in r['errors']]
        passed=[e for e in measured if e['xy_m']<=xy_limit and e['z_m']<=z_limit]
        groups[f'{camera}_{label}']={'expected':len(selected),'estimated':len(measured),'within_tolerance':len(passed),
            'max_xy_m':max((e['xy_m'] for e in measured),default=None),
            'mean_3d_m':float(np.mean([e['xyz_m'] for e in measured])) if measured else None,
            'max_3d_m':max((e['xyz_m'] for e in measured),default=None),
            'max_z_m':max((e['z_m'] for e in measured),default=None),
            'max_yaw_deg_mod90':max((e['yaw_deg_mod90'] for e in measured),default=None),
            'safe_regions_contained':all(e.get('safe_region_contained_with_clearance',True) for e in measured)}
    negatives=[r for r in records if r['camera']=='wrist' and 'cube' not in r['expected_classes']]
    false_positive=sum('cube' in r['estimate']['poses'] for r in negatives)
    paired={}
    for r in records:
        if 'cube' in r['estimate']['poses']:paired.setdefault(r['scene'],{})[r['camera']]=r['estimate']['poses']['cube']['center_world']
    disagreements=[float(np.linalg.norm(np.array(v['front'])[:2]-np.array(v['wrist'])[:2])) for v in paired.values() if 'front' in v and 'wrist' in v]
    passed=all(g['expected']>0 and g['within_tolerance']==g['expected'] and g['safe_regions_contained'] and g['max_yaw_deg_mod90']<=5. for g in groups.values()) and false_positive==0 and bool(disagreements) and max(disagreements)<=xy_limit
    return {'passed':passed,'groups':groups,'negative_wrist_frames':len(negatives),
            'negative_wrist_false_poses':false_positive,'paired_camera_count':len(disagreements),
            'max_front_wrist_xy_disagreement_m':max(disagreements,default=None),
            'xy_tolerance_m':xy_limit,'z_tolerance_m':z_limit}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['replay','live'],default='replay')
    p.add_argument('--dataset',type=Path,default=ROOT/'data/detection/cube_box_v1')
    p.add_argument('--predictions',type=Path,default=ROOT/'artifacts/training/yolo_evaluation_20261103_153323/predictions')
    p.add_argument('--weights',type=Path)
    p.add_argument('--scenes',type=int,default=30)
    p.add_argument('--xy-tolerance-mm',type=float,default=4.)
    p.add_argument('--z-tolerance-mm',type=float,default=2.)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.scenes<1 or a.xy_tolerance_mm<=0 or a.z_tolerance_mm<=0:p.error('Scene count and tolerances must be positive')
    dataset=a.dataset.resolve();manifest=json.loads((dataset/'manifest.json').read_text())
    if a.weights is None:a.weights=ROOT/json.loads((ROOT/'artifacts/training/latest_yolo.json').read_text())['checkpoint']
    a.weights=a.weights.resolve();weight_hash=hashlib.sha256(a.weights.read_bytes()).hexdigest()
    model_hash=hashlib.sha256((ROOT/'scenes/cube_box.xml').read_bytes()).hexdigest()
    if model_hash!=manifest['model_hash']:p.error('Scene model changed; cached image replay is invalid')
    detector=None
    if a.mode=='live':
        from soarm.perception.detector import YoloDetector
        detector=YoloDetector(a.weights)
    else:
        prediction_report=json.loads((a.predictions.parent/'evaluation.json').read_text())
        checkpoint=Path(prediction_report['checkpoint'])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=weight_hash:p.error('Cached predictions come from a different checkpoint')
        if Path(prediction_report['source']).resolve()!=(dataset/'images/test').resolve():p.error('Cached prediction source is not this dataset test split')
    out=a.output or ROOT/'artifacts/perception'/datetime.datetime.now().strftime('positions_%Y%m%d_%H%M%S')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    task=BoxTask();cameras=Cameras(task);estimator=PositionEstimator()
    rng=np.random.default_rng(manifest['seed'])
    expected={(r['scene'],r['camera']):r for r in manifest['samples'] if r['split']=='test'}
    selected=sorted({scene for scene,_ in expected})[:a.scenes]
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"src/soarm/perception").glob("*.py")}
    records=[]
    try:
        for scene in range(max(selected)+1):
            configure_scene(task,rng,scene)
            if scene not in selected:continue
            for cam in ['front','wrist']:
                sample=expected[(scene,cam)];name=f'{scene:05d}_{cam}'
                frame=cameras.capture(cam)
                # Require exact JPEG equality before applying stored GPU detections to depth.
                encoded=io.BytesIO();Image.fromarray(frame.rgb).save(encoded,format='JPEG',quality=95)
                if hashlib.sha256(encoded.getvalue()).hexdigest()!=hashlib.sha256((dataset/'images/test'/(name+'.jpg')).read_bytes()).hexdigest():
                    raise RuntimeError(f'Rendered image does not match cached dataset snapshot: {name}')
                detections=detector(frame.rgb) if detector else cached_detections(a.predictions/'labels'/(name+'.txt'),cameras.width,cameras.height)
                estimate=estimator.estimate(frame,detections)
                # Evaluation truth starts here; never passed to the estimator.
                errors={}
                for label,pose in estimate['poses'].items():
                    truth=task.data.body(label).xpos.copy()
                    R=task.data.body(label).xmat.reshape(3,3)
                    truth_yaw=np.arctan2(R[1,0],R[0,0])
                    delta=np.array(pose['center_world'])-truth
                    errors[label]={'xy_m':float(np.linalg.norm(delta[:2])),'z_m':float(abs(delta[2])),
                                   'xyz_m':float(np.linalg.norm(delta)),
                                   'yaw_deg_mod90':float(abs(np.rad2deg(square_yaw(pose['yaw_rad']-truth_yaw))))}
                    if label=='box':
                        local=(np.array(pose['safe_center_polygon_world_xy'])-truth[:2])@R[:2,:2]
                        required=np.abs(local)+estimator.config.cube_size/np.sqrt(2)+estimator.config.clearance
                        errors[label]['safe_region_contained_with_clearance']=bool(np.all(required<=estimator.config.box_inner_size/2+1e-9))
                row={'scene':scene,'camera':cam,'expected_classes':[['cube','box'][i] for i in sample['classes']],
                     'rgb_hash_verified':True,'estimate':estimate,'errors':errors}
                records.append(row)
                if len(records)<=4:
                    image=Image.fromarray(frame.rgb);draw=ImageDraw.Draw(image)
                    for d in detections:draw.rectangle(d.xyxy,outline='yellow',width=1)
                    image.save(out/(name+'.png'))
                print(name,{k:round(e['xyz_m']*1000,3) for k,e in errors.items()},estimate['rejected'],flush=True)
    finally:cameras.close()
    summary=summarize(records,a.xy_tolerance_mm/1000,a.z_tolerance_mm/1000)
    summary['source_unchanged_during_validation']=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in source_hashes.items())
    summary['passed'] &= summary['source_unchanged_during_validation']
    report={'schema_version':1,'mode':a.mode,'summary':summary,'checkpoint_sha256':weight_hash,
            'dataset_manifest_sha256':hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest(),
            'source_hashes':source_hashes,
            'assumptions':['Simulated RGB-D, red cube and blue container, known dimensions','Calibrated simulated camera extrinsics; provisional real wrist calibration'],
            'limitations':['Static scenes only; no vision-controlled robot rollout','Replay uses exact-image stored GPU predictions without rerunning YOLO in this session' if a.mode=='replay' else 'Live CUDA detections on reconstructed static test scenes','Cached labels have no saved confidence; no confidence values are fabricated','Detector held-out scenes reused for geometry development; independent new-seed testing remains pending'],
            'records':records}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if summary['passed']:
        (ROOT/'artifacts/perception/latest_positions.json').write_text(json.dumps({'report':str((out/'report.json').relative_to(ROOT)),'mode':a.mode,'status':'passed_static_geometry_only'},indent=2)+'\n')
    if a.mode=='live':
        from soarm.progress import update_phase
        update_phase('V04','verified' if summary['passed'] else 'implemented_unverified',
                     [str((out/'report.json').relative_to(ROOT))],
                     ['Static live RGB-D check only; independent seeds and V05 motion remain separate'])
    raise SystemExit(0 if summary['passed'] else 1)

if __name__=='__main__':main()

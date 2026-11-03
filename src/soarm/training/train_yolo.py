"""GPU-only official Ultralytics training on generated cube/box data."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
sys.path.insert(0,str(ROOT/'.deps'))
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'artifacts/environment/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
os.environ.setdefault('WANDB_MODE','disabled')
import torch
from ultralytics import YOLO
import ultralytics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--data',type=Path,default=ROOT/'data/detection/cube_box_v1/dataset.yaml')
    p.add_argument('--model',default='yolo11n.pt',help='Official pretrained checkpoint; YAML may be used for explicit from-scratch training')
    p.add_argument('--run-name',default=None)
    a=p.parse_args()
    a.data=a.data.resolve()
    if Path(a.model).is_file():a.model=str(Path(a.model).resolve())
    if a.epochs<1 or a.batch<1:p.error("epochs and batch must be positive")
    if not torch.cuda.is_available():
        p.error('CUDA is required by user; CPU fallback is disabled. Run in a GPU-enabled terminal.')
    if not a.data.is_file():p.error('Generate dataset with prepare_detection_data.py first')
    validation_path=a.data.with_name('validation.json')
    if not validation_path.is_file():p.error('Run validate_detection.py for this dataset first')
    validation=json.loads(validation_path.read_text())
    digest=hashlib.sha256(a.data.with_name('manifest.json').read_bytes()).hexdigest()
    if not validation.get('valid') or validation.get('manifest_sha256')!=digest:
        p.error('Dataset validation is missing or stale; run validate_detection.py again')
    import polars as pl
    assert pl.DataFrame({'x':[1]}).height==1
    name=a.run_name or datetime.datetime.now().strftime('yolo_cube_box_%Y%m%d_%H%M%S')
    out=ROOT/'artifacts/training'/name
    if out.exists():p.error('Run directory exists; use a fresh run name to preserve evidence')
    out.mkdir(parents=True)
    report={'status':'running','model':a.model,'device':'cuda:0','gpu':torch.cuda.get_device_name(0),
            'torch':torch.__version__,'ultralytics':ultralytics.__version__,'epochs_requested':a.epochs,
            'dataset':str(a.data),'manifest_sha256':hashlib.sha256(a.data.with_name('manifest.json').read_bytes()).hexdigest(),
            'scope':'simulated object detector only; no ACT policy or hardware motion',
            'initial_weights':'pretrained' if a.model.endswith('.pt') else 'from_scratch'}
    manifest=out/'run.json'
    def save():manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save()
    def update_context(status):
        plan_path=ROOT/'context/training_plan.json'
        plan=json.loads(plan_path.read_text())
        plan['status']='yolo_training_'+status
        plan['active_phase']='V03'
        for phase in plan['phases']:
            if phase['id']=='V03':
                phase['status']='in_progress' if status=='running' else 'implemented_unverified'
                phase['evidence']=[str(manifest.relative_to(ROOT)),str(a.data.with_name('validation.json').relative_to(ROOT))]
                phase['unresolved']=['Review held-out detector metrics and complete V04/V05 before action episode collection'] if status=='completed' else ['Training in progress' if status=='running' else report.get('error','Training failed')]
        plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
        state_path=ROOT/'context/state.json'
        state=json.loads(state_path.read_text())
        state['current_stage']='V03_yolo_training_'+status
        state['collection_boundary']['training_started']=True
        state['environment']['training_gate']['status']='host_cuda_and_yolo_verified'
        state['training_extension']['status']='yolo_training_'+status
        state['training_extension']['latest_detector_run']=str(manifest.relative_to(ROOT))
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    update_context('running')
    # Keep auto-downloaded official pretrained weights inside the workspace.
    weights=ROOT/'artifacts/training/pretrained';weights.mkdir(parents=True,exist_ok=True)
    os.chdir(weights)
    try:
        model=YOLO(a.model)
        model.train(data=str(a.data),epochs=a.epochs,imgsz=320,batch=a.batch,device=0,
                    workers=0,project=str(out.parent),name=out.name,exist_ok=True,
                    seed=101,deterministic=True,patience=12,amp=True,cache=False,
                    plots=True,save=True,verbose=True,close_mosaic=5)
        best=out/'weights/best.pt'
        if not best.is_file():raise RuntimeError('Training did not produce best.pt')
        final=YOLO(str(best))
        metrics=final.val(data=str(a.data),split='test',imgsz=320,batch=a.batch,device=0,
                          workers=0,project=str(out),name='test',plots=True)
        report.update(status='completed',best_checkpoint=str(best.relative_to(ROOT)),
                      test_metrics={k:float(v) for k,v in metrics.results_dict.items()},
                      best_checkpoint_sha256=hashlib.sha256(best.read_bytes()).hexdigest())
        save()
        update_context('completed')
        pointer={'run':str(out.relative_to(ROOT)),'checkpoint':str(best.relative_to(ROOT)),
                 'report':str(manifest.relative_to(ROOT)),'status':'trained_requires_3d_and_closed_loop_validation'}
        (ROOT/'artifacts/training/latest_yolo.json').write_text(json.dumps(pointer,indent=2)+'\n')
        print(json.dumps(report,indent=2,ensure_ascii=False))
    except BaseException as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}');save();update_context('failed');raise

if __name__=='__main__':main()

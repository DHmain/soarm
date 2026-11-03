"""GPU detector evaluation and held-out prediction images; no robot control."""
import argparse
import datetime
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT,require_cuda


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path)
    p.add_argument('--data',type=Path,default=ROOT/'data/detection/cube_box_v1/dataset.yaml')
    p.add_argument('--source',type=Path,help='Optional image or image directory; otherwise held-out dataset evaluation')
    p.add_argument('--split',choices=['val','test'],default='test')
    a=p.parse_args()
    if a.weights is None:
        pointer=ROOT/'artifacts/training/latest_yolo.json'
        if not pointer.is_file():p.error('No completed detector run; train YOLO or supply --weights first')
        a.weights=ROOT/json.loads(pointer.read_text())['checkpoint']
    a.weights=a.weights.resolve()
    if not a.weights.is_file():p.error(f'Checkpoint does not exist: {a.weights}')
    if not a.data.is_file():p.error('Dataset YAML does not exist')
    require_cuda()
    from ultralytics import YOLO
    model=YOLO(str(a.weights))
    out=ROOT/'artifacts/training'/datetime.datetime.now().strftime('yolo_evaluation_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    if a.source:
        if not a.source.exists():p.error('Prediction source does not exist')
        results=model.predict(source=str(a.source.resolve()),device=0,imgsz=320,conf=.25,
                              save=True,save_txt=True,project=str(out),name='predictions',exist_ok=True)
        report={'checkpoint':str(a.weights),'source':str(a.source),'predicted_images':len(results)}
    else:
        metrics=model.val(data=str(a.data.resolve()),split=a.split,device=0,imgsz=320,batch=4,
                          workers=0,plots=True,project=str(out),name=a.split,exist_ok=True)
        report={'checkpoint':str(a.weights),'split':a.split,'metrics':{k:float(v) for k,v in metrics.results_dict.items()}}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

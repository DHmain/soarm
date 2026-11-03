"""Check actual CUDA computation and installed official Ultralytics, without hardware motion."""
import argparse
import glob
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--require-yolo',action='store_true')
parser.add_argument('--output',type=Path,default=ROOT/'artifacts/environment/training-environment.json')
args=parser.parse_args()
report={'python':sys.executable,'gpu_nodes':sorted(glob.glob('/dev/nvidia*')),
        'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'cuda_compute_verified':False,'yolo_import_verified':False}
try:
    result=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15)
    report['nvidia_smi']={'returncode':result.returncode,'stdout':result.stdout.strip(),'stderr':result.stderr.strip()}
except (OSError,subprocess.TimeoutExpired) as e:
    report['nvidia_smi']={'error':str(e)}
try:
    import torch
    report.update(torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(),device_count=torch.cuda.device_count())
    if torch.cuda.is_available():
        a=torch.arange(16,dtype=torch.float32,device='cuda').reshape(4,4)
        b=a@a.T
        torch.cuda.synchronize()
        report['cuda_compute_verified']=bool(torch.allclose(b.cpu(),a.cpu()@a.cpu().T))
        report['gpu_name']=torch.cuda.get_device_name(0)
except Exception as e:
    report['torch_error']=f'{type(e).__name__}: {e}'
try:
    report['pypi_dns_resolves']=bool(socket.getaddrinfo('pypi.org',443))
except OSError as e:
    report['pypi_dns_resolves']=False
    report['pypi_dns_error']=str(e)
if importlib.util.find_spec('ultralytics') is not None:
    try:
        os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'artifacts/environment/ultralytics'))
        import ultralytics
        from ultralytics import YOLO
        report['ultralytics_version']=ultralytics.__version__
        report['yolo_import_verified']=True
    except Exception as e:
        report['yolo_error']=f'{type(e).__name__}: {e}'
else:
    report['yolo_error']='Official ultralytics package is not installed.'
report['ready']=report['cuda_compute_verified'] and (report['yolo_import_verified'] or not args.require_yolo)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,indent=2,ensure_ascii=False))
raise SystemExit(0 if report['ready'] else 1)

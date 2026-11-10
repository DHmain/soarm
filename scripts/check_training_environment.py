# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Check actual CUDA computation and installed official Ultralytics, without hardware motion."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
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

# 값 준비/갱신: Path, __file__ → ROOT. 다음 사용: sys.path.insert(0, str(ROOT / '.deps')) 에 전달됩니다.
ROOT=Path(__file__).resolve().parents[1]
# 계산 순서: ROOT 와 '.deps' → 나눕니다.
sys.path.insert(0,str(ROOT/'.deps'))
# 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--require-yolo', action='store_true') 에 전달됩니다.
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--require-yolo',action='store_true')
# 계산 순서: ROOT 와 'artifacts/environment/training-environment.json' → 나눕니다.
parser.add_argument('--output',type=Path,default=ROOT/'artifacts/environment/training-environment.json')
# 값 준비/갱신: parser → args. 다음 사용: report['ready'] = report['cuda_compute_verified'] and (report['yolo_import_verified'] or not args.require_yolo) 에 전달됩니다.
args=parser.parse_args()
# 값 준비/갱신: glob, os, sorted, sys → report. 다음 사용: report['nvidia_smi'] = {'returncode': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()} 에 전달됩니다.
report={'python':sys.executable,'gpu_nodes':sorted(glob.glob('/dev/nvidia*')),
        'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'cuda_compute_verified':False,'yolo_import_verified':False}
# --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
try:
    # 값 준비/갱신: subprocess → result. 다음 사용: report['nvidia_smi'] = {'returncode': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()} 에 전달됩니다.
    result=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15)
    # 값 준비/갱신: result → report['nvidia_smi']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['nvidia_smi']={'returncode':result.returncode,'stdout':result.stdout.strip(),'stderr':result.stderr.strip()}
except (OSError,subprocess.TimeoutExpired) as e:
    # 값 준비/갱신: e, str → report['nvidia_smi']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['nvidia_smi']={'error':str(e)}
# --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
try:
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import torch
    report.update(torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(),device_count=torch.cuda.device_count())
    # --- 조건 분기: torch.cuda.is_available()를 만족할 때 아래 블록을 실행합니다. ---
    if torch.cuda.is_available():
        # 값 준비/갱신: torch → a. 다음 사용: b = a @ a.T 에 전달됩니다.
        a=torch.arange(16,dtype=torch.float32,device='cuda').reshape(4,4)
        # 값 준비/갱신: a → b. 다음 사용: report['cuda_compute_verified'] = bool(torch.allclose(b.cpu(), a.cpu() @ a.cpu().T)) 에 전달됩니다.
        # 계산 순서: a 와 a.T → 행렬 곱을 계산합니다.
        b=a@a.T
        torch.cuda.synchronize()
        # 값 준비/갱신: a, b, bool, torch → report['cuda_compute_verified']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: a.cpu() 와 a.cpu().T → 행렬 곱을 계산합니다.
        report['cuda_compute_verified']=bool(torch.allclose(b.cpu(),a.cpu()@a.cpu().T))
        # 값 준비/갱신: torch → report['gpu_name']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['gpu_name']=torch.cuda.get_device_name(0)
except Exception as e:
    # 값 준비/갱신: e, type → report['torch_error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['torch_error']=f'{type(e).__name__}: {e}'
# --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
try:
    # 값 준비/갱신: bool, socket → report['pypi_dns_resolves']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['pypi_dns_resolves']=bool(socket.getaddrinfo('pypi.org',443))
except OSError as e:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['pypi_dns_resolves']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['pypi_dns_resolves']=False
    # 값 준비/갱신: e, str → report['pypi_dns_error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['pypi_dns_error']=str(e)
# --- 조건 분기: importlib.util.find_spec('ultralytics') is not None를 만족할 때 아래 블록을 실행합니다. ---
if importlib.util.find_spec('ultralytics') is not None:
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # 계산 순서: ROOT 와 'artifacts/environment/ultralytics' → 나눕니다.
        os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'artifacts/environment/ultralytics'))
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import ultralytics
        from ultralytics import YOLO
        # 값 준비/갱신: ultralytics → report['ultralytics_version']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['ultralytics_version']=ultralytics.__version__
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['yolo_import_verified']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['yolo_import_verified']=True
    except Exception as e:
        # 값 준비/갱신: e, type → report['yolo_error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        report['yolo_error']=f'{type(e).__name__}: {e}'
else:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → report['yolo_error']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    report['yolo_error']='Official ultralytics package is not installed.'
# 값 준비/갱신: args, report → report['ready']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
report['ready']=report['cuda_compute_verified'] and (report['yolo_import_verified'] or not args.require_yolo)
args.output.parent.mkdir(parents=True,exist_ok=True)
# 계산 순서: json.dumps(report, indent=2, ensure_ascii=False) 와 '\n' → 더합니다.
args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,indent=2,ensure_ascii=False))
# 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
raise SystemExit(0 if report['ready'] else 1)

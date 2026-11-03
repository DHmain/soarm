"""Workspace paths and local package setup shared by training CLIs."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '.deps'))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'artifacts/environment/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('WANDB_MODE', 'disabled')


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU training fallback is disabled. Use the GPU-enabled desktop terminal.')
    a = torch.arange(16, dtype=torch.float32, device='cuda').reshape(4,4)
    actual = a @ a.T
    torch.cuda.synchronize()
    if not torch.allclose(actual.cpu(), a.cpu() @ a.cpu().T):
        raise RuntimeError('CUDA computation check failed')
    return torch.device('cuda:0')

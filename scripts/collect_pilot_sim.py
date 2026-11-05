"""Collect the pilot dataset using the already activated lerobot environment."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('HF_DATASETS_CACHE',str(root/'artifacts/environment/hf_datasets_cache'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(root/'src'))
from soarm.recording.collect_pilot import main

if __name__ == '__main__':
    main()

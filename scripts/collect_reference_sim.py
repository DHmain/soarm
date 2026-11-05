"""Collect SO101 simulation episodes in the supplied real dataset's file format."""
import os
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_DATASETS_CACHE',str(project_root/'artifacts/environment/hf_datasets_cache'))
if '--viewer' not in sys.argv:
    os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(project_root/'src'))
from soarm.recording.collect_reference import main

if __name__ == '__main__':
    main()

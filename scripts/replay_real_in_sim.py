"""Display recorded real SO101 joint states in MuJoCo; never connect hardware."""
import os
from pathlib import Path
import sys

if '--check' in sys.argv:
    os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.recording.replay_real import main

if __name__=='__main__':
    main()

"""Capture a real grasp reference without motor commands."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from soarm.recording.capture_real_grasp import main

if __name__ == '__main__':
    main()

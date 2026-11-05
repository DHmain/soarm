"""Convenience entry point for the standalone MuJoCo motion generator."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from soarm.recording.generate_motion import main

if __name__ == '__main__':
    main()

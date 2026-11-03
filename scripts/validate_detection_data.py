"""Compatibility entry point; implementation lives under src/soarm/training."""
from pathlib import Path
import runpy
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if __name__ == '__main__':
    runpy.run_module('soarm.training.validate_detection', run_name='__main__')

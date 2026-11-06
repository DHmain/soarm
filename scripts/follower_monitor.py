"""Compatibility launcher for the read-only live monitor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from soarm.control.monitor_server import main

if __name__ == '__main__':
    main()

"""Leader/follower teleoperation and live MuJoCo feedback display."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from soarm.control.teleop_mujoco import main
if __name__ == '__main__':
    main()

"""Read-only entry point for real collection prerequisite inventory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from soarm.recording.real_preflight import main

if __name__ == "__main__":
    main()

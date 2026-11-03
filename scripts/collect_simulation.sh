#!/usr/bin/env bash
# Run from a normal desktop terminal exposing CUDA. Fail any gate -> stop, never use fixtures.
source ~/miniforge3/bin/activate
conda activate lerobot
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export MUJOCO_GL=egl
export HF_DATASETS_CACHE="$project_root/artifacts/environment/hf_datasets_cache"
mkdir -p artifacts/control
collection_log="$project_root/artifacts/control/collection-console-$(date +%Y%m%d_%H%M%S).log"
{
    python scripts/check_training_environment.py --require-yolo --output artifacts/environment/collection-launch.json
    python scripts/install_yolo_runtime.py
    python -u -m soarm.perception.validate_positions --mode live --scenes 30
    python -u -m soarm.control.validate_vision --trials 3
    python -u -m soarm.recording.collect "$@"
} 2>&1 | tee "$collection_log"

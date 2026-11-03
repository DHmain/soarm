#!/usr/bin/env bash
# Host-terminal GPU entry point. Trains the official detector first; ACT is a later stage.
source ~/miniforge3/bin/activate
conda activate lerobot
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/.deps:$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export MUJOCO_GL=egl
python scripts/check_training_environment.py --require-yolo --output artifacts/environment/training-launch.json
python scripts/install_yolo_runtime.py
if [[ ! -f data/detection/cube_box_v1/manifest.json ]]; then
    python -m soarm.training.prepare_detection --scenes 300
fi
python -m soarm.training.validate_detection --root data/detection/cube_box_v1
python -u -m soarm.training.train_yolo "$@" 2>&1 | tee "$project_root/artifacts/training/yolo-console-$(date +%Y%m%d_%H%M%S).log"

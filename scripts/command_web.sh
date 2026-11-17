#!/usr/bin/env bash
command_args=("$@")
set --
source ~/miniforge3/bin/activate
conda activate lerobot
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
python -m soarm.language.web_server "${command_args[@]}"

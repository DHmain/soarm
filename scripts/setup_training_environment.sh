#!/usr/bin/env bash
# Run from a regular terminal that exposes the GPU and Internet.
# Install packages inside this workspace; preserve existing CUDA PyTorch/LeRobot.
source ~/miniforge3/bin/activate
conda activate lerobot
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
training_python=/home/ssafy/miniforge3/envs/lerobot/bin/python
export PYTHONPATH="$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
"$training_python" "$project_root/scripts/check_training_environment.py" --output "$project_root/artifacts/environment/cuda-before-install.json"
"$training_python" -m pip --isolated install --target "$project_root/.deps" --no-deps --index-url https://pypi.org/simple ultralytics ultralytics-thop polars
"$training_python" "$project_root/scripts/install_yolo_runtime.py"
"$training_python" "$project_root/scripts/check_training_environment.py" --require-yolo

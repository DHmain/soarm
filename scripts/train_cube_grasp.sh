#!/usr/bin/env bash
source ~/miniforge3/bin/activate
conda activate lerobot
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
export HF_DATASETS_CACHE="$project_root/artifacts/environment/hf_datasets_cache"
run_stamp="$(date +%Y%m%d_%H%M%S)"
validation_root="data/detection/cube_grasp_validation_20261116"
dataset_root="data/episodes/cube_grasp_$run_stamp"
dataset_id="local/so101_cube_grasp_$run_stamp"
mkdir -p artifacts/training
{
    python scripts/check_training_environment.py --require-yolo --output "artifacts/environment/grasp-$run_stamp.json"
    if [ ! -f "$validation_root/manifest.json" ]; then
        python -u -m soarm.training.prepare_detection --scenes 300 --seed 1611 --root "$validation_root"
    fi
    python -u -m soarm.perception.validate_positions --task cube_grasp --mode live --scenes 30 --dataset "$validation_root"
    python -u -m soarm.control.validate_vision --task cube_grasp --trials 3
    python -u -m soarm.recording.collect --task cube_grasp --episodes 10 --max-attempts 30 --root "$dataset_root" --repo-id "$dataset_id"
    python -u -m soarm.training.train_act --root "$dataset_root" --repo-id "$dataset_id" --steps 500 --batch 4 --chunk-size 16 --run-name "act_cube_grasp_$run_stamp"
} 2>&1 | tee "artifacts/training/grasp-$run_stamp.log"

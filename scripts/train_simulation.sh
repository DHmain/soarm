#!/usr/bin/env bash
# Host-terminal GPU entry point. Trains the official detector first; ACT is a later stage.
# 환경 준비: conda 초기화 스크립트를 현재 셸에 읽어 activate 명령을 사용할 수 있게 합니다.
source ~/miniforge3/bin/activate
# 실행 환경 입력: 기존 lerobot 환경을 활성화하여 이후 Python/패키지 해석에 사용합니다.
conda activate lerobot
# 실패 처리: 명령 오류(-e), 미정의 변수(-u), 파이프 내부 실패(pipefail)를 작업 실패로 전달합니다.
set -euo pipefail
# 경로 계산: BASH_SOURCE[0]의 디렉터리에서 상위로 이동한 절대 경로를 project_root에 저장합니다.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 작업 기준: project_root를 현재 디렉터리로 사용하여 상대 경로가 어디서 실행해도 같게 합니다.
cd "$project_root"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export PYTHONPATH="$project_root/.deps:$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export YOLO_AUTOINSTALL=false
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export MUJOCO_GL=egl
# 선행 검사: 환경/CUDA 조건을 검사하고 지정된 --output 경로가 있으면 진단 결과를 기록합니다.
python scripts/check_training_environment.py --require-yolo --output artifacts/environment/training-launch.json
# 런타임 준비: 기존 YOLO 실행 준비 모듈을 호출합니다. 실패하면 이 셸 작업도 중단합니다.
python scripts/install_yolo_runtime.py
# 데이터 분기: manifest.json이 없을 때에만 아래 합성 데이터 준비 명령을 실행합니다.
if [[ ! -f data/detection/cube_box_v1/manifest.json ]]; then
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
    python -m soarm.training.prepare_detection --scenes 300
fi
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
python -m soarm.training.validate_detection --root data/detection/cube_box_v1
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
python -u -m soarm.training.train_yolo "$@" 2>&1 | tee "$project_root/artifacts/training/yolo-console-$(date +%Y%m%d_%H%M%S).log"

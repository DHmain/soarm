#!/usr/bin/env bash
# Run from a regular terminal that exposes the GPU and Internet.
# Install packages inside this workspace; preserve existing CUDA PyTorch/LeRobot.
# 환경 준비: conda 초기화 스크립트를 현재 셸에 읽어 activate 명령을 사용할 수 있게 합니다.
source ~/miniforge3/bin/activate
# 실행 환경 입력: 기존 lerobot 환경을 활성화하여 이후 Python/패키지 해석에 사용합니다.
conda activate lerobot
# 실패 처리: 명령 오류(-e), 미정의 변수(-u), 파이프 내부 실패(pipefail)를 작업 실패로 전달합니다.
set -euo pipefail
# 경로 계산: BASH_SOURCE[0]의 디렉터리에서 상위로 이동한 절대 경로를 project_root에 저장합니다.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 실행기 설정: 기존 환경 Python 경로를 저장하여 아래 설치·검사 명령에 전달합니다.
training_python=/home/ssafy/miniforge3/envs/lerobot/bin/python
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export PYTHONPATH="$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
# 선행 검사: 환경/CUDA 조건을 검사하고 지정된 --output 경로가 있으면 진단 결과를 기록합니다.
"$training_python" "$project_root/scripts/check_training_environment.py" --output "$project_root/artifacts/environment/cuda-before-install.json"
# 의존성 준비: 지정 패키지를 저장소 .deps에 설치하여 기존 환경 패키지와 함께 사용합니다.
"$training_python" -m pip --isolated install --target "$project_root/.deps" --no-deps --index-url https://pypi.org/simple ultralytics ultralytics-thop polars
# 런타임 준비: 기존 YOLO 실행 준비 모듈을 호출합니다. 실패하면 이 셸 작업도 중단합니다.
"$training_python" "$project_root/scripts/install_yolo_runtime.py"
# 선행 검사: 환경/CUDA 조건을 검사하고 지정된 --output 경로가 있으면 진단 결과를 기록합니다.
"$training_python" "$project_root/scripts/check_training_environment.py" --require-yolo

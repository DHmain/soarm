#!/usr/bin/env bash
# Run from a normal desktop terminal exposing CUDA. Fail any gate -> stop, never use fixtures.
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
export PYTHONPATH="$project_root/src:$project_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export YOLO_CONFIG_DIR="$project_root/artifacts/environment/ultralytics"
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export YOLO_AUTOINSTALL=false
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export MUJOCO_GL=egl
# 하위 프로세스 설정: 아래 환경 변수를 Python 모듈 검색·렌더링 또는 캐시/YOLO 설정에 전달합니다.
export HF_DATASETS_CACHE="$project_root/artifacts/environment/hf_datasets_cache"
# 출력 준비: 이후 검사 보고서와 콘솔 기록을 저장할 디렉터리를 만듭니다.
mkdir -p artifacts/control
# 출력 경로: 실행 시각을 파일명에 포함한 콘솔 로그 경로를 collection_log에 저장합니다.
collection_log="$project_root/artifacts/control/collection-console-$(date +%Y%m%d_%H%M%S).log"
{
# 선행 검사: 환경/CUDA 조건을 검사하고 지정된 --output 경로가 있으면 진단 결과를 기록합니다.
    python scripts/check_training_environment.py --require-yolo --output artifacts/environment/collection-launch.json
# 런타임 준비: 기존 YOLO 실행 준비 모듈을 호출합니다. 실패하면 이 셸 작업도 중단합니다.
    python scripts/install_yolo_runtime.py
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
    python -u -m soarm.perception.validate_positions --mode live --scenes 30
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
    python -u -m soarm.control.validate_vision --trials 3
# 작업 실행: 모듈/스크립트에 아래 옵션을 전달합니다. "$@"는 사용자가 입력한 인자를 각각 그대로 전달합니다.
    python -u -m soarm.recording.collect "$@"
# 결과 출력: 블록의 표준 오류를 표준 출력에 합치고 tee로 화면과 collection_log 파일에 동시에 기록합니다.
} 2>&1 | tee "$collection_log"

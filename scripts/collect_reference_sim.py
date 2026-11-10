# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Collect SO101 simulation episodes in the supplied real dataset's file format."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import os
from pathlib import Path
import sys

# 값 준비/갱신: Path, __file__ → project_root. 다음 사용: os.environ.setdefault('HF_DATASETS_CACHE', str(project_root / 'artifacts/environment/hf_datasets_cache')) 에 전달됩니다.
project_root = Path(__file__).resolve().parents[1]
# 계산 순서: project_root 와 'artifacts/environment/hf_datasets_cache' → 나눕니다.
os.environ.setdefault('HF_DATASETS_CACHE',str(project_root/'artifacts/environment/hf_datasets_cache'))
# --- 조건 분기: '--viewer' not in sys.argv를 만족할 때 아래 블록을 실행합니다. ---
if '--viewer' not in sys.argv:
    os.environ.setdefault('MUJOCO_GL','egl')
# 계산 순서: project_root 와 'src' → 나눕니다.
sys.path.insert(0,str(project_root/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.recording.collect_reference import main

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

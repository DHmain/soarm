# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Install only a missing Polars binary runtime into workspace .deps; preserve CUDA PyTorch."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
# 값 준비/갱신: Path, __file__ → ROOT. 다음 사용: sys.path.insert(0, str(ROOT / '.deps')) 에 전달됩니다.
ROOT=Path(__file__).resolve().parents[1]
# 계산 순서: ROOT 와 '.deps' → 나눕니다.
sys.path.insert(0,str(ROOT/'.deps'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from packaging.requirements import Requirement
# 값 준비/갱신: importlib → requirements. 다음 사용: for text in requirements: 에 전달됩니다.
requirements=importlib.metadata.requires('polars') or []
# --- 반복 처리: requirements에서 항목을 하나씩 받아 text에 넣습니다. ---
for text in requirements:
    # 값 준비/갱신: Requirement, text → req. 다음 사용: if req.marker and (not req.marker.evaluate({'extra': ''})): 에 전달됩니다.
    req=Requirement(text)
    # --- 조건 분기: req.marker and (not req.marker.evaluate({'extra': ''}))를 만족할 때 아래 블록을 실행합니다. ---
    if req.marker and not req.marker.evaluate({'extra':''}):continue
    # --- 조건 분기: not req.name.startswith('polars-runtime')를 만족할 때 아래 블록을 실행합니다. ---
    if not req.name.startswith('polars-runtime'):continue
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:present=importlib.metadata.version(req.name) in req.specifier
    except importlib.metadata.PackageNotFoundError:present=False
    # --- 조건 분기: not present를 만족할 때 아래 블록을 실행합니다. ---
    if not present:
        # 계산 순서: ROOT 와 '.deps' → 나눕니다.
        subprocess.run([sys.executable,'-m','pip','--isolated','install','--target',str(ROOT/'.deps'),
                        '--no-deps','--index-url','https://pypi.org/simple',str(req)],check=True)
# Verify in a fresh interpreter so a prior failed import cannot poison module state.
# 값 준비/갱신: ROOT, dict, os, str → env. 다음 사용: subprocess.run([sys.executable, '-c', "import polars as pl; assert pl.DataFrame({'x':[1]}).height == 1; print('Polars runtime OK')"], env=env, check=True) 에 전달됩니다.
# 계산 순서: ROOT 와 '.deps' → 나눕니다.
# 계산 순서: str(ROOT / '.deps') 와 os.pathsep → 더합니다.
# 계산 순서: str(ROOT / '.deps') + os.pathsep 와 os.environ.get('PYTHONPATH', '') → 더합니다.
env=dict(os.environ,PYTHONPATH=str(ROOT/'.deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
subprocess.run([sys.executable,'-c',"import polars as pl; assert pl.DataFrame({'x':[1]}).height == 1; print('Polars runtime OK')"],env=env,check=True)

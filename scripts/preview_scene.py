# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Render initial scene and final pick/place state, or show the initial scene in a GUI."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import os
import sys
from pathlib import Path
# 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--gui', action='store_true') 에 전달됩니다.
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gui', action='store_true')
# 값 준비/갱신: parser → args. 다음 사용: if not args.gui: 에 전달됩니다.
args=parser.parse_args()
# --- 조건 분기: not args.gui를 만족할 때 아래 블록을 실행합니다. ---
if not args.gui:
    os.environ.setdefault('MUJOCO_GL','egl')
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.pick_place import Task, ROOT
import mujoco
from PIL import Image

# 값 준비/갱신: Task → task. 다음 사용: with mujoco.viewer.launch_passive(task.model, task.data) as viewer: 에 전달됩니다.
task=Task()
# --- 조건 분기: args.gui를 만족할 때 아래 블록을 실행합니다. ---
if args.gui:
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import time
    import mujoco.viewer
    # --- 자원 범위: mujoco.viewer.launch_passive(task.model, task.data)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with mujoco.viewer.launch_passive(task.model,task.data) as viewer:
        # --- 반복 조건: viewer.is_running()가 참인 동안 실행합니다. ---
        while viewer.is_running():
            mujoco.mj_step(task.model,task.data)
            viewer.sync()
            time.sleep(task.model.opt.timestep)
else:
    # 값 준비/갱신: ROOT → out. 다음 사용: Image.fromarray(renderer.render()).save(out / 'initial.png') 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/preflight' → 나눕니다.
    out=ROOT/'artifacts/preflight';out.mkdir(parents=True,exist_ok=True)
    # --- 자원 범위: mujoco.Renderer(task.model, 256, 256)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with mujoco.Renderer(task.model,256,256) as renderer:
        renderer.update_scene(task.data,camera='overview')
        # 계산 순서: out 와 'initial.png' → 나눕니다.
        Image.fromarray(renderer.render()).save(out/'initial.png')
        # 값 준비/갱신: task → result. 다음 사용: print('Rendered initial.png and placed.png; physical success:', result['success']) 에 전달됩니다.
        result=task.run()
        renderer.update_scene(task.data,camera='overview')
        # 계산 순서: out 와 'placed.png' → 나눕니다.
        Image.fromarray(renderer.render()).save(out/'placed.png')
    print('Rendered initial.png and placed.png; physical success:',result['success'])

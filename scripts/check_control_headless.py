# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import contextlib, io, json, runpy, time
from pathlib import Path
from unittest.mock import patch
import mujoco
import mujoco.viewer
import numpy as np
# 값 준비/갱신: Path, __file__ → root. 다음 사용: ns = runpy.run_path(str(root / 'scripts/control_robot.py')) 에 전달됩니다.
root=Path(__file__).resolve().parents[1]
# 값 준비/갱신: mujoco → original_step. 다음 사용: original_step(model, data) 에 전달됩니다.
original_step=mujoco.mj_step
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → stats. 다음 사용: stats['steps'] += 1 에 전달됩니다.
stats={'steps':0,'finite':True,'commands_within_ctrlrange':True,'max_abs_qvel':0.0}
# === 처리 단위: step ===
# 입력: model, data
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py
def step(model,data):
    original_step(model,data)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → stats['steps']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    stats['steps']+=1
    # 값 준비/갱신: bool, data, np → stats['finite']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    stats['finite'] &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    # 값 준비/갱신: bool, data, model → stats['commands_within_ctrlrange']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    stats['commands_within_ctrlrange'] &= bool(((data.ctrl >= model.actuator_ctrlrange[:,0]) & (data.ctrl <= model.actuator_ctrlrange[:,1])).all())
    # 값 준비/갱신: data, float, max, np, stats → stats['max_abs_qvel']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    stats['max_abs_qvel']=max(stats['max_abs_qvel'],float(np.max(np.abs(data.qvel))))
# === 자료형/동작 묶음: Viewer; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Viewer:
    # === 처리 단위: __enter__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __enter__(self): return self
    # === 처리 단위: __exit__ ===
    # 입력: self, *args (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __exit__(self,*args): pass
    # === 처리 단위: is_running ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py, scripts/preview_scene.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
    def is_running(self): return True
    # === 처리 단위: sync ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py, scripts/preview_scene.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py
    def sync(self): pass
# 값 준비/갱신: io → out. 다음 사용: with patch.object(mujoco.viewer, 'launch_passive', return_value=Viewer()), patch.object(time, 'sleep'), patch.object(mujoco, 'mj_step', side_effect=step), co… 에 전달됩니다.
out=io.StringIO()
# --- 자원 범위: patch.object(mujoco.viewer, 'launch_passive', return_value=Viewer()), patch.object(time, 'sleep'), patch.object(mujoco, 'mj_step', side_effect=step), contextlib.redirect_stdout(…를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
with patch.object(mujoco.viewer,'launch_passive',return_value=Viewer()),patch.object(time,'sleep'),patch.object(mujoco,'mj_step',side_effect=step),contextlib.redirect_stdout(out):
    # 값 준비/갱신: root, runpy, str → ns. 다음 사용: stats['final_qpos'] = ns['data'].qpos.tolist() 에 전달됩니다.
    # 계산 순서: root 와 'scripts/control_robot.py' → 나눕니다.
    ns=runpy.run_path(str(root/'scripts/control_robot.py'))
# 계산 순서: root 와 'artifacts/control/2026-11-03-headless.txt' → 나눕니다.
(root/'artifacts/control/2026-11-03-headless.txt').write_text(out.getvalue())
# 값 준비/갱신: ns → stats['final_qpos']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
stats['final_qpos']=ns['data'].qpos.tolist()
# 값 준비/갱신: ns → stats['mujoco_warning_counts']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
stats['mujoco_warning_counts']=ns['data'].warning.number.tolist()
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → stats['method']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
stats['method']='Execute unchanged control_robot.py with viewer and sleep mocked; mj_step wrapped for numerical checks.'
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → stats['limitations']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
stats['limitations']=['No GUI observation','No full per-pose tracking-error or oscillation acceptance threshold evaluated','Gripper open/close direction not visually verified']
# 계산 순서: json.dumps(stats, indent=2) 와 '\n' → 더합니다.
# 계산 순서: root 와 'artifacts/control/2026-11-03-headless.json' → 나눕니다.
(root/'artifacts/control/2026-11-03-headless.json').write_text(json.dumps(stats,indent=2)+'\n')
print(out.getvalue()); print(json.dumps(stats,indent=2))

# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Guarded simulator-only preparation from a folded recorded starting pose."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import mujoco
import numpy as np

from ..pick_place import MotionRejected


# === 처리 단위: return_joint_pose ===
# 입력: task, target, phase, seconds
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/generate_motion.py
def return_joint_pose(task, target, phase, seconds=6.):
    """Physically track a return waypoint using the existing clock and guards."""
    # 값 준비/갱신: float, np, target → target. 다음 사용: if target.shape != (6,) or not np.isfinite(target).all() or np.any(target < lo) or np.any(target > hi): 에 전달됩니다.
    target = np.asarray(target, float).copy()
    # 값 준비/갱신: task → (lo, hi). 다음 사용: if target.shape != (6,) or not np.isfinite(target).all() or np.any(target < lo) or np.any(target > hi): 에 전달됩니다.
    lo, hi = task.model.actuator_ctrlrange.T
    # --- 조건 분기: target.shape != (6,) or not np.isfinite(target).all() or np.any(target < lo) or np.any(target > hi)를 만족할 때 아래 블록을 실행합니다. ---
    if target.shape != (6,) or not np.isfinite(target).all() or np.any(target < lo) or np.any(target > hi):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Return target exceeds actuator limits')
    # 값 준비/갱신: task → start. 다음 사용: count = max(1, int(np.ceil(np.max(np.abs(target[:5] - start)) / 0.005))) 에 전달됩니다.
    start = task.data.ctrl[:5].copy()
    # 값 준비/갱신: int, max, np, start, target → count. 다음 사용: for fraction in np.linspace(0.0, 1.0, count + 1): 에 전달됩니다.
    # 계산 순서: target[:5] 와 start → 뺍니다.
    # 계산 순서: np.max(np.abs(target[:5] - start)) 와 0.005 → 나눕니다.
    count = max(1, int(np.ceil(np.max(np.abs(target[:5] - start)) / .005)))
    # 값 준비/갱신: start → previous. 다음 사용: task.guard_segment(previous, waypoint) 에 전달됩니다.
    previous = start
    # --- 반복 처리: np.linspace(0.0, 1.0, count + 1)에서 항목을 하나씩 받아 fraction에 넣습니다. ---
    # 계산 순서: count 와 1 → 더합니다.
    for fraction in np.linspace(0., 1., count + 1):
        # 값 준비/갱신: fraction, start, target → waypoint. 다음 사용: task.guard_segment(previous, waypoint) 에 전달됩니다.
        # 계산 순서: target[:5] 와 start → 뺍니다.
        # 계산 순서: fraction 와 target[:5] - start → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: start 와 fraction * (target[:5] - start) → 더합니다.
        waypoint = start + fraction * (target[:5] - start)
        task.guard_segment(previous, waypoint)
        # 값 준비/갱신: waypoint → previous. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        previous = waypoint
    # --- 반복 처리: range(round(seconds / task.model.opt.timestep))에서 항목을 하나씩 받아 _에 넣습니다. ---
    # 계산 순서: seconds 와 task.model.opt.timestep → 나눕니다.
    for _ in range(round(seconds / task.model.opt.timestep)):
        task.guard(task.data.qpos[:5])
        # 값 준비/갱신: target, task → (command, due). 다음 사용: task.guard_segment(task.data.ctrl[:5], command[:5]) 에 전달됩니다.
        command, due = task.control_command(target)
        task.guard_segment(task.data.ctrl[:5], command[:5])
        # --- 조건 분기: task.on_step is not None를 만족할 때 아래 블록을 실행합니다. ---
        if task.on_step is not None:
            task.on_step(task, command.copy(), phase)
        # --- 조건 분기: due and task.on_control is not None를 만족할 때 아래 블록을 실행합니다. ---
        if due and task.on_control is not None:
            task.on_control(task, command.copy(), phase)
        # 값 준비/갱신: command → task.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.ctrl[:] = command
        mujoco.mj_step(task.model, task.data)
        mujoco.mj_forward(task.model, task.data)
        task.guard(task.data.qpos[:5])
        # --- 조건 분기: task.after_step is not None를 만족할 때 아래 블록을 실행합니다. ---
        if task.after_step is not None:
            task.after_step(task, phase)
        # --- 조건 분기: not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all()를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Nonfinite return state')
    # 값 준비/갱신: float, np, target, task → error. 다음 사용: if np.any(task.data.warning.number) or error > 0.02 or np.max(np.abs(task.data.qvel[:6])) > 0.05: 에 전달됩니다.
    # 계산 순서: task.data.qpos[:6] 와 target → 뺍니다.
    error = float(np.max(np.abs(task.data.qpos[:6] - target)))
    # --- 조건 분기: np.any(task.data.warning.number) or error > 0.02 or np.max(np.abs(task.data.qvel[:6])) > 0.05를 만족할 때 아래 블록을 실행합니다. ---
    if np.any(task.data.warning.number) or error > .02 or np.max(np.abs(task.data.qvel[:6])) > .05:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected(f'Return failed to settle: joint error={error}')
    task.trace.append({'phase': phase, 'vertical': False, 'max_xy_error_m': 0.,
                       'target': target.tolist(), 'qpos': task.data.qpos[:6].tolist(),
                       'cube': task.data.body('cube').xpos.copy().tolist(),
                       'tcp': task.data.site_xpos[task.site].copy().tolist(),
                       'max_joint_error_rad': error})


# === 처리 단위: unfold_initial_pose ===
# 입력: task
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/generate_motion.py
def unfold_initial_pose(task):
    # 값 준비/갱신: task → target. 다음 사용: target[2] = min(target[2], np.deg2rad(50.0)) 에 전달됩니다.
    target = task.data.qpos[:6].copy()
    # 값 준비/갱신: min, np, target → target[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    target[2] = min(target[2], np.deg2rad(50.))
    # --- 조건 분기: np.max(np.abs(target - task.data.qpos[:6])) < 1e-06를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: target 와 task.data.qpos[:6] → 뺍니다.
    if np.max(np.abs(target-task.data.qpos[:6])) < 1e-6:
        # --- 결과 반환: None를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return None
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → phase. 다음 사용: task.on_step(task, command.copy(), phase) 에 전달됩니다.
    phase = 'prepare'
    # 값 준비/갱신: task → (lo, hi). 다음 사용: if np.any(target < lo) or np.any(target > hi): 에 전달됩니다.
    lo,hi = task.model.actuator_ctrlrange.T
    # --- 조건 분기: np.any(target < lo) or np.any(target > hi)를 만족할 때 아래 블록을 실행합니다. ---
    if np.any(target<lo) or np.any(target>hi):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Preparation target exceeds actuator limits')
    # --- 반복 처리: range(round(2.0 / task.model.opt.timestep))에서 항목을 하나씩 받아 _에 넣습니다. ---
    # 계산 순서: 2.0 와 task.model.opt.timestep → 나눕니다.
    for _ in range(round(2. / task.model.opt.timestep)):
        task.guard(task.data.qpos[:5])
        # 값 준비/갱신: target, task → (command, due). 다음 사용: task.guard_segment(task.data.ctrl[:5], command[:5]) 에 전달됩니다.
        command,due = task.control_command(target)
        task.guard_segment(task.data.ctrl[:5], command[:5])
        # --- 조건 분기: task.on_step is not None를 만족할 때 아래 블록을 실행합니다. ---
        if task.on_step is not None:
            task.on_step(task,command.copy(),phase)
        # --- 조건 분기: due and task.on_control is not None를 만족할 때 아래 블록을 실행합니다. ---
        if due and task.on_control is not None:
            task.on_control(task,command.copy(),phase)
        # 값 준비/갱신: command → task.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.ctrl[:] = command
        mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        task.guard(task.data.qpos[:5])
        # --- 조건 분기: task.after_step is not None를 만족할 때 아래 블록을 실행합니다. ---
        if task.after_step is not None:
            task.after_step(task,phase)
        # --- 조건 분기: not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all()를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all():
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Nonfinite preparation state')
    # --- 조건 분기: np.any(task.data.warning.number)를 만족할 때 아래 블록을 실행합니다. ---
    if np.any(task.data.warning.number):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Physics warning during preparation')
    # --- 조건 분기: np.max(np.abs(task.data.qpos[:5] - target[:5])) > 0.02를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: task.data.qpos[:5] 와 target[:5] → 뺍니다.
    if np.max(np.abs(task.data.qpos[:5]-target[:5])) > .02:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise MotionRejected('Preparation failed to settle at target')
    # --- 결과 반환: {'phase': phase, 'vertical': False, 'max_xy_error_m': 0.0, 'cube': task.data.body('cube').xpos.copy().tolist(), 'qpos': task.data.qpos[:6].copy().tolist(), 'target': target.toli…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return {'phase':phase,'vertical':False,'max_xy_error_m':0.,
            'cube':task.data.body('cube').xpos.copy().tolist(),
            'qpos':task.data.qpos[:6].copy().tolist(),
            'target':target.tolist(),'tcp':task.data.site_xpos[task.site].copy().tolist()}

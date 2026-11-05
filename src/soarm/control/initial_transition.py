"""Guarded simulator-only preparation from a folded recorded starting pose."""
import mujoco
import numpy as np

from ..pick_place import MotionRejected


def return_joint_pose(task, target, phase, seconds=6.):
    """Physically track a return waypoint using the existing clock and guards."""
    target = np.asarray(target, float).copy()
    lo, hi = task.model.actuator_ctrlrange.T
    if target.shape != (6,) or not np.isfinite(target).all() or np.any(target < lo) or np.any(target > hi):
        raise MotionRejected('Return target exceeds actuator limits')
    start = task.data.ctrl[:5].copy()
    count = max(1, int(np.ceil(np.max(np.abs(target[:5] - start)) / .005)))
    previous = start
    for fraction in np.linspace(0., 1., count + 1):
        waypoint = start + fraction * (target[:5] - start)
        task.guard_segment(previous, waypoint)
        previous = waypoint
    for _ in range(round(seconds / task.model.opt.timestep)):
        task.guard(task.data.qpos[:5])
        command, due = task.control_command(target)
        task.guard_segment(task.data.ctrl[:5], command[:5])
        if task.on_step is not None:
            task.on_step(task, command.copy(), phase)
        if due and task.on_control is not None:
            task.on_control(task, command.copy(), phase)
        task.data.ctrl[:] = command
        mujoco.mj_step(task.model, task.data)
        mujoco.mj_forward(task.model, task.data)
        task.guard(task.data.qpos[:5])
        if task.after_step is not None:
            task.after_step(task, phase)
        if not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all():
            raise MotionRejected('Nonfinite return state')
    error = float(np.max(np.abs(task.data.qpos[:6] - target)))
    if np.any(task.data.warning.number) or error > .02 or np.max(np.abs(task.data.qvel[:6])) > .05:
        raise MotionRejected(f'Return failed to settle: joint error={error}')
    task.trace.append({'phase': phase, 'vertical': False, 'max_xy_error_m': 0.,
                       'target': target.tolist(), 'qpos': task.data.qpos[:6].tolist(),
                       'cube': task.data.body('cube').xpos.copy().tolist(),
                       'tcp': task.data.site_xpos[task.site].copy().tolist(),
                       'max_joint_error_rad': error})


def unfold_initial_pose(task):
    target = task.data.qpos[:6].copy()
    target[2] = min(target[2], np.deg2rad(50.))
    if np.max(np.abs(target-task.data.qpos[:6])) < 1e-6:
        return None
    phase = 'prepare'
    lo,hi = task.model.actuator_ctrlrange.T
    if np.any(target<lo) or np.any(target>hi):
        raise MotionRejected('Preparation target exceeds actuator limits')
    for _ in range(round(2. / task.model.opt.timestep)):
        task.guard(task.data.qpos[:5])
        command,due = task.control_command(target)
        task.guard_segment(task.data.ctrl[:5], command[:5])
        if task.on_step is not None:
            task.on_step(task,command.copy(),phase)
        if due and task.on_control is not None:
            task.on_control(task,command.copy(),phase)
        task.data.ctrl[:] = command
        mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        task.guard(task.data.qpos[:5])
        if task.after_step is not None:
            task.after_step(task,phase)
        if not np.isfinite(task.data.qpos).all() or not np.isfinite(task.data.qvel).all():
            raise MotionRejected('Nonfinite preparation state')
    if np.any(task.data.warning.number):
        raise MotionRejected('Physics warning during preparation')
    if np.max(np.abs(task.data.qpos[:5]-target[:5])) > .02:
        raise MotionRejected('Preparation failed to settle at target')
    return {'phase':phase,'vertical':False,'max_xy_error_m':0.,
            'cube':task.data.body('cube').xpos.copy().tolist(),
            'qpos':task.data.qpos[:6].copy().tolist(),
            'target':target.tolist(),'tcp':task.data.site_xpos[task.site].copy().tolist()}

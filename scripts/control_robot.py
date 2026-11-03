
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "SO-ARM100/Simulation/SO101/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# 6개 위치 서보 액추에이터를 전제로 함
assert model.nu == 6
assert model.nq == 6

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# 관절 초기 위치를 제어 목표로 설정
data.ctrl[:] = np.clip(
    data.qpos[:6],
    model.actuator_ctrlrange[:, 0],
    model.actuator_ctrlrange[:, 1],
)

# 안전한 작은 목표각 변화
poses = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.25, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.25, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
]

dt = model.opt.timestep
max_speed = 0.5  # rad/s, 명령 변화율 제한

def move_to(target, duration=2.0):
    target = np.asarray(target, dtype=float)

    # 액추에이터 명령 범위 내로 제한
    target = np.clip(
        target,
        model.actuator_ctrlrange[:, 0],
        model.actuator_ctrlrange[:, 1],
    )

    steps = int(duration / dt)

    for step in range(steps):
        difference = target - data.ctrl

        # 목표 명령을 부드럽게 변경
        data.ctrl[:] += np.clip(
            difference,
            -max_speed * dt,
            max_speed * dt,
        )

        mujoco.mj_step(model, data)

        if step % 10 == 0:
            viewer.sync()
            time.sleep(dt * 10)

    print("Target:", np.round(target, 3))
    print("Actual:", np.round(data.qpos[:6], 3))

with mujoco.viewer.launch_passive(model, data) as viewer:
    for idx, pose in enumerate(poses):
        if not viewer.is_running():
            break

        print(f"\nPose {idx}")
        move_to(pose)

    print("\nTest finished.")

    # 최종 자세 관찰
    for _ in range(int(3.0 / dt)):
        if not viewer.is_running():
            break
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

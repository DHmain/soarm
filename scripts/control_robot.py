# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.

# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# 값 준비/갱신: Path, __file__ → MODEL_PATH. 다음 사용: model = mujoco.MjModel.from_xml_path(str(MODEL_PATH)) 에 전달됩니다.
# 계산 순서: Path(__file__).resolve().parents[1] 와 'SO-ARM100/Simulation/SO101/scene.xml' → 나눕니다.
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "SO-ARM100/Simulation/SO101/scene.xml"
)

# 값 준비/갱신: MODEL_PATH, mujoco, str → model. 다음 사용: data = mujoco.MjData(model) 에 전달됩니다.
model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
# 값 준비/갱신: model, mujoco → data. 다음 사용: data.ctrl[:] = np.clip(data.qpos[:6], model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]) 에 전달됩니다.
data = mujoco.MjData(model)

# 6개 위치 서보 액추에이터를 전제로 함
# 검증 기준: model.nu == 6가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
assert model.nu == 6
# 검증 기준: model.nq == 6가 참이어야 합니다; 거짓이면 AssertionError를 발생시킵니다.
assert model.nq == 6

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → joint_names. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# 관절 초기 위치를 제어 목표로 설정
# 값 준비/갱신: data, model, np → data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
data.ctrl[:] = np.clip(
    data.qpos[:6],
    model.actuator_ctrlrange[:, 0],
    model.actuator_ctrlrange[:, 1],
)

# 안전한 작은 목표각 변화
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → poses. 다음 사용: for idx, pose in enumerate(poses): 에 전달됩니다.
poses = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.25, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.25, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
]

# 값 준비/갱신: model → dt. 다음 사용: steps = int(duration / dt) 에 전달됩니다.
dt = model.opt.timestep
# 값 준비/갱신: 코드에 적힌 리터럴 상수 → max_speed. 다음 사용: data.ctrl[:] += np.clip(difference, -max_speed * dt, max_speed * dt) 에 전달됩니다.
max_speed = 0.5  # rad/s, 명령 변화율 제한

# === 처리 단위: move_to ===
# 입력: target, duration
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/control_robot.py
def move_to(target, duration=2.0):
    # 값 준비/갱신: float, np, target → target. 다음 사용: target = np.clip(target, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]) 에 전달됩니다.
    target = np.asarray(target, dtype=float)

    # 액추에이터 명령 범위 내로 제한
    # 값 준비/갱신: model, np, target → target. 다음 사용: difference = target - data.ctrl 에 전달됩니다.
    target = np.clip(
        target,
        model.actuator_ctrlrange[:, 0],
        model.actuator_ctrlrange[:, 1],
    )

    # 값 준비/갱신: dt, duration, int → steps. 다음 사용: for step in range(steps): 에 전달됩니다.
    # 계산 순서: duration 와 dt → 나눕니다.
    steps = int(duration / dt)

    # --- 반복 처리: range(steps)에서 항목을 하나씩 받아 step에 넣습니다. ---
    for step in range(steps):
        # 값 준비/갱신: data, target → difference. 다음 사용: data.ctrl[:] += np.clip(difference, -max_speed * dt, max_speed * dt) 에 전달됩니다.
        # 계산 순서: target 와 data.ctrl → 뺍니다.
        difference = target - data.ctrl

        # 목표 명령을 부드럽게 변경
        # 값 준비/갱신: difference, dt, max_speed, np → data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: max_speed 와 dt → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -max_speed 와 dt → 곱합니다 (배열이면 원소별 곱).
        data.ctrl[:] += np.clip(
            difference,
            -max_speed * dt,
            max_speed * dt,
        )

        mujoco.mj_step(model, data)

        # --- 조건 분기: step % 10 == 0를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: step 와 10 → 나머지를 구합니다.
        if step % 10 == 0:
            viewer.sync()
            # 계산 순서: dt 와 10 → 곱합니다 (배열이면 원소별 곱).
            time.sleep(dt * 10)

    print("Target:", np.round(target, 3))
    print("Actual:", np.round(data.qpos[:6], 3))

# --- 자원 범위: mujoco.viewer.launch_passive(model, data)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
with mujoco.viewer.launch_passive(model, data) as viewer:
    # --- 반복 처리: enumerate(poses)에서 항목을 하나씩 받아 (idx, pose)에 넣습니다. ---
    for idx, pose in enumerate(poses):
        # --- 조건 분기: not viewer.is_running()를 만족할 때 아래 블록을 실행합니다. ---
        if not viewer.is_running():
            break

        print(f"\nPose {idx}")
        move_to(pose)

    print("\nTest finished.")

    # 최종 자세 관찰
    # --- 반복 처리: range(int(3.0 / dt))에서 항목을 하나씩 받아 _에 넣습니다. ---
    # 계산 순서: 3.0 와 dt → 나눕니다.
    for _ in range(int(3.0 / dt)):
        # --- 조건 분기: not viewer.is_running()를 만족할 때 아래 블록을 실행합니다. ---
        if not viewer.is_running():
            break
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

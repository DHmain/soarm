# === 파일 역할: 명령행 실행 준비와 작업 진입 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.

# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from pathlib import Path
import mujoco

# 값 준비/갱신: Path, __file__ → model_path. 다음 사용: model = mujoco.MjModel.from_xml_path(str(model_path)) 에 전달됩니다.
# 계산 순서: Path(__file__).resolve().parents[1] 와 'SO-ARM100/Simulation/SO101/scene.xml' → 나눕니다.
model_path = (
    Path(__file__).resolve().parents[1]
    / "SO-ARM100/Simulation/SO101/scene.xml"
)

# 값 준비/갱신: model_path, mujoco, str → model. 다음 사용: data = mujoco.MjData(model) 에 전달됩니다.
model = mujoco.MjModel.from_xml_path(str(model_path))
# 값 준비/갱신: model, mujoco → data. 다음 사용: mujoco.mj_forward(model, data) 에 전달됩니다.
data = mujoco.MjData(model)

print("=== MuJoCo Model ===")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Timestep:", model.opt.timestep)

print("\n=== Joints ===")
# --- 반복 처리: range(model.njnt)에서 항목을 하나씩 받아 i에 넣습니다. ---
for i in range(model.njnt):
    # 값 준비/갱신: i, model → joint. 다음 사용: print(f'{i}: {joint.name}, qpos index={model.jnt_qposadr[i]}') 에 전달됩니다.
    joint = model.joint(i)
    print(
        f"{i}: {joint.name}, "
        f"qpos index={model.jnt_qposadr[i]}"
    )

print("\n=== Actuators ===")
# --- 반복 처리: range(model.nu)에서 항목을 하나씩 받아 i에 넣습니다. ---
for i in range(model.nu):
    # 값 준비/갱신: i, model → actuator. 다음 사용: print(f'{i}: {actuator.name}, range={model.actuator_ctrlrange[i]}') 에 전달됩니다.
    actuator = model.actuator(i)
    print(
        f"{i}: {actuator.name}, "
        f"range={model.actuator_ctrlrange[i]}"
    )

mujoco.mj_forward(model, data)
print("\nSO-101 Model Loaded Successfully!")


print("\n=== Actuator Configuration ===")

# --- 반복 처리: range(model.nu)에서 항목을 하나씩 받아 i에 넣습니다. ---
for i in range(model.nu):
    print(
        f"{model.actuator(i).name}: "
        f"gain={model.actuator_gainprm[i, 0]}, "
        f"bias={model.actuator_biasprm[i, :3]}, "
        f"ctrlrange={model.actuator_ctrlrange[i]}"
    )

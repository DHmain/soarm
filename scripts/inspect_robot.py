
from pathlib import Path
import mujoco

model_path = (
    Path(__file__).resolve().parents[1]
    / "SO-ARM100/Simulation/SO101/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

print("=== MuJoCo Model ===")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Timestep:", model.opt.timestep)

print("\n=== Joints ===")
for i in range(model.njnt):
    joint = model.joint(i)
    print(
        f"{i}: {joint.name}, "
        f"qpos index={model.jnt_qposadr[i]}"
    )

print("\n=== Actuators ===")
for i in range(model.nu):
    actuator = model.actuator(i)
    print(
        f"{i}: {actuator.name}, "
        f"range={model.actuator_ctrlrange[i]}"
    )

mujoco.mj_forward(model, data)
print("\nSO-101 Model Loaded Successfully!")


print("\n=== Actuator Configuration ===")

for i in range(model.nu):
    print(
        f"{model.actuator(i).name}: "
        f"gain={model.actuator_gainprm[i, 0]}, "
        f"bias={model.actuator_biasprm[i, :3]}, "
        f"ctrlrange={model.actuator_ctrlrange[i]}"
    )

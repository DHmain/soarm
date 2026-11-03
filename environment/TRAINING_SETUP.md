# CUDA / YOLO environment gate

Latest user requirement: obtain working CUDA and install official YOLO before further simulation training. No CPU fallback or replacement detector has been used. YOLO/ACT training has not started.

Observed in this agent session:

- Existing PyTorch `2.11.0+cu128`, CUDA build 12.8; CUDA is not available.
- NVIDIA 580.178.04 kernel driver and NVIDIA modules are loaded, and PCI GPU exists.
- `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm` are absent in this session. `/dev/nvidia-caps` directory alone is not sufficient.
- `nvidia-smi` fails. This does not establish that the host driver is broken; check an ordinary desktop terminal first.
- `pypi.org` DNS lookup fails in this session; Ultralytics is absent and installation attempts failed.
- The agent's managed execution profile cannot grant itself GPU device exposure, system device writes, or unrestricted network access. Driver reinstallation has not been attempted.

## Run in a normal desktop terminal

```bash
cd /home/ssafy/robotics/soarm_mujoco
nvidia-smi
bash scripts/setup_training_environment.sh
```

The setup first requires a successful CUDA tensor operation, then installs official Ultralytics and helper packages to project `.deps/` using `--no-deps`. This avoids replacing the existing PyTorch, torchvision or LeRobot installation. Other package requirements are expected from the existing lerobot environment; any import failure is reported and must be resolved before training.

If ordinary `nvidia-smi` also fails, capture that output before choosing a driver repair. Do not infer that reinstalling PyTorch will repair GPU device exposure. If this setup passes in a desktop terminal but the agent check still fails, the agent session needs GPU/network access or training must run in that terminal.

Final gate (uses project `.deps` automatically):

```bash
/home/ssafy/miniforge3/envs/lerobot/bin/python scripts/check_training_environment.py --require-yolo
```

Read `artifacts/environment/training-environment.json`. Require `cuda_compute_verified=true` and `yolo_import_verified=true`. A DNS success is not needed for already-installed offline training but downloading packages/weights requires network or supplied local artifacts.

Simulation preparation already added provisional `scenes/cube_box.xml` and `src/soarm/box_task.py`. A physical teacher rollout succeeded once. Wrist camera initial render was black and remains unverified; scene/camera alignment and all training stages remain incomplete. No simulator episode dataset or policy checkpoint has been generated.

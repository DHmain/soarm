# SO-101 × MuJoCo 실습 진행 요약

> 정리일: 2026-11-03  
> 목적: 현재 노트북의 기존 LeRobot 가상환경에서 SO-101을 MuJoCo로 시뮬레이션하고, 향후 자동 Pick & Place 및 학습용 에피소드 1,000개 생성으로 확장

## 1. 프로젝트 목표와 도구 선택

- **최종 목표:** SO-101 로봇의 가상 Pick & Place 수행 → 관찰값(카메라·관절 상태)과 액션 기록 → LeRobot 데이터셋 생성 → ACT 등의 모방학습 → 실제 로봇에서 검증.
- Isaac Sim은 고품질 카메라 렌더링과 확장성 측면에서 강점이 있지만 RTX 4050 Laptop 환경에서는 GPU 메모리 등 하드웨어 제약이 큼.
- **MuJoCo 선택 이유:** 비교적 가볍고 Python 기반 로봇 관절·접촉 물리 시뮬레이션과 순차적 에피소드 생성이 간편함. 단, 시뮬레이션 이미지와 실제 카메라 사이의 **Sim-to-Real Gap**은 별도로 검증 필요.
- **주의:** 시뮬레이션을 1,000번 실행하는 것과, 학습 가치가 있는 **성공적인 시연 에피소드 1,000개**를 확보하는 것은 다른 과제. 이를 위해 Expert Policy(IK·경로계획·그리퍼 시퀀스)와 성공 판정이 필요.

## 2. 실제 확인된 개발 환경

| 항목 | 확인 상태 |
|---|---|
| 가상환경 | Miniforge `lerobot` |
| Python 경로 | `/home/ssafy/miniforge3/envs/lerobot/bin/python` |
| Python | 3.12.16 |
| LeRobot | 0.6.0 (editable; 소스 `/home/ssafy/lerobot`) |
| MuJoCo | 3.8.1 |
| 실습 루트 | `~/robotics/soarm_mujoco` |
| `import mujoco`, `import decord`, `import lerobot` | 사용자 테스트 결과 정상 |
| `python -m mujoco.viewer` | 사용자 테스트 결과 정상 |
| `pip check` | `decord 0.6.0 is not supported on this platform` 출력 |

**결론:** 현재 LeRobot 가상환경을 그대로 사용. MuJoCo나 가상환경을 재설치할 필요 없음. `decord` 경고는 플랫폼 메타데이터 관련 가능성이 있으며 실제 import 테스트가 성공했으므로 당장 삭제·재설치는 보류. 이 메시지만으로 모든 영상 디코딩 기능이 검증된 것은 아님.

### 환경 점검에 사용한 명령

```bash
conda activate lerobot
which python
python --version
python -m pip show lerobot mujoco
python -m pip check
python -c "import mujoco; print('MuJoCo:', mujoco.__version__)"
python -c "import decord; print('Decord:', decord.__version__)"
python -c "import lerobot; print('LeRobot OK')"
python -m mujoco.viewer
```

## 3. SO-101 모델 확보와 Viewer

기존 안내에서 사용하는 모델 저장소: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101).

```bash
cd ~/robotics/soarm_mujoco

git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/TheRobotStudio/SO-ARM100.git
cd SO-ARM100
git sparse-checkout set Simulation/SO101

ls Simulation/SO101
cd Simulation/SO101
python -m mujoco.viewer --mjcf=scene.xml
```

- 실제로 모델 파일을 로드하여 `inspect_robot.py`가 성공했으므로 **모델 로딩은 완료**.
- 모델 파일은 실행 시 참조하는 상대경로(메시 등)가 맞아야 함.
- 기준 파일 경로: `~/robotics/soarm_mujoco/SO-ARM100/Simulation/SO101/scene.xml`.

## 4. `inspect_robot.py` 실행 결과 — 실제 검증됨

사용자가 출력한 값:

```text
=== MuJoCo Model ===
Bodies: 8
Joints: 6
Actuators: 6
Timestep: 0.002

=== Joints ===
0: shoulder_pan, qpos index=0
1: shoulder_lift, qpos index=1
2: elbow_flex, qpos index=2
3: wrist_flex, qpos index=3
4: wrist_roll, qpos index=4
5: gripper, qpos index=5

=== Actuators ===
0: shoulder_pan, range=[-1.91986  1.91986]
1: shoulder_lift, range=[-1.74533  1.74533]
2: elbow_flex, range=[-1.69  1.69]
3: wrist_flex, range=[-1.65806  1.65806]
4: wrist_roll, range=[-2.74385  2.84121]
5: gripper, range=[-0.17453  1.74533]

SO-101 Model Loaded Successfully!
```

| 관절 | 액추에이터 제어 범위 (rad) |
|---|---:|
| shoulder_pan | -1.91986 ~ 1.91986 |
| shoulder_lift | -1.74533 ~ 1.74533 |
| elbow_flex | -1.69000 ~ 1.69000 |
| wrist_flex | -1.65806 ~ 1.65806 |
| wrist_roll | -2.74385 ~ 2.84121 |
| gripper | -0.17453 ~ 1.74533 |

- 모델은 **6개 관절, 6개 액추에이터**를 가짐(팔 관절 5개 + 그리퍼 1개).
- `model.opt.timestep = 0.002초` → 물리 적분 주기 500Hz. **정책 제어/에피소드 기록을 500Hz로 해야 한다는 뜻은 아님**. 예: 30Hz 기록은 여러 물리 스텝마다 한 번 수행.
- `data.qpos`: 실제 시뮬레이션 관절 좌표, `data.ctrl`: 액추에이터에 보내는 제어 입력.
- `ctrlrange`만으로 액추에이터가 **위치 서보인지 토크 제어인지** 단정할 수 없음. 제어 코드 실행 전에 XML 또는 게인/바이어스 설정 확인 필요.

## 5. 현재 단계: 관절 및 그리퍼 제어 테스트 (아직 성공 여부 미확인)

이전 대화에서 `control_robot.py` 작성안을 제공했지만 **사용자가 실제로 실행·검증했다는 결과는 아직 없음**.

우선 액추에이터 설정 확인 코드를 기존 `inspect_robot.py` 뒤에 추가:

```python
print("\n=== Actuator Configuration ===")
for i in range(model.nu):
    print(
        f"{model.actuator(i).name}: "
        f"gain={model.actuator_gainprm[i, 0]}, "
        f"bias={model.actuator_biasprm[i, :3]}, "
        f"ctrlrange={model.actuator_ctrlrange[i]}"
    )
```

### 제어기 실험 핵심 구조

아래는 **위치 제어 액추에이터임을 확인한 경우**의 간단한 제어 원리 예시다. 완성된 로봇 제어기/안전 검증 코드가 아님.

```python
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np

model_path = Path.home() / "robotics/soarm_mujoco/SO-ARM100/Simulation/SO101/scene.xml"
model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

# 제어기 타입이 위치 서보인지 먼저 확인할 것
assert model.nu == 6

target = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
target = np.clip(target, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])

with mujoco.viewer.launch_passive(model, data) as viewer:
    for _ in range(1000):
        if not viewer.is_running():
            break
        data.ctrl[:] += np.clip(target - data.ctrl[:], -0.001, 0.001)
        mujoco.mj_step(model, data)
        viewer.sync()

print("target:", target)
print("actual:", data.qpos[:6])
```

> 위 예시는 시뮬레이션 시간만 진행하며 실시간 재생을 보장하지 않음. 관절 각도 목표와 측정값, 진동, 충돌, 그리퍼 개폐 방향을 확인해야 함.

**통과 기준**

1. Viewer에서 관절별 명령에 따른 움직임 확인.
2. `ctrlrange` 이탈 없이 명령 적용.
3. `data.qpos`가 목표를 대체로 추종하고 심한 진동/발산 없음.
4. 그리퍼 열림·닫힘 방향 확인.
5. 이상 시 액추에이터 타입, 초기 `data.ctrl`, 중력·마찰·서보 게인을 점검.

## 6. 이후 로드맵

| 단계 | 작업 | 현재 상태 | 산출물 |
|---|---|---|---|
| 0 | LeRobot/MuJoCo 환경 확인 | **완료** | 패키지 확인, Viewer 실행 |
| 1 | SO-101 MJCF 로딩·구조 검사 | **완료** | `inspect_robot.py` 출력 |
| 2 | 관절·그리퍼 제어 | **예정/검증 필요** | `control_robot.py` |
| 3 | 테이블·큐브·카메라 구성 | 예정 | 작업 환경 XML, 렌더 테스트 |
| 4 | Expert Policy 구현 | 예정 | IK/경로계획, 파지 상태머신 |
| 5 | 에피소드 10개 수집 | 예정 | 상태·액션·영상 로그 |
| 6 | 100개 시험 및 성공률 분석 | 예정 | 실패 분석, 리셋 검증 |
| 7 | 성공 에피소드 1,000개 확보 | 예정 | LeRobotDataset 변환/저장 |
| 8 | ACT 학습 및 실기 평가 | 예정 | 정책, 실제 SO-101 검증 결과 |

### 권장 초기 실험 설정

- 환경 수: 1개(순차 수집)
- RGB 카메라: 1개부터 시작, 128~256px급 영상 시험
- 정책/기록 주기: 30Hz를 초기 목표로 설정(물리 스텝 0.002초와 분리)
- 처음 10개 에피소드에서 반드시 영상·상태·액션의 시간 정합성을 확인
- 큐브 위치·조명·마찰 등을 변화시키되, 처음에는 위치만 랜덤화하여 디버깅
- 성공한 시연만 사용할지 실패 에피소드도 저장할지 **목적과 학습 방식에 따라 결정**

## 7. 다음 실행 명령

```bash
conda activate lerobot
cd ~/robotics/soarm_mujoco
python inspect_robot.py  # 액추에이터 게인·바이어스 출력 추가 후 실행
# 액추에이터가 위치 서보임을 확인한 다음:
python control_robot.py
```

**다음 확인 포인트:** `control_robot.py`를 실제 실행해 각 관절이 움직이는지, 목표와 실제 관절 위치 차이는 얼마인지 기록한다. 이후 제어 클래스를 작성하고 Pick & Place로 확장한다.

---

## 참고 링크

- [MuJoCo 공식 문서](https://mujoco.readthedocs.io/)
- [SO-ARM100 / SO101 Simulation 모델](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)
- [LeRobot GitHub](https://github.com/huggingface/lerobot)

*이 문서는 대화 중 사용자가 직접 확인한 결과와 아직 검증하지 않은 구현 계획을 구분하여 정리함.*

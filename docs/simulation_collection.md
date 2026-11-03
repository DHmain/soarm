# 영상 기반 시뮬레이션 에피소드 생성

## 현재 구현과 검증 범위

실행 경로는 준비했다. **Codex 세션은 CUDA 장치가 보이지 않아 live YOLO 제어 또는 실제 학습용 에피소드를 생성하지 않았다.** 다음 시험을 구분한다.

| 항목 | 수행한 검사 |
|---|---|
| 제어 기계 동작 | 명시적 센서 test double로 초기 위치 3종의 파지·상자 투입 성공 |
| 구동 조건 | 수직 경로·특이점·분기·관절 명령 제한 및 1mm 초과 비의도 접촉 중단 |
| 기록기 | 임시 합성 데이터 2개/총 30프레임 저장·H.264 전체 디코딩·LeRobot 재로딩 |
| 시각·Action | 30Hz 표본 시각 최대 약 1.33ms 양자화, 같은 sim time의 두 영상·상태, 다음 tick까지 Action 유지 |
| 학습 데이터 보호 | fixture/replay 관측은 성공 플래그가 있어도 export 거부 |
| live 폐루프 | GPU 일반 터미널에서 아래 실행 후 결과 확인 필요 |

기계 동작/직렬화 시험은 임시·테스트 입력이다. 이를 성공적인 YOLO 시연으로 계산하지 않으며 학습 contract를 만들지 않는다. 현실 성공 시연 10개는 별도 데이터이고 여기에서 합치지 않는다.

## 한 번에 진행할 명령

GPU가 보이는 일반 터미널에서:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
bash scripts/collect_simulation.sh --episodes 10 --max-attempts 30
```

순서:

1. 실제 CUDA 계산과 공식 YOLO import 확인. CPU 대체 없음.
2. 필요하면 `.deps`의 Polars 런타임 보완.
3. `validate_positions --mode live --scenes 30`: 새 CUDA 추론을 사용한 정지 3D 검증.
4. `validate_vision --trials 3`: 영상 추정으로 실제 물리 파지·투입 검증.
5. 위 gate가 통과한 경우에만 성공 시연 10개 수집. 최대 30회 시도하며 실패는 버리고 이유·이미지를 남김.
6. 저장 영상 전체 디코딩과 Action/상태/시간 정합·LeRobot 재로딩 검사.
7. 검사를 통과한 데이터에만 `training_contract.json` 생성.

어느 단계든 실패하면 script는 멈춘다. 검출·특이점·충돌 조건을 느슨하게 하거나 정답 좌표로 바꿔 계속하지 않는다. 이 명령은 ACT 학습이나 실제 로봇 구동을 시작하지 않는다.

## src 파일

| 경로 | 기능 |
|---|---|
| `src/soarm/perception/observer.py` | 새 RGB-D+YOLO 관측, 신뢰도·유효값·관측 나이 |
| `src/soarm/control/vision_expert.py` | 추정 좌표 기반 상태머신, truth fallback 금지 |
| `src/soarm/control/validate_vision.py` | live 물리 시연 검증·실패 영상 저장 |
| `src/soarm/recording/episode.py` | 30Hz row 수집, held Action 확인, 성공 live 관측만 export |
| `src/soarm/recording/collect.py` | gate 확인·수집·완료 contract |
| `src/soarm/recording/validate_dataset.py` | 시간·영상 수·RGB 압축 fingerprint·재로딩 검사 |
| `src/soarm/progress.py` | 실행 근거에 따라 Codex JSON 상태 갱신 |

## 제어 변경

- 기존 world-X 25mm 빼기 대신 `grasp_center` site를 제어한다. 자세는 기존 `gripperframe`의 approach 축으로 제어한다. 위치와 자세 기준을 분리해 기존 가시화 marker와 학습 영상은 보존한다.
- 현재 가상 jaw의 tip-reference offset은 cube 중심 아래 7.5mm로 명시했다. 실제 로봇 TCP 보정값이 아니다.
- cube의 높이와 box rim 추정값으로 파지·상승·해제 높이를 계산한다.
- 전체 영상으로 cube/box를 관측하고, 접근 후 wrist 정렬을 확인한다. 보정 후 수직 하강하며 close 전에 wrist를 재확인한다.
- 들어 올린 후 front에서 box를 재관측한다. 검출 불일치/유실 시 중단한다.
- 그리퍼를 좁은 상자 내부에서 벌리지 않도록 rim 위에서 해제하고 cube가 내부 바닥으로 내려가게 한다.
- 실제 접촉은 매 physics step 검사한다. cube와 두 jaw의 파지 접촉, cube와 지지면 접촉은 허용한다. 의도하지 않은 robot/environment 또는 self 접촉이 1mm보다 깊으면 중단한다. 이는 soft-contact 시뮬레이션 거부 기준이며 연속 경로의 무충돌 증명이나 실제 장치 안전 인증이 아니다. 카메라는 현재 관측 모델이며 하우징·케이블의 충돌 형상과 질량은 아직 모델링하지 않았다.
- 첫 10개는 cube XY ±2mm, box XY ±1mm의 작은 변화와 초기 yaw 0을 사용한다. 넓은 위치·yaw 일반화 결과로 확대 해석하지 않는다.

## 기록 계약

물리 500Hz, 정책/기록 30Hz. Action은 매 tick에서만 바뀌고 다음 tick까지 유지한다. 관측은 해당 명령 실행 전 상태이며 두 영상 모두 그 순간 sim time에서 렌더링한다. 500/30이 정수가 아니므로 16/17 step 간격이 섞이고 실제 획득 시각과 명목 시각의 차이를 함께 저장한다.

영상은 RGB 160×120 두 개다. 인식은 기존 320×240 RGB-D로 수행하고, 저장 RGB만 종횡비를 유지해 축소한다.

| 필드 | 의미 |
|---|---|
| `observation.images.front/wrist` | 두 RGB 관측 |
| `observation.state` | 팔 5관절+gripper 실제 rad 상태 |
| `action` | 다음 제어 구간에 유지할 6개 목표 rad 값 |
| `observation.environment_state` | cube/box의 마지막 영상 추정·yaw·confidence·age·valid, 총 14차원 |
| `observation.sim_timestamp` | 양자화된 실제 physics 시각 |
| `observation.camera_timestamps` | 두 영상 획득 sim time |
| `observation.phase` | 상태머신 단계, 현재 ACT 기본 입력에는 포함하지 않음 |
| `observation.rgb_mean` | 압축 전 평균 RGB, 인코딩 정합 검사 보조값 |

YOLO 추론은 모든 저장 프레임마다 실행하지 않고 주요 동작 전환 지점에서 실행한다. 마지막 측정은 age와 valid를 포함하며 0.5초보다 오래되면 valid=0이다. 이동한 cube의 truth pose나 정확한 실시간 추적값으로 채우지 않는다. 수집 중 시뮬레이션은 인식 계산을 기다리므로 wall-clock 실시간 동작을 검증한 것이 아니다.

## 완료 결과

기본 데이터:

```text
data/episodes/cube_box_v1/
├── meta/
├── data/
├── videos/
├── validation_report.json
├── training_contract.json
└── collection_manifest.json
```

로컬 ID는 `local/so101_cube_box_v1`이다. `artifacts/control/latest_simulation_dataset.json`에 실제 경로·ID·개수가 기록된다. 성공/실패 시도와 원인·실패 이미지는 `artifacts/control/collection_<timestamp>/`에, 콘솔 전체는 `collection-console-<timestamp>.log`에 저장한다.

확인:

```bash
cat artifacts/control/latest_simulation_dataset.json
cat data/episodes/cube_box_v1/validation_report.json
cat data/episodes/cube_box_v1/training_contract.json
```

독립 재검사:

```bash
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python -m soarm.recording.validate_dataset \
  --root data/episodes/cube_box_v1 \
  --repo-id local/so101_cube_box_v1
```

기존 root는 덮어쓰거나 자동 resume하지 않는다. 중단·실패로 일부만 저장된 경우 contract가 없으며 ACT 학습에 넣지 않는다. 새 실행은 새 root/ID를 쓴다.

```bash
bash scripts/collect_simulation.sh \
  --episodes 10 --max-attempts 30 \
  --root data/episodes/cube_box_v2 \
  --repo-id local/so101_cube_box_v2
```

## 수집 완료 후 ACT

성공 10개와 검증 contract가 실제 존재하는 경우에만:

```bash
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python -u src/soarm/training/train_act.py \
  --root data/episodes/cube_box_v1 \
  --repo-id local/so101_cube_box_v1 \
  --steps 500 --batch 4 --chunk-size 16
```

이는 첫 offline 학습 시험이다. 10개/500 steps로 새로운 위치의 조작 성공을 보장하지 않는다. checkpoint와 offline loss 검증 뒤 별도 정책 rollout 평가가 필요하다.

## 개발용 검사 — 학습 시연이 아님

```bash
python -m unittest discover -s tests
python src/soarm/control/check_mechanics.py
python src/soarm/recording/check_api.py
```

`check_mechanics`는 명시적 센서 test double로 제어 물리를 검사한다. `check_api`는 임시 합성 데이터 2개를 저장·검사한 뒤 삭제한다. 어느 것도 live gate를 대신하지 않으며 학습 contract를 만들지 않는다.

진행 상태는 실행 중 `context/state.json`, `context/training_plan.json`에 기록된다. source/checkpoint가 바뀌면 이전 gate를 재사용하지 않고 재검증한다.

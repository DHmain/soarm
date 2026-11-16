# 시뮬레이션 학습 실행 순서와 입력값

## 빨간 큐브 파지 먼저 학습하기 — 2026-11-16

파지 전용 경로는 [cube_grasp_training.md](cube_grasp_training.md)를 따른다. `bash scripts/train_cube_grasp.sh`가 CUDA·정지 위치·물리 파지 검증, 성공 10개 수집/검사, ACT 500 update를 순서대로 수행한다. 과거 상자 투입용 학습 데이터와 별도 root를 사용한다. 실제 실행 결과는 `context/state.json`의 `cube_grasp_training`과 실행 `run.json`을 확인한다. 이 경로의 완료는 전체 cube-in-box V05/V06 완료나 학습 정책 rollout 성공을 뜻하지 않는다.

## 현재 실행 가능한 범위

- `src/soarm/training/`에 데이터 준비·검사·YOLO 학습·평가·ACT 학습 코드를 둔다.
- 지금은 **YOLO용 합성 이미지 600장**이 준비되어 있다. 실제 학습 실행 여부와 결과는 `context/state.json`, `context/training_plan.json`, `artifacts/training/`에서 확인한다.
- ACT 학습 실행부와 V04 정지 RGB-D 추정, V05 제어기, V06 기록기를 작성했다. **live 인식·영상 기반 구동·시연 수집의 실제 GPU 실행은 아직 미검증**이다. 현재 YOLO 이미지 폴더를 ACT 데이터로 사용하면 안 된다.
- GPU가 보이는 일반 데스크톱 터미널에서 실행한다. Codex 제한 세션에서 GPU가 보이지 않으면 CPU로 우회하지 않는다.
- 이 문서의 명령은 실제 로봇을 구동하거나 데이터를 외부에 업로드하지 않는다.

## 파일 구성

```text
src/soarm/training/
├── common.py              # 프로젝트 경로, 로컬 패키지, CUDA 검사
├── prepare_detection.py   # 큐브·상자 합성 이미지와 YOLO 라벨 생성
├── validate_detection.py  # 라벨·이미지·분리 검증
├── train_yolo.py          # 공식 YOLO GPU 학습 + test 평가
├── evaluate_yolo.py       # checkpoint 평가 또는 이미지 예측
└── train_act.py           # 검증된 행동 데이터셋으로 ACT GPU 학습
```

기존 `scripts/prepare_detection_data.py`, `scripts/validate_detection_data.py`, `scripts/train_yolo_sim.py`는 위 코드를 호출하는 호환 진입점이다. 학습 구현을 두 곳에서 따로 수정하지 않는다.

## 1. 새 터미널을 열면 먼저 입력

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export MUJOCO_GL=egl
```

아래 명령은 모두 같은 터미널에서 실행한다. 새 터미널에서는 이 단계를 반복한다. 코드 파일은 직접 실행하거나 `python -m soarm.training.<모듈명>`으로 실행할 수 있다.

## 2. GPU와 YOLO 확인

```bash
nvidia-smi
python scripts/check_training_environment.py --require-yolo --output artifacts/environment/manual-training-check.json
```

확인할 값:

```text
cuda_compute_verified: true
yolo_import_verified: true
ready: true
```

환경이 준비되지 않았다면 다음을 실행한다.

```bash
bash scripts/setup_training_environment.sh
```

기존 사용자 터미널에서는 RTX 4050 Laptop GPU와 공식 Ultralytics 8.4.199가 확인되었다. `--no-deps` 설치로 빠진 Polars 바이너리가 있으면 다음 명령으로 보완한다. 일괄 실행 스크립트도 이를 자동 실행한다.

```bash
python scripts/install_yolo_runtime.py
```

기존 PyTorch·LeRobot은 교체하지 않고 추가 패키지는 프로젝트 `.deps/`에 저장한다.

## 3. YOLO 데이터 준비 — 기존 600장이 있으면 생성 생략

다음 두 파일이 있으면 바로 4단계로 간다.

```bash
ls data/detection/cube_box_v1/dataset.yaml
ls data/detection/cube_box_v1/manifest.json
```

데이터가 없을 때만 실행한다.

```bash
python src/soarm/training/prepare_detection.py \
  --scenes 300 \
  --seed 101 \
  --root data/detection/cube_box_v1
```

입력값:

| 옵션 | 의미 | 기본값 |
|---|---|---|
| `--scenes` | 서로 다른 장면 수, 각 장면에서 두 시점 생성 | 300 |
| `--seed` | 재현용 난수 seed | 101 |
| `--root` | 새 탐지 데이터 저장 폴더 | `data/detection/cube_box_v1` |

기존 manifest가 있으면 덮어쓰지 않는다. 새 데이터가 필요하면 `--root data/detection/cube_box_v2`처럼 다른 경로를 지정한다.

산출물은 `images/{train,val,test}/`, `labels/{train,val,test}/`, `dataset.yaml`, `manifest.json`이다. 클래스는 0=`cube`, 1=`box`이다. 300개 장면 기준 이미지 600장을 train/val/test 420/120/60장으로 장면 단위 분리한다.

## 4. 데이터 검사

```bash
python src/soarm/training/validate_detection.py \
  --root data/detection/cube_box_v1
```

`valid: true`를 확인한다. 라벨 좌표·클래스, 이미지와 라벨 수, 장면/이미지 중복에 의한 split 누출을 검사한다. `validation.json`에 manifest 해시를 저장한다. 데이터를 변경했다면 다시 검사해야 한다.

## 5. YOLO 학습 시작

### 권장: 환경 확인부터 학습까지 한 번에

```bash
bash scripts/train_simulation.sh --epochs 40 --batch 8
```

이 명령은 활성화 → CUDA/YOLO 확인 → 누락 런타임 보완 → 기존 데이터 확인 또는 생성 → 데이터 검사 → `src`의 YOLO 학습 순으로 실행한다. **ACT까지 자동 실행하는 명령은 아니다.**

### 또는 `src` 학습 파일 직접 실행

2~4단계가 통과한 상태에서 실행한다.

```bash
python -u src/soarm/training/train_yolo.py \
  --data data/detection/cube_box_v1/dataset.yaml \
  --model yolo11n.pt \
  --epochs 40 \
  --batch 8
```

| 옵션 | 의미 |
|---|---|
| `--data` | 사용할 YOLO 데이터 YAML. 이미지 폴더만 지정하지 않는다. |
| `--model` | 공식 사전학습 가중치 이름 또는 로컬 가중치 경로 |
| `--epochs` | 최대 학습 epoch 수. 기본 early stopping은 patience 12 |
| `--batch` | 배치 크기. 기본 8, GPU 메모리 부족이면 4로 낮춰 새 실행 |
| `--run-name` | 선택 사항. 지정하지 않으면 timestamp로 새 실행 폴더 생성 |

기본 모델은 공식 YOLO11n이며 입력 크기는 320, seed 101, GPU 0이다. 첫 실행에 필요한 공식 가중치는 네트워크로 받아 `artifacts/training/pretrained/`에 저장한다. `.yaml` 모델을 명시하면 사전학습이 아닌 처음부터 학습이므로 결과를 구분한다.

기존 이름의 실행 폴더를 재사용하지 않는다. 위 명령을 다시 실행하면 새 학습이며, checkpoint 이어 학습 기능으로 해석하지 않는다.

## 6. YOLO 완료 확인과 예측 보기

```bash
cat artifacts/training/latest_yolo.json
```

성공한 실행은 다음을 남긴다.

```text
artifacts/training/yolo_cube_box_<timestamp>/
├── run.json
├── results.csv
├── weights/best.pt
├── weights/last.pt
└── test/                  # 보류된 test split 평가 출력
```

`run.json`에서 `status: completed`, test metrics와 checkpoint 경로를 확인한다. `latest_yolo.json`이 없으면 학습이 완료되지 않았거나 실패한 것이므로 콘솔과 해당 실행의 `run.json`을 확인한다.

최근 완료 모델로 test 이미지의 검출 결과를 저장한다.

```bash
python src/soarm/training/evaluate_yolo.py \
  --source data/detection/cube_box_v1/images/test
```

기본 `latest_yolo.json` 대신 특정 가중치를 사용할 때는 `--weights`에 **실제로 존재하는** `best.pt` 경로를 지정한다.

전체 test 지표를 다시 계산하려면:

```bash
python src/soarm/training/evaluate_yolo.py \
  --data data/detection/cube_box_v1/dataset.yaml \
  --split test
```

결과는 새 `artifacts/training/yolo_evaluation_<timestamp>/` 폴더에 저장한다. 큐브/상자의 누락·오탐·가림을 확인한다. 탐지 성공을 3D 위치 추정이나 파지 성공으로 간주하지 않는다.

## 7. ACT 전에 반드시 완료할 작업 — live 검증과 수집 실행 필요

V04의 RGB-D 위치 추정 코드와 정지 replay 검증을 추가했다. [3D 위치 추정 안내](position_estimation.md)를 먼저 확인한다. live GPU 재검증과 V05 폐루프 제어·V06 수집은 여전히 필요하다.

영상 제어기와 수집기를 구현했다. [시뮬레이션 수집 실행 안내](simulation_collection.md)의 `bash scripts/collect_simulation.sh --episodes 10`으로 live 좌표 검증 → 물리 시연 3회 검증 → 성공 10개 저장·재검사를 수행한다. 현재 Codex 세션에서는 GPU가 보이지 않아 live 결과는 아직 없다. YOLO 이미지를 행동 데이터로 간주하지 않는다.

1. 구현한 V04의 `front` 3D 위치·상자 내부 영역 추정을 live GPU와 독립 배치에서 추가 확인한다.
2. `wrist`로 파지 정렬을 재확인하고 영상 기반 Expert를 검증한다(V05).
3. 두 영상·관절 상태·인식 결과·다음 구간의 목표 Action을 30Hz로 기록한다(V06).
4. 성공 시연 10개를 LeRobotDataset으로 저장하고 재로딩·시간 정합성을 확인한다.

상자 위치는 `front` 영상에서 추정한다. 시뮬레이터 정답은 라벨·명시된 교사·평가용으로 분리한다. 수직 하강/상승과 특이점·분기·충돌 거부 조건을 유지한다.

예정 저장 위치는 `data/episodes/cube_box_v1/`, 예정 로컬 dataset ID는 `local/so101_cube_box_v1`이다. 수집기가 다른 실제 이름을 사용하면 8단계의 입력값도 그 이름으로 바꾼다. 기존 DAY2의 공 과제 데이터와 자동 병합하지 않는다.

ACT 입력 데이터는 최소한 다음을 포함해야 한다.

| 키 | 내용 |
|---|---|
| `observation.images.front` | 전체 RGB |
| `observation.images.wrist` | 그리퍼 RGB, front와 같은 tensor 해상도 |
| `observation.state` | 팔 5관절+그리퍼 실제 상태, 고정 순서 |
| `observation.environment_state` | 영상 추정 큐브·상자 위치와 신뢰도·유효값 등, 이름·순서 고정 |
| `action` | 다음 제어 구간의 팔 5관절+그리퍼 목표 위치 |

단위는 팔/그리퍼 rad, 위치 m이며 기록은 30Hz이다. metadata의 feature 차원과 실제 값이 일치해야 한다.

검증된 수집기는 데이터셋 루트에 `training_contract.json`도 생성해야 한다. 필수 계약은 아래와 같다.

| 필드 | 수집·검증 후 기록할 값 |
|---|---|
| `schema_version` | 1 |
| `fps` | 30 |
| `perception_source` | `image_estimates` |
| `box_pose_source` | `front_image_estimate` |
| `synchronization_verified` | 실제 검사를 통과한 경우에만 true |
| `action_semantics` | `joint_position_targets_next_control_interval` |
| `units` | `arm_rad_gripper_rad` |
| `environment_feature_names` | 실제 환경 입력의 이름을 순서대로 나열한 배열 |
| `validation_report` | 데이터셋 루트 기준 실제 검증 보고서 경로 |

이 파일은 수집 검증의 산출물이다. **검사 없이 true를 수동 작성해 학습 검사를 우회하지 않는다.**

## 8. 검증된 행동 데이터가 생긴 뒤 ACT 첫 학습

7단계를 완료한 경우에만 실행한다. 아래 경로와 ID가 실제 수집 결과인지 먼저 확인한다.

```bash
python -u src/soarm/training/train_act.py \
  --root data/episodes/cube_box_v1 \
  --repo-id local/so101_cube_box_v1 \
  --steps 500 \
  --batch 4 \
  --chunk-size 16 \
  --seed 101
```

| 옵션 | 의미 |
|---|---|
| `--root` | 기존 LeRobot **행동** 데이터셋 루트. `meta/info.json`과 데이터 계약 필요 |
| `--repo-id` | 그 데이터셋의 실제 ID |
| `--steps` | optimizer update 수. YOLO의 epochs와 다름 |
| `--batch` | 샘플 배치 수. 메모리 부족 시 2로 낮춰 새 실행 |
| `--chunk-size` | 한 관측에서 예측하는 Action 시퀀스 길이 |
| `--seed` | episode 분리·난수 재현 기준 |

첫 실행은 파이프라인 확인용 소규모 학습이다. 최소 2개 episode가 필요하며 train/validation은 episode 단위 약 80/20으로 나눈다. tabular 정규화 통계는 train episode에서만 계산한다. 두 이미지에는 고정 RGB 정규화를 쓴다.

현재 실행부는 작은 ACT(dim 128, encoder 2층, chunk 기본 16)와 **사전학습하지 않은 ResNet18**을 사용한다. 500 steps 통과를 조작 정책 성능 확보로 해석하지 않는다. 충분한 시연과 별도 평가가 필요하다.

산출물:

```text
artifacts/training/act_cube_box_<timestamp>/
├── run.json
├── metrics.jsonl
├── best/                  # 정책 config·가중치·전후처리기·optimizer state
└── last/
```

마지막에는 저장된 best 모델을 재로딩해 출력 유한성을 검사하고 `latest_act.json`을 기록한다. 이 명령은 학습과 오프라인 검증만 수행하며 로봇 rollout이나 실제 구동을 시작하지 않는다. 현재 CLI에는 checkpoint resume 옵션이 없으므로 재실행을 이어 학습으로 간주하지 않는다.

## 9. 학습 후 단계

보류한 장면에서 학습 정책을 실행하고 투입 성공률·검출 오차·구동 제약 위반·중단·Expert 개입률을 측정한다(V09). 이 평가기는 아직 미구현이며, 단순 validation loss만으로 '상자에 넣는 Action 학습 완료'를 선언하지 않는다.

## 오류별 조치

| 메시지/현상 | 조치 |
|---|---|
| CUDA 불가 | 일반 터미널의 `nvidia-smi`와 실제 CUDA 연산 검사. CPU로 대체하지 않음 |
| Polars binary/PySeries 오류 | `python scripts/install_yolo_runtime.py` |
| 데이터가 이미 존재 | 생성은 건너뛰고 검사. 새 데이터는 다른 root 사용 |
| validation missing/stale | 해당 탐지 root로 `validate_detection.py` 재실행 |
| 가중치 다운로드 실패 | 네트워크가 되는 터미널에서 실행하거나 공식 로컬 가중치를 `--model`로 지정 |
| CUDA OOM | batch를 줄여 새 실행. 기존 결과는 보존 |
| ACT dataset/contract 없음 | 7단계를 완료해야 함. YOLO 데이터나 빈 contract로 대체하지 않음 |

## Codex 진행 추적

- `context/state.json`: 현재 상태·장치 환경·다음 작업.
- `context/training_plan.json`: V01~V10 단계의 상태·근거·미해결 항목.
- YOLO/ACT 실행부는 실제 시작·완료·실패 시 해당 JSON과 실행 보고서를 갱신한다.
- 학습 파일 작성, 학습 실행, 지표 검증, 실제 조작 성공을 서로 구분한다.
- 사용자 요구의 배경과 전체 단계 수락 기준은 [vision_training_workflow.md](vision_training_workflow.md)를 참고한다.

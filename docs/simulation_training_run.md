# 시뮬레이션 학습 실행 — 1차 YOLO

최신 코드 위치와 단계별 입력 명령은 [training_commands.md](training_commands.md)를 참조한다. 구현은 `src/soarm/training/`에 있고 기존 scripts Python 명령은 호환 진입점이다.

현재 사용자 일반 터미널에서 CUDA 실제 행렬 연산과 공식 Ultralytics 8.4.199 import가 통과했다. RTX 4050 Laptop GPU, PyTorch 2.11.0+cu128 환경이다. Codex 제한 세션은 같은 파일을 읽을 수 있으나 GPU 장치가 노출되지 않는다. CPU 학습으로 대체하지 않는다.

## 준비 완료

- 프로젝트 전용 `scenes/cube_box.xml`: 큐브·충돌 상자·고정 `front` 카메라.
- `gripper` body에 고정한 `wrist` 카메라: 사용자 오프셋과 20도 기울기에 대한 명시적 임시 좌표 가정. 실제 보정 완료가 아니다.
- `artifacts/training/checked_front.png`, `checked_wrist.png`: 접근 자세에서 두 시점 확인.
- `data/detection/cube_box_v1/`: 300개 장면, RGB 이미지 600장과 visible segmentation 기반 YOLO `cube`/`box` 라벨.
- train/val/test = 420/120/60장, 장면 seed 단위 분리. 각 장면의 두 카메라는 같은 split. 검출 유실·가림·빈 시점 포함.
- `validation.json`: 좌표 범위·이미지 수·두 클래스 존재·장면 및 동일 이미지 split 누출 검사 통과.
- 기존 구동 제약 및 카메라/충돌 형상 테스트 7개 통과. 초기 privileged teacher의 상자 투입은 1회 성공했으나 다양한 위치의 물리 파지와 영상 기반 폐루프 성공을 검증한 것은 아니다.

## 실행 (GPU가 보이는 일반 터미널)

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
bash scripts/train_simulation.sh
```

`train_simulation.sh`는 환경을 활성화하고 실제 CUDA 연산·YOLO import를 검사한다. 설치 시 `--no-deps` 때문에 누락된 Polars 바이너리 런타임이 있으면 **그 런타임만** `.deps`에 보완한다. 기존 PyTorch/LeRobot 환경을 교체하지 않는다. 이어 데이터 검사를 하고 정식 YOLO11n으로 cube/box detector를 학습한다.

기본값: 공식 `yolo11n.pt` 사전학습 가중치, GPU 0, 이미지 크기 320, batch 8, 최대 40 epochs, early stopping patience 12, seed 101, workers 0. 필요한 가중치는 일반 터미널의 네트워크로 받아 프로젝트 `artifacts/training/pretrained/`에 둔다. 설치한 Ultralytics에서 제공하는 모델과 학습 API를 사용하며 대체 검출기를 구현하지 않았다.

```bash
# OOM 등으로 batch 조정이 필요한 경우 새 실행:
bash scripts/train_simulation.sh --batch 4 --epochs 40
```

이 명령은 **YOLO 단계만 실행**한다. ACT가 학습됐다고 간주하지 않는다. 재실행마다 다른 실행 폴더를 사용하며 기존 checkpoint를 덮어쓰지 않는다.

## 확인할 결과

- `artifacts/training/yolo_cube_box_<timestamp>/weights/best.pt`
- 같은 실행 폴더의 `run.json`, `results.csv`와 시각화 파일
- `test/`: train/val과 분리한 test split 검출 평가
- `artifacts/training/latest_yolo.json`: 완료된 실행과 checkpoint 포인터
- `artifacts/training/yolo-console-<timestamp>.log`: 콘솔 기록

학습 시작/완료/실패 시 `context/training_plan.json`, `context/state.json`에 V03 결과를 반영한다. 완료 상태도 detector 학습 완료이며, 3D 위치 정확도와 폐루프 조작 성공이 검증됐다는 의미가 아니다. 중단 시 기존 실행 폴더를 보존하고 실패 원인부터 확인한다.

## 다음 단계

YOLO 검출 평가를 확인한 다음 V04의 RGB/깊이 기반 3D 위치 추정과 상자 내부 영역 계산, V05 영상 기반 Expert 검증을 진행한다. 그 후 V06 10개 시연·동기화·LeRobotDataset 검증, V08 소규모 ACT 학습으로 이어간다. 100개/1,000개 수집과 실제 장치 적용은 검증 범위를 구분한다.

이 시점에는 행동 에피소드·ACT checkpoint가 없다. 실제 DAY2 데이터를 자동 병합하지 않았으며 실제 로봇도 구동하지 않았다.

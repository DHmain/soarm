# Clone 후 작업 재개

> **2026-11-11 최신 재개 지점:** [오늘 작업 기록](docs/session_2026-11-11.md)과 [Real-to-Sim → Sim-to-Real 마스터 플랜](docs/master_plan_real_sim_real.md)을 우선한다. 현재는 리더–팔로워 실물 수집 준비 중이며 front RGB·wrist RGB·별도 D435i RGB-D의 총 3대 개별 촬영을 확인했다. 리더 USB 분리 후 직렬 장치 두 개가 모두 사라져 역할은 미확정이다. 리더 USB만 다시 연결해 식별부터 재개한다. 오늘 모터 명령·에피소드 수집·학습은 없었다. 아래 과거 장비 상황·진행 안내는 역사적 기록이다.

> **2026-11-06 최신 상황:** 사용자 보고로 follower 암만 다시 사용 가능하며 leader는 없다. 이전 반납/시뮬레이션 전용 안내보다 이 상황을 우선한다. `my_follower_arm`은 USB serial `5B14111556`으로 식별하고, wrist 카메라의 과거 인덱스 2는 재확인한다. 현재 에이전트에서는 장치 노드가 보이지 않아 실제 연결·토크는 미검증이다. 중단점은 refit1234 독립 검증 0개 상태. 근거: `artifacts/checkpoints/20261106_follower_only_resume.json`.

**현재 장비 상황:** 사용자가 실물 로봇을 반납했다. 저장된 보정·실물 영상과 MuJoCo만 사용한다. 아래 USB 측정 재개는 장비 재확보 때 수행하며, 현재는 [README](README.md)의 시뮬레이션 작업 순서와 폴더별 매뉴얼을 따른다. 새4번 후보의 독립 실측은0개로 남아 있다.

**최신 재개 지점(2026-11-05, 4번 재보정 후):** `context/state.json`을 먼저 읽고 [최신 세션 인계](docs/resume_joint4_2026-11-05.md)를 따른다. 4번 5개 자세 재보정 완료, 사용자 화면 추종 확인, **새 독립 검증은 0개**다. 후보는 `artifacts/control/2026-11-05-display-mapping-refit1234.json`, 제어 초안은 아직 미검증이다. 바닥 추가 여유는 **0mm**다. 검증 뷰어는 USB 응답 오류로 종료됐으므로 현재 연결/토크를 재확인한다. 아래 오래된 중단·승인·수집 상태는 역사적 기록이다. 동일 폴더의 새 세션은 저장 파일로 이어갈 수 있지만 새 clone에는 미커밋 변경과 제외 데이터가 자동 복원되지 않는다.

**2026-11-04 최신 중단 지점:** 사용자가 작업을 일시 정지했다. [다음 세션 재개 안내](docs/resume_2026-11-04.md)와 `context/state.json`의 `session_checkpoint`를 먼저 읽는다. 시뮬레이션 성공 데이터 50개, 최신 가상 초기자세, 어깨 회전 자세쌍 2개를 보존했다. 다음 단계는 모터 무응답 문제 확인 후 어깨 들림 측정이다. 아래 2026-11-03 스냅샷의 수집 0개·승인 범위는 역사적 기록이며 최신 상태/사용자 지시를 우선한다. 실제 재생은 요청됐지만 제어 매핑·경로 검증 미완료로 위치 명령은 전송하지 않았다.

이 문서는 프로젝트를 다시 clone하거나 새 Codex 세션에서 이어갈 때 사용하는 복구·재개 안내다. 상태 스냅샷은 2026-11-03 기준이며, 실제 최신 진행은 `context/state.json`, `context/training_plan.json`과 산출물로 판단한다.

## 1. Codex가 먼저 읽을 것

1. `AGENTS.md`의 셸 초기화·원본 모델 보존 규칙을 적용한다.
2. `context/state.json`을 먼저 읽는다.
3. `context/training_plan.json`으로 V01~V10 상태와 근거를 확인한다.
4. 이 문서에서 clone/환경/산출물 복구 여부를 확인한다.
5. [수집 실행 안내](docs/simulation_collection.md), [학습 명령 안내](docs/training_commands.md)를 읽고 필요한 코드만 확인한다. 오래된 경로는 `context/migration.json`을 참고한다.

기존 승인 범위는 시뮬레이션 데이터 생성·YOLO/ACT 학습·가상 평가다. 실제 로봇 구동과 외부 업로드는 포함하지 않는다. 재개 지시를 받으면 기존 승인 범위에서 진행하되, 문서만 읽거나 복구 확인만 요청받은 경우 임의로 수집·학습을 시작하지 않는다.

**과거 JSON에 verified라고 적혀 있어도 새 clone에 근거 파일이 없으면 현재 환경에서 복구·재검증된 것으로 보지 않는다.** 완료 상태를 임의로 지우지도 말고, 역사적 결과와 현재 복구 상태를 구분해 기록한다.

## 2. 현재 중단 지점

| 단계 | 확인된 상태 |
|---|---|
| V01 | 큐브·상자·두 가상 카메라 구현 |
| V03 | 정식 YOLO11n GPU 학습 40 epochs 완료, best.pt 생성 |
| V04 | 정지 30장면에서 저장된 GPU 검출을 재생한 RGB-D 위치 검증 통과. live 재추론과 다름 |
| V05 | 추정 좌표 기반 제어기 구현. 명시적 센서 test double 기계 시험 3회 성공. live YOLO 폐루프 미검증 |
| V06 | 30Hz held-action 기록기 구현. 임시 합성 데이터 2개/30프레임의 영상·시간·LeRobot 재로딩 시험 통과. 실제 학습 시연 아님 |
| V08 | ACT 실행부·API 검사 준비. ACT 학습·checkpoint 없음 |

작성 시점에는 `artifacts/control/latest_live_vision.json`, `latest_simulation_dataset.json`, `artifacts/training/latest_act.json`이 없다. **학습용 시뮬레이션 Action 에피소드 0개**이며, 임시 시험을 성공 시연으로 세지 않는다. 이후 실행으로 파일이 생겼다면 최신 보고서를 읽어 이 스냅샷보다 우선한다.

다음 실행은 **live GPU 3D 검증 → live 물리 파지·투입 3회 검증 → 성공 에피소드 10개 수집·재검사**다. 아직 ACT부터 실행하지 않는다.

## 3. Clone 전·후에 구분할 파일

최종 확인한 바깥 저장소의 HEAD는 `d18efa9d8d838dde26f78c150ecdf4032a73dc34`이며 `origin`이 설정되어 있다. 원격 push 여부는 확인하지 않았다. **새 `RESUME.md`와 이번 문서 연결·상태 수정분은 작업 트리 변경이므로 commit/push에 포함해야 다음 clone에서 보인다.** 이 문서 작성 작업 자체는 commit/push를 수행하지 않았다. 프로젝트 URL은 현재 작업 폴더에서 `git remote get-url origin`으로 확인한다.

`.gitignore` 기준:

| 항목 | 복구 방법 |
|---|---|
| `src/`, `scripts/`, `scenes/`, `tests/`, `docs/`, `context/`, `AGENTS.md`, `RESUME.md` | commit/push에 포함되어 있어야 clone으로 복구됨 |
| `SO-ARM100/` | 중첩 Git 저장소. 자동 submodule 복구를 가정하지 말고 5절 확인 |
| `.deps/`, Python 환경·캐시 | Git 제외. 기존 환경 재사용 또는 별도 복구/설치 |
| `data/` 전체 | Git 제외. 별도 백업 복구 또는 재생성 |
| `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors` | Git 제외. 학습 가중치 별도 복구 |
| `artifacts/`의 JSON·로그·이미지 | 일부는 Git 대상이지만 실제 commit 여부를 확인. 보고서가 있어도 가중치/데이터가 있다는 뜻은 아님 |
| `~/.cache/huggingface/lerobot/`, `~/lerobot`, Miniforge 환경 | 프로젝트 밖의 자원. clone으로 복구되지 않음 |
| `.aws/`, `.codex/`, `.agents/`, `.env*` | 로컬 설정·인증 정보. 학습 자산 백업에 섞지 않음 |

학습 상태를 유지하려면 최소한 다음을 별도 보관한다.

```text
artifacts/training/latest_yolo.json
artifacts/training/yolo_cube_box_20261103_152602/  # weights/best.pt 포함

data/detection/cube_box_v1/                     # images, labels, manifest, validation, YAML
artifacts/training/yolo_evaluation_20261103_153323/  # replay가 필요하면 prediction txt 포함
artifacts/perception/                          # 위치 검증 근거
artifacts/control/                             # 제어·기록 근거
```

시뮬레이션 수집을 이미 완료했다면 **실제 `data/episodes/<이름>/` 전체**와 해당 collection manifest·gate 보고서도 함께 복구한다. 보고서와 `latest_*.json` 포인터만으로는 데이터나 모델을 되살릴 수 없다.

## 4. 프로젝트와 환경 경로

새 셸마다 반드시 다음 두 명령부터 실행한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
```

환경이 이미 있는 동일 장치에서 새 clone을 받는 예시다. URL 변수는 실제 프로젝트 저장소 주소로 바꾼다. 기존 작업 폴더가 있으면 그 위에 clone하지 않는다.

```bash
PROJECT_REPO_URL='실제_프로젝트_Git_URL로_교체'
mkdir -p ~/robotics
git clone "$PROJECT_REPO_URL" ~/robotics/soarm_mujoco
cd ~/robotics/soarm_mujoco
```

기존 `/home/ssafy/robotics/soarm_mujoco` 경로를 유지하면 경로 변경 문제를 줄일 수 있다. 다른 경로·계정에서 재개할 때는 다음을 확인한다.

- 대부분의 Python 코드는 파일 위치에서 루트를 찾지만, `scripts/setup_training_environment.sh`의 `training_python`은 `/home/ssafy/miniforge3/envs/lerobot/bin/python`으로 고정되어 있다. 실제 활성 환경과 다르면 먼저 맞춘다.
- `dataset.yaml`의 `path:`는 생성 당시 절대 경로다. 복구 후 실제 데이터 루트와 일치시킨 뒤 validation을 다시 수행한다.
- 과거 보고서의 절대 경로는 역사적 근거다. 원본 보고서를 일괄 치환하지 않는다. 새 경로에서 새 검증 보고서를 만든다.
- cached prediction 보고서의 checkpoint/source 절대 경로도 달라질 수 있다. 새 환경에서는 live 재검증을 우선하고, 오래된 cache를 새 이미지에 억지로 적용하지 않는다.

### 새 PC에 lerobot 환경 자체가 없는 경우

먼저 Miniforge·`lerobot` 환경과 필요한 CUDA PyTorch를 복구한다. 아래는 관측한 버전이며, 환경 설치를 검증한 새 lockfile이 아니다.

| 구성 | 관측한 버전/상태 |
|---|---|
| Python | 3.12.16 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| MuJoCo | 3.8.1 |
| LeRobot | 0.6.0, editable source `~/lerobot` |
| LeRobot source commit | `30da8e687a6dfc617fcd94afc367ac7071c376ce` (작성 시점 local 변경 없음) |
| numpy / scipy | 2.2.6 / 1.18.1 |
| OpenCV / Pillow | 4.14.0.94 / 12.3.0 |
| Ultralytics | 8.4.199, 프로젝트 `.deps/`에 설치 |
| 기존 GPU | RTX 4050 Laptop, VRAM 약 6GB |
| 기존 드라이버 | 580.178.04. 새 장치의 필수 고정 드라이버 버전이라는 뜻은 아님 |

`environment/lerobot_requirements_backup.txt`는 ROS·실물 실습 패키지도 포함한 과거 전체 목록이다. 새 PC에 그대로 `pip install -r`하여 환경을 교체하는 용도로 쓰지 않는다. LeRobot API는 위 source commit과 현재 코드가 사용한 create/save_episode/finalize 및 ACT 전처리 API를 대조한다. 기존 환경이 정상인 장치에서 PyTorch나 LeRobot을 임의 재설치하지 않는다.

## 5. SO-ARM100 원본 모델 확인·복구

**기존 `SO-ARM100/`은 수정·이동·덮어쓰기하지 않는다.** root에 `.gitmodules`가 없으므로 `git clone --recurse-submodules`만으로 복구된다고 가정하지 않는다. 중첩 Git이 outer 저장소에 gitlink만 들어가면 모델 파일이 clone되지 않을 수 있다.

기준:

```text
upstream: https://github.com/TheRobotStudio/SO-ARM100.git
commit: a758567c3978dfeefe282ede0500085a48fe8f78
sparse path: Simulation/SO101
required: SO-ARM100/Simulation/SO101/scene.xml
          SO-ARM100/Simulation/SO101/so101_new_calib.xml
          SO-ARM100/Simulation/SO101/assets/
```

`SO-ARM100/` 디렉토리가 **아예 없는 경우에만** 새 복사본을 복구한다.

```bash
git clone --filter=blob:none --sparse \
  https://github.com/TheRobotStudio/SO-ARM100.git SO-ARM100
git -C SO-ARM100 sparse-checkout set Simulation/SO101
git -C SO-ARM100 checkout --detach a758567c3978dfeefe282ede0500085a48fe8f78
```

디렉토리가 있지만 불완전하다면 위 명령을 덮어 실행하지 않는다. 기존 내용·수정 여부·누락 자산부터 조사하고 별도 복구 경로를 정한다.

### Git 메타데이터 해시에 대한 주의

`artifacts/preflight/vendor-before.json`은 원래 `.git` 내부 파일까지 포함했다(총 77개, 그중 일반 콘텐츠 41개). fresh clone은 같은 commit이어도 `.git` 내용이 달라질 수 있다. 따라서 과거 `scripts/preflight_pick_place.py`의 전체 해시 비교가 Git 메타데이터 때문에 실패할 수 있다.

역사적 baseline을 덮어써 통과시키지 않는다. 재개 시에는 pinned commit과 **`.git`을 제외한 콘텐츠**를 별도로 검증하고, 신규 세션의 검증 근거를 새 파일로 남긴다. `.git` 차이를 모델 XML·mesh 변경으로 오해하지 않는다. 모델 콘텐츠 차이는 무시하지 않는다.

## 6. 환경·모델·소스 검사

앞서 활성화한 터미널에서:

```bash
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export MUJOCO_GL=egl
export HF_DATASETS_CACHE="$PWD/artifacts/environment/hf_datasets_cache"

which python
python scripts/inspect_robot.py
python -m unittest discover -s tests
nvidia-smi
python scripts/check_training_environment.py --require-yolo \
  --output artifacts/environment/resume-check.json
```

작성 시점 테스트는 29개 통과했다. 새 clone에서 다시 실행한 결과를 구분한다. `cuda_compute_verified`, `yolo_import_verified`, `ready`가 모두 true여야 GPU 실행을 진행한다.

추가 패키지가 없으면 GPU가 보이는 **일반 터미널**에서 다음을 사용한다.

```bash
bash scripts/setup_training_environment.sh
```

이 스크립트는 기존 CUDA 연산을 먼저 검사하고 공식 YOLO와 필요한 보조 패키지를 `.deps/`에 설치한다. 누락된 Polars 바이너리 런타임도 처리한다. Miniforge·CUDA 드라이버·기본 LeRobot 환경을 새로 만들어 주는 스크립트는 아니다. 역사적 버전 그대로의 재현이 필요하면 새로 설치된 버전도 확인하고 기록한다.

일반 터미널은 GPU가 보이고 Codex 세션만 `/dev/nvidia*`가 보이지 않는 경우가 있었다. 이를 환경 활성화 실패나 드라이버 고장으로 단정하지 않는다. GPU 검증을 CPU 학습이나 임의 검출기로 우회하지 않는다.

## 7. 가중치·데이터 복구와 경로 확인

### 기존 학습 결과를 이어 쓰는 경우

다음 파일이 실제 존재하는지 확인한다.

```bash
ls artifacts/training/yolo_cube_box_20261103_152602/weights/best.pt
cat artifacts/training/latest_yolo.json
ls data/detection/cube_box_v1/manifest.json
```

위 best.pt의 기록된 SHA256:

```text
1d8bc019436fac30fa65a7409b74edb27da4ce0a69648b23c8e8ee77b6b780d5
```

```bash
sha256sum artifacts/training/yolo_cube_box_20261103_152602/weights/best.pt
python src/soarm/training/validate_detection.py --root data/detection/cube_box_v1
```

`latest_yolo.json`은 포인터다. 파일만 남고 checkpoint가 없으면 복구 완료가 아니다. 다른 검증된 checkpoint를 쓴다면 원본 보고서를 보존하고 포인터·해시·새 검증 결과를 실제 모델과 일치시킨다.

### 소스만 있고 데이터/가중치 백업이 없는 경우

- 탐지 데이터만 없으면 `prepare_detection.py`로 다시 생성하고 검사한다.
- best.pt까지 없으면 YOLO를 다시 학습해야 한다. 최초 원본 가중치 `yolo11n.pt`는 학습 완료 모델의 대체품이 아니다.

```bash
# 데이터가 없는 경우에만. 기존 manifest가 있으면 덮어쓰지 않는다.
python src/soarm/training/prepare_detection.py \
  --scenes 300 --seed 101 --root data/detection/cube_box_v1
python src/soarm/training/validate_detection.py --root data/detection/cube_box_v1

# 학습 완료 가중치도 없을 때만 새 YOLO 학습 실행:
bash scripts/train_simulation.sh --epochs 40 --batch 8
```

새 OS·GPU·MuJoCo에서 렌더링이 달라지면 과거 RGB와 byte 단위로 같지 않을 수 있다. 오래된 cached YOLO txt를 재사용하지 않는다. 원본 데이터/보고서를 보존한 채 새 버전의 데이터를 만들고 새 live 검증을 수행한다. `validate_positions.py`의 원본 이미지 해시 조건을 제거해 통과시키지 않는다. 새 데이터 경로를 사용하면 수집 launcher의 기본 데이터 경로 대신 아래 개별 명령에 실제 `--dataset` 경로를 지정해야 한다.

## 8. 현재 지점에서 재개할 실행

정상 CUDA·복구된 detector·실제 데이터 경로를 확인한 경우 기본 실행:

```bash
bash scripts/collect_simulation.sh --episodes 10 --max-attempts 30
```

이 명령은 현재 **처음부터 검증 gate를 재실행하고 새 데이터셋을 생성**한다. 중간 episode부터 이어 쓰는 resume 옵션이 아니다. 과거 source/checkpoint 기반 gate는 새 clone에서 그대로 재사용하지 않고 재검증한다.

다른 탐지 데이터/가중치를 사용하는 경우 각각 같은 실제 checkpoint로 개별 실행한다. 다음은 기본 경로 예시다.

```bash
python src/soarm/perception/validate_positions.py \
  --mode live --scenes 30 --dataset data/detection/cube_box_v1
python src/soarm/control/validate_vision.py --trials 3
python src/soarm/recording/collect.py --episodes 10 --max-attempts 30
```

실패 시 `artifacts/control/collection-console-*`, 개별 trial/attempt 보고서와 실패 이미지를 확인한다. 낮은 confidence·검출 유실·형상 불일치·특이점·IK 분기·충돌을 무시하거나 정답 좌표로 대체하지 않는다.

### 수집 root가 이미 존재하는 경우

현재 수집 CLI는 overwrite/resume를 지원하지 않는다. 부분 데이터는 contract가 없으면 검증 완료 데이터가 아니다. 삭제하거나 덮어쓰지 말고 새 root와 ID로 재실행한다.

```bash
bash scripts/collect_simulation.sh \
  --episodes 10 --max-attempts 30 \
  --root data/episodes/cube_box_v2 \
  --repo-id local/so101_cube_box_v2
```

성공하면 `latest_simulation_dataset.json`의 root/ID와 `training_contract.json`, `validation_report.json`을 확인한다. 존재하는 완성 데이터는 다시 수집하지 않고 다음 단계로 갈 수 있다.

## 9. 이미 검증된 Action 데이터가 복구된 경우

기본 예시이며 반드시 실제 root/ID로 바꾼다.

```bash
python src/soarm/recording/validate_dataset.py \
  --root data/episodes/cube_box_v1 --repo-id local/so101_cube_box_v1

python -u src/soarm/training/train_act.py \
  --root data/episodes/cube_box_v1 --repo-id local/so101_cube_box_v1 \
  --steps 500 --batch 4 --chunk-size 16
```

현재 ACT CLI도 checkpoint resume 옵션이 없다. 이 명령은 새 학습이다. 기존 best/last가 복구됐다고 모델·optimizer를 자동 이어 학습한다고 설명하지 않는다. 실제 이어 학습이 필요하면 dataset/split/config·normalizer·optimizer/step까지 복원하는 기능을 먼저 구현·검증한다.

## 10. 유지할 작업 조건

- 대상은 큐브. `front`로 cube와 box 위치를 추정하고 `wrist`로 파지 정렬을 보완한다. 상자 위치를 외부 정답으로 주지 않는다.
- 카메라는 5번 servo `wrist_roll` 아래 `gripper`와 같은 body다. 초기 장착 정보는 추정이며 실제 보정 완료 값이 아니다.
- 수직 정렬→하강→파지→수직 상승→이동 순서, 특이점·분기 거부 조건을 유지한다.
- `VisionExpert`는 grasp-center 위치와 gripperframe 자세를 분리해 제어한다. 기존 marker를 회전시켜 학습 영상을 바꾸지 않는다.
- RGB-D·빨강/파랑·알려진 치수 priors와 고정 yaw/작은 XY 변화의 한계를 유지한다. 실제 RGB-only 일반화로 해석하지 않는다.
- 물리 ground truth는 교사/평가·trace용이다. 학생·운영 인식 입력에 넣지 않는다.
- 실제 장치의 `ssafy_task/so101_task001_20261103_163858`은 별도 10개 시연이다. task label은 ball이며 단위·전체 영상 정합 검증이 별도로 필요하다. 시뮬레이션 cube 데이터와 자동 병합하지 않는다.

## 11. Codex에 줄 재개 요청 예시

```text
AGENTS.md 규칙을 적용하고 context/state.json, context/training_plan.json,
RESUME.md를 읽어라. 코드와 실제 파일·가중치·데이터·환경을 확인하여
복구된 것과 역사적 검증을 구분하라. SO-ARM100은 수정하지 마라.
source ~/miniforge3/bin/activate 및 conda activate lerobot를 매 새 셸에서 실행하라.
현재 V05/V06 live 검증·성공 시연 10개 생성부터 기존 승인 범위에서 이어가라.
CUDA가 세션에 없으면 CPU/가짜 검출로 대체하지 말고 일반 GPU 터미널용
구체적인 실행 경로를 준비하라. 실행 근거와 남은 문제를 context JSON에 갱신하라.
```

재개 후 의미 있는 결과마다 상태·근거 경로·명령·실패 원인·다음 작업을 저장한다. 문서 작성, 코드 존재, fixture 통과, live 시연, 학습 checkpoint, 최종 조작 성공은 서로 다른 상태다.

# Python 기능 구현 안내

`src/soarm/`은 시뮬레이션·인식·제어·기록·학습의 실제 구현이다.
사용자는 먼저 [scripts 사용 안내](../scripts/README.md)로 모델 검사와 교사 1회 실행을 시작한다.
이 문서는 각 구현 파일의 역할, 직접 실행할 수 있는 모듈, import해서 사용하는 모듈을 설명한다.
기준일은 2026-11-05이며 최신 상태는 [state.json](../context/state.json)에 있다.

현재 로봇은 반납했으므로 USB 관측·추가 실측은 보류한다. 저장 데이터 분석·물리 시뮬레이션·학습 준비는 가능하다.
최신4번 후보는 `refit1234`지만 `RealConditionTeacher`와 웹 서버는 아직 `refit123`을 사용한다.
예시를 실행한 것만으로 새 보정이 적용되지 않는다. [최신 인계](../docs/resume_joint4_2026-11-05.md)를 먼저 확인한다.

## 1. 실행 준비와 구조

새 터미널마다 환경을 활성화한다. 아래 명령은 전부 프로젝트 루트 기준이다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd /home/ssafy/robotics/soarm_mujoco
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export HF_DATASETS_CACHE="$PWD/artifacts/environment/hf_datasets_cache"
```

`python -m soarm.패키지.모듈`은 해당 모듈의 CLI를 실행한다.
**모든 `.py`가 독립 실행 프로그램은 아니다.** 아래 표의 사용 방식이 `import`인 파일은
다른 프로그램에서 호출한다. `__init__.py`는 패키지 구성 파일이며 실행할 필요가 없다.

```text
soarm/
├── pick_place.py, box_task.py, vision.py, progress.py
├── perception/  영상 검출·좌표 추정
├── control/     작업 상태머신·guard·실기 연결
├── recording/   초기자세·시뮬레이션 수집·데이터 검증
├── training/    탐지 데이터·YOLO·ACT
└── sim_to_real/ 실물 참고 데이터 감사·실물 조건 격리 실험
```

처리 흐름은 `카메라 → detector → geometry/observer → vision_expert → recorder`다.
교사 경로는 `SimulatorTeacher → 물리 제어 → reference recorder`로,
영상 인식 대신 명시적으로 시뮬레이터 정답을 사용한다.

## 2. 공통 모듈

| 파일 | 역할 | 사용 방식 |
|---|---|---|
| [soarm/pick_place.py](soarm/pick_place.py) | `Task`, IK·특이점·분기·명령 경로 검사, 기본 받침대 동작 | import 또는 `scripts/preflight_pick_place.py` |
| [soarm/box_task.py](soarm/box_task.py) | `BoxTask`, 상자 작업·큐브 전체 포함과 안정화 성공 판정 | import |
| [soarm/vision.py](soarm/vision.py) | `Cameras`, RGB·깊이·라벨용 segmentation·역투영 | import |
| [soarm/progress.py](soarm/progress.py) | JSON 근거와 V01~V10 단계 갱신 | import |

좌표는 기본 m, 관절은 rad, 물리는 0.002초 간격이다. 행동 기록은 누적 시계의 30Hz이며
관측 후 action을 다음 tick까지 유지한다. segmentation과 객체 정답은 라벨·평가·교사 전용이다.

## 3. perception: 카메라 인식과 좌표 계산

| 파일 | 기능 | 사용 방식 |
|---|---|---|
| [detector.py](soarm/perception/detector.py) | `YoloDetector`: 공식 YOLO CUDA 추론, CPU fallback 없음 | import |
| [geometry.py](soarm/perception/geometry.py) | `RGBDFrame`, `Detection`, `PositionEstimator`: 큐브/상자 위치·방향·내부 영역 | import |
| [observer.py](soarm/perception/observer.py) | `VisionObserver`: 최신 관측·유효성·정책 입력 구성 | import |
| [estimate_scene.py](soarm/perception/estimate_scene.py) | 정지 장면 live 탐지와 위치 추정 | CLI |
| [validate_positions.py](soarm/perception/validate_positions.py) | 여러 정지 장면의 위치 오차·거부 결과 평가 | CLI |
| [planar_alignment.py](soarm/perception/planar_alignment.py) | `PlanarCamera`, `relative_xy`: 기준점 높이 평면과 광선으로 상대 XY 계산 | import |
| [front_keypoints.py](soarm/perception/front_keypoints.py) | `FrontKeypoint`, `alignment_from_keypoints`: 동일 Front 프레임의 기준점·가시성·신뢰도 검사 | import |

`front_keypoints.py`는 학습된 키포인트 detector가 아니다. 시각 모델이 내놓은 파지 중심,
큐브 상면 중심/상자 개구 중심을 검증하는 입력 계약이다. 픽셀 중심 겹치기만으로 높이가 다른
그리퍼와 큐브를 정렬하지 않는다. API·라벨 의미는 [Front 기준점](../docs/front_keypoints.md),
[3D 추정](../docs/position_estimation.md)에 있다.

CUDA와 가중치가 준비된 경우:

```bash
MUJOCO_GL=egl python -m soarm.perception.estimate_scene --camera both --pose approach
MUJOCO_GL=egl python -m soarm.perception.validate_positions --mode live --scenes 30
```

`--weights`로 로컬 가중치를 지정할 수 있다. 결과는 `artifacts/perception/`에 저장한다.
`estimate_scene`은 정지 장면의 측정이며 로봇 작업 성공 검증이 아니다.

저장 탐지 재생은 `validate_positions --mode replay`다. `--dataset`, `--predictions`로 원본과
저장 탐지 경로를 지정하며 **같은 이미지 해시**가 필요하다. 현재 오른쪽 Wrist로 변경했으므로
과거 왼쪽 이미지의 저장 탐지를 새 영상에 사용할 수 없다. 기존 replay 성공은 역사적 범위다.

## 4. control: 동작·실기 연결

| 파일 | 기능 | 사용 방식 |
|---|---|---|
| [vision_expert.py](soarm/control/vision_expert.py) | `VisionExpert`: 관측→접근→Wrist 보정→수직 하강→파지→상승→투입 | import |
| [validate_vision.py](soarm/control/validate_vision.py) | 실제 CUDA 관측으로 전체 물리 작업 평가, gate 보고서 생성 | CLI |
| [check_mechanics.py](soarm/control/check_mechanics.py) | 시험 관측값으로 제어기 기계 동작 회귀 검사 | CLI, live vision 아님 |
| [initial_transition.py](soarm/control/initial_transition.py) | 준비 자세 펼치기와 waypoint별 초기자세 복귀 | import |
| [teleop_mujoco.py](soarm/control/teleop_mujoco.py) | 리더/팔로워 연결·제어·측정 관절의 가상 표시·자세 측정 | `scripts/teleop_mujoco.py` 권장 |
| [replay_hardware.py](soarm/control/replay_hardware.py) | 실측 관절 변환과 경로 guard를 거치는 실기 재생 | `scripts/replay_sim_on_real.py` 권장 |
| [display_alignment.py](soarm/control/display_alignment.py) | 한 자세의 화면 정렬·보정 파일 식별 | import |
| [pose_pairs.py](soarm/control/pose_pairs.py) | 독립 자세쌍과 관절별 측정 기록 | import, teleop CLI에서 사용 |
| [fit_display_mapping.py](soarm/control/fit_display_mapping.py) | 자세쌍으로 관절별 표시용 affine 변환 계산 | CLI, 실기 제어용 매핑 아님 |
| [refit_whole_pose.py](soarm/control/refit_whole_pose.py) | 확인한 전체 자세로 1~3번만 재계산, 나머지 유지 | `refit(candidate, document, source)` import. 4번 전용 CLI 아님 |
| [control_mapping_draft.py](soarm/control/control_mapping_draft.py) | 표시 후보를 배율 지원 제어 초안으로 변환 | CLI. 결과 `verified:false` |
| [validate_mapping_poses.py](soarm/control/validate_mapping_poses.py) | 별도 자세의 오차·범위·전체 관절 span 검사 | CLI. 재학습·구동 없음 |
| [audit_display_mapping.py](soarm/control/audit_display_mapping.py) | 역변환·정적 자세·작은 경로의 모델 검사 | CLI. USB 불필요 |
| [floor_probe.py](soarm/control/floor_probe.py) | bare-finger 표면 최저점·접촉 캡처 | import, teleop `--floor-samples`에서 사용 |
| [floor_clearance.py](soarm/control/floor_clearance.py) | 평면 적합·후보hash 바인딩·바닥 침범 거부 | `fit_floor_plane`, `FloorClearance` import. 현재padding0mm |
| [check_current_pose.py](soarm/control/check_current_pose.py) | 실제 USB 피드백·가상 소각도 경로 검사 | CLI. 읽기만 하지만 로봇 필요 |
| [preview_slow_motion.py](soarm/control/preview_slow_motion.py) | 과거 저장 자세의 pan0.5° 가상 왕복 | CLI `--check-only` 또는 GUI. USB 없음 |
| [short_motor_test.py](soarm/control/short_motor_test.py) | 제한된 실제 pan0.5°/10° 왕복 | CLI. `--execute` 없이도 USB 조회. 현재 보류 |
| [web_controller.py](soarm/control/web_controller.py) | `PoseController`: USB/모의 transport·토크·자세·경로 검사 | import |
| [web_server.py](soarm/control/web_server.py) | 로컬 HTTP·API·정적 파일 제공 | `scripts/follower_web.py` 권장 |
| [web/](soarm/control/web/) | `index.html` 화면, `styles.css` 스타일, `app.js` 상태·버튼 요청 | 서버가 제공. HTML만 열면 API 연결 안 됨 |

시뮬레이션 제어 검증:

```bash
python -m soarm.control.check_mechanics
MUJOCO_GL=egl python -m soarm.control.validate_vision --trials 3
```

첫 명령은 fixture 시험이며 성공해도 live gate를 대신하지 않는다. 두 번째는 CUDA·공식 YOLO
가중치가 필요하다. 제어 근거는 `artifacts/control/`에 남긴다. 새 오른쪽 Wrist의 인식 호환성부터
확인해야 하며, 코드 존재는 영상 제어 성공의 근거가 아니다.

표시용 매핑 계산 예시(실제로 수집한 입력 경로로 바꾼다):

```bash
python -m soarm.control.fit_display_mapping \
  --pairs artifacts/control/my_pose_pairs.json \
  --output context/my_display_mapping.json
```

모든 관절에 충분한 독립 측정과 변화 폭이 필요하다. 결과는 화면 표시용 후보이며
실제 명령용 `JointMapping`으로 사용할 수 없다.
실기 절차는 [scripts 안내](../scripts/README.md)와 [실기 재생](../docs/sim_to_real_replay.md)을 따른다.

## 5. recording: 교사 수집과 영상 제어 수집

| 파일 | 기능 | 사용 방식 |
|---|---|---|
| [generate_motion.py](soarm/recording/generate_motion.py) | `SimulatorTeacher`, `MotionRecorder`: 정답 기반 물리 작업·NPZ 저장 | `scripts/generate_motion.py` 권장 |
| [collect_reference.py](soarm/recording/collect_reference.py) | 교사 1회 이상, 두 카메라 LeRobot 수집·성공/실패 분리 | `scripts/collect_reference_sim.py` 권장 |
| [reference_episode.py](soarm/recording/reference_episode.py) | `ReferenceEpisode`: 디스크 임시 PNG·인코딩·reference schema와 데이터 정합 검사 | import |
| [collect_pilot.py](soarm/recording/collect_pilot.py) | 다중 프로세스 교사 수집·성공 병합·최종 검증 | `scripts/collect_pilot_sim.py` 권장 |
| [collect.py](soarm/recording/collect.py) | live 위치·물리 gate 통과 후 영상 제어 성공 시연 수집 | CLI, 셸 launcher 권장 |
| [episode.py](soarm/recording/episode.py) | `EpisodeBuffer`: 영상·관절·추정 환경·held action 기록/검사 | import |
| [validate_dataset.py](soarm/recording/validate_dataset.py) | live 수집 데이터의 시각·영상·action 검사 | CLI |
| [check_api.py](soarm/recording/check_api.py) | 임시 합성 2개 episode로 저장 API 검사 | CLI, 성공 시연 생성 아님 |
| [initial_pose.py](soarm/recording/initial_pose.py) | 관절 순서·단위·초기자세 프로필 로딩 | import |
| [initial_pose_viewer.py](soarm/recording/initial_pose_viewer.py) | 저장 자세/물리 자세 표시·가상 편집 | `scripts/show_initial_pose.py` 권장 |
| [camera_mount.py](soarm/recording/camera_mount.py) | 독립 교사 장면의 Front 위치·광축 설정 | import |
| [replay_real.py](soarm/recording/replay_real.py) | 기록 상태 로딩·단위 변환·가상 애니메이션·한계 진단 | `scripts/replay_real_in_sim.py` 권장 |

교사 수집의 실제 사용 단계와 결과 해석은 [scripts 3~4절](../scripts/README.md)에 있다.
기존 교사 데이터는 보존하며 live perception 데이터와 자동으로 합치지 않는다.

Live 수집은 다음 launcher가 선행 gate까지 순서대로 실행한다.

```bash
bash scripts/collect_simulation.sh --episodes 10
```

직접 `python -m soarm.recording.collect`를 실행해도 gate 보고서가 없거나 오래되면 거부한다.
`--root`, `--repo-id`, `--max-attempts`, `--weights`, `--seed`로 설정한다.
자세한 전제조건은 [live 수집 안내](../docs/simulation_collection.md)를 따른다.

Live 수집 데이터 재검사(아래 경로는 실제 생성 결과로 바꾼다):

```bash
python -m soarm.recording.validate_dataset \
  --root data/episodes/cube_box_v1 --repo-id local/so101_cube_box_v1
```

교사 reference 데이터는 다른 schema이므로 위 검사기 대신 수집기 내부
`validate_reference_dataset()`을 사용한다. 재검사 예시:

```bash
python - <<'PY'
from pathlib import Path
from soarm.recording.reference_episode import validate_reference_dataset
print(validate_reference_dataset(
    Path('data/episodes/my_first_teacher_dual/accepted'),
    'local/my_first_teacher_dual_accepted',
    Path('so101_task001_20261104_111247')))
PY
```

입력 경로와 repo ID를 실제 수집에 맞춘다. 결과는 dataset의 `validation_report.json`을 갱신한다.
API만 점검하려면 `python -m soarm.recording.check_api`를 사용한다.
임시 데이터는 삭제되고 `artifacts/control/recorder-api-test.json`이 갱신된다.

## 6. training: 데이터 생성·YOLO·ACT

| 파일 | 기능 | 실행 |
|---|---|---|
| [common.py](soarm/training/common.py) | 프로젝트 경로·로컬 의존성·CUDA 실제 연산 확인 | import |
| [prepare_detection.py](soarm/training/prepare_detection.py) | 두 카메라 합성 이미지와 cube/box 라벨·장면별 split 생성 | CLI |
| [validate_detection.py](soarm/training/validate_detection.py) | 이미지 크기·라벨·클래스·분할 누출 검사 | CLI |
| [train_yolo.py](soarm/training/train_yolo.py) | GPU 공식 YOLO 학습·평가·checkpoint 저장 | CLI |
| [evaluate_yolo.py](soarm/training/evaluate_yolo.py) | 보류 split 지표 또는 이미지 예측 저장 | CLI |
| [train_act.py](soarm/training/train_act.py) | 영상 2개·관절·추정 환경 입력의 ACT 오프라인 학습 | CLI, 데이터 계약 필요 |

학습 전 `python scripts/check_training_environment.py --require-yolo`를 통과해야 한다.
새 탐지 데이터 생성·검사·학습 순서:

```bash
MUJOCO_GL=egl python -m soarm.training.prepare_detection \
  --scenes 300 --seed 101 --root data/detection/my_cube_box
python -m soarm.training.validate_detection --root data/detection/my_cube_box
python -m soarm.training.train_yolo \
  --data data/detection/my_cube_box/dataset.yaml \
  --model yolo11n.pt --epochs 40 --batch 8
python -m soarm.training.evaluate_yolo \
  --data data/detection/my_cube_box/dataset.yaml --split test
```

출력 경로는 재사용하지 않고 새 경로를 지정한다.
학습 결과는 `artifacts/training/`의 `run.json`, `weights/best.pt`, `latest_yolo.json`을 확인한다.
평가는 기본적으로 최신 학습 모델을 사용하며 `--weights`로 특정 모델을 지정할 수 있다.
`--source data/detection/my_cube_box/images/test`를 지정하면 예측 이미지를 저장한다.

ACT는 다음 조건이 갖춰진 뒤 실행한다.

- 성공한 live vision 행동 데이터가 있고, 두 이미지·상태·추정 환경·action을 포함해야 한다.
- `training_contract.json`과 데이터 검증 보고서가 유효해야 한다.
- episode 단위로 학습/검증을 나눌 수 있도록 최소 2개 episode가 있어야 한다.
- CUDA가 필요하다. YOLO 이미지나 교사 정답 좌표로 데이터 계약을 대신하지 않는다.

```bash
python -m soarm.training.train_act \
  --root data/episodes/cube_box_v1 --repo-id local/so101_cube_box_v1 \
  --steps 500 --batch 4 --chunk-size 16 --seed 101
```

위 경로는 live 수집 후의 예시이며 현재 실행 가능한 데이터가 있다는 뜻은 아니다.
결과는 `artifacts/training/act_cube_box_*/`의 `run.json`, `metrics.jsonl`, `best/`, `last/`에 있다.
학습과 오프라인 재로딩까지만 수행하며 로봇 rollout이나 실기를 시작하지 않는다.
현재 CLI에는 checkpoint resume가 없으므로 재실행은 새 학습으로 취급한다.
자세한 설명은 [학습 명령](../docs/training_commands.md)을 참고한다.

## 7. 검증 상태와 개발 시 확인

현재 확인된 것은 기존 배치의 YOLO, 정지 RGB-D replay, 교사 물리 동작·복귀와 데이터 기록이다.
2026-11-05에 Wrist를 오른쪽으로 변경했으므로 과거 왼쪽 이미지·저장 검출과 시점이 다르다.
새 배치의 live 추론·폐루프 성공, 실기 카메라 보정, ACT 학습은 미검증이다.
Front 기준점과 XY 계산의 단위 테스트를 실제 영상 정확도로 해석하지 않는다.

관련 테스트 예시:

```bash
python -m unittest discover -s tests -p test_box_cameras.py
python -m unittest discover -s tests -p test_front_keypoints.py
python -m unittest discover -s tests -p test_motion_guards.py
```

CLI 도움말은 `python -m soarm.perception.estimate_scene --help`처럼 확인한다.
`check_api.py` 등은 import 시 작업을 실행하므로 내용 확인만을 위해 import하지 않는다.
재사용 코드는 `src/`, custom MJCF는 `scenes/`, 실행 근거는 `artifacts/`, 생성 데이터는 `data/`에 둔다.
이 안내 작성 시에는 소스·CLI 옵션을 정적으로 확인했으며 학습·실기 구동은 수행하지 않았다.

## 8. sim_to_real: 실물 조건 오프라인 분석

| 파일 | 역할 | 사용 방식 |
|---|---|---|
| [reference_audit.py](soarm/sim_to_real/reference_audit.py) | 실물 Parquet·episode 시각·관절 분포와 대표30프레임 비교 이미지 | CLI. `audit_full_videos(root)`는 별도 전체 디코딩 API |
| [adapted_teacher.py](soarm/sim_to_real/adapted_teacher.py) | `RealConditionTeacher`: 패드 제거·고정대·테이블·보정 범위·바닥 검사 격리 실험 | import. 기존 교사 데이터/장면 유지 |
| [validate_adapted_scene.py](soarm/sim_to_real/validate_adapted_scene.py) | 기존/실물조건 렌더와 물리 시도·실패 기록 | CLI. 성공해도 진단용, 학습 수집기가 아님 |
| [review_workspace.py](soarm/sim_to_real/review_workspace.py) | 하향 IK156개 끝점과 후보별 물리 접근·집기 검사 | CLI. USB·영상 detector·학습 없음 |

먼저 장면 이미지만 확인한다. `--output`은 **아직 없는 디렉터리**로 지정한다.

```bash
MUJOCO_GL=egl python -m soarm.sim_to_real.validate_adapted_scene \
  --start-pose measured --render-only \
  --output artifacts/sim_to_real/my_first_render
```

`report.json`의 `outcome: render_only`, `rendered: true`와 `legacy_front.png`, `legacy_wrist.png`,
`adapted_front.png`, `adapted_wrist.png`를 확인한다. 이미지 파일은 파일 관리자에서 연다.
`measured`는 지난 실제10° 시험의 저장 피드백 자세이며 현재 실물 자세가 아니다.
`real`은 저장 가상 초기 프로필, `zero`는 기존 zero-arm/open-gripper다.

현재 실패 재현과 작업공간 분석:

```bash
MUJOCO_GL=egl python -m soarm.sim_to_real.validate_adapted_scene \
  --output artifacts/sim_to_real/my_first_physics
python -m soarm.sim_to_real.review_workspace \
  --output artifacts/sim_to_real/my_first_workspace
```

물리 검증의 `outcome: rejected`와 종료코드1은 거부 이유를 보고서로 남긴다는 뜻이다.
`error`, `sim_time_s`, `trace`, `bare_grasp_plan`과 실패 이미지를 읽는다.
workspace는 `endpoints[].strict_endpoint`와 `physical_probes[].outcome/failed_phase/error`를 확인한다.
끝점 IK 통과는 경로 통과가 아니다. workspace 종료코드0도 집기 성공을 뜻하지 않으며 report 내용을 확인한다.
물리 시도는 계산 시간이 길 수 있다. 실패 NPZ는 진단으로 남기고 시연에 넣지 않는다.

현재 두 도구는 이전 `refit123`/`floor_plane_refit123.json`을 읽는다. 새4번 실험에는 적용과 접촉 재투영이 필요하며,
`--candidate`·`--floor-plane` 옵션은 두 CLI에 아직 없다. 존재하지 않는 옵션을 붙이거나 후보 해시만 바꾸지 않는다.
이전 결과는 [0mm 보고서](../docs/zero_padding_review_2026-11-05.md)를 참고한다.

실물 참고 데이터 감사(입력의 `meta/`, `data/`, `videos/` 모두 필요):

```bash
python -m soarm.sim_to_real.reference_audit \
  --dataset so101_task001_20261104_111247 \
  --output artifacts/sim_to_real/my_reference_audit
```

`report.json`, `real_contact_sheet.jpg`, `frames/`가 생성된다. 이 CLI는 대표 영상 프레임을 추출한다.
전체 디코딩이 필요할 때만 별도 API를 사용한다. 결과는 새 파일명으로 저장하며 오래 걸릴 수 있다.

```bash
python - <<'PY'
import json
from pathlib import Path
from soarm.sim_to_real.reference_audit import audit_full_videos
out = Path('artifacts/sim_to_real/my_full_video_audit.json')
with out.open('x') as stream:
    json.dump(audit_full_videos(Path('so101_task001_20261104_111247')), stream, indent=2)
PY
```

과거 숫자에 현재 보정을 적용한 결과는 가정 진단이다. 과거 보정이 복구됐거나 실제 관절 한계를 초과했다는 확정 근거가 아니다.

## 9. 매핑·바닥·독립 검증 사용법

오프라인 제어 초안·진단 예시다. 입력은 실제 기존 파일, 출력은 새 이름을 사용한다.

```bash
python -m soarm.control.control_mapping_draft \
  --candidate artifacts/control/2026-11-05-display-mapping-refit1234.json \
  --output context/my_refit1234.draft.json
python -m soarm.control.audit_display_mapping \
  --candidate artifacts/control/2026-11-05-display-mapping-refit1234.json \
  --pairs artifacts/control/recalibration_joint4_20261105_v1_fit_snapshot.json \
  --mount-height-m 0.01 --fixture-xy-m 0.1 0.1 --bare-fingers \
  --output artifacts/control/my_refit1234_audit.json
```

초안은 `verified:false`로 저장된다. audit의 `summary`, `samples`, `verified_for_hardware:false`와 자세·경로 거부 내용을 읽는다.
audit는 기존 평면 설정을 사용하는 모델 진단이며 새4번 평면 바인딩 완료를 뜻하지 않는다.
다른 관절이 기존 측정 범위 밖이면 거부될 수 있다. 실물 명령은 보내지 않는다.

`validate_mapping_poses`는 `--mapping 초안 --poses 실제_독립검증파일 --output 새_결과파일`로 사용한다.
현재 독립 검증 파일은0개여서 평가할 수 없다. 최소3개 새 자세·6개 관절 검토·각 관절 span≥5단위가 필요하다.
과거 fitting 캡처를 검증으로 재사용하지 않는다. 실제 결과의 `passed`와 관절별 잔차·span·범위 초과를 읽는다.
전체검증 통과도 실물 장면 등록 완료를 뜻하지 않는다.

평면 API는 `fit_floor_plane(document, padding_m=0.0)`과 `FloorClearance`다.
접촉 캡처의 점이 이전 매핑에서 계산됐으면 새 매핑으로 다시 계산한 뒤 적합해야 한다.
`FloorClearance.check_candidate(path)`는 후보·평면의 보정 hash를 확인하고 `check(model,data,q)`는
bare-finger 표면과 평면 사이 최소 거리를 반환하거나 침범을 거부한다. [평면 상세](../docs/floor_clearance.md).

`display_alignment`, `pose_pairs`, `floor_probe`는 독립 CLI가 아니라 teleop에서 호출한다.
`refit_whole_pose.refit`는 **1~3번** 전용이며4번에 호출하지 않는다. 최신4번 결과는 별도 보존된 후보를 사용한다.
웹의 실제 토크·저장 자세는 [웹 매뉴얼](../FOLLOWER_WEB_GUIDE.md)을 따르며, 현재는 `--demo`로 화면·모의 흐름만 확인한다.

## 10. 오류 해석과 개발 경계

| 현상 | 확인·조치 |
|---|---|
| `No module named soarm` | 프로젝트 루트와1절 `PYTHONPATH` 확인 |
| output exists | 새 출력 이름 선택 |
| plane is not bound | 평면·후보 보정 기준 불일치. 접촉 재투영 후 새 평면 작성 |
| IK unreachable | 위치·하향 방향과 허용 범위를 함께 확인. 범위 강제 확대 금지 |
| Floor clearance ... below | padding0이어도 평면 침범 거부. 계획 추종 여유2mm와 추가padding 구분 |
| CUDA 불가 | GPU 노출 터미널과 환경 검사 확인. CPU detector 대체 안 함 |
| USB absent / no status packet | 로봇 반납으로 실물 도구 보류. 오프라인 진단 사용 |

모든 `__init__.py`는 패키지 import 경로를 구성한다. 테스트할 때도 매 새 셸 환경 활성화를 지킨다.
이 안내의 CLI는 소스와 도움말로 확인했으며 예제 학습·수집·실물 구동 전체를 새로 실행한 것은 아니다.

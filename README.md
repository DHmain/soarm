# SO101 MuJoCo — 큐브를 상자에 넣기

SO101 로봇 암의 물리 시뮬레이션, front/wrist 카메라 인식, 성공 시연 수집과 행동 학습을 진행하는 프로젝트입니다. **2026-11-05 현재 실물 로봇은 반납했고, 저장된 측정값·영상과 시뮬레이터로 작업을 계속합니다.**

처음 사용하는 분은 아래 **시작하기 → 실행 프로그램 안내** 순서로 진행하세요. 이 README는 현재 상태와 문서 지도를 제공하고, 구체적인 명령과 출력 확인법은 각 폴더의 매뉴얼에서 설명합니다.

## 1. 지금까지 진행한 작업

최신 상태의 기준은 [context/state.json](context/state.json), 학습 단계의 기준은 [context/training_plan.json](context/training_plan.json)입니다. 아래 완료 범위를 넘어 실물 이식이나 학습 정책 성공을 의미하지는 않습니다.

| 영역 | 완료·관찰한 내용 | 남은 일 |
|---|---|---|
| 기본 시뮬레이션 | SO101 관절·그리퍼, 큐브·상자·두 가상 카메라, 경로 검사 구현 | 여러 배치에서의 동작 검증 |
| 기존 Teacher 시연 | 성공 50개, 두 영상 각각 640×480·30 FPS·AV1, 카메라당63,000프레임 저장·정합 검증 | 기존 패드 장면의 제한된 배치 결과. 현재 실물 조건 데이터와 구분 |
| 초기자세와 복귀 | 조정 초기자세로 P04 전체 작업·복귀 및 양카메라 기록 1개 검증 | 새 보정·패드 없는 조건으로 재검증 |
| 인식 | 공식 YOLO CUDA40 epochs 학습·평가, 저장 검출 기반 정지 RGB-D 좌표 검증 | 변경된 카메라 시점의 live 추론·영상 폐루프 검증 |
| front/wrist 역할 | front의 그리퍼·물체 상대 XY 계산과 키포인트 입력 계약 구현 | 실제 키포인트 검출 모델·데이터, wrist 정밀 정렬 연결 |
| 관절·그리퍼 | 관절별 측정, 1~3번 재보정, 패드 없는 그리퍼 끝점 보정, 육안 추종 확인 | 실제 TCP·중간 그리퍼 간격·카메라 보정 |
| 최신 4번 보정 | 5개 자세, 실측 −91.96°~+86.51°, 적합 최대 오차 약0.40°, 육안 추종 확인 | 새 별도 자세 검증0개. 로봇 반납으로 실측 보류 |
| 실물 조건 장면 | 100×100×10mm 고정대, 패드 없는 손가락, 접촉4점 기반 바닥. 추가 여유5mm→0mm | 새4번 보정으로 바닥 재투영·장면 적용 |
| 현재 집기 실험 | 이전4번 범위에서 접근·하강·닫기까지 가능했던 후보 확인 | 상승 IK 거부·상자 충돌. 현재 조건 성공 집기0개 |
| 실제 저속 구동 | 10° pan 왕복 명령, 실제 피드백 이동 약9.38° 확인 후 토크OFF | 전체 작업 실물 재생·새 보정 구동 미검증 |
| 웹 조종기 | USB 연결, 토크ON/OFF, 자세3개 저장·호출, 모의 검사와 매뉴얼 | 실제 웹 자세 전환 미검증. 서버 종료, 로봇 없이 demo 가능 |
| 실물 참고 데이터 | 50episode/18,044state, 영상36,088프레임 전체 디코딩·구조 확인 | 당시 보정 기준 불명, 전체 과제 성공 여부 미감사 |
| ACT | 실행 CLI와 데이터 계약 검사 구현 | 학습·정책 rollout 미실행 |

기존 성공 데이터는 `data/episodes/so101_floor_pilot50_20261104/dataset/`에 보존되어 있습니다. 큐브 X±1mm, 상자·yaw 고정 및 과거 패드·카메라 조건의 결과입니다. 새 조건의 성공으로 합산하지 않습니다. [50개 완료 근거](artifacts/control/2026-11-04-pilot50-complete.json), [P04 기록 근거](artifacts/control/2026-11-05-p04-dual/report.json).

## 2. 처음 시작하기

Ubuntu 데스크톱과 기존 Miniforge `lerobot` 환경을 기준으로 합니다. **새 터미널마다** 다음을 실행합니다. 다른 경로에 설치했다면 `cd` 경로를 바꿉니다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd /home/ssafy/robotics/soarm_mujoco
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python scripts/inspect_robot.py
python scripts/show_initial_pose.py --check
```

첫 명령에서 관절·액추에이터 목록과 모델 로드 성공 메시지, 두 번째에서 초기자세 검사 결과를 확인합니다. 두 명령은 USB와 GUI가 필요 없습니다. 창으로 확인하려면 `python scripts/show_initial_pose.py`를 실행합니다. 이 창은 저장 자세를 보여주며 실물 로봇을 움직이지 않습니다.

- **실행 명령·버튼·결과 확인:** [scripts/README.md](scripts/README.md)
- **각 구현 파일의 역할·모듈 사용법:** [src/README.md](src/README.md)
- **새 PC/clone·환경·데이터 복구:** [RESUME.md](RESUME.md). 기존 환경이 없으면 먼저 복구 절차를 따릅니다.
- 원본 `SO-ARM100/`은 수정하거나 이동하지 않습니다. 추가 장면은 `scenes/`에 둡니다.
- GUI는 화면이 있는 데스크톱에서 실행합니다. 창 없이 렌더링할 때는 명령 앞에 `MUJOCO_GL=egl`을 붙입니다.
- 예시의 출력 폴더가 이미 있다면 새 이름을 사용합니다. 명령이 기존 고정 보고서를 갱신하는 경우는 폴더별 안내에서 별도로 표시합니다.

## 3. 로봇 없이 할 수 있는 작업과 권장 순서

| 순서 | 작업 | 시작할 매뉴얼 |
|---|---|---|
| 1 | 모델·초기자세 확인, 기존 Teacher 동작1회 재현 | [scripts — 첫 실행](scripts/README.md#3-권장-첫-실행-모델--초기자세--물리-동작) |
| 2 | 패드 없는 모델의 현재 실패 재현, 작업공간 분석 | [src — 실물 조건 분석](src/README.md#8-sim_to_real-실물-조건-오프라인-분석) |
| 3 | 새4번 후보와 새로 계산한 바닥을 실험 장면에 연결 | [최신 재개 문서](docs/resume_joint4_2026-11-05.md). 적용 코드 수정·재검증 필요 |
| 4 | 집기→수직 상승→상자 투입→복귀 완성, 여러 배치 검사 | [동작 생성기](docs/motion_generator.md), [0mm 실험 결과](docs/zero_padding_review_2026-11-05.md) |
| 5 | 성공1회부터 두 영상·상태·Action 정합 확인 후 수집 확대 | [scripts — 두 영상 기록](scripts/README.md#4-두-영상까지-기록하기) |
| 6 | live 영상 위치·제어·기록 gate 통과 후 ACT 학습 준비 | [학습 단계](docs/vision_training_workflow.md), [src — 학습](src/README.md#6-training-데이터-생성yoloact) |

**현재 `RealConditionTeacher`와 웹 조종기는 이전 `refit123` 후보를 사용합니다.** 최신 파일 `artifacts/control/2026-11-05-display-mapping-refit1234.json`을 생성한 것만으로 자동 적용되지 않습니다. 기존 평면도 이전 후보 해시에 묶여 있습니다. 새4번은 독립 검증 전이므로 시뮬레이션 실험용 후보로 관리하며, 설정을 실물 검증 완료로 표시하지 않습니다.

USB 없이도 기존 실물 영상 재생·분석과 웹 조종기 demo를 사용할 수 있습니다. 독립 실측·실제 카메라 보정·실물 정책 평가는 로봇을 다시 확보한 뒤 진행합니다.

## 4. 처리 흐름과 데이터 구분

```mermaid
flowchart TD
    S[MuJoCo 장면] --> T[정답 좌표를 쓰는 Teacher]
    T --> G[관절 범위·특이점·충돌 검사]
    G --> R[NPZ 또는 두 영상·상태·Action]
    S --> Y[합성 탐지 데이터와 YOLO]
    Y --> P[front 상대 XY와 wrist 정밀 정렬]
    P --> V[live 영상 제어 검증]
    V --> C[성공 시연과 영상 추정 정보 기록]
    C --> K[저장 정합·학습 계약 검증]
    K --> A[ACT 학습]
    A --> E[향후 가상 정책 평가]
```

| 데이터 | 용도 | 현재 사용 제한 |
|---|---|---|
| `data/detection/` | RGB 이미지·YOLO 라벨 | ACT 행동 데이터가 아님 |
| `data/motion/` | 관절·Action·phase NPZ | 영상·영상 추정 학습 계약 없음 |
| `data/episodes/`의 Teacher 데이터 | 두 영상·상태·Action, Teacher 물리 재현 | 현재 ACT CLI가 요구하는 live 영상 추정 계약과 다름 |
| live 수집 데이터 | 두 영상·관절·영상 추정 환경·Action | gate·정합 검사와 `training_contract.json` 필요 |
| `so101_task001_20261104_111247/` | 별도 실물 참고 시연 | 메타데이터는 ball, 샘플 영상은 빨간 cube. 과거 영점·단위 대응 미확정 |
| `artifacts/` 실패 NPZ·이미지 | 실패 원인 분석 | 성공 시연에 포함하지 않음 |

동작은 **물체 위 XY 정렬 → 하향 자세로 수직 하강 → 안정화 후 닫기 → 수직 상승 → 측면 이동 → 상자 투입** 순서입니다. 분기 변경·특이점·경로 충돌을 거부합니다. `front`는 그리퍼 중심·큐브·상자를 영상에서 관측하고, `wrist`는 파지 정렬을 보완합니다. 카메라는 5번 `wrist_roll` 아래 `gripper`에 붙습니다. simulator 정답은 Teacher·라벨·평가용이며 학생 실행 입력으로 넘기지 않습니다.

## 5. docs의 역할과 읽을 문서

`docs/`는 설계·실험 결과·좌표 계약·세부 절차·세션 인계를 보관합니다. **연속된 같은 주제는 아래 표의 최신 대표 문서를 먼저 읽습니다.** 이전 문서는 이력·근거로 남기며 오래된 수치나 다음 작업을 현재 지시로 사용하지 않습니다. 파일 수정 시각만으로 우선순위를 정하지 않고 문서의 기준일과 후속 관계를 따릅니다.

| 목적 | 현재 읽을 문서 | 역할·관련 문서 |
|---|---|---|
| 작업 재개·최신4번 상태 | [resume_joint4_2026-11-05.md](docs/resume_joint4_2026-11-05.md) | `resume_2026-11-04.md` → `resume_2026-11-05.md`의 후속. 로봇 반납 후 실측 보류 주석 포함 |
| 바닥·접근 실패의 최신 실험 | [zero_padding_review_2026-11-05.md](docs/zero_padding_review_2026-11-05.md) | 0mm 조건156개 끝점·두 물리 경로. 새4번 적용 전 결과 |
| 실물 조건 분석·참고 데이터 감사 | [sim_to_real_offline_report_2026-11-05.md](docs/sim_to_real_offline_report_2026-11-05.md) | 패드·고정대·영상 차이. 이후 바닥 조건은 위0mm 문서와 최신 인계 우선 |
| 학습 전체 목표·수락 기준 | [vision_training_workflow.md](docs/vision_training_workflow.md) | V01~V10, 정답/학생 분리, 카메라 역할 |
| 학습 실행 | [training_commands.md](docs/training_commands.md) | YOLO 생성·학습·평가, ACT 전제와 명령. `simulation_training_run.md`는 호스트 실행 보조 |
| 영상 제어 성공 시연 수집 | [simulation_collection.md](docs/simulation_collection.md) | CUDA 위치·물리 gate, 기록 계약, 저장 검증 |
| 기존 Teacher 동작·복귀 | [motion_generator.md](docs/motion_generator.md) | NPZ 생성과 초기자세·옵션 |
| Teacher 두 영상·LeRobot 수집 | [reference_simulation_collection.md](docs/reference_simulation_collection.md) | reference schema, accepted/rejected, 병합·정합 검사 |
| 영상 좌표 추정 | [position_estimation.md](docs/position_estimation.md) | 가상RGB-D·known geometry priors, replay/live 구분 |
| front 기준점 계약 | [front_keypoints.md](docs/front_keypoints.md) | 그리퍼·큐브·상자 관측점과 상대XY 입력. 학습된 detector는 별도 필요 |
| 실물 데이터 가상 재생 | [real_data_animation.md](docs/real_data_animation.md) | 물리 적분 없는 기록 상태 애니메이션 |
| 매핑 구현 | [affine_control_mapping.md](docs/affine_control_mapping.md) | 배율·부호·영점과 독립 검증 gate. 최신 수치·바닥은 최신 인계 우선 |
| 평면 검사 API | [floor_clearance.md](docs/floor_clearance.md) | 접촉 평면·bare-finger 표면·경로 검사. 현재 추가padding0mm |
| USB 관측·자세 측정 | [leader_follower_mujoco.md](docs/leader_follower_mujoco.md) | 연결·표시·측정·teleop 구조. 최신4번 절차는 최신 인계 우선 |
| 화면 매핑 후보 표시 | [display_candidate_preview.md](docs/display_candidate_preview.md) | 후보 표시 방식의 설명, 현재 후보 경로는 최신 인계 우선 |
| 실물 재생 구조 | [sim_to_real_replay.md](docs/sim_to_real_replay.md) | dry-run·실행 gate·종료 정책. 로봇 없는 현재는 dry-run만 가능 |
| 웹 조종기 | [follower_web_controller.md](docs/follower_web_controller.md) | 서버·API·제어 조건. 초보자 실행은 [FOLLOWER_WEB_GUIDE.md](FOLLOWER_WEB_GUIDE.md) |
| 기본 물리 검증 | [preflight.md](docs/preflight.md) | 과거 받침대·패드 장면 검증, 현재 bare-finger 성공과 구분 |
| 측정 참고 | [camera.md](docs/camera.md) | 실습 원자료. 보정 완료 값으로 간주하지 않음 |

과거 종합 진행 문서 `SO101_MuJoCo_실습_진행요약.md`, YOLO 직후 평가 `current_status_assessment.md`, 이전 재개 문서 두 개는 **역사적 자료**입니다. 현재 문서 지도의 대표 안내로 사용하지 않습니다. 원본은 삭제하지 않습니다. 같은 주제를 확장하면 새 대표 문서와 이 표의 연결을 함께 갱신합니다.

## 6. 폴더와 파일의 책임

| 위치 | 역할 |
|---|---|
| [src/](src/README.md) | 재사용 Python 구현, 웹 정적 파일. 모듈별 실행·import 방법은 해당README |
| [scripts/](scripts/README.md) | 터미널 실행 진입점·셸 launcher·환경 검사. 각 파일의 준비물·실행·출력은 해당README |
| `scenes/` | 프로젝트 전용 MJCF 장면 |
| `SO-ARM100/` | 수정 금지인 원본 모델·mesh |
| `context/` | 현재 상태·단계별 계획·매핑·초기자세·평면 설정 |
| `artifacts/` | 실행 근거·실패 분석·학습 결과·체크포인트 |
| `data/` | 생성된 탐지·동작·에피소드 데이터 |
| `tests/` | 기능·가드·기록·웹 서비스 회귀 검사 |
| `environment/` | 환경 준비 안내·과거 패키지 기록 |

세션을 바꿀 때는 [RESUME.md](RESUME.md) → 최신 인계 문서를 읽습니다. 동일 폴더에는 작업 파일이 남지만, 새 clone에는 미커밋 변경·ignored 데이터·가중치·환경이 자동 포함되지 않습니다. [AGENTS.md](AGENTS.md)는 작업 규칙, [PARALLEL_WORK_PLAN.md](PARALLEL_WORK_PLAN.md)는 역할별 작업 계획이며 완료 증거는 상태JSON과 실행 산출물에서 확인합니다.

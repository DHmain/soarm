# 실행 프로그램 사용 안내

이 폴더는 사용자가 터미널에서 실행하는 진입점이다. 실제 제어·인식·기록·학습 구현은
[src 안내](../src/README.md)에 있다. 아래 명령은 모두 **프로젝트 루트에서** 실행한다.
작성 기준: 2026-11-05. 최신 검증 상태는 [state.json](../context/state.json)을 확인한다.

**현재 실물 로봇은 반납했다.** 처음에는 USB 없는 모델 검사·교사1회·저장 데이터 재생부터 진행한다.
실물 연결은 재확보 후 사용한다. 최신4번·실물 조건 실험은 [src 매뉴얼](../src/README.md)8~9절을 따른다.
웹 조종기는 현재 `--demo`로 모의 동작을 확인할 수 있다. 서버는 자동 실행되지 않는다.

## 1. 처음 시작하기

새 터미널마다 다음 순서로 실행한다. 기존 `lerobot` 환경을 사용한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd /home/ssafy/robotics/soarm_mujoco
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/artifacts/environment/ultralytics"
export YOLO_AUTOINSTALL=false
export HF_DATASETS_CACHE="$PWD/artifacts/environment/hf_datasets_cache"
python scripts/inspect_robot.py
```

정상이라면 관절·액추에이터 목록과 `SO-101 Model Loaded Successfully!`가 출력된다.
환경이나 원본 모델이 없는 새 복사본은 먼저 [RESUME.md](../RESUME.md)를 따른다.
`SO-ARM100/`은 수정하지 않는다.

창 없이 이미지를 만드는 명령 앞에는 `MUJOCO_GL=egl`을 붙인다. GUI 명령은
데스크톱 디스플레이가 필요하며 headless용 환경변수가 남아 있다면 `unset MUJOCO_GL` 후 실행한다.
CLI가 있는 프로그램은 `python scripts/프로그램.py --help`로 옵션을 확인할 수 있다.
`inspect_robot.py`, `control_robot.py`, `check_control_headless.py`, `install_yolo_runtime.py`는
옵션 파서 없이 바로 실행되므로 `--help` 용도로 실행하지 않는다.

## 2. 목적별 프로그램 목록

| 프로그램 | 기능 | 필요한 것 / 결과 |
|---|---|---|
| [inspect_robot.py](inspect_robot.py) | 관절·액추에이터·범위·물리 주기 확인 | GUI 없이 콘솔 출력 |
| [control_robot.py](control_robot.py) | 관절별 작은 목표각과 그리퍼 동작 시험 | GUI 필요. 기본 smoke test이며 작업 경로 정책이 아님 |
| [check_control_headless.py](check_control_headless.py) | 기본 관절 시험을 창 없이 실행·수치 검사 | 역사적 고정 경로 `artifacts/control/2026-11-03-headless.*`를 덮어쓰므로 보존 필요 |
| [preflight_pick_place.py](preflight_pick_place.py) | 기본 받침대 pick&place 반복·guard 검사 | `artifacts/preflight/` 보고서. 상자·live vision 검증과 별개 |
| [preview_scene.py](preview_scene.py) | 기본 장면 초기/완료 렌더 또는 GUI | 기본 렌더는 `artifacts/preflight/initial.png`, `placed.png`를 갱신 |
| [show_initial_pose.py](show_initial_pose.py) | 저장 초기자세 표시·가상 조정 | GUI 또는 `--check`. 실제 모터 명령 없음 |
| [generate_motion.py](generate_motion.py) | 교사 기반 큐브 투입·복귀, 관절 기록 | 새 출력 폴더, NPZ와 manifest. RGB 없음 |
| [collect_reference_sim.py](collect_reference_sim.py) | 두 카메라·관절·action을 LeRobot 형식으로 기록 | 기준 데이터의 `meta/info.json`, 렌더링·AV1 인코더 필요 |
| [collect_pilot_sim.py](collect_pilot_sim.py) | 여러 시뮬레이터로 성공 시연 수집·병합 | 위 수집기 조건과 충분한 자원 필요 |
| [replay_real_in_sim.py](replay_real_in_sim.py) | 실제 기록 관절값을 가상 팔에 표시 | 실제 기록 데이터 필요. 물리 재현·모터 제어 아님 |
| [replay_sim_on_real.py](replay_sim_on_real.py) | 가상 기록의 실기 재생 검사·명시적 실행 | 기본 dry-run. 실측 매핑과 전체 경로 검증 필요 |
| [follower_web.py](follower_web.py) | 토크·자세3개 저장/호출을 로컬 웹으로 제공 | 실기는USB 필요, `--demo`는 로봇 불필요. 아래10절 |
| [teleop_mujoco.py](teleop_mujoco.py) | 실기 관절 관측·MuJoCo 표시·자세쌍 기록·teleop | 모드에 따라 실기 포트/GUI 필요 |
| [check_training_environment.py](check_training_environment.py) | CUDA 실제 연산·공식 YOLO 설치 검사 | GPU가 보이는 환경. JSON 출력 |
| [install_yolo_runtime.py](install_yolo_runtime.py) | 누락된 Polars 런타임 보완 | 필요 시 네트워크에서 `.deps/`로 설치 |
| [prepare_detection_data.py](prepare_detection_data.py) | YOLO 합성 RGB·라벨 생성 | 렌더링 필요. 행동 시연 데이터가 아님 |
| [validate_detection_data.py](validate_detection_data.py) | YOLO 라벨·분할 검사 | 기존 탐지 데이터 필요 |
| [train_yolo_sim.py](train_yolo_sim.py) | 공식 YOLO 학습 | CUDA·검증된 탐지 데이터·가중치 필요 |

마지막 세 Python 파일은 `src/soarm/training/` 구현을 호출하는 호환 wrapper이다.

## 3. 권장 첫 실행: 모델 → 초기자세 → 물리 동작

```bash
python scripts/inspect_robot.py
python scripts/show_initial_pose.py --check
```

두 명령이 통과하면 GUI로 현재 물리 초기자세를 확인한다.

```bash
python scripts/show_initial_pose.py --adjust
```

`1`~`6`: 관절 선택, `Q/E`: 0.5도 조정, `Enter`: 가상 draft 저장, `R`: 초기화.
조정 없는 `python scripts/show_initial_pose.py`는 기본적으로 별도 follower 저장 참조를 표시한다.
`Tab`으로 참조/물리 초기자세를 비교한다. draft 저장이 현재 물리 프로필의 자동 변경을 뜻하지 않는다.

최신 물리 초기자세로 한 번 집어 상자에 넣고 복귀하기:

이 절의 교사는 **기존 패드 장면**이다. 처음 물리 동작을 재현하는 용도이며 최신4번 보정이나
패드 없는 실물 조건이 자동 적용되지 않는다. 새 조건 실험은 [src 매뉴얼](../src/README.md)8절을 따른다.

```bash
MUJOCO_GL=egl python scripts/generate_motion.py \
  --episodes 1 --max-attempts 1 --start-pose real \
  --seed 20261105 --root data/motion/my_first_teacher_run
```

`--root`는 **존재하지 않는 새 경로**를 사용한다. 재실행 시 다른 이름으로 바꾼다.
`--start-pose real`은 `context/simulation_start_pose.json`의 가상 자세이며 실기 보정 완료라는 뜻이 아니다.
`zero`는 이전 zero-arm/open-gripper 모드다. 성공 시 `manifest.json`의 `complete: true`,
attempt의 `success: true`, `return_completed: true`와 `episode_000000.npz`를 확인한다.
실패하면 종료 코드가 1이고 manifest에 이유가 남는다. guard를 완화하지 말고 원인을 확인한다.

GUI에서 동작을 관찰하려면 위 명령의 `MUJOCO_GL=egl`을 빼고
`--viewer --view front`를 추가한다. 창을 클릭하고 **Space**로 시작한다. 창 닫기는 시도를 중단한다.
명목 동작은 real 모드 68초지만 실제 계산·렌더링 시간은 더 길 수 있다.

주요 동작 옵션:

| 옵션 | 뜻 |
|---|---|
| `--episodes`, `--max-attempts` | 필요한 성공 개수, 최대 시도 수 |
| `--box-xy 0.32 0` | 상자 중심 월드 XY, m. 변경 배치는 재검증 필요 |
| `--jitter-mm 1` | 큐브 X를 ±1mm 변화. 지원 범위 0~2mm, Y 고정 |
| `--seed` | 배치 난수 재현 |
| `--start-pan-deg` | 초기 pan만 덮어쓰기, -30~30도 |

## 4. 두 영상까지 기록하기

프로젝트 루트의 `so101_task001_20261104_111247/meta/info.json`을 기준 스키마로 사용한다.
해당 기준 데이터가 있어야 실행할 수 있다.

```bash
MUJOCO_GL=egl python scripts/collect_reference_sim.py \
  --episodes 1 --max-attempts 1 --start-pose real \
  --repo-id local/my_first_teacher_dual \
  --root data/episodes/my_first_teacher_dual
```

`--reference`로 다른 기준 데이터 루트를 지정할 수 있다. 상태·action은 MuJoCo rad이며
실제 데이터와 파일 형식이 같아도 실물 관절 좌표와 같다는 의미는 아니다.

결과를 확인하는 순서:

1. `collection_manifest.json`: `counts`, `complete`, attempt의 물리 성공·복귀 결과 확인.
2. `accepted/`: 성공 시연. `rejected/`: 실패 진단 자료로 구분.
3. `accepted/validation_report.json`: `passed: true` 확인.
4. `accepted/videos/`: front/wrist 640×480·30Hz·AV1 영상.
5. `accepted/simulation/`: 실제 취득 시각·phase·원시 상태/action 증거 NPZ.

수집기는 전체 영상 디코딩, schema, 카메라 시각, 원시값/Parquet 일치와 LeRobot 재로딩을 검사한다.
기존 검증의 real 모드1회는 카메라별2,040프레임이었다. 변경된 동작에서는 실제 보고서의 프레임 수를 확인한다.
임시 PNG 저장·인코딩 때문에 디스크와 시간이 필요하다.
교사 수집은 live vision 수집이나 ACT용 영상 추정 데이터 계약을 만들지 않는다.

여러 회 수집은 먼저 1회 검증한 뒤 다음처럼 수행한다.

```bash
MUJOCO_GL=egl python scripts/collect_pilot_sim.py \
  --episodes 2 --max-attempts 3 --workers 1 --start-pose real \
  --root data/episodes/my_teacher_pilot
```

성공 기록은 `dataset/`으로 병합하고 `pilot_manifest.json`과 최종 validation을 확인한다.
`--workers`는 동시에 실행하는 시뮬레이터 수다. 처음에는 1로 시작한다.

## 5. 기본 관절·받침대 시험

```bash
python scripts/control_robot.py
python scripts/preflight_pick_place.py --repeats 3
MUJOCO_GL=egl python scripts/preview_scene.py
```

첫 명령만 GUI 관절 시험이고, 나머지는 기존 받침대 과제 검증/렌더다.
`preview_scene.py --gui`는 초기 장면을 표시한다. 현재 상자 작업 관찰은 3절의 교사 viewer를 사용한다.
`check_control_headless.py`는 오래된 고정 출력명을 쓰므로 기존 근거를 보존해야 할 때 실행 전 백업한다.

## 6. 실제 기록 보기와 실기 연결

실제 기록을 창 없이 검사한 뒤 가상 팔에서 재생하기:

```bash
python scripts/replay_real_in_sim.py --episode 0 --check
python scripts/replay_real_in_sim.py --episode 0 --loop
```

기본 입력은 `so101_task001_20261104_111247/`이다. `--dataset`으로 변경한다.
`--speed`, `--camera free|front|wrist`, `--arm-units degrees|radians` 옵션이 있다.
기록 상태의 표시이며 실제 물리 동작 성공을 재현한 결과가 아니다.

실기 프로그램은 먼저 포트를 열지 않는 검사부터 한다.

```bash
python scripts/teleop_mujoco.py --check
python scripts/replay_sim_on_real.py --episode 0 --max-frames 150
```

두 번째 명령은 기본 시뮬레이션 데이터의 일부를 dry-run으로 검사한다. `--dataset`으로 입력을 바꾼다.
`--max-frames 0`은 전체 경로다. 일부 통과는 전체 경로 통과가 아니다.
실제 팔로워 읽기·표시가 필요할 때만 다음을 사용한다(포트 연결 및 GUI 필요).

```bash
python scripts/teleop_mujoco.py --follower-only
```

`--execute`는 실기 위치 명령을 활성화한다. 실측 매핑·보정·초기자세·전체 경로의 조건을 갖춘 후
[실기 재생 안내](../docs/sim_to_real_replay.md)와
[리더/팔로워 안내](../docs/leader_follower_mujoco.md)를 따라 사용한다.
화면 정렬이나 `--inspect-calibration`은 실제 제어 매핑의 검증을 대신하지 않는다.

## 7. 탐지 데이터·학습

GPU가 보이는 터미널에서 환경을 먼저 확인한다.

```bash
python scripts/check_training_environment.py --require-yolo \
  --output artifacts/environment/my_training_check.json
```

`Polars binary/PySeries` 오류가 있을 때만 `python scripts/install_yolo_runtime.py`로 런타임을 보완한다.

```bash
MUJOCO_GL=egl python scripts/prepare_detection_data.py \
  --scenes 30 --seed 101 --root data/detection/my_cube_box
python scripts/validate_detection_data.py --root data/detection/my_cube_box
python scripts/train_yolo_sim.py \
  --data data/detection/my_cube_box/dataset.yaml \
  --model yolo11n.pt --epochs 40 --batch 8
```

생성 경로는 새 경로를 쓴다. 위 30장면은 사용법 확인용 규모이며 성능 확보를 보장하지 않는다.
학습에는 CUDA와 공식 Ultralytics가 필요하며 CPU 대체를 사용하지 않는다.
결과는 `artifacts/training/`의 새 실행 폴더와 `latest_yolo.json`을 확인한다.
평가·ACT의 명령은 [src 안내](../src/README.md)와 [학습 명령](../docs/training_commands.md)에 있다.

## 8. 같은 폴더의 셸 실행기

| 파일 | 용도 |
|---|---|
| [setup_training_environment.sh](setup_training_environment.sh) | 학습 환경 설치/보완. 기존 환경이 동작하면 재설치용으로 실행하지 않음 |
| [train_simulation.sh](train_simulation.sh) | 학습 워크플로 실행. 상세 인자는 [학습 명령](../docs/training_commands.md) 참조 |
| [collect_simulation.sh](collect_simulation.sh) | CUDA 검사→live 위치 평가→영상 제어 물리 평가→시연 수집. gate 실패 시 중단 |

Live vision 준비가 끝난 뒤 `bash scripts/collect_simulation.sh --episodes 10`으로 실행한다.
교사 수집과 별개이며 현재 전체 live vision 성공은 미검증이다.

## 9. 현재 카메라와 자주 만나는 문제

- Wrist는 servo 5 `wrist_roll` 아래 `gripper`의 오른쪽에 있다. 2026-11-05에 좌우를 수정했다.
  과거 학습 이미지·저장 탐지·교사 영상은 왼쪽 배치여서 새 시점의 인식 호환성을 다시 평가해야 한다.
- `No module named soarm`: 1절의 `PYTHONPATH` 설정과 루트 작업 디렉터리를 확인한다.
- 출력 폴더가 이미 있음: 새 이름을 사용한다. 덮어쓰기/자동 resume를 가정하지 않는다.
- GUI 열기 실패: 데스크톱에서 실행한다. 이미지 저장은 `MUJOCO_GL=egl`을 사용한다.
- CUDA 검사 실패: GPU가 노출된 터미널에서 재검사한다. CPU 모델로 우회하지 않는다.
- Guard 중단: manifest의 오류와 trace를 확인한다. 한계·특이점 검사를 끄지 않는다.
- 데이터·가중치 없음: [복구 안내](../RESUME.md)에 따라 ignored 자산을 별도로 복구한다.

이 안내 작성 과정에서는 명령의 CLI와 파일 연결만 검사했다. 예시 명령 전체를 새로 실행하거나
학습·실기 구동을 수행한 것은 아니다.

## 10. 로봇 없이 웹 조종기 화면 사용하기

터미널1에서1절의 환경 활성화 후 다음을 실행한다.

```bash
python scripts/follower_web.py --demo
```

`Follower controller: http://127.0.0.1:8765 · DEMO (no hardware)` 출력이 보이면 브라우저 주소창에
`http://127.0.0.1:8765`를 입력한다. 이 주소는 같은PC에서만 열린다.
화면의 연결 버튼 → 자세 저장 → 토크ON → 저장 자세 이동 순서로 모의 transport 동작을 확인한다.
실제 USB와 로봇은 사용하지 않으며 실제 제어가 검증되는 것은 아니다.

- 이미 사용 중인 포트면 `python scripts/follower_web.py --demo --port 8766`으로 실행하고 브라우저 주소도8766으로 바꾼다.
- 서버 종료는 해당 터미널에서 Ctrl+C. 브라우저 탭만 닫으면 서버는 계속 실행된다.
- 모의 자세는 `context/follower_web_poses_demo.json`에 저장하며 실물 자세 파일과 분리된다.
- demo도 현재 기존 매핑·모델 guard를 사용한다. 거부 메시지는 해당 범위·바닥 조건을 확인한다.

실물 재확보 시에는 [처음 사용하는 사람용 웹 매뉴얼](../FOLLOWER_WEB_GUIDE.md)을 따른다.
`--demo`를 빼면 **실기 모드**다. 서버 시작만으로USB 연결/토크 변경은 없지만 연결 버튼부터 실제 버스를 사용한다.
실기에서 Ctrl+C는 토크OFF가 아니며 종료 전에 화면에서 토크 상태를 처리해야 한다.
현재 서버는 사용자가 닫은 상태를 유지하며 이 매뉴얼 갱신에서 실행하지 않았다.

## 11. 결과 읽기·중지·다시 실행

| 프로그램 종류 | 정상·실패 확인 | 중지·재실행 |
|---|---|---|
| 모델/초기자세 검사 | 콘솔과 종료코드 확인 | 즉시 종료. 오류면 모델·프로필·환경 확인 |
| 교사NPZ | `manifest.json`의 완료·시도 성공·가드 지표 | GUI 닫기 또는Ctrl+C. 부분 결과 보존하고 새root 사용 |
| 두 영상 수집 | 성공 판정과 `validation_report.json`을 각각 확인 | 중간 종료는 완성 데이터 아님. 새root로 재실행 |
| 실제기록 애니메이션 | GUI/`--check` 보고서의 한계·단위 경고 | 창 닫기. 실제 모터 쓰기 없음 |
| 웹demo | DEMO 표시와 화면의 오류·상태 확인 | 터미널Ctrl+C, 필요하면 포트 변경 |
| YOLO/ACT | 실행 폴더의 `run.json`, 학습 지표·가중치 | Ctrl+C 후 결과 보존. CLI 자동 이어학습 지원 안 함 |
| USB 읽기 도구 | 실제 연결·보정 일치·토크 상태를 보고서로 확인 | 현재 실물 없어 보류. 같은 포트를 두 도구가 쓰지 않음 |

`--help`는 **옵션 파서가 있는 프로그램만** 사용한다. 예를 들어 `python scripts/generate_motion.py --help`.
루트 README는 사용 목적을 고르는 지도이며 실행 전제·예시는 이 매뉴얼과 [src 매뉴얼](../src/README.md)에서 확인한다.

현재 새4번 실측 검증은0개이고 로봇을 반납했으므로 USB 캡처 단계를 지금 수행할 수 없다.
이전 실물 측정·구동 기록을 삭제하지 말고, [최신 인계](../docs/resume_joint4_2026-11-05.md)의
실측 미검증 상태를 유지한 채 오프라인 시뮬레이션 실험으로 진행한다.


## 실물 큐브 파지 참고 캡처

`python scripts/capture_real_grasp.py --output artifacts/control/<새 폴더>`: follower USB serial 5B14111556과 wrist 고정 식별 경로 사용. 토크가 이미 OFF일 때만 실행하며 위치·토크를 쓰지 않는다. 팔을 받쳐 실제 큐브 파지 자세를 만들고 정지 후 카메라 창에서 C로 관절값·원본 JPEG·후보 변환 각도를 저장, Q로 종료한다. 범위 밖 자세는 경고와 함께 참고 기록하며 제어에 허용하지 않는다. 수동으로 받친 파지 참고 자료이며 자력 파지 성공이나 학습 시연을 뜻하지 않는다.

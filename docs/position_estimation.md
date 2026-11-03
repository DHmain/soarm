# YOLO + RGB-D 3D 위치 추정 구현·검증

## 범위

V04의 정지 장면 위치 추정이다. 로봇의 물리 이동, 행동 에피소드 수집, ACT 학습, 실제 장치 구동은 수행하지 않는다.

입력은 RGB·광축 방향 깊이·카메라 보정·YOLO 검출이다. 추정기는 MuJoCo 객체 ID, 정답 pose, 정답 segmentation을 받지 않는다. 정답은 검증 실행부가 추정 후 오차를 계산할 때만 읽는다.

현재 버전은 **무잡음 시뮬레이션 RGB-D + 빨간 큐브 + 파란 정사각형 상자 + 알려진 치수 + 수평으로 놓인 물체**를 전제로 한다. 일반 색상·형상, 실제 RGB 카메라, 뒤집히거나 기울어진 큐브의 검증 결과가 아니다.

## 코드

| 파일 | 역할 |
|---|---|
| `src/soarm/perception/geometry.py` | 센서 프레임, 투영·역투영, RGB 표면 정제, 큐브 중심·상자 rim fit·안전 투입 영역 |
| `src/soarm/perception/detector.py` | 공식 Ultralytics GPU 추론, RGB→BGR 처리. CPU fallback 없음 |
| `src/soarm/perception/estimate_scene.py` | 현재 가상 장면에서 GPU 추론 후 좌표·시각화 저장 |
| `src/soarm/perception/validate_positions.py` | 정지 장면 live/replay 검증, 추정 후에만 정답과 비교 |
| `src/soarm/vision.py` | 동일 시각 RGB-D capture와 카메라 행렬 snapshot |
| `tests/test_perception_geometry.py` | 변환·입력 거부·부분 가림·허위 깊이점 검사 |

`configure_scene()`는 학습 이미지 생성과 검증에서 같은 초기 장면을 재구성하기 위한 장면 설정 함수다. 시뮬레이션 정답을 이용한 데이터/카메라 초기 배치와, 관측으로부터 수행하는 위치 추정은 분리한다. 이 초기 배치를 영상 제어 성공으로 계산하지 않는다.

## 처리 순서

1. `Cameras.capture()`가 물리 step 없이 같은 qpos/time의 RGB·depth·카메라 행렬을 저장한다.
2. YOLO가 cube/box ROI와 confidence를 제공한다. live 추론은 GPU만 사용한다.
3. ROI 안의 RGB 색·유효 깊이로 표면 픽셀을 정제한다. 색상 규칙만으로 전체 화면을 탐색하지 않으며 YOLO ROI가 없으면 좌표를 만들지 않는다.
4. 픽셀 `(u,v)`와 optical depth `d`를 MuJoCo 카메라 좌표 `((u-cx)d/f, -(v-cy)d/f, -d)`로 옮기고 카메라→월드 행렬로 변환한다.
5. 큐브는 보이는 표면의 footprint와 알려진 한 변 25mm로 중심·top z·yaw를 추정한다. 부분 가림/형상 불일치는 거부한다.
6. 상자는 bbox 중심의 깊이를 읽지 않는다. 파란 rim 표면에서 충분한 점이 지지하는 최고 수평면을 찾고, 폭을 아는 정사각형 테두리 띠를 여러 방향 seed로 fit한다. 독립적인 rim 방향이 부족하거나 fit 잔차가 크면 거부한다.
7. 알려진 wall 높이로 floor z를 계산하고 내부 polygon·큐브 중심의 안전한 배치 영역을 만든다. 검출 실패·낮은 confidence·잘못된 depth·형상 불일치 시 incomplete/rejected를 반환하며 정답으로 대체하지 않는다.

처음의 단순 min-area rectangle 중심은 가린 상자에서 수 mm 이상 치우쳤다. 단순 상위 depth percentile은 안티앨리어싱된 파란 경계의 깊이가 앞쪽 팔에 대응하는 사례에서 실패했다. rim band fit과 수평면 지지점 검사가 이를 보완한다. 실패한 개발 보고서도 `artifacts/perception/positions_*/report.json`에 보존한다.

## 좌표 계약과 크기

- 출력 frame은 `mujoco_world`이다. 현재 장면은 로봇 베이스 원점/방향이 월드와 일치한다. 베이스 배치를 바꾸면 별도 보정 변환이 필요하다.
- 큐브 `center_world` / `grasp_center_world`: 큐브의 기하 중심. 기존 로봇의 TCP 목표와 동일한 점이라고 가정하지 않는다.
- 상자 `center_world`: 상자 **내부 바닥 중심**. 상자 외형의 체적 중심이 아니다.
- `place_cube_center_world`: 큐브가 바닥에 놓일 때의 중심 높이를 포함한다.
- `inner_polygon_world_xy`: 내부 경계. `safe_center_polygon_world_xy`: 큐브 중심이 들어갈 수 있는 보수적인 영역.
- `yaw_rad`: 정사각형의 90도 대칭을 고려한다. 면에 라벨이 있는 객체의 절대 방향을 복원한 것은 아니다.
- 위치 m, 회전 rad, timestamp는 시뮬레이션 시간이다. confidence는 live YOLO 점수이며 위치 정확도의 확률이 아니다.

알려진 형상 priors는 `GeometryConfig`에 있다: 큐브 25mm, 상자 외부 86mm·내부 74mm, wall 높이 18mm. 이 수치는 실제 측정값이 아니라 현재 프로젝트 장면의 치수다.

안전 영역은 임의 cube yaw를 덮는 외접 반경, 3mm 벽 여유, 4mm 위치 오차 예산, 5도 yaw 오차 예산으로 내부를 축소한다. 이는 **해당 오차 한계가 지켜질 때의 기하적 여유**이며, 실제 센서 불확실성을 통계적으로 보장한 값이나 전체 로봇 충돌 회피 결과가 아니다. `transport_cube_center_min_z_m` 역시 큐브 중심의 기하적 최소값이며 팔·그리퍼·카메라 장착물을 포함한 이동 계획을 대신하지 않는다.

## 실행 준비

새 터미널마다 먼저:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
export PYTHONPATH="$PWD/src:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PWD/artifacts/environment/ultralytics"
export MUJOCO_GL=egl
```

## A. 현재 장면에서 live GPU 추론

GPU가 보이는 일반 데스크톱 터미널에서:

```bash
python src/soarm/perception/estimate_scene.py --camera both --pose approach
```

- `latest_yolo.json`의 완료 checkpoint를 사용한다. 다른 모델은 `--weights` 지정.
- `--pose approach`는 렌더링 초기 qpos만 설정한다. 로봇을 실제로 움직이는 trajectory 명령이 아니다.
- `artifacts/perception/live_positions_<timestamp>/positions.json`, `front.png`, `wrist.png` 저장.
- 필요한 pose가 없으면 exit code 1. 초기 손목이 작업 영역을 보지 않는 `--pose initial`에서는 incomplete가 정상일 수 있다.
- 이 세션에서는 GPU가 노출되지 않아 live GPU 추론은 아직 실행 검증하지 않았다. 임의 CPU 검출기로 대체하지 않았다.

## B. 저장된 실제 YOLO 검출로 정지 장면 재현 검증

```bash
python src/soarm/perception/validate_positions.py --mode replay --scenes 30
```

GPU에서 앞서 생성한 test 이미지 검출 txt를 사용한다. 다음 조건을 모두 검사한다.

- prediction report의 source가 해당 test split이고 checkpoint 해시가 일치한다.
- 같은 seed로 RGB-D 장면을 재구성하며, RGB를 같은 JPEG 설정으로 저장했을 때 기존 원본 이미지와 SHA256이 **완전히 일치**해야 한다. 다르면 오래된 검출을 깊이에 적용하지 않고 중단한다.
- 원본 RGB와 정확히 대응하는 검출·depth로만 위치를 추정한다.
- 저장된 txt에 confidence가 없으면 null로 유지한다. 임의 confidence를 만들지 않는다.
- 추정 후 정답과 비교해 XY 4mm, Z 2mm, yaw 5도(90도 대칭 기준), 두 카메라 XY 일치 4mm와 투입 영역 포함 조건을 검사한다.
- 소스 파일이 검증 도중 바뀌었으면 통과로 기록하지 않는다.

기본 replay는 `cube_box_v1`과 `yolo_evaluation_20261103_153323/predictions`에 대응한다. 다른 검출을 쓰려면 `--dataset`, `--predictions`, 필요하면 `--weights`도 함께 지정한다. 새 모델과 오래된 검출의 혼용은 해시 검사로 차단한다.

보고서는 `artifacts/perception/positions_<timestamp>/report.json`, 최신 통과 포인터는 `artifacts/perception/latest_positions.json`이다. 개발 반복에서 통과하지 못한 보고서는 삭제하지 않는다.

## C. 같은 장면을 live GPU YOLO로 재검증

```bash
python src/soarm/perception/validate_positions.py --mode live --scenes 30
```

이 명령은 저장된 검출 대신 공식 YOLO를 CUDA에서 다시 실행한다. CPU fallback은 없다. replay 성공을 이 명령의 실행 성공으로 간주하지 않는다.

## 검증 결과와 한계

최신 report의 `summary`와 소스 해시를 근거로 한다. 정지 30장면/60시점에서 front cube 30개·front box 30개, wrist에서 보이는 cube 18개를 평가하고, cube가 보이지 않는 wrist 12개에서 좌표 오출력을 검사한다. 카메라 pose는 시뮬레이터의 정확한 보정값을 사용하며 실제 손목 calibration은 여전히 추정 상태다.

이 test split은 detector 학습에 사용되지 않았지만 이후 geometry 개발·수정에 사용했다. 전체 perception pipeline의 최종 일반화를 입증하려면 독립된 새 seed·새 배치에서 live 검증해야 한다. replay는 YOLO 재추론 시간, 실시간 지연, 영상 기반 이동 또는 파지 성공을 검증하지 않는다.

## 다음 단계 V05

제어·기록 구현과 GPU 일반 터미널 실행 순서는 [simulation_collection.md](simulation_collection.md)에 있다. 구현 여부와 live 검증 여부를 구분한다.

- 이 추정 결과를 기존 Expert의 파지 TCP·높이·상자 목표 생성에 연결한다.
- 기존 고정 TCP 오프셋과 높이, 정답 cube/box fallback 경로를 정리한다.
- 손목 보정은 수직 하강 전에 완료하고 검출 불일치/유실이면 중단한다.
- 특이점·분기·관절 한계·전체 형상 충돌과 시간 정합을 함께 검사한다.
- 현재 결과만으로 행동 에피소드 수집이나 ACT rollout 성공을 선언하지 않는다.

# Front 파지 중심 키포인트 규약

작성일: 2026-11-05. P01 입력 규약과 P02 연결부의 구현이다.
이미지 검출 모델은 아직 없으며, 현재 cube/box YOLO bbox를 파지 중심 검출로 간주하지 않는다.

## 기준점

| 이름 | 의미 | 높이 입력 |
|---|---|---|
| `grasp_center` | 보정된 두 손가락 사이의 파지 기준점. 시뮬레이션 라벨은 기존 동명 site를 기준으로 하되 실제 TCP와 일치 여부를 별도 검증 | 해당 기준점의 world Z |
| `cube_top_center` | 큐브 윗면의 기하 중심 | 윗면 world Z |
| `box_opening_center` | 상자 rim 평면에서 내부 입구의 중심 | rim world Z |

그리퍼 bbox 중심·물체 body 원점·손가락 끝의 영상 중점을 위 기준점과 혼용하지 않는다.
특히 원근 투영된 두 손가락 점의 중점이 3D 파지 중심의 투영과 같다고 가정하지 않는다.
Cube 윗면 중심과 body 중심은 수평으로 놓인 큐브에서 XY를 공유하지만 높이는 다르다.

## 데이터와 입력

- `FrontKeypoint`: label, 왜곡 보정된 원본 영상 pixel `(u,v)`, confidence,
  visible, frame_id, timestamp, camera. 시각은 호출자의 `now`와 같은 clock을 사용한다.
- Crop/resize/letterbox 검출 좌표는 원본 보정 영상 좌표로 복원한 뒤 전달한다.
- 동일 front 프레임의 두 기준점만 조합한다. 두 점의 confidence를 각각 검사한다.
- 가림/관측 불가/판정 불가는 runtime에서 거부한다. 가려진 점의 annotation 좌표를 runtime 관측으로 넘기지 않는다.
- 파지 중심은 빈 공간의 가상 기준점이므로 깊이 표면 일치로 visibility를 판정할 수 없다.
  라벨링 시 양쪽 파지 구조의 관측 가능성으로 판정하고, 미확정 장면은 학습·평가에서 따로 관리한다.
- 합성 좌표·site·segmentation은 label/평가에만 사용한다. Runtime 입력은 이미지 추정이어야 한다.
- Confidence 기본 gate 0.5는 구현 시작값이다. 정확도 보장이 아니며 검증 데이터로 조정해야 한다.

## 실행 가능한 연결부

`soarm.perception.front_keypoints.alignment_from_keypoints()`는 유효한 기준점 쌍을
P02 `relative_xy()`에 연결한다. 두 기준점 높이는 측정·보정된 값으로 별도 제공한다.
출력 `error_xy_m`은 target minus gripper이며 이동 명령이나 정렬 수렴 판정이 아니다.
제어기는 별도로 특이점·분기·충돌·수직 접근 조건을 검사해야 한다.

## 남은 작업

1. 위 규약으로 별도 인식 데이터 작성. 장면/episode 기준 split과 가림 사례 분리.
2. 공식 CUDA 키포인트 모델 학습·추론과 원본 영상 좌표 복원 구현.
3. 독립 영상에서 pixel 오차·상대 XY 오차·미검출·가림 거부 성능 평가.
4. 그 뒤 P04 결과와 결합해 front 정렬 제어 검증.

계산·입력 거부 테스트 통과는 인식 성공이나 파지 성공의 증거가 아니다.

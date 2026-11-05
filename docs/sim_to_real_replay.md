# 시뮬레이션 움직임을 실제 SO101에 적용하는 Python

실행 파일은 `scripts/replay_sim_on_real.py`, 구현은
`src/soarm/control/replay_hardware.py`다. 기본 실행은 **시리얼 포트를 열지 않는 dry-run**이다.
현실 데이터의 화면 애니메이션용 `replay_real_in_sim.py`와 구분한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
python scripts/replay_sim_on_real.py --episode 0
```

기본은 검증된 pilot50 데이터의 첫 150프레임(약 5초)이다. 기본 `--trajectory state`는
실제 시뮬레이터에서 측정된 관절 움직임을 목표로 사용한다. 원래 액추에이터 목표를
검사하려면 `--trajectory action`을 쓴다. 양쪽 모두 원본 rad 단위와 joint 순서를
검사하고, sidecar와 Parquet 일치를 확인한다. 실제 적용 시에는 0.25배속으로 보간한다.
파일/보고서의 dry-run 통과는 실제 로봇 재생 성공을 뜻하지 않는다.

## 현재 확인된 제한

0번 에피소드 첫 150프레임의 dry-run은 통과했다. 전체 에피소드에서는 다음이 검출돼
실기 전송 전에 중단한다. 제한값을 완화하거나 팔 각도를 자동 클리핑하지 않는다.

- `--trajectory action --max-frames 0`: 305번 프레임 descend 목표에서 테이블과 약 1.31mm 겹침.
- `--trajectory state --max-frames 0`: 814번 프레임 transfer에서 모델 관절 한계 초과.

시뮬레이터의 접촉/서보 동역학과 액추에이터 목표는 실측 관절 상태와 다를 수 있다.
전체 실기 재생에는 실측 매핑과 경로 재검증이 필요하다. 현재 실기 구동은 하지 않았다.

## 실측 매핑

`context/sim_to_real_mapping.template.json`을 별도 파일로 복사해 실측값으로 작성한다.
초기 자세의 근사값인 `context/simulation_start_pose.json`은 실기 매핑으로 쓰지 않는다.

| 필드 | 의미 |
|---|---|
| `arm_sign` | 팔 5관절의 실측 방향, 각각 +1 또는 -1 |
| `arm_offset_deg` | 실물 degree = sign × sim rad의 degree 변환 + offset |
| `real_min`, `real_max` | 팔 degree 5개 + gripper 정규화 단위 1개의 실측 허용 범위 |
| `gripper_sim_closed_open_rad` | 모델에서 닫힘/열림으로 대응시킬 값 |
| `gripper_real_closed_open` | 실제 정규화 gripper의 닫힘/열림 대응값 |
| `robot_id`, `calibration_sha256` | 실제 팔 ID와 사용한 보정 파일 해시 |
| `verified`, `evidence_file` | 측정 검증 상태와 실제 측정 근거 JSON 경로 |

그리퍼의 음수 over-close 목표만 측정된 닫힘 값으로 포화시킨다. 팔 목표나
측정된 열림 범위 밖의 목표를 임의로 클리핑하지 않는다.

근거 JSON은 `source: "measured_hardware"`, 같은 `calibration_sha256`,
`scene_registration_verified: true`, `paired_joint_samples`를 포함해야 한다.
각 sample은 같은 실제 자세에 대응하는 `sim_rad: [6개]`, `real_pos: [6개]`다.
최소 3개 실측 자세가 필요하고, 각 관절은 5도(그리퍼 5단위) 이상의 측정 범위를
가져야 한다. 프로그램이 팔 1도/그리퍼 2단위 이내의 매핑 잔차를 검사한다.
시뮬레이션 fixture나 임의 숫자를 실측 근거로 쓰지 않는다.

## 실기 실행 옵션 — 측정 및 경로 검증 후

아래 파일 `context/sim_to_real_mapping.json`은 현재 만들지 않은 **실측 매핑 파일**이다.
템플릿은 미검증 상태이므로 그대로는 실제 실행되지 않는다.

```bash
python scripts/replay_sim_on_real.py \
  --episode 0 --max-frames 150 --speed 0.25 \
  --mapping context/sim_to_real_mapping.json \
  --port /dev/ttyACM1 --robot-id my_follower_arm --execute
```

매핑 근거와 현재 보정 파일 해시를 확인한 다음에만 하드웨어 드라이버를 가져온다.
연결 후 모터 보정/position mode를 읽어 확인하며, 자동 보정이나 PID 설정 변경은 하지 않는다.
실제 팔이 정지해 있고 데이터 첫 관측 자세와 0.05rad 이내인지 확인한다.
처음부터 해당 자세로 크게 이동시키는 동작은 하지 않는다. 최초 확인은 물체 없이 수행한다.

관절 피드백을 sim 좌표로 역변환해 Jacobian 여유/분기, 모델 충돌, 수직 구간 XY 2mm,
팔 추종 오차 0.08rad를 검사한다. 목표 경로는 기존 5mrad 간격의 구간 가드를 사용하고
명령 변화율은 0.5rad/s를 넘으면 거부한다. 실기 피드백은 30Hz 제어 주기에서 읽으며
100ms 피드백/계산 지연, 150ms 주기 지연에 중단한다. 이는 실제 힘/장애물 감지나
500Hz 실기 감시가 아니며, 등록된 모델 밖의 물체·케이블 충돌은 감지하지 못한다.

오류나 Ctrl+C에서는 새 목표 전송을 중단하고 포트를 닫되 **마지막 목표와 토크를 유지**한다.
종료 시 자동 토크 해제로 팔이 떨어지는 것을 피하기 위한 정책이다. 실제 작업대의
정지/전원 조작을 별도로 준비해야 하며 Ctrl+C를 물리 비상정지로 간주하지 않는다.
실행 결과와 전송 수는 `artifacts/control/sim_to_real_<timestamp>.json`에 저장한다.

# Leader → follower 조종과 MuJoCo 실시간 표시

`scripts/teleop_mujoco.py`는 두 팔의 보정된 관절값을 읽고 **follower의 실제 피드백**을 MuJoCo에 표시한다. 시뮬레이터는 순기구학 애니메이션이며 물리 적분·에피소드 수집을 하지 않는다. 기존 녹화 데이터 재생과 별개다.

제어 활성화 중 한 주기의 흐름은 **leader 읽기 → follower 목표/경로 검사 → follower 명령 전송 → follower 관절 재측정 → 좌표 변환 → MuJoCo follower 표시**다. 명령 전에도 추종 오차/경로 검사에 필요한 follower 값을 읽는다. 표시에는 반드시 명령 전송 후 다시 읽은 피드백을 사용한다. 모터가 목표에 도달할 때까지 기다리지 않으므로 실제 추종 지연도 화면에 반영된다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
ls -l /dev/serial/by-id/

# 보정 파일 확인만 수행: 포트와 GUI를 열지 않음
python scripts/teleop_mujoco.py --check

# 관측 모드: 두 포트에서 읽기만 하고 모터 목표/토크를 변경하지 않음
python scripts/teleop_mujoco.py \
  --leader-port /dev/ttyACM0 --leader-id my_leader_arm \
  --follower-port /dev/ttyACM1 --follower-id my_follower_arm
```

다른 프로세스가 같은 포트를 사용 중이면 먼저 종료한다. 기존 LeRobot 보정 파일이 필요하며, 연결 후 모터 보정과 파일이 일치하는지 검사한다. 자동 보정/PID 설정은 하지 않는다. 관측 모드는 leader를 움직여도 follower를 구동하지 않는다. 다른 제어기가 follower를 움직인다면 그 실제 움직임을 표시한다. 매핑 없는 화면은 팔 degree→rad, 그리퍼 0..100→0..100도라는 근사 해석이며 모델 한계 밖의 자세도 그대로 표시한다.

## 보정 불일치를 화면에서 진단하기

2026-11-04 연결 시 leader와 follower 모두 기존 보정 파일과 모터 readback의 불일치가 관측됐다. 일반 모드에서는 중단한다. 아래는 **follower만 연결해 읽는 진단 모드**다. 저장된 보정 파일이나 모터 설정을 덮어쓰지 않는다.

```bash
python scripts/teleop_mujoco.py \
  --follower-only --inspect-calibration \
  --follower-port /dev/ttyACM1 --follower-id my_follower_arm
```

창에 `CALIBRATION MISMATCH`, 관절 순서, 저장 보정 기반 실제 값, MuJoCo 모델 각도를 표시한다. 두 값의 단위는 팔 degree, 실제 gripper는 정규화 단위, 모델 gripper는 degree다. 현재 모터와 저장 보정이 다르므로 실제 값 자체도 미검증이다. 보정 불일치를 먼저 해소한 뒤 정확한 모델 매핑을 측정한다. 진단 모드는 보정 완료나 검증된 매핑을 대신하지 않는다.

`--follower-only`와 `--inspect-calibration`은 모두 `--execute`와 함께 사용할 수 없다. 명령 전송/토크 변경 없이 현재 자세만 표시하며, 팔을 힘으로 움직이지 않는다. 진단 결과의 `calibration_diagnostics`에 저장 보정과 모터 readback이 남는다. 이 보고서는 창을 닫을 때 저장된다.

## 현재 실제 초기자세를 시뮬레이션 초기자세에 정렬

2026-11-04 현재 실제 follower가 초기자세라는 사용자 확인에 따라 10회 정지 관측값을
`context/simulation_start_pose.json`의 가상 초기자세에 대응시켰다. 저장 파일은
`context/follower_display_alignment.json`이다. 이 파일은 관측 화면에만 사용하는
단일 자세 오프셋이며, 제어용 `sim_to_real_mapping.json`과 구분한다.

```bash
# 저장된 초기자세 오프셋을 적용해 follower 관절값 표시
python scripts/teleop_mujoco.py \
  --follower-only --inspect-calibration \
  --follower-port /dev/ttyACM1 --follower-id my_follower_arm \
  --display-alignment context/follower_display_alignment_v3.json
```

변환은 `sim = sim_initial + deg2rad(real - real_initial)`이다. 현재 초기자세에서
저장한 가상 자세와 정확히 일치하며 이후 실제 관절 변화량을 반영한다. 팔 방향 +1과
그리퍼 1단위→1도는 아직 가정이다. 한 자세로 관절 방향·배율·그리퍼 전체 범위나
실제 기구학을 검증할 수 없으며, 모터/저장 보정 불일치도 해소하지 않는다.
화면 정렬이 맞았다는 이유로 실제 제어 매핑을 검증 완료로 표시하지 않는다.
매핑 파일은 `verified: false`, `scope: display_only_single_pose`로 저장하고
`--execute`와 함께 사용하면 포트 연결 전에 거부한다.

다시 캡처할 때에는 실제 팔을 초기자세에 정지시킨 뒤 아래와 같이 **새 파일 경로**를
지정한다. 기존 파일은 덮어쓰지 않는다. 0.5도/그리퍼 단위 이상 움직이면 저장을 거부한다.

```bash
python scripts/teleop_mujoco.py \
  --follower-only --inspect-calibration \
  --follower-port /dev/ttyACM1 --follower-id my_follower_arm \
  --align-initial context/simulation_start_pose.json \
  --save-alignment context/follower_display_alignment_v4.json
```

## 두 팔을 조종하려면

[실측 매핑 안내](sim_to_real_replay.md)에 따라 실제 follower와 모델의 좌표·작업대 대응을 검증한 파일이 필요하다. 현재 이 실측 파일은 작성되지 않았다. 아래 경로는 측정 후 만들 파일이다.

LeRobot의 기존 모터 보정 파일은 엔코더 값을 degree/정규화 값으로 바꾸기 위한 파일이다. 별도 실측 매핑은 그 값을 MuJoCo 관절 영점·방향·그리퍼 범위에 대응시키며, 실물 제어에 사용하는 모델 가드에도 필요하다. 임의의 영점/방향이나 `verified: true`만 입력해서는 검증을 대신할 수 없다.

```bash
# 실측 매핑을 작성한 뒤, 실제 연결 없이 실행 전제 확인
python scripts/teleop_mujoco.py \
  --mapping context/sim_to_real_mapping.json --execute --check

# 위 확인을 통과한 뒤 데스크톱 터미널에서 실행
python scripts/teleop_mujoco.py \
  --leader-port /dev/ttyACM0 --leader-id my_leader_arm \
  --follower-port /dev/ttyACM1 --follower-id my_follower_arm \
  --mapping context/sim_to_real_mapping.json --execute
```

창에서 **Space**로 제어를 활성화/일시 정지한다. 활성화할 때 정지한 follower와 leader의 현재 관절값을 각각 기준점으로 잡고, 이후 leader의 관절 변화량을 follower 목표에 더한다. 따라서 두 팔을 처음부터 같은 자세로 강제 이동하지 않는다. 팔 관절은 양쪽 보정된 degree를 같은 방향으로 해석하므로 두 팔의 보정 방향이 맞아야 한다. 그리퍼는 정규화 0..100 단위다. follower는 기존 position mode 설정이 필요하다.

활성화 시 follower 현재 위치를 hold 목표로 기록한 후 follower 토크를 켜고 leader 토크를 해제한다. 팔은 천천히 움직인다. 기본 30Hz에서 팔 목표 변화 0.5rad/s, 그리퍼 100단위/s, 추종 오차 0.08rad, 100ms 읽기/계산 및 150ms 주기 지연을 넘으면 중단한다. 모델 관절 한계·특이점·IK 분기·명령 구간·자체/등록 환경 충돌 가드를 사용하며 위반 목표를 클리핑하지 않는다. 자유 관절 조종 도구이므로 자동 파지/수직 하강 정책을 실행하지 않는다.

Space 일시 정지 시 마지막 follower 목표를 유지한다. 다시 활성화하면 기준점을 새로 잡는다. 창 닫기/Ctrl+C/오류 시 포트를 닫고 **follower의 마지막 목표와 토크를 유지**한다. 활성화한 leader는 토크 해제 상태로 남는다. 물리 정지/전원 조작은 별도로 준비한다. 모델 밖 장애물이나 힘을 감지하는 도구는 아니다.

결과는 `artifacts/control/teleop_mujoco_<timestamp>.json`에 저장한다. 구현·수치 단위 테스트는 확인했지만 실제 두 팔 제어와 GUI 동작은 아직 검증하지 않았다. 실측 매핑이 없으면 `--execute`는 포트를 열기 전에 거부된다.

명령 전송 → 피드백 재측정 → 좌표 변환 → 화면 전달 순서는 모의 장치 테스트로 확인했다. 표시값이 목표값과 다른 실제 피드백을 따르는 경우, 관측 전용 모드의 무명령/무토크변경, 가드 거부 시 명령 미전송과 양 포트 정리도 검사했다. 이는 실제 모터·GUI 검증을 대신하지 않는다.

새 모터 보정 동기화 후 현재 실제 초기자세를 다시 캡처한 최신 관측 정렬은 `context/follower_display_alignment_v2.json`이다. 모터/저장 보정 일치 검사를 통과한 상태에서 10회 동일 관절값을 관측했고 초기 정렬 오차는 0rad다. 이전 파일은 과거 보정값 기준이므로 재사용하지 않는다. 최신 파일도 한 자세의 화면 정렬용이며 실제 제어 매핑 검증은 별도다.

## 다음 단계: 초기자세 밖에서 독립 자세쌍 측정

초기자세 화면 대응을 사용자 확인한 뒤에는 다른 실제 자세에서도 관절 방향·각도 변화량을
확인한다. 다음 모드는 follower의 토크가 **이미 OFF**일 때만 시작하며 모터/토크 명령을
보내지 않는다. 팔을 받치고 작은 움직임부터 시작한다. 토크 ON이면 힘으로 움직이지 않고
기존 제어기를 정지해 수동 측정 준비를 먼저 한다.

```bash
python scripts/teleop_mujoco.py \
  --follower-only --follower-port /dev/ttyACM1 --follower-id my_follower_arm \
  --display-alignment context/follower_display_alignment_v3.json \
  --pose-pairs artifacts/control/independent_pose_pairs_v2.json
```

출력은 새 파일 경로여야 한다. 최초 실행 중인 측정 파일은
`artifacts/control/2026-11-04-independent-pose-pairs.json`이다.

1. 실제 팔을 받치고 관절 하나만 조금 움직여 정지시킨다. 먼저 shoulder_pan부터 확인한다.
2. MuJoCo 창을 클릭하고 **C**: 정지한 실제 관절값을 고정한다. 화면은 수동 기준 자세 편집으로 전환한다.
3. **1–6**으로 관절 선택: pan, lift, elbow, wrist_flex, wrist_roll, gripper 순서.
4. **Q/E**로 선택한 가상 관절을 -/+0.5도 조절해 실제 팔 자세와 눈으로 맞춘다.
5. **Enter**로 시각 비교 결과를 확인·저장한다. **R**은 취소하고 live 표시로 복귀한다.
6. 다른 자세와 다른 관절에서 반복한다. 방향 확인 후 크기가 다른 여러 자세를 측정하고,
   그리퍼도 닫힘·열림을 별도 확인한다. 한 시연의 최솟값·최댓값을 관절 한계로 간주하지 않는다.

C와 Enter 사이 실제 팔이 움직이면 저장을 거부한다. 가상 관절을 독립적으로 조절하지 않은
자동 변환 화면은 측정 근거로 저장하지 않는다. 저장된 자세쌍은 operator visual estimate로
기록하고 정확도·전체 범위·작업대 등록은 미검증으로 유지한다. 이 단계는 독립 근거를 수집하는
도구이며, 수집만으로 `sim_to_real_mapping.json`을 검증 완료로 생성하지 않는다.

순차 실기 재생 준비의 최신 초기 정렬은 `context/follower_display_alignment_v3.json`이다. follower 보정값을 동기화하고 재연결 검증한 뒤, 사용자가 초기자세 준비를 확인한 상태에서 최신 수동 조정 가상 초기자세에 대응시켰다. 이전 v1/v2는 과거 좌표·가상 타깃 기준이다. 현재 독립 자세쌍 출력은 `artifacts/control/2026-11-04-sequential-independent-pose-pairs.json`이며 측정·검증은 진행 중이다.


## 2026-11-06 독립 검증 수집 안내 개선

`--independent-validation`에서는 표시 후보의 `observed_real_range`를 읽어 실물값과 보정 실측 범위를 표시한다. C로 고정한 동안은 고정값, 그 외에는 현재 피드백값을 표시한다. 범위를 벗어난 실물 자세는 Enter 저장 전에 거부한다. 이는 시뮬 관절 한계 검사와 별도이며 보정 범위를 자동 확장하지 않는다.

저장 샘플의 관절별 최대−최소 변화량을 표시하고, 5 미만인 관절은 `NEED MORE`로 안내한다. 최소 3개와 모든 관절 변화량 5 이상은 수집 범위 조건일 뿐이며, 화면의 준비 안내가 최종 검증 통과나 실물 제어 승인을 의미하지 않는다. 수집 후 `soarm.control.validate_mapping_poses`로 별도 검증한다. 팔 관절값 단위는 도, 그리퍼는 실물 보정 단위다.

검증 근거: `artifacts/control/2026-11-06-validation-guidance/report.json`. 자동 검사만 수행했으며 새 GUI 표시와 실물 저장 차단은 아직 현장 검증하지 않았다.

# 0mm 바닥 여유 및 보정 범위 내 접근 재검증

2026-11-05. USB 연결·실물 명령·학습 없음. 기존 장면과 데이터는 유지하고 별도 RealConditionTeacher에서 검사했다. 하향 방향, 수직 경로, 관절 범위, 분기·특이점·충돌 검사는 유지했다.

## 결과

- 현재 평면의 추가 padding은 0mm. 별도의 계획 추종 여유 2mm는 유지했다.
- 원래 물체 위치 X=220mm, 접근 Z=68mm는 첫 IK에서 거부되어 물리 구동 0초였다.
- X=80~320mm(20mm 간격), Y=0, Z=25/30/35/40/50/60/68/80/100/120/160/200mm의 156개 끝점을 검사했다. 기본 IK 허용과 추가 위치 오차 2mm 이하·하향 각도 오차 0.03rad 이하를 모두 만족한 후보는 (200,0,25), (220,0,25)mm 두 개였다. 이는 이산 탐색 결과이며 전체 작업공간 불가능 증명이 아니다. 기울어진 파지는 하향 자세 요구 때문에 채택하지 않았다.
- X=220mm 후보: 접근 중 0.158초에 상자 벽과 1.147mm 침투가 검출되어 중단했다.
- X=200mm 후보: reset 때만 큐브를 20mm 가까이 배치했다. 접근 6초 → 정렬 2초 → 하강 6초 → 닫기 10초를 실행했다. 하강 XY 오차 최대 0.659mm, 기록 상태 기준 바닥 최소 거리 2.468mm였다. 모든 물리 스텝의 기존 바닥 검사도 유지했다.
- 이어지는 Z=65mm 수직 상승 목표는 보정된 관절 범위의 IK에서 거부되어 실행되지 않았다. 큐브 최고 중심 Z는 약 2.523mm로, 닫기 완료는 실제 파지·상승 성공 근거가 아니다. 성공 집기 및 새 학습 시연은 0개다.

## 다음 작업

현재 경로를 이어가려면 4번 wrist_flex의 추가 실측과 독립 자세 검증을 우선 수행한다. 이전 끝점 진단의 약 85도는 기존 접근 목표에 대한 참고값이며 모든 경로에 대한 충분조건은 아니다. 설정 범위를 임의로 넓히지 않는다. 범위가 확보된 뒤 bare-finger TCP/접촉과 수직 상승을 재검사하고, 이후 상자 투입까지 통과시킨다.

## 근거와 재실행

- [기존 목표 재검증](../artifacts/sim_to_real/2026-11-05-zero-padding-baseline-current/report.json)
- [156개 끝점과 두 물리 경로](../artifacts/sim_to_real/2026-11-05-zero-padding-workspace-low/report.json)
- [회귀 검사 14개 통과](../artifacts/sim_to_real/2026-11-05-zero-padding-tests.txt)

새 출력 디렉터리를 지정한다. 먼저 기존 환경을 활성화한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
MUJOCO_GL=egl PYTHONPATH=src python -m soarm.sim_to_real.validate_adapted_scene --output artifacts/sim_to_real/zero_padding_recheck_new
PYTHONPATH=src python -m soarm.sim_to_real.review_workspace --output artifacts/sim_to_real/workspace_recheck_new
```

첫 명령은 경로 거부 시 종료코드 1을 반환한다. 두 번째는 진단 결과를 report.json에 기록하며 성공 시연 수집기로 사용하지 않는다. 렌더는 headless EGL이며 GUI 동작·실물 성공·실시간 시각 인식 검증을 의미하지 않는다.

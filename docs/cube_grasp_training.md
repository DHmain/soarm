# 빨간 큐브 파지 첫 ACT 실험

2026-11-16 사용자 요청: 상자 투입 이전에 빨간 큐브 집기를 먼저 학습한다.

범위는 기존 시뮬레이션 장면의 정렬 → 수직 하강 → 파지 → 수직 상승 → 1초 유지다. 큐브 중심이 초기 높이보다 15mm 이상 올라 있고 양쪽 jaw 접촉이 유지 구간의 모든 physics step에서 존재해야 성공이다. 물체 truth는 이 성공 평가에만 사용하고 제어 목표는 front/wrist 영상 추정에서 얻는다. 기존 특이점·IK 분기·충돌 검사는 유지한다.

첫 실험은 front 고정, cube XY ±2mm, yaw 고정이다. 과거 실물 적합 모델의 바닥 큐브 조건이나 카메라 위치 일반화 검증이 아니다. 기존 장면의 받침대·상자는 남아 있으며 상자 관측은 접근 높이 계산과 환경 feature의 문맥으로 사용한다. 상자 투입 동작은 기록하지 않는다.

새 seed 1611의 300장면/600영상은 정지 인식 검증용이다. ACT 행동 데이터와 구분한다. 파지 위치 검증은 front/wrist cube 정확도·가시성·오탐·상호 일치 기준을 유지하며, 상자 추정 결과도 기록하지만 상자 성공을 파지 수락 조건에 포함하지 않는다. cube_box 검증 기준과 성공 pointer는 별도로 보존한다.

새 CUDA 추론은 실제 렌더 프레임으로 수행한다. exact JPEG hash 일치는 저장된 검출을 재사용하는 replay 모드에서 필수이며 live에서는 일치 여부만 기록한다. 실제 위치 오차 기준은 XY 4mm/Z 2mm/yaw 5도다.

실행:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
bash scripts/train_cube_grasp.sh
```

CUDA 확인 → 파지용 정지 위치 검증 → live 물리 파지 3회 → 성공 10개 수집 → 전체 영상/시각/action 검사 → ACT 500 update 순서로 실행한다. 실패 gate는 중단하며 기존 데이터셋을 덮어쓰지 않는다. 로그는 `artifacts/training/grasp-<실행시각>.log`, 행동 데이터는 `data/episodes/cube_grasp_<실행시각>/`이다.

ACT는 기존 입력 계약(front/wrist RGB, 6관절 상태, 영상 추정 환경 feature)을 사용한다. chunk 16, batch 4, 기존 소형 ACT와 random ResNet18로 첫 학습을 점검한다. 단계 라벨은 기록되지만 정책 입력에는 아직 포함하지 않는다. 새 단계 전환 학습·smoothness loss·temporal ensembling 변경은 이 실험에 포함하지 않았다.

500 update와 오프라인 validation은 파지 정책 rollout 성공의 근거가 아니다. 이후 보류 배치에서 guarded 정책 실행·파지율·흔들림·개입률을 따로 측정해야 한다. 파지 전용 결과로 V04~V06 전체 큐브-상자 과제 완료를 선언하지 않는다.

## 이번 실행 결과

`artifacts/training/grasp-20261116_174131.log`: 파지용 위치 검증과 물리 3회 gate 통과, 10/10 시연, 카메라당 7800프레임 검사 통과. 하강·상승 XY 최대 이탈 0.512mm, 최소 scaled sigma 0.03049, 최대 condition 15.075.

ACT 실행 보고서는 `artifacts/training/act_cube_grasp_20261116_174131/run.json`, best 모델은 같은 폴더의 `best/`다. 8개 학습/2개 검증 episode로 CUDA 500 update 완료, 첫 검증 loss 1.3943 → 마지막·최저 0.2218, best 재로딩 후 유한한 action chunk 출력 검사 통과. 이는 오프라인 smoke training이며 정책 rollout 성공은 아직 미검증이다.

관련 단위/계약/가드 테스트 29개 통과. 근거는 `artifacts/training/2026-11-16-grasp-tests.json`과 `artifacts/training/2026-11-16-grasp-collection-summary.json`에 저장했다. 과거 detector checkpoint와 기존 데이터는 보존했다.

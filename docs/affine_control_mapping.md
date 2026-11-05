# 제어용 배율 매핑: 구현과 검증 경계

2026-11-05, 로봇 연결 없이 구현·테스트했다.

## 변환

`JointMapping`에 선택 필드 `arm_scale`(양수 5개)을 추가했다.
실제 팔 각도는 `arm_sign * arm_scale * degrees(sim) + arm_offset_deg`이다.
역변환은 같은 계수를 나눈다. 기존 파일에서 배율을 생략하면 1로 처리한다.
그리퍼는 기존 끝점 변환·과도한 열림 거부·명시적 over-close saturation을 유지한다.
팔 목표가 실기 범위를 벗어나면 clipping 없이 거부한다.

표시 후보의 식 `sim_deg = scale * real + offset`과 부호·배율 방향이 다르므로
`control_mapping_draft`가 역수를 취해 변환한다. 실제 후보에서 1,000개 범위 내 표본으로
표시·제어 역변환의 일치와 왕복 계산을 확인했다. 이는 물리 정확도가 아니다.

## 생성된 초안

`context/sim_to_real_mapping_affine.draft.json`은 **verified=false**이다.
기존 표시 후보·원본 캡처를 변경하지 않았다. 초안 생성은 장치에 연결하지 않는다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
PYTHONPATH=src python -m soarm.control.control_mapping_draft \
  --candidate artifacts/control/2026-11-05-display-mapping-bare-gripper.json \
  --output context/sim_to_real_mapping_affine.draft.json
```

이미 있는 출력은 덮어쓰지 않는다. 재생성하려면 새 출력 이름을 사용한다.

## 실제 실행 gate

기존 재생기와 teleop은 같은 JointMapping을 사용하므로 배율 변환을 지원한다.
하지만 초안은 실제 실행을 활성화하지 않는다. 기존 보정 hash·로봇 ID·측정 증거·
장면 등록·오차 한계(팔 1도, 그리퍼 2정규화 단위)를 유지한다.
Affine 매핑에는 추가로 다음을 요구한다.

- evidence `independent_validation=true`.
- 각 검증 표본의 고유 `sample_id`.
- 초안의 `fit_sample_ids`와 검증 표본 ID가 겹치지 않아야 한다.
- 기존 검증 표본 수·관절별 범위·잔차 검사도 통과해야 한다.

ID를 다르게 쓰는 것만으로 측정이 독립적이 되지 않는다. 실제로 새 자세를 측정해야 한다.
현재 18개 눈맞춤 자료와 그리퍼 끝점은 fitting source이며 검증 자료로 재사용하지 않는다.
현실 장면 등록과 독립 물리 오차는 아직 미검증이다. 임의로 verified를 켜지 않는다.

## 근거와 다음 단계

- `artifacts/control/2026-11-05-affine-control-tests.txt`: 신규 5개 + 기존 7개 테스트 통과.
- `artifacts/control/2026-11-05-affine-control-implementation.json`: 실제 후보 수치 일치 확인.
- 로봇 연결·모터 쓰기·실기 구동은 수행하지 않았다.
- 명시적 실기 재개 후 새 중간 자세를 측정하고, 오차·장면 등록 검증 이후 현재 자세와
  바닥 5mm 경로 guard를 다시 통과한 경우에만 저속 구동으로 진행한다.

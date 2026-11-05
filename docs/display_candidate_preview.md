# 후보 매핑 표시 전용 확인

2026-11-05: 관절별 3점, 총 18개 눈맞춤 캡처로 계산한 affine 후보를 적용한다.
실제 관절 읽기값 → 가상 자세 표시이며 모터 명령·물리 시뮬레이션은 실행하지 않는다.
실제 팔은 받쳐서 움직인다. 시작 시 torque OFF, 파일 보정 hash, 모터 보정 digest가
캡처 당시와 같아야 한다. `--execute`, 캡처, 다른 정렬·제어 매핑과 함께 쓸 수 없다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
python scripts/teleop_mujoco.py --follower-only \
  --display-candidate artifacts/control/2026-11-05-display-mapping-candidate.json
```

화면의 AFFINE CANDIDATE 표시는 미검증 후보 적용 상태다.
OUTSIDE CAPTURE RANGE는 해당 입력의 캡처 범위 초과, MODEL LIMIT는 변환된
가상 자세의 모델 한계 초과다. 값은 조용히 clipping하지 않으며 진단용으로 표시한다.
범위 밖 자세를 실제 제어에 사용해서는 안 된다.

2·3번 관절을 캡처에 쓰지 않은 중간 자세에서 비교하고, 그리퍼는 닫힘·중간·열림을
별도로 확인한다. 화면 일치 여부는 사용자 관찰·독립 측정 후 기록한다.
관측 창 실행과 계산 테스트 통과만으로 물리 보정이나 실제 구동을 검증하지 않는다.

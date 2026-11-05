# 현실 관절 기록을 MuJoCo 애니메이션으로 보기

실제 로봇을 연결하지 않고 `observation.state`를 프레임 순서대로 표시한다.
`action` 재생이나 물리 시뮬레이션 성공 검증과 구분한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
python scripts/replay_real_in_sim.py --episode 0
```

에피소드는 0–49다. 다른 에피소드/속도/카메라 예:

```bash
python scripts/replay_real_in_sim.py --episode 10 --speed 0.5 --loop
python scripts/replay_real_in_sim.py --episode 49 --camera wrist
```

| 키 | 동작 |
|---|---|
| Space | 재생 / 일시정지 |
| ← / → | 일시정지하고 한 프레임씩 이동 |
| Home 또는 R | 첫 프레임으로 돌아가 일시정지 |
| N / P | 다음 / 이전 에피소드, 첫 프레임에서 일시정지 |
| ↑ / ↓ | 속도 두 배 / 절반 (0.125–8배) |
| L | 반복 재생 켜기 / 끄기 |
| 창 닫기 | 종료 및 관찰 보고서 저장 |

원본 Parquet의 관절 이름과 frame_index/timestamp를 읽으며, 팔은 degree로
해석해 rad로 변환한다. 이 해석은 인코더 값과 설치된 LeRobot API에 근거한
가정으로, 실기 영점/방향 대응까지 검증된 것은 아니다. 그리퍼 0–100은 모델의
0–100도로 잠정 변환한다. 필요하면 `--arm-units radians`, `--gripper-open-deg`
옵션으로 해석을 명시한다. 데이터 값을 모델 한계에 맞춰 클리핑하지 않는다.
이 애니메이션은 앞서 만든 근사 초기 자세/보정 궤적을 사용하지 않는다.

`mj_kinematics`/`mj_comPos`/`mj_camlight`로 모델 표시만 갱신하고,
`mj_step`이나 모터 명령은 실행하지 않는다. 모델 한계 초과·메시 겹침이
나타날 수 있으며 화면에서 범위 초과를 표시한다. 물리 제어기는 계속 기존
가드를 사용한다. 이 시각화를 물리 재현이나 학습용 성공 시연으로 계산하지 않는다.
물체의 3D 움직임이 현실 데이터에 없으므로 가상 큐브·박스는 숨긴다.

창 없이 프레임 변환/표시 검사를 수행할 수 있다:

```bash
python scripts/replay_real_in_sim.py --episode 0 --check
```

에피소드 0의 372프레임 검사를 통과했다. 근거는
`artifacts/control/2026-11-04-real-animation-check.json`이다. 154프레임에서
현재 모델의 관절 한계를 초과하지만 원본 관측값을 보존해 표시한다.
실행 보고서는 기본적으로 `artifacts/control/real_animation_<timestamp>_epNNN.json`에 저장한다.

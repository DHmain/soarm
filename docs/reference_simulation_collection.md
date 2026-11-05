# 실제 데이터셋 형식의 MuJoCo 수집

기준: 프로젝트 루트의 `so101_task001_20261104_111247/`. 원본은 수정하지 않는다.
기준 데이터는 LeRobot v3.0, 30 FPS, 50 episodes/18,044 frames이며 두 RGB 영상은
`front`, `wrist`, 각각 640×480 AV1/yuv420p이다. 실제 과제 문구는 공이지만
시뮬레이션은 기존 큐브 과제를 유지하고 별도 데이터로 저장한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/robotics/soarm_mujoco
python scripts/collect_reference_sim.py --viewer --view front \
  --episodes 1 --max-attempts 1
```

창을 클릭하고 Space를 누르면 실제 물리 시뮬레이션과 기록을 시작한다. 창을 닫으면
현재 시도를 중단한다. 화면 없이 수집하려면 `--viewer --view front`를 생략한다.
`--root`, `--repo-id`, `--reference`, `--box-xy X Y`, `--start-pan-deg`,
`--jitter-mm`, `--seed`, `--start-pose real|zero`도 지정할 수 있다.
기본 cube=(0.22,0), box=(0.32,0)로 일렬 배치한다. 로봇은 현실 데이터 첫 프레임을
기준으로 모델 제약을 반영한 근사 자세에서 시작한다. 설정은
`context/simulation_start_pose.json`이며, 실제 영점/방향이 보정된 정확한 실기 대응은 아니다.
손목 카메라는 servo 5 아래 gripper body에 고정된다.
큐브 중심 높이는 0.0125m로, 25mm 큐브를 받침대 없이 바닥에 직접 놓는다.
박스는 이전 x=0.29m보다 3cm 멀어졌다. 박스 받침과 벽은 실제 위치에서
모델을 컴파일해 정적 충돌 경계와 렌더링 위치를 일치시킨다.
팔의 도달 범위를 고려해 박스 중심 대신 가까운 내부 영역(대략 x=0.30m)에
수직으로 놓는다. 성공 여부는 최종 큐브 전체의 내부 포함·안정화·파지 해제로 판단한다.

## 저장 구조

```text
data/episodes/so101_sim_<timestamp>/
├── collection_manifest.json
├── accepted/                    # 성공한 시도가 있을 때 생성
│   ├── meta/info.json, stats.json, tasks.parquet, episodes/...
│   ├── data/chunk-000/file-000.parquet
│   ├── videos/observation.images.front/chunk-000/file-000.mp4
│   ├── videos/observation.images.wrist/chunk-000/file-000.mp4
│   ├── simulation/episode_000000.npz
│   └── validation_report.json
└── rejected/                    # 실패한 시도가 있을 때 생성; 학습 성공 시연 아님
    └── 위와 같은 LeRobot 데이터 구조
```

데이터 특징의 이름·dtype·shape는 원본과 일치한다:

- `action`, `observation.state`: float32[6]. 이름은 원본의
  `shoulder_pan.pos`부터 `gripper.pos`까지 그대로 사용한다.
- `observation.images.front`, `observation.images.wrist`: RGB 480×640×3 video.
- `timestamp`, `frame_index`, `episode_index`, `index`, `task_index`: LeRobot 자동 생성.
- 인코더도 기준의 AV1/CRF/GOP/preset을 사용한다. chunk 파일 개수는 데이터량에 따라 달라진다.

데이터 형식 일치는 실물 관절값의 의미까지 일치한다는 뜻이 아니다. 관절 상태·Action은
**MuJoCo rad**이고 Action은 관측 직후부터 다음 제어 tick까지 유지하는 위치 목표다.
실물 데이터 단위·영점·방향·gripper 정규화 변환은 아직 검증되지 않았다.
`robot_type`도 실제 로봇으로 오인하지 않도록 `so101_simulation`으로 기록한다.
실물과 자동 병합하지 않는다. 원본 과제 문구도 복사하지 않고 cube 과제를 기록한다.

500 Hz physics에 대해 누적 30 Hz 기록 시계를 사용한다. 두 영상과 관절은 physics가
진행하지 않은 동일 시각에서 취득하며, 명령은 다음 tick까지 유지됐는지 확인한다.
실제 sim time, 두 카메라 시각, phase, 압축 전 평균 RGB와 원시 상태·Action은
`simulation/*.npz`에 별도 보관해 기준 feature schema에 임의 열을 추가하지 않는다.
원시 영상은 임시 PNG로 디스크에 보관한 뒤 인코딩하므로 전체 영상을 RAM에 쌓지 않는다.

완료 후 모든 영상 디코딩, 프레임 수·해상도·codec, 평균 RGB, 표 시각·ID,
원시 state/action과 Parquet 값 일치, LeRobot 재로딩을 검사한다.
`validation_report.json` 통과는 저장 형식/정합 검사이며 작업 성공 판정은 별도다.

이전 받침대/29cm 배치는 파지 실패와 전방 도달/자세 제약 문제가 있었다.
바닥/32cm 배치와 내부 가장자리 투입 경로는 X ±1mm 변화의 물리 시험 5/5를 통과했다.
넓은 범위의 일반화는 검증하지 않았다. 실패는 삭제하지 않고 `rejected/`에만 저장하고, 실패 원인과 trace를
`collection_manifest.json`에 남긴다. 성공 개수가 요청에 못 미치면 종료 코드는 1이다.
중단 전 2프레임 이상 기록된 실패 시도도 진단용 저장 대상이다.
이 실행은 YOLO/ACT 학습을 시작하거나 live vision gate를 통과시키지 않는다.
`training_contract.json`도 만들지 않는다. 실제 시뮬레이터 teacher 시연과 시험용
fixture/replay 데이터를 섞지 않는다. 기존 root 덮어쓰기·자동 resume는 지원하지 않는다.

## 강의 참고 및 50개 시범 수집

`docs/lectures`의 Day2 p.12/19/22/25/30을 참고해 두 카메라, 동일 카메라·조명,
30Hz, 작은 초기 위치 변화, 성공 선별, episode 단위 분리를 유지한다.
Day4 p.18/20의 기준에 따라 파지/이동/놓기 완결성, 영상–Action 정합,
불필요한 정지와 실패를 검수한다. 문서에 나온 실제 로봇 실행·삭제·업로드 명령은
이 작업에서 실행하지 않는다. 초기 reset은 기록 이전에 수행한다.

```bash
python scripts/collect_pilot_sim.py --episodes 50 --max-attempts 75 --workers 4 \
  --root data/episodes/so101_floor_pilot50_20261104
```

GPU 렌더링이 보이는 환경에서 독립된 시뮬레이터 프로세스 4개로 수집한다.
각 시도의 실제 물리·두 영상·상태·Action을 기록하고 재검사한다. 성공 개수만
50개가 될 때까지 수집하며, 실패는 시도별 폴더에 진단 자료로 보존한다.
시도마다 seed를 달리하고 cube X를 ±1mm 변화시킨다(Y=0 유지).
성공 50개는 공식 LeRobot `aggregate_datasets`로 `dataset/`에 합치고 최종 재검사한다.
`pilot_manifest.json`에 시도별 결과, 원본–최종 episode 대응, 소스 해시를 기록한다.
학습 및 실제 장치 구동은 수행하지 않는다.

### 2026-11-04 시범 수집 완료

- 결과: **50회 시도 / 성공 50개 / 실패 0개**.
- 최종 데이터: `data/episodes/so101_floor_pilot50_20261104/dataset/`.
- 두 카메라 각각 63,000프레임, 총 영상 100개/126,000프레임.
- `meta/info.json`의 episode 단위 분할: train 45개, val 5개.
- 원본과 동일한 feature schema·640×480·30 FPS·AV1 저장 및 전체 영상 디코딩,
  원시 시각/state/action 비교, LeRobot 재로딩 검사를 통과했다.
- 병합 전후 모든 영상 100개 해시가 일치하며, 첫/중간/마지막 episode의
  동작 단계별 인덱스 재로딩도 확인했다. 테스트 34개 통과.
- 전체 근거: `artifacts/control/2026-11-04-pilot50-complete.json`.
- 육안 검수: `artifacts/control/2026-11-04-pilot-first-review.png`,
  `artifacts/control/2026-11-04-pilot-last-review.png`.

42초의 보수적인 고정 동작/정착 시간을 유지한 시범 데이터다. 변화 범위는 cube X ±1mm,
box/yaw/cameras 고정으로 제한되며, 실제 로봇 단위 보정과 넓은 작업 범위의 성공은
검증하지 않았다. 파일 형식 일치와 실제 모터 좌표 일치를 혼동하지 않는다.

위 50개 데이터는 이전 zero-arm/open-gripper 초기 자세로 수집한 보존본이다.
현재 기본 `--start-pose real`은 현실 초기 자세의 근사값을 사용하고, 접근 전
2초의 `prepare` 구간을 추가하므로 새 에피소드는 44초가 된다. 기존 자세를
재사용하려면 개별/일괄 수집 명령에 `--start-pose zero`를 지정한다.
초기 자세와 한계 보정 상세는 [motion_generator.md](motion_generator.md)를 참고한다.

## Return to fixed start pose (2026-11-04)

Successful standalone teacher episodes now include a physically simulated return,
recorded on the same 30 Hz clock. After release/retreat/settling, the arm returns
via the empty pick clearance pose and (for real start mode) the unfolded pose,
then folds and restores all six initial joints. Each return waypoint takes 6 s;
real mode adds 24 s (nominal total 68 s), zero mode adds 12 s (54 s).
No 30-second deadline or new placement randomization is implemented.
Joint command paths, actual Jacobian/branch margins and contacts remain guarded.
Admission requires joint error <=0.02 rad and joint speed <=0.05 rad/s at each
return waypoint, plus the cube still inside the box and stable after return.
Release is checked before return because the real start pose closes the gripper.
Old datasets are preserved; these additions do not establish GUI or hardware success.

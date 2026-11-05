# SO101 MuJoCo movement episodes

For two-camera LeRobot v3 collection matching `so101_task001_20261104_111247`,
use [the reference-format collector](reference_simulation_collection.md):
`python scripts/collect_reference_sim.py --viewer --view front --episodes 1 --max-attempts 1`.
The original `generate_motion.py` below remains the motion-only NPZ tool.

The vision/ACT workflow is paused. This standalone generator uses an explicitly
privileged simulator teacher to move the cube into the box with physical contacts.
It reuses the guarded task state machine, downward tool orientation, vertical
descent/lift, collision rejection, Jacobian margins and IK branch checks.
No GPU inference, training, or hardware connection is performed.

From the project directory:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
python scripts/generate_motion.py --episodes 10 --max-attempts 30 \
  --seed 101 --root data/motion/so101_teacher_v1
```

The output directory must be new. Partial runs are preserved; automatic resume
and overwrite are not supported. Only physically successful attempts are exported
as `episode_000000.npz`, etc. `manifest.json` records initial offsets, failures,
success traces and guard metrics. Exit status is nonzero if the requested number
of successful episodes was not reached. Default cube jitter is zero for exact
alignment; use `--jitter-mm 1` for ±1 mm X variation along the row (Y stays zero).
Accepted jitter is limited to 0–2 mm and box
position/yaw are fixed. Larger workspace generalization is unverified.

The robot, cube and box are aligned along +X with Y=0: robot → cube → box.
The default starting pose is now a constrained approximation of the real
dataset's episode-0 first observation, configured in `context/simulation_start_pose.json`.
The raw recorded arm values are interpreted as degrees, following the installed
new-calibration kinematics API and observed encoder quantization. Physical
sign/zero correspondence has not been calibrated. Gripper 0–100 is provisionally
mapped to model 0–100 degrees (closed at zero).

The raw pose exceeds the elbow limit and has model self-collisions. The configured
pose preserves the original joint limits, raises the grasp centre above the table,
and leaves 4mm shoulder/lower-arm collision-hull clearance. Applied model angles
are approximately `[-5.80, -98.84, 88.62, 65.49, 6.20, 1.07]` degrees. In particular,
the elbow differs from the recorded 97.54 degrees; this is an approximation, not
a verified exact sim/real calibration. A guarded two-second elbow-unfolding
preparation precedes the ordinary approach to avoid shoulder/gripper collision.

Use `--start-pose zero` for the former zero-arm/open-gripper pose used by the
existing 50-episode dataset. Existing episodes are not rewritten. `--start-pan-deg`
is an optional pan-only override; it does not reset the remaining joints.
The cube now stands directly on the table at (0.22, 0.00, 0.0125) m, with one
cube per episode and no pick riser. The box centre defaults to (0.32, 0.00, 0.03) m,
3cm farther than the previous layout. Configure the layout without editing Python:

```bash
python scripts/generate_motion.py --viewer --episodes 1 --max-attempts 1 \
  --start-pose real --box-xy 0.32 0
```

`--box-xy` is an absolute world position in metres and moves the box support too.
Changed box positions require new rollout validation; the controller may reject
unreachable or unsafe layouts. `--start-pan-deg` accepts -30 to +30 degrees.
Starting poses are assigned only at reset, before episode recording begins.
The earlier riser/29cm layout encountered grasp loss and reach/orientation limits.
The floor/32cm layout completes the lift before transfer and releases near the
robot-facing box interior (about X=0.30m) rather than the unreachable centre.
Static support geometry is positioned before compilation so collision bounds
match the relocated box. Five small X-jitter physical trials succeeded; motion
guards remain unchanged. Failed layout experiments are retained in `data/motion/`.

To watch actual collection in the MuJoCo desktop viewer:

```bash
python scripts/generate_motion.py --viewer --episodes 1 --max-attempts 1
```

Click the simulator window and press **Space** to start. The simulation waits
without recording until then. The terminal reports the phase and sample count;
the window displays the same physics state being recorded, paced to at most
real-time speed. Computation can make it slower. Closing the window cancels an
unfinished episode and stops further attempts. Each attempt opens its own viewer.
Only completed successful episodes are saved. The viewer requires a desktop
display; headless collection remains available without `--viewer`.

## Front camera mount

2026-11-05 갱신: 사용자가 확인한 월드 위치 `(-0.04, +0.12, +0.55)`m를 적용했다.
시선의 XY 정사영은 +X에 평행하며, 아래 수직 기준 20도 기울기는 유지한다.
현재 시선 벡터는 약 `(0.342020, 0, -0.939693)`이다.
[좌표 검사·렌더링](../artifacts/control/2026-11-05-front-adjust/report.json)을 확인한다.
아래 21cm/54cm 배치는 이전 이력이며 저장 데이터는 변경하지 않았다.
새 배치의 인식·기록 호환성은 재검증이 필요하다.

The standalone generator places `front` at world `(0, +0.21, 0.54)` metres:
21 cm to the robot's left (+Y), 54 cm above the table. +X faces the cube.
The camera mounted underneath the upward-tilted 20-degree mount is interpreted
as pointing 20 degrees from downward vertical (70 degrees below horizontal).
This optical interpretation remains an assumption, rather than measured calibration.
Fore/aft offset is provisionally zero, lens/pole offsets are not measured, yaw
points toward the nominal cube/box midpoint, and the old 48-degree vertical FOV
is retained. No pole/housing collision geometry is added.

Watch collection through this camera:

```bash
python scripts/generate_motion.py --viewer --view front --episodes 1 --max-attempts 1
```

The free viewer remains the default. This camera override belongs only to the
standalone teacher; saved detector scenes and historical camera verification
are preserved. Geometry/visibility preview: `artifacts/control/2026-11-04-front-mount/`.

Each NPZ is readable with `numpy.load(path, allow_pickle=False)`:

| Field | Meaning |
|---|---|
| `timestamp`, `next_timestamp` | Actual simulated transition start/end, seconds |
| `state`, `next_state` | Six joint positions, radians, before/after action |
| `velocity` | Six joint velocities before action, radians/second |
| `action` | Six position targets held for this transition, radians |
| `phase` | Approach, align, descend, close, lift, transfer, lower, release, retreat, settle |
| `teacher_cube_position`, `teacher_box_position` | Explicit simulator truth, world metres |

Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll,
gripper. Physics runs at 500 Hz, commands at 30 Hz, with alternating 16/17-step
intervals. State is sampled before applying its action; the last transition ends
at the final simulated state. The generator validates finite values, transition
durations, physics warnings and exact NPZ reload equality before admission.

These are motion-only teacher episodes: no RGB/video, live detector measurements,
LeRobot conversion, or vision training contract. They remain separate from the
paused V05/V06 live-vision dataset. The geometry/contact parameters and camera
mount remain provisional for real hardware.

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

## 현재 follower 초기자세 저장본

2026-11-04 사용자가 초기자세로 확인한 live 관측 화면의 마지막 관절값을
`context/follower_initial_pose.json`에 원본 그대로 저장했다. 원본 각도(degree)는
`[-1.4945, -107.6044, 89.3626, 70.9451, 3.2088, 1.3727]`이다.
원본 gripper는 관측 시 사용한 0..100→0..100도 근사 변환 결과다.
저장 보정과 모터 readback이 달라 실제 관절 좌표 대응은 미검증이다.

원본 shoulder_lift는 모델 한계 약 -100도를 벗어나므로 물리 초기자세에는 그대로
적용하지 않는다. `context/simulation_start_pose.json`에는 별도의 근사값을 반영했다.
관절 한계, grasp 높이 25mm 이상, 비인접 로봇 hull 간격 4mm 이상을 제약으로 계산했다.
최대 차이는 약 7.6도이며 원본과 차이를 모두 기록했다. 기존 초기자세 파일은
`artifacts/control/2026-11-04-initial-pose-before-follower-capture.json`에 보존했다.
새 기본값의 guarded reset과 2초 물리 준비 동작, 테스트 56개가 통과했다.
새 기본값의 전체 작업·복귀·두 카메라 수집은 재검증 전이다.

```bash
# 순기구학 표시만 수행; 실제 로봇 연결/물리 적분 없음
python scripts/show_initial_pose.py
# Tab으로 원본과 물리용 근사값 비교
python scripts/show_initial_pose.py --check
```

실측 매핑 검증이나 실제 로봇 초기자세 이동 명령을 생성한 것은 아니다.

## 이후 수동 조정 자세 반영

최신 기본 초기자세는 `artifacts/control/virtual_pose_draft_20261104_171806_597328.json`의 가상 관절값이다. `context/simulation_start_pose.json`에 클리핑 없이 그대로 적용했고, 관절 한계·특이점·접촉·guarded reset·물리 준비 동작 검사가 통과했다. 테스트 62개가 통과했다. 앞 절의 실측 초기자세/근사값은 이전 이력이며 `artifacts/control/2026-11-04-start-pose-before-manual-adjustment.json`에 보존했다. 실제 팔 자세쌍은 이 가상 조정으로 측정된 것이 아니므로 새 타깃 기준 초기 정렬과 독립 자세 측정이 필요하다. 이전 화면 정렬 파일의 대상 자세와도 달라 재사용하지 않는다. 새 초기자세의 전체 작업·복귀·카메라 수집은 미검증이다.

# Pick & Place preflight

Scope: project simulation preparation only. No hardware IO, calibration change, training episodes, LeRobotDataset, or training runs.

## Commands

Use `/home/ssafy/miniforge3/envs/lerobot/bin/python` as `python` below.

```bash
python scripts/preflight_pick_place.py --repeats 3
python scripts/preview_scene.py
python scripts/preview_scene.py --gui
```

The first command checks exact reset, three deterministic physical rollouts, lift, release at the target, one-second settling, and vendor file hashes. It exits nonzero on failure. Reports overwrite `artifacts/preflight/pick-place.json`; these are validation summaries, not episode datasets. Preview produces two still images using EGL by default. GUI preview displays the initial scene and requires a working local display.

## Implementation

- `scenes/pick_place.xml`: unmodified upstream robot include; table z=0, 25mm cube, 30mm tall pick/place risers, noncolliding goal marker and 256×256 overview camera.
- `src/soarm/pick_place.py`: project-only flat rubber contact pads compiled with MjSpec; gripper force capped at ±0.5 Nm in this simulation. No weld, attachment, cube teleport, or kinematic cube motion during control.
- Five-arm-joint bounded least-squares IK controls position and downward approach with a wrist-roll preference. The initial approach uses joint interpolation; subsequent motion uses Cartesian waypoints every 50ms with command rate limits. Physics runs at 500Hz. This is not yet the future 30Hz recording clock.
- State sequence: approach, descend, close, lift, transfer, lower, release, retreat. Simulator resets set the initial model state between validation runs.
- Goal: cube lifted above z=0.055m, released within 25mm XY of (0.22,0.09), within 8mm of support height z=0.0425m, and settled speed below 0.01 after an extra second. These thresholds validate this specific task geometry.

## Evidence and limits

Initial grasp attempts with the raw finger meshes pushed the cube or contacted the table. Project-only pads, risers, Cartesian approach and contact parameters were introduced to obtain a physical grasp. These are simulation assumptions, not measured hardware properties. Real calibration files are not applied to MuJoCo coordinates.

Only one fixed initial pose is validated. Repeated identical resets test determinism, not randomized task robustness or a statistical success rate. Interactive GUI observation remains pending because this session cannot open X11 display :0; EGL still images are available.

## Next boundary

Preparation stops before episode generation. Before larger collection: define observation/action schema, fixed recording timestamps separate from physics steps, video synchronization and dataset export; add randomized cube poses and failure handling and validate them. Do not start collection or learning automatically from preflight.

## Required motion rules (2026-11-03)

The gripper grasp center must first be above the cube, with at least 20mm clearance, within 4mm XY and with the jaw open. Then the controller descends at fixed commanded XY with downward approach orientation. Closing requires a completed descent, settled TCP within 2mm of the grasp point, object alignment, and downward orientation within 0.03 radians. Lift precedes lateral transfer. All vertical segments (descent/lift/lower/retreat) monitor actual XY drift and reject above 2mm. The calibrated project grasp-center site accounts for the 25mm offset between the upstream TCP and the approximate jaw center. Grasp height was raised from z=0.025m to 0.035m to avoid riser interference; clearance height remains 0.070m. These references are simulation geometry, not a measured real-world TCP calibration.

Singularity guards use MuJoCo `mj_jacSite` on the first five arm joints (exclude the gripper). A spatial 6×5 Jacobian has its angular rows scaled by 0.1m. Reject when minimum singular value <0.005 or condition number >100. A square 5×5 task Jacobian (xyz + radial-plane pitch + tool-axis roll) must retain its reset determinant sign, with absolute determinant >=1e-8. This complements the spatial metric with a task/branch guard. These are configured engineering margins in this model and scaling, not universal constants.

Before initial approach, sample the complete joint interpolation at <=0.005rad spacing. Subsequent IK commands reject >0.25rad discontinuity and sample connecting joint segments at <=0.005rad. Guard next rate-limited commands and measured states before/after every 2ms physics step. Violations raise `MotionRejected` and terminate the rollout rather than continuing or trying a different branch. This finite-sampling numerical guard is not a formal continuous-path proof or a physical robot safety controller. Invalid transitions are tested by `python -m unittest discover -s tests`.

Jacobian API reference: https://mujoco.readthedocs.io/en/3.8.0/APIreference/APIfunctions.html#mj-jacsite

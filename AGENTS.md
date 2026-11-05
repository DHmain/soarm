# Codex entry point

## Required shell initialization

For every new shell command session, run these commands before any project command:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
```

This is an explicit user requirement. Do not substitute merely invoking the environment's absolute Python path. Shell activation does not persist across separate exec calls; repeat it in each new shell. Reuse activation only within an already active persistent shell session.

Read `context/state.json` first, then only the evidence needed for the task.
For a fresh clone or machine/session recovery, read `RESUME.md` before running setup, regeneration, or collection. Restore ignored weights/data separately and revalidate current artifacts.
For vision/training work, read `context/training_plan.json` and `docs/vision_training_workflow.md` next. Update phase IDs V01–V10 with evidence; document creation is not implementation completion.
Read `context/migration.json` to translate old paths in historical documents.

- Never modify or relocate `SO-ARM100/`, including its Git metadata. Keep custom scenes outside it.
- Current state is `context/state.json`; `docs/SO101_MuJoCo_실습_진행요약.md` is historical evidence, not current execution instructions.
- Use the existing Python executable recorded in state. Run `python scripts/inspect_robot.py` for headless inspection; `python scripts/control_robot.py` requires a GUI.
- Preserve the distinction between reported completion, observed verification, implemented but unverified work, and plans. Code existence is not proof of successful control.
- After meaningful work, update state with status, evidence paths, verification results, unresolved issues, and concrete next actions. Store execution outputs under `artifacts/` with date and command context. Never mark GUI or robot behavior verified from syntax checks.
- Keep state concise and valid JSON. Use repository-relative artifact paths and stable milestone IDs. Preserve historical evidence rather than overwriting it.
- New reusable code belongs in `src/`, custom MJCF in `scenes/`, generated episodes in `data/`; create these when implementation begins.
- Motion requirements: align the gripper grasp center above the object with clearance, then descend vertically at fixed XY and downward tool orientation; grip only after descent and settling. Lift vertically before lateral transfer.
- Never traverse a kinematic singularity or change IK branch. Use the guarded task controller, validate Jacobian margin and intervening command paths, and stop/reject on violation. Keep guard evidence and thresholds in state. Historical `control_robot.py` is a basic joint smoke test, not a validated task motion policy.

- Latest task: cube into box. `front` estimates both cube and box poses; box pose is not externally supplied at student runtime. `wrist` refines grasp alignment. Camera is rigidly attached to `gripper` under servo 5 `wrist_roll`, not servo 6. See workflow for unresolved coordinate assumptions.
- Keep synthetic detector labels/teacher ground truth separate from student runtime perception. Real DAY2 ball demonstrations and their episode count are not verified simulation training evidence.

- Training implementations live in `src/soarm/training/`; `scripts/` holds shell launchers/environment setup and backwards-compatible Python wrappers. Read `docs/training_commands.md` for exact runnable commands and prerequisite gates. Do not duplicate training implementations in scripts.
- ACT CLI is implemented but not trained/validated end-to-end. Vision-driven 3D estimation and action episode recording must be completed before running it; never use the YOLO image dataset as an ACT dataset.

- V04 geometry lives in `src/soarm/perception/`; read `docs/position_estimation.md`. Static validation uses exact-image cached official GPU detections and simulated RGB-D, with explicit red/blue color and known geometry priors. Never call this fresh live CUDA inference or closed-loop grasp success. Geometry estimator receives frames/detections only; simulator object truth and segmentation remain evaluator/label-only.

- V05/V06 entry point: `scripts/collect_simulation.sh`; implementation and gates are described in `docs/simulation_collection.md`. GPU live-position and live-physics proofs are mandatory before data admission. Mechanical fixtures and temporary recording tests are never trainable demonstrations.
- VisionExpert controls `grasp_center` position with `gripperframe` orientation; preserve existing rendered site orientation to keep saved RGB datasets reproducible. Controller targets use image measurements; simulator truth is success-evaluator/trace only.

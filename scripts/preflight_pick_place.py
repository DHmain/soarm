"""Validate resets and contact-based pick/place without collecting training episodes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from soarm.pick_place import Task, ROOT
import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    task = Task()
    initial = task.data.qpos.copy()
    results = []
    for _ in range(args.repeats):
        task.reset()
        assert np.array_equal(task.data.qpos, initial)
        result = task.run()
        # A released cube must remain at the target after an additional second.
        for _ in range(500):
            mujoco.mj_step(task.model, task.data)
        p = task.data.body('cube').xpos
        result['settled_cube'] = p.tolist()
        result['settled_speed'] = float(np.linalg.norm(task.data.qvel[6:]))
        result['success'] &= bool(np.linalg.norm(p[:2]-[0.22,0.09]) < 0.025 and abs(p[2]-0.0425)<0.008 and result['settled_speed'] < 0.01)
        result['reset_exact'] = True
        results.append(result)
    vendor = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (ROOT/'SO-ARM100').rglob('*') if p.is_file()}
    baseline = json.loads((ROOT/'artifacts/preflight/vendor-before.json').read_text())
    report = {'schema_version':1, 'command':'python scripts/preflight_pick_place.py --repeats '+str(args.repeats),
              'purpose':'Validation rollouts only; no observation/action/video dataset saved',
              'successes':sum(r['success'] for r in results), 'trials':len(results),
              'vendor_unchanged':vendor==baseline, 'results':results,
              'limitations':['Fixed initial cube pose only; no randomization robustness claim',
                            'Project-only rubber contact pads and reduced gripper force; real hardware unverified',
                            'Interactive X11 viewer unavailable; offscreen render checked separately']}
    out=ROOT/'artifacts/preflight';out.mkdir(parents=True,exist_ok=True)
    (out/'pick-place.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Success: {report['successes']}/{report['trials']}; vendor unchanged: {report['vendor_unchanged']}")
    if report['successes'] != report['trials'] or not report['vendor_unchanged']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()

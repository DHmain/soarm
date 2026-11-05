"""Offline inverse/guard diagnostics only. Never imports or commands hardware."""
import argparse
import json
from pathlib import Path

import numpy as np
import mujoco

from .fit_display_mapping import DisplayCandidate
from .replay_hardware import ModelGuard
from ..recording.initial_pose import JOINT_NAMES
from ..recording.generate_motion import SimulatorTeacher


def diagnostic_guard(mount_height_m=0., bare_fingers=False, fixture_xy_m=None):
    """Local model hypothesis only; no upstream or hardware guard edits."""
    if not np.isfinite(mount_height_m) or not 0 <= mount_height_m <= .1:
        raise ValueError('Invalid mounting height')
    if fixture_xy_m is not None:
        size=np.asarray(fixture_xy_m,float)
        if size.shape!=(2,) or not np.isfinite(size).all() or np.any(size<=0) or mount_height_m<=0:
            raise ValueError('Fixture requires positive XY dimensions and thickness')
    class DiagnosticTeacher(SimulatorTeacher):
        def configure_scene_spec(self, spec):
            super().configure_scene_spec(spec)
            # Compile static collision BVH at corrected positions, not just rendering.
            for name in ['table','pick_riser','place_riser']:
                spec.geom(name).pos[2] -= mount_height_m
            spec.body('box').pos[2] -= mount_height_m
            if bare_fingers:
                for name in ['fixed_pad','moving_pad']:
                    spec.geom(name).contype=0;spec.geom(name).conaffinity=0;spec.geom(name).rgba[3]=0
            if fixture_xy_m is not None:
                spec.worldbody.add_geom(name='real_mount_fixture',type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0,0,-mount_height_m/2],size=[size[0]/2,size[1]/2,mount_height_m/2],
                    rgba=[.3,.3,.3,1])
    guard=ModelGuard()
    guard.task=DiagnosticTeacher(start_pose='zero')
    guard.task.model.geom('cube').contype[:]=0
    guard.task.model.geom('cube').conaffinity[:]=0
    guard.task.branch_sign=None
    return guard


def inverse_for_audit(candidate, simulated):
    q = np.asarray(simulated, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected finite simulated pose')
    real = (np.rad2deg(q) - candidate.offset) / candidate.scale
    if candidate.range_warning(real):
        raise ValueError(candidate.range_warning(real))
    return real


def audit(data, pairs, mount_height_m=0., bare_fingers=False, fixture_xy_m=None):
    candidate = DisplayCandidate(data)
    make_guard=lambda: diagnostic_guard(mount_height_m,bare_fingers,fixture_xy_m)
    bounds_guard = make_guard()
    bounds = np.array([bounds_guard.task.model.joint(n).range for n in JOINT_NAMES])
    results = []
    for index, row in enumerate(pairs['paired_joint_samples']):
        q = np.array(row['sim_rad'], float)
        record = {'sample':index+1, 'selected_joint':row['selected_joint_name']}
        try:
            real = inverse_for_audit(candidate, q)
            record['roundtrip_error_rad'] = float(np.max(np.abs(candidate.convert(real)-q)))
            record['inverse_within_observed_ranges'] = True
        except ValueError as exc:
            record.update(inverse_within_observed_ranges=False, inverse_error=str(exc))
        # Independent captured postures do not define a safe transition between them.
        try:
            guard = make_guard()
            guard.check(q, 'offline_pose')
            record['static_model_guard'] = 'passed'
        except Exception as exc:
            record.update(static_model_guard='rejected', guard_error=f'{type(exc).__name__}: {exc}')
        paths = []
        if record['static_model_guard'] == 'passed':
            for sign in [-1, 1]:
                target = q.copy()
                target[row['selected_joint_index']-1] += sign*np.deg2rad(.5)
                try:
                    inverse_for_audit(candidate, target)
                    if np.any(target<bounds[:,0]) or np.any(target>bounds[:,1]):
                        raise ValueError('Target outside model limits')
                    guard = make_guard()
                    guard.check(q, 'offline_pose')
                    # Include actual intermediate states in collision/Jacobian checks.
                    for t in np.linspace(0,1,11)[1:]:
                        guard.check(q+t*(target-q), 'offline_pose')
                    paths.append({'delta_deg':sign*.5, 'result':'passed_offline_only'})
                except Exception as exc:
                    paths.append({'delta_deg':sign*.5, 'result':'rejected', 'error':str(exc)})
        record['hypothetical_small_paths'] = paths
        results.append(record)
    return {'scope':'offline_inverse_and_model_guard_diagnostics', 'hardware_commands_sent':0,
            'scene_hypothesis':{'mount_height_m':mount_height_m,'bare_fingers':bare_fingers,
                                'frame':'robot_base','tabletop_z_m':-mount_height_m,
                                'fixture_footprint_modeled':fixture_xy_m is not None,
                                'fixture_xy_m':fixture_xy_m,
                                'fixture_center_xy_m':[0,0] if fixture_xy_m is not None else None,
                                'static_collision_geometry':'configured before model compilation',
                                'teacher_box_and_risers':'retained provisional; lowered with table'},
            'verified_for_hardware':False, 'samples':results,
            'summary':{'samples':len(results),
                       'inverse_in_range':sum(r['inverse_within_observed_ranges'] for r in results),
                       'static_guard_passed':sum(r['static_model_guard']=='passed' for r in results),
                       'small_paths_passed':sum(p['result']=='passed_offline_only' for r in results for p in r['hypothetical_small_paths'])},
            'limitations':['Captured poses are not the current real pose',
                           'No physical scene registration or independent angle validation',
                           'No transitions between separate captures are approved',
                           'Offline paths are hypothetical; no motion or physics rollout executed']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mount-height-m',type=float,default=0.)
    parser.add_argument('--bare-fingers',action='store_true')
    parser.add_argument('--fixture-xy-m',type=float,nargs=2)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a new output path')
    data=json.loads(args.candidate.read_text());pairs=json.loads(args.pairs.read_text())
    result=audit(data,pairs,args.mount_height_m,args.bare_fingers,args.fixture_xy_m)
    result.update(candidate=str(args.candidate),pairs=str(args.pairs))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2))


if __name__=='__main__':main()

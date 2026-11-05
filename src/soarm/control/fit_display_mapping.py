"""Fit offline display-only affine maps from joint-labeled visual pose pairs.

No hardware driver is imported. Output is deliberately incompatible with the
verified hardware JointMapping format. Training residuals are not validation.
"""
import argparse
import hashlib
import json
import copy
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


def replace_gripper_endpoints(candidate, endpoints):
    """Two-point display fit only; intermediate aperture accuracy is unknown."""
    DisplayCandidate(candidate)
    meta=endpoints['metadata']
    if meta.get('finger_visualization') != 'bare_fingers_added_pads_hidden':
        raise ValueError('Bare-finger endpoint measurements required')
    if (meta['cached_calibration_sha256'] != candidate['calibration_sha256']
            or meta['motor_readback_sha256'] != candidate['motor_readback_sha256']):
        raise ValueError('Endpoint calibration differs from arm candidate')
    rows=endpoints['paired_joint_samples']
    if len(rows)!=2 or any(r.get('selected_joint_name')!='gripper' or r.get('selected_joint_index')!=6
                          or 'gripper' not in r.get('edited_joint_names',[]) for r in rows):
        raise ValueError('Need exactly two labeled gripper endpoints')
    real=np.array([r['real_pos'][5] for r in rows],float)
    sim=np.rad2deg([r['sim_rad'][5] for r in rows])
    if (not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real)<5
            or np.ptp(sim)<5):
        raise ValueError('Invalid endpoint span')
    scale=(sim[1]-sim[0])/(real[1]-real[0]);offset=sim[0]-scale*real[0]
    result=copy.deepcopy(candidate)
    result['joints'][5]={'joint':'gripper','count':2,'real_unit':'gripper_0_100',
        'sim_deg_per_real_unit':float(scale),'offset_sim_deg':float(offset),
        'observed_real_range':[float(real.min()),float(real.max())],
        'fit_method':'two_bare_finger_endpoints','endpoint_sim_deg':sim.tolist(),
        'endpoint_real':real.tolist(),'independent_validation':False,
        'note':'Zero endpoint residual by construction; not intermediate gap accuracy'}
    result['limitations'].append('Gripper uses two bare-finger endpoints; independent middle-gap validation pending')
    DisplayCandidate(result)
    return result


class DisplayCandidate:
    """Read-only conversion; intentionally has no hardware-command inverse."""
    def __init__(self, data):
        self.data = data
        if data.get('scope') != 'display_only_affine_candidate' or data.get('verified') is not False:
            raise ValueError('Expected unverified display-only candidate')
        rows = data['joints']
        if [r['joint'] for r in rows] != JOINT_NAMES:
            raise ValueError('Candidate joint order mismatch')
        self.scale = np.array([r['sim_deg_per_real_unit'] for r in rows])
        self.offset = np.array([r['offset_sim_deg'] for r in rows])
        self.ranges = np.array([r['observed_real_range'] for r in rows])
        if (self.ranges.shape != (6,2) or not np.isfinite(self.ranges).all()
                or not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all()
                or np.any(abs(self.scale)<.01) or np.any(self.ranges[:,0]>=self.ranges[:,1])):
            raise ValueError('Invalid candidate coefficients or ranges')

    def check_context(self, calibration_file, motor_digest):
        if hashlib.sha256(Path(calibration_file).read_bytes()).hexdigest() != self.data['calibration_sha256']:
            raise ValueError('Candidate cached calibration mismatch')
        if motor_digest != self.data['motor_readback_sha256']:
            raise ValueError('Candidate motor calibration mismatch')

    def convert(self, real):
        real=np.asarray(real,float)
        if real.shape != (6,) or not np.isfinite(real).all():
            raise ValueError('Invalid display feedback')
        return np.deg2rad(self.scale*real+self.offset)

    def range_warning(self, real):
        real=np.asarray(real,float)
        bad=np.flatnonzero((real<self.ranges[:,0]) | (real>self.ranges[:,1]))
        return 'OUTSIDE CAPTURE RANGE: '+', '.join(JOINT_NAMES[i] for i in bad) if len(bad) else ''


def fit(document):
    samples = document['paired_joint_samples']
    result = []
    for index, name in enumerate(JOINT_NAMES):
        rows = [s for s in samples if s.get('selected_joint_name') == name]
        if len(rows) < 3:
            raise ValueError(f'{name}: at least three labeled samples required')
        if any(s.get('selected_joint_index') != index+1 or name not in s.get('edited_joint_names', []) for s in rows):
            raise ValueError(f'{name}: inconsistent joint metadata')
        real = np.array([s['real_pos'][index] for s in rows], float)
        sim = np.rad2deg([s['sim_rad'][index] for s in rows])
        if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5:
            raise ValueError(f'{name}: invalid or insufficient measurement span')
        scale, offset = np.linalg.lstsq(np.column_stack([real, np.ones(len(real))]), sim, rcond=None)[0]
        if abs(scale) < .01:
            raise ValueError(f'{name}: degenerate mapping')
        residual = sim - (scale*real+offset)
        loo = []
        for j in range(len(real)):
            keep = np.arange(len(real)) != j
            if np.ptp(real[keep]) < 5:
                raise ValueError(f'{name}: insufficient leave-one-out span')
            coef = np.linalg.lstsq(np.column_stack([real[keep], np.ones(sum(keep))]), sim[keep], rcond=None)[0]
            loo.append(float(sim[j] - np.dot([real[j], 1], coef)))
        result.append({'joint':name, 'count':len(rows), 'real_unit':'gripper_0_100' if index==5 else 'deg',
                       'sim_deg_per_real_unit':float(scale), 'offset_sim_deg':float(offset),
                       'observed_real_range':[float(real.min()), float(real.max())],
                       'max_training_residual_deg':float(np.max(np.abs(residual))),
                       'leave_one_out_residual_deg':loo,
                       'max_leave_one_out_residual_deg':max(abs(v) for v in loo)})
    return {'schema_version':1, 'scope':'display_only_affine_candidate', 'verified':False,
            'formula':'sim_rad = radians(scale * real + offset_sim_deg)',
            'joints':result, 'calibration_sha256':document['metadata']['cached_calibration_sha256'],
            'motor_readback_sha256':document['metadata']['motor_readback_sha256'],
            'limitations':['Visual alignment only; no independent physical angle reference',
                           'Leave-one-out reuses collected poses; independent validation still required',
                           'No robot commands; not an execution mapping; do not extrapolate observed ranges']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output exists; use a new path')
    raw = args.pairs.read_bytes()
    report = fit(json.loads(raw))
    report.update(source=str(args.pairs), source_sha256=hashlib.sha256(raw).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

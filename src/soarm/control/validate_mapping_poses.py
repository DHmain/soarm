"""Evaluate held-out visual poses without refitting or enabling hardware."""
import argparse
import json
from pathlib import Path
import numpy as np
from .replay_hardware import JointMapping
from ..recording.initial_pose import JOINT_NAMES


def evaluate(mapping_data, document):
    mapping=JointMapping(mapping_data);rows=document['paired_joint_samples']
    if len(rows)<3:raise ValueError('At least three independent poses required')
    metadata=document['metadata']
    if metadata.get('purpose')!='independent_validation' or metadata.get('cached_calibration_sha256')!=mapping_data['calibration_sha256']:
        raise ValueError('Independent purpose/calibration mismatch')
    if metadata.get('motor_readback_sha256')!=mapping_data['motor_readback_sha256']:
        raise ValueError('Motor calibration mismatch')
    ids=[r.get('sample_id') for r in rows]
    if not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids) or set(ids).intersection(mapping_data['fit_sample_ids']):
        raise ValueError('Validation IDs missing, duplicated or overlapping fitting IDs')
    for row in rows:
        if row.get('purpose')!='independent_validation' or row.get('visually_reviewed_joint_names')!=JOINT_NAMES:
            raise ValueError('All six joints must be explicitly reviewed for each pose')
    real=np.asarray([r['real_pos'] for r in rows],float)
    sim=np.asarray([r['sim_rad'] for r in rows],float)
    if real.shape!=(len(rows),6) or sim.shape!=real.shape or not np.isfinite(real).all() or not np.isfinite(sim).all():
        raise ValueError('Malformed pose vectors')
    # Unclipped algebraic prediction for diagnosis even if an execution gate rejects.
    predicted=np.empty_like(real)
    predicted[:,:5]=mapping.sign*mapping.scale*np.rad2deg(sim[:,:5])+mapping.offset
    predicted[:,5]=mapping.real_grip[0]+(sim[:,5]-mapping.sim_grip[0])/np.diff(mapping.sim_grip)[0]*np.diff(mapping.real_grip)[0]
    error=predicted-real;tolerance=np.array([1.]*5+[2.])
    span=np.ptp(real,axis=0);joint_results=[]
    for i,name in enumerate(JOINT_NAMES):
        outside=(real[:,i]<mapping.real_min[i]) | (real[:,i]>mapping.real_max[i])
        joint_results.append(dict(joint=name,max_abs_real_error=float(np.max(abs(error[:,i]))),
            tolerance_real_units=float(tolerance[i]),real_span=float(span[i]),
            span_sufficient=bool(span[i]>=5),outside_fit_range_samples=(np.flatnonzero(outside)+1).tolist(),
            residual_passed=bool(np.all(abs(error[:,i])<=tolerance[i]))))
    return dict(scope='held_out_visual_pose_validation_no_refit',poses=len(rows),joint_results=joint_results,
        signed_real_errors=error.tolist(),passed=all(j['residual_passed'] and j['span_sufficient'] and not j['outside_fit_range_samples'] for j in joint_results),
        verified_for_hardware=False,motor_commands_sent=0,
        limitations=['Operator visual references, not independent angle metrology','Physical scene registration is a separate gate','No candidate coefficients modified'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping',type=Path,required=True);parser.add_argument('--poses',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a new report path')
    result=evaluate(json.loads(args.mapping.read_text()),json.loads(args.poses.read_text()))
    result.update(mapping=str(args.mapping),poses_file=str(args.poses))
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

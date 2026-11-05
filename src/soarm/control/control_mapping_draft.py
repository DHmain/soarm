"""Convert a display candidate into an UNVERIFIED hardware mapping draft offline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .fit_display_mapping import DisplayCandidate
from .replay_hardware import JointMapping


def make_draft(candidate, robot_id, fit_ids):
    display=DisplayCandidate(candidate)
    if not robot_id or not fit_ids or len(set(fit_ids))!=len(fit_ids):
        raise ValueError('Robot identity and unique fitting sample IDs required')
    factors=1/display.scale[:5]
    real_grip=display.ranges[5].copy()
    sim_grip=np.deg2rad(display.scale[5]*real_grip+display.offset[5])
    order=np.argsort(sim_grip)
    data={'schema_version':2,'mapping_type':'affine_v1','robot_id':robot_id,'verified':False,
          'calibration_sha256':candidate['calibration_sha256'],
          'motor_readback_sha256':candidate['motor_readback_sha256'],
          'evidence_file':None,'fit_sample_ids':fit_ids,
          'arm_sign':np.sign(factors).tolist(),'arm_scale':np.abs(factors).tolist(),
          'arm_offset_deg':(-display.offset[:5]/display.scale[:5]).tolist(),
          'real_min':display.ranges[:,0].tolist(),'real_max':display.ranges[:,1].tolist(),
          'gripper_sim_closed_open_rad':sim_grip[order].tolist(),
          'gripper_real_closed_open':real_grip[order].tolist(),
          'note':'Offline draft only. Requires independent measured evidence and scene registration; never set verified from fitting residuals.'}
    JointMapping(data)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--robot-id',default='my_follower_arm')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Output exists; choose a new path')
    raw=args.candidate.read_bytes();candidate=json.loads(raw)
    sources=candidate.get('fit_source_files') or [candidate.get('source'),candidate.get('gripper_endpoint_source')]
    ids=[]
    for source in sources:
        if not source:raise ValueError('Candidate must identify fitting source files')
        blob=Path(source).read_bytes();prefix=hashlib.sha256(blob).hexdigest()
        rows=json.loads(blob)['paired_joint_samples']
        ids.extend(f'{prefix}:{i}' for i in range(len(rows)))
    result=make_draft(candidate,args.robot_id,ids)
    result.update(source_candidate=str(args.candidate),source_candidate_sha256=hashlib.sha256(raw).hexdigest())
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Unverified draft saved:',args.output)


if __name__=='__main__':main()

"""Offline refit of explicitly user-reviewed whole poses; never auto-verify."""
import copy
import numpy as np
from .fit_display_mapping import DisplayCandidate
from ..recording.initial_pose import JOINT_NAMES


def refit(candidate,document,source):
    DisplayCandidate(candidate)
    meta=document['metadata']
    if (meta['cached_calibration_sha256']!=candidate['calibration_sha256']
            or meta['motor_readback_sha256']!=candidate['motor_readback_sha256']):
        raise ValueError('Refit calibration mismatch')
    rows=document['paired_joint_samples']
    if len(rows)<5:raise ValueError('At least five whole-pose references required')
    if any(r.get('purpose')=='independent_validation' for r in rows):
        raise ValueError('Held-out validation must not be used for fitting')
    result=copy.deepcopy(candidate)
    for i,name in enumerate(JOINT_NAMES[:3]):
        real=np.array([r['real_pos'][i] for r in rows]);sim=np.rad2deg([r['sim_rad'][i] for r in rows])
        if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real)<5:
            raise ValueError('Invalid whole-pose fitting span')
        a,b=np.linalg.lstsq(np.column_stack([real,np.ones(len(real))]),sim,rcond=None)[0]
        result['joints'][i]={'joint':name,'count':len(rows),'real_unit':'deg',
            'sim_deg_per_real_unit':float(a),'offset_sim_deg':float(b),
            'observed_real_range':[float(real.min()),float(real.max())],
            'max_training_residual_deg':float(np.max(abs(sim-(a*real+b)))),
            'fit_method':'user_confirmed_whole_pose_123','source':source,
            'explicit_edit_count':sum(name in r['edited_joint_names'] for r in rows),
            'limitation':'Unedited coordinates retain previous display estimate; not independent metrology'}
    sources=[candidate.get('source'),candidate.get('gripper_endpoint_source'),source]
    result['fit_source_files']=list(dict.fromkeys(x for x in sources if x))
    result['whole_pose_refit_source']=source
    result['limitations'].append('Joints1-3 refitted on user-confirmed whole poses; fresh validation and floor reprojection required')
    DisplayCandidate(result)
    return result

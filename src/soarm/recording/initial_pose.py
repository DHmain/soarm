"""Explicit standalone starting-pose profiles, never hardware motor commands."""
import hashlib
import json

import numpy as np

from ..pick_place import ROOT

JOINT_NAMES = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']


def load_initial_pose(model, mode='real', pan_override_deg=None):
    if mode == 'real':
        path = ROOT/'context/simulation_start_pose.json'
        profile = json.loads(path.read_text())
        if profile['joint_names'] != JOINT_NAMES:
            raise ValueError('Initial-pose joint order mismatch')
        qpos = np.asarray(profile['qpos_rad'],dtype=float)
        metadata = {'mode':'real_reference_approximation','profile':str(path.relative_to(ROOT)),
                    'profile_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'source_dataset':profile['source_dataset'],'source_episode':profile['source_episode'],
                    'source_raw':profile['source_raw'],
                    'difference_deg':profile['difference_deg'],
                    'physical_calibration_verified':False}
        if 'source_reference' in profile:
            metadata['source_reference'] = profile['source_reference']
            metadata['source_kind'] = profile['source_kind']
    elif mode == 'zero':
        qpos = np.array([0.,0.,0.,0.,0.,.8])
        metadata = {'mode':'legacy_zero_arm_open_gripper'}
    else:
        raise ValueError(f'Unknown starting pose: {mode}')
    if pan_override_deg is not None:
        qpos[0] = np.deg2rad(pan_override_deg)
        metadata['pan_override_deg'] = pan_override_deg
    if qpos.shape != (6,) or not np.isfinite(qpos).all():
        raise ValueError('Initial pose must contain six finite radian positions')
    lo,hi = model.actuator_ctrlrange.T
    if np.any(qpos<lo) or np.any(qpos>hi):
        raise ValueError('Initial pose exceeds existing actuator limits; no silent clipping')
    metadata['qpos_rad'] = qpos.tolist()
    return qpos,metadata

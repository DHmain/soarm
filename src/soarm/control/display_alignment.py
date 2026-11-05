"""Single-pose display alignment, never a hardware command mapping."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DisplayAlignment:
    def __init__(self, data):
        self.data = data
        if (data.get('scope') != 'display_only_single_pose' or data.get('verified') is not False
                or data.get('joint_names') != JOINT_NAMES):
            raise ValueError('Expected unverified single-pose display alignment')
        self.real = np.asarray(data['real_anchor'], float)
        self.sim = np.asarray(data['sim_anchor_rad'], float)
        if (self.real.shape != (6,) or self.sim.shape != (6,)
                or not np.isfinite(self.real).all() or not np.isfinite(self.sim).all()):
            raise ValueError('Malformed alignment anchors')

    def convert(self, real):
        real = np.asarray(real, float)
        if real.shape != (6,) or not np.isfinite(real).all():
            raise ValueError('Expected finite six-joint feedback')
        # Unit scale and + signs are assumptions; one posture cannot identify them.
        return self.sim + np.deg2rad(real-self.real)

    def check_context(self, robot_id, calibration_file, motor_readback_sha256):
        d = self.data
        if d['robot_id'] != robot_id or d['cached_calibration_sha256'] != digest(calibration_file):
            raise ValueError('Display alignment robot ID/cached calibration changed; recapture')
        if d['motor_readback_sha256'] != motor_readback_sha256:
            raise ValueError('Motor calibration changed since alignment; recapture')


def calibration_digest(calibration):
    return hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest()


def capture_alignment(samples, profile_path, calibration_file, robot_id, port, motor_calibration):
    samples = np.asarray(samples,float)
    if samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 5 or not np.isfinite(samples).all():
        raise ValueError('Need at least five finite observed poses')
    if np.max(np.ptp(samples,axis=0)) > .5:
        raise ValueError('Follower moved during capture (>0.5 degrees / gripper units); hold initial pose and retry')
    profile_path = Path(profile_path)
    profile = json.loads(profile_path.read_text())
    if profile['joint_names'] != JOINT_NAMES:
        raise ValueError('Target simulation profile joint order mismatch')
    data = {'schema_version':1,'scope':'display_only_single_pose','verified':False,
        'source':'measured_hardware_single_initial_pose','captured_at':datetime.now().isoformat(),
        'robot_id':robot_id,'port':port,'joint_names':JOINT_NAMES,
        'real_anchor':samples[-1].tolist(),'sim_anchor_rad':profile['qpos_rad'],
        'target_profile':str(profile_path),'target_profile_sha256':digest(profile_path),
        'cached_calibration_sha256':digest(calibration_file),
        'motor_readback_sha256':calibration_digest(motor_calibration),
        'motor_calibration_readback':motor_calibration,'observed_samples':samples.tolist(),
        'assumptions':['All joint directions +1, not identified from one pose',
            'Arm degree -> model rad; gripper 1 normalized unit -> 1 model degree',
            'Offsets match this initial posture only; no full-range/physical calibration proof'],
        'hardware_commands_sent':0,'calibration_modified':False}
    alignment = DisplayAlignment(data)
    data['offset_deg'] = (np.rad2deg(alignment.sim)-alignment.real).tolist()
    data['initial_alignment_error_rad'] = float(np.max(np.abs(alignment.convert(samples[-1])-alignment.sim)))
    return alignment

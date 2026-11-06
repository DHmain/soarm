"""Operator-matched independent pose pairs. Read-only measurement, no motor control."""
from datetime import datetime
import json
import uuid
from pathlib import Path

import numpy as np

from ..recording.initial_pose import JOINT_NAMES


class PosePairs:
    def __init__(self, path, metadata, real_bounds=None):
        self.path = Path(path)
        if self.path.exists():
            raise ValueError(f'Pose-pair output exists; choose a new path: {path}')
        self.document = {'schema_version':2,'source':'operator_visual_pose_pairs',
            'verified':False,'scene_registration_verified':False,'metadata':metadata,
            'paired_joint_samples':[],'hardware_commands_sent':0}
        self.real_bounds = None if real_bounds is None else np.asarray(real_bounds, float)
        if self.real_bounds is not None and (self.real_bounds.shape != (6, 2) or not np.isfinite(self.real_bounds).all() or np.any(self.real_bounds[:, 0] > self.real_bounds[:, 1])):
            raise ValueError("Expected six finite ordered real calibration ranges")
        self.editing = False
        self.selected = 0
        self.status = 'C: freeze stationary real pose; 1..6: joint; F7/F8: virtual -/+0.5deg; ENTER: save; R: cancel'
        self._write()

    def _write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix+'.tmp')
        temp.write_text(json.dumps(self.document,indent=2)+'\n')
        temp.replace(self.path)

    def begin(self, history, simulated):
        values = np.asarray(history,float)
        if values.ndim != 2 or values.shape[1] != 6 or len(values)<5 or not np.isfinite(values).all():
            raise ValueError('Wait for at least five real feedback samples')
        if np.max(np.ptp(values,axis=0))>.5:
            raise ValueError('Real arm moving; hold a stationary pose before C')
        self.real = values[-1].copy()
        self.sim = np.asarray(simulated,float).copy()
        self.start_sim = self.sim.copy()
        self.edited_joints = set()
        self.reviewed_joints = set()
        self.edited = False
        self.editing = True
        self.status = ('Select 1..6, check/correct each then F9; ENTER after six reviews'
                       if self.document['metadata'].get('purpose')=='independent_validation'
                       else 'Adjust virtual arm to actual physical posture; ENTER saves visual confirmation')

    def handle(self, key, history, simulated, limits):
        if key == 67:  # C
            self.begin(history, simulated)
        elif key == 82:  # R
            self.editing = False
            self.status = 'Cancelled; live follower display resumed'
        elif 49 <= key <= 54:
            self.selected = key-49
        elif self.editing and key==298 and self.document['metadata'].get('purpose')=='independent_validation':  # F9
            self.reviewed_joints.add(self.selected)
            self.status=f'Visually reviewed {len(self.reviewed_joints)}/6 joints; ENTER after all six'
        elif self.editing and key in (296,297):  # GLFW F7 / F8; Q conflicts with viewer camera display.
            candidate = self.sim.copy()
            candidate[self.selected] += np.deg2rad(-.5 if key==296 else .5)
            if not np.isfinite(candidate).all():
                raise ValueError('Nonfinite virtual posture')
            i = self.selected
            lo, hi = limits[i]
            violation = lambda value: max(lo-value, value-hi, 0.)
            if violation(candidate[i]) > 0 and violation(candidate[i]) >= violation(self.sim[i]):
                raise ValueError(f'{JOINT_NAMES[i]} {np.rad2deg(candidate[i]):.2f} deg outside '
                                 f'[{np.rad2deg(lo):.2f}, {np.rad2deg(hi):.2f}]; reverse F7/F8')
            self.sim = candidate
            self.edited = True
            self.edited_joints.add(self.selected)
            self.reviewed_joints.discard(self.selected)
            self.status = self.limit_status(limits) or 'Virtual adjustment applied; ENTER saves visual confirmation'
        elif self.editing and key in (257,335):  # ENTER
            violation = self.limit_status(limits)
            if violation:
                raise ValueError(violation)
            real_violation = self.real_range_status(self.real)
            if real_violation:
                raise ValueError(real_violation)
            validation=self.document['metadata'].get('purpose')=='independent_validation'
            if validation and len(self.reviewed_joints)!=6:
                raise ValueError('Validation: select each joint 1..6 and press F9 after visual review (6 required)')
            if not self.edited and not validation:
                raise ValueError('Adjust virtual pose independently with F7/F8 before saving; automatic display is not measurement evidence')
            if self.selected not in self.edited_joints and not validation:
                raise ValueError('Selected measurement joint was not adjusted; select the intended joint and adjust it before saving')
            values = np.asarray(history,float)
            if len(values)<5 or np.max(np.abs(values-self.real))>.5:
                raise ValueError('Actual arm moved after freeze; capture again with C')
            self.document['paired_joint_samples'].append({'captured_at':datetime.now().isoformat(),
                'sample_id':str(uuid.uuid4()),
                'purpose':self.document['metadata'].get('purpose','fitting'),
                'real_pos':self.real.tolist(),'sim_rad':self.sim.tolist(),
                'selected_joint_index':self.selected+1,
                'selected_joint_name':JOINT_NAMES[self.selected],
                'edited_joint_names':[JOINT_NAMES[i] for i in sorted(self.edited_joints)],
                'visually_reviewed_joint_names':[JOINT_NAMES[i] for i in sorted(self.reviewed_joints)],
                'initial_sim_rad':self.start_sim.tolist(),
                'adjustment_rad':(self.sim-self.start_sim).tolist(),
                'reference_source':'operator_adjusted_virtual_pose_visually_confirmed',
                'measurement_precision_verified':False})
            self._write()
            self.editing = False
            self.status = f'Saved {len(self.document["paired_joint_samples"])} pose pairs; move to another pose, then C'

    def real_range_status(self, real):
        if self.real_bounds is None or self.document['metadata'].get('purpose') != 'independent_validation':
            return ''
        bad = np.flatnonzero((real < self.real_bounds[:, 0]) | (real > self.real_bounds[:, 1]))
        return ('Save blocked; outside REAL calibration range: ' + '; '.join(
            f'{JOINT_NAMES[i]} {real[i]:.2f} [{self.real_bounds[i,0]:.2f}, {self.real_bounds[i,1]:.2f}]'
            for i in bad)) if len(bad) else ''

    def panel(self, live_real=None):
        samples = self.document['paired_joint_samples']
        count = sum(p.get('selected_joint_name') == JOINT_NAMES[self.selected] for p in samples)
        lines = [f'Joint {self.selected+1}: {JOINT_NAMES[self.selected]} | joint pairs {count} | total {len(samples)}', self.status]
        if self.document['metadata'].get('purpose') != 'independent_validation':
            return '\n'.join(lines)
        current = self.real if self.editing else live_real
        if current is not None:
            current = np.asarray(current, float)
            lines.append('FROZEN real values' if self.editing else 'LIVE real values')
            if self.real_bounds is not None:
                for i, name in enumerate(JOINT_NAMES):
                    lo, hi = self.real_bounds[i]
                    excess = max(lo-current[i], current[i]-hi, 0.)
                    lines.append(f'{i+1} {name}: {current[i]:.2f} [{lo:.2f}, {hi:.2f}]' + (f' OUT by {excess:.2f}' if excess else ' OK'))
            violation = self.real_range_status(current)
            if violation:
                lines.append(violation)
        if samples:
            span = np.ptp(np.asarray([r['real_pos'] for r in samples]), axis=0)
            lines.append('SAVED span (need >=5 each; arm deg / gripper units):')
            lines.extend(f'{name}: {span[i]:.2f}' + (' NEED MORE' if span[i] < 5 else ' OK') for i, name in enumerate(JOINT_NAMES))
            ready = len(samples) >= 3 and bool(np.all(span >= 5))
            lines.append('Coverage ready; run offline validator' if ready else 'Coverage incomplete; vary deficient joints and save more poses')
        else:
            lines.append('Need >=3 poses and span >=5 for all six joints')
        return '\n'.join(lines)

    def limit_status(self, limits):
        bad = np.flatnonzero((self.sim < limits[:,0]) | (self.sim > limits[:,1]))
        if not len(bad):
            return ''
        details = '; '.join(f'{i+1}:{JOINT_NAMES[i]} {np.rad2deg(self.sim[i]):.2f} '
                            f'[{np.rad2deg(limits[i,0]):.2f},{np.rad2deg(limits[i,1]):.2f}] deg' for i in bad)
        return 'Save blocked; correct virtual joint limits: ' + details

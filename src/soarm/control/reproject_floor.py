"""Recompute archived contacts with a new display candidate; no hardware access."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .fit_display_mapping import DisplayCandidate
from .floor_clearance import fit_floor_plane, FloorClearance
from .floor_probe import lowest_bare_finger_point
from ..recording.generate_motion import SimulatorTeacher


def reproject(document, candidate_data, model, data):
    candidate = DisplayCandidate(candidate_data)
    for key in ('calibration_sha256', 'motor_readback_sha256'):
        if document['metadata'].get(key) != candidate_data.get(key):
            raise ValueError(f'Archived contact calibration mismatch: {key}')
    result = copy.deepcopy(document)
    for row in result['samples']:
        real = np.asarray(row['real_pos'], float)
        warning = candidate.range_warning(real)
        if warning:
            raise ValueError(warning)
        if row.get('diagnostic_warning'):
            raise ValueError('Archived contact has diagnostic warning')
        q = candidate.convert(real)
        row['archived_point_base_m'] = row['point_base_m']
        row['archived_sim_rad'] = row['sim_rad']
        row.update(lowest_bare_finger_point(model, data, q))
        row['sim_rad'] = q.tolist()
        row['diagnostic_warning'] = ''
    result['verified'] = False
    result['scope'] = 'archived_contacts_reprojected_not_new_physical_measurements'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contacts', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError('Choose a new output directory; original evidence is preserved')
    raw = args.candidate.read_bytes()
    document = json.loads(args.contacts.read_text())
    task = SimulatorTeacher(start_pose='zero')
    result = reproject(document, json.loads(raw), task.model, task.data)
    result['metadata']['candidate'] = str(args.candidate)
    plane = fit_floor_plane(result, padding_m=0.)
    plane.update(candidate=str(args.candidate), candidate_sha256=hashlib.sha256(raw).hexdigest(),
                 source_file=str(args.contacts), source_sha256=hashlib.sha256(args.contacts.read_bytes()).hexdigest(),
                 status='offline_reprojected_candidate_not_active_physical_verification_pending')
    FloorClearance(plane).check_candidate(args.candidate)
    points = np.asarray([r['point_base_m'] for r in result['samples']])
    loo = []
    for i in range(len(points)):
        subset = copy.deepcopy(result)
        subset['samples'].pop(i)
        try:
            fitted = fit_floor_plane(subset)
            loo.append({'held_out_contact': i+1, 'distance_m': float(points[i] @ np.asarray(fitted['normal']) + fitted['offset_m'])})
        except ValueError as exc:
            loo.append({'held_out_contact': i+1, 'error': str(exc)})
    report = {'scope': 'offline_geometry_only_no_hardware_no_scene_activation',
              'command': f'PYTHONPATH=src python -m soarm.control.reproject_floor --contacts {args.contacts} --candidate {args.candidate} --output-dir {args.output_dir}',
              'contacts': len(points), 'max_residual_m': plane['max_residual_m'],
              'tilt_deg': plane['tilt_deg'], 'padding_m': 0., 'candidate_binding_checked': True,
              'leave_one_out': loo, 'independent_physical_validation': False,
              'motor_commands_sent': 0, 'active_profiles_modified': False,
              'limitations': ['Reuses archived operator contacts; not new measurements',
                              'Leave-one-out reuses the same contact set, not independent physical verification',
                              'Lowest-Z modeled surface assumes horizontal contact; mesh and mapping bias remain']}
    args.output_dir.mkdir(parents=True)
    for name, content in [('contacts.json', result), ('plane.json', plane), ('report.json', report)]:
        (args.output_dir/name).write_text(json.dumps(content, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

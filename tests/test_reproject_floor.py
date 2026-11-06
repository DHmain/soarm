import copy
import unittest

from soarm.control.reproject_floor import reproject
from soarm.recording.generate_motion import SimulatorTeacher
from soarm.recording.initial_pose import JOINT_NAMES


class ReprojectFloorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = SimulatorTeacher(start_pose='zero')
        cls.contacts = {'metadata': {'calibration_sha256': 'cache', 'motor_readback_sha256': 'motor'},
                        'samples': [{'real_pos': [0.]*6, 'sim_rad': [1.]*6, 'point_base_m': [1.,2.,3.], 'diagnostic_warning': ''}]}
        cls.candidate = {'scope': 'display_only_affine_candidate', 'verified': False,
                         'calibration_sha256': 'cache', 'motor_readback_sha256': 'motor',
                         'joints': [{'joint': name, 'sim_deg_per_real_unit': 1., 'offset_sim_deg': 0.,
                                     'observed_real_range': [-100.,100.]} for name in JOINT_NAMES]}

    def test_reprojection_preserves_archived_evidence(self):
        before = copy.deepcopy(self.contacts)
        result = reproject(self.contacts, self.candidate, self.task.model, self.task.data)
        self.assertEqual(self.contacts, before)
        self.assertFalse(result['verified'])
        self.assertEqual(len(result['samples']), 1)
        self.assertNotEqual(result['samples'][0]['sim_rad'], before['samples'][0]['sim_rad'])
        self.assertEqual(result['samples'][0]['archived_point_base_m'], before['samples'][0]['point_base_m'])

    def test_calibration_mismatch_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        candidate['motor_readback_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'calibration mismatch'):
            reproject(self.contacts, candidate, self.task.model, self.task.data)

    def test_outside_range_contact_rejected(self):
        contacts = copy.deepcopy(self.contacts)
        contacts['samples'][0]['real_pos'][0] = 999.
        with self.assertRaisesRegex(ValueError, 'OUTSIDE CAPTURE RANGE'):
            reproject(contacts, self.candidate, self.task.model, self.task.data)

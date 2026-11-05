import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from soarm.control.display_alignment import capture_alignment, calibration_digest
from soarm.control.teleop_mujoco import preflight
from soarm.recording.initial_pose import JOINT_NAMES


class DisplayAlignmentTests(unittest.TestCase):
    def fixture(self, root):
        profile=Path(root)/'pose.json';calibration=Path(root)/'robot.json'
        q=np.array([-.1,-1.7,1.5,1.2,.05,.02])
        profile.write_text(json.dumps({'joint_names':JOINT_NAMES,'qpos_rad':q.tolist()}))
        calibration.write_text('{}')
        real=np.array([5,-105,90,70,3,1.])
        samples=np.tile(real,(10,1))
        return profile,calibration,q,real,samples

    def test_anchor_matches_target_and_following_motion_preserves_delta(self):
        with tempfile.TemporaryDirectory() as root:
            p,c,q,real,samples=self.fixture(root)
            a=capture_alignment(samples,p,c,'robot','port',{})
            np.testing.assert_array_equal(a.convert(real),q)
            np.testing.assert_allclose(a.convert(real+1),q+np.deg2rad(1))
            self.assertFalse(a.data['verified'])
            self.assertEqual(a.data['scope'],'display_only_single_pose')
            a.check_context('robot',c,calibration_digest({}))
            with self.assertRaises(ValueError):
                a.check_context('robot',c,calibration_digest({'changed':True}))

    def test_moving_arm_capture_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            p,c,q,real,samples=self.fixture(root)
            samples[-1,0]+=1
            with self.assertRaisesRegex(ValueError,'moved'):
                capture_alignment(samples,p,c,'robot','port',{})

    def test_initial_alignment_never_authorizes_hardware_control(self):
        for mode in ['align_initial','display_alignment']:
            args=SimpleNamespace(execute=True,mapping=None,**{mode:Path('unused')})
            with self.assertRaisesRegex(ValueError,'cannot be used'):
                preflight(args)

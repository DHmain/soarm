import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from soarm.control.pose_pairs import PosePairs
from soarm.control.teleop_mujoco import preflight


class PosePairTests(unittest.TestCase):
    def test_real_range_blocks_capture_even_with_valid_virtual_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            p = PosePairs(Path(temp)/'pairs.json', {'purpose':'independent_validation'},
                          real_bounds=np.tile([-10., 10.], (6, 1)))
            h = np.zeros((10, 6)); h[:, 1] = -11.
            q = np.zeros(6); bounds = np.tile([-2., 2.], (6, 1))
            p.handle(67, h, q, bounds)
            for key in range(49, 55):
                p.handle(key, h, q, bounds); p.handle(298, h, q, bounds)
            with self.assertRaisesRegex(ValueError, 'REAL calibration range.*shoulder_lift'):
                p.handle(257, h, q, bounds)
            self.assertEqual(json.loads(p.path.read_text())['paired_joint_samples'], [])
            self.assertIn('OUT by 1.00', p.panel(h[-1]))

    def test_saved_span_identifies_stationary_wrist_despite_three_poses(self):
        with tempfile.TemporaryDirectory() as temp:
            p = PosePairs(Path(temp)/'pairs.json', {'purpose':'independent_validation'},
                          real_bounds=np.tile([-100., 100.], (6, 1)))
            p.document['paired_joint_samples'] = [
                {'real_pos':[v, v, v, v, 3., v]} for v in (0., 10., 20.)]
            panel = p.panel(np.zeros(6))
            self.assertIn('wrist_roll: 0.00 NEED MORE', panel)
            self.assertIn('Coverage incomplete', panel)
            p.document['paired_joint_samples'][-1]['real_pos'][4] = 8.
            self.assertIn('Coverage ready; run offline validator', p.panel(np.zeros(6)))

    def test_validation_requires_all_reviews_and_records_unique_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{'purpose':'independent_validation'})
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds)
            with self.assertRaisesRegex(ValueError,'six|6 required'):p.handle(257,h,q,bounds)
            for key in range(49,55):p.handle(key,h,q,bounds);p.handle(298,h,q,bounds)
            p.handle(297,h,q,bounds)
            with self.assertRaises(ValueError):p.handle(257,h,q,bounds)
            p.handle(298,h,q,bounds);p.handle(257,h,q,bounds)
            row=p.document['paired_joint_samples'][0]
            self.assertEqual(row['purpose'],'independent_validation')
            self.assertEqual(len(row['visually_reviewed_joint_names']),6)
            self.assertTrue(row['sample_id'])
    def test_independent_edit_required_and_confirmed_pair_persists(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{})
            history=np.tile([0,0,0,0,0,50.],(10,1));q=np.zeros(6)
            bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,history,q,bounds)
            with self.assertRaisesRegex(ValueError,'independently'):
                p.handle(257,history,q,bounds)
            p.handle(297,history,q,bounds)
            p.handle(257,history,q,bounds)
            record=json.loads(p.path.read_text())
            self.assertEqual(len(record['paired_joint_samples']),1)
            self.assertAlmostEqual(record['paired_joint_samples'][0]['sim_rad'][0],np.deg2rad(.5))
            self.assertFalse(record['verified'])
            self.assertFalse(record['scene_registration_verified'])
            sample=record['paired_joint_samples'][0]
            self.assertEqual(sample['selected_joint_name'],'shoulder_pan')
            self.assertEqual(sample['selected_joint_index'],1)
            self.assertEqual(sample['edited_joint_names'],['shoulder_pan'])
            self.assertIn('joint pairs 1 | total 1',p.panel())
            self.assertAlmostEqual(sample['adjustment_rad'][0],np.deg2rad(.5))

    def test_actual_movement_after_capture_prevents_save(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{});h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds);p.handle(297,h,q,bounds);h[-1,0]=2
            with self.assertRaisesRegex(ValueError,'moved'):
                p.handle(257,h,q,bounds)
            self.assertEqual(p.document['paired_joint_samples'],[])

    def test_measurement_cannot_enable_motor_control(self):
        args=SimpleNamespace(pose_pairs=Path('unused'),execute=True,follower_only=True,display_alignment=Path('a'))
        with self.assertRaisesRegex(ValueError,'pose-pairs'):
            preflight(args)

    def test_camera_shortcut_does_not_edit_and_f7_decreases(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{})
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds)
            p.handle(81,h,q,bounds)
            p.handle(69,h,q,bounds)
            np.testing.assert_array_equal(p.sim,q)
            self.assertFalse(p.edited)
            p.handle(296,h,q,bounds)
            self.assertAlmostEqual(p.sim[0],np.deg2rad(-.5))

    def test_other_joint_outside_allows_edit_but_blocks_save_until_repaired(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{})
            h=np.zeros((10,6));q=np.zeros(6);q[1]=np.deg2rad(-101.)
            bounds=np.tile(np.deg2rad([-100.,100.]),(6,1))
            p.handle(67,h,q,bounds);p.handle(51,h,q,bounds)
            p.handle(297,h,q,bounds)
            with self.assertRaisesRegex(ValueError,'shoulder_lift'):
                p.handle(257,h,q,bounds)
            p.handle(50,h,q,bounds)
            with self.assertRaisesRegex(ValueError,'reverse'):
                p.handle(296,h,q,bounds)
            for _ in range(3):p.handle(297,h,q,bounds)
            p.handle(257,h,q,bounds)
            self.assertEqual(len(p.document['paired_joint_samples']),1)

    def test_unedited_selected_joint_cannot_mislabel_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            p=PosePairs(Path(temp)/'pairs.json',{})
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds);p.handle(297,h,q,bounds)
            p.handle(50,h,q,bounds)
            with self.assertRaisesRegex(ValueError,'not adjusted'):
                p.handle(257,h,q,bounds)
            p.handle(297,h,q,bounds);p.handle(257,h,q,bounds)
            sample=p.document['paired_joint_samples'][0]
            self.assertEqual(sample['selected_joint_name'],'shoulder_lift')
            self.assertEqual(sample['edited_joint_names'],['shoulder_pan','shoulder_lift'])

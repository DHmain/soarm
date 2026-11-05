import unittest
import numpy as np
from soarm.control.fit_display_mapping import fit, DisplayCandidate
from soarm.recording.initial_pose import JOINT_NAMES


class FitDisplayMappingTests(unittest.TestCase):
    def document(self):
        rows=[]
        for i,name in enumerate(JOINT_NAMES):
            for x in [-20.,0.,30.]:
                r=np.zeros(6);q=np.zeros(6);r[i]=x;q[i]=np.deg2rad(-1.2*x+3)
                rows.append(dict(selected_joint_name=name,selected_joint_index=i+1,
                                 edited_joint_names=[name],real_pos=r.tolist(),sim_rad=q.tolist()))
        return dict(paired_joint_samples=rows,metadata=dict(cached_calibration_sha256='test',motor_readback_sha256='test'))

    def test_recovers_scale_offset_and_no_execution_verification(self):
        r=fit(self.document());self.assertFalse(r['verified'])
        for joint in r['joints']:
            self.assertAlmostEqual(joint['sim_deg_per_real_unit'],-1.2)
            self.assertAlmostEqual(joint['offset_sim_deg'],3)
            self.assertLess(joint['max_leave_one_out_residual_deg'],1e-10)

    def test_missing_samples_and_bad_identity_rejected(self):
        d=self.document();d['paired_joint_samples'].pop()
        with self.assertRaises(ValueError):fit(d)
        d=self.document();d['paired_joint_samples'][0]['selected_joint_index']=2
        with self.assertRaises(ValueError):fit(d)

    def test_nonfinite_or_small_span_rejected(self):
        for value in [float('nan'),0.]:
            d=self.document()
            for r in d['paired_joint_samples'][:3]:r['real_pos'][0]=value
            with self.assertRaises(ValueError):fit(d)

    def test_display_conversion_and_range_warning(self):
        candidate=DisplayCandidate(fit(self.document()))
        np.testing.assert_allclose(candidate.convert(np.zeros(6)),np.deg2rad(np.full(6,3.)))
        self.assertEqual(candidate.range_warning(np.zeros(6)),'')
        self.assertIn('shoulder_pan',candidate.range_warning(np.full(6,50.)))
        with self.assertRaises(ValueError):candidate.convert([np.nan]*6)

    def test_display_context_hash_required(self):
        import tempfile
        from pathlib import Path
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cal.json';p.write_text('{}')
            data=fit(self.document());data['calibration_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            c=DisplayCandidate(data);c.check_context(p,'test')
            with self.assertRaises(ValueError):c.check_context(p,'changed')
            p.write_text('changed')
            with self.assertRaises(ValueError):c.check_context(p,'test')

    def test_display_candidate_cannot_enable_control(self):
        from types import SimpleNamespace
        from soarm.control.teleop_mujoco import preflight
        from pathlib import Path
        args=SimpleNamespace(display_candidate=Path('unused'),follower_only=True,execute=True,mapping=None)
        with self.assertRaisesRegex(ValueError,'follower-only observation'):preflight(args)

    def test_offline_inverse_roundtrip_and_no_extrapolation(self):
        from soarm.control.audit_display_mapping import inverse_for_audit
        candidate=DisplayCandidate(fit(self.document()))
        real=np.full(6,10.)
        np.testing.assert_allclose(inverse_for_audit(candidate,candidate.convert(real)),real)
        with self.assertRaisesRegex(ValueError,'OUTSIDE CAPTURE RANGE'):
            inverse_for_audit(candidate,candidate.convert(np.full(6,50.)))

    def test_bare_endpoint_replacement_preserves_arms(self):
        from soarm.control.fit_display_mapping import replace_gripper_endpoints
        d=self.document();c=fit(d)
        e={'metadata':dict(d['metadata'],finger_visualization='bare_fingers_added_pads_hidden'),
           'paired_joint_samples':d['paired_joint_samples'][-3:-1]}
        out=replace_gripper_endpoints(c,e)
        self.assertEqual(out['joints'][:5],c['joints'][:5])
        self.assertEqual(c['joints'][5]['count'],3)
        for row in e['paired_joint_samples']:
            self.assertAlmostEqual(DisplayCandidate(out).convert(row['real_pos'])[5],row['sim_rad'][5])
        e['metadata']['finger_visualization']='teacher_added_pads'
        with self.assertRaises(ValueError):replace_gripper_endpoints(c,e)

    def test_mount_diagnostic_is_local_and_preserves_joint_limits(self):
        from soarm.control.audit_display_mapping import diagnostic_guard
        original=diagnostic_guard();shifted=diagnostic_guard(.01,True)
        a=original.task.model;b=shifted.task.model
        self.assertAlmostEqual(b.geom('table').pos[2],a.geom('table').pos[2]-.01)
        self.assertAlmostEqual(b.body('box').pos[2],a.body('box').pos[2]-.01)
        np.testing.assert_array_equal(a.jnt_range,b.jnt_range)
        self.assertEqual(int(b.geom('fixed_pad').contype[0]),0)
        self.assertGreater(int(a.geom('fixed_pad').contype[0]),0)
        with self.assertRaises(ValueError):diagnostic_guard(-.01)

    def test_fixture_compiled_at_base_center(self):
        from soarm.control.audit_display_mapping import diagnostic_guard
        guard=diagnostic_guard(.01,True,[.1,.1])
        geom=guard.task.model.geom('real_mount_fixture')
        np.testing.assert_allclose(geom.size,[.05,.05,.005])
        np.testing.assert_allclose(geom.pos,[0,0,-.005])
        self.assertGreater(int(geom.contype[0]),0)

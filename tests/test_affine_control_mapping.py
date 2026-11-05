"""Synthetic offline fixtures only; no hardware connection or calibration claims."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from soarm.control.replay_hardware import JointMapping
from soarm.control.fit_display_mapping import DisplayCandidate
from soarm.control.control_mapping_draft import make_draft
from soarm.pick_place import MotionRejected


class AffineControlTests(unittest.TestCase):
    def test_whole_pose_refit_preserves_other_joints_and_rejects_heldout(self):
        from soarm.control.refit_whole_pose import refit
        from soarm.recording.initial_pose import JOINT_NAMES
        c=dict(scope='display_only_affine_candidate',verified=False,calibration_sha256='fixture',motor_readback_sha256='fixture',limitations=[],
               joints=[dict(joint=n,sim_deg_per_real_unit=1.,offset_sim_deg=0.,observed_real_range=[-90,90]) for n in JOINT_NAMES])
        d=dict(metadata=dict(cached_calibration_sha256='fixture',motor_readback_sha256='fixture'),paired_joint_samples=[])
        for x in [-20,-10,0,10,20]:
            d['paired_joint_samples'].append(dict(real_pos=[x]*6,sim_rad=np.deg2rad([.9*x+2]*6).tolist(),edited_joint_names=JOINT_NAMES[:3]))
        out=refit(c,d,'new-fitting.json')
        self.assertEqual(out['joints'][3:],c['joints'][3:])
        self.assertAlmostEqual(out['joints'][1]['sim_deg_per_real_unit'],.9)
        self.assertEqual(c['joints'][1]['sim_deg_per_real_unit'],1.)
        d['paired_joint_samples'][0]['purpose']='independent_validation'
        with self.assertRaisesRegex(ValueError,'Held-out'):refit(c,d,'bad.json')
    def test_independent_pose_evaluation_detects_residual_and_range(self):
        from soarm.control.validate_mapping_poses import evaluate
        from soarm.recording.initial_pose import JOINT_NAMES
        data=self.data();data.update(calibration_sha256='fixture',motor_readback_sha256='fixture')
        m=JointMapping(data);rows=[]
        for i,value in enumerate([-10.,0.,10.]):
            real=np.r_[np.full(5,value),50+value*4]
            rows.append(dict(sample_id=f'heldout-{i}',purpose='independent_validation',
                             visually_reviewed_joint_names=JOINT_NAMES,real_pos=real.tolist(),sim_rad=m.inverse(real).tolist()))
        doc=dict(metadata=dict(purpose='independent_validation',cached_calibration_sha256='fixture',motor_readback_sha256='fixture'),paired_joint_samples=rows)
        report=evaluate(data,doc);self.assertTrue(report['passed']);self.assertFalse(report['verified_for_hardware'])
        rows[0]['sim_rad'][0]+=np.deg2rad(3)
        self.assertFalse(evaluate(data,doc)['joint_results'][0]['residual_passed'])
        rows[0]['sample_id']='training-1'
        with self.assertRaises(ValueError):evaluate(data,doc)
    def data(self):
        return dict(mapping_type='affine_v1',robot_id='fixture',verified=False,
                    arm_sign=[1,-1,1,1,-1],arm_scale=[.9,1.1,1.2,.8,1.05],
                    arm_offset_deg=[2,3,-1,0,4],real_min=[-180]*5+[0],
                    real_max=[180]*5+[100],gripper_sim_closed_open_rad=[0,1.],
                    gripper_real_closed_open=[0,100],fit_sample_ids=['training-1'])

    def test_nonunit_scales_roundtrip_with_sign_and_offset(self):
        m=JointMapping(self.data());q=np.array([.1,-.2,.3,-.4,.5,.5])
        expected=np.r_[m.sign*m.scale*np.rad2deg(q[:5])+m.offset,50]
        np.testing.assert_allclose(m.forward(q),expected)
        np.testing.assert_allclose(m.inverse(expected),q,atol=1e-12)

    def test_invalid_scale_rejected(self):
        for scale in [[1]*4,[1,1,1,1,0],[1,1,1,-1,1],[1,1,1,float('nan'),1]]:
            d=self.data();d['arm_scale']=scale
            with self.assertRaises(ValueError):JointMapping(d)

    def test_limits_and_unverified_execution_still_rejected(self):
        m=JointMapping(self.data())
        with self.assertRaises(MotionRejected):m.forward(np.full(6,10.))
        with self.assertRaises(MotionRejected):m.inverse(np.full(6,1000.))
        with self.assertRaisesRegex(ValueError,'verified mapping'):m.require_verified('/missing','fixture')

    def test_independent_evidence_required_even_if_flag_set(self):
        with tempfile.TemporaryDirectory() as temp:
            cal=Path(temp)/'cal.json';cal.write_text('{}');e=Path(temp)/'evidence.json'
            d=self.data();d.update(verified=True,calibration_sha256=hashlib.sha256(cal.read_bytes()).hexdigest(),evidence_file=str(e))
            m=JointMapping(d)
            rows=[]
            for i,value in enumerate([-10.,0.,10.]):
                real=np.r_[np.full(5,value),50+value*4]
                rows.append(dict(sample_id=f'validation-{i}',real_pos=real.tolist(),sim_rad=m.inverse(real).tolist()))
            ev=dict(source='measured_hardware',calibration_sha256=d['calibration_sha256'],
                    scene_registration_verified=True,independent_validation=True,paired_joint_samples=rows)
            e.write_text(json.dumps(ev));m.require_verified(cal,'fixture')
            ev['independent_validation']=False;e.write_text(json.dumps(ev))
            with self.assertRaisesRegex(ValueError,'independent'):m.require_verified(cal,'fixture')
            ev['independent_validation']=True;ev['paired_joint_samples'][0]['sample_id']='training-1';e.write_text(json.dumps(ev))
            with self.assertRaisesRegex(ValueError,'independent'):m.require_verified(cal,'fixture')

    def test_draft_conversion_matches_display_and_cannot_execute(self):
        names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
        candidate=dict(scope='display_only_affine_candidate',verified=False,calibration_sha256='fixture',motor_readback_sha256='fixture',
            joints=[dict(joint=n,sim_deg_per_real_unit=s,offset_sim_deg=2.,observed_real_range=[0,100] if i==5 else [-90,90])
                    for i,(n,s) in enumerate(zip(names,[1.,-.9,1.1,.8,-1.2,.7]))])
        d=make_draft(candidate,'fixture',['fit1']);m=JointMapping(d)
        real=np.array([10.,20.,-30.,40.,50.,60.]);q=DisplayCandidate(candidate).convert(real)
        np.testing.assert_allclose(m.inverse(real),q)
        np.testing.assert_allclose(m.forward(q),real)
        self.assertFalse(d['verified'])
        with self.assertRaises(ValueError):m.require_verified('/missing','fixture')

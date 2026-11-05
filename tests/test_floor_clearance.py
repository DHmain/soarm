import unittest
import numpy as np
from soarm.control.floor_clearance import fit_floor_plane,FloorClearance
from soarm.pick_place import MotionRejected
import test_floor_probe


class FloorClearanceTests(unittest.TestCase):
    def test_mapping_binding_rejects_changed_candidate(self):
        import tempfile,json,hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'candidate.json';p.write_text(json.dumps({'calibration_sha256':'test','motor_readback_sha256':'test'}))
            plane=fit_floor_plane(self.document());plane['candidate_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            floor=FloorClearance(plane);floor.check_candidate(p)
            p.write_text(p.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'not bound'):floor.check_candidate(p)
    def document(self):
        return {'metadata':{'frame':'robot_base','calibration_sha256':'test','motor_readback_sha256':'test'},
                'samples':[{'point_base_m':p,'diagnostic_warning':''} for p in
                           [[0,0,0],[.1,0,0],[0,.1,0],[.1,.1,0]]]}

    def test_fit_and_padding(self):
        data=fit_floor_plane(self.document());np.testing.assert_allclose(data['normal'],[0,0,1])
        self.assertEqual(data['padding_m'],0.)
        self.assertLess(data['max_residual_m'],1e-12)

    def test_reject_collinear_and_bad_padding(self):
        d=self.document()
        for i,r in enumerate(d['samples']):r['point_base_m']=[i*.1,0,0]
        with self.assertRaises(ValueError):fit_floor_plane(d)
        with self.assertRaises(ValueError):fit_floor_plane(self.document(),-.001)

    def test_surface_clearance_rejects_and_does_not_change_target(self):
        m,d=test_floor_probe.FloorProbeTests().fixture();floor=FloorClearance(fit_floor_plane(self.document(),.005))
        q=np.zeros(6);self.assertAlmostEqual(floor.check(m,d,q),.07)
        q[2]=-.066
        with self.assertRaisesRegex(MotionRejected,'4.000mm'):floor.check(m,d,q)
        self.assertAlmostEqual(q[2],-.066)
        q[2]=-.065;self.assertAlmostEqual(floor.check(m,d,q),.005)

    def test_zero_padding_allows_contact_but_rejects_below_plane(self):
        m,d=test_floor_probe.FloorProbeTests().fixture();floor=FloorClearance(fit_floor_plane(self.document()))
        q=np.zeros(6);q[2]=-.07
        self.assertAlmostEqual(floor.check(m,d,q),0.,places=10)
        q[2]=-.071
        with self.assertRaisesRegex(MotionRejected,'below required 0.0mm'):floor.check(m,d,q)

    def test_tilt_uses_normal_distance(self):
        data=fit_floor_plane(self.document());n=np.array([-.1,0,1]);n/=np.linalg.norm(n)
        data['normal']=n.tolist();floor=FloorClearance(data)
        m,d=test_floor_probe.FloorProbeTests().fixture();q=np.zeros(6)
        distance=floor.check(m,d,q)
        self.assertAlmostEqual(distance,(-.1*.01+.07)/np.sqrt(1.01))

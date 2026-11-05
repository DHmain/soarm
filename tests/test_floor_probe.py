import json
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from soarm.control.floor_probe import lowest_bare_finger_point,FloorProbe


class FloorProbeTests(unittest.TestCase):
    def fixture(self):
        body=lambda name,z:f'<body name="{name}" pos="0 0 {z}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><geom type="box" size=".01 .02 .03" mass="1"/></body>'
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+body('gripper',.1)+body('moving_jaw_so101_v1',.2)+'</worldbody></mujoco>')
        return m,mujoco.MjData(m)

    def test_lowest_box_surface_follows_posture(self):
        m,d=self.fixture();q=np.zeros(6)
        self.assertAlmostEqual(lowest_bare_finger_point(m,d,q)['point_base_m'][2],.07)
        q[2]=.05
        self.assertAlmostEqual(lowest_bare_finger_point(m,d,q)['point_base_m'][2],.12)

    def test_stationary_capture_and_motion_rejection(self):
        m,d=self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            probe=FloorProbe(Path(temp)/'floor.json',{})
            history=np.zeros((10,6));probe.capture(m,d,history,np.zeros(6),'diagnostic')
            saved=json.loads(probe.path.read_text())
            self.assertEqual(len(saved['samples']),1)
            self.assertFalse(saved['verified'])
            self.assertEqual(saved['samples'][0]['diagnostic_warning'],'diagnostic')
            history[-1,0]=1
            with self.assertRaisesRegex(ValueError,'moving'):probe.capture(m,d,history,np.zeros(6))
            self.assertEqual(len(probe.document['samples']),1)

    def test_floor_capture_cannot_enable_control(self):
        from types import SimpleNamespace
        from soarm.control.teleop_mujoco import preflight
        args=SimpleNamespace(floor_samples=Path('unused'),execute=True,follower_only=True,
                             display_candidate=Path('unused'),bare_fingers=True)
        with self.assertRaisesRegex(ValueError,'floor-samples'):preflight(args)

"""Control/recording failure paths. No live detector, training data or hardware IO."""
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.control.vision_expert import VisionExpert
from soarm.pick_place import Task
from soarm.perception.geometry import PerceptionRejected
from soarm.perception.observer import VisionObserver
from soarm.recording.episode import EpisodeBuffer
from soarm.recording.collect import gates

class VisionRecording(unittest.TestCase):
    def test_no_unobserved_truth_fallback(self):
        task=VisionExpert()
        with self.assertRaises(PerceptionRejected):task.observed_cube()
        with self.assertRaises(PerceptionRejected):task.run()

    def test_control_clock_and_zero_order_hold(self):
        task=Task();task.control_fps=30;times=[];commands=[]
        for _ in range(250):
            command,due=task.control_command(np.ones(6)*.1)
            if due:times.append(task.data.time);commands.append(command.copy())
            else:np.testing.assert_array_equal(command,task.data.ctrl)
            task.data.ctrl[:]=command;mujoco.mj_step(task.model,task.data)
        self.assertEqual(len(times),15)
        self.assertLessEqual(np.max(np.abs(np.array(times)-np.arange(15)/30)),.002)

    def test_stale_visual_features_are_marked_invalid(self):
        observer=VisionObserver.__new__(VisionObserver)
        observer.latest={'cube':({'center_world':[.22,0,.0425],'yaw_rad':0.,'detector_confidence':.9},0.)}
        row=observer.features(2.)
        self.assertEqual(len(row),14);self.assertEqual(row[5],2.);self.assertEqual(row[6],0.)
        self.assertEqual(row[13],0.)

    def test_fixture_export_forbidden_even_with_success_flag(self):
        buffer=EpisodeBuffer(None,SimpleNamespace(source='fixture'))
        with self.assertRaisesRegex(ValueError,'Fixture'):buffer.export(None,{'success':True})

    def test_camera_state_mismatch_rejected(self):
        task=SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6)))
        class Camera:
            def rgb(self,camera):
                task.data.time+=.001
                return np.zeros((48,64,3),np.uint8)
        observer=SimpleNamespace(features=lambda t:np.zeros(14,np.float32))
        with self.assertRaisesRegex(RuntimeError,'Physics advanced'):
            EpisodeBuffer(Camera(),observer).on_control(task,np.zeros(6),'approach')

    def test_collection_refuses_static_replay_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'artifacts/perception').mkdir(parents=True)
            weights=root/'weights.pt';weights.write_bytes(b'fixture-only')
            (root/'positions.json').write_text(json.dumps({'mode':'replay','summary':{'passed':True},'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest()}))
            (root/'artifacts/perception/latest_positions.json').write_text(json.dumps({'report':'positions.json'}))
            with patch('soarm.recording.collect.ROOT',root):
                with self.assertRaisesRegex(ValueError,'live GPU'):gates(weights)

if __name__=='__main__':unittest.main()

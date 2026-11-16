# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Control/recording failure paths. No live detector, training data or hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import mujoco
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.control.vision_expert import VisionExpert
from soarm.pick_place import Task
from soarm.perception.geometry import PerceptionRejected
from soarm.perception.observer import VisionObserver
from soarm.recording.episode import EpisodeBuffer
from soarm.recording.collect import gates
from soarm.perception.validate_positions import summarize

# === 자료형/동작 묶음: VisionRecording; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class VisionRecording(unittest.TestCase):
    def test_grasp_gate_keeps_cube_checks_when_box_is_missing(self):
        error = {'xy_m': .001, 'z_m': .001, 'xyz_m': .0014,
                 'yaw_deg_mod90': 1.}
        records = [
            {'camera': 'front', 'scene': 1, 'expected_classes': ['cube','box'],
             'errors': {'cube': error},
             'estimate': {'poses': {'cube': {'center_world': [.22,0,.04]}}}},
            {'camera': 'wrist', 'scene': 1, 'expected_classes': ['cube'],
             'errors': {'cube': error},
             'estimate': {'poses': {'cube': {'center_world': [.22,0,.04]}}}},
        ]
        self.assertFalse(summarize(records,.004,.002)['passed'])
        self.assertTrue(summarize(records,.004,.002,'cube_grasp')['passed'])
        records[1]['errors'] = {}
        self.assertFalse(summarize(records,.004,.002,'cube_grasp')['passed'])

    def test_unknown_task_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown task'):
            VisionExpert(task_mode='unknown')

    # === 처리 단위: test_no_unobserved_truth_fallback ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_no_unobserved_truth_fallback(self):
        # 값 준비/갱신: VisionExpert → task. 다음 사용: task.observed_cube() 에 전달됩니다.
        task=VisionExpert()
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):task.observed_cube()
        # --- 자원 범위: self.assertRaises(PerceptionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(PerceptionRejected):task.run()

    # === 처리 단위: test_control_clock_and_zero_order_hold ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_control_clock_and_zero_order_hold(self):
        # 값 준비/갱신: Task → task. 다음 사용: command, due = task.control_command(np.ones(6) * 0.1) 에 전달됩니다.
        task=Task();task.control_fps=30;times=[];commands=[]
        # --- 반복 처리: range(250)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(250):
            # 값 준비/갱신: np, task → (command, due). 다음 사용: if due: 에 전달됩니다.
            # 계산 순서: np.ones(6) 와 0.1 → 곱합니다 (배열이면 원소별 곱).
            command,due=task.control_command(np.ones(6)*.1)
            # --- 조건 분기: due를 만족할 때 아래 블록을 실행합니다. ---
            if due:times.append(task.data.time);commands.append(command.copy())
            else:np.testing.assert_array_equal(command,task.data.ctrl)
            # 값 준비/갱신: command → task.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.data.ctrl[:]=command;mujoco.mj_step(task.model,task.data)
        self.assertEqual(len(times),15)
        # 계산 순서: np.arange(15) 와 30 → 나눕니다.
        # 계산 순서: np.array(times) 와 np.arange(15) / 30 → 뺍니다.
        self.assertLessEqual(np.max(np.abs(np.array(times)-np.arange(15)/30)),.002)

    # === 처리 단위: test_stale_visual_features_are_marked_invalid ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stale_visual_features_are_marked_invalid(self):
        # 값 준비/갱신: VisionObserver → observer. 다음 사용: observer.latest = {'cube': ({'center_world': [0.22, 0, 0.0425], 'yaw_rad': 0.0, 'detector_confidence': 0.9}, 0.0)} 에 전달됩니다.
        observer=VisionObserver.__new__(VisionObserver)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → observer.latest. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        observer.latest={'cube':({'center_world':[.22,0,.0425],'yaw_rad':0.,'detector_confidence':.9},0.)}
        # 값 준비/갱신: observer → row. 다음 사용: self.assertEqual(len(row), 14) 에 전달됩니다.
        row=observer.features(2.)
        self.assertEqual(len(row),14);self.assertEqual(row[5],2.);self.assertEqual(row[6],0.)
        self.assertEqual(row[13],0.)

    # === 처리 단위: test_fixture_export_forbidden_even_with_success_flag ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_fixture_export_forbidden_even_with_success_flag(self):
        # 값 준비/갱신: EpisodeBuffer, SimpleNamespace → buffer. 다음 사용: buffer.export(None, {'success': True}) 에 전달됩니다.
        buffer=EpisodeBuffer(None,SimpleNamespace(source='fixture'))
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'Fixture')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'Fixture'):buffer.export(None,{'success':True})

    # === 처리 단위: test_camera_state_mismatch_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_camera_state_mismatch_rejected(self):
        # 값 준비/갱신: SimpleNamespace, np → task. 다음 사용: task.data.time += 0.001 에 전달됩니다.
        task=SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6)))
        # === 자료형/동작 묶음: Camera; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Camera:
            # === 처리 단위: rgb ===
            # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/episode.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py
            def rgb(self,camera):
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.data.time. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                task.data.time+=.001
                # --- 결과 반환: np.zeros((48, 64, 3), np.uint8)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return np.zeros((48,64,3),np.uint8)
        # 값 준비/갱신: SimpleNamespace, np → observer. 다음 사용: EpisodeBuffer(Camera(), observer).on_control(task, np.zeros(6), 'approach') 에 전달됩니다.
        observer=SimpleNamespace(features=lambda t:np.zeros(14,np.float32))
        # --- 자원 범위: self.assertRaisesRegex(RuntimeError, 'Physics advanced')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(RuntimeError,'Physics advanced'):
            EpisodeBuffer(Camera(),observer).on_control(task,np.zeros(6),'approach')

    # === 처리 단위: test_collection_refuses_static_replay_gate ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_collection_refuses_static_replay_gate(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: weights = root / 'weights.pt' 에 전달됩니다.
            root=Path(temp);(root/'artifacts/perception').mkdir(parents=True)
            # 값 준비/갱신: root → weights. 다음 사용: (root / 'positions.json').write_text(json.dumps({'mode': 'replay', 'summary': {'passed': True}, 'checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hex… 에 전달됩니다.
            # 계산 순서: root 와 'weights.pt' → 나눕니다.
            weights=root/'weights.pt';weights.write_bytes(b'fixture-only')
            # 계산 순서: root 와 'positions.json' → 나눕니다.
            (root/'positions.json').write_text(json.dumps({'mode':'replay','summary':{'passed':True},'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest()}))
            # 계산 순서: root 와 'artifacts/perception/latest_positions.json' → 나눕니다.
            (root/'artifacts/perception/latest_positions.json').write_text(json.dumps({'report':'positions.json'}))
            # --- 자원 범위: patch('soarm.recording.collect.ROOT', root)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with patch('soarm.recording.collect.ROOT',root):
                # --- 자원 범위: self.assertRaisesRegex(ValueError, 'live GPU')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.assertRaisesRegex(ValueError,'live GPU'):gates(weights)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()

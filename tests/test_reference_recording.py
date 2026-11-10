# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Reference format and held-action boundary checks for the simulator recorder."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.recording.reference_episode import ReferenceEpisode, reference_schema


# === 자료형/동작 묶음: ReferenceRecordingTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ReferenceRecordingTests(unittest.TestCase):
    # === 처리 단위: test_real_start_profile_and_legacy_start_remain_distinct ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_real_start_profile_and_legacy_start_remain_distinct(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.recording.generate_motion import SimulatorTeacher
        # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: self.assertLess(task.data.qpos[1], -1.0) 에 전달됩니다.
        task = SimulatorTeacher()
        self.assertLess(task.data.qpos[1],-1.)
        self.assertGreater(task.data.qpos[2],1.)
        self.assertLess(task.data.qpos[5],.05)
        np.testing.assert_array_equal(task.data.qpos[:6],task.data.ctrl)
        task.guard(task.data.qpos[:5])
        task.check_contacts(task,'reset')
        # 값 준비/갱신: SimulatorTeacher → legacy. 다음 사용: np.testing.assert_array_equal(legacy.data.qpos[:6], [0, 0, 0, 0, 0, 0.8]) 에 전달됩니다.
        legacy = SimulatorTeacher(start_pose='zero')
        np.testing.assert_array_equal(legacy.data.qpos[:6],[0,0,0,0,0,.8])

    # === 처리 단위: test_recorded_start_outside_limits_is_rejected_not_clipped ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_recorded_start_outside_limits_is_rejected_not_clipped(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import soarm.recording.initial_pose as initial
        from soarm.recording.generate_motion import SimulatorTeacher
        # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: profile['qpos_rad'][2] = float(task.model.actuator_ctrlrange[2, 1] + 0.1) 에 전달됩니다.
        task = SimulatorTeacher(start_pose='zero')
        # 값 준비/갱신: initial, json → profile. 다음 사용: profile['qpos_rad'][2] = float(task.model.actuator_ctrlrange[2, 1] + 0.1) 에 전달됩니다.
        # 계산 순서: initial.ROOT 와 'context/simulation_start_pose.json' → 나눕니다.
        profile = json.loads((initial.ROOT/'context/simulation_start_pose.json').read_text())
        # 값 준비/갱신: float, task → profile['qpos_rad'][2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: task.model.actuator_ctrlrange[2, 1] 와 0.1 → 더합니다.
        profile['qpos_rad'][2] = float(task.model.actuator_ctrlrange[2,1]+.1)
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: (root / 'context/simulation_start_pose.json').write_text(json.dumps(profile)) 에 전달됩니다.
            root=Path(temp);(root/'context').mkdir()
            # 계산 순서: root 와 'context/simulation_start_pose.json' → 나눕니다.
            (root/'context/simulation_start_pose.json').write_text(json.dumps(profile))
            # --- 자원 범위: patch.object(initial, 'ROOT', root)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with patch.object(initial,'ROOT',root):
                # --- 자원 범위: self.assertRaisesRegex(ValueError, 'limits')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.assertRaisesRegex(ValueError,'limits'):
                    initial.load_initial_pose(task.model)

    # === 처리 단위: test_floor_cube_has_only_table_support_and_box_is_3cm_farther ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_floor_cube_has_only_table_support_and_box_is_3cm_farther(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import mujoco
        from soarm.recording.generate_motion import SimulatorTeacher
        from soarm.box_task import BoxTask
        # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: np.testing.assert_allclose(task.data.body('cube').xpos, [0.22, 0, 0.0125]) 에 전달됩니다.
        task = SimulatorTeacher()
        np.testing.assert_allclose(task.data.body('cube').xpos,[.22,0,.0125])
        np.testing.assert_allclose(task.data.body('box').xpos,[.32,0,.03])
        self.assertEqual(int(task.model.geom('pick_riser').contype[0]),0)
        # --- 반복 처리: range(250)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(250):
            mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0125,delta=.0001)
        # 값 준비/갱신: c, task → contacts. 다음 사용: self.assertIn({'table', 'cube'}, contacts) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. task.data.contact에서 값을 꺼내 c에 대입합니다.
        #   마지막: {task.model.geom(c.geom1).name, task.model.geom(c.geom2).name}를 계산하여 리스트에 순서대로 모읍니다.
        contacts = [{task.model.geom(c.geom1).name,task.model.geom(c.geom2).name}
                    for c in task.data.contact]
        self.assertIn({'table','cube'},contacts)
        # Existing detector scenes must retain their old support and camera geometry.
        # 값 준비/갱신: BoxTask → historical. 다음 사용: np.testing.assert_allclose(historical.data.body('cube').xpos, [0.22, 0, 0.0425]) 에 전달됩니다.
        historical = BoxTask()
        np.testing.assert_allclose(historical.data.body('cube').xpos,[.22,0,.0425])

    # === 처리 단위: test_relocated_box_floor_physically_supports_cube ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_relocated_box_floor_physically_supports_cube(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import mujoco
        from soarm.recording.generate_motion import SimulatorTeacher
        # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: task.data.qpos[6:9] = [0.32, 0, 0.065] 에 전달됩니다.
        task = SimulatorTeacher()
        # Evaluator-only drop probe: not a recorded task demonstration.
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.data.qpos[6:9]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        task.data.qpos[6:9] = [.32,0,.065]
        mujoco.mj_forward(task.model,task.data)
        # --- 반복 처리: range(500)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(500):
            mujoco.mj_step(task.model,task.data)
        mujoco.mj_forward(task.model,task.data)
        self.assertAlmostEqual(task.data.body('cube').xpos[2],.0425,delta=.0001)
        # 값 준비/갱신: c, task → contacts. 다음 사용: self.assertIn({'place_riser', 'cube'}, contacts) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. task.data.contact에서 값을 꺼내 c에 대입합니다.
        #   마지막: {task.model.geom(c.geom1).name, task.model.geom(c.geom2).name}를 계산하여 리스트에 순서대로 모읍니다.
        contacts = [{task.model.geom(c.geom1).name,task.model.geom(c.geom2).name}
                    for c in task.data.contact]
        self.assertIn({'place_riser','cube'},contacts)

    # === 처리 단위: test_rejects_reference_with_different_camera_resolution ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_rejects_reference_with_different_camera_resolution(self):
        # 값 준비/갱신: c → features. 다음 사용: (root / 'meta/info.json').write_text(json.dumps({'codebase_version': 'v3.0', 'fps': 30, 'features': features})) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. ['front', 'wrist']에서 값을 꺼내 c에 대입합니다.
        #   마지막: f'observation.images.{c}'를 키, {'dtype': 'video', 'shape': [120, 160, 3]}를 값으로 딕셔너리에 저장합니다.
        features = {
            'action':{'dtype':'float32','shape':[6]},
            'observation.state':{'dtype':'float32','shape':[6]},
            **{f'observation.images.{c}':{'dtype':'video','shape':[120,160,3]}
               for c in ['front','wrist']},
        }
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: (root / 'meta/info.json').write_text(json.dumps({'codebase_version': 'v3.0', 'fps': 30, 'features': features})) 에 전달됩니다.
            root = Path(temp); (root/'meta').mkdir()
            # 계산 순서: root 와 'meta/info.json' → 나눕니다.
            (root/'meta/info.json').write_text(json.dumps({'codebase_version':'v3.0','fps':30,'features':features}))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, '640x480')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'640x480'):
                reference_schema(root)

    # === 처리 단위: test_camera_time_advance_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_camera_time_advance_is_rejected(self):
        # 값 준비/갱신: SimpleNamespace, np → task. 다음 사용: task.data.time += 0.002 에 전달됩니다.
        task = SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6)))
        # === 자료형/동작 묶음: BadCamera; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class BadCamera:
            # === 처리 단위: rgb ===
            # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/episode.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py
            def rgb(self, camera):
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.data.time. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                task.data.time += .002
                # --- 결과 반환: np.zeros((480, 640, 3), np.uint8)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return np.zeros((480,640,3),np.uint8)
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: BadCamera, Path, ReferenceEpisode, temp → recorder. 다음 사용: recorder.capture(task, np.zeros(6), 'approach') 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'frames' → 나눕니다.
            recorder = ReferenceEpisode(BadCamera(),Path(temp)/'frames')
            # --- 자원 범위: self.assertRaisesRegex(RuntimeError, 'advanced')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(RuntimeError,'advanced'):
                recorder.capture(task,np.zeros(6),'approach')

    # === 처리 단위: test_command_change_inside_interval_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_command_change_inside_interval_is_rejected(self):
        # 값 준비/갱신: SimpleNamespace, np → task. 다음 사용: recorder.capture(task, np.zeros(6), 'approach') 에 전달됩니다.
        task = SimpleNamespace(data=SimpleNamespace(time=0.,qpos=np.zeros(6),ctrl=np.zeros(6)))
        # === 자료형/동작 묶음: Images; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class Images:
            # === 처리 단위: rgb ===
            # 입력: self, camera (self는 호출한 객체에 저장된 상태입니다.)
            # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/recording/episode.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py
            def rgb(self, camera):
                # --- 결과 반환: np.zeros((480, 640, 3), np.uint8)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return np.zeros((480,640,3),np.uint8)
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Images, Path, ReferenceEpisode, temp → recorder. 다음 사용: recorder.capture(task, np.zeros(6), 'approach') 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'frames' → 나눕니다.
            recorder = ReferenceEpisode(Images(),Path(temp)/'frames')
            recorder.capture(task,np.zeros(6),'approach')
            recorder.after_step(task,'approach')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → task.data.ctrl[0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            task.data.ctrl[0] = .01
            # --- 자원 범위: self.assertRaisesRegex(RuntimeError, 'between recording ticks')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(RuntimeError,'between recording ticks'):
                recorder.after_step(task,'approach')


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    unittest.main()

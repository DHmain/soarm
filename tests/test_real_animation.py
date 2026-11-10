# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Recorded-state animation must preserve observations and never integrate physics."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.recording.initial_pose import JOINT_NAMES
from soarm.recording.replay_real import convert_states,display_frame,load_episode
from soarm.recording.generate_motion import SimulatorTeacher


# === 자료형/동작 묶음: RealAnimationTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class RealAnimationTests(unittest.TestCase):
    # === 처리 단위: test_conversion_preserves_source_and_does_not_clip ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_conversion_preserves_source_and_does_not_clip(self):
        # 값 준비/갱신: np → raw. 다음 사용: original = raw.copy() 에 전달됩니다.
        raw=np.array([[0.,-103.,98.,100.,0.,50.]])
        # 값 준비/갱신: raw → original. 다음 사용: np.testing.assert_array_equal(raw, original) 에 전달됩니다.
        original=raw.copy();converted=convert_states(raw)
        np.testing.assert_array_equal(raw,original)
        np.testing.assert_allclose(converted,np.deg2rad([[0,-103,98,100,0,50]]))

    # === 처리 단위: test_display_has_no_physics_step_or_action ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_display_has_no_physics_step_or_action(self):
        # 값 준비/갱신: SimulatorTeacher → task. 다음 사용: display_frame(task, pose, 3.5) 에 전달됩니다.
        task=SimulatorTeacher(start_pose='zero');ctrl=task.data.ctrl.copy()
        # 값 준비/갱신: np → pose. 다음 사용: display_frame(task, pose, 3.5) 에 전달됩니다.
        pose=np.deg2rad([0,-103,98,100,0,1.])
        # --- 자원 범위: patch('mujoco.mj_step', side_effect=AssertionError('Physics integration forbidden'))를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with patch('mujoco.mj_step',side_effect=AssertionError('Physics integration forbidden')):
            display_frame(task,pose,3.5)
        np.testing.assert_array_equal(task.data.qpos[:6],pose)
        np.testing.assert_array_equal(task.data.ctrl,ctrl)
        self.assertEqual(task.data.time,3.5)

    # === 처리 단위: test_loader_uses_observation_and_joint_names_not_actions ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_loader_uses_observation_and_joint_names_not_actions(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: (root / 'meta/info.json').write_text(json.dumps({'total_episodes': 1, 'fps': 30, 'features': {'observation.state': {'names': names}}})) 에 전달됩니다.
            root=Path(temp);(root/'meta').mkdir();(root/'data').mkdir()
            # 값 준비/갱신: JOINT_NAMES, n, reversed → names. 다음 사용: (root / 'meta/info.json').write_text(json.dumps({'total_episodes': 1, 'fps': 30, 'features': {'observation.state': {'names': names}}})) 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. reversed(JOINT_NAMES)에서 값을 꺼내 n에 대입합니다.
            #   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: n 와 '.pos' → 더합니다.
            names=[n+'.pos' for n in reversed(JOINT_NAMES)]
            # 계산 순서: root 와 'meta/info.json' → 나눕니다.
            (root/'meta/info.json').write_text(json.dumps({'total_episodes':1,'fps':30,
                'features':{'observation.state':{'names':names}}}))
            # 계산 순서: root 와 'data/file.parquet' → 나눕니다.
            # 계산 순서: [999.0] 와 6 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: [999.0] 와 6 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: 1 와 30 → 나눕니다.
            pq.write_table(pa.table({'episode_index':[0,0],'frame_index':[0,1],
                'timestamp':[0.,1/30],'observation.state':[[6.,5,4,3,2,1],[7.,6,5,4,3,2]],
                'action':[[999.]*6,[999.]*6]}),root/'data/file.parquet')
            # 값 준비/갱신: load_episode, root → (states, times, _). 다음 사용: np.testing.assert_array_equal(states, [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]]) 에 전달됩니다.
            states,times,_=load_episode(root,0)
            np.testing.assert_array_equal(states,[[1,2,3,4,5,6],[2,3,4,5,6,7]])
            # 계산 순서: 1 와 30 → 나눕니다.
            np.testing.assert_allclose(times,[0,1/30])


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':
    unittest.main()

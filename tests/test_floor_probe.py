# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from soarm.control.floor_probe import lowest_bare_finger_point,FloorProbe


# === 자료형/동작 묶음: FloorProbeTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FloorProbeTests(unittest.TestCase):
    # === 처리 단위: fixture ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_display_alignment.py, tests/test_floor_clearance.py, tests/test_floor_probe.py
    def fixture(self):
        # 값 준비/갱신: name, z → body. 다음 사용: m = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + body('gripper', 0.1) + body('moving_jaw_so101_v1', 0.2) + '</worldbody></mujoco>') 에 전달됩니다.
        body=lambda name,z:f'<body name="{name}" pos="0 0 {z}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><geom type="box" size=".01 .02 .03" mass="1"/></body>'
        # 값 준비/갱신: body, mujoco → m. 다음 사용: return (m, mujoco.MjData(m)) 에 전달됩니다.
        # 계산 순서: '<mujoco><worldbody>' + body('gripper', 0.1) 와 body('moving_jaw_so101_v1', 0.2) → 더합니다.
        # 계산 순서: '<mujoco><worldbody>' + body('gripper', 0.1) + body('moving_jaw_so101_v1', 0.2) 와 '</worldbody></mujoco>' → 더합니다.
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+body('gripper',.1)+body('moving_jaw_so101_v1',.2)+'</worldbody></mujoco>')
        # --- 결과 반환: (m, mujoco.MjData(m))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return m,mujoco.MjData(m)

    # === 처리 단위: test_lowest_box_surface_follows_posture ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_lowest_box_surface_follows_posture(self):
        # 값 준비/갱신: self → (m, d). 다음 사용: self.assertAlmostEqual(lowest_bare_finger_point(m, d, q)['point_base_m'][2], 0.07) 에 전달됩니다.
        m,d=self.fixture();q=np.zeros(6)
        self.assertAlmostEqual(lowest_bare_finger_point(m,d,q)['point_base_m'][2],.07)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → q[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        q[2]=.05
        self.assertAlmostEqual(lowest_bare_finger_point(m,d,q)['point_base_m'][2],.12)

    # === 처리 단위: test_stationary_capture_and_motion_rejection ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_stationary_capture_and_motion_rejection(self):
        # 값 준비/갱신: self → (m, d). 다음 사용: probe.capture(m, d, history, np.zeros(6), 'diagnostic') 에 전달됩니다.
        m,d=self.fixture()
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: FloorProbe, Path, temp → probe. 다음 사용: probe.capture(m, d, history, np.zeros(6), 'diagnostic') 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'floor.json' → 나눕니다.
            probe=FloorProbe(Path(temp)/'floor.json',{})
            # 값 준비/갱신: np → history. 다음 사용: history[-1, 0] = 1 에 전달됩니다.
            history=np.zeros((10,6));probe.capture(m,d,history,np.zeros(6),'diagnostic')
            # 값 준비/갱신: json, probe → saved. 다음 사용: self.assertEqual(len(saved['samples']), 1) 에 전달됩니다.
            saved=json.loads(probe.path.read_text())
            self.assertEqual(len(saved['samples']),1)
            self.assertFalse(saved['verified'])
            self.assertEqual(saved['samples'][0]['diagnostic_warning'],'diagnostic')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → history[-1, 0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            history[-1,0]=1
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'moving')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'moving'):probe.capture(m,d,history,np.zeros(6))
            self.assertEqual(len(probe.document['samples']),1)

    # === 처리 단위: test_floor_capture_cannot_enable_control ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_floor_capture_cannot_enable_control(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from types import SimpleNamespace
        from soarm.control.teleop_mujoco import preflight
        # 값 준비/갱신: Path, SimpleNamespace → args. 다음 사용: preflight(args) 에 전달됩니다.
        args=SimpleNamespace(floor_samples=Path('unused'),execute=True,follower_only=True,
                             display_candidate=Path('unused'),bare_fingers=True)
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'floor-samples')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'floor-samples'):preflight(args)

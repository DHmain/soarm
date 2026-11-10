# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from soarm.control.display_alignment import capture_alignment, calibration_digest
from soarm.control.teleop_mujoco import preflight
from soarm.recording.initial_pose import JOINT_NAMES


# === 자료형/동작 묶음: DisplayAlignmentTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class DisplayAlignmentTests(unittest.TestCase):
    # === 처리 단위: fixture ===
    # 입력: self, root (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_display_alignment.py, tests/test_floor_clearance.py, tests/test_floor_probe.py
    def fixture(self, root):
        # 값 준비/갱신: Path, root → profile. 다음 사용: profile.write_text(json.dumps({'joint_names': JOINT_NAMES, 'qpos_rad': q.tolist()})) 에 전달됩니다.
        # 계산 순서: Path(root) 와 'pose.json' → 나눕니다.
        profile=Path(root)/'pose.json';calibration=Path(root)/'robot.json'
        # 값 준비/갱신: np → q. 다음 사용: profile.write_text(json.dumps({'joint_names': JOINT_NAMES, 'qpos_rad': q.tolist()})) 에 전달됩니다.
        q=np.array([-.1,-1.7,1.5,1.2,.05,.02])
        profile.write_text(json.dumps({'joint_names':JOINT_NAMES,'qpos_rad':q.tolist()}))
        calibration.write_text('{}')
        # 값 준비/갱신: np → real. 다음 사용: samples = np.tile(real, (10, 1)) 에 전달됩니다.
        real=np.array([5,-105,90,70,3,1.])
        # 값 준비/갱신: np, real → samples. 다음 사용: return (profile, calibration, q, real, samples) 에 전달됩니다.
        samples=np.tile(real,(10,1))
        # --- 결과 반환: (profile, calibration, q, real, samples)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return profile,calibration,q,real,samples

    # === 처리 단위: test_anchor_matches_target_and_following_motion_preserves_delta ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_anchor_matches_target_and_following_motion_preserves_delta(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as root:
            # 값 준비/갱신: root, self → (p, c, q, real, samples). 다음 사용: a = capture_alignment(samples, p, c, 'robot', 'port', {}) 에 전달됩니다.
            p,c,q,real,samples=self.fixture(root)
            # 값 준비/갱신: c, capture_alignment, p, samples → a. 다음 사용: np.testing.assert_array_equal(a.convert(real), q) 에 전달됩니다.
            a=capture_alignment(samples,p,c,'robot','port',{})
            np.testing.assert_array_equal(a.convert(real),q)
            # 계산 순서: q 와 np.deg2rad(1) → 더합니다.
            # 계산 순서: real 와 1 → 더합니다.
            np.testing.assert_allclose(a.convert(real+1),q+np.deg2rad(1))
            self.assertFalse(a.data['verified'])
            self.assertEqual(a.data['scope'],'display_only_single_pose')
            a.check_context('robot',c,calibration_digest({}))
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):
                a.check_context('robot',c,calibration_digest({'changed':True}))

    # === 처리 단위: test_moving_arm_capture_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_moving_arm_capture_is_rejected(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as root:
            # 값 준비/갱신: root, self → (p, c, q, real, samples). 다음 사용: samples[-1, 0] += 1 에 전달됩니다.
            p,c,q,real,samples=self.fixture(root)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → samples[-1, 0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            samples[-1,0]+=1
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'moved')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'moved'):
                capture_alignment(samples,p,c,'robot','port',{})

    # === 처리 단위: test_initial_alignment_never_authorizes_hardware_control ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_initial_alignment_never_authorizes_hardware_control(self):
        # --- 반복 처리: ['align_initial', 'display_alignment']에서 항목을 하나씩 받아 mode에 넣습니다. ---
        for mode in ['align_initial','display_alignment']:
            # 값 준비/갱신: Path, SimpleNamespace, mode → args. 다음 사용: preflight(args) 에 전달됩니다.
            args=SimpleNamespace(execute=True,mapping=None,**{mode:Path('unused')})
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'cannot be used')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'cannot be used'):
                preflight(args)

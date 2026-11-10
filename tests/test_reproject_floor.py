# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import copy
import unittest

from soarm.control.reproject_floor import reproject
from soarm.recording.generate_motion import SimulatorTeacher
from soarm.recording.initial_pose import JOINT_NAMES


# === 자료형/동작 묶음: ReprojectFloorTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ReprojectFloorTests(unittest.TestCase):
    # === 처리 단위: setUpClass ===
    # 입력: cls
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    @classmethod
    def setUpClass(cls):
        # 값 준비/갱신: SimulatorTeacher → cls.task. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        cls.task = SimulatorTeacher(start_pose='zero')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → cls.contacts. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: [1.0] 와 6 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [0.0] 와 6 → 곱합니다 (배열이면 원소별 곱).
        cls.contacts = {'metadata': {'calibration_sha256': 'cache', 'motor_readback_sha256': 'motor'},
                        'samples': [{'real_pos': [0.]*6, 'sim_rad': [1.]*6, 'point_base_m': [1.,2.,3.], 'diagnostic_warning': ''}]}
        # 값 준비/갱신: JOINT_NAMES, name → cls.candidate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 name에 대입합니다.
        #   마지막: {'joint': name, 'sim_deg_per_real_unit': 1.0, 'offset_sim_deg': 0.0, 'observed_real_range': [-100.0, 100.0]}를 계산하여 리스트에 순서대로 모읍니다.
        cls.candidate = {'scope': 'display_only_affine_candidate', 'verified': False,
                         'calibration_sha256': 'cache', 'motor_readback_sha256': 'motor',
                         'joints': [{'joint': name, 'sim_deg_per_real_unit': 1., 'offset_sim_deg': 0.,
                                     'observed_real_range': [-100.,100.]} for name in JOINT_NAMES]}

    # === 처리 단위: test_reprojection_preserves_archived_evidence ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_reprojection_preserves_archived_evidence(self):
        # 값 준비/갱신: copy, self → before. 다음 사용: self.assertEqual(self.contacts, before) 에 전달됩니다.
        before = copy.deepcopy(self.contacts)
        # 값 준비/갱신: reproject, self → result. 다음 사용: self.assertFalse(result['verified']) 에 전달됩니다.
        result = reproject(self.contacts, self.candidate, self.task.model, self.task.data)
        self.assertEqual(self.contacts, before)
        self.assertFalse(result['verified'])
        self.assertEqual(len(result['samples']), 1)
        self.assertNotEqual(result['samples'][0]['sim_rad'], before['samples'][0]['sim_rad'])
        self.assertEqual(result['samples'][0]['archived_point_base_m'], before['samples'][0]['point_base_m'])

    # === 처리 단위: test_calibration_mismatch_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_calibration_mismatch_rejected(self):
        # 값 준비/갱신: copy, self → candidate. 다음 사용: candidate['motor_readback_sha256'] = 'wrong' 에 전달됩니다.
        candidate = copy.deepcopy(self.candidate)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → candidate['motor_readback_sha256']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        candidate['motor_readback_sha256'] = 'wrong'
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'calibration mismatch')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError, 'calibration mismatch'):
            reproject(self.contacts, candidate, self.task.model, self.task.data)

    # === 처리 단위: test_outside_range_contact_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_outside_range_contact_rejected(self):
        # 값 준비/갱신: copy, self → contacts. 다음 사용: contacts['samples'][0]['real_pos'][0] = 999.0 에 전달됩니다.
        contacts = copy.deepcopy(self.contacts)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → contacts['samples'][0]['real_pos'][0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        contacts['samples'][0]['real_pos'][0] = 999.
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'OUTSIDE CAPTURE RANGE')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError, 'OUTSIDE CAPTURE RANGE'):
            reproject(contacts, self.candidate, self.task.model, self.task.data)

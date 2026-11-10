# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import numpy as np
from soarm.control.floor_clearance import fit_floor_plane,FloorClearance
from soarm.pick_place import MotionRejected
import test_floor_probe


# === 자료형/동작 묶음: FloorClearanceTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FloorClearanceTests(unittest.TestCase):
    # === 처리 단위: test_mapping_binding_rejects_changed_candidate ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_mapping_binding_rejects_changed_candidate(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import tempfile,json,hashlib
        from pathlib import Path
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → p. 다음 사용: plane['candidate_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest() 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'candidate.json' → 나눕니다.
            p=Path(temp)/'candidate.json';p.write_text(json.dumps({'calibration_sha256':'test','motor_readback_sha256':'test'}))
            # 값 준비/갱신: fit_floor_plane, self → plane. 다음 사용: floor = FloorClearance(plane) 에 전달됩니다.
            plane=fit_floor_plane(self.document());plane['candidate_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            # 값 준비/갱신: FloorClearance, plane → floor. 다음 사용: floor.check_candidate(p) 에 전달됩니다.
            floor=FloorClearance(plane);floor.check_candidate(p)
            # 계산 순서: p.read_text() 와 ' ' → 더합니다.
            p.write_text(p.read_text()+' ')
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'not bound')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'not bound'):floor.check_candidate(p)
    # === 처리 단위: document ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_fit_display_mapping.py, tests/test_floor_clearance.py
    def document(self):
        # --- 결과 반환: {'metadata': {'frame': 'robot_base', 'calibration_sha256': 'test', 'motor_readback_sha256': 'test'}, 'samples': [{'point_base_m': p, 'diagnostic_warning': ''} for p in [[0, 0, 0…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]]에서 값을 꺼내 p에 대입합니다.
        #   마지막: {'point_base_m': p, 'diagnostic_warning': ''}를 계산하여 리스트에 순서대로 모읍니다.
        return {'metadata':{'frame':'robot_base','calibration_sha256':'test','motor_readback_sha256':'test'},
                'samples':[{'point_base_m':p,'diagnostic_warning':''} for p in
                           [[0,0,0],[.1,0,0],[0,.1,0],[.1,.1,0]]]}

    # === 처리 단위: test_fit_and_padding ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_fit_and_padding(self):
        # 값 준비/갱신: fit_floor_plane, self → data. 다음 사용: self.assertEqual(data['padding_m'], 0.0) 에 전달됩니다.
        data=fit_floor_plane(self.document());np.testing.assert_allclose(data['normal'],[0,0,1])
        self.assertEqual(data['padding_m'],0.)
        self.assertLess(data['max_residual_m'],1e-12)

    # === 처리 단위: test_reject_collinear_and_bad_padding ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_reject_collinear_and_bad_padding(self):
        # 값 준비/갱신: self → d. 다음 사용: for i, r in enumerate(d['samples']): 에 전달됩니다.
        d=self.document()
        # --- 반복 처리: enumerate(d['samples'])에서 항목을 하나씩 받아 (i, r)에 넣습니다. ---
        for i,r in enumerate(d['samples']):r['point_base_m']=[i*.1,0,0]
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):fit_floor_plane(d)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):fit_floor_plane(self.document(),-.001)

    # === 처리 단위: test_surface_clearance_rejects_and_does_not_change_target ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_surface_clearance_rejects_and_does_not_change_target(self):
        # 값 준비/갱신: test_floor_probe → (m, d). 다음 사용: self.assertAlmostEqual(floor.check(m, d, q), 0.07) 에 전달됩니다.
        m,d=test_floor_probe.FloorProbeTests().fixture();floor=FloorClearance(fit_floor_plane(self.document(),.005))
        # 값 준비/갱신: np → q. 다음 사용: q[2] = -0.066 에 전달됩니다.
        q=np.zeros(6);self.assertAlmostEqual(floor.check(m,d,q),.07)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → q[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        q[2]=-.066
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, '4.000mm')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'4.000mm'):floor.check(m,d,q)
        self.assertAlmostEqual(q[2],-.066)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → q[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        q[2]=-.065;self.assertAlmostEqual(floor.check(m,d,q),.005)

    # === 처리 단위: test_zero_padding_allows_contact_but_rejects_below_plane ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_zero_padding_allows_contact_but_rejects_below_plane(self):
        # 값 준비/갱신: test_floor_probe → (m, d). 다음 사용: self.assertAlmostEqual(floor.check(m, d, q), 0.0, places=10) 에 전달됩니다.
        m,d=test_floor_probe.FloorProbeTests().fixture();floor=FloorClearance(fit_floor_plane(self.document()))
        # 값 준비/갱신: np → q. 다음 사용: self.assertAlmostEqual(floor.check(m, d, q), 0.0, places=10) 에 전달됩니다.
        q=np.zeros(6);q[2]=-.07
        self.assertAlmostEqual(floor.check(m,d,q),0.,places=10)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → q[2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        q[2]=-.071
        # --- 자원 범위: self.assertRaisesRegex(MotionRejected, 'below required 0.0mm')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(MotionRejected,'below required 0.0mm'):floor.check(m,d,q)

    # === 처리 단위: test_tilt_uses_normal_distance ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_tilt_uses_normal_distance(self):
        # 값 준비/갱신: fit_floor_plane, self → data. 다음 사용: data['normal'] = n.tolist() 에 전달됩니다.
        data=fit_floor_plane(self.document());n=np.array([-.1,0,1]);n/=np.linalg.norm(n)
        # 값 준비/갱신: n → data['normal']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        data['normal']=n.tolist();floor=FloorClearance(data)
        # 값 준비/갱신: test_floor_probe → (m, d). 다음 사용: distance = floor.check(m, d, q) 에 전달됩니다.
        m,d=test_floor_probe.FloorProbeTests().fixture();q=np.zeros(6)
        # 값 준비/갱신: d, floor, m, q → distance. 다음 사용: self.assertAlmostEqual(distance, (-0.1 * 0.01 + 0.07) / np.sqrt(1.01)) 에 전달됩니다.
        distance=floor.check(m,d,q)
        # 계산 순서: -0.1 와 0.01 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -0.1 * 0.01 와 0.07 → 더합니다.
        # 계산 순서: -0.1 * 0.01 + 0.07 와 np.sqrt(1.01) → 나눕니다.
        self.assertAlmostEqual(distance,(-.1*.01+.07)/np.sqrt(1.01))

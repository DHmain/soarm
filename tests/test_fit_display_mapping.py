# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
import numpy as np
from soarm.control.fit_display_mapping import fit, DisplayCandidate
from soarm.recording.initial_pose import JOINT_NAMES


# === 자료형/동작 묶음: FitDisplayMappingTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FitDisplayMappingTests(unittest.TestCase):
    # === 처리 단위: document ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_fit_display_mapping.py, tests/test_floor_clearance.py
    def document(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → rows. 다음 사용: rows.append(dict(selected_joint_name=name, selected_joint_index=i + 1, edited_joint_names=[name], real_pos=r.tolist(), sim_rad=q.tolist())) 에 전달됩니다.
        rows=[]
        # --- 반복 처리: enumerate(JOINT_NAMES)에서 항목을 하나씩 받아 (i, name)에 넣습니다. ---
        for i,name in enumerate(JOINT_NAMES):
            # --- 반복 처리: [-20.0, 0.0, 30.0]에서 항목을 하나씩 받아 x에 넣습니다. ---
            for x in [-20.,0.,30.]:
                # 값 준비/갱신: np → r. 다음 사용: rows.append(dict(selected_joint_name=name, selected_joint_index=i + 1, edited_joint_names=[name], real_pos=r.tolist(), sim_rad=q.tolist())) 에 전달됩니다.
                r=np.zeros(6);q=np.zeros(6);r[i]=x;q[i]=np.deg2rad(-1.2*x+3)
                # 계산 순서: i 와 1 → 더합니다.
                rows.append(dict(selected_joint_name=name,selected_joint_index=i+1,
                                 edited_joint_names=[name],real_pos=r.tolist(),sim_rad=q.tolist()))
        # --- 결과 반환: dict(paired_joint_samples=rows, metadata=dict(cached_calibration_sha256='test', motor_readback_sha256='test'))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return dict(paired_joint_samples=rows,metadata=dict(cached_calibration_sha256='test',motor_readback_sha256='test'))

    # === 처리 단위: test_recovers_scale_offset_and_no_execution_verification ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_recovers_scale_offset_and_no_execution_verification(self):
        # 값 준비/갱신: fit, self → r. 다음 사용: for joint in r['joints']: 에 전달됩니다.
        r=fit(self.document());self.assertFalse(r['verified'])
        # --- 반복 처리: r['joints']에서 항목을 하나씩 받아 joint에 넣습니다. ---
        for joint in r['joints']:
            self.assertAlmostEqual(joint['sim_deg_per_real_unit'],-1.2)
            self.assertAlmostEqual(joint['offset_sim_deg'],3)
            self.assertLess(joint['max_leave_one_out_residual_deg'],1e-10)

    # === 처리 단위: test_missing_samples_and_bad_identity_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_missing_samples_and_bad_identity_rejected(self):
        # 값 준비/갱신: self → d. 다음 사용: fit(d) 에 전달됩니다.
        d=self.document();d['paired_joint_samples'].pop()
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):fit(d)
        # 값 준비/갱신: self → d. 다음 사용: fit(d) 에 전달됩니다.
        d=self.document();d['paired_joint_samples'][0]['selected_joint_index']=2
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):fit(d)

    # === 처리 단위: test_nonfinite_or_small_span_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_nonfinite_or_small_span_rejected(self):
        # --- 반복 처리: [float('nan'), 0.0]에서 항목을 하나씩 받아 value에 넣습니다. ---
        for value in [float('nan'),0.]:
            # 값 준비/갱신: self → d. 다음 사용: for r in d['paired_joint_samples'][:3]: 에 전달됩니다.
            d=self.document()
            # --- 반복 처리: d['paired_joint_samples'][:3]에서 항목을 하나씩 받아 r에 넣습니다. ---
            for r in d['paired_joint_samples'][:3]:r['real_pos'][0]=value
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):fit(d)

    # === 처리 단위: test_display_conversion_and_range_warning ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_display_conversion_and_range_warning(self):
        # 값 준비/갱신: DisplayCandidate, fit, self → candidate. 다음 사용: np.testing.assert_allclose(candidate.convert(np.zeros(6)), np.deg2rad(np.full(6, 3.0))) 에 전달됩니다.
        candidate=DisplayCandidate(fit(self.document()))
        np.testing.assert_allclose(candidate.convert(np.zeros(6)),np.deg2rad(np.full(6,3.)))
        self.assertEqual(candidate.range_warning(np.zeros(6)),'')
        self.assertIn('shoulder_pan',candidate.range_warning(np.full(6,50.)))
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):candidate.convert([np.nan]*6)

    # === 처리 단위: test_display_context_hash_required ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_display_context_hash_required(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import tempfile
        from pathlib import Path
        import hashlib
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → p. 다음 사용: data['calibration_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest() 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'cal.json' → 나눕니다.
            p=Path(temp)/'cal.json';p.write_text('{}')
            # 값 준비/갱신: fit, self → data. 다음 사용: c = DisplayCandidate(data) 에 전달됩니다.
            data=fit(self.document());data['calibration_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            # 값 준비/갱신: DisplayCandidate, data → c. 다음 사용: c.check_context(p, 'changed') 에 전달됩니다.
            c=DisplayCandidate(data);c.check_context(p,'test')
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):c.check_context(p,'changed')
            p.write_text('changed')
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):c.check_context(p,'test')

    # === 처리 단위: test_display_candidate_cannot_enable_control ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_display_candidate_cannot_enable_control(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from types import SimpleNamespace
        from soarm.control.teleop_mujoco import preflight
        from pathlib import Path
        # 값 준비/갱신: Path, SimpleNamespace → args. 다음 사용: preflight(args) 에 전달됩니다.
        args=SimpleNamespace(display_candidate=Path('unused'),follower_only=True,execute=True,mapping=None)
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'follower-only observation')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'follower-only observation'):preflight(args)

    # === 처리 단위: test_offline_inverse_roundtrip_and_no_extrapolation ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_offline_inverse_roundtrip_and_no_extrapolation(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.audit_display_mapping import inverse_for_audit
        # 값 준비/갱신: DisplayCandidate, fit, self → candidate. 다음 사용: np.testing.assert_allclose(inverse_for_audit(candidate, candidate.convert(real)), real) 에 전달됩니다.
        candidate=DisplayCandidate(fit(self.document()))
        # 값 준비/갱신: np → real. 다음 사용: np.testing.assert_allclose(inverse_for_audit(candidate, candidate.convert(real)), real) 에 전달됩니다.
        real=np.full(6,10.)
        np.testing.assert_allclose(inverse_for_audit(candidate,candidate.convert(real)),real)
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'OUTSIDE CAPTURE RANGE')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'OUTSIDE CAPTURE RANGE'):
            inverse_for_audit(candidate,candidate.convert(np.full(6,50.)))

    # === 처리 단위: test_bare_endpoint_replacement_preserves_arms ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_bare_endpoint_replacement_preserves_arms(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.fit_display_mapping import replace_gripper_endpoints
        # 값 준비/갱신: self → d. 다음 사용: e = {'metadata': dict(d['metadata'], finger_visualization='bare_fingers_added_pads_hidden'), 'paired_joint_samples': d['paired_joint_samples'][-3:-1]} 에 전달됩니다.
        d=self.document();c=fit(d)
        # 값 준비/갱신: d, dict → e. 다음 사용: out = replace_gripper_endpoints(c, e) 에 전달됩니다.
        e={'metadata':dict(d['metadata'],finger_visualization='bare_fingers_added_pads_hidden'),
           'paired_joint_samples':d['paired_joint_samples'][-3:-1]}
        # 값 준비/갱신: c, e, replace_gripper_endpoints → out. 다음 사용: self.assertEqual(out['joints'][:5], c['joints'][:5]) 에 전달됩니다.
        out=replace_gripper_endpoints(c,e)
        self.assertEqual(out['joints'][:5],c['joints'][:5])
        self.assertEqual(c['joints'][5]['count'],3)
        # --- 반복 처리: e['paired_joint_samples']에서 항목을 하나씩 받아 row에 넣습니다. ---
        for row in e['paired_joint_samples']:
            self.assertAlmostEqual(DisplayCandidate(out).convert(row['real_pos'])[5],row['sim_rad'][5])
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → e['metadata']['finger_visualization']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        e['metadata']['finger_visualization']='teacher_added_pads'
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):replace_gripper_endpoints(c,e)

    # === 처리 단위: test_mount_diagnostic_is_local_and_preserves_joint_limits ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_mount_diagnostic_is_local_and_preserves_joint_limits(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.audit_display_mapping import diagnostic_guard
        # 값 준비/갱신: diagnostic_guard → original. 다음 사용: a = original.task.model 에 전달됩니다.
        original=diagnostic_guard();shifted=diagnostic_guard(.01,True)
        # 값 준비/갱신: original → a. 다음 사용: self.assertAlmostEqual(b.geom('table').pos[2], a.geom('table').pos[2] - 0.01) 에 전달됩니다.
        a=original.task.model;b=shifted.task.model
        # 계산 순서: a.geom('table').pos[2] 와 0.01 → 뺍니다.
        self.assertAlmostEqual(b.geom('table').pos[2],a.geom('table').pos[2]-.01)
        # 계산 순서: a.body('box').pos[2] 와 0.01 → 뺍니다.
        self.assertAlmostEqual(b.body('box').pos[2],a.body('box').pos[2]-.01)
        np.testing.assert_array_equal(a.jnt_range,b.jnt_range)
        self.assertEqual(int(b.geom('fixed_pad').contype[0]),0)
        self.assertGreater(int(a.geom('fixed_pad').contype[0]),0)
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):diagnostic_guard(-.01)

    # === 처리 단위: test_fixture_compiled_at_base_center ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_fixture_compiled_at_base_center(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.audit_display_mapping import diagnostic_guard
        # 값 준비/갱신: diagnostic_guard → guard. 다음 사용: geom = guard.task.model.geom('real_mount_fixture') 에 전달됩니다.
        guard=diagnostic_guard(.01,True,[.1,.1])
        # 값 준비/갱신: guard → geom. 다음 사용: np.testing.assert_allclose(geom.size, [0.05, 0.05, 0.005]) 에 전달됩니다.
        geom=guard.task.model.geom('real_mount_fixture')
        np.testing.assert_allclose(geom.size,[.05,.05,.005])
        np.testing.assert_allclose(geom.pos,[0,0,-.005])
        self.assertGreater(int(geom.contype[0]),0)

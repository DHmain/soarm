# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Synthetic offline fixtures only; no hardware connection or calibration claims."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from soarm.control.replay_hardware import JointMapping
from soarm.control.fit_display_mapping import DisplayCandidate
from soarm.control.control_mapping_draft import make_draft
from soarm.pick_place import MotionRejected


# === 자료형/동작 묶음: AffineControlTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class AffineControlTests(unittest.TestCase):
    # === 처리 단위: test_whole_pose_refit_preserves_other_joints_and_rejects_heldout ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_whole_pose_refit_preserves_other_joints_and_rejects_heldout(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.refit_whole_pose import refit
        from soarm.recording.initial_pose import JOINT_NAMES
        # 값 준비/갱신: JOINT_NAMES, dict, n → c. 다음 사용: out = refit(c, d, 'new-fitting.json') 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: dict(joint=n, sim_deg_per_real_unit=1.0, offset_sim_deg=0.0, observed_real_range=[-90, 90])를 계산하여 리스트에 순서대로 모읍니다.
        c=dict(scope='display_only_affine_candidate',verified=False,calibration_sha256='fixture',motor_readback_sha256='fixture',limitations=[],
               joints=[dict(joint=n,sim_deg_per_real_unit=1.,offset_sim_deg=0.,observed_real_range=[-90,90]) for n in JOINT_NAMES])
        # 값 준비/갱신: dict → d. 다음 사용: d['paired_joint_samples'].append(dict(real_pos=[x] * 6, sim_rad=np.deg2rad([0.9 * x + 2] * 6).tolist(), edited_joint_names=JOINT_NAMES[:3])) 에 전달됩니다.
        d=dict(metadata=dict(cached_calibration_sha256='fixture',motor_readback_sha256='fixture'),paired_joint_samples=[])
        # --- 반복 처리: [-20, -10, 0, 10, 20]에서 항목을 하나씩 받아 x에 넣습니다. ---
        for x in [-20,-10,0,10,20]:
            # 계산 순서: 0.9 와 x → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: 0.9 * x 와 2 → 더합니다.
            # 계산 순서: [0.9 * x + 2] 와 6 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: [x] 와 6 → 곱합니다 (배열이면 원소별 곱).
            d['paired_joint_samples'].append(dict(real_pos=[x]*6,sim_rad=np.deg2rad([.9*x+2]*6).tolist(),edited_joint_names=JOINT_NAMES[:3]))
        # 값 준비/갱신: c, d, refit → out. 다음 사용: self.assertEqual(out['joints'][3:], c['joints'][3:]) 에 전달됩니다.
        out=refit(c,d,'new-fitting.json')
        self.assertEqual(out['joints'][3:],c['joints'][3:])
        self.assertAlmostEqual(out['joints'][1]['sim_deg_per_real_unit'],.9)
        self.assertEqual(c['joints'][1]['sim_deg_per_real_unit'],1.)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → d['paired_joint_samples'][0]['purpose']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        d['paired_joint_samples'][0]['purpose']='independent_validation'
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'Held-out')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'Held-out'):refit(c,d,'bad.json')
    # === 처리 단위: test_independent_pose_evaluation_detects_residual_and_range ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_independent_pose_evaluation_detects_residual_and_range(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from soarm.control.validate_mapping_poses import evaluate
        from soarm.recording.initial_pose import JOINT_NAMES
        # 값 준비/갱신: self → data. 다음 사용: m = JointMapping(data) 에 전달됩니다.
        data=self.data();data.update(calibration_sha256='fixture',motor_readback_sha256='fixture')
        # 값 준비/갱신: JointMapping, data → m. 다음 사용: rows.append(dict(sample_id=f'heldout-{i}', purpose='independent_validation', visually_reviewed_joint_names=JOINT_NAMES, real_pos=real.tolist(), sim_rad=m.inv… 에 전달됩니다.
        m=JointMapping(data);rows=[]
        # --- 반복 처리: enumerate([-10.0, 0.0, 10.0])에서 항목을 하나씩 받아 (i, value)에 넣습니다. ---
        for i,value in enumerate([-10.,0.,10.]):
            # 값 준비/갱신: np, value → real. 다음 사용: rows.append(dict(sample_id=f'heldout-{i}', purpose='independent_validation', visually_reviewed_joint_names=JOINT_NAMES, real_pos=real.tolist(), sim_rad=m.inv… 에 전달됩니다.
            # 계산 순서: value 와 4 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: 50 와 value * 4 → 더합니다.
            real=np.r_[np.full(5,value),50+value*4]
            rows.append(dict(sample_id=f'heldout-{i}',purpose='independent_validation',
                             visually_reviewed_joint_names=JOINT_NAMES,real_pos=real.tolist(),sim_rad=m.inverse(real).tolist()))
        # 값 준비/갱신: dict, rows → doc. 다음 사용: report = evaluate(data, doc) 에 전달됩니다.
        doc=dict(metadata=dict(purpose='independent_validation',cached_calibration_sha256='fixture',motor_readback_sha256='fixture'),paired_joint_samples=rows)
        # 값 준비/갱신: data, doc, evaluate → report. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        report=evaluate(data,doc);self.assertTrue(report['passed']);self.assertFalse(report['verified_for_hardware'])
        # 값 준비/갱신: np → rows[0]['sim_rad'][0]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        rows[0]['sim_rad'][0]+=np.deg2rad(3)
        self.assertFalse(evaluate(data,doc)['joint_results'][0]['residual_passed'])
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → rows[0]['sample_id']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        rows[0]['sample_id']='training-1'
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):evaluate(data,doc)
    # === 처리 단위: data ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_affine_control_mapping.py
    def data(self):
        # --- 결과 반환: dict(mapping_type='affine_v1', robot_id='fixture', verified=False, arm_sign=[1, -1, 1, 1, -1], arm_scale=[0.9, 1.1, 1.2, 0.8, 1.05], arm_offset_deg=[2, 3, -1, 0, 4], real_min=[-…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: [180] 와 5 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [180] * 5 와 [100] → 더합니다.
        # 계산 순서: [-180] 와 5 → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: [-180] * 5 와 [0] → 더합니다.
        return dict(mapping_type='affine_v1',robot_id='fixture',verified=False,
                    arm_sign=[1,-1,1,1,-1],arm_scale=[.9,1.1,1.2,.8,1.05],
                    arm_offset_deg=[2,3,-1,0,4],real_min=[-180]*5+[0],
                    real_max=[180]*5+[100],gripper_sim_closed_open_rad=[0,1.],
                    gripper_real_closed_open=[0,100],fit_sample_ids=['training-1'])

    # === 처리 단위: test_nonunit_scales_roundtrip_with_sign_and_offset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_nonunit_scales_roundtrip_with_sign_and_offset(self):
        # 값 준비/갱신: JointMapping, self → m. 다음 사용: expected = np.r_[m.sign * m.scale * np.rad2deg(q[:5]) + m.offset, 50] 에 전달됩니다.
        m=JointMapping(self.data());q=np.array([.1,-.2,.3,-.4,.5,.5])
        # 값 준비/갱신: m, np, q → expected. 다음 사용: np.testing.assert_allclose(m.forward(q), expected) 에 전달됩니다.
        # 계산 순서: m.sign 와 m.scale → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: m.sign * m.scale 와 np.rad2deg(q[:5]) → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: m.sign * m.scale * np.rad2deg(q[:5]) 와 m.offset → 더합니다.
        expected=np.r_[m.sign*m.scale*np.rad2deg(q[:5])+m.offset,50]
        np.testing.assert_allclose(m.forward(q),expected)
        np.testing.assert_allclose(m.inverse(expected),q,atol=1e-12)

    # === 처리 단위: test_invalid_scale_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_invalid_scale_rejected(self):
        # --- 반복 처리: [[1] * 4, [1, 1, 1, 1, 0], [1, 1, 1, -1, 1], [1, 1, 1, float('nan'), 1]]에서 항목을 하나씩 받아 scale에 넣습니다. ---
        # 계산 순서: [1] 와 4 → 곱합니다 (배열이면 원소별 곱).
        for scale in [[1]*4,[1,1,1,1,0],[1,1,1,-1,1],[1,1,1,float('nan'),1]]:
            # 값 준비/갱신: self → d. 다음 사용: JointMapping(d) 에 전달됩니다.
            d=self.data();d['arm_scale']=scale
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):JointMapping(d)

    # === 처리 단위: test_limits_and_unverified_execution_still_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_limits_and_unverified_execution_still_rejected(self):
        # 값 준비/갱신: JointMapping, self → m. 다음 사용: m.forward(np.full(6, 10.0)) 에 전달됩니다.
        m=JointMapping(self.data())
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):m.forward(np.full(6,10.))
        # --- 자원 범위: self.assertRaises(MotionRejected)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(MotionRejected):m.inverse(np.full(6,1000.))
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'verified mapping')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'verified mapping'):m.require_verified('/missing','fixture')

    # === 처리 단위: test_independent_evidence_required_even_if_flag_set ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_independent_evidence_required_even_if_flag_set(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → cal. 다음 사용: d.update(verified=True, calibration_sha256=hashlib.sha256(cal.read_bytes()).hexdigest(), evidence_file=str(e)) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'cal.json' → 나눕니다.
            cal=Path(temp)/'cal.json';cal.write_text('{}');e=Path(temp)/'evidence.json'
            # 값 준비/갱신: self → d. 다음 사용: m = JointMapping(d) 에 전달됩니다.
            d=self.data();d.update(verified=True,calibration_sha256=hashlib.sha256(cal.read_bytes()).hexdigest(),evidence_file=str(e))
            # 값 준비/갱신: JointMapping, d → m. 다음 사용: rows.append(dict(sample_id=f'validation-{i}', real_pos=real.tolist(), sim_rad=m.inverse(real).tolist())) 에 전달됩니다.
            m=JointMapping(d)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → rows. 다음 사용: rows.append(dict(sample_id=f'validation-{i}', real_pos=real.tolist(), sim_rad=m.inverse(real).tolist())) 에 전달됩니다.
            rows=[]
            # --- 반복 처리: enumerate([-10.0, 0.0, 10.0])에서 항목을 하나씩 받아 (i, value)에 넣습니다. ---
            for i,value in enumerate([-10.,0.,10.]):
                # 값 준비/갱신: np, value → real. 다음 사용: rows.append(dict(sample_id=f'validation-{i}', real_pos=real.tolist(), sim_rad=m.inverse(real).tolist())) 에 전달됩니다.
                # 계산 순서: value 와 4 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: 50 와 value * 4 → 더합니다.
                real=np.r_[np.full(5,value),50+value*4]
                rows.append(dict(sample_id=f'validation-{i}',real_pos=real.tolist(),sim_rad=m.inverse(real).tolist()))
            # 값 준비/갱신: d, dict, rows → ev. 다음 사용: e.write_text(json.dumps(ev)) 에 전달됩니다.
            ev=dict(source='measured_hardware',calibration_sha256=d['calibration_sha256'],
                    scene_registration_verified=True,independent_validation=True,paired_joint_samples=rows)
            e.write_text(json.dumps(ev));m.require_verified(cal,'fixture')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → ev['independent_validation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            ev['independent_validation']=False;e.write_text(json.dumps(ev))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'independent')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'independent'):m.require_verified(cal,'fixture')
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → ev['independent_validation']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            ev['independent_validation']=True;ev['paired_joint_samples'][0]['sample_id']='training-1';e.write_text(json.dumps(ev))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'independent')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'independent'):m.require_verified(cal,'fixture')

    # === 처리 단위: test_draft_conversion_matches_display_and_cannot_execute ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_draft_conversion_matches_display_and_cannot_execute(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → names. 다음 사용: candidate = dict(scope='display_only_affine_candidate', verified=False, calibration_sha256='fixture', motor_readback_sha256='fixture', joints=[dict(joint=n, … 에 전달됩니다.
        names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
        # 값 준비/갱신: dict, enumerate, i, n, names, s, zip → candidate. 다음 사용: d = make_draft(candidate, 'fixture', ['fit1']) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. enumerate(zip(names, [1.0, -0.9, 1.1, 0.8, -1.2, 0.7]))에서 값을 꺼내 (i, (n, s))에 대입합니다.
        #   마지막: dict(joint=n, sim_deg_per_real_unit=s, offset_sim_deg=2.0, observed_real_range=[0, 100] if i == 5 else [-90, 90])를 계산하여 리스트에 순서대로 모읍니다.
        candidate=dict(scope='display_only_affine_candidate',verified=False,calibration_sha256='fixture',motor_readback_sha256='fixture',
            joints=[dict(joint=n,sim_deg_per_real_unit=s,offset_sim_deg=2.,observed_real_range=[0,100] if i==5 else [-90,90])
                    for i,(n,s) in enumerate(zip(names,[1.,-.9,1.1,.8,-1.2,.7]))])
        # 값 준비/갱신: candidate, make_draft → d. 다음 사용: self.assertFalse(d['verified']) 에 전달됩니다.
        d=make_draft(candidate,'fixture',['fit1']);m=JointMapping(d)
        # 값 준비/갱신: np → real. 다음 사용: np.testing.assert_allclose(m.inverse(real), q) 에 전달됩니다.
        real=np.array([10.,20.,-30.,40.,50.,60.]);q=DisplayCandidate(candidate).convert(real)
        np.testing.assert_allclose(m.inverse(real),q)
        np.testing.assert_allclose(m.forward(q),real)
        self.assertFalse(d['verified'])
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):m.require_verified('/missing','fixture')

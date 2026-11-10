# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from soarm.control.pose_pairs import PosePairs
from soarm.control.teleop_mujoco import preflight


# === 자료형/동작 묶음: PosePairTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PosePairTests(unittest.TestCase):
    # === 처리 단위: test_real_range_blocks_capture_even_with_valid_virtual_limits ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_real_range_blocks_capture_even_with_valid_virtual_limits(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, np, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p = PosePairs(Path(temp)/'pairs.json', {'purpose':'independent_validation'},
                          real_bounds=np.tile([-10., 10.], (6, 1)))
            # 값 준비/갱신: np → h. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            h = np.zeros((10, 6)); h[:, 1] = -11.
            # 값 준비/갱신: np → q. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            q = np.zeros(6); bounds = np.tile([-2., 2.], (6, 1))
            p.handle(67, h, q, bounds)
            # --- 반복 처리: range(49, 55)에서 항목을 하나씩 받아 key에 넣습니다. ---
            for key in range(49, 55):
                p.handle(key, h, q, bounds); p.handle(298, h, q, bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'REAL calibration range.*shoulder_lift')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError, 'REAL calibration range.*shoulder_lift'):
                p.handle(257, h, q, bounds)
            self.assertEqual(json.loads(p.path.read_text())['paired_joint_samples'], [])
            self.assertIn('OUT by 1.00', p.panel(h[-1]))

    # === 처리 단위: test_saved_span_identifies_stationary_wrist_despite_three_poses ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_saved_span_identifies_stationary_wrist_despite_three_poses(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, np, temp → p. 다음 사용: p.document['paired_joint_samples'] = [{'real_pos': [v, v, v, v, 3.0, v]} for v in (0.0, 10.0, 20.0)] 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p = PosePairs(Path(temp)/'pairs.json', {'purpose':'independent_validation'},
                          real_bounds=np.tile([-100., 100.], (6, 1)))
            # 값 준비/갱신: v → p.document['paired_joint_samples']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            # 축약 반복 풀어 읽기:
            #   1. (0.0, 10.0, 20.0)에서 값을 꺼내 v에 대입합니다.
            #   마지막: {'real_pos': [v, v, v, v, 3.0, v]}를 계산하여 리스트에 순서대로 모읍니다.
            p.document['paired_joint_samples'] = [
                {'real_pos':[v, v, v, v, 3., v]} for v in (0., 10., 20.)]
            # 값 준비/갱신: np, p → panel. 다음 사용: self.assertIn('wrist_roll: 0.00 NEED MORE', panel) 에 전달됩니다.
            panel = p.panel(np.zeros(6))
            self.assertIn('wrist_roll: 0.00 NEED MORE', panel)
            self.assertIn('Coverage incomplete', panel)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → p.document['paired_joint_samples'][-1]['real_pos'][4]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            p.document['paired_joint_samples'][-1]['real_pos'][4] = 8.
            self.assertIn('Coverage ready; run offline validator', p.panel(np.zeros(6)))

    # === 처리 단위: test_validation_requires_all_reviews_and_records_unique_ids ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_validation_requires_all_reviews_and_records_unique_ids(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{'purpose':'independent_validation'})
            # 값 준비/갱신: np → h. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'six|6 required')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'six|6 required'):p.handle(257,h,q,bounds)
            # --- 반복 처리: range(49, 55)에서 항목을 하나씩 받아 key에 넣습니다. ---
            for key in range(49,55):p.handle(key,h,q,bounds);p.handle(298,h,q,bounds)
            p.handle(297,h,q,bounds)
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):p.handle(257,h,q,bounds)
            p.handle(298,h,q,bounds);p.handle(257,h,q,bounds)
            # 값 준비/갱신: p → row. 다음 사용: self.assertEqual(row['purpose'], 'independent_validation') 에 전달됩니다.
            row=p.document['paired_joint_samples'][0]
            self.assertEqual(row['purpose'],'independent_validation')
            self.assertEqual(len(row['visually_reviewed_joint_names']),6)
            self.assertTrue(row['sample_id'])
    # === 처리 단위: test_independent_edit_required_and_confirmed_pair_persists ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_independent_edit_required_and_confirmed_pair_persists(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, history, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{})
            # 값 준비/갱신: np → history. 다음 사용: p.handle(67, history, q, bounds) 에 전달됩니다.
            history=np.tile([0,0,0,0,0,50.],(10,1));q=np.zeros(6)
            # 값 준비/갱신: np → bounds. 다음 사용: p.handle(67, history, q, bounds) 에 전달됩니다.
            bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,history,q,bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'independently')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'independently'):
                p.handle(257,history,q,bounds)
            p.handle(297,history,q,bounds)
            p.handle(257,history,q,bounds)
            # 값 준비/갱신: json, p → record. 다음 사용: self.assertEqual(len(record['paired_joint_samples']), 1) 에 전달됩니다.
            record=json.loads(p.path.read_text())
            self.assertEqual(len(record['paired_joint_samples']),1)
            self.assertAlmostEqual(record['paired_joint_samples'][0]['sim_rad'][0],np.deg2rad(.5))
            self.assertFalse(record['verified'])
            self.assertFalse(record['scene_registration_verified'])
            # 값 준비/갱신: record → sample. 다음 사용: self.assertEqual(sample['selected_joint_name'], 'shoulder_pan') 에 전달됩니다.
            sample=record['paired_joint_samples'][0]
            self.assertEqual(sample['selected_joint_name'],'shoulder_pan')
            self.assertEqual(sample['selected_joint_index'],1)
            self.assertEqual(sample['edited_joint_names'],['shoulder_pan'])
            self.assertIn('joint pairs 1 | total 1',p.panel())
            self.assertAlmostEqual(sample['adjustment_rad'][0],np.deg2rad(.5))

    # === 처리 단위: test_actual_movement_after_capture_prevents_save ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_actual_movement_after_capture_prevents_save(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{});h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds);p.handle(297,h,q,bounds);h[-1,0]=2
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'moved')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'moved'):
                p.handle(257,h,q,bounds)
            self.assertEqual(p.document['paired_joint_samples'],[])

    # === 처리 단위: test_measurement_cannot_enable_motor_control ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_measurement_cannot_enable_motor_control(self):
        # 값 준비/갱신: Path, SimpleNamespace → args. 다음 사용: preflight(args) 에 전달됩니다.
        args=SimpleNamespace(pose_pairs=Path('unused'),execute=True,follower_only=True,display_alignment=Path('a'))
        # --- 자원 범위: self.assertRaisesRegex(ValueError, 'pose-pairs')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(ValueError,'pose-pairs'):
            preflight(args)

    # === 처리 단위: test_camera_shortcut_does_not_edit_and_f7_decreases ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_camera_shortcut_does_not_edit_and_f7_decreases(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{})
            # 값 준비/갱신: np → h. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds)
            p.handle(81,h,q,bounds)
            p.handle(69,h,q,bounds)
            np.testing.assert_array_equal(p.sim,q)
            self.assertFalse(p.edited)
            p.handle(296,h,q,bounds)
            self.assertAlmostEqual(p.sim[0],np.deg2rad(-.5))

    # === 처리 단위: test_other_joint_outside_allows_edit_but_blocks_save_until_repaired ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_other_joint_outside_allows_edit_but_blocks_save_until_repaired(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{})
            # 값 준비/갱신: np → h. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            h=np.zeros((10,6));q=np.zeros(6);q[1]=np.deg2rad(-101.)
            # 값 준비/갱신: np → bounds. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            bounds=np.tile(np.deg2rad([-100.,100.]),(6,1))
            p.handle(67,h,q,bounds);p.handle(51,h,q,bounds)
            p.handle(297,h,q,bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'shoulder_lift')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'shoulder_lift'):
                p.handle(257,h,q,bounds)
            p.handle(50,h,q,bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'reverse')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'reverse'):
                p.handle(296,h,q,bounds)
            # --- 반복 처리: range(3)에서 항목을 하나씩 받아 _에 넣습니다. ---
            for _ in range(3):p.handle(297,h,q,bounds)
            p.handle(257,h,q,bounds)
            self.assertEqual(len(p.document['paired_joint_samples']),1)

    # === 처리 단위: test_unedited_selected_joint_cannot_mislabel_capture ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_unedited_selected_joint_cannot_mislabel_capture(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, PosePairs, temp → p. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            # 계산 순서: Path(temp) 와 'pairs.json' → 나눕니다.
            p=PosePairs(Path(temp)/'pairs.json',{})
            # 값 준비/갱신: np → h. 다음 사용: p.handle(67, h, q, bounds) 에 전달됩니다.
            h=np.zeros((10,6));q=np.zeros(6);bounds=np.tile([-2.,2.],(6,1))
            p.handle(67,h,q,bounds);p.handle(297,h,q,bounds)
            p.handle(50,h,q,bounds)
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'not adjusted')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'not adjusted'):
                p.handle(257,h,q,bounds)
            p.handle(297,h,q,bounds);p.handle(257,h,q,bounds)
            # 값 준비/갱신: p → sample. 다음 사용: self.assertEqual(sample['selected_joint_name'], 'shoulder_lift') 에 전달됩니다.
            sample=p.document['paired_joint_samples'][0]
            self.assertEqual(sample['selected_joint_name'],'shoulder_lift')
            self.assertEqual(sample['edited_joint_names'],['shoulder_pan','shoulder_lift'])

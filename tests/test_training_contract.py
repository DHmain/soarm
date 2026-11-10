# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Data-split and input-contract checks for the new ACT entry point."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import sys
import tempfile
import unittest
# 계산 순서: Path(__file__).resolve().parents[1] 와 'src' → 나눕니다.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.train_act import split_episodes,validate_contract,train_stats

# === 자료형/동작 묶음: TrainingContract; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class TrainingContract(unittest.TestCase):
    # === 처리 단위: test_split_is_reproducible_and_has_no_episode_leakage ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_split_is_reproducible_and_has_no_episode_leakage(self):
        # 값 준비/갱신: split_episodes → (train, val). 다음 사용: self.assertEqual((train, val), split_episodes(10, 101)) 에 전달됩니다.
        train,val=split_episodes(10,101)
        self.assertEqual((train,val),split_episodes(10,101))
        self.assertFalse(set(train)&set(val))
        self.assertEqual(set(train)|set(val),set(range(10)))
        self.assertEqual(len(val),2)

    # === 처리 단위: test_one_episode_cannot_train_and_validate ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_one_episode_cannot_train_and_validate(self):
        # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(ValueError):split_episodes(1,101)

    # === 처리 단위: test_unverified_or_privileged_inputs_are_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_unverified_or_privileged_inputs_are_rejected(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: validate_contract(root) 에 전달됩니다.
            root=Path(temp)
            # --- 자원 범위: self.assertRaises(ValueError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaises(ValueError):validate_contract(root)
            # 계산 순서: root 와 'training_contract.json' → 나눕니다.
            (root/'training_contract.json').write_text(json.dumps({'schema_version':1,'fps':30,'perception_source':'ground_truth'}))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'perception_source')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'perception_source'):validate_contract(root)

    # === 처리 단위: test_missing_validation_evidence_is_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_missing_validation_evidence_is_rejected(self):
        # --- 자원 범위: tempfile.TemporaryDirectory()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with tempfile.TemporaryDirectory() as temp:
            # 값 준비/갱신: Path, temp → root. 다음 사용: (root / 'training_contract.json').write_text(json.dumps(c)) 에 전달됩니다.
            root=Path(temp)
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → c. 다음 사용: (root / 'training_contract.json').write_text(json.dumps(c)) 에 전달됩니다.
            c={'schema_version':1,'fps':30,'perception_source':'image_estimates','box_pose_source':'front_image_estimate',
               'synchronization_verified':True,'action_semantics':'joint_position_targets_next_control_interval',
               'units':'arm_rad_gripper_rad','environment_feature_names':['x'],'validation_report':'missing.json'}
            # 계산 순서: root 와 'training_contract.json' → 나눕니다.
            (root/'training_contract.json').write_text(json.dumps(c))
            # --- 자원 범위: self.assertRaisesRegex(ValueError, 'report')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.assertRaisesRegex(ValueError,'report'):validate_contract(root)

    # === 처리 단위: test_normalization_uses_only_supplied_training_rows ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_normalization_uses_only_supplied_training_rows(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from datasets import Dataset
        from lerobot.configs import FeatureType,PolicyFeature
        # === 자료형/동작 묶음: LocalTrainingData; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
        class LocalTrainingData:
            # 값 준비/갱신: Dataset → hf_dataset. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            hf_dataset=Dataset.from_dict({'observation.state':[[0.,2.],[2.,4.]]})
        # 값 준비/갱신: FeatureType, LocalTrainingData, PolicyFeature, train_stats → stats. 다음 사용: self.assertEqual(stats['observation.state']['mean'].tolist(), [1.0, 3.0]) 에 전달됩니다.
        stats=train_stats(LocalTrainingData(),{'observation.state':PolicyFeature(FeatureType.STATE,(2,))})
        self.assertEqual(stats['observation.state']['mean'].tolist(),[1.,3.])
        self.assertEqual(stats['observation.state']['std'].tolist(),[1.,1.])

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()

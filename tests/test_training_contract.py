"""Data-split and input-contract checks for the new ACT entry point."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soarm.training.train_act import split_episodes,validate_contract,train_stats

class TrainingContract(unittest.TestCase):
    def test_split_is_reproducible_and_has_no_episode_leakage(self):
        train,val=split_episodes(10,101)
        self.assertEqual((train,val),split_episodes(10,101))
        self.assertFalse(set(train)&set(val))
        self.assertEqual(set(train)|set(val),set(range(10)))
        self.assertEqual(len(val),2)

    def test_one_episode_cannot_train_and_validate(self):
        with self.assertRaises(ValueError):split_episodes(1,101)

    def test_unverified_or_privileged_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises(ValueError):validate_contract(root)
            (root/'training_contract.json').write_text(json.dumps({'schema_version':1,'fps':30,'perception_source':'ground_truth'}))
            with self.assertRaisesRegex(ValueError,'perception_source'):validate_contract(root)

    def test_missing_validation_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            c={'schema_version':1,'fps':30,'perception_source':'image_estimates','box_pose_source':'front_image_estimate',
               'synchronization_verified':True,'action_semantics':'joint_position_targets_next_control_interval',
               'units':'arm_rad_gripper_rad','environment_feature_names':['x'],'validation_report':'missing.json'}
            (root/'training_contract.json').write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'report'):validate_contract(root)

    def test_normalization_uses_only_supplied_training_rows(self):
        from datasets import Dataset
        from lerobot.configs import FeatureType,PolicyFeature
        class LocalTrainingData:
            hf_dataset=Dataset.from_dict({'observation.state':[[0.,2.],[2.,4.]]})
        stats=train_stats(LocalTrainingData(),{'observation.state':PolicyFeature(FeatureType.STATE,(2,))})
        self.assertEqual(stats['observation.state']['mean'].tolist(),[1.,3.])
        self.assertEqual(stats['observation.state']['std'].tolist(),[1.,1.])

if __name__=='__main__':unittest.main()

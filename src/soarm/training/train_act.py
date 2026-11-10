# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""GPU-only ACT offline training on a validated local dual-camera LeRobotDataset.

Requires action episodes from a separately validated vision-driven collector.
It does not generate episodes, execute a policy, or move any hardware.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import datetime
import json
import os
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT,require_cuda


# === 처리 단위: split_episodes ===
# 입력: total, seed
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py, tests/test_training_contract.py
def split_episodes(total,seed):
    # --- 조건 분기: total < 2를 만족할 때 아래 블록을 실행합니다. ---
    if total<2:raise ValueError('At least two episodes are needed for episode-level train/validation separation')
    # 값 준비/갱신: list, range, total → ids. 다음 사용: return (sorted(ids[validation_count:]), sorted(ids[:validation_count])) 에 전달됩니다.
    ids=list(range(total));random.Random(seed).shuffle(ids)
    # 값 준비/갱신: max, round, total → validation_count. 다음 사용: return (sorted(ids[validation_count:]), sorted(ids[:validation_count])) 에 전달됩니다.
    # 계산 순서: total 와 0.2 → 곱합니다 (배열이면 원소별 곱).
    validation_count=max(1,round(total*.2))
    # --- 결과 반환: (sorted(ids[validation_count:]), sorted(ids[:validation_count]))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return sorted(ids[validation_count:]),sorted(ids[:validation_count])


# === 처리 단위: validate_contract ===
# 입력: root
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py, tests/test_training_contract.py
def validate_contract(root):
    # 값 준비/갱신: root → path. 다음 사용: if not path.is_file(): 에 전달됩니다.
    # 계산 순서: root 와 'training_contract.json' → 나눕니다.
    path=root/'training_contract.json'
    # --- 조건 분기: not path.is_file()를 만족할 때 아래 블록을 실행합니다. ---
    if not path.is_file():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Missing training_contract.json; validate the vision-driven action dataset before ACT training')
    # 값 준비/갱신: json, path → c. 다음 사용: if c.get(key) != value: 에 전달됩니다.
    c=json.loads(path.read_text())
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → expected. 다음 사용: for key, value in expected.items(): 에 전달됩니다.
    expected={'schema_version':1,'fps':30,'perception_source':'image_estimates',
              'box_pose_source':'front_image_estimate','synchronization_verified':True,
              'action_semantics':'joint_position_targets_next_control_interval',
              'units':'arm_rad_gripper_rad'}
    # --- 반복 처리: expected.items()에서 항목을 하나씩 받아 (key, value)에 넣습니다. ---
    for key,value in expected.items():
        # --- 조건 분기: c.get(key) != value를 만족할 때 아래 블록을 실행합니다. ---
        if c.get(key)!=value:raise ValueError(f'Dataset contract {key} must be {value!r}')
    # --- 조건 분기: not c.get('environment_feature_names')를 만족할 때 아래 블록을 실행합니다. ---
    if not c.get('environment_feature_names'):raise ValueError('Environment feature names/order must be recorded')
    # 값 준비/갱신: c → evidence. 다음 사용: if not evidence or not (root / evidence).is_file(): 에 전달됩니다.
    evidence=c.get('validation_report')
    # --- 조건 분기: not evidence or not (root / evidence).is_file()를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: root 와 evidence → 나눕니다.
    if not evidence or not (root/evidence).is_file():raise ValueError('A dataset synchronization validation report is required')
    # --- 결과 반환: c를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return c


# === 처리 단위: train_stats ===
# 입력: dataset, features
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py, tests/test_training_contract.py
def train_stats(dataset,features):
    # Train-episode tabular features only; no validation statistics leakage.
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import numpy as np
    import torch
    from lerobot.configs import FeatureType
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → stats. 다음 사용: stats[key] = {'mean': torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1), 'std': torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)} 에 전달됩니다.
    stats={}
    # --- 반복 처리: features.items()에서 항목을 하나씩 받아 (key, ft)에 넣습니다. ---
    for key,ft in features.items():
        # --- 조건 분기: ft.type is FeatureType.VISUAL를 만족할 때 아래 블록을 실행합니다. ---
        if ft.type is FeatureType.VISUAL:
            # Fixed RGB/ImageNet convention, independent of either split's pixels.
            # 값 준비/갱신: torch → stats[key]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            stats[key]={'mean':torch.tensor([.485,.456,.406]).reshape(3,1,1),
                        'std':torch.tensor([.229,.224,.225]).reshape(3,1,1)}
        else:
            # 값 준비/갱신: dataset, key, np → values. 다음 사용: if not np.isfinite(values).all(): 에 전달됩니다.
            values=np.asarray(dataset.hf_dataset.select_columns([key]).with_format('numpy')[key],dtype=np.float32)
            # --- 조건 분기: not np.isfinite(values).all()를 만족할 때 아래 블록을 실행합니다. ---
            if not np.isfinite(values).all():raise ValueError(f'Nonfinite training values: {key}')
            # 값 준비/갱신: np, torch, values → stats[key]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            stats[key]={'mean':torch.from_numpy(values.mean(0)),
                        'std':torch.from_numpy(np.maximum(values.std(0),1e-5))}
    # --- 결과 반환: stats를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return stats


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → p. 다음 사용: p.add_argument('--root', type=Path, required=True, help='Existing local LeRobot action dataset, NOT the YOLO image directory') 에 전달됩니다.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Existing local LeRobot action dataset, NOT the YOLO image directory')
    p.add_argument('--repo-id',required=True,help='Local dataset identity written by the collector')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--chunk-size',type=int,default=16)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--run-name')
    # 값 준비/갱신: p → a. 다음 사용: a.root = a.root.resolve() 에 전달됩니다.
    a=p.parse_args()
    # 값 준비/갱신: a → a.root. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    a.root=a.root.resolve()
    # --- 조건 분기: not (a.root / 'meta/info.json').is_file()를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: a.root 와 'meta/info.json' → 나눕니다.
    if not (a.root/'meta/info.json').is_file():p.error('Local action dataset is missing. Complete vision-driven episode collection first.')
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:contract=validate_contract(a.root)
    except ValueError as e:p.error(str(e))
    # --- 조건 분기: min(a.steps, a.batch, a.chunk_size) < 1를 만족할 때 아래 블록을 실행합니다. ---
    if min(a.steps,a.batch,a.chunk_size)<1:p.error('steps, batch and chunk-size must be positive')
    # 값 준비/갱신: require_cuda → device. 다음 사용: cfg = ACTConfig(input_features={k: v for k, v in features.items() if k != 'action'}, output_features={'action': features['action']}, device=str(device), chun… 에 전달됩니다.
    device=require_cuda()
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → os.environ['HF_HUB_OFFLINE']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    os.environ['HF_HUB_OFFLINE']='1'
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from lerobot.configs import FeatureType,NormalizationMode
    from lerobot.datasets import LeRobotDataset,LeRobotDatasetMetadata
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act import ACTConfig,ACTPolicy
    from lerobot.utils.feature_utils import dataset_to_policy_features
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    # 값 준비/갱신: LeRobotDatasetMetadata, a → meta. 다음 사용: missing = set(required) - set(meta.features) 에 전달됩니다.
    meta=LeRobotDatasetMetadata(a.repo_id,root=a.root)
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → required. 다음 사용: missing = set(required) - set(meta.features) 에 전달됩니다.
    required=['observation.images.front','observation.images.wrist','observation.state','observation.environment_state','action']
    # 값 준비/갱신: meta, required, set → missing. 다음 사용: if missing: 에 전달됩니다.
    # 계산 순서: set(required) 와 set(meta.features) → 뺍니다.
    missing=set(required)-set(meta.features)
    # --- 조건 분기: missing를 만족할 때 아래 블록을 실행합니다. ---
    if missing:p.error(f'Missing dataset features: {sorted(missing)}')
    # --- 조건 분기: meta.fps != 30를 만족할 때 아래 블록을 실행합니다. ---
    if meta.fps!=30:p.error('This recording contract requires 30 fps')
    # 값 준비/갱신: dataset_to_policy_features, k, meta, required, v → features. 다음 사용: if features['observation.state'].shape != (6,) or features['action'].shape != (6,): 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. dataset_to_policy_features(meta.features).items()에서 값을 꺼내 (k, v)에 대입합니다.
    #      k in required가 참인 항목만 남깁니다.
    #   마지막: k를 키, v를 값으로 딕셔너리에 저장합니다.
    features={k:v for k,v in dataset_to_policy_features(meta.features).items() if k in required}
    # --- 조건 분기: features['observation.state'].shape != (6,) or features['action'].shape != (6,)를 만족할 때 아래 블록을 실행합니다. ---
    if features['observation.state'].shape!=(6,) or features['action'].shape!=(6,):p.error('Expected 5 arm joints plus gripper, fixed order')
    # --- 조건 분기: tuple(features['observation.images.front'].shape) != tuple(features['observation.images.wrist'].shape)를 만족할 때 아래 블록을 실행합니다. ---
    if tuple(features['observation.images.front'].shape)!=tuple(features['observation.images.wrist'].shape):p.error('ACT requires matching camera tensor shapes')
    # --- 조건 분기: features['observation.environment_state'].shape != (len(contract['environment_feature_names']),)를 만족할 때 아래 블록을 실행합니다. ---
    if features['observation.environment_state'].shape!=(len(contract['environment_feature_names']),):p.error('Environment feature name count does not match dataset shape')
    # 값 준비/갱신: a, meta, split_episodes → (train_ids, val_ids). 다음 사용: train = LeRobotDataset(a.repo_id, root=a.root, episodes=train_ids, delta_timestamps=deltas, video_backend='pyav') 에 전달됩니다.
    train_ids,val_ids=split_episodes(meta.total_episodes,a.seed)
    # 값 준비/갱신: ACTConfig, NormalizationMode, a, device, features, k, str, v → cfg. 다음 사용: pre, post = make_pre_post_processors(cfg, dataset_stats=stats) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. features.items()에서 값을 꺼내 (k, v)에 대입합니다.
    #      k != 'action'가 참인 항목만 남깁니다.
    #   마지막: k를 키, v를 값으로 딕셔너리에 저장합니다.
    cfg=ACTConfig(input_features={k:v for k,v in features.items() if k!='action'},
                  output_features={'action':features['action']},device=str(device),
                  chunk_size=a.chunk_size,n_action_steps=1,pretrained_backbone_weights=None,
                  dim_model=128,n_heads=4,dim_feedforward=512,n_encoder_layers=2,n_decoder_layers=1,
                  latent_dim=16,n_vae_encoder_layers=2,kl_weight=1.,
                  normalization_mapping={'VISUAL':NormalizationMode.MEAN_STD,'STATE':NormalizationMode.MEAN_STD,
                                         'ENV':NormalizationMode.MEAN_STD,'ACTION':NormalizationMode.MEAN_STD})
    # 값 준비/갱신: a, i, meta, range → deltas. 다음 사용: train = LeRobotDataset(a.repo_id, root=a.root, episodes=train_ids, delta_timestamps=deltas, video_backend='pyav') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. range(a.chunk_size)에서 값을 꺼내 i에 대입합니다.
    #   마지막: i / meta.fps를 계산하여 리스트에 순서대로 모읍니다.
    # 계산 순서: i 와 meta.fps → 나눕니다.
    deltas={'action':[i/meta.fps for i in range(a.chunk_size)]}
    # 값 준비/갱신: LeRobotDataset, a, deltas, train_ids → train. 다음 사용: stats = train_stats(train, features) 에 전달됩니다.
    train=LeRobotDataset(a.repo_id,root=a.root,episodes=train_ids,delta_timestamps=deltas,video_backend='pyav')
    # 값 준비/갱신: LeRobotDataset, a, deltas, val_ids → val. 다음 사용: vloader = DataLoader(val, batch_size=a.batch, shuffle=False, num_workers=0) 에 전달됩니다.
    val=LeRobotDataset(a.repo_id,root=a.root,episodes=val_ids,delta_timestamps=deltas,video_backend='pyav')
    # 값 준비/갱신: features, train, train_stats → stats. 다음 사용: pre, post = make_pre_post_processors(cfg, dataset_stats=stats) 에 전달됩니다.
    stats=train_stats(train,features)
    # 값 준비/갱신: cfg, make_pre_post_processors, stats → (pre, post). 다음 사용: pre.save_pretrained(folder) 에 전달됩니다.
    pre,post=make_pre_post_processors(cfg,dataset_stats=stats)
    # 값 준비/갱신: ACTPolicy, cfg, device → policy. 다음 사용: optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0001, weight_decay=0.0001) 에 전달됩니다.
    policy=ACTPolicy(cfg).to(device)
    # 값 준비/갱신: policy, torch → optimizer. 다음 사용: torch.save({'step': step, 'optimizer': optimizer.state_dict()}, folder / 'optimizer_state.pt') 에 전달됩니다.
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
    # 값 준비/갱신: DataLoader, a, train → loader. 다음 사용: iterator = iter(loader) 에 전달됩니다.
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=0,drop_last=False)
    # 값 준비/갱신: DataLoader, a, val → vloader. 다음 사용: for i, vbatch in enumerate(vloader): 에 전달됩니다.
    vloader=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=0)
    # 값 준비/갱신: a, datetime → name. 다음 사용: out = ROOT / 'artifacts/training' / name 에 전달됩니다.
    name=a.run_name or datetime.datetime.now().strftime('act_cube_box_%Y%m%d_%H%M%S')
    # 값 준비/갱신: ROOT, name → out. 다음 사용: out.mkdir(parents=True, exist_ok=False) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/training' → 나눕니다.
    # 계산 순서: ROOT / 'artifacts/training' 와 name → 나눕니다.
    out=ROOT/'artifacts/training'/name
    out.mkdir(parents=True,exist_ok=False)
    # 값 준비/갱신: a, contract, device, str, torch, train_ids, val_ids → report. 다음 사용: (out / 'run.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
    report={'status':'running','dataset':str(a.root),'repo_id':a.repo_id,'seed':a.seed,
            'train_episodes':train_ids,'validation_episodes':val_ids,'steps_requested':a.steps,
            'device':str(device),'gpu':torch.cuda.get_device_name(0),'chunk_size':a.chunk_size,
            'visual_initialization':'random ResNet18, not pretrained','contract':contract,
            'statistics':'train episode tabular only; fixed RGB normalization',
            'limitations':['Offline validation only; no closed-loop policy success claim','No hardware IO or Hub publishing']}
    # === 처리 단위: save_report ===
    # 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py
    def save_report():(out/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    # === 처리 단위: checkpoint ===
    # 입력: folder
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py
    def checkpoint(folder):
        policy.save_pretrained(folder);pre.save_pretrained(folder);post.save_pretrained(folder)
        # 계산 순서: folder 와 'optimizer_state.pt' → 나눕니다.
        torch.save({'step':step,'optimizer':optimizer.state_dict()},folder/'optimizer_state.pt')
    # === 처리 단위: update_context ===
    # 입력: status
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/training/train_act.py, src/soarm/training/train_yolo.py
    def update_context(status):
        # 값 준비/갱신: ROOT → plan_path. 다음 사용: plan = json.loads(plan_path.read_text()) 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/training_plan.json' → 나눕니다.
        plan_path=ROOT/'context/training_plan.json'
        # 값 준비/갱신: json, plan_path → plan. 다음 사용: for phase in plan['phases']: 에 전달됩니다.
        plan=json.loads(plan_path.read_text());plan['active_phase']='V08';plan['status']='act_training_'+status
        # --- 반복 처리: plan['phases']에서 항목을 하나씩 받아 phase에 넣습니다. ---
        for phase in plan['phases']:
            # --- 조건 분기: phase['id'] == 'V08'를 만족할 때 아래 블록을 실행합니다. ---
            if phase['id']=='V08':
                # 값 준비/갱신: status → phase['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                phase['status']='in_progress' if status=='running' else 'implemented_unverified'
                # 값 준비/갱신: ROOT, out, str → phase['evidence']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                # 계산 순서: out 와 'run.json' → 나눕니다.
                phase['evidence']=[str((out/'run.json').relative_to(ROOT))]
                # 값 준비/갱신: report, status → phase['unresolved']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                phase['unresolved']=['Guarded closed-loop rollout evaluation is still required'] if status=='completed' else [report.get('error','Offline ACT training in progress')]
        # 계산 순서: json.dumps(plan, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
        plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
        # 값 준비/갱신: ROOT → state_path. 다음 사용: state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
        # 계산 순서: ROOT 와 'context/state.json' → 나눕니다.
        state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
        # 값 준비/갱신: status → state['current_stage']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['current_stage']='V08_act_training_'+status
        # 값 준비/갱신: ROOT, out, str → state['training_extension']['latest_act_run']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: out 와 'run.json' → 나눕니다.
        state['training_extension']['latest_act_run']=str((out/'run.json').relative_to(ROOT))
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → state['collection_boundary']['training_started']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        state['collection_boundary']['training_started']=True
        # 계산 순서: json.dumps(state, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    save_report();update_context('running');step=0;best=float('inf');iterator=iter(loader)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        # --- 자원 범위: (out / 'metrics.jsonl').open('a')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        # 계산 순서: out 와 'metrics.jsonl' → 나눕니다.
        with (out/'metrics.jsonl').open('a') as log:
            # --- 반복 조건: step < a.steps가 참인 동안 실행합니다. ---
            while step<a.steps:
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:batch=next(iterator)
                except StopIteration:iterator=iter(loader);batch=next(iterator)
                policy.train();loss,parts=policy(pre(batch))
                # --- 조건 분기: not torch.isfinite(loss)를 만족할 때 아래 블록을 실행합니다. ---
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
                optimizer.step();step+=1
                # 값 준비/갱신: float, loss, parts, step → record. 다음 사용: record['validation_loss'] = sum(values) / len(values) 에 전달됩니다.
                record={'step':step,'train_loss':float(loss.detach()),**parts}
                # --- 조건 분기: step == 1 or step % 50 == 0 or step == a.steps를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: step 와 50 → 나머지를 구합니다.
                if step==1 or step%50==0 or step==a.steps:
                    policy.eval();values=[]
                    # --- 자원 범위: torch.no_grad()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                    with torch.no_grad():
                        # --- 반복 처리: enumerate(vloader)에서 항목을 하나씩 받아 (i, vbatch)에 넣습니다. ---
                        for i,vbatch in enumerate(vloader):
                            # 값 준비/갱신: policy, pre, vbatch → (vl, _). 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                            vl,_=policy(pre(vbatch));values.append(float(vl))
                            # --- 조건 분기: i >= 19를 만족할 때 아래 블록을 실행합니다. ---
                            if i>=19:break
                    # 값 준비/갱신: len, sum, values → record['validation_loss']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    # 계산 순서: sum(values) 와 len(values) → 나눕니다.
                    record['validation_loss']=sum(values)/len(values)
                    # --- 조건 분기: not np.isfinite(record['validation_loss'])를 만족할 때 아래 블록을 실행합니다. ---
                    if not np.isfinite(record['validation_loss']):raise RuntimeError('Nonfinite validation loss')
                    # --- 조건 분기: record['validation_loss'] < best를 만족할 때 아래 블록을 실행합니다. ---
                    if record['validation_loss']<best:
                        # 값 준비/갱신: record → best. 다음 사용: report.update(status='completed', steps_completed=step, best_validation_loss=best, checkpoint_reload_verified=True, output_shape=list(prediction.shape)) 에 전달됩니다.
                        best=record['validation_loss'];checkpoint(out/'best')
                    print(json.dumps(record),flush=True)
                # 계산 순서: json.dumps(record) 와 '\n' → 더합니다.
                log.write(json.dumps(record)+'\n');log.flush()
                # --- 조건 분기: step % 250 == 0를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: step 와 250 → 나머지를 구합니다.
                if step%250==0:checkpoint(out/'last')
        # 계산 순서: out 와 'last' → 나눕니다.
        checkpoint(out/'last')
        # 값 준비/갱신: ACTPolicy, device, out → reloaded. 다음 사용: reloaded.eval() 에 전달됩니다.
        # 계산 순서: out 와 'best' → 나눕니다.
        reloaded=ACTPolicy.from_pretrained(out/'best').to(device)
        reloaded.eval()
        # --- 자원 범위: torch.no_grad()를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with torch.no_grad():prediction=reloaded.predict_action_chunk(pre(next(iter(vloader))))
        # --- 조건 분기: not torch.isfinite(prediction).all()를 만족할 때 아래 블록을 실행합니다. ---
        if not torch.isfinite(prediction).all():raise RuntimeError('Reloaded ACT checkpoint produced nonfinite output')
        report.update(status='completed',steps_completed=step,best_validation_loss=best,
                      checkpoint_reload_verified=True,output_shape=list(prediction.shape))
        save_report();update_context('completed')
        # 계산 순서: out 와 'run.json' → 나눕니다.
        # 계산 순서: out 와 'best' → 나눕니다.
        # 계산 순서: json.dumps({'run': str(out.relative_to(ROOT)), 'checkpoint': str((out / 'best').relative_to(ROOT)), 'report': str((out / 'run.json').relative_to(ROOT))}, indent=2) 와 '\n' → 더합니다.
        # 계산 순서: ROOT 와 'artifacts/training/latest_act.json' → 나눕니다.
        (ROOT/'artifacts/training/latest_act.json').write_text(json.dumps({'run':str(out.relative_to(ROOT)),
             'checkpoint':str((out/'best').relative_to(ROOT)),'report':str((out/'run.json').relative_to(ROOT))},indent=2)+'\n')
    except BaseException as e:
        report.update(status='failed',steps_completed=step,error=f'{type(e).__name__}: {e}');save_report();update_context('failed');raise

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

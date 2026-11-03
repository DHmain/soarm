"""GPU-only ACT offline training on a validated local dual-camera LeRobotDataset.

Requires action episodes from a separately validated vision-driven collector.
It does not generate episodes, execute a policy, or move any hardware.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT,require_cuda


def split_episodes(total,seed):
    if total<2:raise ValueError('At least two episodes are needed for episode-level train/validation separation')
    ids=list(range(total));random.Random(seed).shuffle(ids)
    validation_count=max(1,round(total*.2))
    return sorted(ids[validation_count:]),sorted(ids[:validation_count])


def validate_contract(root):
    path=root/'training_contract.json'
    if not path.is_file():
        raise ValueError('Missing training_contract.json; validate the vision-driven action dataset before ACT training')
    c=json.loads(path.read_text())
    expected={'schema_version':1,'fps':30,'perception_source':'image_estimates',
              'box_pose_source':'front_image_estimate','synchronization_verified':True,
              'action_semantics':'joint_position_targets_next_control_interval',
              'units':'arm_rad_gripper_rad'}
    for key,value in expected.items():
        if c.get(key)!=value:raise ValueError(f'Dataset contract {key} must be {value!r}')
    if not c.get('environment_feature_names'):raise ValueError('Environment feature names/order must be recorded')
    evidence=c.get('validation_report')
    if not evidence or not (root/evidence).is_file():raise ValueError('A dataset synchronization validation report is required')
    return c


def train_stats(dataset,features):
    # Train-episode tabular features only; no validation statistics leakage.
    import numpy as np
    import torch
    from lerobot.configs import FeatureType
    stats={}
    for key,ft in features.items():
        if ft.type is FeatureType.VISUAL:
            # Fixed RGB/ImageNet convention, independent of either split's pixels.
            stats[key]={'mean':torch.tensor([.485,.456,.406]).reshape(3,1,1),
                        'std':torch.tensor([.229,.224,.225]).reshape(3,1,1)}
        else:
            values=np.asarray(dataset.hf_dataset.select_columns([key]).with_format('numpy')[key],dtype=np.float32)
            if not np.isfinite(values).all():raise ValueError(f'Nonfinite training values: {key}')
            stats[key]={'mean':torch.from_numpy(values.mean(0)),
                        'std':torch.from_numpy(np.maximum(values.std(0),1e-5))}
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Existing local LeRobot action dataset, NOT the YOLO image directory')
    p.add_argument('--repo-id',required=True,help='Local dataset identity written by the collector')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--chunk-size',type=int,default=16)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--run-name')
    a=p.parse_args()
    a.root=a.root.resolve()
    if not (a.root/'meta/info.json').is_file():p.error('Local action dataset is missing. Complete vision-driven episode collection first.')
    try:contract=validate_contract(a.root)
    except ValueError as e:p.error(str(e))
    if min(a.steps,a.batch,a.chunk_size)<1:p.error('steps, batch and chunk-size must be positive')
    device=require_cuda()
    os.environ['HF_HUB_OFFLINE']='1'
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from lerobot.configs import FeatureType,NormalizationMode
    from lerobot.datasets import LeRobotDataset,LeRobotDatasetMetadata
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act import ACTConfig,ACTPolicy
    from lerobot.utils.feature_utils import dataset_to_policy_features
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    meta=LeRobotDatasetMetadata(a.repo_id,root=a.root)
    required=['observation.images.front','observation.images.wrist','observation.state','observation.environment_state','action']
    missing=set(required)-set(meta.features)
    if missing:p.error(f'Missing dataset features: {sorted(missing)}')
    if meta.fps!=30:p.error('This recording contract requires 30 fps')
    features={k:v for k,v in dataset_to_policy_features(meta.features).items() if k in required}
    if features['observation.state'].shape!=(6,) or features['action'].shape!=(6,):p.error('Expected 5 arm joints plus gripper, fixed order')
    if tuple(features['observation.images.front'].shape)!=tuple(features['observation.images.wrist'].shape):p.error('ACT requires matching camera tensor shapes')
    if features['observation.environment_state'].shape!=(len(contract['environment_feature_names']),):p.error('Environment feature name count does not match dataset shape')
    train_ids,val_ids=split_episodes(meta.total_episodes,a.seed)
    cfg=ACTConfig(input_features={k:v for k,v in features.items() if k!='action'},
                  output_features={'action':features['action']},device=str(device),
                  chunk_size=a.chunk_size,n_action_steps=1,pretrained_backbone_weights=None,
                  dim_model=128,n_heads=4,dim_feedforward=512,n_encoder_layers=2,n_decoder_layers=1,
                  latent_dim=16,n_vae_encoder_layers=2,kl_weight=1.,
                  normalization_mapping={'VISUAL':NormalizationMode.MEAN_STD,'STATE':NormalizationMode.MEAN_STD,
                                         'ENV':NormalizationMode.MEAN_STD,'ACTION':NormalizationMode.MEAN_STD})
    deltas={'action':[i/meta.fps for i in range(a.chunk_size)]}
    train=LeRobotDataset(a.repo_id,root=a.root,episodes=train_ids,delta_timestamps=deltas,video_backend='pyav')
    val=LeRobotDataset(a.repo_id,root=a.root,episodes=val_ids,delta_timestamps=deltas,video_backend='pyav')
    stats=train_stats(train,features)
    pre,post=make_pre_post_processors(cfg,dataset_stats=stats)
    policy=ACTPolicy(cfg).to(device)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=0,drop_last=False)
    vloader=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=0)
    name=a.run_name or datetime.datetime.now().strftime('act_cube_box_%Y%m%d_%H%M%S')
    out=ROOT/'artifacts/training'/name
    out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','dataset':str(a.root),'repo_id':a.repo_id,'seed':a.seed,
            'train_episodes':train_ids,'validation_episodes':val_ids,'steps_requested':a.steps,
            'device':str(device),'gpu':torch.cuda.get_device_name(0),'chunk_size':a.chunk_size,
            'visual_initialization':'random ResNet18, not pretrained','contract':contract,
            'statistics':'train episode tabular only; fixed RGB normalization',
            'limitations':['Offline validation only; no closed-loop policy success claim','No hardware IO or Hub publishing']}
    def save_report():(out/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    def checkpoint(folder):
        policy.save_pretrained(folder);pre.save_pretrained(folder);post.save_pretrained(folder)
        torch.save({'step':step,'optimizer':optimizer.state_dict()},folder/'optimizer_state.pt')
    def update_context(status):
        plan_path=ROOT/'context/training_plan.json'
        plan=json.loads(plan_path.read_text());plan['active_phase']='V08';plan['status']='act_training_'+status
        for phase in plan['phases']:
            if phase['id']=='V08':
                phase['status']='in_progress' if status=='running' else 'implemented_unverified'
                phase['evidence']=[str((out/'run.json').relative_to(ROOT))]
                phase['unresolved']=['Guarded closed-loop rollout evaluation is still required'] if status=='completed' else [report.get('error','Offline ACT training in progress')]
        plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
        state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
        state['current_stage']='V08_act_training_'+status
        state['training_extension']['latest_act_run']=str((out/'run.json').relative_to(ROOT))
        state['collection_boundary']['training_started']=True
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    save_report();update_context('running');step=0;best=float('inf');iterator=iter(loader)
    try:
        with (out/'metrics.jsonl').open('a') as log:
            while step<a.steps:
                try:batch=next(iterator)
                except StopIteration:iterator=iter(loader);batch=next(iterator)
                policy.train();loss,parts=policy(pre(batch))
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
                optimizer.step();step+=1
                record={'step':step,'train_loss':float(loss.detach()),**parts}
                if step==1 or step%50==0 or step==a.steps:
                    policy.eval();values=[]
                    with torch.no_grad():
                        for i,vbatch in enumerate(vloader):
                            vl,_=policy(pre(vbatch));values.append(float(vl))
                            if i>=19:break
                    record['validation_loss']=sum(values)/len(values)
                    if not np.isfinite(record['validation_loss']):raise RuntimeError('Nonfinite validation loss')
                    if record['validation_loss']<best:
                        best=record['validation_loss'];checkpoint(out/'best')
                    print(json.dumps(record),flush=True)
                log.write(json.dumps(record)+'\n');log.flush()
                if step%250==0:checkpoint(out/'last')
        checkpoint(out/'last')
        reloaded=ACTPolicy.from_pretrained(out/'best').to(device)
        reloaded.eval()
        with torch.no_grad():prediction=reloaded.predict_action_chunk(pre(next(iter(vloader))))
        if not torch.isfinite(prediction).all():raise RuntimeError('Reloaded ACT checkpoint produced nonfinite output')
        report.update(status='completed',steps_completed=step,best_validation_loss=best,
                      checkpoint_reload_verified=True,output_shape=list(prediction.shape))
        save_report();update_context('completed')
        (ROOT/'artifacts/training/latest_act.json').write_text(json.dumps({'run':str(out.relative_to(ROOT)),
             'checkpoint':str((out/'best').relative_to(ROOT)),'report':str((out/'run.json').relative_to(ROOT))},indent=2)+'\n')
    except BaseException as e:
        report.update(status='failed',steps_completed=step,error=f'{type(e).__name__}: {e}');save_report();update_context('failed');raise

if __name__=='__main__':main()

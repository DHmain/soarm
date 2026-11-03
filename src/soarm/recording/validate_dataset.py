"""Validate 30Hz action-table clocks, held-action evidence, video counts and decoder readback."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
import numpy as np


def validate(root,repo_id):
    import av
    import pyarrow.parquet as pq
    root=Path(root)
    info=json.loads((root/'meta/info.json').read_text())
    tables=[pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]
    if not tables:raise ValueError('No action parquet data')
    import pyarrow as pa
    data=pa.concat_tables(tables).to_pydict()
    required=['observation.environment_state','observation.sim_timestamp','observation.camera_timestamps',
              'observation.rgb_mean','observation.state','action','episode_index','frame_index','timestamp']
    if any(key not in data for key in required):raise ValueError('Dataset lacks simulation recording contract features')
    if info['fps']!=30:raise ValueError('Expected 30 fps')
    episodes=np.array(data['episode_index']);nominal=np.array(data['timestamp']);frames=np.array(data['frame_index'])
    sim=np.array(data['observation.sim_timestamp']).reshape(-1)
    camera=np.array(data['observation.camera_timestamps'])
    state=np.array(data['observation.state']);action=np.array(data['action']);env=np.array(data['observation.environment_state'])
    if not all(np.isfinite(a).all() for a in [nominal,sim,camera,state,action,env]):raise ValueError('Nonfinite dataset values')
    if state.shape!=(len(episodes),6) or action.shape!=state.shape:raise ValueError('Invalid state/action shape')
    if len(episodes)!=info['total_frames'] or len(np.unique(episodes))!=info['total_episodes']:raise ValueError('Metadata count mismatch')
    report_episodes=[]
    for episode in np.unique(episodes):
        mask=episodes==episode;n=int(mask.sum());idx=frames[mask]
        if not np.array_equal(idx,np.arange(n)):raise ValueError('Frame index discontinuity')
        if not np.allclose(nominal[mask],np.arange(n)/30,atol=2e-5,rtol=0):raise ValueError('Nominal timestamp mismatch')
        if not np.all(np.diff(sim[mask])>0):raise ValueError('Simulator clock not strictly increasing')
        error=float(np.max(np.abs(sim[mask]-nominal[mask])))
        if error>.0021:raise ValueError('Sampling clock exceeds one physics-step quantization')
        if not np.allclose(camera[mask],sim[mask,None],atol=1e-6):raise ValueError('Cross-camera/state timestamp mismatch')
        report_episodes.append({'episode':int(episode),'frames':n,'max_quantization_s':error})
    fingerprints=np.asarray(data['observation.rgb_mean'])
    if fingerprints.shape!=(len(episodes),6) or not np.isfinite(fingerprints).all():raise ValueError('Invalid RGB fingerprint data')
    video_checks={}
    for column,name in enumerate(['front','wrist']):
        decoded=[]
        for path in sorted((root/'videos'/('observation.images.'+name)).glob('**/*.mp4')):
            with av.open(str(path)) as container:
                for frame in container.decode(video=0):decoded.append(frame.to_ndarray(format='rgb24').mean((0,1)))
        decoded=np.asarray(decoded)
        if len(decoded)!=len(episodes):raise ValueError(f'{name} video frame count mismatch: {len(decoded)} versus {len(episodes)}')
        difference=float(np.max(np.abs(decoded-fingerprints[:,column*3:(column+1)*3])))
        if difference>8.:raise ValueError(f'{name} decoded RGB fingerprint differs: {difference}')
        video_checks[name]={'decoded_frames':len(decoded),'max_mean_rgb_compression_difference':difference}
    os.environ['HF_HUB_OFFLINE']='1'
    from lerobot.datasets import LeRobotDataset
    ds=LeRobotDataset(repo_id,root=root,video_backend='pyav')
    for idx in sorted(set([0,len(ds)//2,len(ds)-1])):
        item=ds[idx]
        for camera_name in ['front','wrist']:
            image=item['observation.images.'+camera_name]
            if image.shape[0]!=3 or not np.isfinite(image.numpy()).all():raise ValueError('Image readback invalid')
        if not np.isfinite(item['action'].numpy()).all():raise ValueError('Action readback invalid')
    report={'passed':True,'fps':30,'episodes':report_episodes,'total_frames':len(episodes),
            'videos':video_checks,'lerobot_readback_samples':sorted(set([0,len(ds)//2,len(ds)-1])),
            'scope':'Simulator acquisition clock and encoded-video consistency, not physical-camera hardware synchronization'}
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--repo-id',required=True);a=p.parse_args()
    print(json.dumps(validate(a.root.resolve(),a.repo_id),indent=2))

"""Read-only reference audit; never connects USB or changes recorded data."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image,ImageDraw

from ..pick_place import ROOT
from ..recording.initial_pose import JOINT_NAMES
from ..recording.generate_motion import SimulatorTeacher


def video_sample(path,seconds):
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        container.seek(max(0,int(seconds/float(stream.time_base))),stream=stream,backward=True)
        for frame in container.decode(stream):
            timestamp=float(frame.pts*stream.time_base)
            if timestamp>=seconds-1e-6:return frame.to_ndarray(format='rgb24'),timestamp
    raise ValueError(f'No decoded frame at {path}:{seconds}')


def audit_full_videos(root):
    """Decode every frame and verify metadata clip lengths against video PTS."""
    root=Path(root);info=json.loads((root/'meta/info.json').read_text())
    episodes=pa.concat_tables([pq.read_table(p) for p in sorted((root/'meta/episodes').glob('**/*.parquet'))]).to_pylist()
    cache={};clips=[]
    for camera in ['front','wrist']:
        prefix=f'videos/observation.images.{camera}'
        for ep in episodes:
            path=root/info['video_path'].format(video_key=f'observation.images.{camera}',chunk_index=ep[prefix+'/chunk_index'],file_index=ep[prefix+'/file_index'])
            if path not in cache:
                timestamps=[];shapes=set()
                with av.open(str(path)) as container:
                    stream=container.streams.video[0]
                    for frame in container.decode(stream):
                        if frame.pts is None:raise ValueError(f'Missing video PTS: {path}')
                        timestamps.append(float(frame.pts*stream.time_base));shapes.add((frame.width,frame.height))
                pts=np.array(timestamps)
                if not len(pts) or not np.all(np.diff(pts)>0):raise ValueError(f'Invalid video timestamps: {path}')
                cache[path]={'pts':pts,'dimensions':[list(v) for v in shapes]}
            pts=cache[path]['pts'];start=ep[prefix+'/from_timestamp'];end=ep[prefix+'/to_timestamp']
            count=int(np.count_nonzero((pts>=start-1e-5)&(pts<end-1e-5)))
            clips.append({'camera':camera,'episode':ep['episode_index'],'expected':ep['length'],'decoded_clip_frames':count,'passed':count==ep['length']})
    return {'dataset':str(root),'scope':'Full video decoding and episode clip/frame-count validation; not action causality or behavioral success',
        'files':[{'path':str(path),'frames':len(v['pts']),'dimensions':v['dimensions']} for path,v in cache.items()],
        'decoded_frames':sum(len(v['pts']) for v in cache.values()),'clips':clips,
        'passed':all(c['passed'] for c in clips),'hardware_connected':False,'motor_commands_sent':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'so101_task001_20261104_111247')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.dataset;out=args.output
    if out.exists():raise ValueError('Choose a new audit directory')
    out.mkdir(parents=True)
    info=json.loads((root/'meta/info.json').read_text())
    tasks=pq.read_table(root/'meta/tasks.parquet').to_pylist()
    table=pa.concat_tables([pq.read_table(p) for p in sorted((root/'data').glob('**/*.parquet'))]).sort_by('index').to_pydict()
    episodes=pa.concat_tables([pq.read_table(p) for p in sorted((root/'meta/episodes').glob('**/*.parquet'))]).to_pylist()
    states=np.asarray(table['observation.state']);actions=np.asarray(table['action'])
    episode_ids=np.asarray(table['episode_index']);times=np.asarray(table['timestamp']);frames=np.asarray(table['frame_index'])
    checks=[]
    for ep in episodes:
        mask=episode_ids==ep['episode_index'];t=times[mask]
        checks.append({'episode':ep['episode_index'],'frames':int(mask.sum()),
            'length_matches':int(mask.sum())==ep['length'],
            'frame_indices_contiguous':bool(np.array_equal(frames[mask],np.arange(mask.sum()))),
            'time_max_error_s':float(np.max(abs(t-np.arange(len(t))/info['fps'])))})
    candidate=json.loads((ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json').read_text())
    scale=np.array([r['sim_deg_per_real_unit'] for r in candidate['joints']]);offset=np.array([r['offset_sim_deg'] for r in candidate['joints']])
    converted=np.deg2rad(states*scale+offset)
    task=SimulatorTeacher(start_pose='zero');bounds=np.array([task.model.joint(n).range for n in JOINT_NAMES])
    outside=(converted<bounds[:,0])|(converted>bounds[:,1])
    mins=np.array([r['observed_real_range'][0] for r in candidate['joints']]);maxs=np.array([r['observed_real_range'][1] for r in candidate['joints']])
    panels=[];samples=[];(out/'frames').mkdir()
    for ep_index in [0,len(episodes)//2,len(episodes)-1]:
        ep=episodes[ep_index]
        for camera in ['front','wrist']:
            row=[];prefix=f'videos/observation.images.{camera}'
            path=root/info['video_path'].format(video_key=f'observation.images.{camera}',chunk_index=ep[prefix+'/chunk_index'],file_index=ep[prefix+'/file_index'])
            for fraction in [0,.25,.5,.75,.97]:
                seconds=ep[prefix+'/from_timestamp']+fraction*(ep['length']-1)/info['fps']
                image,pts=video_sample(path,seconds)
                filename=f'episode_{ep_index:03d}_{camera}_{int(fraction*100):02d}.png'
                Image.fromarray(image).save(out/'frames'/filename)
                tile=Image.new('RGB',(320,264),'white');tile.paste(Image.fromarray(image).resize((320,240)),(0,24))
                ImageDraw.Draw(tile).text((7,6),f'REAL ep{ep_index} {camera} {fraction:.0%}',fill='black');row.append(tile)
                samples.append({'episode':ep_index,'camera':camera,'fraction':fraction,'video':str(path),'requested_s':seconds,'decoded_s':pts,'image':str(out/'frames'/filename)})
            panels.append(row)
    sheet=Image.new('RGB',(1600,264*len(panels)))
    for j,row in enumerate(panels):
        for i,tile in enumerate(row):sheet.paste(tile,(i*320,j*264))
    sheet.save(out/'real_contact_sheet.jpg',quality=90)
    quantum=360/4095
    # Calibrated angle zeros can lie between encoder ticks; test increments,
    # not an unjustified absolute zero-anchored lattice.
    normalized_steps=(states[:,:5]-states[0,:5])/quantum
    timing_ok=all(r['length_matches'] and r['frame_indices_contiguous'] and r['time_max_error_s']<1e-4 for r in checks)
    report={'dataset':str(root),'task_metadata':tasks,'episodes':len(episodes),'frames':len(states),'fps':info['fps'],
        'joint_names':info['features']['observation.state']['names'],
        'state_min':states.min(0).tolist(),'state_max':states.max(0).tolist(),
        'action_min':actions.min(0).tolist(),'action_max':actions.max(0).tolist(),
        'action_state_abs_difference_p95':np.quantile(abs(actions-states),.95,axis=0).tolist(),
        'finite':bool(np.isfinite(states).all() and np.isfinite(actions).all()),'episode_timing_checks_passed':timing_ok,
        'episode_checks':checks,'durations_seconds':{'min':min(r['length'] for r in episodes)/info['fps'],'max':max(r['length'] for r in episodes)/info['fps']},
        'arm_quantization_consistent_with_deg_360_over_4095':bool(np.max(abs(normalized_steps-np.round(normalized_steps)))<.002),
        'quantization_method':'Differences from first observed state per joint, allowing calibrated zero offset',
        'historical_calibration_in_metadata':False,'historical_unit_contract_in_metadata':False,
        'hypothetical_current_mapping_only':{'note':'Diagnostic only; dataset-time calibration unknown. Do not use as restored physical coordinates.',
            'model_limit_violations_per_joint':dict(zip(JOINT_NAMES,outside.sum(0).tolist())),
            'frames_with_model_limit_violation':int(np.any(outside,axis=1).sum()),
            'outside_current_fit_range_per_joint':dict(zip(JOINT_NAMES,((states<mins)|(states>maxs)).sum(0).tolist()))},
        'reference_images':samples,'contact_sheet':str(out/'real_contact_sheet.jpg'),
        'source_info_sha256':hashlib.sha256((root/'meta/info.json').read_bytes()).hexdigest(),
        'source_data_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'data').glob('**/*.parquet'))},
        'limitations':['Task metadata says ball, current simulation task remains cube','Degree quantization is supporting evidence, not proof of dataset-time calibration','No RGB camera calibration, contact friction or action/state causal alignment established','Only 30 representative frames visually sampled; no all-episode success audit'],
        'hardware_connected':False,'motor_commands_sent':0}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['episodes','frames','task_metadata','episode_timing_checks_passed','arm_quantization_consistent_with_deg_360_over_4095','hypothetical_current_mapping_only','contact_sheet']},indent=2))


if __name__=='__main__':main()

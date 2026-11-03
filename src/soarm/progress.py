"""Persist evidence-based progress from long-running terminal workflows."""
import json
import os
from pathlib import Path
import tempfile
ROOT=Path(__file__).resolve().parents[2]


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');name=f.name
    os.replace(name,path)


def update_phase(phase_id,status,evidence,unresolved=None):
    if status not in {'planned','in_progress','implemented_unverified','verified','needs_user_input'}:
        raise ValueError('Unsupported phase status')
    if status=='verified' and (not evidence or any(not (ROOT/str(p)).exists() for p in evidence)):
        raise ValueError('Verified progress requires existing evidence files')
    plan_path=ROOT/'context/training_plan.json';plan=json.loads(plan_path.read_text())
    phase=next(p for p in plan['phases'] if p['id']==phase_id)
    phase.update(status=status,evidence=[str(p) for p in evidence],unresolved=unresolved or [])
    plan['active_phase']=phase_id;plan['status']=phase_id+'_'+status;write_json(plan_path,plan)
    state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
    if status=='verified' and evidence:
        first=ROOT/str(evidence[0])
        if first.is_file() and first.suffix=='.json':
            report=json.loads(first.read_text())
            if phase_id=='V04':
                state.setdefault('verification',{})['positions_3d']={
                    'status':'passed_'+report.get('mode','unknown'), 'report':str(evidence[0]),
                    'summary':report.get('summary',{}),'live_cuda_inference_verified':report.get('mode')=='live',
                    'limitations':report.get('limitations',[])}
            if phase_id=='V05':
                state.setdefault('verification',{})['vision_control']={
                    'status':'passed_live_trials','report':str(evidence[0]),'trials':report.get('trials'),
                    'limitations':report.get('limitations',[])}
    state['current_stage']=phase_id+'_'+status
    state.setdefault('training_extension',{})['status']=phase_id+'_'+status
    state.setdefault('verification',{})['latest_terminal_phase']={'phase':phase_id,'status':status,'evidence':[str(p) for p in evidence]}
    write_json(state_path,state)

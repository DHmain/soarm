# === 파일 역할: 시뮬레이션 작업의 공통 모델·영상·상태 처리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Persist evidence-based progress from long-running terminal workflows."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
import os
from pathlib import Path
import tempfile
# 값 준비/갱신: Path, __file__ → ROOT. 다음 사용: if status == 'verified' and (not evidence or any((not (ROOT / str(p)).exists() for p in evidence))): 에 전달됩니다.
ROOT=Path(__file__).resolve().parents[2]


# === 처리 단위: write_json ===
# 입력: path, value
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/progress.py, src/soarm/recording/collect.py
def write_json(path,value):
    # 값 준비/갱신: Path, path → path. 다음 사용: with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f: 에 전달됩니다.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # --- 자원 범위: tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');name=f.name
    os.replace(name,path)


# === 처리 단위: update_phase ===
# 입력: phase_id, status, evidence, unresolved
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/perception/validate_positions.py, src/soarm/recording/collect.py
def update_phase(phase_id,status,evidence,unresolved=None):
    # --- 조건 분기: status not in {'planned', 'in_progress', 'implemented_unverified', 'verified', 'needs_user_input'}를 만족할 때 아래 블록을 실행합니다. ---
    if status not in {'planned','in_progress','implemented_unverified','verified','needs_user_input'}:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Unsupported phase status')
    # --- 조건 분기: status == 'verified' and (not evidence or any((not (ROOT / str(p)).exists() for p in evidence)))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. evidence에서 값을 꺼내 p에 대입합니다.
    #   마지막: not (ROOT / str(p)).exists()를 요청될 때 하나씩 생성합니다.
    # 계산 순서: ROOT 와 str(p) → 나눕니다.
    if status=='verified' and (not evidence or any(not (ROOT/str(p)).exists() for p in evidence)):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Verified progress requires existing evidence files')
    # 값 준비/갱신: ROOT → plan_path. 다음 사용: write_json(plan_path, plan) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/training_plan.json' → 나눕니다.
    plan_path=ROOT/'context/training_plan.json';plan=json.loads(plan_path.read_text())
    # 값 준비/갱신: next, p, phase_id, plan → phase. 다음 사용: phase.update(status=status, evidence=[str(p) for p in evidence], unresolved=unresolved or []) 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. plan['phases']에서 값을 꺼내 p에 대입합니다.
    #      p['id'] == phase_id가 참인 항목만 남깁니다.
    #   마지막: p를 요청될 때 하나씩 생성합니다.
    phase=next(p for p in plan['phases'] if p['id']==phase_id)
    # 축약 반복 풀어 읽기:
    #   1. evidence에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p)를 계산하여 리스트에 순서대로 모읍니다.
    phase.update(status=status,evidence=[str(p) for p in evidence],unresolved=unresolved or [])
    # 값 준비/갱신: phase_id → plan['active_phase']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    plan['active_phase']=phase_id;plan['status']=phase_id+'_'+status;write_json(plan_path,plan)
    # 값 준비/갱신: ROOT → state_path. 다음 사용: write_json(state_path, state) 에 전달됩니다.
    # 계산 순서: ROOT 와 'context/state.json' → 나눕니다.
    state_path=ROOT/'context/state.json';state=json.loads(state_path.read_text())
    # --- 조건 분기: status == 'verified' and evidence를 만족할 때 아래 블록을 실행합니다. ---
    if status=='verified' and evidence:
        # 값 준비/갱신: ROOT, evidence, str → first. 다음 사용: if first.is_file() and first.suffix == '.json': 에 전달됩니다.
        # 계산 순서: ROOT 와 str(evidence[0]) → 나눕니다.
        first=ROOT/str(evidence[0])
        # --- 조건 분기: first.is_file() and first.suffix == '.json'를 만족할 때 아래 블록을 실행합니다. ---
        if first.is_file() and first.suffix=='.json':
            # 값 준비/갱신: first, json → report. 다음 사용: state.setdefault('verification', {})['positions_3d'] = {'status': 'passed_' + report.get('mode', 'unknown'), 'report': str(evidence[0]), 'summary': report.ge… 에 전달됩니다.
            report=json.loads(first.read_text())
            # --- 조건 분기: phase_id == 'V04'를 만족할 때 아래 블록을 실행합니다. ---
            if phase_id=='V04':
                # 값 준비/갱신: evidence, report, str → state.setdefault('verification', {})['positions_3d']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                state.setdefault('verification',{})['positions_3d']={
                    'status':'passed_'+report.get('mode','unknown'), 'report':str(evidence[0]),
                    'summary':report.get('summary',{}),'live_cuda_inference_verified':report.get('mode')=='live',
                    'limitations':report.get('limitations',[])}
            # --- 조건 분기: phase_id == 'V05'를 만족할 때 아래 블록을 실행합니다. ---
            if phase_id=='V05':
                # 값 준비/갱신: evidence, report, str → state.setdefault('verification', {})['vision_control']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                state.setdefault('verification',{})['vision_control']={
                    'status':'passed_live_trials','report':str(evidence[0]),'trials':report.get('trials'),
                    'limitations':report.get('limitations',[])}
    # 값 준비/갱신: phase_id, status → state['current_stage']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: phase_id 와 '_' → 더합니다.
    # 계산 순서: phase_id + '_' 와 status → 더합니다.
    state['current_stage']=phase_id+'_'+status
    # 값 준비/갱신: phase_id, status → state.setdefault('training_extension', {})['status']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 계산 순서: phase_id 와 '_' → 더합니다.
    # 계산 순서: phase_id + '_' 와 status → 더합니다.
    state.setdefault('training_extension',{})['status']=phase_id+'_'+status
    # 값 준비/갱신: evidence, p, phase_id, status, str → state.setdefault('verification', {})['latest_terminal_phase']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 축약 반복 풀어 읽기:
    #   1. evidence에서 값을 꺼내 p에 대입합니다.
    #   마지막: str(p)를 계산하여 리스트에 순서대로 모읍니다.
    state.setdefault('verification',{})['latest_terminal_phase']={'phase':phase_id,'status':status,'evidence':[str(p) for p in evidence]}
    write_json(state_path,state)

# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Offline refit of explicitly user-reviewed whole poses; never auto-verify."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import copy
import numpy as np
from .fit_display_mapping import DisplayCandidate
from ..recording.initial_pose import JOINT_NAMES


# === 처리 단위: refit ===
# 입력: candidate, document, source
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_affine_control_mapping.py
def refit(candidate,document,source):
    DisplayCandidate(candidate)
    # 값 준비/갱신: document → meta. 다음 사용: if meta['cached_calibration_sha256'] != candidate['calibration_sha256'] or meta['motor_readback_sha256'] != candidate['motor_readback_sha256']: 에 전달됩니다.
    meta=document['metadata']
    # --- 조건 분기: meta['cached_calibration_sha256'] != candidate['calibration_sha256'] or meta['motor_readback_sha256'] != candidate['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
    if (meta['cached_calibration_sha256']!=candidate['calibration_sha256']
            or meta['motor_readback_sha256']!=candidate['motor_readback_sha256']):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Refit calibration mismatch')
    # 값 준비/갱신: document → rows. 다음 사용: if len(rows) < 5: 에 전달됩니다.
    rows=document['paired_joint_samples']
    # --- 조건 분기: len(rows) < 5를 만족할 때 아래 블록을 실행합니다. ---
    if len(rows)<5:raise ValueError('At least five whole-pose references required')
    # --- 조건 분기: any((r.get('purpose') == 'independent_validation' for r in rows))를 만족할 때 아래 블록을 실행합니다. ---
    # 축약 반복 풀어 읽기:
    #   1. rows에서 값을 꺼내 r에 대입합니다.
    #   마지막: r.get('purpose') == 'independent_validation'를 요청될 때 하나씩 생성합니다.
    if any(r.get('purpose')=='independent_validation' for r in rows):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Held-out validation must not be used for fitting')
    # 값 준비/갱신: candidate, copy → result. 다음 사용: result['joints'][i] = {'joint': name, 'count': len(rows), 'real_unit': 'deg', 'sim_deg_per_real_unit': float(a), 'offset_sim_deg': float(b), 'observed_real_r… 에 전달됩니다.
    result=copy.deepcopy(candidate)
    # --- 반복 처리: enumerate(JOINT_NAMES[:3])에서 항목을 하나씩 받아 (i, name)에 넣습니다. ---
    for i,name in enumerate(JOINT_NAMES[:3]):
        # 값 준비/갱신: i, np, r, rows → real. 다음 사용: if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5: 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: r['real_pos'][i]를 계산하여 리스트에 순서대로 모읍니다.
        real=np.array([r['real_pos'][i] for r in rows]);sim=np.rad2deg([r['sim_rad'][i] for r in rows])
        # --- 조건 분기: not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real) < 5를 만족할 때 아래 블록을 실행합니다. ---
        if not np.isfinite(real).all() or not np.isfinite(sim).all() or np.ptp(real)<5:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('Invalid whole-pose fitting span')
        # 값 준비/갱신: len, np, real, sim → (a, b). 다음 사용: result['joints'][i] = {'joint': name, 'count': len(rows), 'real_unit': 'deg', 'sim_deg_per_real_unit': float(a), 'offset_sim_deg': float(b), 'observed_real_r… 에 전달됩니다.
        a,b=np.linalg.lstsq(np.column_stack([real,np.ones(len(real))]),sim,rcond=None)[0]
        # 값 준비/갱신: a, abs, b, float, len, name, np, r, real, rows, sim, source, sum → result['joints'][i]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 축약 반복 풀어 읽기:
        #   1. rows에서 값을 꺼내 r에 대입합니다.
        #   마지막: name in r['edited_joint_names']를 요청될 때 하나씩 생성합니다.
        # 계산 순서: a 와 real → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: a * real 와 b → 더합니다.
        # 계산 순서: sim 와 a * real + b → 뺍니다.
        result['joints'][i]={'joint':name,'count':len(rows),'real_unit':'deg',
            'sim_deg_per_real_unit':float(a),'offset_sim_deg':float(b),
            'observed_real_range':[float(real.min()),float(real.max())],
            'max_training_residual_deg':float(np.max(abs(sim-(a*real+b)))),
            'fit_method':'user_confirmed_whole_pose_123','source':source,
            'explicit_edit_count':sum(name in r['edited_joint_names'] for r in rows),
            'limitation':'Unedited coordinates retain previous display estimate; not independent metrology'}
    # 값 준비/갱신: candidate, source → sources. 다음 사용: result['fit_source_files'] = list(dict.fromkeys((x for x in sources if x))) 에 전달됩니다.
    sources=[candidate.get('source'),candidate.get('gripper_endpoint_source'),source]
    # 값 준비/갱신: dict, list, sources, x → result['fit_source_files']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    # 축약 반복 풀어 읽기:
    #   1. sources에서 값을 꺼내 x에 대입합니다.
    #      x가 참인 항목만 남깁니다.
    #   마지막: x를 요청될 때 하나씩 생성합니다.
    result['fit_source_files']=list(dict.fromkeys(x for x in sources if x))
    # 값 준비/갱신: source → result['whole_pose_refit_source']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    result['whole_pose_refit_source']=source
    result['limitations'].append('Joints1-3 refitted on user-confirmed whole poses; fresh validation and floor reprojection required')
    DisplayCandidate(result)
    # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result

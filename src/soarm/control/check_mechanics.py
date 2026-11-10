# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Physical controller regression with explicit sensor doubles, NOT live perception validation."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from soarm.training.common import ROOT
from soarm.control.vision_expert import VisionExpert
import numpy as np

# === 자료형/동작 묶음: FixtureObserver; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class FixtureObserver:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → source. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    source='test_fixture_NOT_live_vision'
    # === 처리 단위: __init__ ===
    # 입력: self, cube_delta (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,cube_delta):self.delta=np.array(cube_delta);self.events=[]
    # === 처리 단위: observe ===
    # 입력: self, camera, required (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/vision_expert.py
    def observe(self,camera,required):
        # 값 준비/갱신: np, self → cube. 다음 사용: poses = {'cube': {'center_world': cube.tolist(), 'top_z_m': 0.055, 'yaw_rad': 0.0, 'detector_confidence': None}, 'box': {'center_world': [0.22, 0.09, 0.03], … 에 전달됩니다.
        # 계산 순서: np.array([0.22, 0]) 와 self.delta → 더합니다.
        cube=np.r_[np.array([.22,0])+self.delta,.0425]
        # 값 준비/갱신: cube → poses. 다음 사용: return {k: poses[k] for k in required} 에 전달됩니다.
        poses={'cube':{'center_world':cube.tolist(),'top_z_m':.055,'yaw_rad':0.,'detector_confidence':None},
               'box':{'center_world':[.22,.09,.03],'rim_z_m':.048,'yaw_rad':0.,'detector_confidence':None}}
        # --- 결과 반환: {k: poses[k] for k in required}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. required에서 값을 꺼내 k에 대입합니다.
        #   마지막: k를 키, poses[k]를 값으로 딕셔너리에 저장합니다.
        return {k:poses[k] for k in required}
    # === 처리 단위: features ===
    # 입력: self, t (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/episode.py, tests/test_vision_recording.py
    def features(self,t):return np.zeros(14,np.float32)


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → results. 다음 사용: results.append(r) 에 전달됩니다.
    results=[]
    # --- 반복 처리: [(0.0, 0.0), (0.001, 0.0), (-0.001, 0.001)]에서 항목을 하나씩 받아 delta에 넣습니다. ---
    for delta in [(0.,0.),(.001,0.),(-.001,.001)]:
        # 값 준비/갱신: FixtureObserver, VisionExpert, delta → task. 다음 사용: r = task.run_vision() 에 전달됩니다.
        task=VisionExpert(FixtureObserver(delta),cube_delta=delta)
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:r=task.run_vision()
        except Exception as error:r={'success':False,'error':f'{type(error).__name__}: {error}','trace':task.trace}
        # 값 준비/갱신: delta, list → r['initial_delta_m']. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        r['initial_delta_m']=list(delta);results.append(r)
        print('Mechanics fixture',delta,'success',r['success'],r.get('error',''),flush=True)
    # 값 준비/갱신: all, r, results → report. 다음 사용: (ROOT / 'artifacts/control/mechanics-fixture-report.json').write_text(json.dumps(report, indent=2) + '\n') 에 전달됩니다.
    # 축약 반복 풀어 읽기:
    #   1. results에서 값을 꺼내 r에 대입합니다.
    #   마지막: r['success']를 요청될 때 하나씩 생성합니다.
    report={'scope':'Mechanical controller with synthetic stationary sensor doubles only',
            'live_vision_verified':False,'trainable_action_episodes':0,'passed':all(r['success'] for r in results),'results':results}
    # 계산 순서: json.dumps(report, indent=2) 와 '\n' → 더합니다.
    # 계산 순서: ROOT 와 'artifacts/control/mechanics-fixture-report.json' → 나눕니다.
    (ROOT/'artifacts/control/mechanics-fixture-report.json').write_text(json.dumps(report,indent=2)+'\n')
    # --- 조건 분기: not report['passed']를 만족할 때 아래 블록을 실행합니다. ---
    if not report['passed']:raise SystemExit(1)

# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

# === 파일 역할: 시뮬레이션 작업의 공통 모델·영상·상태 처리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Physical container task; optional image-estimated targets, no hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import mujoco
import numpy as np
from .pick_place import Task, MotionRejected

# === 자료형/동작 묶음: BoxTask; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class BoxTask(Task):
    # === 처리 단위: __init__ ===
    # 입력: self, cube_delta, box_delta (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, cube_delta=(0.,0.), box_delta=(0.,0.)):
        # 값 준비/갱신: cube_delta, np → self.cube_delta. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_delta=np.asarray(cube_delta)
        # 값 준비/갱신: box_delta, np → self.box_delta. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.box_delta=np.asarray(box_delta)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.cube_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_estimate=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.box_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.box_estimate=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.phase. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.phase='reset'
        super().__init__('scenes/cube_box.xml')

    # === 처리 단위: reset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preflight_pick_place.py, src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py, tests/test_real_condition_scene.py
    def reset(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.cube_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_estimate=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.box_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.box_estimate=None
        super().reset()
        # 값 준비/갱신: self → self.data.qpos[6:8]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data.qpos[6:8] += self.cube_delta
        # 값 준비/갱신: self → self.model.body('box').pos[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: [0.22, 0.09] 와 self.box_delta → 더합니다.
        self.model.body('box').pos[:2]=[.22,.09]+self.box_delta
        # 값 준비/갱신: self → self.model.geom('place_riser').pos[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: [0.22, 0.09] 와 self.box_delta → 더합니다.
        self.model.geom('place_riser').pos[:2]=[.22,.09]+self.box_delta
        # 값 준비/갱신: self → self.model.geom('pick_riser').pos[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: [0.22, 0] 와 self.cube_delta → 더합니다.
        self.model.geom('pick_riser').pos[:2]=[.22,0]+self.cube_delta
        # Provisional mapping of user's mount coordinates, not measured calibration.
        # Camera local -Z faces along gripper -Z, pitched toward the grasp region.
        mujoco.mj_forward(self.model,self.data)

    # === 처리 단위: observed_cube ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/pick_place.py, tests/test_vision_recording.py
    def observed_cube(self):
        # --- 조건 분기: self.cube_estimate is not None를 만족할 때 아래 블록을 실행합니다. ---
        if self.cube_estimate is not None:
            # --- 결과 반환: self.cube_estimate.copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.cube_estimate.copy()
        # --- 결과 반환: super().observed_cube()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return super().observed_cube()

    # === 처리 단위: success ===
    # 입력: self, require_open_gripper (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py
    def success(self, *, require_open_gripper=True):
        # 값 준비/갱신: self → (d, m). 다음 사용: p = d.body('cube').xpos 에 전달됩니다.
        d,m=self.data,self.model
        # 값 준비/갱신: d → p. 다음 사용: inside = bool(np.all(np.abs(p[:2] - b[:2]) + half[:2] < 0.037)) 에 전달됩니다.
        p=d.body('cube').xpos
        # 값 준비/갱신: d → R. 다음 사용: half = np.abs(R) @ m.geom('cube').size 에 전달됩니다.
        R=d.body('cube').xmat.reshape(3,3)
        # 값 준비/갱신: R, m, np → half. 다음 사용: inside = bool(np.all(np.abs(p[:2] - b[:2]) + half[:2] < 0.037)) 에 전달됩니다.
        # 계산 순서: np.abs(R) 와 m.geom('cube').size → 행렬 곱을 계산합니다.
        half=np.abs(R)@m.geom('cube').size
        # 값 준비/갱신: d → b. 다음 사용: inside = bool(np.all(np.abs(p[:2] - b[:2]) + half[:2] < 0.037)) 에 전달됩니다.
        b=d.body('box').xpos
        # 값 준비/갱신: b, bool, half, np, p → inside. 다음 사용: return bool(inside and released and stable and lifted) 에 전달됩니다.
        # 계산 순서: p[:2] 와 b[:2] → 뺍니다.
        # 계산 순서: np.abs(p[:2] - b[:2]) 와 half[:2] → 더합니다.
        inside=bool(np.all(np.abs(p[:2]-b[:2])+half[:2] < .037))
        # 값 준비/갱신: bool, d, require_open_gripper → released. 다음 사용: return bool(inside and released and stable and lifted) 에 전달됩니다.
        released=bool(d.qpos[5]>.65) or not require_open_gripper
        # 값 준비/갱신: abs, bool, d, np, p → stable. 다음 사용: return bool(inside and released and stable and lifted) 에 전달됩니다.
        # 계산 순서: p[2] 와 0.0425 → 뺍니다.
        stable=bool(abs(p[2]-.0425)<.004 and np.linalg.norm(d.qvel[6:])<.01)
        # 값 준비/갱신: any, self, t → lifted. 다음 사용: return bool(inside and released and stable and lifted) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.trace에서 값을 꺼내 t에 대입합니다.
        #   마지막: t['phase'] == 'lift' and t['cube'][2] > 0.055를 요청될 때 하나씩 생성합니다.
        lifted=any(t['phase']=='lift' and t['cube'][2]>.055 for t in self.trace)
        # --- 결과 반환: bool(inside and released and stable and lifted)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return bool(inside and released and stable and lifted)

    # === 처리 단위: run ===
    # 입력: self, perceive (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_training_environment.py, scripts/install_yolo_runtime.py, scripts/preflight_pick_place.py, scripts/preview_scene.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_teleop_pipeline.py, tests/test_vision_recording.py
    def run(self, perceive=None):
        # A supplied perception callable returns observations, never simulator body positions.
        # --- 조건 분기: perceive is not None를 만족할 때 아래 블록을 실행합니다. ---
        if perceive is not None:
            # 값 준비/갱신: perceive, self → (self.cube_estimate, self.box_estimate). 다음 사용: c = self.observed_cube() 에 전달됩니다.
            self.cube_estimate,self.box_estimate=perceive(self,'front')
        # 값 준비/갱신: self → c. 다음 사용: pick = np.r_[c[:2] - [0.025, 0], 0.035] 에 전달됩니다.
        c=self.observed_cube()
        # 값 준비/갱신: self → b. 다음 사용: place = np.r_[b[:2] - [0.025, 0], 0.035] 에 전달됩니다.
        b=self.data.body('box').xpos.copy() if self.box_estimate is None else self.box_estimate.copy()
        # 값 준비/갱신: c, np → pick. 다음 사용: self.move('approach', np.r_[pick[:2], 0.07], 0.8, 4) 에 전달됩니다.
        # 계산 순서: c[:2] 와 [0.025, 0] → 뺍니다.
        pick=np.r_[c[:2]-[.025,0],.035]
        # 값 준비/갱신: b, np → place. 다음 사용: for name, xyz, grip, seconds in [('descend', pick, 0.8, 6), ('close', pick, -0.15, 10), ('lift', np.r_[pick[:2], 0.07], -0.15, 2), ('transfer', np.r_[place[:… 에 전달됩니다.
        # 계산 순서: b[:2] 와 [0.025, 0] → 뺍니다.
        place=np.r_[b[:2]-[.025,0],.035]
        self.move('approach',np.r_[pick[:2],.07],.8,4)
        # --- 조건 분기: perceive is not None를 만족할 때 아래 블록을 실행합니다. ---
        if perceive is not None:
            # 값 준비/갱신: perceive, self → (wc, _). 다음 사용: if np.linalg.norm(wc[:2] - self.cube_estimate[:2]) > 0.004: 에 전달됩니다.
            wc,_=perceive(self,'wrist')
            # --- 조건 분기: np.linalg.norm(wc[:2] - self.cube_estimate[:2]) > 0.004를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: wc[:2] 와 self.cube_estimate[:2] → 뺍니다.
            if np.linalg.norm(wc[:2]-self.cube_estimate[:2])>.004:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Front/wrist position disagreement')
            # 값 준비/갱신: wc → self.cube_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.cube_estimate=wc
        # --- 반복 처리: [('descend', pick, 0.8, 6), ('close', pick, -0.15, 10), ('lift', np.r_[pick[:2], 0.07], -0.15, 2), ('transfer', np.r_[place[:2], 0.07], -0.15, 3), ('lower', place, -0.15, 10), (…에서 항목을 하나씩 받아 (name, xyz, grip, seconds)에 넣습니다. ---
        for name,xyz,grip,seconds in [
            ('descend',pick,.8,6),('close',pick,-.15,10),
            ('lift',np.r_[pick[:2],.07],-.15,2),
            ('transfer',np.r_[place[:2],.07],-.15,3),
            ('lower',place,-.15,10),('release',place,.8,6),
            ('retreat',np.r_[place[:2],.07],.8,2)]:
            self.move(name,xyz,grip,seconds)
        # --- 반복 처리: range(500)에서 항목을 하나씩 받아 _에 넣습니다. ---
        for _ in range(500): mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        # --- 결과 반환: {'success': self.success(), 'trace': self.trace, 'warnings': self.data.warning.number.tolist(), 'min_sigma': self.min_sigma, 'max_condition': self.max_condition, 'input_source':…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return {'success':self.success(),'trace':self.trace,'warnings':self.data.warning.number.tolist(),
                'min_sigma':self.min_sigma,'max_condition':self.max_condition,
                'input_source':'image_estimates' if perceive else 'privileged_teacher'}

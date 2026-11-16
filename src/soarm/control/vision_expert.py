# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Image-targeted SO101 state machine. No fallback to simulator object poses."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import mujoco
import numpy as np
from ..box_task import BoxTask
from ..pick_place import MotionRejected
from ..perception.geometry import PerceptionRejected

# === 자료형/동작 묶음: VisionExpert; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class VisionExpert(BoxTask):
    # === 처리 단위: __init__ ===
    # 입력: self, observer, **kwargs (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,observer=None,task_mode='cube_box',**kwargs):
        if task_mode not in {'cube_box', 'cube_grasp'}:
            raise ValueError('Unknown task mode')
        self.task_mode = task_mode
        # 값 준비/갱신: observer → self.observer. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.observer=observer
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.collision_checks. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.collision_checks=0
        super().__init__(**kwargs)
        # 값 준비/갱신: self → self.site. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.site=self.model.site('grasp_center').id
        # 값 준비/갱신: self → self.orientation_site. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.orientation_site=self.model.site('gripperframe').id
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.control_fps. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.control_fps=30
        # 값 준비/갱신: self → self.after_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.after_step=self.check_contacts
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.branch_sign=None;self.guard(self.data.qpos[:5])

    # === 처리 단위: reset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preflight_pick_place.py, src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py, tests/test_real_condition_scene.py
    def reset(self):
        super().reset()
        # 값 준비/갱신: self → self.site. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.site=self.model.site('grasp_center').id
        # 값 준비/갱신: self → self.orientation_site. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.orientation_site=self.model.site('gripperframe').id
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.branch_sign=None;self.guard(self.data.qpos[:5])
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.collision_checks. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.collision_checks=0

    # === 처리 단위: observed_cube ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/pick_place.py, tests/test_vision_recording.py
    def observed_cube(self):
        # --- 조건 분기: self.cube_estimate is None를 만족할 때 아래 블록을 실행합니다. ---
        if self.cube_estimate is None:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('No image-estimated cube pose; simulator truth fallback is forbidden')
        # --- 결과 반환: self.cube_estimate.copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.cube_estimate.copy()

    # === 처리 단위: check_contacts ===
    # 입력: self, task, phase (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, tests/test_real_condition_scene.py, tests/test_reference_recording.py
    def check_contacts(self,task,phase):
        # 값 준비/갱신: self → (m, d). 다음 사용: robot = set(range(1, m.body('cube').id)) - {m.body('box').id} 에 전달됩니다.
        m,d=self.model,self.data;self.collision_checks+=1
        # 값 준비/갱신: m, range, set → robot. 다음 사용: if (b1 in robot) != (b2 in robot): 에 전달됩니다.
        # 계산 순서: set(range(1, m.body('cube').id)) 와 {m.body('box').id} → 뺍니다.
        robot=set(range(1,m.body('cube').id))-{m.body('box').id}
        # 값 준비/갱신: m → allowed_grasp. 다음 사용: if other == cube and arm in allowed_grasp: 에 전달됩니다.
        allowed_grasp={m.body('gripper').id,m.body('moving_jaw_so101_v1').id}
        # 값 준비/갱신: m → cube. 다음 사용: if other == cube and arm in allowed_grasp: 에 전달됩니다.
        cube=m.body('cube').id
        # --- 반복 처리: d.contact에서 항목을 하나씩 받아 contact에 넣습니다. ---
        for contact in d.contact:
            # --- 조건 분기: contact.dist >= -0.001를 만족할 때 아래 블록을 실행합니다. ---
            if contact.dist>=-.001:continue
            # 값 준비/갱신: contact, int, m → b1. 다음 사용: if (b1 in robot) != (b2 in robot): 에 전달됩니다.
            b1=int(m.geom_bodyid[contact.geom1]);b2=int(m.geom_bodyid[contact.geom2])
            # --- 조건 분기: (b1 in robot) != (b2 in robot)를 만족할 때 아래 블록을 실행합니다. ---
            if (b1 in robot) != (b2 in robot):
                # 값 준비/갱신: b1, b2, robot → other. 다음 사용: if other == cube and arm in allowed_grasp: 에 전달됩니다.
                other=b2 if b1 in robot else b1;arm=b1 if b1 in robot else b2
                # --- 조건 분기: other == cube and arm in allowed_grasp를 만족할 때 아래 블록을 실행합니다. ---
                if other==cube and arm in allowed_grasp:continue
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected(f'Robot/environment collision in {phase}: {m.geom(contact.geom1).name}/{m.geom(contact.geom2).name}, penetration={contact.dist}')
            # --- 조건 분기: b1 in robot and b2 in robot를 만족할 때 아래 블록을 실행합니다. ---
            if b1 in robot and b2 in robot:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected(f'Robot self-contact in {phase}: {contact.dist}')
        # --- 조건 분기: phase in {'descend', 'lift', 'lower', 'retreat'}를 만족할 때 아래 블록을 실행합니다. ---
        if phase in {'descend','lift','lower','retreat','grasp_hold'}:
            # 값 준비/갱신: d, self → axis. 다음 사용: if np.dot(axis, [0, 0, -1]) < np.cos(0.03): 에 전달됩니다.
            axis=d.site_xmat[self.orientation_site].reshape(3,3)[:,0]
            # --- 조건 분기: np.dot(axis, [0, 0, -1]) < np.cos(0.03)를 만족할 때 아래 블록을 실행합니다. ---
            if np.dot(axis,[0,0,-1])<np.cos(.03):raise MotionRejected('Vertical phase lost downward tool orientation')

    # === 처리 단위: _fresh ===
    # 입력: self, camera, required (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py
    def _fresh(self,camera,required):
        # --- 조건 분기: self.observer is None를 만족할 때 아래 블록을 실행합니다. ---
        if self.observer is None:raise PerceptionRejected('Vision observer is required')
        # --- 결과 반환: self.observer.observe(camera, required)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.observer.observe(camera,required)

    # === 처리 단위: _set_cube ===
    # 입력: self, pose (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py
    def _set_cube(self,pose):
        # 값 준비/갱신: float, np, pose → self.cube_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube_estimate=np.asarray(pose['center_world'],float)
        # --- 조건 분기: self.cube_estimate.shape != (3,) or not np.isfinite(self.cube_estimate).all()를 만족할 때 아래 블록을 실행합니다. ---
        if self.cube_estimate.shape!=(3,) or not np.isfinite(self.cube_estimate).all():raise PerceptionRejected('Invalid measured cube pose')

    # === 처리 단위: run ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_training_environment.py, scripts/install_yolo_runtime.py, scripts/preflight_pick_place.py, scripts/preview_scene.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_teleop_pipeline.py, tests/test_vision_recording.py
    def run(self):
        # --- 결과 반환: self.run_vision()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.run_vision()

    # === 처리 단위: placement_plan ===
    # 입력: self, box, clearance (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py, tests/test_real_condition_scene.py
    def placement_plan(self, box, clearance):
        # 값 준비/갱신: box, float → release_z. 다음 사용: place = np.r_[np.asarray(box['center_world'])[:2], release_z] 에 전달됩니다.
        # 계산 순서: float(box['rim_z_m']) 와 0.015 → 더합니다.
        release_z = float(box['rim_z_m']) + .015
        # 값 준비/갱신: box, np, release_z → place. 다음 사용: return (place, max(clearance, release_z + 0.01)) 에 전달됩니다.
        place = np.r_[np.asarray(box['center_world'])[:2], release_z]
        # --- 결과 반환: (place, max(clearance, release_z + 0.01))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: release_z 와 0.01 → 더합니다.
        return place, max(clearance, release_z + .01)

    # === 처리 단위: approach_clearance ===
    # 입력: self, cube, box (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/vision_expert.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_real_condition_scene.py
    def approach_clearance(self, cube, box):
        # --- 결과 반환: max(float(cube['top_z_m']) + 0.015, float(box['rim_z_m']) + 0.03)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: float(box['rim_z_m']) 와 0.03 → 더합니다.
        # 계산 순서: float(cube['top_z_m']) 와 0.015 → 더합니다.
        return max(float(cube['top_z_m'])+.015, float(box['rim_z_m'])+.03)

    # === 처리 단위: run_vision ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_mechanics.py, src/soarm/control/validate_vision.py, src/soarm/control/vision_expert.py
    def run_vision(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.trace. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.trace=[]
        evaluation_initial_z = float(self.data.body('cube').xpos[2])
        # 값 준비/갱신: self → front. 다음 사용: self._set_cube(front['cube']) 에 전달됩니다.
        front=self._fresh('front',{'cube','box'})
        self._set_cube(front['cube']);self.box_estimate=np.array(front['box']['center_world'])
        # Target the calibrated project grasp site, not a fixed world-X TCP offset.
        # Tip reference sits 7.5mm below the desired cube center in this simulated jaw geometry.
        # 값 준비/갱신: np, self → grasp. 다음 사용: self.move('approach', np.r_[grasp[:2], clearance], 0.8, 4) 에 전달됩니다.
        # 계산 순서: self.cube_estimate[2] 와 0.0075 → 뺍니다.
        grasp=np.r_[self.cube_estimate[:2],self.cube_estimate[2]-.0075]
        # 값 준비/갱신: float, front → rim. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        rim=float(front['box']['rim_z_m'])
        # 값 준비/갱신: front, self → clearance. 다음 사용: self.move('approach', np.r_[grasp[:2], clearance], 0.8, 4) 에 전달됩니다.
        clearance=self.approach_clearance(front['cube'],front['box'])
        self.move('approach',np.r_[grasp[:2],clearance],.8,4)
        # 값 준비/갱신: self → wrist. 다음 사용: if np.linalg.norm(np.array(wrist['center_world'])[:2] - self.cube_estimate[:2]) > 0.004: 에 전달됩니다.
        wrist=self._fresh('wrist',{'cube'})['cube']
        # --- 조건 분기: np.linalg.norm(np.array(wrist['center_world'])[:2] - self.cube_estimate[:2]) > 0.004를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.array(wrist['center_world'])[:2] 와 self.cube_estimate[:2] → 뺍니다.
        if np.linalg.norm(np.array(wrist['center_world'])[:2]-self.cube_estimate[:2])>.004:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Front/wrist cube discrepancy exceeds 4mm')
        self._set_cube(wrist)
        # 값 준비/갱신: np, self → adjusted. 다음 사용: self.move('align', np.r_[adjusted[:2], clearance], 0.8, 2) 에 전달됩니다.
        # 계산 순서: self.cube_estimate[2] 와 0.0075 → 뺍니다.
        adjusted=np.r_[self.cube_estimate[:2],self.cube_estimate[2]-.0075]
        # Small horizontal refinement occurs only above the object, before descent.
        self.move('align',np.r_[adjusted[:2],clearance],.8,2)
        self.move('descend',adjusted,.8,6)
        # 값 준비/갱신: self → before_close. 다음 사용: if np.linalg.norm(np.array(before_close['center_world'])[:2] - self.cube_estimate[:2]) > 0.004: 에 전달됩니다.
        before_close=self._fresh('wrist',{'cube'})['cube']
        # --- 조건 분기: np.linalg.norm(np.array(before_close['center_world'])[:2] - self.cube_estimate[:2]) > 0.004를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: np.array(before_close['center_world'])[:2] 와 self.cube_estimate[:2] → 뺍니다.
        if np.linalg.norm(np.array(before_close['center_world'])[:2]-self.cube_estimate[:2])>.004:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Object moved outside locked vertical grasp path')
        self._set_cube(before_close)
        self.move('close',adjusted,-.15,10)
        self.move('lift',np.r_[adjusted[:2],clearance],-.15,3)
        if self.task_mode == 'cube_grasp':
            # Truth is evaluator-only; it never supplies a motion target.
            initial_z = evaluation_initial_z
            samples = []
            previous = self.after_step
            def evaluate_hold(task, phase):
                if previous is not None:
                    previous(task, phase)
                cube_id = task.model.body('cube').id
                touching = set()
                for contact in task.data.contact:
                    bodies = {int(task.model.geom_bodyid[contact.geom1]),
                              int(task.model.geom_bodyid[contact.geom2])}
                    if cube_id in bodies:
                        touching.update(bodies - {cube_id})
                jaws = {task.model.body('gripper').id,
                        task.model.body('moving_jaw_so101_v1').id}
                samples.append((float(task.data.body('cube').xpos[2]), jaws <= touching))
            self.after_step = evaluate_hold
            try:
                self.move('grasp_hold',np.r_[adjusted[:2],clearance],-.15,1)
            finally:
                self.after_step = previous
            passed = bool(samples and all(z > initial_z + .015 and contact
                                          for z, contact in samples))
            return {'success': passed, 'task_mode': self.task_mode,
                    'input_source': getattr(self.observer,'source','unknown'),
                    'trace': self.trace, 'collision_checks': self.collision_checks,
                    'min_sigma': self.min_sigma, 'max_condition': self.max_condition,
                    'grasp_evaluation': {'minimum_lift_m': .015, 'hold_seconds': 1.,
                        'samples': len(samples), 'bilateral_contact_required': True,
                        'minimum_cube_z_m': min((z for z, _ in samples), default=None)},
                    'perception_events': getattr(self.observer,'events',[])}
        # 값 준비/갱신: self → fresh_box. 다음 사용: self.box_estimate = np.asarray(fresh_box['center_world'], float) 에 전달됩니다.
        fresh_box=self._fresh('front',{'box'})['box']
        # 값 준비/갱신: float, fresh_box, np → self.box_estimate. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.box_estimate=np.asarray(fresh_box['center_world'],float)
        # Opening occurs above rim clearance, so the jaw need not spread inside narrow walls.
        # 값 준비/갱신: clearance, fresh_box, self → (place, transfer_z). 다음 사용: self.move('transfer', np.r_[place[:2], transfer_z], -0.15, 3) 에 전달됩니다.
        place,transfer_z=self.placement_plan(fresh_box,clearance)
        self.move('transfer',np.r_[place[:2],transfer_z],-.15,3)
        self.move('lower',place,-.15,4)
        self.move('release',place,.8,6)
        self.move('retreat',np.r_[place[:2],transfer_z],.8,3)
        # Settling uses the same held-control clock and guards, and can be recorded.
        self.move('settle',np.r_[place[:2],transfer_z],.8,1)
        mujoco.mj_forward(self.model,self.data)
        # 값 준비/갱신: getattr, max, self, t → result. 다음 사용: return result 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. self.trace에서 값을 꺼내 t에 대입합니다.
        #   마지막: t['max_xy_error_m']를 요청될 때 하나씩 생성합니다.
        result={'success':self.success(),'input_source':getattr(self.observer,'source','unknown'),
                'trace':self.trace,'collision_checks':self.collision_checks,
                'max_vertical_xy_error_m':max(t['max_xy_error_m'] for t in self.trace),
                'min_sigma':self.min_sigma,'max_condition':self.max_condition,
                'perception_events':getattr(self.observer,'events',[])}
        # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return result

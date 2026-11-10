# === 파일 역할: 시뮬레이션 작업의 공통 모델·영상·상태 처리 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Contact-based SO101 pick/place preflight. No dataset recording or hardware IO."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares

# 값 준비/갱신: Path, __file__ → ROOT. 다음 사용: spec = mujoco.MjSpec.from_file(str(ROOT / scene)) 에 전달됩니다.
ROOT = Path(__file__).resolve().parents[2]

# === 자료형/동작 묶음: MotionRejected; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class MotionRejected(RuntimeError):
    """A proposed or measured motion violates the task constraints."""


# === 자료형/동작 묶음: Task; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class Task:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → MIN_SINGULAR_VALUE. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    MIN_SINGULAR_VALUE = 0.005
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → MAX_CONDITION. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    MAX_CONDITION = 100.0
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → ROTATION_LENGTH. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    ROTATION_LENGTH = 0.1  # metres: scale angular Jacobian rows
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → VERTICAL_XY_TOL. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    VERTICAL_XY_TOL = 0.002
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → ALIGN_TOL. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    ALIGN_TOL = 0.004

    # === 처리 단위: __init__ ===
    # 입력: self, scene (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, scene="scenes/pick_place.xml"):
        # 값 준비/갱신: ROOT, mujoco, scene, str → spec. 다음 사용: spec.body('gripper').add_geom(name='fixed_pad', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.003, 0, -0.088], size=[0.004, 0.012, 0.012], friction=[2, 0.02, 0.002… 에 전달됩니다.
        # 계산 순서: ROOT 와 scene → 나눕니다.
        spec = mujoco.MjSpec.from_file(str(ROOT / scene))
        # Explicit flat rubber contact pads on the project simulation only.
        spec.body('gripper').add_geom(name='fixed_pad', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.003, 0, -0.088], size=[0.004,0.012,0.012], friction=[2,0.02,0.002], rgba=[0.1,0.1,0.1,1])
        spec.body('moving_jaw_so101_v1').add_geom(name='moving_pad', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.008,-0.065,0.019], size=[0.004,0.012,0.012], friction=[2,0.02,0.002], rgba=[0.1,0.1,0.1,1])
        spec.body('gripper').add_site(name='grasp_center', pos=[0.0171,-0.000218121,-0.0981274], size=[0.002], rgba=[0,1,0,1])
        # --- 조건 분기: scene == 'scenes/cube_box.xml'를 만족할 때 아래 블록을 실행합니다. ---
        if scene == 'scenes/cube_box.xml':
            # Initial estimate: local -Z tilted 20 degrees toward the grasp site.
            # User measurement frame is unresolved; do not claim physical calibration.
            # User-confirmed right-side mount: local -Y is robot right
            # at the nominal downward grasp pose. Distances remain provisional.
            # 값 준비/갱신: np → offset. 다음 사용: horizontal = np.array([-0.0079, -0.000218121]) - offset[:2] 에 전달됩니다.
            offset = np.array([0.0161,-0.0464,0.])
            # 값 준비/갱신: np, offset → horizontal. 다음 사용: horizontal /= np.linalg.norm(horizontal) 에 전달됩니다.
            # 계산 순서: np.array([-0.0079, -0.000218121]) 와 offset[:2] → 뺍니다.
            horizontal = np.array([-0.0079,-0.000218121])-offset[:2]
            # 값 준비/갱신: horizontal, np → horizontal. 다음 사용: forward = np.r_[np.sin(angle) * horizontal, -np.cos(angle)] 에 전달됩니다.
            horizontal /= np.linalg.norm(horizontal)
            # 값 준비/갱신: np → angle. 다음 사용: forward = np.r_[np.sin(angle) * horizontal, -np.cos(angle)] 에 전달됩니다.
            angle = np.deg2rad(20.)
            # 값 준비/갱신: angle, horizontal, np → forward. 다음 사용: right = np.cross(forward, [0.0, 1.0, 0.0]) 에 전달됩니다.
            # 계산 순서: np.sin(angle) 와 horizontal → 곱합니다 (배열이면 원소별 곱).
            forward = np.r_[np.sin(angle)*horizontal,-np.cos(angle)]
            # 값 준비/갱신: forward, np → right. 다음 사용: up = np.cross(right, forward) 에 전달됩니다.
            right = np.cross(forward,[0.,1.,0.]); right /= np.linalg.norm(right)
            # 값 준비/갱신: forward, np, right → up. 다음 사용: mujoco.mju_mat2Quat(quat, np.column_stack([right, up, -forward]).ravel()) 에 전달됩니다.
            up = np.cross(right,forward)
            # 값 준비/갱신: np → quat. 다음 사용: mujoco.mju_mat2Quat(quat, np.column_stack([right, up, -forward]).ravel()) 에 전달됩니다.
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat,np.column_stack([right,up,-forward]).ravel())
            spec.body('gripper').add_camera(name='wrist', pos=offset, quat=quat, fovy=60)
        self.configure_scene_spec(spec)
        # 값 준비/갱신: spec → self.model. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.model = spec.compile()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.model.actuator_forcerange[5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.model.actuator_forcerange[5] = [-0.5, 0.5]
        # 값 준비/갱신: mujoco, self → self.data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data = mujoco.MjData(self.model)
        # 값 준비/갱신: mujoco, self → self.ik_data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.ik_data = mujoco.MjData(self.model)
        # 값 준비/갱신: self → self.site. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.site = self.model.site('gripperframe').id
        # 값 준비/갱신: mujoco, self → self.guard_data. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.guard_data = mujoco.MjData(self.model)
        # 값 준비/갱신: self → self.cube. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cube = self.model.body('cube').id
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.on_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.on_step = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.on_control. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.on_control = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.after_step. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.after_step = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.control_fps. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.control_fps = None
        self.reset()

    # === 처리 단위: configure_scene_spec ===
    # 입력: self, spec (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/audit_display_mapping.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py
    def configure_scene_spec(self, spec):
        """Subclass scene customization before static collision bounds are compiled."""

    # === 처리 단위: reset ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preflight_pick_place.py, src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py, tests/test_real_condition_scene.py
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # 값 준비/갱신: self → self.data.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.data.ctrl[:] = self.data.qpos[:6]
        mujoco.mj_forward(self.model, self.data)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self._control_index. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self._control_index = 0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self._last_control_time. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self._last_control_time = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.trace. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.trace = []
        # 값 준비/갱신: float → self.min_sigma. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.min_sigma = float('inf')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.max_condition. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.max_condition = 0.0
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.branch_sign = None
        self.guard(self.data.qpos[:5])

    # === 처리 단위: control_command ===
    # 입력: self, target (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/pick_place.py, src/soarm/recording/check_api.py, tests/test_vision_recording.py
    def control_command(self, target):
        """Rate-limited targets; optional true zero-order hold at a 30Hz control clock."""
        # 값 준비/갱신: self → d. 다음 사용: return (d.ctrl + np.clip(target - d.ctrl, -0.001, 0.001), True) 에 전달됩니다.
        d=self.data
        # --- 조건 분기: self.control_fps is None를 만족할 때 아래 블록을 실행합니다. ---
        if self.control_fps is None:
            # --- 결과 반환: (d.ctrl + np.clip(target - d.ctrl, -0.001, 0.001), True)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            # 계산 순서: target 와 d.ctrl → 뺍니다.
            # 계산 순서: d.ctrl 와 np.clip(target - d.ctrl, -0.001, 0.001) → 더합니다.
            return d.ctrl+np.clip(target-d.ctrl,-0.001,0.001),True
        # 값 준비/갱신: self → due. 다음 사용: if d.time + 1e-10 < due: 에 전달됩니다.
        # 계산 순서: self._control_index 와 self.control_fps → 나눕니다.
        due=self._control_index/self.control_fps
        # --- 조건 분기: d.time + 1e-10 < due를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: d.time 와 1e-10 → 더합니다.
        if d.time+1e-10<due:return d.ctrl.copy(),False
        # 값 준비/갱신: d, self → duration. 다음 사용: command = d.ctrl + np.clip(target - d.ctrl, -0.5 * duration, 0.5 * duration) 에 전달됩니다.
        # 계산 순서: d.time 와 self._last_control_time → 뺍니다.
        # 계산 순서: 1 와 self.control_fps → 나눕니다.
        duration=1/self.control_fps if self._last_control_time is None else d.time-self._last_control_time
        # 값 준비/갱신: d, duration, np, target → command. 다음 사용: return (command, True) 에 전달됩니다.
        # 계산 순서: 0.5 와 duration → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: -0.5 와 duration → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: target 와 d.ctrl → 뺍니다.
        # 계산 순서: d.ctrl 와 np.clip(target - d.ctrl, -0.5 * duration, 0.5 * duration) → 더합니다.
        command=d.ctrl+np.clip(target-d.ctrl,-.5*duration,.5*duration)
        # 값 준비/갱신: d, float → self._last_control_time. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self._last_control_time=float(d.time)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self._control_index. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self._control_index+=1
        # --- 결과 반환: (command, True)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return command,True

    # === 처리 단위: observed_cube ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/pick_place.py, tests/test_vision_recording.py
    def observed_cube(self):
        # Baseline Task is an explicitly privileged teacher. Vision tasks override this.
        # --- 결과 반환: self.data.body('cube').xpos.copy()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.data.body('cube').xpos.copy()

    # === 처리 단위: metrics ===
    # 입력: self, q (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/pick_place.py, tests/test_motion_guards.py
    def metrics(self, q):
        # 값 준비/갱신: self → (m, d). 다음 사용: d.qpos[:5] = q 에 전달됩니다.
        m, d = self.model, self.guard_data
        # 값 준비/갱신: q → d.qpos[:5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        d.qpos[:5] = q
        mujoco.mj_forward(m, d)
        # 값 준비/갱신: m, np → jp. 다음 사용: mujoco.mj_jacSite(m, d, jp, jr, self.site) 에 전달됩니다.
        jp = np.zeros((3, m.nv))
        # 값 준비/갱신: m, np → jr. 다음 사용: mujoco.mj_jacSite(m, d, jp, jr, self.site) 에 전달됩니다.
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.site)
        # 값 준비/갱신: jp, jr, np, self → spatial. 다음 사용: sv = np.linalg.svd(spatial, compute_uv=False) 에 전달됩니다.
        # 계산 순서: self.ROTATION_LENGTH 와 jr[:, :5] → 곱합니다 (배열이면 원소별 곱).
        spatial = np.vstack([jp[:, :5], self.ROTATION_LENGTH * jr[:, :5]])
        # 값 준비/갱신: np, spatial → sv. 다음 사용: return (float(sv[-1]), float(sv[0] / max(sv[-1], 1e-15)), float(np.linalg.det(square))) 에 전달됩니다.
        sv = np.linalg.svd(spatial, compute_uv=False)
        # Square task Jacobian: xyz, radial-plane pitch, tool-axis roll.
        # 값 준비/갱신: d, m, self → radial. 다음 사용: if np.linalg.norm(radial) < 0.01: 에 전달됩니다.
        # 계산 순서: d.site_xpos[self.site][:2] 와 d.xpos[m.body('shoulder').id][:2] → 뺍니다.
        radial = d.site_xpos[self.site][:2] - d.xpos[m.body('shoulder').id][:2]
        # --- 조건 분기: np.linalg.norm(radial) < 0.01를 만족할 때 아래 블록을 실행합니다. ---
        if np.linalg.norm(radial) < 0.01:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Tool too close to shoulder axis')
        # 값 준비/갱신: np, radial → tangent. 다음 사용: square = np.vstack([jp[:, :5], self.ROTATION_LENGTH * tangent @ jr[:, :5], self.ROTATION_LENGTH * axis @ jr[:, :5]]) 에 전달됩니다.
        # 계산 순서: np.r_[-radial[1], radial[0], 0.0] 와 np.linalg.norm(radial) → 나눕니다.
        tangent = np.r_[-radial[1], radial[0], 0.] / np.linalg.norm(radial)
        # 값 준비/갱신: d, getattr, self → axis. 다음 사용: square = np.vstack([jp[:, :5], self.ROTATION_LENGTH * tangent @ jr[:, :5], self.ROTATION_LENGTH * axis @ jr[:, :5]]) 에 전달됩니다.
        axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3, 3)[:, 0]
        # 값 준비/갱신: axis, jp, jr, np, self, tangent → square. 다음 사용: return (float(sv[-1]), float(sv[0] / max(sv[-1], 1e-15)), float(np.linalg.det(square))) 에 전달됩니다.
        # 계산 순서: self.ROTATION_LENGTH 와 axis → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.ROTATION_LENGTH * axis 와 jr[:, :5] → 행렬 곱을 계산합니다.
        # 계산 순서: self.ROTATION_LENGTH 와 tangent → 곱합니다 (배열이면 원소별 곱).
        # 계산 순서: self.ROTATION_LENGTH * tangent 와 jr[:, :5] → 행렬 곱을 계산합니다.
        square = np.vstack([jp[:, :5], self.ROTATION_LENGTH*tangent@jr[:, :5], self.ROTATION_LENGTH*axis@jr[:, :5]])
        # --- 결과 반환: (float(sv[-1]), float(sv[0] / max(sv[-1], 1e-15)), float(np.linalg.det(square)))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 계산 순서: sv[0] 와 max(sv[-1], 1e-15) → 나눕니다.
        return float(sv[-1]), float(sv[0]/max(sv[-1],1e-15)), float(np.linalg.det(square))

    # === 처리 단위: guard ===
    # 입력: self, q (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/replay_hardware.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py, tests/test_motion_guards.py, tests/test_reference_recording.py
    def guard(self, q):
        # 값 준비/갱신: q, self → (sigma, condition, determinant). 다음 사용: sign = np.sign(determinant) 에 전달됩니다.
        sigma, condition, determinant = self.metrics(q)
        # 값 준비/갱신: determinant, np → sign. 다음 사용: if self.branch_sign is not None and sign != self.branch_sign: 에 전달됩니다.
        sign = np.sign(determinant)
        # --- 조건 분기: sigma < self.MIN_SINGULAR_VALUE or condition > self.MAX_CONDITION or abs(determinant) < 1e-08를 만족할 때 아래 블록을 실행합니다. ---
        if sigma < self.MIN_SINGULAR_VALUE or condition > self.MAX_CONDITION or abs(determinant) < 1e-8:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected(f'Singularity margin violated: sigma={sigma}, condition={condition}, det={determinant}')
        # --- 조건 분기: self.branch_sign is not None and sign != self.branch_sign를 만족할 때 아래 블록을 실행합니다. ---
        if self.branch_sign is not None and sign != self.branch_sign:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Kinematic branch change rejected')
        # 값 준비/갱신: sign → self.branch_sign. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.branch_sign = sign
        # 값 준비/갱신: min, self, sigma → self.min_sigma. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.min_sigma = min(self.min_sigma, sigma)
        # 값 준비/갱신: condition, max, self → self.max_condition. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.max_condition = max(self.max_condition, condition)

    # === 처리 단위: guard_segment ===
    # 입력: self, start, end (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/initial_transition.py, src/soarm/control/replay_hardware.py, src/soarm/control/teleop_mujoco.py, src/soarm/pick_place.py, tests/test_motion_guards.py
    def guard_segment(self, start, end):
        # Reject discontinuous IK changes; sample the connecting joint segment.
        # --- 조건 분기: np.max(np.abs(end - start)) > 0.25를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: end 와 start → 뺍니다.
        if np.max(np.abs(end-start)) > 0.25:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Discontinuous IK branch/joint jump')
        # 값 준비/갱신: end, int, max, np, start → count. 다음 사용: for fraction in np.linspace(0, 1, count + 1): 에 전달됩니다.
        # 계산 순서: end 와 start → 뺍니다.
        # 계산 순서: np.max(np.abs(end - start)) 와 0.005 → 나눕니다.
        count = max(1, int(np.ceil(np.max(np.abs(end-start))/0.005)))
        # --- 반복 처리: np.linspace(0, 1, count + 1)에서 항목을 하나씩 받아 fraction에 넣습니다. ---
        # 계산 순서: count 와 1 → 더합니다.
        for fraction in np.linspace(0, 1, count+1):
            # 계산 순서: end 와 start → 뺍니다.
            # 계산 순서: fraction 와 end - start → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: start 와 fraction * (end - start) → 더합니다.
            self.guard(start + fraction*(end-start))

    # === 처리 단위: ik ===
    # 입력: self, xyz, seed (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/perception/estimate_scene.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/training/prepare_detection.py
    def ik(self, xyz, seed=None):
        # Five arm DOFs: position plus downward approach axis (free yaw).
        # 값 준비/갱신: self → (m, d). 다음 사용: d.qpos[:5] = q 에 전달됩니다.
        m, d = self.model, self.ik_data
        # === 처리 단위: residual ===
        # 입력: q
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def residual(q):
            # 값 준비/갱신: q → d.qpos[:5]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            d.qpos[:5] = q
            mujoco.mj_forward(m, d)
            # 값 준비/갱신: d, getattr, self → axis. 다음 사용: return np.r_[d.site_xpos[self.site] - xyz, 0.1 * (axis - [0, 0, -1]), 0.01 * q[4]] 에 전달됩니다.
            axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3, 3)[:, 0]
            # --- 결과 반환: np.r_[d.site_xpos[self.site] - xyz, 0.1 * (axis - [0, 0, -1]), 0.01 * q[4]]를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            # 계산 순서: 0.01 와 q[4] → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: axis 와 [0, 0, -1] → 뺍니다.
            # 계산 순서: 0.1 와 axis - [0, 0, -1] → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: d.site_xpos[self.site] 와 xyz → 뺍니다.
            return np.r_[d.site_xpos[self.site] - xyz, 0.1 * (axis - [0, 0, -1]), 0.01*q[4]]
        # 값 준비/갱신: m → (lo, hi). 다음 사용: solutions = [least_squares(residual, np.clip(q, lo + 1e-06, hi - 1e-06), bounds=(lo, hi), max_nfev=250) for q in seeds] 에 전달됩니다.
        lo, hi = m.actuator_ctrlrange[:5].T
        # 값 준비/갱신: seed, self → seeds. 다음 사용: solutions = [least_squares(residual, np.clip(q, lo + 1e-06, hi - 1e-06), bounds=(lo, hi), max_nfev=250) for q in seeds] 에 전달됩니다.
        seeds = [seed] if seed is not None else [self.data.qpos[:5], [0,-0.8,0.8,1,0], [0,0.8,-0.8,-1,0]]
        # 값 준비/갱신: hi, least_squares, lo, np, q, residual, seeds → solutions. 다음 사용: best = min(solutions, key=lambda x: np.linalg.norm(x.fun)) 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. seeds에서 값을 꺼내 q에 대입합니다.
        #   마지막: least_squares(residual, np.clip(q, lo + 1e-06, hi - 1e-06), bounds=(lo, hi), max_nfev=250)를 계산하여 리스트에 순서대로 모읍니다.
        # 계산 순서: hi 와 1e-06 → 뺍니다.
        # 계산 순서: lo 와 1e-06 → 더합니다.
        solutions = [least_squares(residual, np.clip(q, lo+1e-6, hi-1e-6), bounds=(lo, hi), max_nfev=250) for q in seeds]
        # 값 준비/갱신: min, np, solutions, x → best. 다음 사용: if np.linalg.norm(best.fun) > 0.005: 에 전달됩니다.
        best = min(solutions, key=lambda x: np.linalg.norm(x.fun))
        # --- 조건 분기: np.linalg.norm(best.fun) > 0.005를 만족할 때 아래 블록을 실행합니다. ---
        if np.linalg.norm(best.fun) > 0.005:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError(f'IK unreachable {xyz}: residual={best.fun}')
        self.guard(best.x)
        # --- 결과 반환: best.x를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return best.x

    # === 처리 단위: move ===
    # 입력: self, name, xyz, grip, seconds (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, tests/test_motion_guards.py, tests/test_web_controller.py
    def move(self, name, xyz, grip, seconds=2.0):
        # 값 준비/갱신: grip, np, self, xyz → target. 다음 사용: target = np.clip(target, *m.actuator_ctrlrange.T) 에 전달됩니다.
        target = np.r_[self.ik(np.asarray(xyz)), grip]
        # 값 준비/갱신: self → (m, d). 다음 사용: target = np.clip(target, *m.actuator_ctrlrange.T) 에 전달됩니다.
        m, d = self.model, self.data
        # 값 준비/갱신: m, np, target → target. 다음 사용: count = max(1, int(np.ceil(np.max(np.abs(target[:5] - d.ctrl[:5])) / 0.005))) 에 전달됩니다.
        target = np.clip(target, *m.actuator_ctrlrange.T)
        # --- 조건 분기: name == 'approach'를 만족할 때 아래 블록을 실행합니다. ---
        if name == 'approach':
            # 값 준비/갱신: d, int, max, np, target → count. 다음 사용: for fraction in np.linspace(0, 1, count + 1): 에 전달됩니다.
            # 계산 순서: target[:5] 와 d.ctrl[:5] → 뺍니다.
            # 계산 순서: np.max(np.abs(target[:5] - d.ctrl[:5])) 와 0.005 → 나눕니다.
            count = max(1, int(np.ceil(np.max(np.abs(target[:5]-d.ctrl[:5]))/0.005)))
            # --- 반복 처리: np.linspace(0, 1, count + 1)에서 항목을 하나씩 받아 fraction에 넣습니다. ---
            # 계산 순서: count 와 1 → 더합니다.
            for fraction in np.linspace(0,1,count+1):
                # 계산 순서: target[:5] 와 d.ctrl[:5] → 뺍니다.
                # 계산 순서: fraction 와 target[:5] - d.ctrl[:5] → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: d.ctrl[:5] 와 fraction * (target[:5] - d.ctrl[:5]) → 더합니다.
                self.guard(d.ctrl[:5]+fraction*(target[:5]-d.ctrl[:5]))
        # 값 준비/갱신: d, self → start_xyz. 다음 사용: if vertical and np.linalg.norm(start_xyz[:2] - np.asarray(xyz)[:2]) > self.VERTICAL_XY_TOL: 에 전달됩니다.
        start_xyz = d.site_xpos[self.site].copy()
        # 값 준비/갱신: d, float → start_grip. 다음 사용: target = np.r_[self.ik(waypoint, seed=d.qpos[:5]), start_grip + fraction * (grip - start_grip)] 에 전달됩니다.
        start_grip = float(d.ctrl[5])
        # 값 준비/갱신: name → vertical. 다음 사용: if vertical and np.linalg.norm(start_xyz[:2] - np.asarray(xyz)[:2]) > self.VERTICAL_XY_TOL: 에 전달됩니다.
        vertical = name in {'descend','lift','lower','retreat'}
        # --- 조건 분기: vertical and np.linalg.norm(start_xyz[:2] - np.asarray(xyz)[:2]) > self.VERTICAL_XY_TOL를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: start_xyz[:2] 와 np.asarray(xyz)[:2] → 뺍니다.
        if vertical and np.linalg.norm(start_xyz[:2]-np.asarray(xyz)[:2]) > self.VERTICAL_XY_TOL:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise MotionRejected('Vertical move requested before XY alignment')
        # --- 조건 분기: name == 'descend'를 만족할 때 아래 블록을 실행합니다. ---
        if name == 'descend':
            # 값 준비/갱신: d → center. 다음 사용: if np.linalg.norm(center[:2] - cube[:2]) > self.ALIGN_TOL or center[2] < cube[2] + 0.02: 에 전달됩니다.
            center = d.site('grasp_center').xpos
            # 값 준비/갱신: self → cube. 다음 사용: if np.linalg.norm(center[:2] - cube[:2]) > self.ALIGN_TOL or center[2] < cube[2] + 0.02: 에 전달됩니다.
            cube = self.observed_cube()
            # --- 조건 분기: np.linalg.norm(center[:2] - cube[:2]) > self.ALIGN_TOL or center[2] < cube[2] + 0.02를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: cube[2] 와 0.02 → 더합니다.
            # 계산 순서: center[:2] 와 cube[:2] → 뺍니다.
            if np.linalg.norm(center[:2]-cube[:2]) > self.ALIGN_TOL or center[2] < cube[2]+0.02:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Gripper must first align above the object')
            # --- 조건 분기: d.qpos[5] < 0.7를 만족할 때 아래 블록을 실행합니다. ---
            if d.qpos[5] < 0.7:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Gripper must be open before descent')
        # --- 조건 분기: name == 'close'를 만족할 때 아래 블록을 실행합니다. ---
        if name == 'close':
            # --- 조건 분기: not self.trace or self.trace[-1]['phase'] != 'descend'를 만족할 때 아래 블록을 실행합니다. ---
            if not self.trace or self.trace[-1]['phase'] != 'descend':
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Grip requires completed vertical descent')
            # 값 준비/갱신: d → center. 다음 사용: if np.linalg.norm(center[:2] - self.observed_cube()[:2]) > self.ALIGN_TOL: 에 전달됩니다.
            center = d.site('grasp_center').xpos
            # --- 조건 분기: np.linalg.norm(center[:2] - self.observed_cube()[:2]) > self.ALIGN_TOL를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: center[:2] 와 self.observed_cube()[:2] → 뺍니다.
            if np.linalg.norm(center[:2]-self.observed_cube()[:2]) > self.ALIGN_TOL:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Object moved outside the aligned grasp')
            # --- 조건 분기: np.linalg.norm(start_xyz - np.asarray(xyz)) > self.VERTICAL_XY_TOL를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: start_xyz 와 np.asarray(xyz) → 뺍니다.
            if np.linalg.norm(start_xyz-np.asarray(xyz)) > self.VERTICAL_XY_TOL:
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Grip requires settled grasp height')
            # 값 준비/갱신: d, getattr, self → axis. 다음 사용: if np.dot(axis, [0, 0, -1]) < np.cos(0.03): 에 전달됩니다.
            axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3,3)[:,0]
            # --- 조건 분기: np.dot(axis, [0, 0, -1]) < np.cos(0.03)를 만족할 때 아래 블록을 실행합니다. ---
            if np.dot(axis,[0,0,-1]) < np.cos(0.03):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise MotionRejected('Tool approach axis must point down before grip')
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → max_xy_error. 다음 사용: max_xy_error = max(max_xy_error, error) 에 전달됩니다.
        max_xy_error = 0.0

        # 값 준비/갱신: m, round, seconds → steps. 다음 사용: for step in range(steps): 에 전달됩니다.
        # 계산 순서: seconds 와 m.opt.timestep → 나눕니다.
        steps = round(seconds / m.opt.timestep)
        # --- 반복 처리: range(steps)에서 항목을 하나씩 받아 step에 넣습니다. ---
        for step in range(steps):
            # --- 조건 분기: step % 25 == 0 and name != 'approach'를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: step 와 25 → 나머지를 구합니다.
            if step % 25 == 0 and name != 'approach':
                # 값 준비/갱신: max, min, step, steps → fraction. 다음 사용: waypoint = start_xyz + fraction * (np.asarray(xyz) - start_xyz) 에 전달됩니다.
                # 계산 순서: steps 와 0.7 → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: step 와 25 → 더합니다.
                # 계산 순서: step + 25 와 max(1, steps * 0.7) → 나눕니다.
                fraction = min(1.0, (step + 25) / max(1, steps * 0.7))
                # 값 준비/갱신: fraction, np, start_xyz, xyz → waypoint. 다음 사용: waypoint[:2] = np.asarray(xyz)[:2] 에 전달됩니다.
                # 계산 순서: np.asarray(xyz) 와 start_xyz → 뺍니다.
                # 계산 순서: fraction 와 np.asarray(xyz) - start_xyz → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: start_xyz 와 fraction * (np.asarray(xyz) - start_xyz) → 더합니다.
                waypoint = start_xyz + fraction * (np.asarray(xyz) - start_xyz)
                # --- 조건 분기: vertical를 만족할 때 아래 블록을 실행합니다. ---
                if vertical:
                    # 값 준비/갱신: np, xyz → waypoint[:2]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    waypoint[:2] = np.asarray(xyz)[:2]
                # 값 준비/갱신: d, fraction, grip, np, self, start_grip, waypoint → target. 다음 사용: target = np.clip(target, *m.actuator_ctrlrange.T) 에 전달됩니다.
                # 계산 순서: grip 와 start_grip → 뺍니다.
                # 계산 순서: fraction 와 grip - start_grip → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: start_grip 와 fraction * (grip - start_grip) → 더합니다.
                target = np.r_[self.ik(waypoint, seed=d.qpos[:5]), start_grip + fraction * (grip-start_grip)]
                # 값 준비/갱신: m, np, target → target. 다음 사용: self.guard_segment(d.ctrl[:5], target[:5]) 에 전달됩니다.
                target = np.clip(target, *m.actuator_ctrlrange.T)
                self.guard_segment(d.ctrl[:5], target[:5])
            self.guard(d.qpos[:5])
            # 값 준비/갱신: self, target → (next_ctrl, control_due). 다음 사용: self.guard_segment(d.ctrl[:5], next_ctrl[:5]) 에 전달됩니다.
            next_ctrl, control_due = self.control_command(target)
            self.guard_segment(d.ctrl[:5], next_ctrl[:5])
            # --- 조건 분기: self.on_step is not None를 만족할 때 아래 블록을 실행합니다. ---
            if self.on_step is not None:
                self.on_step(self, next_ctrl.copy(), name)
            # --- 조건 분기: control_due and self.on_control is not None를 만족할 때 아래 블록을 실행합니다. ---
            if control_due and self.on_control is not None:
                self.on_control(self,next_ctrl.copy(),name)
            # 값 준비/갱신: next_ctrl → d.ctrl[:]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            d.ctrl[:] = next_ctrl
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            self.guard(d.qpos[:5])
            # --- 조건 분기: self.after_step is not None를 만족할 때 아래 블록을 실행합니다. ---
            if self.after_step is not None:
                self.after_step(self,name)
            # --- 조건 분기: vertical를 만족할 때 아래 블록을 실행합니다. ---
            if vertical:
                # 값 준비/갱신: d, float, np, self, xyz → error. 다음 사용: max_xy_error = max(max_xy_error, error) 에 전달됩니다.
                # 계산 순서: d.site_xpos[self.site][:2] 와 np.asarray(xyz)[:2] → 뺍니다.
                error = float(np.linalg.norm(d.site_xpos[self.site][:2]-np.asarray(xyz)[:2]))
                # 값 준비/갱신: error, max, max_xy_error → max_xy_error. 다음 사용: self.trace.append({'vertical': vertical, 'max_xy_error_m': max_xy_error, 'phase': name, 'cube': d.xpos[self.cube].copy().tolist(), 'qpos': d.qpos[:6].copy().… 에 전달됩니다.
                max_xy_error = max(max_xy_error, error)
                # --- 조건 분기: error > self.VERTICAL_XY_TOL를 만족할 때 아래 블록을 실행합니다. ---
                if error > self.VERTICAL_XY_TOL:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise MotionRejected(f'Vertical path drift: {error} m; phase={name}, step={step}, tcp={d.site_xpos[self.site]}, requested={xyz}')
            # --- 조건 분기: not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())를 만족할 때 아래 블록을 실행합니다. ---
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                raise RuntimeError('Nonfinite simulation state')
        # --- 조건 분기: np.any(d.warning.number)를 만족할 때 아래 블록을 실행합니다. ---
        if np.any(d.warning.number):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('MuJoCo reported a physics warning')
        mujoco.mj_forward(m, d)
        self.trace.append({'vertical':vertical, 'max_xy_error_m':max_xy_error, 'phase':name,'cube':d.xpos[self.cube].copy().tolist(),
                           'qpos':d.qpos[:6].copy().tolist(), 'target':target.tolist(),
                           'tcp':d.site_xpos[self.site].copy().tolist()})

    # === 처리 단위: run ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/check_training_environment.py, scripts/install_yolo_runtime.py, scripts/preflight_pick_place.py, scripts/preview_scene.py, src/soarm/control/teleop_mujoco.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/validate_adapted_scene.py, tests/test_teleop_pipeline.py, tests/test_vision_recording.py
    def run(self):
        self.move('approach', [0.195, 0, 0.07], 0.8, 4)
        self.move('descend', [0.195, 0, 0.035], 0.8, 6)
        self.move('close', [0.195, 0, 0.035], -0.15, 10)
        self.move('lift', [0.195, 0, 0.07], -0.15)
        self.move('transfer', [0.195, 0.09, 0.07], -0.15)
        self.move('lower', [0.195, 0.09, 0.035], -0.15, 10)
        self.move('release', [0.195, 0.09, 0.035], 0.8, 6)
        self.move('retreat', [0.195, 0.09, 0.07], 0.8)
        # 값 준비/갱신: self → pos. 다음 사용: success = bool(lifted and np.linalg.norm(pos[:2] - [0.22, 0.09]) < 0.025 and (abs(pos[2] - 0.0425) < 0.008)) 에 전달됩니다.
        pos = self.data.xpos[self.cube]
        # 값 준비/갱신: self → lifted. 다음 사용: success = bool(lifted and np.linalg.norm(pos[:2] - [0.22, 0.09]) < 0.025 and (abs(pos[2] - 0.0425) < 0.008)) 에 전달됩니다.
        lifted = self.trace[3]['cube'][2] > 0.055
        # 값 준비/갱신: abs, bool, lifted, np, pos → success. 다음 사용: return {'success': success, 'lifted': lifted, 'trace': self.trace, 'warnings': self.data.warning.number.tolist(), 'motion_guards': {'min_scaled_spatial_sigma… 에 전달됩니다.
        # 계산 순서: pos[2] 와 0.0425 → 뺍니다.
        # 계산 순서: pos[:2] 와 [0.22, 0.09] → 뺍니다.
        success = bool(lifted and np.linalg.norm(pos[:2]-[0.22,0.09]) < 0.025 and abs(pos[2]-0.0425)<0.008)
        # --- 결과 반환: {'success': success, 'lifted': lifted, 'trace': self.trace, 'warnings': self.data.warning.number.tolist(), 'motion_guards': {'min_scaled_spatial_sigma': self.min_sigma, 'max_sca…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return {'success':success,'lifted':lifted,'trace':self.trace,'warnings':self.data.warning.number.tolist(), 'motion_guards':{'min_scaled_spatial_sigma':self.min_sigma,'max_scaled_spatial_condition':self.max_condition,'branch_sign':float(self.branch_sign),'vertical_xy_tolerance_m':self.VERTICAL_XY_TOL}}

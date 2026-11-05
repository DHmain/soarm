"""Contact-based SO101 pick/place preflight. No dataset recording or hardware IO."""
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]

class MotionRejected(RuntimeError):
    """A proposed or measured motion violates the task constraints."""


class Task:
    MIN_SINGULAR_VALUE = 0.005
    MAX_CONDITION = 100.0
    ROTATION_LENGTH = 0.1  # metres: scale angular Jacobian rows
    VERTICAL_XY_TOL = 0.002
    ALIGN_TOL = 0.004

    def __init__(self, scene="scenes/pick_place.xml"):
        spec = mujoco.MjSpec.from_file(str(ROOT / scene))
        # Explicit flat rubber contact pads on the project simulation only.
        spec.body('gripper').add_geom(name='fixed_pad', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.003, 0, -0.088], size=[0.004,0.012,0.012], friction=[2,0.02,0.002], rgba=[0.1,0.1,0.1,1])
        spec.body('moving_jaw_so101_v1').add_geom(name='moving_pad', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.008,-0.065,0.019], size=[0.004,0.012,0.012], friction=[2,0.02,0.002], rgba=[0.1,0.1,0.1,1])
        spec.body('gripper').add_site(name='grasp_center', pos=[0.0171,-0.000218121,-0.0981274], size=[0.002], rgba=[0,1,0,1])
        if scene == 'scenes/cube_box.xml':
            # Initial estimate: local -Z tilted 20 degrees toward the grasp site.
            # User measurement frame is unresolved; do not claim physical calibration.
            # User-confirmed right-side mount: local -Y is robot right
            # at the nominal downward grasp pose. Distances remain provisional.
            offset = np.array([0.0161,-0.0464,0.])
            horizontal = np.array([-0.0079,-0.000218121])-offset[:2]
            horizontal /= np.linalg.norm(horizontal)
            angle = np.deg2rad(20.)
            forward = np.r_[np.sin(angle)*horizontal,-np.cos(angle)]
            right = np.cross(forward,[0.,1.,0.]); right /= np.linalg.norm(right)
            up = np.cross(right,forward)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat,np.column_stack([right,up,-forward]).ravel())
            spec.body('gripper').add_camera(name='wrist', pos=offset, quat=quat, fovy=60)
        self.configure_scene_spec(spec)
        self.model = spec.compile()
        self.model.actuator_forcerange[5] = [-0.5, 0.5]
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.site = self.model.site('gripperframe').id
        self.guard_data = mujoco.MjData(self.model)
        self.cube = self.model.body('cube').id
        self.on_step = None
        self.on_control = None
        self.after_step = None
        self.control_fps = None
        self.reset()

    def configure_scene_spec(self, spec):
        """Subclass scene customization before static collision bounds are compiled."""

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = self.data.qpos[:6]
        mujoco.mj_forward(self.model, self.data)
        self._control_index = 0
        self._last_control_time = None
        self.trace = []
        self.min_sigma = float('inf')
        self.max_condition = 0.0
        self.branch_sign = None
        self.guard(self.data.qpos[:5])

    def control_command(self, target):
        """Rate-limited targets; optional true zero-order hold at a 30Hz control clock."""
        d=self.data
        if self.control_fps is None:
            return d.ctrl+np.clip(target-d.ctrl,-0.001,0.001),True
        due=self._control_index/self.control_fps
        if d.time+1e-10<due:return d.ctrl.copy(),False
        duration=1/self.control_fps if self._last_control_time is None else d.time-self._last_control_time
        command=d.ctrl+np.clip(target-d.ctrl,-.5*duration,.5*duration)
        self._last_control_time=float(d.time)
        self._control_index+=1
        return command,True

    def observed_cube(self):
        # Baseline Task is an explicitly privileged teacher. Vision tasks override this.
        return self.data.body('cube').xpos.copy()

    def metrics(self, q):
        m, d = self.model, self.guard_data
        d.qpos[:5] = q
        mujoco.mj_forward(m, d)
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.site)
        spatial = np.vstack([jp[:, :5], self.ROTATION_LENGTH * jr[:, :5]])
        sv = np.linalg.svd(spatial, compute_uv=False)
        # Square task Jacobian: xyz, radial-plane pitch, tool-axis roll.
        radial = d.site_xpos[self.site][:2] - d.xpos[m.body('shoulder').id][:2]
        if np.linalg.norm(radial) < 0.01:
            raise MotionRejected('Tool too close to shoulder axis')
        tangent = np.r_[-radial[1], radial[0], 0.] / np.linalg.norm(radial)
        axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3, 3)[:, 0]
        square = np.vstack([jp[:, :5], self.ROTATION_LENGTH*tangent@jr[:, :5], self.ROTATION_LENGTH*axis@jr[:, :5]])
        return float(sv[-1]), float(sv[0]/max(sv[-1],1e-15)), float(np.linalg.det(square))

    def guard(self, q):
        sigma, condition, determinant = self.metrics(q)
        sign = np.sign(determinant)
        if sigma < self.MIN_SINGULAR_VALUE or condition > self.MAX_CONDITION or abs(determinant) < 1e-8:
            raise MotionRejected(f'Singularity margin violated: sigma={sigma}, condition={condition}, det={determinant}')
        if self.branch_sign is not None and sign != self.branch_sign:
            raise MotionRejected('Kinematic branch change rejected')
        self.branch_sign = sign
        self.min_sigma = min(self.min_sigma, sigma)
        self.max_condition = max(self.max_condition, condition)

    def guard_segment(self, start, end):
        # Reject discontinuous IK changes; sample the connecting joint segment.
        if np.max(np.abs(end-start)) > 0.25:
            raise MotionRejected('Discontinuous IK branch/joint jump')
        count = max(1, int(np.ceil(np.max(np.abs(end-start))/0.005)))
        for fraction in np.linspace(0, 1, count+1):
            self.guard(start + fraction*(end-start))

    def ik(self, xyz, seed=None):
        # Five arm DOFs: position plus downward approach axis (free yaw).
        m, d = self.model, self.ik_data
        def residual(q):
            d.qpos[:5] = q
            mujoco.mj_forward(m, d)
            axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3, 3)[:, 0]
            return np.r_[d.site_xpos[self.site] - xyz, 0.1 * (axis - [0, 0, -1]), 0.01*q[4]]
        lo, hi = m.actuator_ctrlrange[:5].T
        seeds = [seed] if seed is not None else [self.data.qpos[:5], [0,-0.8,0.8,1,0], [0,0.8,-0.8,-1,0]]
        solutions = [least_squares(residual, np.clip(q, lo+1e-6, hi-1e-6), bounds=(lo, hi), max_nfev=250) for q in seeds]
        best = min(solutions, key=lambda x: np.linalg.norm(x.fun))
        if np.linalg.norm(best.fun) > 0.005:
            raise RuntimeError(f'IK unreachable {xyz}: residual={best.fun}')
        self.guard(best.x)
        return best.x

    def move(self, name, xyz, grip, seconds=2.0):
        target = np.r_[self.ik(np.asarray(xyz)), grip]
        m, d = self.model, self.data
        target = np.clip(target, *m.actuator_ctrlrange.T)
        if name == 'approach':
            count = max(1, int(np.ceil(np.max(np.abs(target[:5]-d.ctrl[:5]))/0.005)))
            for fraction in np.linspace(0,1,count+1):
                self.guard(d.ctrl[:5]+fraction*(target[:5]-d.ctrl[:5]))
        start_xyz = d.site_xpos[self.site].copy()
        start_grip = float(d.ctrl[5])
        vertical = name in {'descend','lift','lower','retreat'}
        if vertical and np.linalg.norm(start_xyz[:2]-np.asarray(xyz)[:2]) > self.VERTICAL_XY_TOL:
            raise MotionRejected('Vertical move requested before XY alignment')
        if name == 'descend':
            center = d.site('grasp_center').xpos
            cube = self.observed_cube()
            if np.linalg.norm(center[:2]-cube[:2]) > self.ALIGN_TOL or center[2] < cube[2]+0.02:
                raise MotionRejected('Gripper must first align above the object')
            if d.qpos[5] < 0.7:
                raise MotionRejected('Gripper must be open before descent')
        if name == 'close':
            if not self.trace or self.trace[-1]['phase'] != 'descend':
                raise MotionRejected('Grip requires completed vertical descent')
            center = d.site('grasp_center').xpos
            if np.linalg.norm(center[:2]-self.observed_cube()[:2]) > self.ALIGN_TOL:
                raise MotionRejected('Object moved outside the aligned grasp')
            if np.linalg.norm(start_xyz-np.asarray(xyz)) > self.VERTICAL_XY_TOL:
                raise MotionRejected('Grip requires settled grasp height')
            axis = d.site_xmat[getattr(self,'orientation_site',self.site)].reshape(3,3)[:,0]
            if np.dot(axis,[0,0,-1]) < np.cos(0.03):
                raise MotionRejected('Tool approach axis must point down before grip')
        max_xy_error = 0.0

        steps = round(seconds / m.opt.timestep)
        for step in range(steps):
            if step % 25 == 0 and name != 'approach':
                fraction = min(1.0, (step + 25) / max(1, steps * 0.7))
                waypoint = start_xyz + fraction * (np.asarray(xyz) - start_xyz)
                if vertical:
                    waypoint[:2] = np.asarray(xyz)[:2]
                target = np.r_[self.ik(waypoint, seed=d.qpos[:5]), start_grip + fraction * (grip-start_grip)]
                target = np.clip(target, *m.actuator_ctrlrange.T)
                self.guard_segment(d.ctrl[:5], target[:5])
            self.guard(d.qpos[:5])
            next_ctrl, control_due = self.control_command(target)
            self.guard_segment(d.ctrl[:5], next_ctrl[:5])
            if self.on_step is not None:
                self.on_step(self, next_ctrl.copy(), name)
            if control_due and self.on_control is not None:
                self.on_control(self,next_ctrl.copy(),name)
            d.ctrl[:] = next_ctrl
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            self.guard(d.qpos[:5])
            if self.after_step is not None:
                self.after_step(self,name)
            if vertical:
                error = float(np.linalg.norm(d.site_xpos[self.site][:2]-np.asarray(xyz)[:2]))
                max_xy_error = max(max_xy_error, error)
                if error > self.VERTICAL_XY_TOL:
                    raise MotionRejected(f'Vertical path drift: {error} m; phase={name}, step={step}, tcp={d.site_xpos[self.site]}, requested={xyz}')
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                raise RuntimeError('Nonfinite simulation state')
        if np.any(d.warning.number):
            raise RuntimeError('MuJoCo reported a physics warning')
        mujoco.mj_forward(m, d)
        self.trace.append({'vertical':vertical, 'max_xy_error_m':max_xy_error, 'phase':name,'cube':d.xpos[self.cube].copy().tolist(),
                           'qpos':d.qpos[:6].copy().tolist(), 'target':target.tolist(),
                           'tcp':d.site_xpos[self.site].copy().tolist()})

    def run(self):
        self.move('approach', [0.195, 0, 0.07], 0.8, 4)
        self.move('descend', [0.195, 0, 0.035], 0.8, 6)
        self.move('close', [0.195, 0, 0.035], -0.15, 10)
        self.move('lift', [0.195, 0, 0.07], -0.15)
        self.move('transfer', [0.195, 0.09, 0.07], -0.15)
        self.move('lower', [0.195, 0.09, 0.035], -0.15, 10)
        self.move('release', [0.195, 0.09, 0.035], 0.8, 6)
        self.move('retreat', [0.195, 0.09, 0.07], 0.8)
        pos = self.data.xpos[self.cube]
        lifted = self.trace[3]['cube'][2] > 0.055
        success = bool(lifted and np.linalg.norm(pos[:2]-[0.22,0.09]) < 0.025 and abs(pos[2]-0.0425)<0.008)
        return {'success':success,'lifted':lifted,'trace':self.trace,'warnings':self.data.warning.number.tolist(), 'motion_guards':{'min_scaled_spatial_sigma':self.min_sigma,'max_scaled_spatial_condition':self.max_condition,'branch_sign':float(self.branch_sign),'vertical_xy_tolerance_m':self.VERTICAL_XY_TOL}}

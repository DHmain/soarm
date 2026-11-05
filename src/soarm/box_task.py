"""Physical container task; optional image-estimated targets, no hardware IO."""
import mujoco
import numpy as np
from .pick_place import Task, MotionRejected

class BoxTask(Task):
    def __init__(self, cube_delta=(0.,0.), box_delta=(0.,0.)):
        self.cube_delta=np.asarray(cube_delta)
        self.box_delta=np.asarray(box_delta)
        self.cube_estimate=None
        self.box_estimate=None
        self.phase='reset'
        super().__init__('scenes/cube_box.xml')

    def reset(self):
        self.cube_estimate=None
        self.box_estimate=None
        super().reset()
        self.data.qpos[6:8] += self.cube_delta
        self.model.body('box').pos[:2]=[.22,.09]+self.box_delta
        self.model.geom('place_riser').pos[:2]=[.22,.09]+self.box_delta
        self.model.geom('pick_riser').pos[:2]=[.22,0]+self.cube_delta
        # Provisional mapping of user's mount coordinates, not measured calibration.
        # Camera local -Z faces along gripper -Z, pitched toward the grasp region.
        mujoco.mj_forward(self.model,self.data)

    def observed_cube(self):
        if self.cube_estimate is not None:
            return self.cube_estimate.copy()
        return super().observed_cube()

    def success(self, *, require_open_gripper=True):
        d,m=self.data,self.model
        p=d.body('cube').xpos
        R=d.body('cube').xmat.reshape(3,3)
        half=np.abs(R)@m.geom('cube').size
        b=d.body('box').xpos
        inside=bool(np.all(np.abs(p[:2]-b[:2])+half[:2] < .037))
        released=bool(d.qpos[5]>.65) or not require_open_gripper
        stable=bool(abs(p[2]-.0425)<.004 and np.linalg.norm(d.qvel[6:])<.01)
        lifted=any(t['phase']=='lift' and t['cube'][2]>.055 for t in self.trace)
        return bool(inside and released and stable and lifted)

    def run(self, perceive=None):
        # A supplied perception callable returns observations, never simulator body positions.
        if perceive is not None:
            self.cube_estimate,self.box_estimate=perceive(self,'front')
        c=self.observed_cube()
        b=self.data.body('box').xpos.copy() if self.box_estimate is None else self.box_estimate.copy()
        pick=np.r_[c[:2]-[.025,0],.035]
        place=np.r_[b[:2]-[.025,0],.035]
        self.move('approach',np.r_[pick[:2],.07],.8,4)
        if perceive is not None:
            wc,_=perceive(self,'wrist')
            if np.linalg.norm(wc[:2]-self.cube_estimate[:2])>.004:
                raise MotionRejected('Front/wrist position disagreement')
            self.cube_estimate=wc
        for name,xyz,grip,seconds in [
            ('descend',pick,.8,6),('close',pick,-.15,10),
            ('lift',np.r_[pick[:2],.07],-.15,2),
            ('transfer',np.r_[place[:2],.07],-.15,3),
            ('lower',place,-.15,10),('release',place,.8,6),
            ('retreat',np.r_[place[:2],.07],.8,2)]:
            self.move(name,xyz,grip,seconds)
        for _ in range(500): mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        return {'success':self.success(),'trace':self.trace,'warnings':self.data.warning.number.tolist(),
                'min_sigma':self.min_sigma,'max_condition':self.max_condition,
                'input_source':'image_estimates' if perceive else 'privileged_teacher'}

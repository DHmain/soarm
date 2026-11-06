"""Image-targeted SO101 state machine. No fallback to simulator object poses."""
import mujoco
import numpy as np
from ..box_task import BoxTask
from ..pick_place import MotionRejected
from ..perception.geometry import PerceptionRejected

class VisionExpert(BoxTask):
    def __init__(self,observer=None,**kwargs):
        self.observer=observer
        self.collision_checks=0
        super().__init__(**kwargs)
        self.site=self.model.site('grasp_center').id
        self.orientation_site=self.model.site('gripperframe').id
        self.control_fps=30
        self.after_step=self.check_contacts
        self.branch_sign=None;self.guard(self.data.qpos[:5])

    def reset(self):
        super().reset()
        self.site=self.model.site('grasp_center').id
        self.orientation_site=self.model.site('gripperframe').id
        self.branch_sign=None;self.guard(self.data.qpos[:5])
        self.collision_checks=0

    def observed_cube(self):
        if self.cube_estimate is None:
            raise PerceptionRejected('No image-estimated cube pose; simulator truth fallback is forbidden')
        return self.cube_estimate.copy()

    def check_contacts(self,task,phase):
        m,d=self.model,self.data;self.collision_checks+=1
        robot=set(range(1,m.body('cube').id))-{m.body('box').id}
        allowed_grasp={m.body('gripper').id,m.body('moving_jaw_so101_v1').id}
        cube=m.body('cube').id
        for contact in d.contact:
            if contact.dist>=-.001:continue
            b1=int(m.geom_bodyid[contact.geom1]);b2=int(m.geom_bodyid[contact.geom2])
            if (b1 in robot) != (b2 in robot):
                other=b2 if b1 in robot else b1;arm=b1 if b1 in robot else b2
                if other==cube and arm in allowed_grasp:continue
                raise MotionRejected(f'Robot/environment collision in {phase}: {m.geom(contact.geom1).name}/{m.geom(contact.geom2).name}, penetration={contact.dist}')
            if b1 in robot and b2 in robot:
                raise MotionRejected(f'Robot self-contact in {phase}: {contact.dist}')
        if phase in {'descend','lift','lower','retreat'}:
            axis=d.site_xmat[self.orientation_site].reshape(3,3)[:,0]
            if np.dot(axis,[0,0,-1])<np.cos(.03):raise MotionRejected('Vertical phase lost downward tool orientation')

    def _fresh(self,camera,required):
        if self.observer is None:raise PerceptionRejected('Vision observer is required')
        return self.observer.observe(camera,required)

    def _set_cube(self,pose):
        self.cube_estimate=np.asarray(pose['center_world'],float)
        if self.cube_estimate.shape!=(3,) or not np.isfinite(self.cube_estimate).all():raise PerceptionRejected('Invalid measured cube pose')

    def run(self):
        return self.run_vision()

    def placement_plan(self, box, clearance):
        release_z = float(box['rim_z_m']) + .015
        place = np.r_[np.asarray(box['center_world'])[:2], release_z]
        return place, max(clearance, release_z + .01)

    def approach_clearance(self, cube, box):
        return max(float(cube['top_z_m'])+.015, float(box['rim_z_m'])+.03)

    def run_vision(self):
        self.trace=[]
        front=self._fresh('front',{'cube','box'})
        self._set_cube(front['cube']);self.box_estimate=np.array(front['box']['center_world'])
        # Target the calibrated project grasp site, not a fixed world-X TCP offset.
        # Tip reference sits 7.5mm below the desired cube center in this simulated jaw geometry.
        grasp=np.r_[self.cube_estimate[:2],self.cube_estimate[2]-.0075]
        rim=float(front['box']['rim_z_m'])
        clearance=self.approach_clearance(front['cube'],front['box'])
        self.move('approach',np.r_[grasp[:2],clearance],.8,4)
        wrist=self._fresh('wrist',{'cube'})['cube']
        if np.linalg.norm(np.array(wrist['center_world'])[:2]-self.cube_estimate[:2])>.004:
            raise PerceptionRejected('Front/wrist cube discrepancy exceeds 4mm')
        self._set_cube(wrist)
        adjusted=np.r_[self.cube_estimate[:2],self.cube_estimate[2]-.0075]
        # Small horizontal refinement occurs only above the object, before descent.
        self.move('align',np.r_[adjusted[:2],clearance],.8,2)
        self.move('descend',adjusted,.8,6)
        before_close=self._fresh('wrist',{'cube'})['cube']
        if np.linalg.norm(np.array(before_close['center_world'])[:2]-self.cube_estimate[:2])>.004:
            raise PerceptionRejected('Object moved outside locked vertical grasp path')
        self._set_cube(before_close)
        self.move('close',adjusted,-.15,10)
        self.move('lift',np.r_[adjusted[:2],clearance],-.15,3)
        fresh_box=self._fresh('front',{'box'})['box']
        self.box_estimate=np.asarray(fresh_box['center_world'],float)
        # Opening occurs above rim clearance, so the jaw need not spread inside narrow walls.
        place,transfer_z=self.placement_plan(fresh_box,clearance)
        self.move('transfer',np.r_[place[:2],transfer_z],-.15,3)
        self.move('lower',place,-.15,4)
        self.move('release',place,.8,6)
        self.move('retreat',np.r_[place[:2],transfer_z],.8,3)
        # Settling uses the same held-control clock and guards, and can be recorded.
        self.move('settle',np.r_[place[:2],transfer_z],.8,1)
        mujoco.mj_forward(self.model,self.data)
        result={'success':self.success(),'input_source':getattr(self.observer,'source','unknown'),
                'trace':self.trace,'collision_checks':self.collision_checks,
                'max_vertical_xy_error_m':max(t['max_xy_error_m'] for t in self.trace),
                'min_sigma':self.min_sigma,'max_condition':self.max_condition,
                'perception_events':getattr(self.observer,'events',[])}
        return result

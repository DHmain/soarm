"""Isolated real-condition teacher experiment; legacy datasets/scenes unchanged.

Geometry facts: no added pads, 100x100x10mm mount, tabletop 10mm below
base mounting plane. Cube size, raised box support/contact parameters and
camera intrinsics remain provisional. Historical state vectors are not replayed.
"""
import json
import mujoco
import numpy as np
from ..recording.generate_motion import SimulatorTeacher
from ..control.floor_clearance import FloorClearance
from ..control.floor_probe import bare_finger_surface_points
from ..control.fit_display_mapping import DisplayCandidate
from ..pick_place import ROOT,MotionRejected


class RealConditionTeacher(SimulatorTeacher):
    def __init__(self,*,start_pose='measured',**kwargs):
        self.table_z=-.01
        self.runtime_mapping=DisplayCandidate(json.loads((ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json').read_text()))
        self.measured_start=None
        if start_pose=='measured':
            # Archived actual feedback from the completed 10deg real motor test.
            # Never treat an old dataset's unknown-calibration vector as current.
            self.measured_source=ROOT/'artifacts/control/short_motor_test_20261105_143026.json'
            self.measured_start=np.asarray(json.loads(self.measured_source.read_text())['final_measured_sim_rad'],float)
        self.floor=FloorClearance(json.loads((ROOT/'context/floor_plane_refit123.json').read_text()))
        self.floor.check_candidate(ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json')
        super().__init__(start_pose='zero' if start_pose=='measured' else start_pose,**kwargs)

    def configure_scene_spec(self,spec):
        super().configure_scene_spec(spec)
        for name in ['fixed_pad','moving_pad']:spec.delete(spec.geom(name))
        # Bare fingertip geometry suggests -12.5mm relative to the old padded
        # 25mm-cube reference; retain 2mm side clearance during descent.
        # This task-specific reference is not measured physical TCP calibration.
        spec.site('grasp_center').pos[0]-=.0105
        # Training commands must not exceed the ranges actually calibrated on
        # hardware. Keep mechanical joint limits intact; restrict controls only.
        mapped=np.deg2rad(self.runtime_mapping.ranges*self.runtime_mapping.scale[:,None]+self.runtime_mapping.offset[:,None])
        for i,actuator in enumerate(spec.actuators):
            low,high=sorted(mapped[i])
            actuator.ctrlrange[:]=[max(actuator.ctrlrange[0],low),min(actuator.ctrlrange[1],high)]
        spec.geom('table').pos[2]+=self.table_z
        spec.geom('place_riser').pos[2]+=self.table_z
        spec.body('box').pos[2]+=self.table_z
        spec.body('cube').pos[2]+=self.table_z
        spec.worldbody.add_geom(name='real_mount_fixture',type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0,0,-.005],size=[.05,.05,.005],rgba=[.25,.25,.25,1])

    def reset(self):
        self.bare_grasp_plan=None
        super().reset()
        # Parent floor reset has a legacy absolute z; restore the new support
        # height only at reset, before observations/physics/recording begin.
        self.data.qpos[8]=self.table_z+float(self.model.geom('cube').size[2])
        if self.measured_start is not None:
            self.data.qpos[:6]=self.measured_start
            self.data.ctrl[:]=self.measured_start
            self.return_pose=self.measured_start.copy()
            self.initial_pose={'mode':'archived_measured_real_pose','source':str(self.measured_source.relative_to(ROOT)),
                'qpos_rad':self.measured_start.tolist(),'scope':'Measured motor feedback in current mapping; not a live pose or old dataset calibration restore'}
            self.branch_sign=None
            self.guard(self.data.qpos[:5])
        self.model.camera('front').pos[2]+=self.table_z
        self.front_camera_mount['position_world_m']=self.model.camera('front').pos.tolist()
        self.front_camera_mount['height_reference']='robot base z=0; tabletop z=-0.01'
        mujoco.mj_forward(self.model,self.data)
        self.check_contacts(self,'reset_real_conditions')

    def safe_grasp_target(self,xyz,open_grip,closed_grip):
        """Plan before descent; 2mm tracking budget is not physical TCP calibration."""
        desired=np.asarray(xyz,float).copy();probe=mujoco.MjData(self.model)
        clearance_target=self.floor.padding+.002
        for _ in range(12):
            arm=self.ik(desired,seed=self.data.qpos[:5])
            minimum=float('inf')
            for aperture in np.linspace(open_grip,closed_grip,51):
                points,_=bare_finger_surface_points(self.model,probe,np.r_[arm,aperture])
                minimum=min(minimum,float(np.min(points@self.floor.normal+self.floor.offset)))
            if minimum>=clearance_target:
                self.bare_grasp_plan={'original_target_m':np.asarray(xyz).tolist(),'planned_target_m':desired.tolist(),
                    'predicted_min_jaw_sweep_clearance_m':minimum,'tracking_budget_m':.002,
                    'jaw_sweep_samples':51,'physical_TCP_calibrated':False}
                return desired
            desired[2]+=(clearance_target-minimum)/self.floor.normal[2]+.0005
        raise RuntimeError('Cannot find bare-finger grasp height with floor clearance')

    def move(self,name,xyz,grip,seconds=2.):
        if name=='descend':xyz=self.safe_grasp_target(xyz,grip,-.15)
        elif name=='close' and self.bare_grasp_plan is not None:
            xyz=np.asarray(self.bare_grasp_plan['planned_target_m'])
        result=super().move(name,xyz,grip,seconds)
        if name=='lift' and self.data.body('cube').xpos[2]<self.table_z+.04:
            raise MotionRejected('Bare-finger cube did not lift; do not continue transfer')
        return result

    def check_contacts(self,task,phase):
        super().check_contacts(task,phase)
        self.floor.check(self.model,self.data,self.data.qpos[:6])

    def success(self,*,require_open_gripper=True):
        d,m=self.data,self.model
        p=d.body('cube').xpos;half=np.abs(d.body('cube').xmat.reshape(3,3))@m.geom('cube').size
        b=d.body('box').xpos
        inside=bool(np.all(np.abs(p[:2]-b[:2])+half[:2]<.037))
        floor_z=float(d.geom('place_riser').xpos[2]+m.geom('place_riser').size[2])
        stable=bool(abs(p[2]-(floor_z+half[2]))<.004 and np.linalg.norm(d.qvel[6:])<.01)
        lifted=any(t['phase']=='lift' and t['cube'][2]>self.table_z+.055 for t in self.trace)
        released=bool(d.qpos[5]>.65) or not require_open_gripper
        return bool(inside and stable and lifted and released)

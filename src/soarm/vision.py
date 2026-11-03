"""Simulator RGB/depth observations and geometric labels, separated from runtime detection."""
import mujoco
import numpy as np

class Cameras:
    def __init__(self, task, width=320, height=240):
        self.task=task
        self.width=width
        self.height=height
        self.renderer=mujoco.Renderer(task.model,height,width)

    def close(self):
        self.renderer.close()

    def rgb(self, camera):
        self.renderer.update_scene(self.task.data,camera=camera)
        return self.renderer.render().copy()

    def depth(self, camera):
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.task.data,camera=camera)
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()

    def segmentation(self,camera):
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.task.data,camera=camera)
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()

    def labels(self,camera):
        # Training labels only: visible geom IDs, not runtime policy input.
        seg=self.segmentation(camera)
        m=self.task.model
        geom_groups=[[m.geom('cube').id], [m.geom(n).id for n in ['place_riser','box_left','box_right','box_back','box_front']]]
        labels=[]
        for cls,ids in enumerate(geom_groups):
            mask=np.isin(seg[:,:,0],ids)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            ys,xs=np.where(mask)
            if len(xs)<12:continue
            x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
            labels.append([cls, (x0+x1)/2/self.width,(y0+y1)/2/self.height,(x1-x0)/self.width,(y1-y0)/self.height])
        return labels

    def unproject(self,camera,pixels,depth):
        # MuJoCo: camera X right, Y up, looks along -Z. Image Y goes down.
        m,d=self.task.model,self.task.data
        cam=m.camera(camera).id
        fy=(self.height/2)/np.tan(np.deg2rad(m.cam_fovy[cam])/2)
        uv=np.asarray(pixels)
        z=np.asarray(depth)
        local=np.column_stack([(uv[:,0]-(self.width-1)/2)*z/fy,
                              -(uv[:,1]-(self.height-1)/2)*z/fy,-z])
        return local@d.cam_xmat[cam].reshape(3,3).T+d.cam_xpos[cam]

    def capture(self, camera):
        """Synchronized immutable-value RGB-D snapshot with camera calibration only."""
        from .perception.geometry import RGBDFrame
        m,d=self.task.model,self.task.data
        qpos=d.qpos.copy();timestamp=float(d.time)
        rgb=self.rgb(camera);depth=self.depth(camera)
        if d.time!=timestamp or not np.array_equal(d.qpos,qpos):
            raise RuntimeError('Simulator changed during RGB/depth acquisition')
        cid=m.camera(camera).id
        T=np.eye(4);T[:3,:3]=d.cam_xmat[cid].reshape(3,3);T[:3,3]=d.cam_xpos[cid]
        focal=(self.height/2)/np.tan(np.deg2rad(m.cam_fovy[cid])/2)
        return RGBDFrame(rgb,depth,T,float(focal),camera,timestamp)

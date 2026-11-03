"""Pure RGB-D geometry: no simulator object IDs, poses, or segmentation access."""
from dataclasses import dataclass
import math
import cv2
import numpy as np

class PerceptionRejected(RuntimeError):
    """Missing or inconsistent visual measurements; never fall back to truth."""

@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    camera_to_world: np.ndarray
    focal_px: float
    camera: str
    timestamp: float

    def __post_init__(self):
        if self.rgb.ndim!=3 or self.rgb.shape[2]!=3 or self.depth.shape!=self.rgb.shape[:2]:
            raise ValueError('RGB/depth dimensions must agree')
        T=np.asarray(self.camera_to_world)
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):
            raise ValueError('Invalid calibrated camera transform')
        if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or np.linalg.det(T[:3,:3])<0:
            raise ValueError('Camera rotation must be right-handed orthonormal')
        for name in ['rgb','depth','camera_to_world']:
            value=np.array(getattr(self,name),copy=True);value.flags.writeable=False
            object.__setattr__(self,name,value)
        if not np.isfinite(self.timestamp):raise ValueError('Invalid frame timestamp')
        if not np.isfinite(self.focal_px) or self.focal_px<=0:raise ValueError('Invalid focal length')

    def unproject(self, pixels, depth):
        h,w=self.depth.shape
        uv=np.asarray(pixels,dtype=float);z=np.asarray(depth,dtype=float)
        if uv.ndim!=2 or uv.shape[1]!=2 or z.shape!=(len(uv),):raise ValueError('Invalid pixel/depth vector shape')
        if not (np.isfinite(z).all() and np.all(z>0)):raise PerceptionRejected('Invalid optical depth')
        local=np.column_stack([(uv[:,0]-(w-1)/2)*z/self.focal_px,
                              -(uv[:,1]-(h-1)/2)*z/self.focal_px,-z])
        return local@self.camera_to_world[:3,:3].T+self.camera_to_world[:3,3]


    def project(self, points_world):
        points=np.asarray(points_world,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Invalid world points')
        local=(points-self.camera_to_world[:3,3])@self.camera_to_world[:3,:3]
        z=-local[:,2]
        if np.any(z<=0):raise PerceptionRejected('Point is behind the camera')
        h,w=self.depth.shape
        return np.column_stack([self.focal_px*local[:,0]/z+(w-1)/2,
                                -self.focal_px*local[:,1]/z+(h-1)/2])

@dataclass(frozen=True)
class Detection:
    label: str
    xyxy: tuple
    confidence: float | None
    source: str

@dataclass(frozen=True)
class GeometryConfig:
    cube_size: float=.025
    box_outer_size: float=.086
    box_inner_size: float=.074
    box_wall_height: float=.018
    clearance: float=.003
    localization_margin: float=.004
    yaw_margin_rad: float=np.deg2rad(5.)
    confidence_threshold: float=.25
    min_pixels: int=12

    def __post_init__(self):
        values=[self.cube_size,self.box_outer_size,self.box_inner_size,self.box_wall_height,
                self.clearance,self.localization_margin,self.yaw_margin_rad,self.confidence_threshold]
        if not np.isfinite(values).all():raise ValueError('Geometry configuration must be finite')
        if not (self.cube_size>0 and self.box_outer_size>self.box_inner_size>0 and self.box_wall_height>0):
            raise ValueError('Invalid known object/container dimensions')
        if self.clearance<0 or self.localization_margin<0 or not 0<=self.yaw_margin_rad<np.pi/4:
            raise ValueError('Invalid geometry safety margins')
        if not 0<self.confidence_threshold<1 or self.min_pixels<6:raise ValueError('Invalid detection support threshold')


def square_yaw(angle):
    return (float(angle)+math.pi/4)%(math.pi/2)-math.pi/4


def rectangle(points):
    if len(points)<6:raise PerceptionRejected('Too few surface points for footprint')
    (_, _),(w,h),angle=cv2.minAreaRect((np.asarray(points[:,:2])*1000).astype(np.float32))
    yaw=square_yaw(np.deg2rad(angle))
    R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    coordinates=points[:,:2]@R
    low,high=np.quantile(coordinates,[.01,.99],axis=0)
    return ((low+high)/2)@R.T,high-low,yaw,R


def highest_supported_plane(points):
    # Reject sparse antialiased blue pixels whose depth belongs to an occluding arm.
    z=points[:,2]
    bins=np.round(z/.0005).astype(np.int64)
    levels,counts=np.unique(bins,return_counts=True)
    accepted=levels[counts>=max(6,int(np.ceil(len(points)*.025)))]
    if not len(accepted):raise PerceptionRejected('No supported horizontal rim plane')
    selected=accepted.max()
    return float(np.median(z[bins==selected]))


def fit_box_rim(points, outer_size, inner_size):
    """Fit a known square rim from visible bands, including partially occluded sides."""
    from scipy.optimize import least_squares
    center,size,initial_yaw,_=rectangle(points)
    xy=points[:,:2]
    # A rim has finite thickness. Fit its band center, not an occluded bbox center.
    radius=(outer_size+inner_size)/4
    def residual(p):
        yaw=p[2]
        R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        q=(xy-p[:2])@R
        return np.max(np.abs(q),axis=1)-radius
    lower=np.r_[center-.03,-np.pi/4+1e-7]
    upper=np.r_[center+.03,np.pi/4-1e-7]
    seeds=[initial_yaw,0.,-.3,.3]
    fits=[least_squares(residual,np.r_[center,np.clip(yaw,lower[2],upper[2])],
                        bounds=(lower,upper),loss='soft_l1',f_scale=.0015,max_nfev=150) for yaw in seeds]
    fit=min(fits,key=lambda f:np.mean(np.minimum(np.abs(f.fun),.01)**2))
    yaw=float(fit.x[2]);R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    q=(xy-fit.x[:2])@R
    rms=float(np.sqrt(np.mean(fit.fun**2)))
    nx=np.count_nonzero(np.abs(q[:,0])>np.abs(q[:,1]))
    ny=len(q)-nx
    spread=np.ptp(q,axis=0)
    if nx<3 or ny<3 or np.min(spread)<outer_size*.55 or rms>.0035:
        raise PerceptionRejected(f'Insufficient independent rim sides or poor fit: rms={rms}, spread={spread.tolist()}')
    return fit.x[:2],spread,yaw,R,rms


class PositionEstimator:
    def __init__(self,config=None):self.config=config or GeometryConfig()

    def surface(self,frame,detection):
        c=self.config
        if detection.confidence is not None and (not np.isfinite(detection.confidence) or not 0<=detection.confidence<=1):
            raise PerceptionRejected('Invalid detector confidence')
        if detection.confidence is not None and detection.confidence<c.confidence_threshold:
            raise PerceptionRejected('Low detector confidence')
        h,w=frame.depth.shape
        box=np.asarray(detection.xyxy,dtype=float)
        if box.shape!=(4,) or not np.isfinite(box).all():raise PerceptionRejected('Invalid detection rectangle')
        if box[2]<=box[0] or box[3]<=box[1]:raise PerceptionRejected('Empty detection rectangle')
        x0,y0=np.maximum(np.floor(box[:2])-2,0).astype(int)
        x1,y1=np.minimum(np.ceil(box[2:])+2,[w,h]).astype(int)
        if x1<=x0 or y1<=y0:raise PerceptionRejected('Detection outside image')
        rgb=frame.rgb[y0:y1,x0:x1].astype(float)
        r,g,b=np.moveaxis(rgb,-1,0)
        # Explicit first-version simulation priors: red cube, blue container.
        # YOLO selects the ROI; RGB refines visible object support within it.
        if detection.label=='cube':mask=(r>35)&(r>1.7*g)&(r>1.7*b)
        elif detection.label=='box':mask=(b>30)&(b>1.45*r)&(b>1.2*g)
        else:raise PerceptionRejected('Unsupported class')
        depth=frame.depth[y0:y1,x0:x1]
        mask &= np.isfinite(depth)&(depth>.01)&(depth<3)
        n,components,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        if n<=1:raise PerceptionRejected('No RGB-D object support inside detector ROI')
        component=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        if detection.label=="cube":
            mask=components==component
        else:
            # Occlusion can split the rim into disconnected blue components.
            # Keep each visible component instead of discarding all but one wall.
            valid_ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=2]
            mask=np.isin(components,valid_ids)
        ys,xs=np.where(mask)
        if len(xs)<c.min_pixels:raise PerceptionRejected('Too few visible object pixels')
        points=frame.unproject(np.column_stack([xs+x0,ys+y0]),depth[ys,xs])
        return points,len(xs)

    def object(self,frame,detection):
        c=self.config;points,pixels=self.surface(frame,detection)
        top=float(np.quantile(points[:,2],.90)) if detection.label=="cube" else highest_supported_plane(points)
        if detection.label=='cube':
            # Retain the visible top and sides; cube prior bounds vertical extent.
            cloud=points[(points[:,2]>top-c.cube_size-.001)&(points[:,2]<top+.001)]
            center,size,yaw,R=rectangle(cloud)
            if np.min(size)<c.cube_size*.65 or np.max(size)>c.cube_size*1.3:
                raise PerceptionRejected(f'Cube footprint inconsistent or occluded: {size.tolist()}')
            pos=np.r_[center,top-c.cube_size/2]
            return {'class':'cube','center_world':pos.tolist(),'grasp_center_world':pos.tolist(),
                    'yaw_rad':yaw,'top_z_m':top,'observed_footprint_m':size.tolist(),
                    'visible_pixels':pixels,'detector_confidence':detection.confidence}
        # A box bbox center may be on empty interior. Fit actual blue rim points.
        rim=points[np.abs(points[:,2]-top)<.0008]
        center,size,yaw,R,rim_rms=fit_box_rim(rim,c.box_outer_size,c.box_inner_size)
        if np.min(size)<c.box_outer_size*.7 or np.max(size)>c.box_outer_size*1.2:
            raise PerceptionRejected(f'Box rim incomplete or inconsistent: {size.tolist()}')
        floor_z=top-c.box_wall_height
        half=c.box_inner_size/2
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        inner=corners*half@R.T+center
        # Conservative for arbitrary cube yaw: use its circumscribed XY radius.
        safe_half=(half-c.cube_size/np.sqrt(2)-c.clearance-c.localization_margin)/(np.cos(c.yaw_margin_rad)+np.sin(c.yaw_margin_rad))
        if safe_half<=0:raise PerceptionRejected('Cube does not fit inside the container with clearance')
        safe=corners*safe_half@R.T+center
        return {'class':'box','center_world':[float(center[0]),float(center[1]),floor_z],
                'yaw_rad':yaw,'rim_z_m':top,'floor_z_m':floor_z,
                'inner_polygon_world_xy':inner.tolist(),'safe_center_polygon_world_xy':safe.tolist(),
                'safety_margins':{'clearance_m':c.clearance,'localization_budget_m':c.localization_margin,'yaw_budget_rad':c.yaw_margin_rad},
                'place_cube_center_world':[float(center[0]),float(center[1]),floor_z+c.cube_size/2],
                'transport_cube_center_min_z_m':top+c.cube_size/2+c.clearance,
                'observed_footprint_m':size.tolist(),'visible_pixels':pixels,'rim_fit_rms_m':rim_rms,
                'detector_confidence':detection.confidence}

    def estimate(self,frame,detections):
        poses={};rejected=[]
        for detection in detections:
            if frame.camera=='wrist' and detection.label=='box':continue
            try:
                pose=self.object(frame,detection)
                if detection.label not in poses or pose['visible_pixels']>poses[detection.label]['visible_pixels']:
                    poses[detection.label]=pose
            except PerceptionRejected as error:
                rejected.append({'class':detection.label,'reason':str(error)})
        return {'camera':frame.camera,'timestamp':frame.timestamp,'frame':'mujoco_world',
                'poses':poses,'rejected':rejected,'input_mode':'RGB-D + YOLO ROI + known shape/color priors',
                'status':'valid' if ('cube' in poses and (frame.camera=='wrist' or 'box' in poses)) else 'incomplete'}

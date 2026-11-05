"""Captured tabletop plane and bare-finger clearance rejection, in base frame."""
import numpy as np
import hashlib
import json
from pathlib import Path
from .floor_probe import bare_finger_surface_points
from ..pick_place import MotionRejected


def fit_floor_plane(document, padding_m=0.):
    rows=document['samples']
    if document['metadata'].get('frame')!='robot_base' or len(rows)<3:
        raise ValueError('Need three or more robot-base floor contacts')
    if any(r.get('diagnostic_warning') for r in rows):
        raise ValueError('Floor contacts contain mapping/model warnings')
    points=np.array([r['point_base_m'] for r in rows],float)
    if points.shape!=(len(rows),3) or not np.isfinite(points).all():raise ValueError('Invalid floor points')
    center=points.mean(0)
    _,singular,v=np.linalg.svd(points-center,full_matrices=False)
    if singular[1]<.01:raise ValueError('Floor contacts collinear or poorly spread')
    normal=v[-1]
    if normal[2]<0:normal=-normal
    if normal[2]<np.cos(np.deg2rad(15)):raise ValueError('Floor tilt exceeds 15 degrees; recheck capture')
    offset=-float(normal@center);residual=points@normal+offset
    if np.max(np.abs(residual))>.002:raise ValueError('Floor fit residual exceeds 2mm')
    if not np.isfinite(padding_m) or padding_m<0:raise ValueError('Floor padding must be nonnegative')
    return {'schema_version':1,'frame':'robot_base','source':'operator_contact_model_coordinates',
            'normal':normal.tolist(),'offset_m':offset,'padding_m':padding_m,
            'equation':'normal dot point_base_m + offset_m = 0; positive above floor',
            'max_residual_m':float(np.max(np.abs(residual))),
            'tilt_deg':float(np.rad2deg(np.arccos(normal[2]))),'contacts':len(rows),
            'calibration_sha256':document['metadata']['calibration_sha256'],
            'motor_readback_sha256':document['metadata']['motor_readback_sha256'],
            'verified_physical_plane':False,'scope':'Bare-finger surfaces; other robot/environment checks remain required',
            'limitations':['Tight fit does not separate mapping bias from actual floor tilt',
                           'Finite mesh/path sampling; not continuous-path or hardware certification']}


class FloorClearance:
    def __init__(self,data):
        self.data=data;self.normal=np.asarray(data['normal'],float)
        self.offset=float(data['offset_m']);self.padding=float(data['padding_m'])
        if (data.get('frame')!='robot_base' or self.normal.shape!=(3,)
                or not np.isfinite(self.normal).all() or not np.isclose(np.linalg.norm(self.normal),1)
                or self.normal[2]<=0 or not np.isfinite([self.offset,self.padding]).all() or self.padding<0):
            raise ValueError('Invalid captured plane/clearance')

    def check_candidate(self,path):
        raw=Path(path).read_bytes();candidate=json.loads(raw)
        if self.data.get('candidate_sha256')!=hashlib.sha256(raw).hexdigest():
            raise ValueError('Floor plane is not bound to this mapping candidate')
        for key in ['calibration_sha256','motor_readback_sha256']:
            if self.data.get(key)!=candidate.get(key):raise ValueError('Floor/candidate calibration mismatch')

    def check(self,model,data,q):
        points,_=bare_finger_surface_points(model,data,q)
        distance=float(np.min(points@self.normal+self.offset))
        if distance<self.padding-1e-9:
            raise MotionRejected(f'Floor clearance {distance*1000:.3f}mm below required {self.padding*1000:.1f}mm')
        return distance

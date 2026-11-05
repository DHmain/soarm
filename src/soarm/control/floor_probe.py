"""Operator-confirmed contact samples; model-based coordinates, not a force sensor."""
from datetime import datetime
import json
from pathlib import Path

import mujoco
import numpy as np


def bare_finger_surface_points(model, data, q):
    q=np.asarray(q,float)
    if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Invalid model posture')
    data.qpos[:6]=q
    mujoco.mj_forward(model,data)
    bodies={model.body(n).id for n in ['gripper','moving_jaw_so101_v1']}
    points=[];geom_ids=[]
    for i in range(model.ngeom):
        if model.geom_bodyid[i] not in bodies or model.geom(i).name in {'fixed_pad','moving_pad'}:
            continue
        kind=model.geom_type[i]
        if kind==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=model.geom_dataid[i];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
            local=model.mesh_vert[start:start+count]
        elif kind==mujoco.mjtGeom.mjGEOM_BOX:
            local=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*model.geom_size[i]
        else:
            raise ValueError(f'Unsupported finger geometry type {kind}; cannot infer surface minimum')
        world=local@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]
        points.append(world);geom_ids.extend([i]*len(world))
    if not points:raise ValueError('No bare finger geometry')
    return np.concatenate(points),np.array(geom_ids)


def lowest_bare_finger_point(model, data, q):
    points,ids=bare_finger_surface_points(model,data,q)
    j=np.argmin(points[:,2]);point=points[j];geom=ids[j]
    return {'point_base_m':point.tolist(),'geom_id':int(geom),
            'geom_name':model.geom(geom).name,'body_name':model.body(model.geom_bodyid[geom]).name,
            'definition':'lowest modeled surface on gripper/moving-jaw bodies, excluding added pads'}


class FloorProbe:
    def __init__(self,path,metadata):
        self.path=Path(path)
        if self.path.exists():raise ValueError('Floor sample file exists; choose a new path')
        self.document={'schema_version':1,'scope':'operator_contact_model_coordinates',
                       'verified':False,'metadata':metadata,'samples':[],
                       'limitations':['Operator must touch bare finger lowest surface to actual tabletop',
                                      'Contact not sensor-verified; mesh and mapping errors affect coordinates',
                                      'Single point does not determine table tilt or XY/yaw registration'],
                       'hardware_commands_sent':0}
        self.status='C: save stationary tabletop contact; no automatic floor update'
        self.write()

    def write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.document,indent=2)+'\n');tmp.replace(self.path)

    def capture(self,model,data,history,q,warning=''):
        samples=np.asarray(history,float)
        if samples.ndim!=2 or samples.shape[1]!=6 or len(samples)<5 or not np.isfinite(samples).all():
            raise ValueError('Wait for stationary feedback samples')
        if np.max(np.ptp(samples,axis=0))>.5:raise ValueError('Arm moving; hold contact still before C')
        point=lowest_bare_finger_point(model,data,q)
        self.document['samples'].append(dict(point,captured_at=datetime.now().isoformat(),
            real_pos=samples[-1].tolist(),sim_rad=np.asarray(q).tolist(),
            diagnostic_warning=warning,contact_confirmed_by='operator_C_key_not_force_sensor'))
        self.write()
        self.status=f'Saved {len(self.document["samples"])}; bottom XYZ m: '+', '.join(f'{v:.4f}' for v in point['point_base_m'])

    def panel(self):return f'Floor samples {len(self.document["samples"])}\n{self.status}'

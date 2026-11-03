"""Fresh official CUDA observations for controller and dataset inputs. No object truth access."""
import time
import numpy as np
from .detector import YoloDetector
from .geometry import PositionEstimator,PerceptionRejected

ENVIRONMENT_FEATURE_NAMES=[
    'cube.x_m','cube.y_m','cube.z_m','cube.yaw_rad','cube.confidence','cube.age_s','cube.valid',
    'box.floor_x_m','box.floor_y_m','box.floor_z_m','box.yaw_rad','box.confidence','box.age_s','box.valid']

class VisionObserver:
    source='official_ultralytics_cuda'
    def __init__(self,cameras,weights):
        self.cameras=cameras;self.detector=YoloDetector(weights);self.estimator=PositionEstimator()
        self.latest={};self.events=[]

    def observe(self,camera,required):
        start=time.monotonic();frame=self.cameras.capture(camera)
        detections=self.detector(frame.rgb);result=self.estimator.estimate(frame,detections)
        event={'camera':camera,'sim_time':frame.timestamp,'wall_latency_s':time.monotonic()-start,'result':result}
        self.events.append(event)
        missing=set(required)-set(result['poses'])
        if missing:
            raise PerceptionRejected(f'{camera} observation missing {sorted(missing)}: {result["rejected"]}')
        for name,pose in result['poses'].items():self.latest[name]=(pose,frame.timestamp)
        return result['poses']

    def features(self,timestamp):
        values=[]
        for name in ['cube','box']:
            if name not in self.latest:
                values.extend([0.,0.,0.,0.,0.,0.,0.]);continue
            pose,when=self.latest[name];age=max(0.,timestamp-when)
            confidence=pose.get('detector_confidence')
            valid=float(age<=.5 and confidence is not None)
            # Held measurements are explicit: age/valid indicate stale observations.
            values.extend([*pose['center_world'],pose['yaw_rad'],float(confidence or 0.),age,valid])
        return np.asarray(values,dtype=np.float32)

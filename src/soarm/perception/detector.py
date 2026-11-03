"""Official GPU YOLO inference adapter. No CPU detector fallback."""
import hashlib
from pathlib import Path
import numpy as np
from .geometry import Detection

class YoloDetector:
    def __init__(self,weights,confidence=.25):
        from ..training.common import require_cuda
        require_cuda()
        from ultralytics import YOLO
        self.weights=Path(weights).resolve()
        if not self.weights.is_file():raise FileNotFoundError(self.weights)
        self.model=YOLO(str(self.weights));self.confidence=confidence
        self.sha256=hashlib.sha256(self.weights.read_bytes()).hexdigest()

    def __call__(self,rgb):
        # Ultralytics numpy source expects BGR, while render observations are RGB.
        result=self.model.predict(source=np.ascontiguousarray(rgb[:,:,::-1]),device=0,imgsz=320,
                                  conf=self.confidence,verbose=False)[0]
        detections=[]
        for box,cls,conf in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy()):
            name=result.names[int(cls)]
            if name in {'cube','box'}:detections.append(Detection(name,tuple(map(float,box)),float(conf),'official_ultralytics_cuda'))
        return detections

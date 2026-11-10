# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Official GPU YOLO inference adapter. No CPU detector fallback."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import hashlib
from pathlib import Path
import numpy as np
from .geometry import Detection

# === 자료형/동작 묶음: YoloDetector; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class YoloDetector:
    # === 처리 단위: __init__ ===
    # 입력: self, weights, confidence (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,weights,confidence=.25):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from ..training.common import require_cuda
        require_cuda()
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from ultralytics import YOLO
        # 값 준비/갱신: Path, weights → self.weights. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.weights=Path(weights).resolve()
        # --- 조건 분기: not self.weights.is_file()를 만족할 때 아래 블록을 실행합니다. ---
        if not self.weights.is_file():raise FileNotFoundError(self.weights)
        # 값 준비/갱신: YOLO, self, str → self.model. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.model=YOLO(str(self.weights));self.confidence=confidence
        # 값 준비/갱신: hashlib, self → self.sha256. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sha256=hashlib.sha256(self.weights.read_bytes()).hexdigest()

    # === 처리 단위: __call__ ===
    # 입력: self, rgb (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def __call__(self,rgb):
        # Ultralytics numpy source expects BGR, while render observations are RGB.
        # 값 준비/갱신: np, rgb, self → result. 다음 사용: for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()): 에 전달됩니다.
        result=self.model.predict(source=np.ascontiguousarray(rgb[:,:,::-1]),device=0,imgsz=320,
                                  conf=self.confidence,verbose=False)[0]
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → detections. 다음 사용: detections.append(Detection(name, tuple(map(float, box)), float(conf), 'official_ultralytics_cuda')) 에 전달됩니다.
        detections=[]
        # --- 반복 처리: zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy())에서 항목을 하나씩 받아 (box, cls, conf)에 넣습니다. ---
        for box,cls,conf in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy()):
            # 값 준비/갱신: cls, int, result → name. 다음 사용: if name in {'cube', 'box'}: 에 전달됩니다.
            name=result.names[int(cls)]
            # --- 조건 분기: name in {'cube', 'box'}를 만족할 때 아래 블록을 실행합니다. ---
            if name in {'cube','box'}:detections.append(Detection(name,tuple(map(float,box)),float(conf),'official_ultralytics_cuda'))
        # --- 결과 반환: detections를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return detections

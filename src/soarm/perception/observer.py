# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Fresh official CUDA observations for controller and dataset inputs. No object truth access."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import time
import numpy as np
from .detector import YoloDetector
from .geometry import PositionEstimator,PerceptionRejected

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → ENVIRONMENT_FEATURE_NAMES. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
ENVIRONMENT_FEATURE_NAMES=[
    'cube.x_m','cube.y_m','cube.z_m','cube.yaw_rad','cube.confidence','cube.age_s','cube.valid',
    'box.floor_x_m','box.floor_y_m','box.floor_z_m','box.yaw_rad','box.confidence','box.age_s','box.valid']

# === 자료형/동작 묶음: VisionObserver; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class VisionObserver:
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → source. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    source='official_ultralytics_cuda'
    # === 처리 단위: __init__ ===
    # 입력: self, cameras, weights (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,cameras,weights):
        # 값 준비/갱신: cameras → self.cameras. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.cameras=cameras;self.detector=YoloDetector(weights);self.estimator=PositionEstimator()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.latest. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.latest={};self.events=[]

    # === 처리 단위: observe ===
    # 입력: self, camera, required (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/replay_hardware.py, src/soarm/control/vision_expert.py
    def observe(self,camera,required):
        # 값 준비/갱신: time → start. 다음 사용: event = {'camera': camera, 'sim_time': frame.timestamp, 'wall_latency_s': time.monotonic() - start, 'result': result} 에 전달됩니다.
        start=time.monotonic();frame=self.cameras.capture(camera)
        # 값 준비/갱신: frame, self → detections. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        detections=self.detector(frame.rgb);result=self.estimator.estimate(frame,detections)
        # 값 준비/갱신: camera, frame, result, start, time → event. 다음 사용: self.events.append(event) 에 전달됩니다.
        # 계산 순서: time.monotonic() 와 start → 뺍니다.
        event={'camera':camera,'sim_time':frame.timestamp,'wall_latency_s':time.monotonic()-start,'result':result}
        self.events.append(event)
        # 값 준비/갱신: required, result, set → missing. 다음 사용: if missing: 에 전달됩니다.
        # 계산 순서: set(required) 와 set(result['poses']) → 뺍니다.
        missing=set(required)-set(result['poses'])
        # --- 조건 분기: missing를 만족할 때 아래 블록을 실행합니다. ---
        if missing:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected(f'{camera} observation missing {sorted(missing)}: {result["rejected"]}')
        # --- 반복 처리: result['poses'].items()에서 항목을 하나씩 받아 (name, pose)에 넣습니다. ---
        for name,pose in result['poses'].items():self.latest[name]=(pose,frame.timestamp)
        # --- 결과 반환: result['poses']를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return result['poses']

    # === 처리 단위: features ===
    # 입력: self, timestamp (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/recording/episode.py, tests/test_vision_recording.py
    def features(self,timestamp):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → values. 다음 사용: values.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) 에 전달됩니다.
        values=[]
        # --- 반복 처리: ['cube', 'box']에서 항목을 하나씩 받아 name에 넣습니다. ---
        for name in ['cube','box']:
            # --- 조건 분기: name not in self.latest를 만족할 때 아래 블록을 실행합니다. ---
            if name not in self.latest:
                values.extend([0.,0.,0.,0.,0.,0.,0.]);continue
            # 값 준비/갱신: name, self → (pose, when). 다음 사용: confidence = pose.get('detector_confidence') 에 전달됩니다.
            pose,when=self.latest[name];age=max(0.,timestamp-when)
            # 값 준비/갱신: pose → confidence. 다음 사용: valid = float(age <= 0.5 and confidence is not None) 에 전달됩니다.
            confidence=pose.get('detector_confidence')
            # 값 준비/갱신: age, confidence, float → valid. 다음 사용: values.extend([*pose['center_world'], pose['yaw_rad'], float(confidence or 0.0), age, valid]) 에 전달됩니다.
            valid=float(age<=.5 and confidence is not None)
            # Held measurements are explicit: age/valid indicate stale observations.
            values.extend([*pose['center_world'],pose['yaw_rad'],float(confidence or 0.),age,valid])
        # --- 결과 반환: np.asarray(values, dtype=np.float32)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return np.asarray(values,dtype=np.float32)

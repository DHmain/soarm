# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Read-only follower and camera sampling. No motor/torque write endpoints."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from collections import deque
from datetime import datetime
import threading
import time

import numpy as np

from .web_controller import USBFollower
from ..recording.initial_pose import JOINT_NAMES

# 값 준비/갱신: 코드에 적힌 리터럴 상수 → WRIST_PATH. 다음 사용: def __init__(self, camera_path=WRIST_PATH, *, transport_factory=USBFollower, camera_factory=None): 에 전달됩니다.
WRIST_PATH = '/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0'


# === 자료형/동작 묶음: LiveMonitor; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class LiveMonitor:
    # === 처리 단위: __init__ ===
    # 입력: self, camera_path, transport_factory, camera_factory (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self, camera_path=WRIST_PATH, *, transport_factory=USBFollower, camera_factory=None):
        # 값 준비/갱신: camera_path → self.camera_path. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.camera_path = camera_path
        # 값 준비/갱신: transport_factory → self.transport_factory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.transport_factory = transport_factory
        # 값 준비/갱신: camera_factory → self.camera_factory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.camera_factory = camera_factory
        # 값 준비/갱신: threading → self.lock. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.lock = threading.RLock()
        # 값 준비/갱신: threading → self.shutdown. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.shutdown = threading.Event()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.thread. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.thread = None
        # 값 준비/갱신: deque → self.samples. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.samples = deque(maxlen=1200)
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.jpeg. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.jpeg = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.frame_at. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.frame_at = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.error = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.camera_error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.camera_error = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.connected = False
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.running. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.running = False
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.port. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.port = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.sequence. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.sequence = 0

    # === 처리 단위: start ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, tests/test_live_monitor.py, tests/test_web_http.py
    def start(self):
        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.lock:
            # --- 조건 분기: self.thread and self.thread.is_alive()를 만족할 때 아래 블록을 실행합니다. ---
            if self.thread and self.thread.is_alive():
                # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.status()
            self.shutdown.clear()
            self.samples.clear()
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.jpeg. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.jpeg = None
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.frame_at. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.frame_at = None
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.port. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.port = None
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.connected = False
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.running. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.running = True
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.error, self.camera_error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.error = self.camera_error = None
            # 값 준비/갱신: self, threading → self.thread. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: _run ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def _run(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        import cv2
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transport. 다음 사용: identity = transport.connect() 에 전달됩니다.
        transport = None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → camera. 다음 사용: if not camera.isOpened(): 에 전달됩니다.
        camera = None
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: self → transport. 다음 사용: identity = transport.connect() 에 전달됩니다.
            transport = self.transport_factory()
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: transport → identity. 다음 사용: self.port = identity['port'] 에 전달됩니다.
                identity = transport.connect()
                # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.lock:
                    # 값 준비/갱신: identity → self.port. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.port = identity['port']
                    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.connected = True
            except Exception as exc:
                # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.lock:
                    # 값 준비/갱신: exc → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.error = f'Follower 연결 실패: {exc}'
                transport.close()
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transport. 다음 사용: if transport is not None and now >= next_read: 에 전달됩니다.
                transport = None
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: cv2, path, self → factory. 다음 사용: camera = factory(self.camera_path) 에 전달됩니다.
                factory = self.camera_factory or (lambda path: cv2.VideoCapture(path, cv2.CAP_V4L2))
                # 값 준비/갱신: factory, self → camera. 다음 사용: if not camera.isOpened(): 에 전달됩니다.
                camera = factory(self.camera_path)
                # --- 조건 분기: not camera.isOpened()를 만족할 때 아래 블록을 실행합니다. ---
                if not camera.isOpened():
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('카메라를 열지 못했습니다. 다른 프로그램의 점유를 확인하세요.')
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception as exc:
                # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.lock:
                    # 값 준비/갱신: exc, str → self.camera_error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.camera_error = str(exc)
                # --- 조건 분기: camera is not None를 만족할 때 아래 블록을 실행합니다. ---
                if camera is not None:
                    camera.release()
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → camera. 다음 사용: if camera is not None: 에 전달됩니다.
                camera = None
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → next_read. 다음 사용: if transport is not None and now >= next_read: 에 전달됩니다.
            next_read = 0.
            # --- 반복 조건: not self.shutdown.is_set()가 참인 동안 실행합니다. ---
            while not self.shutdown.is_set():
                # 값 준비/갱신: time → now. 다음 사용: if transport is not None and now >= next_read: 에 전달됩니다.
                now = time.monotonic()
                # --- 조건 분기: transport is not None and now >= next_read를 만족할 때 아래 블록을 실행합니다. ---
                if transport is not None and now >= next_read:
                    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                    try:
                        # 값 준비/갱신: transport → (real, torque). 다음 사용: if np.asarray(real).shape != (6,) or not np.isfinite(real).all(): 에 전달됩니다.
                        real, torque = transport.read()
                        # --- 조건 분기: np.asarray(real).shape != (6,) or not np.isfinite(real).all()를 만족할 때 아래 블록을 실행합니다. ---
                        if np.asarray(real).shape != (6,) or not np.isfinite(real).all():
                            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                            raise ValueError('유효하지 않은 관절 피드백')
                        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                        with self.lock:
                            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.sequence. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                            self.sequence += 1
                            self.samples.append({'seq': self.sequence, 'time': time.time(),
                                                 'real': np.asarray(real).tolist(), 'torque': torque})
                    except Exception as exc:
                        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                        with self.lock:
                            # 값 준비/갱신: exc → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                            self.error = f'Follower 피드백 중단: {exc}'
                            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                            self.connected = False
                        transport.close()
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → transport. 다음 사용: if transport is not None: 에 전달됩니다.
                        transport = None
                    # 값 준비/갱신: time → next_read. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                    # 계산 순서: time.monotonic() 와 0.05 → 더합니다.
                    next_read = time.monotonic() + .05
                # --- 조건 분기: camera is not None를 만족할 때 아래 블록을 실행합니다. ---
                if camera is not None:
                    # 값 준비/갱신: camera → (ok, frame). 다음 사용: if not ok: 에 전달됩니다.
                    ok, frame = camera.read()
                    # --- 조건 분기: not ok를 만족할 때 아래 블록을 실행합니다. ---
                    if not ok:
                        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                        with self.lock:
                            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.camera_error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                            self.camera_error = '카메라 영상 수신 중단'
                        camera.release()
                        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → camera. 다음 사용: if camera is not None: 에 전달됩니다.
                        camera = None
                    else:
                        # 값 준비/갱신: cv2, frame → (ok, encoded). 다음 사용: if ok: 에 전달됩니다.
                        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        # --- 조건 분기: ok를 만족할 때 아래 블록을 실행합니다. ---
                        if ok:
                            # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                            with self.lock:
                                # 값 준비/갱신: encoded → self.jpeg. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                                self.jpeg = encoded.tobytes()
                                # 값 준비/갱신: time → self.frame_at. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                                self.frame_at = time.time()
                else:
                    self.shutdown.wait(.02)
        except Exception as exc:
            # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.lock:
                # 값 준비/갱신: exc → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.error = f'관측 중단: {exc}'
        finally:
            # --- 조건 분기: camera is not None를 만족할 때 아래 블록을 실행합니다. ---
            if camera is not None:
                camera.release()
            # --- 조건 분기: transport is not None를 만족할 때 아래 블록을 실행합니다. ---
            if transport is not None:
                transport.close()
            # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.lock:
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.connected = False
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.running. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.running = False

    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):
        self.shutdown.set()
        # 값 준비/갱신: self → thread. 다음 사용: if thread: 에 전달됩니다.
        thread = self.thread
        # --- 조건 분기: thread를 만족할 때 아래 블록을 실행합니다. ---
        if thread:
            thread.join(timeout=3)
        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.lock:
            # --- 조건 분기: thread and thread.is_alive()를 만족할 때 아래 블록을 실행합니다. ---
            if thread and thread.is_alive():
                # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.error = '장치 종료 대기 중; 종료 후 다시 연결하세요.'
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.connected. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.connected = False
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: status ===
    # 입력: self, after (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def status(self, after=0):
        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.lock:
            # 값 준비/갱신: time → now. 다음 사용: return {'running': self.running, 'connected': self.connected, 'port': self.port, 'joint_names': JOINT_NAMES, 'camera_path': self.camera_path, 'camera_age_s':… 에 전달됩니다.
            now = time.time()
            # 값 준비/갱신: self → last. 다음 사용: return {'running': self.running, 'connected': self.connected, 'port': self.port, 'joint_names': JOINT_NAMES, 'camera_path': self.camera_path, 'camera_age_s':… 에 전달됩니다.
            last = self.samples[-1] if self.samples else None
            # --- 결과 반환: {'running': self.running, 'connected': self.connected, 'port': self.port, 'joint_names': JOINT_NAMES, 'camera_path': self.camera_path, 'camera_age_s': None if self.frame_at is N…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. self.samples에서 값을 꺼내 s에 대입합니다.
            #      s['seq'] > after가 참인 항목만 남깁니다.
            #   마지막: dict(s)를 계산하여 리스트에 순서대로 모읍니다.
            # 계산 순서: now 와 last['time'] → 뺍니다.
            # 계산 순서: now 와 self.frame_at → 뺍니다.
            return {'running': self.running, 'connected': self.connected, 'port': self.port,
                    'joint_names': JOINT_NAMES, 'camera_path': self.camera_path,
                    'camera_age_s': None if self.frame_at is None else now-self.frame_at,
                    'feedback_age_s': None if last is None else now-last['time'],
                    'samples': [dict(s) for s in self.samples if s['seq'] > after],
                    'last': last, 'error': self.error, 'camera_error': self.camera_error,
                    'read_only': True, 'motor_commands_sent': 0}

    # === 처리 단위: frame ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, tests/test_live_monitor.py, tests/test_perception_geometry.py
    def frame(self):
        # --- 자원 범위: self.lock를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.lock:
            # --- 조건 분기: self.frame_at is None or time.time() - self.frame_at > 2를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: time.time() 와 self.frame_at → 뺍니다.
            if self.frame_at is None or time.time()-self.frame_at > 2:
                # --- 결과 반환: None를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return None
            # --- 결과 반환: self.jpeg를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.jpeg

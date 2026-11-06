"""Read-only follower and camera sampling. No motor/torque write endpoints."""
from collections import deque
from datetime import datetime
import threading
import time

import numpy as np

from .web_controller import USBFollower
from ..recording.initial_pose import JOINT_NAMES

WRIST_PATH = '/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0'


class LiveMonitor:
    def __init__(self, camera_path=WRIST_PATH, *, transport_factory=USBFollower, camera_factory=None):
        self.camera_path = camera_path
        self.transport_factory = transport_factory
        self.camera_factory = camera_factory
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.thread = None
        self.samples = deque(maxlen=1200)
        self.jpeg = None
        self.frame_at = None
        self.error = None
        self.camera_error = None
        self.connected = False
        self.running = False
        self.port = None
        self.sequence = 0

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return self.status()
            self.shutdown.clear()
            self.samples.clear()
            self.jpeg = None
            self.frame_at = None
            self.port = None
            self.connected = False
            self.running = True
            self.error = self.camera_error = None
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self.status()

    def _run(self):
        import cv2
        transport = None
        camera = None
        try:
            transport = self.transport_factory()
            try:
                identity = transport.connect()
                with self.lock:
                    self.port = identity['port']
                    self.connected = True
            except Exception as exc:
                with self.lock:
                    self.error = f'Follower 연결 실패: {exc}'
                transport.close()
                transport = None
            try:
                factory = self.camera_factory or (lambda path: cv2.VideoCapture(path, cv2.CAP_V4L2))
                camera = factory(self.camera_path)
                if not camera.isOpened():
                    raise ValueError('카메라를 열지 못했습니다. 다른 프로그램의 점유를 확인하세요.')
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception as exc:
                with self.lock:
                    self.camera_error = str(exc)
                if camera is not None:
                    camera.release()
                camera = None
            next_read = 0.
            while not self.shutdown.is_set():
                now = time.monotonic()
                if transport is not None and now >= next_read:
                    try:
                        real, torque = transport.read()
                        if np.asarray(real).shape != (6,) or not np.isfinite(real).all():
                            raise ValueError('유효하지 않은 관절 피드백')
                        with self.lock:
                            self.sequence += 1
                            self.samples.append({'seq': self.sequence, 'time': time.time(),
                                                 'real': np.asarray(real).tolist(), 'torque': torque})
                    except Exception as exc:
                        with self.lock:
                            self.error = f'Follower 피드백 중단: {exc}'
                            self.connected = False
                        transport.close()
                        transport = None
                    next_read = time.monotonic() + .05
                if camera is not None:
                    ok, frame = camera.read()
                    if not ok:
                        with self.lock:
                            self.camera_error = '카메라 영상 수신 중단'
                        camera.release()
                        camera = None
                    else:
                        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            with self.lock:
                                self.jpeg = encoded.tobytes()
                                self.frame_at = time.time()
                else:
                    self.shutdown.wait(.02)
        except Exception as exc:
            with self.lock:
                self.error = f'관측 중단: {exc}'
        finally:
            if camera is not None:
                camera.release()
            if transport is not None:
                transport.close()
            with self.lock:
                self.connected = False
                self.running = False

    def close(self):
        self.shutdown.set()
        thread = self.thread
        if thread:
            thread.join(timeout=3)
        with self.lock:
            if thread and thread.is_alive():
                self.error = '장치 종료 대기 중; 종료 후 다시 연결하세요.'
            self.connected = False
        return self.status()

    def status(self, after=0):
        with self.lock:
            now = time.time()
            last = self.samples[-1] if self.samples else None
            return {'running': self.running, 'connected': self.connected, 'port': self.port,
                    'joint_names': JOINT_NAMES, 'camera_path': self.camera_path,
                    'camera_age_s': None if self.frame_at is None else now-self.frame_at,
                    'feedback_age_s': None if last is None else now-last['time'],
                    'samples': [dict(s) for s in self.samples if s['seq'] > after],
                    'last': last, 'error': self.error, 'camera_error': self.camera_error,
                    'read_only': True, 'motor_commands_sent': 0}

    def frame(self):
        with self.lock:
            if self.frame_at is None or time.time()-self.frame_at > 2:
                return None
            return self.jpeg

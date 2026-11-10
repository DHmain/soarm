# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Local USB follower control and persistent three-pose storage.

Serial I/O is serialized; HTTP status reads use cached observations. No device
is opened at import or startup. Only explicit connect/torque/move actions do so.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
from .replay_hardware import JointMapping
from .floor_clearance import FloorClearance
from .audit_display_mapping import diagnostic_guard
from .display_alignment import calibration_digest
from ..pick_place import ROOT, MotionRejected
from ..recording.initial_pose import JOINT_NAMES

# 값 준비/갱신: JOINT_NAMES, n → KEYS. 다음 사용: return (np.array([obs[k] for k in KEYS], float), [int(torque[n]) for n in JOINT_NAMES]) 에 전달됩니다.
# 축약 반복 풀어 읽기:
#   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
#   마지막: n + '.pos'를 계산하여 리스트에 순서대로 모읍니다.
# 계산 순서: n 와 '.pos' → 더합니다.
KEYS=[n+'.pos' for n in JOINT_NAMES]


# === 자료형/동작 묶음: USBFollower; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class USBFollower:
    """Real LeRobot bus: deliberately bypass configure/automatic calibration."""
    # === 처리 단위: __init__ ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self):self.robot=None

    # === 처리 단위: connect ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
    def connect(self):
        # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
        from serial.tools import list_ports
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
        # 값 준비/갱신: list_ports, p → ports. 다음 사용: port = ports.get('5B14111556') 에 전달됩니다.
        # 축약 반복 풀어 읽기:
        #   1. list_ports.comports()에서 값을 꺼내 p에 대입합니다.
        #      p.serial_number가 참인 항목만 남깁니다.
        #   마지막: p.serial_number를 키, p.device를 값으로 딕셔너리에 저장합니다.
        ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
        # 값 준비/갱신: ports → port. 다음 사용: if not port: 에 전달됩니다.
        port=ports.get('5B14111556')
        # --- 조건 분기: not port를 만족할 때 아래 블록을 실행합니다. ---
        if not port:raise ValueError('Follower USB가 없습니다. 전원과 USB 연결을 확인하세요.')
        # 값 준비/갱신: SO101Follower, SO101FollowerConfig, port → self.robot. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,
            cameras={},disable_torque_on_disconnect=False,max_relative_target=None))
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            self.robot.bus.connect()
            # --- 조건 분기: not self.robot.is_calibrated를 만족할 때 아래 블록을 실행합니다. ---
            if not self.robot.is_calibrated:raise ValueError('모터와 저장된 보정값이 다릅니다.')
            # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
            from dataclasses import asdict
            # 값 준비/갱신: asdict, c, calibration_digest, n, self → digest. 다음 사용: return {'port': port, 'motor_readback_sha256': digest} 에 전달됩니다.
            # 축약 반복 풀어 읽기:
            #   1. self.robot.bus.read_calibration().items()에서 값을 꺼내 (n, c)에 대입합니다.
            #   마지막: n를 키, asdict(c)를 값으로 딕셔너리에 저장합니다.
            digest=calibration_digest({n:asdict(c) for n,c in self.robot.bus.read_calibration().items()})
            # --- 결과 반환: {'port': port, 'motor_readback_sha256': digest}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return {'port':port,'motor_readback_sha256':digest}
        except BaseException:
            self.close();raise

    # === 처리 단위: read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_http.py
    def read(self):
        # 값 준비/갱신: time → start. 다음 사용: if time.monotonic() - start > 0.1: 에 전달됩니다.
        start=time.monotonic()
        # 값 준비/갱신: self → obs. 다음 사용: return (np.array([obs[k] for k in KEYS], float), [int(torque[n]) for n in JOINT_NAMES]) 에 전달됩니다.
        obs=self.robot.get_observation()
        # 값 준비/갱신: self → torque. 다음 사용: return (np.array([obs[k] for k in KEYS], float), [int(torque[n]) for n in JOINT_NAMES]) 에 전달됩니다.
        torque=self.robot.bus.sync_read('Torque_Enable',normalize=False)
        # --- 조건 분기: time.monotonic() - start > 0.1를 만족할 때 아래 블록을 실행합니다. ---
        # 계산 순서: time.monotonic() 와 start → 뺍니다.
        if time.monotonic()-start>.1:raise MotionRejected('USB 피드백 지연이 100ms를 넘었습니다.')
        # --- 결과 반환: (np.array([obs[k] for k in KEYS], float), [int(torque[n]) for n in JOINT_NAMES])를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        # 축약 반복 풀어 읽기:
        #   1. KEYS에서 값을 꺼내 k에 대입합니다.
        #   마지막: obs[k]를 계산하여 리스트에 순서대로 모읍니다.
        # 축약 반복 풀어 읽기:
        #   1. JOINT_NAMES에서 값을 꺼내 n에 대입합니다.
        #   마지막: int(torque[n])를 계산하여 리스트에 순서대로 모읍니다.
        return np.array([obs[k] for k in KEYS],float),[int(torque[n]) for n in JOINT_NAMES]

    # === 처리 단위: position_mode ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def position_mode(self):
        # --- 결과 반환: not any(self.robot.bus.sync_read('Operating_Mode', normalize=False).values())를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return not any(self.robot.bus.sync_read('Operating_Mode',normalize=False).values())

    # === 처리 단위: send ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def send(self,real):self.robot.send_action(dict(zip(KEYS,np.asarray(real,float).tolist())))
    # === 처리 단위: torque ===
    # 입력: self, enabled (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def torque(self,enabled):
        # --- 조건 분기: enabled를 만족할 때 아래 블록을 실행합니다. ---
        if enabled:self.robot.bus.enable_torque()
        else:self.robot.bus.disable_torque()
    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):
        # --- 조건 분기: self.robot and self.robot.bus.is_connected를 만족할 때 아래 블록을 실행합니다. ---
        if self.robot and self.robot.bus.is_connected:self.robot.bus.disconnect(disable_torque=False)


# === 자료형/동작 묶음: DemoFollower; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class DemoFollower:
    # === 처리 단위: __init__ ===
    # 입력: self, mapping (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,mapping):
        # 값 준비/갱신: mapping, np → self.real. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real=mapping.forward(np.array([0.,0.,0.,.2,0.,0.]));self.enabled=False
    # === 처리 단위: connect ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
    def connect(self):return {'port':'DEMO · 실제 모터 미연결','motor_readback_sha256':None}
    # === 처리 단위: read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_http.py
    def read(self):return self.real.copy(),[int(self.enabled)]*6
    # === 처리 단위: position_mode ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def position_mode(self):return True
    # === 처리 단위: send ===
    # 입력: self, real (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def send(self,real):self.real=np.array(real,float)
    # === 처리 단위: torque ===
    # 입력: self, enabled (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def torque(self,enabled):self.enabled=enabled
    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):pass


# === 자료형/동작 묶음: PoseController; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class PoseController:
    # === 처리 단위: __init__ ===
    # 입력: self, pose_file, mapping_path, floor_path, candidate_path, demo, transport_factory, guard_factory (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/recording/generate_motion.py, src/soarm/sim_to_real/adapted_teacher.py
    def __init__(self,pose_file,mapping_path,floor_path,candidate_path,*,demo=False,
                 transport_factory=None,guard_factory=None):
        # 값 준비/갱신: Path, pose_file → self.pose_file. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.pose_file=Path(pose_file);self.mapping_path=Path(mapping_path)
        # 값 준비/갱신: Path → self.calibration. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: Path.home() 와 '.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json' → 나눕니다.
        self.calibration=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
        # 값 준비/갱신: JointMapping, json, self → self.mapping. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.mapping=JointMapping(json.loads(self.mapping_path.read_text()))
        # --- 조건 분기: self.mapping.data.get('control_scope') != 'saved_pose_controller_v1'를 만족할 때 아래 블록을 실행합니다. ---
        if self.mapping.data.get('control_scope')!='saved_pose_controller_v1':
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise ValueError('자세 조종기 전용 매핑 설정이 필요합니다.')
        # 값 준비/갱신: FloorClearance, Path, floor_path, json → self.floor. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.floor=FloorClearance(json.loads(Path(floor_path).read_text()))
        self.floor.check_candidate(candidate_path)
        # 값 준비/갱신: Path, floor_path, hashlib, self → self.signature. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: self.mapping_path.read_bytes() 와 Path(floor_path).read_bytes() → 더합니다.
        self.signature=hashlib.sha256((self.mapping_path.read_bytes()+Path(floor_path).read_bytes()).strip()).hexdigest()
        # 값 준비/갱신: demo → self.demo. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.demo=demo;self.transport_factory=transport_factory or (lambda:DemoFollower(self.mapping) if demo else USBFollower())
        # 값 준비/갱신: guard_factory, self → self.guard_factory. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.guard_factory=guard_factory or self._new_guard
        # 값 준비/갱신: threading → self.io. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.io=threading.RLock();self.cancel=threading.Event();self.shutdown=threading.Event()
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.transport. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.transport=None;self.motion=None;self.busy=False;self.phase='대기';self.error=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.progress. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.progress=0.;self.real=None;self.torque_state=None;self.last_read=None;self.port=None
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.history. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.history=[];self.events=[];self.poses={};self.poller=None;self.command_count=0
        # 값 준비/갱신: ROOT, datetime → self.audit. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        # 계산 순서: ROOT 와 'artifacts/control' → 나눕니다.
        # 계산 순서: ROOT / 'artifacts/control' 와 f'web_controller_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl' → 나눕니다.
        self.audit=ROOT/'artifacts/control'/f'web_controller_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
        # --- 조건 분기: self.pose_file.exists()를 만족할 때 아래 블록을 실행합니다. ---
        if self.pose_file.exists():
            # 값 준비/갱신: json, self → doc. 다음 사용: if doc.get('schema_version') != 1 or doc.get('demo') != demo: 에 전달됩니다.
            doc=json.loads(self.pose_file.read_text())
            # --- 조건 분기: doc.get('schema_version') != 1 or doc.get('demo') != demo를 만족할 때 아래 블록을 실행합니다. ---
            if doc.get('schema_version')!=1 or doc.get('demo')!=demo:raise ValueError('자세 파일 형식/실기 모드가 다릅니다.')
            # 값 준비/갱신: doc → self.poses. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.poses=doc.get('poses',{})

    # === 처리 단위: _new_guard ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def _new_guard(self):
        # 값 준비/갱신: diagnostic_guard → guard. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
        guard=diagnostic_guard(.01,True,[.1,.1]);guard.floor_clearance=self.floor;return guard

    # === 처리 단위: _event ===
    # 입력: self, action, **values (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def _event(self,action,**values):
        # 값 준비/갱신: action, datetime, self, values → row. 다음 사용: self.events.append(row) 에 전달됩니다.
        row={'at':datetime.now().isoformat(),'action':action,'demo':self.demo,**values}
        self.events.append(row);self.events=self.events[-15:]
        self.audit.parent.mkdir(parents=True,exist_ok=True)
        # --- 자원 범위: self.audit.open('a')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.audit.open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')

    # === 처리 단위: _connected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def _connected(self):
        # --- 조건 분기: self.transport is None를 만족할 때 아래 블록을 실행합니다. ---
        if self.transport is None:raise ValueError('먼저 USB 연결을 누르세요.')

    # === 처리 단위: _read ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py, tests/test_web_controller.py, tests/test_web_http.py
    def _read(self):
        self._connected();real,torque=self.transport.read()
        # --- 조건 분기: np.asarray(real).shape != (6,) or not np.isfinite(real).all()를 만족할 때 아래 블록을 실행합니다. ---
        if np.asarray(real).shape!=(6,) or not np.isfinite(real).all():raise MotionRejected('유효하지 않은 관절 피드백')
        # 값 준비/갱신: float, np, real → self.real. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.real=np.asarray(real,float);self.torque_state=list(torque);self.last_read=time.monotonic()
        self.history.append(self.real.copy());self.history=self.history[-10:]
        # --- 결과 반환: (self.real.copy(), self.torque_state.copy())를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.real.copy(),self.torque_state.copy()

    # === 처리 단위: connect ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/check_current_pose.py, src/soarm/control/live_monitor.py, src/soarm/control/replay_hardware.py, src/soarm/control/short_motor_test.py, src/soarm/control/teleop_mujoco.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/recording/capture_real_grasp.py, tests/test_web_controller.py
    def connect(self):
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            # --- 조건 분기: self.transport를 만족할 때 아래 블록을 실행합니다. ---
            if self.transport:return self.status()
            # --- 조건 분기: self.motion and self.motion.is_alive()를 만족할 때 아래 블록을 실행합니다. ---
            if self.motion and self.motion.is_alive():raise ValueError('이전 이동이 종료될 때까지 기다리세요.')
            # --- 조건 분기: not self.demo를 만족할 때 아래 블록을 실행합니다. ---
            if not self.demo:self.mapping.require_verified(self.calibration,'my_follower_arm')
            # 값 준비/갱신: self → transport. 다음 사용: identity = transport.connect() 에 전달됩니다.
            transport=self.transport_factory()
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: transport → identity. 다음 사용: if not self.demo and identity['motor_readback_sha256'] != self.mapping.data['motor_readback_sha256']: 에 전달됩니다.
                identity=transport.connect()
                # --- 조건 분기: not self.demo and identity['motor_readback_sha256'] != self.mapping.data['motor_readback_sha256']를 만족할 때 아래 블록을 실행합니다. ---
                if not self.demo and identity['motor_readback_sha256']!=self.mapping.data['motor_readback_sha256']:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('모터 보정값이 매핑 생성 당시와 다릅니다.')
                # 값 준비/갱신: transport → self.transport. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.transport=transport;self.port=identity['port'];self._read()
            except BaseException:
                transport.close();self.transport=None;raise
            self.shutdown.clear();self.error=None;self.phase='연결됨'
            self._event('connect',port=self.port,torque=self.torque_state)
            # 값 준비/갱신: self, threading → self.poller. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.poller=threading.Thread(target=self._poll,daemon=True);self.poller.start()
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: _poll ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def _poll(self):
        # --- 반복 조건: not self.shutdown.wait(0.2)가 참인 동안 실행합니다. ---
        while not self.shutdown.wait(.2):
            # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.io:
                # --- 조건 분기: not self.transport를 만족할 때 아래 블록을 실행합니다. ---
                if not self.transport:return
                # --- 조건 분기: self.busy를 만족할 때 아래 블록을 실행합니다. ---
                if self.busy:continue
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:self._read()
                except Exception as exc:
                    # 값 준비/갱신: exc → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.error=f'USB 피드백 실패: {exc}';self.phase='연결 오류';self.cancel.set()

    # === 처리 단위: status ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def status(self):
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            # 값 준비/갱신: self, time → age. 다음 사용: return {'demo': self.demo, 'connected': self.transport is not None, 'port': self.port, 'feedback_fresh': age is not None and age < 0.6, 'feedback_age_s': age… 에 전달됩니다.
            # 계산 순서: time.monotonic() 와 self.last_read → 뺍니다.
            age=None if self.last_read is None else time.monotonic()-self.last_read
            # --- 결과 반환: {'demo': self.demo, 'connected': self.transport is not None, 'port': self.port, 'feedback_fresh': age is not None and age < 0.6, 'feedback_age_s': age, 'real': None if self.real…를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            # 계산 순서: self.floor.padding 와 1000 → 곱합니다 (배열이면 원소별 곱).
            return {'demo':self.demo,'connected':self.transport is not None,'port':self.port,
                'feedback_fresh':age is not None and age<.6,'feedback_age_s':age,
                'real':None if self.real is None else self.real.tolist(),'joint_names':JOINT_NAMES,
                'torque':self.torque_state,'busy':self.busy,'phase':self.phase,'error':self.error,
                'progress':self.progress,'poses':copy.deepcopy(self.poses),'events':self.events[-8:],
                'range_min':self.mapping.real_min.tolist(),'range_max':self.mapping.real_max.tolist(),
                'signature':self.signature,'commands_sent':self.command_count,
                'floor_padding_mm':self.floor.padding*1000}

    # === 처리 단위: _stable ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    def _stable(self):
        # 값 준비/갱신: self → (real, torque). 다음 사용: return (real, torque) 에 전달됩니다.
        real,torque=self._read()
        # --- 조건 분기: len(self.history) < 5를 만족할 때 아래 블록을 실행합니다. ---
        if len(self.history)<5:raise ValueError('연결 후 1초 이상 정지하고 다시 시도하세요.')
        # --- 조건 분기: np.max(np.ptp(self.history[-5:], axis=0)) > 0.5를 만족할 때 아래 블록을 실행합니다. ---
        if np.max(np.ptp(self.history[-5:],axis=0))>.5:raise MotionRejected('팔이 움직이고 있습니다. 정지 후 다시 시도하세요.')
        # --- 결과 반환: (real, torque)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return real,torque

    # === 처리 단위: set_torque ===
    # 입력: self, enabled (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_server.py, tests/test_web_controller.py
    def set_torque(self,enabled):
        # --- 조건 분기: not isinstance(enabled, bool)를 만족할 때 아래 블록을 실행합니다. ---
        if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
        # --- 조건 분기: not enabled를 만족할 때 아래 블록을 실행합니다. ---
        if not enabled:self.cancel.set()
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            self._connected()
            # --- 조건 분기: enabled를 만족할 때 아래 블록을 실행합니다. ---
            if enabled:
                # --- 조건 분기: self.busy를 만족할 때 아래 블록을 실행합니다. ---
                if self.busy:raise ValueError('이동 중 토크 ON을 다시 실행할 수 없습니다.')
                # 값 준비/갱신: self → (real, _). 다음 사용: self.transport.send(real) 에 전달됩니다.
                real,_=self._stable();pose=self.mapping.inverse(real);self.guard_factory().check(pose,'web_hold')
                # --- 조건 분기: not self.transport.position_mode()를 만족할 때 아래 블록을 실행합니다. ---
                if not self.transport.position_mode():raise MotionRejected('모터가 위치 제어 모드가 아닙니다.')
                self.transport.send(real);self.command_count+=1
            self.transport.torque(enabled)
            # 값 준비/갱신: self → (_, torque). 다음 사용: if any((v != int(enabled) for v in torque)): 에 전달됩니다.
            _,torque=self._read()
            # --- 조건 분기: any((v != int(enabled) for v in torque))를 만족할 때 아래 블록을 실행합니다. ---
            # 축약 반복 풀어 읽기:
            #   1. torque에서 값을 꺼내 v에 대입합니다.
            #   마지막: v != int(enabled)를 요청될 때 하나씩 생성합니다.
            if any(v!=int(enabled) for v in torque):raise MotionRejected('토크 상태 읽기값이 요청과 다릅니다.')
            self._event('torque',enabled=enabled);self.error=None
            # --- 조건 분기: not self.busy를 만족할 때 아래 블록을 실행합니다. ---
            if not self.busy:self.phase='토크 ON · 현재 자세 유지' if enabled else '토크 OFF · 수동 조정 가능'
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: _slot ===
    # 입력: slot
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_controller.py
    @staticmethod
    def _slot(slot):
        # --- 조건 분기: str(slot) not in {'1', '2', '3'}를 만족할 때 아래 블록을 실행합니다. ---
        if str(slot) not in {'1','2','3'}:raise ValueError('자세 번호는 1~3입니다.')
        # --- 결과 반환: str(slot)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return str(slot)

    # === 처리 단위: save ===
    # 입력: self, slot (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/preview_scene.py, src/soarm/control/validate_vision.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/generate_motion.py, src/soarm/recording/reference_episode.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_web_controller.py
    def save(self,slot):
        # 값 준비/갱신: self, slot → slot. 다음 사용: self.poses[slot] = {'real': real.tolist(), 'sim_rad': pose.tolist(), 'signature': self.signature, 'saved_at': datetime.now().isoformat(), 'label': f'자세 {slot}'} 에 전달됩니다.
        slot=self._slot(slot)
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            # --- 조건 분기: self.busy를 만족할 때 아래 블록을 실행합니다. ---
            if self.busy:raise ValueError('이동 중에는 자세를 저장할 수 없습니다.')
            # 값 준비/갱신: self → (real, _). 다음 사용: self.poses[slot] = {'real': real.tolist(), 'sim_rad': pose.tolist(), 'signature': self.signature, 'saved_at': datetime.now().isoformat(), 'label': f'자세 {slot}'} 에 전달됩니다.
            real,_=self._stable();pose=self.mapping.inverse(real)
            self.guard_factory().check(pose,'web_save')
            # 값 준비/갱신: datetime, pose, real, self, slot → self.poses[slot]. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.poses[slot]={'real':real.tolist(),'sim_rad':pose.tolist(),'signature':self.signature,
                'saved_at':datetime.now().isoformat(),'label':f'자세 {slot}'}
            self.pose_file.parent.mkdir(parents=True,exist_ok=True)
            # 값 준비/갱신: self → temporary. 다음 사용: temporary.write_text(json.dumps({'schema_version': 1, 'demo': self.demo, 'poses': self.poses}, ensure_ascii=False, indent=2) + '\n') 에 전달됩니다.
            temporary=self.pose_file.with_suffix('.tmp')
            # 계산 순서: json.dumps({'schema_version': 1, 'demo': self.demo, 'poses': self.poses}, ensure_ascii=False, indent=2) 와 '\n' → 더합니다.
            temporary.write_text(json.dumps({'schema_version':1,'demo':self.demo,'poses':self.poses},ensure_ascii=False,indent=2)+'\n')
            temporary.replace(self.pose_file);self._event('save_pose',slot=slot,real=real.tolist());self.error=None
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: move ===
    # 입력: self, slot (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/box_task.py, src/soarm/control/vision_expert.py, src/soarm/pick_place.py, src/soarm/sim_to_real/adapted_teacher.py, src/soarm/sim_to_real/review_workspace.py, tests/test_motion_guards.py, tests/test_web_controller.py
    def move(self,slot):
        # 값 준비/갱신: self, slot → slot. 다음 사용: if slot not in self.poses: 에 전달됩니다.
        slot=self._slot(slot)
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            # --- 조건 분기: self.busy를 만족할 때 아래 블록을 실행합니다. ---
            if self.busy:raise ValueError('다른 이동이 진행 중입니다.')
            # --- 조건 분기: slot not in self.poses를 만족할 때 아래 블록을 실행합니다. ---
            if slot not in self.poses:raise ValueError('먼저 해당 자세를 저장하세요.')
            # 값 준비/갱신: copy, self, slot → saved. 다음 사용: if saved['signature'] != self.signature: 에 전달됩니다.
            saved=copy.deepcopy(self.poses[slot])
            # --- 조건 분기: saved['signature'] != self.signature를 만족할 때 아래 블록을 실행합니다. ---
            if saved['signature']!=self.signature:raise ValueError('매핑/바닥 설정이 바뀌었습니다. 자세를 다시 저장하세요.')
            # 값 준비/갱신: self → (real, torque). 다음 사용: if torque != [1] * 6: 에 전달됩니다.
            real,torque=self._stable()
            # --- 조건 분기: torque != [1] * 6를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: [1] 와 6 → 곱합니다 (배열이면 원소별 곱).
            if torque!=[1]*6:raise ValueError('먼저 토크 ON을 누르세요.')
            # 값 준비/갱신: real, self → initial. 다음 사용: self.motion = threading.Thread(target=self._run_motion, args=(slot, initial, target), daemon=True) 에 전달됩니다.
            initial=self.mapping.inverse(real);target=self.mapping.inverse(saved['real'])
            # --- 조건 분기: not np.allclose(target, saved['sim_rad'], atol=1e-09)를 만족할 때 아래 블록을 실행합니다. ---
            if not np.allclose(target,saved['sim_rad'],atol=1e-9):raise ValueError('저장된 자세의 좌표가 일치하지 않습니다.')
            self.cancel.clear();self.busy=True;self.progress=0.;self.phase=f'자세 {slot} 경로 검사';self.error=None
            # 값 준비/갱신: initial, self, slot, target, threading → self.motion. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.motion=threading.Thread(target=self._run_motion,args=(slot,initial,target),daemon=True);self.motion.start()
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: _run_motion ===
    # 입력: self, slot, initial, target (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def _run_motion(self,slot,initial,target):
        # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
        try:
            # 값 준비/갱신: initial, target → delta. 다음 사용: duration = max(2.0, float(np.max(abs(delta))) * 1.5 / np.deg2rad(0.75)) 에 전달됩니다.
            # 계산 순서: target 와 initial → 뺍니다.
            delta=target-initial
            # 값 준비/갱신: abs, delta, float, max, np → duration. 다음 사용: self._event('move_start', slot=slot, duration_s=duration) 에 전달됩니다.
            # 계산 순서: float(np.max(abs(delta))) 와 1.5 → 곱합니다 (배열이면 원소별 곱).
            # 계산 순서: float(np.max(abs(delta))) * 1.5 와 np.deg2rad(0.75) → 나눕니다.
            duration=max(2.,float(np.max(abs(delta)))*1.5/np.deg2rad(.75))
            # Smooth interpolation follows the same joint-space segment; guard
            # every <=0.005rad interval before enabling any trajectory command.
            # 값 준비/갱신: self → guard. 다음 사용: guard.check(pose, 'web_transition') 에 전달됩니다.
            guard=self.guard_factory();count=max(2,int(np.ceil(np.max(abs(delta))/.005))+1)
            # --- 반복 처리: np.linspace(0, 1, count)에서 항목을 하나씩 받아 fraction에 넣습니다. ---
            for fraction in np.linspace(0,1,count):
                # --- 조건 분기: self.cancel.is_set()를 만족할 때 아래 블록을 실행합니다. ---
                if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                # 값 준비/갱신: delta, fraction, initial → pose. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                # 계산 순서: fraction 와 delta → 곱합니다 (배열이면 원소별 곱).
                # 계산 순서: initial 와 fraction * delta → 더합니다.
                pose=initial+fraction*delta;self.mapping.forward(pose);guard.check(pose,'web_transition')
            # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.io:
                # 값 준비/갱신: self → (real, torque). 다음 사용: if torque != [1] * 6 or np.max(abs(observed - initial)) > np.deg2rad(0.2): 에 전달됩니다.
                real,torque=self._read();observed=self.mapping.inverse(real)
                # --- 조건 분기: torque != [1] * 6 or np.max(abs(observed - initial)) > np.deg2rad(0.2)를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: observed 와 initial → 뺍니다.
                # 계산 순서: [1] 와 6 → 곱합니다 (배열이면 원소별 곱).
                if torque!=[1]*6 or np.max(abs(observed-initial))>np.deg2rad(.2):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise MotionRejected('경로 검사 중 현재 자세/토크가 바뀌었습니다.')
                self._event('move_start',slot=slot,duration_s=duration)
                # 값 준비/갱신: slot → self.phase. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.phase=f'자세 {slot}로 이동 중'
            # 값 준비/갱신: self → command_guard. 다음 사용: command_guard.check(initial, 'web_transition') 에 전달됩니다.
            command_guard=self.guard_factory();actual_guard=self.guard_factory()
            command_guard.check(initial,'web_transition');actual_guard.check(initial,'web_transition')
            # 값 준비/갱신: time → started. 다음 사용: elapsed = tick - started 에 전달됩니다.
            started=time.monotonic();last_tick=started;last_target=initial.copy()
            # --- 반복 조건: True가 참인 동안 실행합니다. ---
            while True:
                # 값 준비/갱신: time → tick. 다음 사용: if tick - last_tick > 0.15: 에 전달됩니다.
                tick=time.monotonic();elapsed=tick-started
                # --- 조건 분기: tick - last_tick > 0.15를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: tick 와 last_tick → 뺍니다.
                if tick-last_tick>.15:raise MotionRejected('제어 주기 지연 150ms 초과')
                # 값 준비/갱신: duration, elapsed, min → t. 다음 사용: self.progress = t 에 전달됩니다.
                # 계산 순서: elapsed 와 duration → 나눕니다.
                t=min(1.,elapsed/duration);blend=t*t*(3-2*t);goal=initial+blend*delta
                # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
                with self.io:
                    # --- 조건 분기: self.cancel.is_set()를 만족할 때 아래 블록을 실행합니다. ---
                    if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                    # 값 준비/갱신: self → (real, torque). 다음 사용: if torque != [1] * 6: 에 전달됩니다.
                    real,torque=self._read();observed=self.mapping.inverse(real)
                    # --- 조건 분기: torque != [1] * 6를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: [1] 와 6 → 곱합니다 (배열이면 원소별 곱).
                    if torque!=[1]*6:raise MotionRejected('이동 중 토크 상태 변경')
                    actual_guard.check(observed,'web_transition')
                    # --- 조건 분기: np.max(abs(observed - last_target)) > np.deg2rad(1.0)를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: observed 와 last_target → 뺍니다.
                    if np.max(abs(observed-last_target))>np.deg2rad(1.):raise MotionRejected('실제 추종 오차 1° 초과')
                    command_guard.check(goal,'web_transition')
                    # --- 조건 분기: time.monotonic() - tick > 0.1를 만족할 때 아래 블록을 실행합니다. ---
                    # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                    if time.monotonic()-tick>.1:raise MotionRejected('명령 계산/피드백 지연 100ms 초과')
                    # --- 조건 분기: self.cancel.is_set()를 만족할 때 아래 블록을 실행합니다. ---
                    if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                    self.transport.send(self.mapping.forward(goal));self.command_count+=1
                    # 값 준비/갱신: t → self.progress. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                    self.progress=t
                # 값 준비/갱신: goal → last_target. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
                last_target=goal;last_tick=tick
                # --- 조건 분기: t >= 1를 만족할 때 아래 블록을 실행합니다. ---
                if t>=1:break
                # 계산 순서: time.monotonic() 와 tick → 뺍니다.
                # 계산 순서: 1 와 30 → 나눕니다.
                # 계산 순서: 1 / 30 와 time.monotonic() - tick → 뺍니다.
                self.cancel.wait(max(0,1/30-(time.monotonic()-tick)))
            # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.io:
                # 값 준비/갱신: self → (real, _). 다음 사용: self._event('move_complete', slot=slot, real=real.tolist()) 에 전달됩니다.
                real,_=self._read();final=self.mapping.inverse(real);actual_guard.check(final,'web_transition')
                # --- 조건 분기: np.max(abs(final - target)) > np.deg2rad(1.0)를 만족할 때 아래 블록을 실행합니다. ---
                # 계산 순서: final 와 target → 뺍니다.
                if np.max(abs(final-target))>np.deg2rad(1.):raise MotionRejected('최종 자세 오차 1° 초과')
                # 값 준비/갱신: slot → self.phase. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.phase=f'자세 {slot} 이동 완료';self._event('move_complete',slot=slot,real=real.tolist())
        except BaseException as exc:
            # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.io:
                # 값 준비/갱신: exc, str → self.error. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
                self.error=str(exc);self.phase='이동 중지';self._event('move_stopped',slot=slot,error=str(exc))
        finally:
            # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.io:self.busy=False

    # === 처리 단위: stop ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_server.py, tests/test_web_controller.py
    def stop(self):
        self.cancel.set()
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            self._connected()
            # Hold the latest measured pose where possible. Never auto torque-off.
            # 값 준비/갱신: self → (real, torque). 다음 사용: if torque == [1] * 6: 에 전달됩니다.
            real,torque=self._read()
            # --- 조건 분기: torque == [1] * 6를 만족할 때 아래 블록을 실행합니다. ---
            # 계산 순서: [1] 와 6 → 곱합니다 (배열이면 원소별 곱).
            if torque==[1]*6:self.transport.send(real);self.command_count+=1
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.phase. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.phase='이동 중지 · 토크 상태 유지';self._event('stop')
        # --- 결과 반환: self.status()를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return self.status()

    # === 처리 단위: close ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/live_monitor.py, src/soarm/control/monitor_server.py, src/soarm/control/validate_vision.py, src/soarm/control/web_controller.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/prepare_detection.py, src/soarm/vision.py, tests/test_live_monitor.py, tests/test_web_controller.py
    def close(self):
        self.cancel.set();self.shutdown.set()
        # --- 조건 분기: self.motion를 만족할 때 아래 블록을 실행합니다. ---
        if self.motion:self.motion.join(timeout=2)
        # --- 조건 분기: self.poller and self.poller is not threading.current_thread()를 만족할 때 아래 블록을 실행합니다. ---
        if self.poller and self.poller is not threading.current_thread():self.poller.join(timeout=2)
        # --- 자원 범위: self.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.io:
            # --- 조건 분기: self.transport를 만족할 때 아래 블록을 실행합니다. ---
            if self.transport:self.transport.close();self.transport=None
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → self.phase. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
            self.phase='연결 종료';self._event('disconnect',torque_retained=self.torque_state)

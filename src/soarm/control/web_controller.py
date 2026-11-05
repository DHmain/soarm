"""Local USB follower control and persistent three-pose storage.

Serial I/O is serialized; HTTP status reads use cached observations. No device
is opened at import or startup. Only explicit connect/torque/move actions do so.
"""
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

KEYS=[n+'.pos' for n in JOINT_NAMES]


class USBFollower:
    """Real LeRobot bus: deliberately bypass configure/automatic calibration."""
    def __init__(self):self.robot=None

    def connect(self):
        from serial.tools import list_ports
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
        ports={p.serial_number:p.device for p in list_ports.comports() if p.serial_number}
        port=ports.get('5B14111556')
        if not port:raise ValueError('Follower USB가 없습니다. 전원과 USB 연결을 확인하세요.')
        self.robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower_arm',use_degrees=True,
            cameras={},disable_torque_on_disconnect=False,max_relative_target=None))
        try:
            self.robot.bus.connect()
            if not self.robot.is_calibrated:raise ValueError('모터와 저장된 보정값이 다릅니다.')
            from dataclasses import asdict
            digest=calibration_digest({n:asdict(c) for n,c in self.robot.bus.read_calibration().items()})
            return {'port':port,'motor_readback_sha256':digest}
        except BaseException:
            self.close();raise

    def read(self):
        start=time.monotonic()
        obs=self.robot.get_observation()
        torque=self.robot.bus.sync_read('Torque_Enable',normalize=False)
        if time.monotonic()-start>.1:raise MotionRejected('USB 피드백 지연이 100ms를 넘었습니다.')
        return np.array([obs[k] for k in KEYS],float),[int(torque[n]) for n in JOINT_NAMES]

    def position_mode(self):
        return not any(self.robot.bus.sync_read('Operating_Mode',normalize=False).values())

    def send(self,real):self.robot.send_action(dict(zip(KEYS,np.asarray(real,float).tolist())))
    def torque(self,enabled):
        if enabled:self.robot.bus.enable_torque()
        else:self.robot.bus.disable_torque()
    def close(self):
        if self.robot and self.robot.bus.is_connected:self.robot.bus.disconnect(disable_torque=False)


class DemoFollower:
    def __init__(self,mapping):
        self.real=mapping.forward(np.array([0.,0.,0.,.2,0.,0.]));self.enabled=False
    def connect(self):return {'port':'DEMO · 실제 모터 미연결','motor_readback_sha256':None}
    def read(self):return self.real.copy(),[int(self.enabled)]*6
    def position_mode(self):return True
    def send(self,real):self.real=np.array(real,float)
    def torque(self,enabled):self.enabled=enabled
    def close(self):pass


class PoseController:
    def __init__(self,pose_file,mapping_path,floor_path,candidate_path,*,demo=False,
                 transport_factory=None,guard_factory=None):
        self.pose_file=Path(pose_file);self.mapping_path=Path(mapping_path)
        self.calibration=Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json'
        self.mapping=JointMapping(json.loads(self.mapping_path.read_text()))
        if self.mapping.data.get('control_scope')!='saved_pose_controller_v1':
            raise ValueError('자세 조종기 전용 매핑 설정이 필요합니다.')
        self.floor=FloorClearance(json.loads(Path(floor_path).read_text()))
        self.floor.check_candidate(candidate_path)
        self.signature=hashlib.sha256((self.mapping_path.read_bytes()+Path(floor_path).read_bytes()).strip()).hexdigest()
        self.demo=demo;self.transport_factory=transport_factory or (lambda:DemoFollower(self.mapping) if demo else USBFollower())
        self.guard_factory=guard_factory or self._new_guard
        self.io=threading.RLock();self.cancel=threading.Event();self.shutdown=threading.Event()
        self.transport=None;self.motion=None;self.busy=False;self.phase='대기';self.error=None
        self.progress=0.;self.real=None;self.torque_state=None;self.last_read=None;self.port=None
        self.history=[];self.events=[];self.poses={};self.poller=None;self.command_count=0
        self.audit=ROOT/'artifacts/control'/f'web_controller_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
        if self.pose_file.exists():
            doc=json.loads(self.pose_file.read_text())
            if doc.get('schema_version')!=1 or doc.get('demo')!=demo:raise ValueError('자세 파일 형식/실기 모드가 다릅니다.')
            self.poses=doc.get('poses',{})

    def _new_guard(self):
        guard=diagnostic_guard(.01,True,[.1,.1]);guard.floor_clearance=self.floor;return guard

    def _event(self,action,**values):
        row={'at':datetime.now().isoformat(),'action':action,'demo':self.demo,**values}
        self.events.append(row);self.events=self.events[-15:]
        self.audit.parent.mkdir(parents=True,exist_ok=True)
        with self.audit.open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')

    def _connected(self):
        if self.transport is None:raise ValueError('먼저 USB 연결을 누르세요.')

    def _read(self):
        self._connected();real,torque=self.transport.read()
        if np.asarray(real).shape!=(6,) or not np.isfinite(real).all():raise MotionRejected('유효하지 않은 관절 피드백')
        self.real=np.asarray(real,float);self.torque_state=list(torque);self.last_read=time.monotonic()
        self.history.append(self.real.copy());self.history=self.history[-10:]
        return self.real.copy(),self.torque_state.copy()

    def connect(self):
        with self.io:
            if self.transport:return self.status()
            if self.motion and self.motion.is_alive():raise ValueError('이전 이동이 종료될 때까지 기다리세요.')
            if not self.demo:self.mapping.require_verified(self.calibration,'my_follower_arm')
            transport=self.transport_factory()
            try:
                identity=transport.connect()
                if not self.demo and identity['motor_readback_sha256']!=self.mapping.data['motor_readback_sha256']:
                    raise ValueError('모터 보정값이 매핑 생성 당시와 다릅니다.')
                self.transport=transport;self.port=identity['port'];self._read()
            except BaseException:
                transport.close();self.transport=None;raise
            self.shutdown.clear();self.error=None;self.phase='연결됨'
            self._event('connect',port=self.port,torque=self.torque_state)
            self.poller=threading.Thread(target=self._poll,daemon=True);self.poller.start()
        return self.status()

    def _poll(self):
        while not self.shutdown.wait(.2):
            with self.io:
                if not self.transport:return
                if self.busy:continue
                try:self._read()
                except Exception as exc:
                    self.error=f'USB 피드백 실패: {exc}';self.phase='연결 오류';self.cancel.set()

    def status(self):
        with self.io:
            age=None if self.last_read is None else time.monotonic()-self.last_read
            return {'demo':self.demo,'connected':self.transport is not None,'port':self.port,
                'feedback_fresh':age is not None and age<.6,'feedback_age_s':age,
                'real':None if self.real is None else self.real.tolist(),'joint_names':JOINT_NAMES,
                'torque':self.torque_state,'busy':self.busy,'phase':self.phase,'error':self.error,
                'progress':self.progress,'poses':copy.deepcopy(self.poses),'events':self.events[-8:],
                'range_min':self.mapping.real_min.tolist(),'range_max':self.mapping.real_max.tolist(),
                'signature':self.signature,'commands_sent':self.command_count,
                'floor_padding_mm':self.floor.padding*1000}

    def _stable(self):
        real,torque=self._read()
        if len(self.history)<5:raise ValueError('연결 후 1초 이상 정지하고 다시 시도하세요.')
        if np.max(np.ptp(self.history[-5:],axis=0))>.5:raise MotionRejected('팔이 움직이고 있습니다. 정지 후 다시 시도하세요.')
        return real,torque

    def set_torque(self,enabled):
        if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
        if not enabled:self.cancel.set()
        with self.io:
            self._connected()
            if enabled:
                if self.busy:raise ValueError('이동 중 토크 ON을 다시 실행할 수 없습니다.')
                real,_=self._stable();pose=self.mapping.inverse(real);self.guard_factory().check(pose,'web_hold')
                if not self.transport.position_mode():raise MotionRejected('모터가 위치 제어 모드가 아닙니다.')
                self.transport.send(real);self.command_count+=1
            self.transport.torque(enabled)
            _,torque=self._read()
            if any(v!=int(enabled) for v in torque):raise MotionRejected('토크 상태 읽기값이 요청과 다릅니다.')
            self._event('torque',enabled=enabled);self.error=None
            if not self.busy:self.phase='토크 ON · 현재 자세 유지' if enabled else '토크 OFF · 수동 조정 가능'
        return self.status()

    @staticmethod
    def _slot(slot):
        if str(slot) not in {'1','2','3'}:raise ValueError('자세 번호는 1~3입니다.')
        return str(slot)

    def save(self,slot):
        slot=self._slot(slot)
        with self.io:
            if self.busy:raise ValueError('이동 중에는 자세를 저장할 수 없습니다.')
            real,_=self._stable();pose=self.mapping.inverse(real)
            self.guard_factory().check(pose,'web_save')
            self.poses[slot]={'real':real.tolist(),'sim_rad':pose.tolist(),'signature':self.signature,
                'saved_at':datetime.now().isoformat(),'label':f'자세 {slot}'}
            self.pose_file.parent.mkdir(parents=True,exist_ok=True)
            temporary=self.pose_file.with_suffix('.tmp')
            temporary.write_text(json.dumps({'schema_version':1,'demo':self.demo,'poses':self.poses},ensure_ascii=False,indent=2)+'\n')
            temporary.replace(self.pose_file);self._event('save_pose',slot=slot,real=real.tolist());self.error=None
        return self.status()

    def move(self,slot):
        slot=self._slot(slot)
        with self.io:
            if self.busy:raise ValueError('다른 이동이 진행 중입니다.')
            if slot not in self.poses:raise ValueError('먼저 해당 자세를 저장하세요.')
            saved=copy.deepcopy(self.poses[slot])
            if saved['signature']!=self.signature:raise ValueError('매핑/바닥 설정이 바뀌었습니다. 자세를 다시 저장하세요.')
            real,torque=self._stable()
            if torque!=[1]*6:raise ValueError('먼저 토크 ON을 누르세요.')
            initial=self.mapping.inverse(real);target=self.mapping.inverse(saved['real'])
            if not np.allclose(target,saved['sim_rad'],atol=1e-9):raise ValueError('저장된 자세의 좌표가 일치하지 않습니다.')
            self.cancel.clear();self.busy=True;self.progress=0.;self.phase=f'자세 {slot} 경로 검사';self.error=None
            self.motion=threading.Thread(target=self._run_motion,args=(slot,initial,target),daemon=True);self.motion.start()
        return self.status()

    def _run_motion(self,slot,initial,target):
        try:
            delta=target-initial
            duration=max(2.,float(np.max(abs(delta)))*1.5/np.deg2rad(.75))
            # Smooth interpolation follows the same joint-space segment; guard
            # every <=0.005rad interval before enabling any trajectory command.
            guard=self.guard_factory();count=max(2,int(np.ceil(np.max(abs(delta))/.005))+1)
            for fraction in np.linspace(0,1,count):
                if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                pose=initial+fraction*delta;self.mapping.forward(pose);guard.check(pose,'web_transition')
            with self.io:
                real,torque=self._read();observed=self.mapping.inverse(real)
                if torque!=[1]*6 or np.max(abs(observed-initial))>np.deg2rad(.2):
                    raise MotionRejected('경로 검사 중 현재 자세/토크가 바뀌었습니다.')
                self._event('move_start',slot=slot,duration_s=duration)
                self.phase=f'자세 {slot}로 이동 중'
            command_guard=self.guard_factory();actual_guard=self.guard_factory()
            command_guard.check(initial,'web_transition');actual_guard.check(initial,'web_transition')
            started=time.monotonic();last_tick=started;last_target=initial.copy()
            while True:
                tick=time.monotonic();elapsed=tick-started
                if tick-last_tick>.15:raise MotionRejected('제어 주기 지연 150ms 초과')
                t=min(1.,elapsed/duration);blend=t*t*(3-2*t);goal=initial+blend*delta
                with self.io:
                    if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                    real,torque=self._read();observed=self.mapping.inverse(real)
                    if torque!=[1]*6:raise MotionRejected('이동 중 토크 상태 변경')
                    actual_guard.check(observed,'web_transition')
                    if np.max(abs(observed-last_target))>np.deg2rad(1.):raise MotionRejected('실제 추종 오차 1° 초과')
                    command_guard.check(goal,'web_transition')
                    if time.monotonic()-tick>.1:raise MotionRejected('명령 계산/피드백 지연 100ms 초과')
                    if self.cancel.is_set():raise InterruptedError('이동 취소됨')
                    self.transport.send(self.mapping.forward(goal));self.command_count+=1
                    self.progress=t
                last_target=goal;last_tick=tick
                if t>=1:break
                self.cancel.wait(max(0,1/30-(time.monotonic()-tick)))
            with self.io:
                real,_=self._read();final=self.mapping.inverse(real);actual_guard.check(final,'web_transition')
                if np.max(abs(final-target))>np.deg2rad(1.):raise MotionRejected('최종 자세 오차 1° 초과')
                self.phase=f'자세 {slot} 이동 완료';self._event('move_complete',slot=slot,real=real.tolist())
        except BaseException as exc:
            with self.io:
                self.error=str(exc);self.phase='이동 중지';self._event('move_stopped',slot=slot,error=str(exc))
        finally:
            with self.io:self.busy=False

    def stop(self):
        self.cancel.set()
        with self.io:
            self._connected()
            # Hold the latest measured pose where possible. Never auto torque-off.
            real,torque=self._read()
            if torque==[1]*6:self.transport.send(real);self.command_count+=1
            self.phase='이동 중지 · 토크 상태 유지';self._event('stop')
        return self.status()

    def close(self):
        self.cancel.set();self.shutdown.set()
        if self.motion:self.motion.join(timeout=2)
        if self.poller and self.poller is not threading.current_thread():self.poller.join(timeout=2)
        with self.io:
            if self.transport:self.transport.close();self.transport=None
            self.phase='연결 종료';self._event('disconnect',torque_retained=self.torque_state)

"""Single-worker LLM command session; rendering stays on its owning thread."""
from copy import deepcopy
import datetime as dt
from io import BytesIO
import json
from pathlib import Path
import queue
import threading
import time

from .command import ROOT, interpret, validate_plan


class SimulationStopped(RuntimeError):
    pass


class SimulationView:
    """Own MuJoCo and OpenGL exclusively on the session worker thread."""
    def __init__(self, publish, stop_event, phase):
        self.publish, self.stop_event, self.phase = publish, stop_event, phase
        self.task = self.cameras = None
        self.last_frame = 0.0

    def reset(self, mode='cube_box'):
        self.close()
        from soarm.control.vision_expert import VisionExpert
        from soarm.vision import Cameras
        self.task = VisionExpert(task_mode=mode)
        self.cameras = Cameras(self.task)
        self.capture(force=True)

    def capture(self, force=False):
        if not force and time.monotonic() - self.last_frame < .15:
            return
        from PIL import Image
        frames = {}
        for name in ('front', 'wrist'):
            buffer = BytesIO()
            Image.fromarray(self.cameras.rgb(name)).save(buffer, 'JPEG', quality=85)
            frames[name] = buffer.getvalue()
        self.publish(frames, float(self.task.data.time))
        self.last_frame = time.monotonic()

    def run(self, plan, weights):
        validate_plan(plan)
        from soarm.training.common import require_cuda
        require_cuda()
        from soarm.perception.observer import VisionObserver
        self.reset('cube_box' if plan['action'] == 'pick_place' else 'cube_grasp')
        self.task.observer = VisionObserver(self.cameras, weights)
        original = self.task.after_step

        def after_step(task, phase):
            self.check_stop()
            original(task, phase)

        def on_control(task, targets, phase):
            self.check_stop()
            self.phase(phase)
            self.capture()

        self.task.after_step = after_step
        self.task.on_control = on_control
        try:
            self.check_stop()
            return self.task.run_vision()
        finally:
            self.task.on_control = None
            self.task.after_step = original
            self.capture(force=True)

    def check_stop(self):
        if self.stop_event.is_set():
            raise SimulationStopped('사용자가 시뮬레이션 작업을 중지했습니다.')

    def close(self):
        if self.cameras is not None:
            self.cameras.close()
        self.cameras = self.task = None


class CommandSession:
    def __init__(self, model='qwen2.5:7b', endpoint='http://127.0.0.1:11434',
                 weights=None, root=None, interpreter=interpret, view_factory=SimulationView):
        self.model, self.endpoint, self.weights = model, endpoint, weights
        self.root = Path(root) if root is not None else ROOT / 'artifacts/language/web'
        self.interpreter, self.view_factory = interpreter, view_factory
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.closing = threading.Event()
        self.jobs = queue.Queue()
        self.frames = {}
        self.frame_at = None
        self.frame_version = 0
        self.state = {'busy': False, 'status': 'idle', 'phase': '대기', 'messages': [],
                      'model': model, 'llm_status': 'unverified', 'preview_status': 'starting',
                      'preview_error': None, 'sim_time': 0, 'report': None,
                      'backend': 'guarded_vision_expert_simulation', 'hardware_control': False}
        self.worker = threading.Thread(target=self._work, name='soarm-command-worker', daemon=True)
        self.worker.start()

    def status(self):
        with self.lock:
            state = deepcopy(self.state)
            state.update(frame_version=self.frame_version, frame_at=self.frame_at)
            return state

    def _update(self, **values):
        with self.lock:
            self.state.update(values)

    def _message(self, role, text):
        with self.lock:
            self.state['messages'].append({'id': str(time.time_ns()), 'role': role, 'text': text})
            self.state['messages'] = self.state['messages'][-100:]

    def _publish(self, frames, sim_time):
        with self.lock:
            self.frames = frames
            self.frame_at = dt.datetime.now().isoformat(timespec='seconds')
            self.frame_version += 1
            self.state.update(sim_time=sim_time, preview_status='ready', preview_error=None)

    def frame(self, name):
        with self.lock:
            return self.frames.get(name)

    def submit(self, command, plan_only=False):
        if not isinstance(command, str) or not command.strip() or len(command) > 2000:
            raise ValueError('명령을 1~2000자로 입력하세요.')
        if type(plan_only) is not bool:
            raise ValueError('plan_only must be boolean')
        with self.lock:
            if self.closing.is_set() or self.state['busy']:
                raise ValueError('진행 중인 작업이 있습니다. 완료 또는 중지 후 다시 입력하세요.')
            self.cancel.clear()
            self.state.update(busy=True, status='interpreting', phase='LLM 명령 해석', report=None)
            self._message('user', command.strip())
            self.jobs.put((command.strip(), plan_only))
        return self.status()

    def stop(self):
        with self.lock:
            if self.state['busy']:
                self.cancel.set()
                self.state.update(status='stopping', phase='중지 요청됨')
        return self.status()

    def close(self):
        self.closing.set()
        self.cancel.set()
        self.jobs.put(None)
        self.worker.join(timeout=3)

    def _work(self):
        view = self.view_factory(self._publish, self.cancel, self._phase)
        try:
            try:
                view.reset()
            except Exception as error:
                self._update(preview_status='unavailable', preview_error=str(error))
            while not self.closing.is_set():
                job = self.jobs.get()
                if job is None or self.closing.is_set():
                    break
                self._run_job(view, *job)
        finally:
            view.close()

    def _phase(self, phase):
        self._update(phase=phase)

    def _run_job(self, view, command, plan_only):
        output = self.root / dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        report = {'command': command, 'model': self.model, 'plan_only': plan_only,
                  'backend': self.state['backend'], 'hardware_commands_sent': 0}
        status = 'failed'
        try:
            output.mkdir(parents=True, exist_ok=False)
            plan = validate_plan(self.interpreter(command, self.model, self.endpoint))
            self._update(llm_status='connected')
            view.check_stop()
            report['plan'] = plan
            action = '빨간 큐브를 바구니로 이동' if plan['action'] == 'pick_place' else '빨간 큐브 파지·상승'
            self._message('assistant', f'명령 해석: {action}\n{plan["reason"]}')
            if plan_only:
                status = 'planned_only'
                self._message('assistant', '해석을 마쳤습니다. 해석만 모드이므로 동작은 실행하지 않았습니다.')
            else:
                self._update(status='running', phase='시뮬레이션 준비')
                weights = self.weights
                if weights is None:
                    pointer = ROOT / 'artifacts/training/latest_yolo.json'
                    weights = ROOT / json.loads(pointer.read_text())['checkpoint']
                report['result'] = view.run(plan, weights)
                view.check_stop()
                if report['result'].get('success'):
                    status = 'succeeded'
                    self._message('assistant', '시뮬레이션 작업 성공: 제어기의 성공 평가를 통과했습니다.')
                else:
                    self._message('assistant', '작업이 성공 기준을 통과하지 못했습니다. 실행 보고서를 확인하세요.')
        except SimulationStopped as error:
            status = 'stopped'
            report['error'] = str(error)
            self._message('assistant', str(error))
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
            if 'plan' not in report:
                self._update(llm_status='error')
            self._message('assistant', '실행하지 못했습니다. ' + report['error'])
        finally:
            report['status'] = status
            try:
                (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
                saved = str(output / 'report.json')
            except OSError as error:
                saved = None
                self._message('assistant', f'보고서 저장 실패: {error}')
            self._update(busy=False, status=status, phase={'succeeded': '작업 완료', 'planned_only': '해석 완료',
                         'stopped': '중지됨'}.get(status, '작업 실패'), report=saved)

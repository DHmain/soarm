"""Worker and HTTP contracts; fake perception/physics are never live evidence."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from soarm.language.dashboard import CommandSession, SimulationStopped
from soarm.language.web_server import handler_for

PLAN = dict(action='pick_place', object='red_cube', destination='basket', reason='test interpretation')


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Worker timed out')
        time.sleep(.005)


class FakeView:
    def __init__(self, publish, stop, phase):
        self.publish, self.stop, self.phase = publish, stop, phase
        self.calls = 0
        self.closed = False

    def reset(self):
        self.publish({'front': b'fake-jpeg', 'wrist': b'fake-wrist'}, 0.)

    def check_stop(self):
        if self.stop.is_set():
            raise SimulationStopped('stopped')

    def run(self, plan, weights):
        self.check_stop()
        self.calls += 1
        self.phase('transfer')
        self.publish({'front': b'next-jpeg', 'wrist': b'next-wrist'}, 2.)
        return {'success': True, 'test_fixture_only': True}

    def close(self):
        self.closed = True


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.views = []
        self.sessions = []

    def session(self, interpreter=lambda *args: PLAN, factory=None):
        def create(*args):
            view = (factory or FakeView)(*args)
            self.views.append(view)
            return view
        session = CommandSession(root=self.tmp.name, weights=Path('fake.pt'),
                                 interpreter=interpreter, view_factory=create)
        self.sessions.append(session)
        wait_until(lambda: session.status()['preview_status'] == 'ready')
        return session

    def tearDown(self):
        for session in self.sessions:
            session.close()
        self.tmp.cleanup()

    def finish(self, session):
        wait_until(lambda: not session.status()['busy'])
        return session.status()

    def test_command_to_dispatch_report_and_frames(self):
        session = self.session()
        session.submit('빨간 큐브를 바구니에 옮겨')
        result = self.finish(session)
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(session.frame('front'), b'next-jpeg')
        report = json.loads(Path(result['report']).read_text())
        self.assertEqual(report['plan'], PLAN)
        self.assertTrue(report['result']['test_fixture_only'])
        self.assertEqual(report['hardware_commands_sent'], 0)

    def test_plan_only_never_runs_physics(self):
        session = self.session()
        session.submit('빨간 큐브를 바구니에 옮겨', plan_only=True)
        self.assertEqual(self.finish(session)['status'], 'planned_only')
        self.assertEqual(self.views[0].calls, 0)

    def test_busy_and_stop_during_llm_prevent_dispatch(self):
        entered, release = threading.Event(), threading.Event()
        def interpreter(*args):
            entered.set()
            release.wait(2)
            return PLAN
        session = self.session(interpreter)
        session.submit('first')
        self.assertTrue(entered.wait(1))
        with self.assertRaises(ValueError):
            session.submit('second')
        session.stop()
        release.set()
        self.assertEqual(self.finish(session)['status'], 'stopped')
        self.assertEqual(self.views[0].calls, 0)

    def test_stop_running_and_no_false_success(self):
        entered = threading.Event()
        class BlockingView(FakeView):
            def run(self, plan, weights):
                entered.set()
                self.stop.wait(2)
                self.check_stop()
        session = self.session(factory=BlockingView)
        session.submit('move')
        self.assertTrue(entered.wait(1))
        session.stop()
        self.assertEqual(self.finish(session)['status'], 'stopped')

    def test_llm_failure_and_bad_plan_never_run(self):
        for interpreter in [lambda *args: dict(PLAN, object='green_cube'),
                            lambda *args: (_ for _ in ()).throw(ConnectionError('offline'))]:
            session = self.session(interpreter)
            session.submit('move')
            self.assertEqual(self.finish(session)['status'], 'failed')
            self.assertEqual(self.views[-1].calls, 0)

    def test_failed_evaluation_is_not_success(self):
        class FailedView(FakeView):
            def run(self, plan, weights):
                return {'success': False}
        session = self.session(factory=FailedView)
        session.submit('move')
        self.assertEqual(self.finish(session)['status'], 'failed')

    def test_input_validation(self):
        session = self.session()
        for command, mode in [('', False), ('x'*2001, False), (None, False), ('x', 'false')]:
            with self.assertRaises(ValueError):
                session.submit(command, mode)


class DashboardHTTPTests(unittest.TestCase):
    setUp = DashboardTests.setUp
    tearDown = DashboardTests.tearDown
    session = DashboardTests.session
    finish = DashboardTests.finish
    def test_http_routes_and_guards(self):
        session = self.session()
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(session))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        def request(path, body=None, extra=None):
            headers = {'Content-Type':'application/json', 'X-Arm-Control':'local', **(extra or {})}
            return urlopen(Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers), timeout=3)
        try:
            with request('/') as response:
                html = response.read().decode()
                self.assertIn('실제 카메라', html)
                self.assertIn('command-form', html)
                self.assertIn('frame-ancestors', response.headers['Content-Security-Policy'])
            with request('/api/frames/front.jpg?v=1') as response:
                self.assertEqual(response.read(), b'fake-jpeg')
            for path, body, extra, expected in [
                ('/api/command', {'command':'move'}, {'Origin':'https://evil.test'}, 403),
                ('/api/command', {'command':'move'}, {'X-Arm-Control':''}, 403),
                ('/api/command', {'command':'move','endpoint':'http://evil.test'}, {}, 409),
                ('/api/command', [], {}, 409),
                ('/api/connect', {}, {}, 404),
                ('/../context/state.json', None, {}, 404),
                ('/api/status', None, {'Host':'evil.test'}, 403),
            ]:
                with self.subTest(path=path, extra=extra), self.assertRaises(HTTPError) as error:
                    request(path, body, extra)
                self.assertEqual(error.exception.code, expected)
            with request('/api/command', {'command':'move','plan_only':True}) as response:
                self.assertEqual(response.status, 202)
            self.assertEqual(self.finish(session)['status'], 'planned_only')
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == '__main__':
    unittest.main()

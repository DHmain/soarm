import json
import time
import unittest
from unittest.mock import patch

import numpy as np

from soarm.control.live_monitor import LiveMonitor


class FakeFollower:
    def __init__(self):
        self.closed = False
    def connect(self):
        return {'port': 'TEST'}
    def read(self):
        return np.arange(6, dtype=float), [0]*6
    def send(self, *args):
        raise AssertionError('No position writes allowed')
    def torque(self, *args):
        raise AssertionError('No torque writes allowed')
    def close(self):
        self.closed = True


class FakeCamera:
    def __init__(self):
        self.released = False
    def isOpened(self):
        return True
    def set(self, *args):
        return True
    def read(self):
        time.sleep(.01)
        return True, np.zeros((48, 64, 3), dtype=np.uint8)
    def release(self):
        self.released = True


class LiveMonitorTests(unittest.TestCase):
    def wait_until(self, condition):
        deadline = time.monotonic()+2
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(.01)
        self.fail('Sampling did not complete')

    def test_read_only_samples_cursor_and_camera_close(self):
        follower, camera = FakeFollower(), FakeCamera()
        m = LiveMonitor(transport_factory=lambda: follower, camera_factory=lambda path: camera)
        self.assertFalse(m.status()['running'])
        self.assertIsNone(m.frame())
        try:
            m.start()
            self.wait_until(lambda: len(m.status()['samples']) >= 2 and m.frame() is not None)
            state = m.status()
            self.assertEqual(state['motor_commands_sent'], 0)
            self.assertEqual(state['last']['real'], list(range(6)))
            self.assertTrue(m.frame().startswith(b'\xff\xd8'))
            cursor = state['last']['seq']
            self.assertTrue(all(row['seq'] > cursor for row in m.status(cursor)['samples']))
            thread = m.thread
            m.start()
            self.assertIs(m.thread, thread)
        finally:
            m.close()
        self.assertTrue(follower.closed)
        self.assertTrue(camera.released)
        self.assertFalse(m.status()['running'])

    def test_camera_survives_follower_connect_failure(self):
        class MissingFollower(FakeFollower):
            def connect(self):
                raise ValueError('no USB')
        m = LiveMonitor(transport_factory=MissingFollower, camera_factory=lambda path: FakeCamera())
        try:
            m.start()
            self.wait_until(lambda: m.frame() is not None)
            self.assertIn('no USB', m.status()['error'])
            self.assertFalse(m.status()['connected'])
        finally:
            m.close()

    def test_stale_frame_not_returned(self):
        m = LiveMonitor()
        m.jpeg = b'old'
        m.frame_at = time.time()-3
        self.assertIsNone(m.frame())

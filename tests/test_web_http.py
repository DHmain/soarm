"""Loopback HTTP integration tests with a fake USB transport."""
import json
from http.server import ThreadingHTTPServer
import threading
import unittest
import urllib.request
import urllib.error
import test_web_controller
from soarm.control.web_server import handler_for


class WebHTTPTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_web_controller.WebControllerTests();self.fixture.setUp()
        self.controller=self.fixture.c
        self.server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(self.controller))
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(2);self.fixture.tearDown()

    def request(self,path,body=None,headers=None):
        if body is None:return urllib.request.urlopen(self.base+path)
        request=urllib.request.Request(self.base+path,json.dumps(body).encode(),
            headers={'Content-Type':'application/json','X-Arm-Control':'local',**(headers or {})},method='POST')
        return urllib.request.urlopen(request)

    def test_page_and_real_control_routes(self):
        with self.request('/') as r:
            html=r.read().decode();self.assertIn('토크 ON',html);self.assertIn('자세 3',html)
        with self.request('/api/connect',{}) as r:self.assertTrue(json.load(r)['connected'])
        with self.controller.io:
            for _ in range(5):self.controller._read()
        for slot in [1,2,3]:
            with self.request(f'/api/poses/{slot}/save',{}) as r:self.assertIn(str(slot),json.load(r)['poses'])
        with self.request('/api/torque',{'enabled':True}) as r:self.assertEqual(json.load(r)['torque'],[1]*6)
        with self.request('/api/poses/2/move',{}) as r:self.assertTrue(json.load(r)['busy'])
        self.controller.motion.join(5)
        self.assertEqual(self.controller.phase,'자세 2 이동 완료')
        with self.request('/api/stop',{}) as r:self.assertTrue(json.load(r)['torque']==[1]*6)
        with self.request('/api/torque',{'enabled':False}) as r:self.assertEqual(json.load(r)['torque'],[0]*6)

    def test_cross_origin_missing_header_and_path_traversal_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request('/api/connect',{},headers={'Origin':'http://evil.invalid'})
        self.assertEqual(error.exception.code,403)
        request=urllib.request.Request(self.base+'/api/connect',b'{}',headers={'Content-Type':'application/json'},method='POST')
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,403)
        with self.assertRaises(urllib.error.HTTPError) as error:self.request('/../context/state.json')
        self.assertEqual(error.exception.code,404)
        self.assertEqual(self.fixture.transport.calls,[])


if __name__=='__main__':unittest.main()

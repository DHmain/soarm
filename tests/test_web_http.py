# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Loopback HTTP integration tests with a fake USB transport."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import json
from http.server import ThreadingHTTPServer
import threading
import unittest
import urllib.request
import urllib.error
import test_web_controller
from soarm.control.web_server import handler_for


# === 자료형/동작 묶음: WebHTTPTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class WebHTTPTests(unittest.TestCase):
    # === 처리 단위: setUp ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def setUp(self):
        # 값 준비/갱신: test_web_controller → self.fixture. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.fixture=test_web_controller.WebControllerTests();self.fixture.setUp()
        # 값 준비/갱신: self → self.controller. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.controller=self.fixture.c
        # 값 준비/갱신: ThreadingHTTPServer, handler_for, self → self.server. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(self.controller))
        # 값 준비/갱신: self, threading → self.thread. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        # 값 준비/갱신: self → self.base. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
        self.base=f'http://127.0.0.1:{self.server.server_port}'

    # === 처리 단위: tearDown ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(2);self.fixture.tearDown()

    # === 처리 단위: request ===
    # 입력: self, path, body, headers (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_web_http.py
    def request(self,path,body=None,headers=None):
        # --- 조건 분기: body is None를 만족할 때 아래 블록을 실행합니다. ---
        if body is None:return urllib.request.urlopen(self.base+path)
        # 값 준비/갱신: body, headers, json, path, self, urllib → request. 다음 사용: return urllib.request.urlopen(request) 에 전달됩니다.
        # 계산 순서: self.base 와 path → 더합니다.
        request=urllib.request.Request(self.base+path,json.dumps(body).encode(),
            headers={'Content-Type':'application/json','X-Arm-Control':'local',**(headers or {})},method='POST')
        # --- 결과 반환: urllib.request.urlopen(request)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
        return urllib.request.urlopen(request)

    # === 처리 단위: test_page_and_real_control_routes ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_page_and_real_control_routes(self):
        # --- 자원 범위: self.request('/')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/') as r:
            # 값 준비/갱신: r → html. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            html=r.read().decode();self.assertIn('토크 ON',html);self.assertIn('자세 3',html)
        # --- 자원 범위: self.request('/api/connect', {})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/api/connect',{}) as r:self.assertTrue(json.load(r)['connected'])
        # --- 자원 범위: self.controller.io를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.controller.io:
            # --- 반복 처리: range(5)에서 항목을 하나씩 받아 _에 넣습니다. ---
            for _ in range(5):self.controller._read()
        # --- 반복 처리: [1, 2, 3]에서 항목을 하나씩 받아 slot에 넣습니다. ---
        for slot in [1,2,3]:
            # --- 자원 범위: self.request(f'/api/poses/{slot}/save', {})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
            with self.request(f'/api/poses/{slot}/save',{}) as r:self.assertIn(str(slot),json.load(r)['poses'])
        # --- 자원 범위: self.request('/api/torque', {'enabled': True})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/api/torque',{'enabled':True}) as r:self.assertEqual(json.load(r)['torque'],[1]*6)
        # --- 자원 범위: self.request('/api/poses/2/move', {})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/api/poses/2/move',{}) as r:self.assertTrue(json.load(r)['busy'])
        self.controller.motion.join(5)
        self.assertEqual(self.controller.phase,'자세 2 이동 완료')
        # --- 자원 범위: self.request('/api/stop', {})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/api/stop',{}) as r:self.assertTrue(json.load(r)['torque']==[1]*6)
        # --- 자원 범위: self.request('/api/torque', {'enabled': False})를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.request('/api/torque',{'enabled':False}) as r:self.assertEqual(json.load(r)['torque'],[0]*6)

    # === 처리 단위: test_cross_origin_missing_header_and_path_traversal_rejected ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_cross_origin_missing_header_and_path_traversal_rejected(self):
        # --- 자원 범위: self.assertRaises(urllib.error.HTTPError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request('/api/connect',{},headers={'Origin':'http://evil.invalid'})
        self.assertEqual(error.exception.code,403)
        # 값 준비/갱신: self, urllib → request. 다음 사용: urllib.request.urlopen(request) 에 전달됩니다.
        # 계산 순서: self.base 와 '/api/connect' → 더합니다.
        request=urllib.request.Request(self.base+'/api/connect',b'{}',headers={'Content-Type':'application/json'},method='POST')
        # --- 자원 범위: self.assertRaises(urllib.error.HTTPError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,403)
        # --- 자원 범위: self.assertRaises(urllib.error.HTTPError)를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaises(urllib.error.HTTPError) as error:self.request('/../context/state.json')
        self.assertEqual(error.exception.code,404)
        self.assertEqual(self.fixture.transport.calls,[])


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':unittest.main()

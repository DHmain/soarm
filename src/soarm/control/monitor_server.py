# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Loopback camera/joint dashboard; read-only USB, no control endpoints."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .live_monitor import LiveMonitor, WRIST_PATH


# === 처리 단위: handler_for ===
# 입력: monitor
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, src/soarm/control/web_server.py, tests/test_web_http.py
def handler_for(monitor):
    # 값 준비/갱신: Path, __file__ → assets. 다음 사용: self.reply(200, (assets / name).read_bytes(), kind) 에 전달됩니다.
    # 계산 순서: Path(__file__).parent 와 'web' → 나눕니다.
    assets = Path(__file__).parent/'web'
    # === 자료형/동작 묶음: Handler; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
    class Handler(BaseHTTPRequestHandler):
        # === 처리 단위: log_message ===
        # 입력: self, *args (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def log_message(self, *args):
            pass

        # === 처리 단위: allowed ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py
        def allowed(self):
            # --- 결과 반환: self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        # === 처리 단위: reply ===
        # 입력: self, status, content, kind (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, src/soarm/control/web_server.py
        def reply(self, status, content, kind='application/json; charset=utf-8'):
            # 값 준비/갱신: content, json, kind → raw. 다음 사용: self.send_header('Content-Length', str(len(raw))) 에 전달됩니다.
            raw = json.dumps(content, ensure_ascii=False).encode() if kind.startswith('application/json') else content
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        # === 처리 단위: do_GET ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def do_GET(self):
            # --- 조건 분기: not self.allowed()를 만족할 때 아래 블록을 실행합니다. ---
            if not self.allowed():
                # --- 결과 반환: self.reply(403, {'error': '로컬 주소만 허용됩니다.'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403, {'error': '로컬 주소만 허용됩니다.'})
            # 값 준비/갱신: self, urlparse → url. 다음 사용: if url.path == '/api/status': 에 전달됩니다.
            url = urlparse(self.path)
            # --- 조건 분기: url.path == '/api/status'를 만족할 때 아래 블록을 실행합니다. ---
            if url.path == '/api/status':
                # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
                try:
                    # 값 준비/갱신: int, parse_qs, url → after. 다음 사용: return self.reply(200, monitor.status(after)) 에 전달됩니다.
                    after = int(parse_qs(url.query).get('after', ['0'])[0])
                except ValueError:
                    # --- 결과 반환: self.reply(400, {'error': '잘못된 sample cursor'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                    return self.reply(400, {'error': '잘못된 sample cursor'})
                # --- 결과 반환: self.reply(200, monitor.status(after))를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(200, monitor.status(after))
            # --- 조건 분기: url.path == '/api/camera.jpg'를 만족할 때 아래 블록을 실행합니다. ---
            if url.path == '/api/camera.jpg':
                # 값 준비/갱신: monitor → frame. 다음 사용: return self.reply(200, frame, 'image/jpeg') if frame else self.reply(503, {'error': '카메라 영상 대기'}) 에 전달됩니다.
                frame = monitor.frame()
                # --- 결과 반환: self.reply(200, frame, 'image/jpeg') if frame else self.reply(503, {'error': '카메라 영상 대기'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(200, frame, 'image/jpeg') if frame else self.reply(503, {'error': '카메라 영상 대기'})
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → files. 다음 사용: if url.path not in files: 에 전달됩니다.
            files = {'/': ('monitor.html', 'text/html; charset=utf-8'),
                     '/monitor.js': ('monitor.js', 'text/javascript; charset=utf-8'),
                     '/monitor.css': ('monitor.css', 'text/css; charset=utf-8')}
            # --- 조건 분기: url.path not in files를 만족할 때 아래 블록을 실행합니다. ---
            if url.path not in files:
                # --- 결과 반환: self.reply(404, {'error': 'Not found'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(404, {'error': 'Not found'})
            # 값 준비/갱신: files, url → (name, kind). 다음 사용: self.reply(200, (assets / name).read_bytes(), kind) 에 전달됩니다.
            name, kind = files[url.path]
            # 계산 순서: assets 와 name → 나눕니다.
            self.reply(200, (assets/name).read_bytes(), kind)

        # === 처리 단위: do_POST ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def do_POST(self):
            # --- 조건 분기: not self.allowed()를 만족할 때 아래 블록을 실행합니다. ---
            if not self.allowed():
                # --- 결과 반환: self.reply(403, {'error': '로컬 주소만 허용됩니다.'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403, {'error': '로컬 주소만 허용됩니다.'})
            # 값 준비/갱신: self → origin. 다음 사용: if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}: 에 전달됩니다.
            origin = self.headers.get('Origin')
            # --- 조건 분기: origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}를 만족할 때 아래 블록을 실행합니다. ---
            if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}:
                # --- 결과 반환: self.reply(403, {'error': '다른 사이트 요청 차단'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403, {'error': '다른 사이트 요청 차단'})
            # --- 조건 분기: self.headers.get('X-Arm-Control') != 'local' or self.headers.get('Content-Type') != 'application/json'를 만족할 때 아래 블록을 실행합니다. ---
            if self.headers.get('X-Arm-Control') != 'local' or self.headers.get('Content-Type') != 'application/json':
                # --- 결과 반환: self.reply(403, {'error': '로컬 요청 필요'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403, {'error': '로컬 요청 필요'})
            # --- 조건 분기: self.path not in ['/api/connect', '/api/disconnect']를 만족할 때 아래 블록을 실행합니다. ---
            if self.path not in ['/api/connect', '/api/disconnect']:
                # --- 결과 반환: self.reply(404, {'error': '관측 전용: 제어 API 없음'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(404, {'error': '관측 전용: 제어 API 없음'})
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: int, self → size. 다음 사용: if not 0 < size <= 1024: 에 전달됩니다.
                size = int(self.headers.get('Content-Length', '0'))
                # --- 조건 분기: not 0 < size <= 1024를 만족할 때 아래 블록을 실행합니다. ---
                if not 0 < size <= 1024:
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('잘못된 요청 크기')
                # --- 조건 분기: not isinstance(json.loads(self.rfile.read(size)), dict)를 만족할 때 아래 블록을 실행합니다. ---
                if not isinstance(json.loads(self.rfile.read(size)), dict):
                    # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
                    raise ValueError('JSON object required')
                # 값 준비/갱신: monitor, self → state. 다음 사용: self.reply(200, state) 에 전달됩니다.
                state = monitor.start() if self.path == '/api/connect' else monitor.close()
                self.reply(200, state)
            except Exception as exc:
                self.reply(409, {'error': str(exc)})
    # --- 결과 반환: Handler를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return Handler


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--port', type=int, default=8766) 에 전달됩니다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--camera', default=WRIST_PATH)
    # 값 준비/갱신: parser → args. 다음 사용: monitor = LiveMonitor(args.camera) 에 전달됩니다.
    args = parser.parse_args()
    # 값 준비/갱신: LiveMonitor, args → monitor. 다음 사용: server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(monitor)) 에 전달됩니다.
    monitor = LiveMonitor(args.camera)
    # 값 준비/갱신: ThreadingHTTPServer, args, handler_for, monitor → server. 다음 사용: server.daemon_threads = True 에 전달됩니다.
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(monitor))
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → server.daemon_threads. 대상 객체/배열에 저장하여 해당 상태를 읽는 후속 처리에 전달합니다.
    server.daemon_threads = True
    print(f'Follower live monitor: http://127.0.0.1:{server.server_port} (관측 시작 버튼으로 연결)', flush=True)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.close()
        server.server_close()


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__ == '__main__':
    main()

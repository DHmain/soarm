# === 파일 역할: 관절 제어·좌표 보정·경로 안전 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Loopback-only follower controller HTTP server; no hardware on startup."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from .web_controller import PoseController
from ..pick_place import ROOT


# === 처리 단위: handler_for ===
# 입력: controller
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, src/soarm/control/web_server.py, tests/test_web_http.py
def handler_for(controller):
    # 값 준비/갱신: Path, __file__ → assets. 다음 사용: return self.reply(200, (assets / filename).read_bytes(), kind) 에 전달됩니다.
    # 계산 순서: Path(__file__).parent 와 'web' → 나눕니다.
    assets=Path(__file__).parent/'web'
    # === 자료형/동작 묶음: Handler; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
    class Handler(BaseHTTPRequestHandler):
        # === 처리 단위: log_message ===
        # 입력: self, fmt, *args (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def log_message(self,fmt,*args):pass
        # === 처리 단위: reply ===
        # 입력: self, status, body, kind (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/monitor_server.py, src/soarm/control/web_server.py
        def reply(self,status,body,kind='application/json; charset=utf-8'):
            # 값 준비/갱신: body, json, kind → raw. 다음 사용: self.send_header('Content-Length', str(len(raw))) 에 전달됩니다.
            raw=json.dumps(body,ensure_ascii=False).encode() if kind.startswith('application/json') else body
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(raw)
        # === 처리 단위: local_host ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/web_server.py
        def local_host(self):
            # 값 준비/갱신: self → expected. 다음 사용: return self.headers.get('Host') in expected 에 전달됩니다.
            expected={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            # --- 결과 반환: self.headers.get('Host') in expected를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
            return self.headers.get('Host') in expected
        # === 처리 단위: do_GET ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def do_GET(self):
            # --- 조건 분기: not self.local_host()를 만족할 때 아래 블록을 실행합니다. ---
            if not self.local_host():return self.reply(403,{'error':'로컬 주소만 허용됩니다.'})
            # --- 조건 분기: self.path == '/api/status'를 만족할 때 아래 블록을 실행합니다. ---
            if self.path=='/api/status':return self.reply(200,controller.status())
            # 값 준비/갱신: 코드에 적힌 리터럴 상수 → paths. 다음 사용: if self.path not in paths: 에 전달됩니다.
            paths={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/styles.css':('styles.css','text/css; charset=utf-8')}
            # --- 조건 분기: self.path not in paths를 만족할 때 아래 블록을 실행합니다. ---
            if self.path not in paths:return self.reply(404,{'error':'Not found'})
            # 값 준비/갱신: paths, self → (filename, kind). 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
            filename,kind=paths[self.path];return self.reply(200,(assets/filename).read_bytes(),kind)
        # === 처리 단위: do_POST ===
        # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def do_POST(self):
            # --- 조건 분기: not self.local_host()를 만족할 때 아래 블록을 실행합니다. ---
            if not self.local_host():return self.reply(403,{'error':'로컬 주소만 허용됩니다.'})
            # 값 준비/갱신: self → origin. 다음 사용: if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}: 에 전달됩니다.
            origin=self.headers.get('Origin')
            # --- 조건 분기: origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}를 만족할 때 아래 블록을 실행합니다. ---
            if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}:
                # --- 결과 반환: self.reply(403, {'error': '다른 사이트에서 보낸 제어 요청은 차단됩니다.'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403,{'error':'다른 사이트에서 보낸 제어 요청은 차단됩니다.'})
            # --- 조건 분기: self.headers.get('X-Arm-Control') != 'local' or self.headers.get('Content-Type') != 'application/json'를 만족할 때 아래 블록을 실행합니다. ---
            if self.headers.get('X-Arm-Control')!='local' or self.headers.get('Content-Type')!='application/json':
                # --- 결과 반환: self.reply(403, {'error': '유효한 로컬 제어 요청이 아닙니다.'})를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(403,{'error':'유효한 로컬 제어 요청이 아닙니다.'})
            # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
            try:
                # 값 준비/갱신: int, self → length. 다음 사용: if not 0 < length <= 4096: 에 전달됩니다.
                length=int(self.headers.get('Content-Length','0'))
                # --- 조건 분기: not 0 < length <= 4096를 만족할 때 아래 블록을 실행합니다. ---
                if not 0<length<=4096:raise ValueError('잘못된 요청 크기')
                # 값 준비/갱신: json, length, self → body. 다음 사용: if not isinstance(body, dict): 에 전달됩니다.
                body=json.loads(self.rfile.read(length))
                # --- 조건 분기: not isinstance(body, dict)를 만족할 때 아래 블록을 실행합니다. ---
                if not isinstance(body,dict):raise ValueError('JSON object required')
                # --- 조건 분기: self.path == '/api/connect'를 만족할 때 아래 블록을 실행합니다. ---
                if self.path=='/api/connect':result=controller.connect()
                # --- 조건 분기: self.path == '/api/disconnect'를 만족할 때 아래 블록을 실행합니다. ---
                elif self.path=='/api/disconnect':controller.close();result=controller.status()
                # --- 조건 분기: self.path == '/api/torque'를 만족할 때 아래 블록을 실행합니다. ---
                elif self.path=='/api/torque':result=controller.set_torque(body.get('enabled'))
                # --- 조건 분기: self.path == '/api/stop'를 만족할 때 아래 블록을 실행합니다. ---
                elif self.path=='/api/stop':result=controller.stop()
                # --- 조건 분기: self.path.startswith('/api/poses/')를 만족할 때 아래 블록을 실행합니다. ---
                elif self.path.startswith('/api/poses/'):
                    # 값 준비/갱신: self → parts. 다음 사용: if len(parts) != 5 or parts[4] not in {'save', 'move'}: 에 전달됩니다.
                    parts=self.path.split('/')
                    # --- 조건 분기: len(parts) != 5 or parts[4] not in {'save', 'move'}를 만족할 때 아래 블록을 실행합니다. ---
                    if len(parts)!=5 or parts[4] not in {'save','move'}:raise ValueError('잘못된 자세 요청')
                    # 값 준비/갱신: controller, getattr, parts → result. 다음 사용: return self.reply(200, result) 에 전달됩니다.
                    result=getattr(controller,parts[4])(parts[3])
                else:return self.reply(404,{'error':'Not found'})
                # --- 결과 반환: self.reply(200, result)를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
                return self.reply(200,result)
            except Exception as exc:return self.reply(409,{'error':str(exc)})
    # --- 결과 반환: Handler를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return Handler


# === 처리 단위: main ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): scripts/capture_real_grasp.py, scripts/collect_pilot_sim.py, scripts/collect_reference_sim.py, scripts/follower_monitor.py, scripts/follower_web.py, scripts/generate_motion.py, scripts/preflight_pick_place.py, scripts/replay_real_in_sim.py, scripts/replay_sim_on_real.py, scripts/show_initial_pose.py, scripts/teleop_mujoco.py, src/soarm/control/audit_display_mapping.py, src/soarm/control/check_current_pose.py, src/soarm/control/check_mechanics.py, src/soarm/control/control_mapping_draft.py, src/soarm/control/fit_display_mapping.py, src/soarm/control/monitor_server.py, src/soarm/control/preview_slow_motion.py, src/soarm/control/replay_hardware.py, src/soarm/control/reproject_floor.py, src/soarm/control/short_motor_test.py, src/soarm/control/validate_mapping_poses.py, src/soarm/control/validate_vision.py, src/soarm/control/web_server.py, src/soarm/perception/estimate_scene.py, src/soarm/perception/validate_positions.py, src/soarm/recording/capture_real_grasp.py, src/soarm/recording/collect.py, src/soarm/recording/collect_pilot.py, src/soarm/recording/collect_reference.py, src/soarm/recording/generate_motion.py, src/soarm/recording/initial_pose_viewer.py, src/soarm/recording/replay_real.py, src/soarm/sim_to_real/reference_audit.py, src/soarm/sim_to_real/review_grasp_reference.py, src/soarm/sim_to_real/review_workspace.py, src/soarm/sim_to_real/validate_adapted_scene.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py, src/soarm/training/train_yolo.py, tests/test_box_cameras.py, tests/test_front_keypoints.py, tests/test_hardware_replay.py, tests/test_motion_guards.py, tests/test_perception_geometry.py, tests/test_planar_alignment.py, tests/test_real_animation.py, tests/test_reference_recording.py, tests/test_training_contract.py, tests/test_vision_recording.py, tests/test_web_http.py
def main():
    # 값 준비/갱신: __doc__, argparse → parser. 다음 사용: parser.add_argument('--port', type=int, default=8765) 에 전달됩니다.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--demo',action='store_true',help='No hardware; separate pose file')
    # 값 준비/갱신: parser → args. 다음 사용: controller = PoseController(ROOT / ('context/follower_web_poses_demo.json' if args.demo else 'context/follower_web_poses.json'), ROOT / 'context/follower_web… 에 전달됩니다.
    args=parser.parse_args()
    # 값 준비/갱신: PoseController, ROOT, args → controller. 다음 사용: server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(controller)) 에 전달됩니다.
    # 계산 순서: ROOT 와 'artifacts/control/2026-11-05-display-mapping-refit123.json' → 나눕니다.
    # 계산 순서: ROOT 와 'context/floor_plane_refit123.json' → 나눕니다.
    # 계산 순서: ROOT 와 'context/follower_web_control.json' → 나눕니다.
    # 계산 순서: ROOT 와 'context/follower_web_poses_demo.json' if args.demo else 'context/follower_web_poses.json' → 나눕니다.
    controller=PoseController(ROOT/('context/follower_web_poses_demo.json' if args.demo else 'context/follower_web_poses.json'),
        ROOT/'context/follower_web_control.json',ROOT/'context/floor_plane_refit123.json',
        ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json',demo=args.demo)
    # 값 준비/갱신: ThreadingHTTPServer, args, controller, handler_for → server. 다음 사용: print(f"Follower controller: http://127.0.0.1:{server.server_port} · {('DEMO (no hardware)' if args.demo else 'USB REAL (connect button required)')}", flush=… 에 전달됩니다.
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(controller));server.daemon_threads=True
    print(f'Follower controller: http://127.0.0.1:{server.server_port} · {"DEMO (no hardware)" if args.demo else "USB REAL (connect button required)"}',flush=True)
    # --- 오류 처리: 작업을 시도하고 아래 except/finally에서 실패·자원 정리를 처리합니다. ---
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:controller.close();server.server_close()


# --- 조건 분기: __name__ == '__main__'를 만족할 때 아래 블록을 실행합니다. ---
if __name__=='__main__':main()

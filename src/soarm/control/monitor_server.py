"""Loopback camera/joint dashboard; read-only USB, no control endpoints."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .live_monitor import LiveMonitor, WRIST_PATH


def handler_for(monitor):
    assets = Path(__file__).parent/'web'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def reply(self, status, content, kind='application/json; charset=utf-8'):
            raw = json.dumps(content, ensure_ascii=False).encode() if kind.startswith('application/json') else content
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, {'error': '로컬 주소만 허용됩니다.'})
            url = urlparse(self.path)
            if url.path == '/api/status':
                try:
                    after = int(parse_qs(url.query).get('after', ['0'])[0])
                except ValueError:
                    return self.reply(400, {'error': '잘못된 sample cursor'})
                return self.reply(200, monitor.status(after))
            if url.path == '/api/camera.jpg':
                frame = monitor.frame()
                return self.reply(200, frame, 'image/jpeg') if frame else self.reply(503, {'error': '카메라 영상 대기'})
            files = {'/': ('monitor.html', 'text/html; charset=utf-8'),
                     '/monitor.js': ('monitor.js', 'text/javascript; charset=utf-8'),
                     '/monitor.css': ('monitor.css', 'text/css; charset=utf-8')}
            if url.path not in files:
                return self.reply(404, {'error': 'Not found'})
            name, kind = files[url.path]
            self.reply(200, (assets/name).read_bytes(), kind)

        def do_POST(self):
            if not self.allowed():
                return self.reply(403, {'error': '로컬 주소만 허용됩니다.'})
            origin = self.headers.get('Origin')
            if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}:
                return self.reply(403, {'error': '다른 사이트 요청 차단'})
            if self.headers.get('X-Arm-Control') != 'local' or self.headers.get('Content-Type') != 'application/json':
                return self.reply(403, {'error': '로컬 요청 필요'})
            if self.path not in ['/api/connect', '/api/disconnect']:
                return self.reply(404, {'error': '관측 전용: 제어 API 없음'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024:
                    raise ValueError('잘못된 요청 크기')
                if not isinstance(json.loads(self.rfile.read(size)), dict):
                    raise ValueError('JSON object required')
                state = monitor.start() if self.path == '/api/connect' else monitor.close()
                self.reply(200, state)
            except Exception as exc:
                self.reply(409, {'error': str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--camera', default=WRIST_PATH)
    args = parser.parse_args()
    monitor = LiveMonitor(args.camera)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(monitor))
    server.daemon_threads = True
    print(f'Follower live monitor: http://127.0.0.1:{server.server_port} (관측 시작 버튼으로 연결)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.close()
        server.server_close()


if __name__ == '__main__':
    main()

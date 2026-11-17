"""Local simulation/camera/chat dashboard; no real motor transport."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from .dashboard import CommandSession

ASSETS = Path(__file__).parent / 'web'


def handler_for(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, kind='application/json; charset=utf-8'):
            raw = json.dumps(body, ensure_ascii=False).encode() if kind.startswith('application/json') else body
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Permissions-Policy', 'camera=(self), microphone=()')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def do_GET(self):
            if not self.local():
                return self.reply(403, {'error': '로컬 주소만 허용됩니다.'})
            path = urlsplit(self.path).path
            if path == '/api/status':
                return self.reply(200, session.status())
            frames = {'/api/frames/front.jpg': 'front', '/api/frames/wrist.jpg': 'wrist'}
            if path in frames:
                frame = session.frame(frames[path])
                return self.reply(200, frame, 'image/jpeg') if frame else self.reply(503, {'error': '시뮬레이션 영상 준비 중'})
            assets = {'/': ('index.html', 'text/html; charset=utf-8'),
                      '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                      '/styles.css': ('styles.css', 'text/css; charset=utf-8')}
            if path not in assets:
                return self.reply(404, {'error': 'Not found'})
            name, kind = assets[path]
            return self.reply(200, (ASSETS / name).read_bytes(), kind)

        def do_POST(self):
            origins = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
            if not self.local() or self.headers.get('Origin', next(iter(origins))) not in origins:
                return self.reply(403, {'error': '로컬 페이지에서만 명령을 보낼 수 있습니다.'})
            if self.headers.get('X-Arm-Control') != 'local' or self.headers.get('Content-Type') != 'application/json':
                return self.reply(403, {'error': '유효한 명령 요청이 아닙니다.'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 16384:
                    raise ValueError('잘못된 요청 크기')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('JSON object required')
                if self.path == '/api/command':
                    if set(body) - {'command', 'plan_only'}:
                        raise ValueError('Unsupported fields')
                    return self.reply(202, session.submit(body.get('command'), body.get('plan_only', False)))
                if self.path == '/api/stop':
                    return self.reply(200, session.stop())
                return self.reply(404, {'error': 'Not found'})
            except (ValueError, TypeError) as error:
                return self.reply(409, {'error': str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--model', default=os.getenv('SOARM_LLM_MODEL', 'qwen2.5:7b'))
    parser.add_argument('--endpoint', default=os.getenv('SOARM_LLM_ENDPOINT', 'http://127.0.0.1:11434'))
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'egl')
    session = CommandSession(args.model, args.endpoint, args.weights)
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(session))
    except Exception:
        session.close()
        raise
    server.daemon_threads = True
    print(f'SO101 Command Studio: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        server.server_close()


if __name__ == '__main__':
    main()

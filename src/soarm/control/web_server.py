"""Loopback-only follower controller HTTP server; no hardware on startup."""
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from .web_controller import PoseController
from ..pick_place import ROOT


def handler_for(controller):
    assets=Path(__file__).parent/'web'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args):pass
        def reply(self,status,body,kind='application/json; charset=utf-8'):
            raw=json.dumps(body,ensure_ascii=False).encode() if kind.startswith('application/json') else body
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(raw)
        def local_host(self):
            expected={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            return self.headers.get('Host') in expected
        def do_GET(self):
            if not self.local_host():return self.reply(403,{'error':'로컬 주소만 허용됩니다.'})
            if self.path=='/api/status':return self.reply(200,controller.status())
            paths={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/styles.css':('styles.css','text/css; charset=utf-8')}
            if self.path not in paths:return self.reply(404,{'error':'Not found'})
            filename,kind=paths[self.path];return self.reply(200,(assets/filename).read_bytes(),kind)
        def do_POST(self):
            if not self.local_host():return self.reply(403,{'error':'로컬 주소만 허용됩니다.'})
            origin=self.headers.get('Origin')
            if origin and origin not in {f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}:
                return self.reply(403,{'error':'다른 사이트에서 보낸 제어 요청은 차단됩니다.'})
            if self.headers.get('X-Arm-Control')!='local' or self.headers.get('Content-Type')!='application/json':
                return self.reply(403,{'error':'유효한 로컬 제어 요청이 아닙니다.'})
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=4096:raise ValueError('잘못된 요청 크기')
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict):raise ValueError('JSON object required')
                if self.path=='/api/connect':result=controller.connect()
                elif self.path=='/api/disconnect':controller.close();result=controller.status()
                elif self.path=='/api/torque':result=controller.set_torque(body.get('enabled'))
                elif self.path=='/api/stop':result=controller.stop()
                elif self.path.startswith('/api/poses/'):
                    parts=self.path.split('/')
                    if len(parts)!=5 or parts[4] not in {'save','move'}:raise ValueError('잘못된 자세 요청')
                    result=getattr(controller,parts[4])(parts[3])
                else:return self.reply(404,{'error':'Not found'})
                return self.reply(200,result)
            except Exception as exc:return self.reply(409,{'error':str(exc)})
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--demo',action='store_true',help='No hardware; separate pose file')
    args=parser.parse_args()
    controller=PoseController(ROOT/('context/follower_web_poses_demo.json' if args.demo else 'context/follower_web_poses.json'),
        ROOT/'context/follower_web_control.json',ROOT/'context/floor_plane_refit123.json',
        ROOT/'artifacts/control/2026-11-05-display-mapping-refit123.json',demo=args.demo)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(controller));server.daemon_threads=True
    print(f'Follower controller: http://127.0.0.1:{server.server_port} · {"DEMO (no hardware)" if args.demo else "USB REAL (connect button required)"}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:controller.close();server.server_close()


if __name__=='__main__':main()

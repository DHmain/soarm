"""Local Chrome QA. Synthetic browser camera is a fixture, not real-camera evidence."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen
import websocket

OUT = Path(__file__).parent
checks = {}
errors = []
with tempfile.TemporaryDirectory(prefix='soarm-browser-') as profile:
    log = (OUT / 'interactive-chrome.log').open('w')
    browser = subprocess.Popen([
        '/usr/bin/google-chrome', '--headless', '--no-sandbox', '--disable-dev-shm-usage',
        '--disable-background-networking', '--no-first-run', '--remote-debugging-port=0',
        '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
        '--window-size=1440,1080', '--user-data-dir=' + profile, 'about:blank'], stdout=log, stderr=log)
    try:
        deadline = time.monotonic()+15
        port_file = Path(profile) / 'DevToolsActivePort'
        while not port_file.exists():
            if time.monotonic() > deadline: raise TimeoutError('Chrome startup')
            time.sleep(.1)
        port = port_file.read_text().splitlines()[0]
        with urlopen(f'http://127.0.0.1:{port}/json/list') as response:
            targets = json.load(response)
        ws = websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in targets if t['type']=='page'), suppress_origin=True, timeout=10)
        sequence = 0
        def call(method, params=None):
            global sequence
            sequence += 1
            ws.send(json.dumps(dict(id=sequence, method=method, params=params or {})))
            while True:
                message = json.loads(ws.recv())
                if message.get('method') == 'Runtime.exceptionThrown': errors.append(message['params'])
                if message.get('id') == sequence:
                    if 'error' in message: raise RuntimeError(message['error'])
                    return message.get('result', {})
        def evaluate(expression):
            result = call('Runtime.evaluate', dict(expression=expression, returnByValue=True, awaitPromise=True))
            if 'exceptionDetails' in result: raise RuntimeError(result['exceptionDetails'])
            return result['result'].get('value')
        def wait(expression):
            deadline = time.monotonic() + 12
            while not evaluate(expression):
                if time.monotonic() > deadline: raise AssertionError(expression)
                time.sleep(.1)
        call('Runtime.enable')
        call('Page.enable')
        call('Page.navigate', {'url':'http://127.0.0.1:8766'})
        wait("document.getElementById('server-status')?.textContent === '로컬 서버 연결됨'")
        wait("document.getElementById('sim-frame').naturalWidth > 0")
        checks['actual_mujoco_frame_displayed'] = True
        checks['desktop_two_columns'] = evaluate("document.querySelector('.visual-column').getBoundingClientRect().right < document.querySelector('.chat-panel').getBoundingClientRect().left")
        evaluate("document.querySelector('[data-view=wrist]').click()")
        wait("document.getElementById('sim-frame').src.includes('wrist.jpg') && document.getElementById('sim-frame').complete")
        checks['wrist_view_switch'] = True
        evaluate("document.querySelector('[data-view=front]').click()")
        evaluate("document.querySelector('[data-command]').click()")
        checks['suggestion_populates_composer'] = evaluate("document.getElementById('command-input').value === '빨간 큐브를 바구니에 옮겨' && !document.getElementById('send').disabled")
        evaluate("document.getElementById('plan-only').checked=true; document.getElementById('command-form').requestSubmit()")
        wait("document.querySelector('.message.user') !== null")
        wait("document.getElementById('run-status').textContent === '작업 실패' || document.getElementById('run-status').textContent === '명령 해석 완료'")
        checks['llm_submission_status'] = evaluate("document.getElementById('run-status').textContent")
        checks['llm_reply_visible'] = evaluate("document.querySelectorAll('.message.assistant').length > 1")
        evaluate("document.getElementById('toggle-front').click()")
        wait("document.getElementById('camera-front').videoWidth > 0 && !document.getElementById('camera-front').hidden")
        checks['synthetic_browser_camera_preview'] = True
        checks['camera_device_list_populated'] = evaluate("document.getElementById('select-front').options.length > 1")
        evaluate("document.getElementById('toggle-front').click()")
        checks['camera_disconnected'] = evaluate("document.getElementById('camera-front').srcObject === null && document.getElementById('camera-front').hidden")
        call('Page.captureScreenshot', {'format':'png'})
        screenshot = call('Page.captureScreenshot', {'format':'png','captureBeyondViewport':True})
        (OUT / 'desktop-interaction.png').write_bytes(base64.b64decode(screenshot['data']))
        call('Emulation.setDeviceMetricsOverride', {'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        time.sleep(.2)
        checks['mobile_no_horizontal_overflow'] = evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        checks['mobile_stacked_layout'] = evaluate("document.querySelector('.chat-panel').getBoundingClientRect().top >= document.querySelector('.visual-column').getBoundingClientRect().bottom")
        screenshot = call('Page.captureScreenshot', {'format':'png','captureBeyondViewport':True})
        (OUT / 'mobile.png').write_bytes(base64.b64decode(screenshot['data']))
        checks['uncaught_javascript_errors'] = len(errors)
        assert all(value for key,value in checks.items() if isinstance(value,bool)), checks
        assert not errors, errors
        ws.close()
    finally:
        browser.terminate()
        browser.wait(timeout=10)
        log.close()
        (OUT / 'browser-checks.json').write_text(json.dumps({'checks':checks,'javascript_errors':errors,'camera_scope':'Chrome synthetic camera fixture only; actual USB cameras unverified'},ensure_ascii=False,indent=2))
print(json.dumps(checks,ensure_ascii=False,indent=2))

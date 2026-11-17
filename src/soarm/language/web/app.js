'use strict';
const $ = id => document.getElementById(id);
let state = null, pending = false, view = 'front', frameKey = '', seen = new Set();
let connected = false;
const streams = {front: null, wrist: null};
const cameraPending = {front: false, wrist: false};
const statusNames = {idle:'명령 대기',interpreting:'LLM이 명령을 해석하고 있습니다',running:'시뮬레이션 실행 중',stopping:'작업 중지 중',stopped:'작업 중지됨',succeeded:'작업 완료',failed:'작업 실패',planned_only:'명령 해석 완료'};
function message(role, text) {
  const article = document.createElement('article'); article.className = `message ${role}`;
  const avatar = document.createElement('span'); avatar.className = 'avatar'; avatar.textContent = role === 'user' ? 'U' : 'S';
  const content = document.createElement('div');
  const label = document.createElement('span'); label.className = 'message-role'; label.textContent = role === 'user' ? 'YOU' : 'SO101 ASSISTANT';
  const p = document.createElement('p'); p.textContent = text;
  content.append(label, p); article.append(avatar, content); $('messages').append(article);
  $('messages').scrollTop = $('messages').scrollHeight;
}
function updateButtons() {
  const busy = pending || Boolean(state?.busy);
  $('send').disabled = !connected || busy || !$('command-input').value.trim();
  $('command-input').disabled = busy;
  $('plan-only').disabled = busy;
  $('stop').disabled = !connected || !state?.busy || state.status === 'stopping';
  document.querySelectorAll('[data-command]').forEach(button => button.disabled = busy || !connected);
}
function render(s) {
  state = s; connected = true;
  $('server-status').textContent = '로컬 서버 연결됨'; $('server-dot').className = 'dot on';
  $('model-name').textContent = s.model;
  $('llm-status').textContent = {connected:'응답 확인됨',error:'연결 또는 해석 오류',unverified:'연결 미확인'}[s.llm_status] || s.llm_status;
  $('llm-dot').className = `dot ${s.llm_status === 'connected' ? 'on' : s.llm_status === 'error' ? 'error' : ''}`;
  $('sim-status').textContent = s.preview_status === 'ready' ? (s.busy ? '작업 중' : '화면 준비됨') : s.preview_status === 'unavailable' ? '렌더링 오류' : '준비 중';
  $('motion-phase').textContent = s.phase;
  $('motion-dot').className = `dot ${s.busy ? 'on' : ''}`;
  $('sim-clock').textContent = `SIM ${Number(s.sim_time).toFixed(2)} s`;
  $('frame-info').textContent = s.frame_at ? `마지막 영상 ${s.frame_at.split('T')[1]}` : '영상 수신 대기';
  $('run-status').textContent = statusNames[s.status] || s.status;
  $('run-dot').className = `dot ${s.busy || s.status === 'succeeded' ? 'on' : s.status === 'failed' ? 'error' : ''}`;
  if(s.preview_status === 'unavailable') {
    $('sim-frame').hidden = true; $('sim-empty').hidden = false;
    $('sim-empty').querySelector('strong').textContent = '시뮬레이션 화면을 열지 못했습니다';
    $('sim-empty').querySelector('span:last-child').textContent = s.preview_error;
  } else if(s.frame_version) loadFrame(s);
  for(const item of s.messages) {
    if(!seen.has(item.id)) { seen.add(item.id); message(item.role, item.text); }
  }
  updateButtons();
}
function loadFrame(s) {
  const key = `${view}:${s.frame_version}`;
  if(frameKey === key) return;
  frameKey = key;
  $('sim-frame').src = `/api/frames/${view}.jpg?v=${s.frame_version}`;
}
$('sim-frame').addEventListener('load', () => {$('sim-frame').hidden = false; $('sim-empty').hidden = true;});
$('sim-frame').addEventListener('error', () => {frameKey = ''; $('sim-frame').hidden = true; $('sim-empty').hidden = false;});
async function post(path, body) {
  const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json','X-Arm-Control':'local'},body:JSON.stringify(body)});
  const data = await response.json();
  if(!response.ok) throw new Error(data.error || '요청 실패');
  return data;
}
$('command-form').addEventListener('submit', async event => {
  event.preventDefault();
  const command = $('command-input').value.trim();
  if(!command || pending || state?.busy || !connected) return;
  pending = true; updateButtons();
  try { render(await post('/api/command', {command,plan_only:$('plan-only').checked})); $('command-input').value = ''; $('char-count').textContent = '0 / 2000'; }
  catch(error) { message('assistant', error.message); }
  finally {pending = false; updateButtons();}
});
$('command-input').addEventListener('input', () => {updateButtons(); $('char-count').textContent = `${$('command-input').value.length} / 2000`;});
$('command-input').addEventListener('keydown', event => {if(event.key === 'Enter' && !event.shiftKey && !event.isComposing) {event.preventDefault(); $('command-form').requestSubmit();}});
$('stop').addEventListener('click', async () => {try {render(await post('/api/stop', {}));} catch(error) {message('assistant', error.message);}});
document.querySelectorAll('[data-command]').forEach(button => button.addEventListener('click', () => {
  $('command-input').value = button.dataset.command; $('command-input').dispatchEvent(new Event('input')); $('command-input').focus();
}));
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => {
  view = button.dataset.view;
  document.querySelectorAll('[data-view]').forEach(tab => {tab.classList.toggle('active',tab === button); tab.setAttribute('aria-pressed', String(tab === button));});
  $('sim-view-label').textContent = `${view.toUpperCase()} CAMERA`;
  if(state?.frame_version) loadFrame(state);
}));
async function poll() {
  try {const response = await fetch('/api/status', {cache:'no-store'}); if(!response.ok) throw new Error('status'); render(await response.json());}
  catch(error) {connected = false; $('server-status').textContent = '서버 연결 끊김'; $('server-dot').className = 'dot error'; $('run-status').textContent = '서버에 연결할 수 없습니다'; updateButtons();}
  finally {setTimeout(poll, 300);}
}
async function listCameras() {
  if(!navigator.mediaDevices?.enumerateDevices) { $('camera-help').textContent = '카메라 접근을 지원하는 브라우저에서 localhost로 접속하세요.'; return; }
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
  for(const name of ['front','wrist']) {
    const select = $(`select-${name}`), previous = select.value;
    select.replaceChildren(new Option('카메라 선택', ''));
    devices.forEach((device, i) => select.add(new Option(device.label || `카메라 ${i + 1}`, device.deviceId)));
    if(devices.some(device => device.deviceId === previous)) select.value = previous;
    select.disabled = Boolean(streams[name]);
  }
  $('camera-help').textContent = devices.length ? '실제 카메라 영상은 이 브라우저에만 표시됩니다. 연결 시 카메라 권한을 허용하세요.' : '카메라 장치가 없습니다. USB 연결과 브라우저 권한을 확인하세요.';
}
function disconnectCamera(name) {
  const stream = streams[name]; streams[name] = null;
  if(stream) stream.getTracks().forEach(track => track.stop());
  $(`camera-${name}`).srcObject = null; $(`camera-${name}`).hidden = true;
  $(`empty-${name}`).hidden = false; $(`toggle-${name}`).textContent = '연결';
  $(`select-${name}`).disabled = false; $(`note-${name}`).textContent = '연결 안 됨';
}
async function toggleCamera(name) {
  if(cameraPending[name]) return;
  if(streams[name]) {disconnectCamera(name); return;}
  const note = $(`note-${name}`); note.classList.remove('error');
  if(!navigator.mediaDevices?.getUserMedia) {note.textContent = 'localhost에서 카메라 지원 브라우저로 접속하세요.'; note.classList.add('error'); return;}
  const deviceId = $(`select-${name}`).value;
  const other = name === 'front' ? 'wrist' : 'front';
  if(streams[other] && (!deviceId || streams[other].getVideoTracks()[0]?.getSettings().deviceId === deviceId)) {note.textContent = '다른 화면에서 사용 중입니다. 다른 카메라를 선택하세요.'; note.classList.add('error'); return;}
  cameraPending[name] = true; $(`toggle-${name}`).disabled = true; note.textContent = '카메라 연결 중…';
  try {
    const video = deviceId ? {deviceId:{exact:deviceId},width:{ideal:640},height:{ideal:480}} : true;
    const stream = await navigator.mediaDevices.getUserMedia({video,audio:false});
    streams[name] = stream;
    const track = stream.getVideoTracks()[0];
    track.addEventListener('ended', () => {if(streams[name] === stream) {disconnectCamera(name); note.textContent = '카메라 연결이 종료되었습니다.';}});
    $(`camera-${name}`).srcObject = stream;
    await $(`camera-${name}`).play();
    $(`camera-${name}`).hidden = false; $(`empty-${name}`).hidden = true;
    $(`toggle-${name}`).textContent = '해제'; note.textContent = track.label || '카메라 연결됨';
    await listCameras();
    $(`select-${name}`).value = track.getSettings().deviceId || deviceId;
  } catch(error) {disconnectCamera(name); note.textContent = `연결 실패: ${error.message}`; note.classList.add('error');}
  finally {cameraPending[name] = false; $(`toggle-${name}`).disabled = false;}
}
for(const name of ['front','wrist']) $(`toggle-${name}`).addEventListener('click', () => toggleCamera(name));
$('camera-refresh').addEventListener('click', () => listCameras().catch(error => {$('camera-help').textContent = error.message;}));
navigator.mediaDevices?.addEventListener('devicechange', () => listCameras().catch(() => {}));
window.addEventListener('beforeunload', () => {for(const stream of Object.values(streams)) stream?.getTracks().forEach(track => track.stop());});
listCameras().catch(error => {$('camera-help').textContent = error.message;});
updateButtons(); poll();

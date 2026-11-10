// === 화면 데이터 흐름: 서버 JSON → 상태 변수 → DOM/캔버스 표시; 버튼 → HTTP 요청 → 갱신된 JSON ===
// $는 HTML id로 요소를 찾습니다. 관절 배열은 어깨부터 그리퍼까지 6개 순서로 표시합니다.
'use strict';
// 화면 요소 조회: id를 입력받아 document.getElementById의 DOM 요소를 반환합니다.
const $=id=>document.getElementById(id);
// 표시 설정: 배열의 인덱스 i가 서버 관절값 real[i]와 같은 관절을 가리킵니다.
const names=['어깨 회전','어깨 들림','팔꿈치','손목 굽힘','손목 회전','그리퍼'];
// 표시 설정: 배열의 인덱스 i가 서버 관절값 real[i]와 같은 관절을 가리킵니다.
const colors=['#417757','#56869c','#ae7950','#8a74a1','#6e8a3a','#a76168'];
// 상태 준비: 서버 응답, 요청 중 여부 또는 그래프 버퍼를 보관하여 렌더링/중복 요청 제어에 사용합니다.
let cursor=0,history=[],paused=false,busy=false,latest=null,serverOK=false;
// 상태 준비: 서버 응답, 요청 중 여부 또는 그래프 버퍼를 보관하여 렌더링/중복 요청 제어에 사용합니다.
const canvases=[];
// 반복을 풀어 읽기: 이름 배열에서 (이름, i)를 하나씩 받습니다 → HTML 카드를 생성합니다 → i를 붙인 id로 관절을 구분합니다 → 화면 컨테이너에 추가합니다.
names.forEach((name,i)=>{const card=document.createElement('article');card.className='joint';card.innerHTML=`<div class="joint-header"><span>0${i+1} / ${name}</span><span id="torque-${i}" class="torque">토크 —</span></div><p class="value"><span id="value-${i}">—</span><small>${i===5?'grip units':'deg'}</small></p><canvas aria-label="${name} 최근 30초 관절 위치 그래프"></canvas>`;$('charts').append(card);canvases.push(card.querySelector('canvas'));});
// 알림 출력: message를 안내 요소의 textContent로 전달하고 error에 따라 오류 스타일을 켭니다.
function notice(message,error=false){$('notice').textContent=message;$('notice').classList.toggle('error',error);}
// === 서버 상태 표시: 입력 s는 /api/status 또는 명령 응답 JSON; 최신 상태로 보관하고 연결·관절·버튼을 갱신합니다. ===
function render(s){latest=s;const fresh=s.connected&&s.feedback_age_s!==null&&s.feedback_age_s<.6;
$('connection').textContent=!s.running?'연결 대기':fresh?'Follower 실시간 연결':s.connected?'Follower 피드백 지연':'Follower 연결 확인 필요';$('connection').classList.toggle('live',fresh);
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
$('port').textContent=s.port||'my_follower_arm · USB serial 5B14111556';$('connect').disabled=s.running||busy;$('disconnect').disabled=!s.running||busy;
$('camera-path').textContent=s.camera_path;const cameraFresh=s.camera_age_s!==null&&s.camera_age_s<2;
$('camera-status').textContent=cameraFresh?'● LIVE':s.camera_error?'연결 오류':'영상 대기';$('camera-time').textContent=cameraFresh?`마지막 프레임 ${s.camera_age_s.toFixed(2)}초 전`:'수신 대기';
if(!cameraFresh){$('camera').classList.remove('visible');$('placeholder').style.display='flex';}
if(s.last)names.forEach((_,i)=>{$(`value-${i}`).textContent=fresh?s.last.real[i].toFixed(2):'—';$(`torque-${i}`).textContent=`토크 ${fresh?(s.last.torque[i]?'ON':'OFF'):'—'}`;});
$('feedback').textContent=paused?'그래프 일시정지 · 현재 관절값과 영상은 계속 갱신됩니다.':fresh?`실물 피드백 · ${s.feedback_age_s.toFixed(2)}초 전 · 기록 ${history.length}개`:'실물 피드백 대기 / 지연';
notice([s.error,s.camera_error].filter(Boolean).join(' / ')||'관측 중에는 모터 위치·토크를 변경하지 않습니다.',Boolean(s.error||s.camera_error));}
// === 명령 전송: path(요청 경로), body가 있으면 요청 자료를 받습니다. 요청 중 플래그 → POST → JSON 응답 표시 → finally에서 플래그 해제 순서입니다. ===
// 요청 자료를 JSON으로 직렬화하여 서버에 POST합니다. 응답 JSON을 data로 받고 HTTP 실패는 예외로 보냅니다. 성공 data는 render로 전달합니다.
// 오류 경로: 예외 메시지를 알림에 전달합니다. finally는 성공/실패 모두에서 실행되어 상태를 복구하거나 다음 갱신을 예약합니다.
async function command(path){busy=true;if(latest)render(latest);try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Arm-Control':'local'},body:'{}'});const data=await r.json();if(!r.ok)throw Error(data.error);if(path.endsWith('connect')){history=[];cursor=0;}render(data);}catch(e){notice(e.message,true);}finally{busy=false;if(latest)render(latest);}}
$('connect').onclick=()=>command('/api/connect');$('disconnect').onclick=()=>command('/api/disconnect');$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'그래프 재개':'그래프 일시정지';if(!paused)history=[];};
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
// 오류 경로: 예외 메시지를 알림에 전달합니다. finally는 성공/실패 모두에서 실행되어 상태를 복구하거나 다음 갱신을 예약합니다.
// === 주기적 관측: 상태 API를 GET하고 JSON을 render에 전달합니다. setTimeout으로 완료 뒤 다음 요청을 예약합니다. ===
// 샘플 처리 순서: 서버 s.samples를 하나씩 확인 → 최대 seq를 cursor에 저장 → 재생 중일 때 history에 추가 → 현재 시각에서 30초보다 오래된 항목을 filter로 제거합니다.
async function poll(){try{const r=await fetch(`/api/status?after=${cursor}`,{cache:'no-store'});if(!r.ok)throw Error('상태 요청 실패');const s=await r.json();serverOK=true;for(const row of s.samples){cursor=Math.max(cursor,row.seq);if(!paused)history.push(row);}if(!paused)history=history.filter(row=>row.time>Date.now()/1000-30);render(s);}catch(e){serverOK=false;notice('서버 연결 끊김 · 화면의 마지막 데이터는 현재 상태가 아닙니다.',true);$('connection').textContent='서버 연결 끊김';$('connection').classList.remove('live');$('connect').disabled=true;$('disconnect').disabled=true;$('camera').classList.remove('visible');$('placeholder').style.display='flex';names.forEach((_,i)=>{$(`value-${i}`).textContent='—';$(`torque-${i}`).textContent='토크 —';});}finally{setTimeout(poll,100);}}
const img=$('camera');let frameTimer;
// 영상 흐름: 이전 타이머 해제 → 100ms 뒤 서버·카메라 신선도 확인 → 시각 쿼리를 붙인 JPEG URL을 img.src에 전달 → load/error에서 다음 프레임 예약.
function nextFrame(){clearTimeout(frameTimer);frameTimer=setTimeout(()=>{if(serverOK&&latest?.running&&latest.camera_age_s!==null&&latest.camera_age_s<2){img.src=`/api/camera.jpg?t=${Date.now()}`;}else nextFrame();},100);}
img.onload=()=>{img.classList.add('visible');$('placeholder').style.display='none';nextFrame();};img.onerror=()=>{img.classList.remove('visible');$('placeholder').style.display='flex';nextFrame();};nextFrame();
// map을 풀어 읽기: 각 항목을 콜백에 전달합니다 → 반환한 값으로 새 배열을 만듭니다 → join이면 문자열로 합치고, ...이면 인자 목록으로 펼칩니다.
// === 그래프 계산: history의 최근 30초 관절값을 각 canvas에 그립니다. ===
// 1. end는 일시정지 시 마지막 샘플 시각, 재생 중에는 현재 시각(밀리초/1000)입니다.
// 2. CSS 크기 w,h에 devicePixelRatio를 곱하고 반올림하여 실제 캔버스 픽셀 크기를 정합니다.
// 3. filter로 end-30 이후 샘플을 남기고 map(r => r.real[i])으로 i번 관절값 배열을 만듭니다.
// 4. min/max로 표시 범위를 구하고 max((high-low)*0.12, 1)만큼 위아래 여백을 둡니다.
// 5. x=(샘플 시각-(end-30))/30*w: 시간 차이를 0~1로 정규화한 뒤 화면 폭으로 바꿉니다.
// 6. y=10+(high-관절값)/(high-low)*64: 큰 값이 위에 오도록 뒤집고 높이 64픽셀로 환산합니다.
// 7. 이전 샘플과 0.6초 넘게 벌어지면 moveTo로 선을 끊고, 연속이면 lineTo로 연결합니다.
// 8. 관절별 colors[i]로 선을 출력하고 100ms 뒤 draw를 다시 호출합니다.
function draw(){const end=paused&&history.length?history.at(-1).time:Date.now()/1000;canvases.forEach((canvas,i)=>{const rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;const w=rect.width,h=rect.height;if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const rows=history.filter(r=>r.time>=end-30);let low=0,high=1;if(rows.length){low=Math.min(...rows.map(r=>r.real[i]));high=Math.max(...rows.map(r=>r.real[i]));const pad=Math.max((high-low)*.12,1);low-=pad;high+=pad;}ctx.font='9px monospace';ctx.fillStyle='#839087';ctx.strokeStyle='#e9eee8';for(let j=0;j<3;j++){const y=10+j*32;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();ctx.fillText((high-(high-low)*j/2).toFixed(1),2,y+10);}ctx.beginPath();let prev=null;rows.forEach(r=>{const x=(r.time-(end-30))/30*w,y=10+(high-r.real[i])/(high-low)*64;if(prev===null||r.time-prev>.6)ctx.moveTo(x,y);else ctx.lineTo(x,y);prev=r.time;});ctx.strokeStyle=colors[i];ctx.lineWidth=1.8;ctx.stroke();ctx.fillStyle='#839087';ctx.fillText('-30s',0,h-3);ctx.fillText(paused?'정지':'현재',w-25,h-3);});setTimeout(draw,100);}poll();draw();

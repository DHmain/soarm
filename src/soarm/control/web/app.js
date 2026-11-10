// === 화면 데이터 흐름: 서버 JSON → 상태 변수 → DOM/캔버스 표시; 버튼 → HTTP 요청 → 갱신된 JSON ===
// $는 HTML id로 요소를 찾습니다. 관절 배열은 어깨부터 그리퍼까지 6개 순서로 표시합니다.
'use strict';
// 화면 요소 조회: id를 입력받아 document.getElementById의 DOM 요소를 반환합니다.
const $=id=>document.getElementById(id);
// 표시 설정: 배열의 인덱스 i가 서버 관절값 real[i]와 같은 관절을 가리킵니다.
const labels=['어깨 회전','어깨 들림','팔꿈치','손목 굽힘','손목 회전','그리퍼'];
// 상태 준비: 서버 응답, 요청 중 여부 또는 그래프 버퍼를 보관하여 렌더링/중복 요청 제어에 사용합니다.
let state=null,requesting=false;
// 반복을 풀어 읽기: 이름 배열에서 (이름, i)를 하나씩 받습니다 → HTML 카드를 생성합니다 → i를 붙인 id로 관절을 구분합니다 → 화면 컨테이너에 추가합니다.
labels.forEach((label,i)=>{const card=document.createElement('div');card.className='joint';card.innerHTML=`<div class="joint-label">0${i+1} / ${label}</div><div class="joint-value"><span id="joint-${i}">—</span><small>${i===5?'0–100':'deg'}</small></div><div class="joint-range" id="range-${i}">—</div>`;$('joints').appendChild(card);});
// 알림 출력: message를 안내 요소의 textContent로 전달하고 error에 따라 오류 스타일을 켭니다.
function notice(message,error=false){$('notice').textContent=message;$('notice').classList.toggle('error',error);}
// === 서버 상태 표시: 입력 s는 /api/status 또는 명령 응답 JSON; 최신 상태로 보관하고 연결·관절·버튼을 갱신합니다. ===
function render(s){
// ready는 연결과 피드백 유효성을 함께 확인합니다. every는 모든 토크 값이 1 또는 0인지 검사하여 on/off를 정합니다.
 state=s;const ready=s.connected&&s.feedback_fresh;const on=s.torque&&s.torque.every(v=>v===1);const off=s.torque&&s.torque.every(v=>v===0);
 $('floor-clearance-label').textContent=`경로 검사 · 바닥 추가 여유 ${s.floor_padding_mm.toFixed(1)}mm · 저속 이동`;
 $('mode').textContent=s.demo?'DEMO · 실제 모터 미연결':'USB 실기';$('connection').textContent=!s.connected?'연결 안 됨':s.feedback_fresh?'연결됨':'피드백 확인 필요';$('connection').classList.toggle('on',Boolean(ready));
 $('port').textContent=s.port||'Follower · USB 자동 식별';$('torque-status').textContent=!s.connected?'—':on?'ON':off?'OFF':'혼합 상태';$('torque-status').style.color=on?'#597433':'#8b958e';
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
 $('connect').disabled=s.connected||requesting;$('disconnect').disabled=!s.connected||s.busy||requesting;
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
 $('torque-on').disabled=!ready||s.busy||on||requesting;$('torque-off').disabled=!s.connected||Boolean(off);
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
 $('stop').disabled=!s.connected;$('phase').textContent=s.phase;$('progress').style.width=`${Math.max(0,Math.min(100,s.progress*100))}%`;
 $('freshness').textContent=!s.connected?'피드백 대기':s.feedback_fresh?'● 실시간 USB 피드백':'● 피드백 지연';
 labels.forEach((_,i)=>{$(`joint-${i}`).textContent=s.real?s.real[i].toFixed(2):'—';$(`range-${i}`).textContent=`범위 ${s.range_min[i].toFixed(1)} ~ ${s.range_max[i].toFixed(1)}`;});
// 저장 슬롯 반복: slot=1부터 3까지 증가시키며 각 자세의 상태와 이동/저장 버튼을 갱신합니다.
 for(let slot=1;slot<=3;slot++){
// 입력 s.poses[String(slot)]에서 저장 자세를 찾습니다. signature가 현재 장치 설정과 일치해야 valid가 참입니다.
  const pose=s.poses[String(slot)];const valid=pose&&pose.signature===s.signature;
  $(`badge-${slot}`).textContent=!pose?'비어 있음':valid?'저장됨':'다시 저장 필요';$(`badge-${slot}`).classList.toggle('saved-tag',Boolean(valid));
  $(`saved-${slot}`).textContent=pose?new Date(pose.saved_at).toLocaleString('ko-KR'):'아직 저장된 자세가 없습니다.';
// map을 풀어 읽기: 각 항목을 콜백에 전달합니다 → 반환한 값으로 새 배열을 만듭니다 → join이면 문자열로 합치고, ...이면 인자 목록으로 펼칩니다.
  $(`values-${slot}`).textContent=pose?pose.real.map((v,i)=>`${i+1}: ${v.toFixed(1)}`).join('  ·  '):'—';
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
  $(`move-${slot}`).disabled=!ready||!on||!valid||s.busy||requesting;
// 버튼 허용 조건: 연결·최신 피드백·이동 중 여부·요청 중 여부를 읽고 disabled 속성으로 조작 가능 상태를 표시합니다.
  $(`save-${slot}`).disabled=!ready||s.busy||requesting;$(`save-${slot}`).textContent=pose?'현재 자세로 덮어쓰기':'현재 자세 저장';
 }
// 표시 설정: 배열의 인덱스 i가 서버 관절값 real[i]와 같은 관절을 가리킵니다.
 const names={connect:'USB 연결',disconnect:'연결 종료',torque:'토크 변경',save_pose:'자세 저장',move_start:'이동 시작',move_complete:'이동 완료',move_stopped:'이동 중지',stop:'중지 요청'};
// map을 풀어 읽기: 각 항목을 콜백에 전달합니다 → 반환한 값으로 새 배열을 만듭니다 → join이면 문자열로 합치고, ...이면 인자 목록으로 펼칩니다.
 $('events').replaceChildren(...s.events.slice().reverse().map(e=>{const li=document.createElement('li');const time=document.createElement('time');time.textContent=new Date(e.at).toLocaleTimeString('ko-KR');li.append(time,document.createTextNode(`${names[e.action]||e.action}${e.slot?' · 자세 '+e.slot:''}${e.enabled!==undefined?' · '+(e.enabled?'ON':'OFF'):''}${e.error?' · '+e.error:''}`));return li;}));
 if(s.error)notice(s.error,true);
}
// === 명령 전송: path(요청 경로), body가 있으면 요청 자료를 받습니다. 요청 중 플래그 → POST → JSON 응답 표시 → finally에서 플래그 해제 순서입니다. ===
async function command(path,body={}){
 requesting=true;if(state)render(state);
// 요청 자료를 JSON으로 직렬화하여 서버에 POST합니다. 응답 JSON을 data로 받고 HTTP 실패는 예외로 보냅니다. 성공 data는 render로 전달합니다.
 try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Arm-Control':'local'},body:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw new Error(data.error||'요청 실패');render(data);notice(data.busy?'경로를 검사한 뒤 저속으로 이동합니다.':data.phase);}
// 오류 경로: 예외 메시지를 알림에 전달합니다. finally는 성공/실패 모두에서 실행되어 상태를 복구하거나 다음 갱신을 예약합니다.
 catch(e){notice(e.message,true);}finally{requesting=false;if(state)render(state);}
}
// === 클릭 입력: 이벤트 대상에서 button을 찾고 data-save/data-move/data-action을 API 경로와 본문으로 변환합니다. ===
document.addEventListener('click',event=>{
 const button=event.target.closest('button');if(!button||button.disabled)return;
 if(button.dataset.save){const slot=button.dataset.save;if(state.poses[slot]&&!confirm(`자세 ${slot}을 현재 실제 관절값으로 덮어쓸까요?`))return;command(`/api/poses/${slot}/save`);return;}
 if(button.dataset.move){command(`/api/poses/${button.dataset.move}/move`);return;}
 const action=button.dataset.action;
 if(action==='torque-on')command('/api/torque',{enabled:true});
 else if(action==='torque-off')command('/api/torque',{enabled:false});
 else if(action)command(`/api/${action}`);
});
// 오류 경로: 예외 메시지를 알림에 전달합니다. finally는 성공/실패 모두에서 실행되어 상태를 복구하거나 다음 갱신을 예약합니다.
// === 주기적 관측: 상태 API를 GET하고 JSON을 render에 전달합니다. setTimeout으로 완료 뒤 다음 요청을 예약합니다. ===
async function poll(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw new Error('서버 응답 오류');render(await r.json());}catch(e){notice('로컬 서버 연결이 끊겼습니다. 소프트웨어 화면은 비상정지 수단이 아닙니다.',true);if(state){state.feedback_fresh=false;render(state);}}finally{setTimeout(poll,500);}}
poll();

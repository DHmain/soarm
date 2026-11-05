'use strict';
const $=id=>document.getElementById(id);
const labels=['어깨 회전','어깨 들림','팔꿈치','손목 굽힘','손목 회전','그리퍼'];
let state=null,requesting=false;
labels.forEach((label,i)=>{const card=document.createElement('div');card.className='joint';card.innerHTML=`<div class="joint-label">0${i+1} / ${label}</div><div class="joint-value"><span id="joint-${i}">—</span><small>${i===5?'0–100':'deg'}</small></div><div class="joint-range" id="range-${i}">—</div>`;$('joints').appendChild(card);});
function notice(message,error=false){$('notice').textContent=message;$('notice').classList.toggle('error',error);}
function render(s){
 state=s;const ready=s.connected&&s.feedback_fresh;const on=s.torque&&s.torque.every(v=>v===1);const off=s.torque&&s.torque.every(v=>v===0);
 $('floor-clearance-label').textContent=`경로 검사 · 바닥 추가 여유 ${s.floor_padding_mm.toFixed(1)}mm · 저속 이동`;
 $('mode').textContent=s.demo?'DEMO · 실제 모터 미연결':'USB 실기';$('connection').textContent=!s.connected?'연결 안 됨':s.feedback_fresh?'연결됨':'피드백 확인 필요';$('connection').classList.toggle('on',Boolean(ready));
 $('port').textContent=s.port||'Follower · USB 자동 식별';$('torque-status').textContent=!s.connected?'—':on?'ON':off?'OFF':'혼합 상태';$('torque-status').style.color=on?'#597433':'#8b958e';
 $('connect').disabled=s.connected||requesting;$('disconnect').disabled=!s.connected||s.busy||requesting;
 $('torque-on').disabled=!ready||s.busy||on||requesting;$('torque-off').disabled=!s.connected||Boolean(off);
 $('stop').disabled=!s.connected;$('phase').textContent=s.phase;$('progress').style.width=`${Math.max(0,Math.min(100,s.progress*100))}%`;
 $('freshness').textContent=!s.connected?'피드백 대기':s.feedback_fresh?'● 실시간 USB 피드백':'● 피드백 지연';
 labels.forEach((_,i)=>{$(`joint-${i}`).textContent=s.real?s.real[i].toFixed(2):'—';$(`range-${i}`).textContent=`범위 ${s.range_min[i].toFixed(1)} ~ ${s.range_max[i].toFixed(1)}`;});
 for(let slot=1;slot<=3;slot++){
  const pose=s.poses[String(slot)];const valid=pose&&pose.signature===s.signature;
  $(`badge-${slot}`).textContent=!pose?'비어 있음':valid?'저장됨':'다시 저장 필요';$(`badge-${slot}`).classList.toggle('saved-tag',Boolean(valid));
  $(`saved-${slot}`).textContent=pose?new Date(pose.saved_at).toLocaleString('ko-KR'):'아직 저장된 자세가 없습니다.';
  $(`values-${slot}`).textContent=pose?pose.real.map((v,i)=>`${i+1}: ${v.toFixed(1)}`).join('  ·  '):'—';
  $(`move-${slot}`).disabled=!ready||!on||!valid||s.busy||requesting;
  $(`save-${slot}`).disabled=!ready||s.busy||requesting;$(`save-${slot}`).textContent=pose?'현재 자세로 덮어쓰기':'현재 자세 저장';
 }
 const names={connect:'USB 연결',disconnect:'연결 종료',torque:'토크 변경',save_pose:'자세 저장',move_start:'이동 시작',move_complete:'이동 완료',move_stopped:'이동 중지',stop:'중지 요청'};
 $('events').replaceChildren(...s.events.slice().reverse().map(e=>{const li=document.createElement('li');const time=document.createElement('time');time.textContent=new Date(e.at).toLocaleTimeString('ko-KR');li.append(time,document.createTextNode(`${names[e.action]||e.action}${e.slot?' · 자세 '+e.slot:''}${e.enabled!==undefined?' · '+(e.enabled?'ON':'OFF'):''}${e.error?' · '+e.error:''}`));return li;}));
 if(s.error)notice(s.error,true);
}
async function command(path,body={}){
 requesting=true;if(state)render(state);
 try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Arm-Control':'local'},body:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw new Error(data.error||'요청 실패');render(data);notice(data.busy?'경로를 검사한 뒤 저속으로 이동합니다.':data.phase);}
 catch(e){notice(e.message,true);}finally{requesting=false;if(state)render(state);}
}
document.addEventListener('click',event=>{
 const button=event.target.closest('button');if(!button||button.disabled)return;
 if(button.dataset.save){const slot=button.dataset.save;if(state.poses[slot]&&!confirm(`자세 ${slot}을 현재 실제 관절값으로 덮어쓸까요?`))return;command(`/api/poses/${slot}/save`);return;}
 if(button.dataset.move){command(`/api/poses/${button.dataset.move}/move`);return;}
 const action=button.dataset.action;
 if(action==='torque-on')command('/api/torque',{enabled:true});
 else if(action==='torque-off')command('/api/torque',{enabled:false});
 else if(action)command(`/api/${action}`);
});
async function poll(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw new Error('서버 응답 오류');render(await r.json());}catch(e){notice('로컬 서버 연결이 끊겼습니다. 소프트웨어 화면은 비상정지 수단이 아닙니다.',true);if(state){state.feedback_fresh=false;render(state);}}finally{setTimeout(poll,500);}}
poll();

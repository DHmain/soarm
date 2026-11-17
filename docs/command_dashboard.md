# 자연어 명령 웹 대시보드

왼쪽: 현재 MuJoCo 시뮬레이션 Front/Wrist 영상, 실제 Front/Wrist 카메라 미리보기.
오른쪽: 자연어 명령 대화창, 해석 결과, 동작 단계, 성공/실패 및 작업 중지.

## 실행

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
bash scripts/command_web.sh
```

브라우저에서 **http://127.0.0.1:8766** 접속. 기존 팔로워 자세 제어 웹(8765)과 독립된 서버이며 실제 모터 연결은 없다.

LLM은 로컬 Ollama가 필요하다. 준비 방법은 [language_commands.md](language_commands.md)를 참조한다.

```bash
bash scripts/command_web.sh --model qwen2.5:7b --port 8766
# 별도 Ollama 서버가 있으면 명시적으로 지정
bash scripts/command_web.sh --endpoint http://127.0.0.1:11434 --model <설치한-모델명>
```

1. 예시 버튼으로 명령을 채우거나 직접 `빨간 큐브를 바구니에 옮겨`를 입력한다.
2. Enter 또는 전송 버튼으로 보낸다. Shift+Enter는 줄바꿈이며 한글 조합 중 Enter는 전송하지 않는다.
3. `해석만 확인`을 선택하면 LLM 해석까지만 실행한다. 선택하지 않으면 해석 후 바로 시뮬레이션 동작을 실행한다.
4. 기존 영상 기반 VisionExpert가 CUDA YOLO와 시뮬레이션 RGB-D 관측으로 목표를 추정한다. ACT 정책 호출은 아니다.
5. 진행 단계와 마지막 렌더 시각, 결과를 확인한다. 작업은 한 번에 하나만 허용한다.
6. `작업 중지`는 시뮬레이션 물리 step/제어 tick에서 중단한다. LLM 응답 대기 중에는 응답/통신 타임아웃 이후 동작 진입을 차단한다. 실행 중인 통신 자체를 즉시 취소하지는 않는다.

현재 장면은 기존 받침대·빨간 큐브·파란 상자다. `바구니`는 파란 상자의 별칭이다. 실제 바구니 형상·녹색 큐브 인식 또는 실제 로봇 제어를 뜻하지 않는다. 명령 해석과 실제 작업 성공은 별개이며 성공 평가는 제어기에서만 수행한다.

## 실제 카메라

`장치 새로고침` 후 각 Front/Wrist 장치를 선택하고 `연결`한다. 권한 팝업을 허용하면 영상이 나타난다. 권한 허용 전에는 장치명이 일반 이름으로 보일 수 있으며 첫 연결 후 실제 이름을 다시 읽는다. `해제` 또는 페이지 종료 시 브라우저의 카메라 트랙을 종료한다. 두 칸에 같은 장치를 중복 연결하지 않는다.

USB 카메라는 브라우저가 실행되는 컴퓨터에 연결되어 있어야 한다. 이 영상은 서버/LLM에 업로드되지 않으며 시뮬레이션 제어 관측으로 사용하지 않는다. D435i를 선택하더라도 이 화면은 브라우저 RGB 영상만 표시하고 SDK 깊이 정합·외부 보정은 수행하지 않는다.

## 구조와 기록

- `src/soarm/language/dashboard.py`: 단일 작업 worker, LLM 해석·작업 검증, MuJoCo/GL 소유, 프레임·상태·중지 이벤트.
- `src/soarm/language/web_server.py`: localhost 전용 HTTP API, 동일 출처 요청 검사, 정적 웹 자산.
- `src/soarm/language/web/`: 레이아웃·대화·브라우저 카메라 처리.
- `scripts/command_web.sh`: 환경 활성화와 서버 실행.
- `artifacts/language/web/<timestamp>/report.json`: 원문·해석·제어 결과 또는 오류. 테스트 fixture 결과와 실제 실행 결과를 구분한다.

시뮬레이션은 서버 worker가 소유하며 프레임 요청은 이미 렌더한 JPEG만 읽는다. 렌더링과 물리 상태를 HTTP 스레드에서 동시에 접근하지 않는다. 기존 수직 하강/상승·IK 분기·특이점·충돌 가드를 유지한다. 실패 시 좌표 정답이나 CPU 검출기로 대체하지 않는다. 마지막 프레임은 대기 중 정지 화면이며 wall-clock 실시간 로봇 동작을 보장하지 않는다.

## 2026-11-17 검증 범위

`artifacts/language/2026-11-17-dashboard/`:

- `tests.txt`: 언어 해석·작업 worker·HTTP 통합 테스트 12개 통과. 제어 성공 테스트는 명시적 fake view이며 실물/물리 성공 근거가 아니다.
- `preview-status.json`, `front.jpg`, `wrist.jpg`: 실제 MuJoCo 초기 장면 렌더링과 HTTP 수신 확인.
- `browser-checks.json`: 설치된 Chrome에서 좌우 배치, 실제 렌더 프레임 표시, Front/Wrist 전환, 명령 전송/실패 표시, 테스트용 카메라 연결·해제, 모바일 넘침 없음 확인. 미처리 JavaScript 오류 0개.
- `dashboard.png`, `desktop-interaction.png`, `mobile.png`: 브라우저 캡처.

Ollama 서버 미연결로 실제 LLM 응답 및 자연어 → 영상 기반 물리 투입 전체 성공은 미검증이다. 실제 USB 카메라 영상도 미검증이며 Chrome 합성 카메라만으로 UI를 검사했다. 학습 단계 V01–V10 및 기존 ACT rollout 검증 상태는 바뀌지 않는다.

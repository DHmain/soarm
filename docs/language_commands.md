# 자연어로 시뮬레이션 작업 실행

LLM(Ollama) → 엄격한 작업 JSON 검사 → 기존 VisionExpert → 영상 인식 및 guarded 파지/이동/투입.
LLM은 좌표·관절 명령·코드를 생성하지 않는다. 현재 구현은 ACT 정책 실행이 아니라 기존 영상 기반 교사 제어기를 호출한다.

현재 장면의 빨간 큐브와 파란 상자만 지원한다. `바구니`는 이 시뮬레이션 상자의 별칭이며, 실제 녹색 큐브·타공 바구니 인식 지원을 뜻하지 않는다.

로컬 Ollama를 별도로 설치하고 서버를 시작한 후 한국어 해석이 가능한 모델을 준비한다. 기본 모델은 `qwen2.5:7b`이며 `--model`로 변경한다. LLM과 YOLO가 GPU 메모리를 함께 사용하므로 실행 환경에서 동시 사용 가능 여부를 확인해야 한다.

```bash
ollama serve
# 다른 터미널, 최초 한 번 모델 다운로드
ollama pull qwen2.5:7b
```

GPU가 보이는 터미널에서:

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
# LLM 해석만 확인
bash scripts/run_command.sh '빨간 큐브를 바구니에 옮겨' --plan-only
# 해석 후 곧바로 시뮬레이션 실행
bash scripts/run_command.sh '빨간 큐브를 바구니에 옮겨'
# 한 명령을 대화형으로 입력
bash scripts/run_command.sh
```

`--endpoint http://127.0.0.1:11434`로 Ollama 서버를 지정한다. `SOARM_LLM_ENDPOINT`, `SOARM_LLM_MODEL` 환경 변수도 지원한다. 원격 endpoint를 지정하면 명령 텍스트가 해당 서버로 전송된다.

예상 해석:

```json
{"action":"pick_place","object":"red_cube","destination":"basket","reason":"빨간 큐브를 현재 장면의 바구니로 이동"}
```

`빨간 큐브를 집어 올려`는 `grasp` 작업이다. 지원하지 않는 색·대상·목적지와 모호한 명령은 LLM에 거부하도록 지시하고, JSON 구조와 허용 작업 조합을 Python에서 재검증한다. LLM의 의미 해석 자체가 항상 정확하다고 보장하지는 않는다. 관측 유실, CUDA 불가, 충돌·특이점·IK 분기 위반은 기존 제어기에서 실패로 중단한다. 실제 로봇 IO 경로는 없다.

실행마다 원문·모델·해석·동작 결과 또는 실패 사유가 `artifacts/language/<timestamp>/report.json`에 저장된다. 실패 시 exit code 1, 계획 확인 또는 동작 성공 시 0이다. 성공은 제어기의 평가 결과로만 기록한다.

2026-11-17 검증: 작업/거부/잘못된 JSON/통신 계약 단위 테스트 4개 통과. 실제 로컬 서버 연결은 Connection refused로 실패했다. 새 LLM 해석 및 자연어에서 물리 투입까지의 전체 성공은 아직 미검증이다.

API 근거: https://docs.ollama.com/api/chat (JSON schema format, stream=false).

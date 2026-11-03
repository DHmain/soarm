# SO-101 MuJoCo 실습

실행 코드는 `scripts/`, 원본 진행 요약은 `docs/`, 환경 기록은 `environment/`, 실행 결과는 `artifacts/`에 저장합니다. `SO-ARM100/`은 원본 모델 디렉토리입니다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
python scripts/inspect_robot.py
# 액추에이터 설정 확인 후 GUI 환경에서 실행
python scripts/control_robot.py
```

Codex는 `AGENTS.md` → `context/state.json` 순으로 맥락을 읽습니다. 이전 경로와 새 경로의 대응은 `context/migration.json`에 있습니다. 원본 요약의 실행 경로는 이동 전 기준입니다.

고정 위치 큐브 파지·이동 검증 후 두 카메라·상자 장면과 YOLO용 합성 이미지 600장을 준비했습니다. 일반 터미널에서는 CUDA·공식 YOLO 설치가 확인됐습니다. GPU 학습 시작 명령은 `bash scripts/train_simulation.sh`이며, [실행 안내](docs/simulation_training_run.md)를 참조하세요. 아직 학습된 YOLO/ACT checkpoint와 행동 에피소드는 없습니다.

Pick & Place 준비 검사: `python scripts/preflight_pick_place.py --repeats 3`. 카메라 이미지 생성: `python scripts/preview_scene.py`. 고정 위치 물리 파지·이동·놓기와 리셋을 검증했으며 에피소드 수집은 시작하지 않았습니다. 구현 가정과 검증 범위는 `docs/preflight.md`를 참조하세요.

학습 절차: [두 카메라 기반 YOLO·ACT 학습](docs/vision_training_workflow.md). Codex는 `context/training_plan.json`의 V01–V10 단계 상태와 검증 근거를 함께 갱신합니다. 이 문서 작성으로 데이터 수집이나 학습을 시작하지 않습니다.

실행 순서·입력값: [학습 명령 안내](docs/training_commands.md). 학습 구현은 `src/soarm/training/`에 있습니다. YOLO 학습과 ACT 학습은 별도이며 ACT는 검증된 행동 데이터셋이 필요합니다.

3D 위치 추정: [구현·검증 및 실행 안내](docs/position_estimation.md). 정지 RGB-D 장면의 캐시 YOLO 검출 replay 검증을 통과했습니다. live GPU 재검증과 영상 기반 구동은 별도 단계입니다.

영상 기반 제어·수집: [실행 안내](docs/simulation_collection.md). 일반 GPU 터미널에서 `bash scripts/collect_simulation.sh --episodes 10`을 실행하면 live 검증을 통과한 경우에만 성공 시연을 저장합니다. 현재 제어 기계 시험과 기록 API 시험만 완료했으며 실제 live 시뮬레이션 에피소드는 아직 생성하지 않았습니다.

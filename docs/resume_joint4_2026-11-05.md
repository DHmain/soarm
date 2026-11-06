# 최신 세션 인계 — 4번 관절 재보정 후

> **2026-11-06 최신 상황:** 사용자 보고로 follower 암만 다시 사용 가능하며 leader는 없다. 이전 반납/시뮬레이션 전용 안내보다 이 상황을 우선한다. `my_follower_arm`은 USB serial `5B14111556`으로 식별하고, wrist 카메라의 과거 인덱스 2는 재확인한다. 현재 에이전트에서는 장치 노드가 보이지 않아 실제 연결·토크는 미검증이다. 중단점은 refit1234 독립 검증 0개 상태. 근거: `artifacts/checkpoints/20261106_follower_only_resume.json`.

> **후속 상황: 사용자가 로봇을 반납했다. 현재는 시뮬레이터와 저장 데이터만 사용한다.** 아래 USB 독립 검증·추가 실측 절차는 로봇 재확보 시의 절차로 보류한다. 지금 가능한 다음 작업은 새4번 후보를 실험 장면에 명시적으로 적용하고 바닥 접촉을 재투영한 뒤 가상 경로를 재검증하는 것이다. 새 독립 실측0개 상태는 유지한다. 최신 문서 지도와 첫 실행은 [루트README](../README.md), 세부 명령은 [src](../src/README.md)·[scripts](../scripts/README.md) 매뉴얼을 따른다.

## 시작 규칙

동일 작업 폴더 `/home/ssafy/robotics/soarm_mujoco`에서 `context/state.json`을 먼저 읽고 이 문서를 따른다. 매 새 셸에서 반드시 다음을 실행한다.

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
```

`SO-ARM100/` 및 내부 Git은 수정하지 않는다. 현재 인계는 저장 요청이며 작업을 일시정지했다는 뜻은 아니다. 새 세션에서도 사용자 측정과 연결 상태에 맞춰 진행한다. 과거 구동 승인을 새 매핑의 자동 실행 승인으로 해석하지 않는다.

## 지금 이어갈 정확한 단계

**4번 wrist_flex 재보정 5개 완료 → 새 후보 적용·사용자 육안 추종 확인 → 독립 검증 3개 이상을 새로 캡처할 차례.** 새 독립 검증 파일은 현재 0개다. 사용자가 “관절의 위치는 맞다”, “자세는 잘 따라감”이라고 확인했지만 이를 별도 수치 검증 통과로 바꾸지 않는다.

| 항목 | 파일 / 상태 |
|---|---|
| 4번 원본 5개 | `artifacts/control/recalibration_joint4_20261105_v1.json` |
| 계산에 쓴 불변 복사 | `artifacts/control/recalibration_joint4_20261105_v1_fit_snapshot.json` |
| 최신 표시 후보 | `artifacts/control/2026-11-05-display-mapping-refit1234.json` |
| 미검증 제어 초안 | `context/sim_to_real_mapping_refit1234.draft.json` |
| 결과 요약 | `artifacts/control/2026-11-05-joint4-refit-summary.json` |
| 독립 검증 0개 | `artifacts/control/independent_validation_refit1234_20261105_v1.json` |
| 종료된 검증 뷰어 보고서 | `artifacts/control/independent_validation_refit1234_20261105_v1_viewer.json` |

4번만 교체했고 1·2·3·5·6번 계수는 기존 후보와 동일하다. 새 공식은 `sim_deg = 1.007856424393798 * real_deg - 0.29442567381748835`. 실측 범위 −91.9560~+86.5055°, fit 최대 오차 0.3979°, leave-one-out 최대 0.9785°다. Leave-one-out는 독립 검증이 아니다. 사용자가 최소·최대에 이미 약 3° 여유를 두었다고 설명했으므로 범위를 추가 확장하지 않았다. 5개 중 일부 가상 수정의 순변화가 0인 것은 이전 표시와 이미 일치했던 육안 확인이며 독립 각도 계측이 아니다.

## USB와 뷰어의 실제 상태

Follower serial `5B14111556` (이전 `/dev/ttyACM1`), ID `my_follower_arm`. Leader serial `5B14111663`은 이번 작업에 연결할 필요 없다. 안정적인 follower 경로는 `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14111556-if00`다. 캐시는 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower_arm.json`.

검증 뷰어는 실행 당시 cache/motor 일치, 6개 토크 OFF를 확인했고 위치·토크 쓰기 0회였다. 이후 `Present_Position` sync read에 응답이 없어 종료됐다. **현재 USB 연결과 현재 토크 상태는 재확인 전 미상**이다. 새 세션의 도구 session ID로 과거 프로세스를 제어할 수 있다고 가정하지 말고, 포트를 쓰는 실제 프로세스를 확인해 중복 연결을 피한다. 웹 서버는 사용자 요청으로 중지 상태를 유지한다.

마지막 피드백은 여러 다른 관절이 측정 범위 밖이며 그리퍼는 모델 한계 밖이었다. 캡처 전에 실물 팔을 받치고 기존 검증 범위 안의 자세로 옮긴다. 다른 관절 범위를 임의로 넓히거나 값 clipping으로 통과시키지 않는다. 종료 보고서의 마지막 좌표는 현재 자세가 아니다.

## 재개 명령과 조작

연결/포트 점유를 먼저 확인한다. 읽기 전용 뷰어는 토크 ON이면 거부하며 자동 OFF하지 않는다. GUI/USB에는 호스트 접근 권한이 필요할 수 있다. `--execute`는 넣지 않는다. 기존 파일은 덮어쓸 수 없으므로 새 파일명 `v2`를 사용한다. v2도 이미 존재하면 다음 번호를 선택한다.

```bash
python -u scripts/teleop_mujoco.py \
  --follower-only \
  --follower-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14111556-if00 \
  --display-candidate artifacts/control/2026-11-05-display-mapping-refit1234.json \
  --bare-fingers --independent-validation \
  --pose-pairs artifacts/control/independent_validation_refit1234_20261105_v2.json \
  --report artifacts/control/independent_validation_refit1234_20261105_v2_viewer.json
```

1. 4번을 대략 −85°, 0°, +83~85°의 서로 다른 자세에서 측정한다. 실제 간섭 없는 편안한 범위를 우선한다. 보정에 쓴 5개와 다른 새 자세여야 한다.
2. 팔을 정지시켜 `C`로 고정한다. `1`~`6` 각각 선택하고 육안 확인 후 `F9`; 차이가 있으면 `F7/F8`로 가상 관절을 조정한 뒤 `F9`.
3. 6개 모두 확인한 뒤 Enter로 저장한다. 실제 팔이 움직였다면 C부터 다시 한다. Q는 기본 뷰어 카메라 표시와 충돌하므로 조정키로 쓰지 않는다.
4. 검증기는 전체 자세 3개 이상과 각 관절 실측 span ≥5단위를 요구한다. 4번만 움직여 다른 관절 span이 부족하면 4번 결과와 전체 결과를 구분하고 필요한 독립 자세를 추가한다. 1·2·3·5·6번도 기존 측정 범위 안에서 조금씩 바꿔야 전체 검증을 통과할 수 있다.

검증 예시(3개 이상 저장 후 새 출력 파일명 사용):

```bash
PYTHONPATH=src python -m soarm.control.validate_mapping_poses \
  --mapping context/sim_to_real_mapping_refit1234.draft.json \
  --poses artifacts/control/independent_validation_refit1234_20261105_v2.json \
  --output artifacts/control/independent_validation_refit1234_result_v2.json
```

## 검증 이후 남은 작업

새 후보를 기존 실행 프로필에 자동 승격하지 않는다. `context/floor_plane_refit123.json`은 **이전 refit123 후보 해시에 묶여 있다.** 4번 계수가 바뀌었으므로 기존 4개 접촉 자세를 새 매핑으로 재투영해 새 평면을 만들고, 장면 등록과 독립 오차를 확인한 뒤 제어 프로필에 바인딩한다. 해시만 교체해 통과시키지 않는다. 평면 추가 여유는 사용자 요청으로 **0mm**이며 5mm로 복원하지 않는다. 원본 평면·접촉·이전 후보는 보존한다.

그다음 새 매핑/새 평면으로 격리된 RealConditionTeacher의 접근→수직 하강→닫기→수직 상승→상자 투입을 재검사한다. 현재 구현은 이전 후보/평면 경로를 사용하므로 새 후보로 실험하려면 명시적으로 적용 경로를 추가·변경하고 근거를 남겨야 한다. 기존 성공50개 데이터/장면을 덮어쓰지 않는다.

## 이번 세션에서 보존할 주요 진행

- 실물 고정대 100×100×10mm, 그리퍼에는 추가 패드 없음. 실험 모델에 반영했으나 실제 TCP·접촉·카메라 보정은 미완료다.
- 바닥 추가 5mm 제거 완료. `context/floor_plane.json`, `context/floor_plane_refit123.json`의 padding=0. 평면 방정식과 침범 거부는 유지. 백업은 `artifacts/control/floor_padding_removed_20261105_152230/`.
- [0mm 경로 검증](zero_padding_review_2026-11-05.md): 이전 범위로156개 끝점 중2개 가능. 원래 X220mm 저접근은 상자 충돌; X200mm 접근·하강·닫기는 통과(최소바닥2.468mm, 하강XY오차0.659mm), Z65mm 상승은 IK 거부. 성공 집기0, 새 시연0, 관련 회귀14개 통과. **이 결과는 새 4번 보정 적용 전**이다.
- 이전 실제 pan10° 왕복 시험은 피드백상 약9.375° 움직임 확인 후 사용자 요청으로 토크 OFF. 해당 근거 `artifacts/control/short_motor_test_20261105_143026.json`, `artifacts/control/torque_off_20261105_143211.json`. 이는 새 보정 전체 작업 경로 검증이 아니다.
- 로컬 USB 웹 조종기 구현, 토크/3개 자세 저장 및 호출 기능과 모의 검사 완료. 실제 웹 자세 이동은 미검증. 서버는 닫혀 있음. 사용법 `FOLLOWER_WEB_GUIDE.md`. 매핑/평면 변경 시 저장 자세 signature가 바뀌므로 재저장 필요.
- 실물 참고 데이터 `so101_task001_20261104_111247`: 50episode/18044state, 두 영상36088프레임 전체 디코딩·구조 확인. 과거 보정 기준 불명이라 숫자를 현재 각도로 단정할 수 없다. [오프라인 보고서](sim_to_real_offline_report_2026-11-05.md)의 5mm 조건은 역사적 실험이다.
- 기존 padded teacher50개와 P04 1개 전과정/복귀·양카메라 검증은 보존. 현재 bare-finger 조건의 성공 시연이나 실시간 비전 제어 성공을 의미하지 않는다.
- YOLO 과거 CUDA 학습은 완료, ACT는 CLI 구현 상태로 미학습. V05/V06 실시간 시각 제어·기록 gate는 미완료. front는 그리퍼/큐브/상자의 상대XY 정렬, wrist는 파지 정밀 보정. 카메라는 5번 아래 gripper에 부착. 학생에 simulator truth를 넣지 않는다.

동일 디렉터리의 새 세션에서는 파일을 그대로 사용할 수 있다. 다른 PC/새 clone으로 옮길 때는 미커밋 소스·context·문서뿐 아니라 ignored 데이터/가중치와 캐시도 별도 복구해야 한다. 이 저장 요청에서 commit/push나 외부 업로드는 하지 않았다.

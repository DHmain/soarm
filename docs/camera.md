## 시작 전 준비

> 새 터미널을 열 때마다 **Miniforge를 먼저 활성화(`source ~/miniforge3/bin/activate`)** 한 뒤 `lerobot` 환경을 켭니다.
> 

> USB 카메라 2대와 거치대를 준비합니다. 로봇 제어 프로그램과 카메라를 사용하는 다른 프로그램은 모두 종료합니다.
> 

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
mkdir -p ~/ssafy_results/DAY2
cd ~/ssafy_results/DAY2
```

---

## A. 카메라 배치

### A-1. Top 카메라 배치

> 물체의 시작 위치, 목표 상자, 이동 경로가 **한 화면에 모두** 보이도록 작업 공간 위쪽에 고정합니다.
> 

### A-2. Arm 카메라 배치

> 그리퍼 끝과 물체가 함께 보이도록 팔로워 손목에 고정합니다. 그리퍼를 여닫으며 가림과 초점을 확인합니다.
> 

### A-3. 거치대·케이블 고정

> 로봇이 정지한 상태에서 설치하고, 거치대와 케이블이 관절의 움직임을 방해하지 않는지 손으로 천천히 움직여 확인합니다.
> 

---

## B. 장치 탐색과 지원 설정 확인

### B-1. 카메라 탐색과 캡처

> 카메라 두 대를 동시에 탐색하면 USB 대역폭 부족으로 하나가 실패할 수 있습니다. 그래서 **한 대씩** 탐색합니다.
💡 항상 한 대는 꽂아 둔 채로 다른 한 대만 뽑았다 꽂아야 번호가 바뀌지 않습니다.
> 

**① 두 카메라를 Top → Arm 순서로 허브에 꽂고 번호 확인**

```bash
ls /dev/video*
```

> `/dev/video0`(Top)과 `/dev/video2`(Arm)가 보이면 정상입니다.
> 

**② Arm 카메라를 뽑고 탐색 → 0번 사진 저장**

```bash
lerobot-find-cameras opencv
```

**③ Arm 카메라를 같은 자리에 다시 꽂고, Top 카메라를 뽑고 탐색 → 2번 사진 저장**

```bash
lerobot-find-cameras opencv
```

**④ Top 카메라를 같은 자리에 다시 꽂고 사진 확인**

```bash
ls /dev/video*
ls outputs/captured_images/
```

> 사진 파일 이름의 번호(`video0`, `video2`)를 보고 어느 카메라인지 확인합니다.
0번이 Top 카메라, 2번이 Arm 카메라 화면이어야 합니다.
> 

### B-2. 장치 목록과 지원 포맷 확인

```bash
ls /dev/video*
v4l2-ctl --list-devices
```

> 아래 `/dev/video0`, `/dev/video2`는 예시입니다. B-1에서 확인한 실제 장치 번호로 바꿉니다.
> 

```bash
v4l2-ctl -d /dev/video0 --list-formats-ext | tee cam_top_formats.txt
v4l2-ctl -d /dev/video2 --list-formats-ext | tee cam_arm_formats.txt
```

### B-3. 640×480, 30fps 지원 확인

```bash
grep -A3 "640x480" cam_top_formats.txt
grep -A3 "640x480" cam_arm_formats.txt
```

> `Size: Discrete 640x480` 아래에 `30.000 fps`가 보이면 지원합니다. 지원하지 않으면 강사와 사용할 설정을 정하고 이후 실습에도 같은 값을 사용합니다.
> 

---

## C. 연결 정보 정리

### C-1. 카메라 정보 표

| 역할 | 장치 인덱스 | 장치 경로 | 해상도 | fps | 캡처 파일 경로 |
| --- | --- | --- | --- | --- | --- |
| Top (`front`) |  | `/dev/video_` |  |  |  |
| Arm (`wrist`) |  | `/dev/video_` |  |  |  |

### C-2. 설명 작성

교안 질문: **“이후 명령에서 Top은 `front`, Arm은 `wrist`라는 키를 사용합니다. 이 키와 실제 장치 번호의 차이를 설명하세요.”**

내 답변:

```
________________________________________________________________________
```

### C-3. 설명 작성

교안 질문: **“재연결 후 이전 인덱스를 그대로 사용하면 생길 수 있는 문제를 설명하세요.”**

내 답변:

```
________________________________________________________________________
```

---

**제출물:** ① 두 시점의 캡처(`outputs/captured_images/`) ② 지원 설정 확인 결과(`cam_top_formats.txt`, `cam_arm_formats.txt`) ③ C-1 카메라 정보 표

**통과 기준:** Top·Arm 카메라의 실제 인덱스가 캡처로 구분되고, 사용할 해상도·fps가 확인됩니다.

- [ ]  위 3가지 제출물을 모두 준비했다.
- [ ]  Top·Arm 캡처가 서로 다른 시점을 보여 준다.
## 시작 전 준비

> 새 터미널을 열 때마다 **Miniforge를 먼저 활성화(`source ~/miniforge3/bin/activate`)** 한 뒤 `lerobot` 환경을 켭니다.
> 

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/ssafy_results/DAY2
```

---

## A. 실행 준비

### A-1. 포트·카메라 확인과 시작 자세 정렬

```bash
ls /dev/ttyACM*
ls /dev/video*
```

> 두 팔의 시작 자세를 비슷하게 맞추고 작업 공간을 비웁니다.
> 

### A-2. 카메라 연동 텔레오퍼레이션 실행

> 포트(`/dev/ttyACM0·1`)와 카메라 인덱스(`0`, `2`)는 DAY1-03, DAY2-01에서 확인한 실제 값으로 바꿉니다.
> 

```bash
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm \
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=my_leader_arm \
    --display_data=true
```

---

## B. 실시간 관측

### B-1. 두 영상 시점 확인

> Rerun Viewer 창에서 `front`는 작업 공간 전체, `wrist`는 그리퍼 주변을 보여 주는지 확인합니다.
> 

### B-2. 관절 상태와 행동 명령 관찰

> 관절을 하나씩 작은 범위에서 움직이고 그리퍼를 여닫으며, 영상과 `observation`(현재 상태)·`action`(행동 명령) 그래프의 변화를 비교합니다.
> 

### B-3. 작업 동작 중 가림 확인

> 물체 접근 → 잡기 → 들어 올리기 → 놓기 동작을 해 보며 가림과 화면 밖 이탈을 확인합니다. 카메라 배치를 바꿀 때는 `Ctrl + C`로 제어를 종료한 뒤 조정합니다.
> 

---

## C. 결과 설명

### C-1. 관찰 기록

| 동작 | front 관찰 | wrist 관찰 | 문제 및 조치 |
| --- | --- | --- | --- |
| 접근 |  |  |  |
| 잡기 |  |  |  |
| 들어 올리기 |  |  |  |
| 놓기 |  |  |  |

### C-2. 설명 작성

교안 질문: **“`display_data=false`의 의미와, 실제 데이터셋 기록에 필요한 별도 명령을 설명하세요.”**

내 답변:

```
________________________________________________________________________
```

> 관측을 마치면 두 팔을 안정적인 자세로 되돌린 뒤 `Ctrl + C`로 정상 종료합니다.
> 

---

**제출물:** ① 실행 명령 ② 두 영상과 관절 데이터 화면(캡처) ③ C-1 관찰 기록

**통과 기준:** 두 카메라가 서로 다른 올바른 시점을 보여 주고, 영상·상태·행동 명령의 변화를 구분해 기록합니다.

- [ ]  위 3가지 제출물을 모두 준비했다.
- [ ]  제어를 정상 종료했다.
## 시작 전 준비

> 새 터미널을 열 때마다 **Miniforge를 먼저 활성화(`source ~/miniforge3/bin/activate`)** 한 뒤 `lerobot` 환경을 켭니다.
> 

> 공과 상자를 준비합니다. 카메라·조명·상자 배치는 기록하는 동안 바꾸지 않습니다.
> 

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/ssafy_results/DAY2
```

---

## A. 기록 설정

### A-1·A-2·A-3. 기록 명령 구성

> 포트와 카메라 인덱스는 실제 값으로 바꿉니다. 이번 실습은 **로컬에만 저장**합니다(`push_to_hub=false`).
> 

```bash
lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm \
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=my_leader_arm \
    --display_data=true \
    --dataset.repo_id=ssafy_task/so101_task001 \
    --dataset.num_episodes=5 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=10 \
    --dataset.fps=30 \
    --dataset.single_task="Pick up the ball and place it into the box" \
    --dataset.push_to_hub=false \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2
```

---

## B. 시범 기록

### B-1. 시범 동작

> 물체 접근 → 정렬 → 잡기 → 들어 올리기 → 상자로 이동 → 놓기 순서로 시범을 보입니다.
> 

### B-2. 기록 구간·초기화 구간과 키보드 조작

> 기록 30초 → 초기화 10초가 반복됩니다. 초기화 구간에 공을 다시 놓습니다.
> 

| 키 | 동작 |
| --- | --- |
| `→` | 현재 에피소드 조기 종료·저장 후 다음 진행 |
| `←` | 현재 에피소드 취소 후 다시 기록 (실패한 시도) |
| `ESC` | 기록 전체 종료 |

### B-3. 시작 위치 변화

> 카메라·조명·상자는 그대로 두고 **공 시작 위치만** 작업 가능한 범위 안에서 조금씩 바꿉니다.
> 

---

## C. 저장 확인

### C-1. 실제 repo_id와 저장 경로 확인

```bash
ls ~/.cache/huggingface/lerobot/ssafy_task/
```

> 지정한 이름 뒤에 **기록 시작 시각(타임스탬프)** 이 붙어 저장됩니다. (예: `so101_task001_20261012_101500`)
> 

### C-2. 타임스탬프 저장

> `20261012_101500`을 C-1에서 확인한 **실제 타임스탬프**로 바꿔 실행합니다. 이 값(`TS`)을 DAY2-04 이후 모든 실습의 시작 전 준비에서 다시 사용하므로 기록해 둡니다.
> 

```bash
export TS=20261012_101500
export DATA_ID=ssafy_task/so101_task001_$TS
export DATA_ROOT=$HOME/.cache/huggingface/lerobot/$DATA_ID
ls $DATA_ROOT
```

### C-3. 에피소드 수·fps·feature 확인

```bash
lerobot-edit-dataset \
    --repo_id $DATA_ID \
    --operation.type info \
    --operation.show_features true | tee dataset_info_5ep.txt
```

> `Total episode: 5`, `FPS: 30`, 그리고 Features에 `observation.images.front`, `observation.images.wrist`, `observation.state`, `action`이 있는지 확인합니다.
> 

---

**제출물:** ① 기록 명령 ② 실제 repo_id·저장 경로 ③ 에피소드 5개 저장 확인(`dataset_info_5ep.txt`)

**통과 기준:** 로컬 데이터셋에 에피소드 5개가 저장되고, front·wrist 영상과 상태·행동 feature가 확인됩니다.

- [ ]  위 3가지 제출물을 모두 준비했다.
- [ ]  실제 타임스탬프를 기록했다: `TS=_______________`

## 시작 전 준비

> 새 터미널을 열 때마다 **Miniforge를 먼저 활성화(`source ~/miniforge3/bin/activate`)** 한 뒤 `lerobot` 환경을 켭니다.
> 

> DAY2-03과 같은 카메라 배치·조명·작업 설명을 유지합니다.
> 

```bash
source ~/miniforge3/bin/activate
conda activate lerobot
cd ~/ssafy_results/DAY2
export TS=20261012_101500
export DATA_ID=ssafy_task/so101_task001_$TS
export DATA_ROOT=$HOME/.cache/huggingface/lerobot/$DATA_ID
```

> `TS=20261012_101500`은 DAY2-03에서 확인한 **실제 타임스탬프**로 바꿉니다. 이후 명령은 `$DATA_ID`, `$DATA_ROOT`를 그대로 사용하므로 다시 바꿀 필요가 없습니다. (새 터미널을 열면 위 명령을 다시 실행)
> 

---

## A. 기존 기록 확인

### A-1. 실제 repo_id·저장 경로·기존 에피소드 수

```bash
ls ~/.cache/huggingface/lerobot/ssafy_task/
lerobot-edit-dataset \
    --repo_id $DATA_ID \
    --operation.type info \
    --operation.show_features true | tee dataset_info_before.txt
```

### A-2. 기존 카메라 설정과 현재 시점 비교

> `dataset_info_before.txt`에서 `observation.images.front`·`wrist`의 해상도(480×640)와 fps(30)를 확인하고, 현재 카메라가 DAY2-03과 같은 시점을 보는지 확인합니다.
> 

---

## B. 추가 수집

### B-1·B-2. resume 기록 명령

> `--resume=true`를 추가하고, `--dataset.repo_id`에 **타임스탬프가 붙은 실제 이름**(`$DATA_ID`), `--dataset.root`에 **실제 저장 폴더**(`$DATA_ROOT`)를 지정합니다. resume은 저장 폴더(`--dataset.root`)를 직접 지정해야 오류 없이 이어서 기록됩니다. `num_episodes=15`는 이번 실행에서 **추가할** 개수입니다.
> 

```bash
lerobot-record \
    --resume=true \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm \
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=my_leader_arm \
    --display_data=true \
    --dataset.repo_id=$DATA_ID \
    --dataset.root="$DATA_ROOT" \
    --dataset.num_episodes=15 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=10 \
    --dataset.fps=30 \
    --dataset.single_task="Pick up the ball and place it into the box" \
    --dataset.push_to_hub=false \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2
```

### B-3. 시작 위치를 바꾼 성공 시범 추가

> 공 시작 위치를 조금씩 바꿔 가며 기록합니다. 실패하면 `←`로 취소 후 다시 기록합니다.
> 

---

## C. 누적 결과 확인

### C-1·C-2. 기록 후 개수 확인

```bash
lerobot-edit-dataset \
    --repo_id $DATA_ID \
    --operation.type info | tee dataset_info_after.txt
```

| 기존 개수 | 추가 저장 개수 | 누적 개수 | 5 + 15 = 20 일치 (O/X) |
| --- | --- | --- | --- |
|  |  |  |  |

```bash
ls ~/.cache/huggingface/lerobot/ssafy_task/
```

> 새 타임스탬프 폴더가 생기지 않고 **기존 폴더 하나**만 있어야 기존 데이터에 추가된 것입니다.
> 

### C-3. 설명 작성

교안 질문: **“기본 이름으로 신규 기록하는 경우와 resume으로 기존 이름에 추가하는 경우의 차이를 확인하세요.”**

내 답변:

```
________________________________________________________________________
```

---

**제출물:** ① 추가 수집 명령 ② 기록 전후 메타데이터(`dataset_info_before.txt`, `dataset_info_after.txt`) ③ 실제 repo_id

**통과 기준:** 동일 데이터셋의 기존 기록을 유지하며 추가 시범 15개를 저장합니다. (누적 20개)

- [ ]  위 3가지 제출물을 모두 준비했다.
- [ ]  `dataset_info_after.txt`에 `Total episode: 20`이 나온다.
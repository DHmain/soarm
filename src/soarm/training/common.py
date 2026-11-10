# === 파일 역할: 데이터 준비·학습 실행·평가 및 실행 조건 검사 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Workspace paths and local package setup shared by training CLIs."""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import os
from pathlib import Path
import sys

# 값 준비/갱신: Path, __file__ → ROOT. 다음 사용: sys.path.insert(0, str(ROOT / '.deps')) 에 전달됩니다.
ROOT = Path(__file__).resolve().parents[3]
# 계산 순서: ROOT 와 '.deps' → 나눕니다.
sys.path.insert(0, str(ROOT / '.deps'))
# 계산 순서: ROOT 와 'artifacts/environment/ultralytics' → 나눕니다.
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'artifacts/environment/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('WANDB_MODE', 'disabled')


# === 처리 단위: require_cuda ===
# 입력: 매개변수 없음; 함수 본문의 전역 설정·외부 자원을 참조합니다.
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): src/soarm/control/validate_vision.py, src/soarm/perception/detector.py, src/soarm/recording/collect.py, src/soarm/training/evaluate_yolo.py, src/soarm/training/train_act.py
def require_cuda():
    # --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
    import torch
    # --- 조건 분기: not torch.cuda.is_available()를 만족할 때 아래 블록을 실행합니다. ---
    if not torch.cuda.is_available():
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise RuntimeError('CUDA is required; CPU training fallback is disabled. Use the GPU-enabled desktop terminal.')
    # 값 준비/갱신: torch → a. 다음 사용: actual = a @ a.T 에 전달됩니다.
    a = torch.arange(16, dtype=torch.float32, device='cuda').reshape(4,4)
    # 값 준비/갱신: a → actual. 다음 사용: if not torch.allclose(actual.cpu(), a.cpu() @ a.cpu().T): 에 전달됩니다.
    # 계산 순서: a 와 a.T → 행렬 곱을 계산합니다.
    actual = a @ a.T
    torch.cuda.synchronize()
    # --- 조건 분기: not torch.allclose(actual.cpu(), a.cpu() @ a.cpu().T)를 만족할 때 아래 블록을 실행합니다. ---
    # 계산 순서: a.cpu() 와 a.cpu().T → 행렬 곱을 계산합니다.
    if not torch.allclose(actual.cpu(), a.cpu() @ a.cpu().T):
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise RuntimeError('CUDA computation check failed')
    # --- 결과 반환: torch.device('cuda:0')를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return torch.device('cuda:0')

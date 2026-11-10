# === 파일 역할: 테스트 입력을 구성하고 결과·거부 조건을 검증 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
import unittest
from types import SimpleNamespace
from soarm.sim_to_real.validate_adapted_scene import contact_diagnostic_callback


# === 자료형/동작 묶음: ContactDiagnosticTests; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
class ContactDiagnosticTests(unittest.TestCase):
    # === 처리 단위: test_original_guard_rejection_propagates_before_logging ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_original_guard_rejection_propagates_before_logging(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → summary. 다음 사용: callback = contact_diagnostic_callback(reject, summary) 에 전달됩니다.
        summary = {}
        # === 처리 단위: reject ===
        # 입력: task, phase
        # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
        def reject(task, phase):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise RuntimeError('existing guard rejected')
        # 값 준비/갱신: contact_diagnostic_callback, reject, summary → callback. 다음 사용: callback(None, 'descend') 에 전달됩니다.
        callback = contact_diagnostic_callback(reject, summary)
        # --- 자원 범위: self.assertRaisesRegex(RuntimeError, 'existing guard rejected')를 열거나 잠그고 블록을 떠날 때 정리합니다. ---
        with self.assertRaisesRegex(RuntimeError, 'existing guard rejected'):
            callback(None, 'descend')
        self.assertEqual(summary, {})

    # === 처리 단위: test_original_guard_called_on_each_logged_step ===
    # 입력: self (self는 호출한 객체에 저장된 상태입니다.)
    # 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): 정적 이름 검색에서 직접 호출을 찾지 못했습니다. 콜백·외부 호출 여부는 사용처를 확인합니다.
    def test_original_guard_called_on_each_logged_step(self):
        # 값 준비/갱신: 코드에 적힌 리터럴 상수 → calls. 다음 사용: callback = contact_diagnostic_callback(lambda t, p: calls.append(p), summary) 에 전달됩니다.
        calls=[];summary={}
        # 값 준비/갱신: SimpleNamespace → task. 다음 사용: callback(task, 'lift') 에 전달됩니다.
        task=SimpleNamespace(model=SimpleNamespace(geom=lambda name:SimpleNamespace(id=99)),
                             data=SimpleNamespace(contact=[]))
        # 값 준비/갱신: calls, contact_diagnostic_callback, p, summary → callback. 다음 사용: callback(task, 'lift') 에 전달됩니다.
        callback=contact_diagnostic_callback(lambda t,p:calls.append(p),summary)
        callback(task,'lift');callback(task,'lift')
        self.assertEqual(calls,['lift','lift'])
        self.assertEqual(summary['lift']['steps'],2)
        self.assertEqual(summary['lift']['bilateral_cube_contact_steps'],0)

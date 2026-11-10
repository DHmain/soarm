# === 파일 역할: 영상 검출 결과와 카메라 기하를 이용한 위치 추정 ===
# 읽는 순서: 모듈 의존성/설정 → 함수·클래스의 입력 처리와 계산 → 반환 또는 실행 진입점.
"""Validate image keypoints before height-aware front alignment.

This module is a detector output contract, not a detector or motion policy.
No bbox-center or simulator-pose fallback is provided.
"""
# --- 의존성 준비: 아래 모듈에서 자료형·계산 함수·실행 기능을 가져옵니다. ---
from dataclasses import dataclass
import numpy as np

from .geometry import PerceptionRejected
from .planar_alignment import relative_xy


# === 자료형/동작 묶음: FrontKeypoint; 아래 필드와 메서드를 하나의 객체로 관리합니다. ===
@dataclass(frozen=True)
class FrontKeypoint:
    # 필드 label: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    label: str
    # 필드 pixel: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    pixel: tuple[float, float]
    # 필드 confidence: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    confidence: float
    # 필드 visible: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    visible: bool
    # 필드 frame_id: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    frame_id: str
    # 필드 timestamp: 객체 생성 시 전달하거나 클래스의 기본값으로 채우는 데이터입니다.
    timestamp: float
    # 값 준비/갱신: 코드에 적힌 리터럴 상수 → camera. 직접적인 후속 지역 참조가 없으며, 속성·전역값·반환 자료로 노출되는지는 아래 사용처를 확인합니다.
    camera: str = 'front'


# === 처리 단위: alignment_from_keypoints ===
# 입력: camera, gripper, target, gripper_height_m, target_height_m, now, min_confidence, max_age_s
# 같은 이름의 호출이 있는 파일(객체별 메서드 구분 전): tests/test_front_keypoints.py
def alignment_from_keypoints(camera, gripper, target, *, gripper_height_m,
                             target_height_m, now, min_confidence=.5, max_age_s=.5):
    """Validate a same-frame pair and return measured target-minus-gripper XY.

    Supported targets: cube top-face center or box opening center at rim height.
    Heights must refer to these exact landmarks. Confidence is not accuracy.
    """
    # --- 조건 분기: not np.isfinite(min_confidence) or not 0 < min_confidence <= 1를 만족할 때 아래 블록을 실행합니다. ---
    if not np.isfinite(min_confidence) or not 0 < min_confidence <= 1:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise ValueError('Invalid keypoint confidence threshold')
    # --- 조건 분기: gripper.label != 'grasp_center' or target.label not in {'cube_top_center', 'box_opening_center'}를 만족할 때 아래 블록을 실행합니다. ---
    if gripper.label != 'grasp_center' or target.label not in {'cube_top_center', 'box_opening_center'}:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise PerceptionRejected('Wrong alignment landmark semantics')
    # --- 반복 처리: (gripper, target)에서 항목을 하나씩 받아 point에 넣습니다. ---
    for point in (gripper, target):
        # --- 조건 분기: point.camera != 'front' or not isinstance(point.frame_id, str) or (not point.frame_id)를 만족할 때 아래 블록을 실행합니다. ---
        if point.camera != 'front' or not isinstance(point.frame_id, str) or not point.frame_id:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Missing front frame identity')
        # --- 조건 분기: point.visible is not True를 만족할 때 아래 블록을 실행합니다. ---
        if point.visible is not True:
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Occluded or unknown landmark visibility')
        # --- 조건 분기: not np.isfinite(point.confidence) or not 0 <= point.confidence <= 1 or point.confidence < min_confidence를 만족할 때 아래 블록을 실행합니다. ---
        if (not np.isfinite(point.confidence) or not 0 <= point.confidence <= 1
                or point.confidence < min_confidence):
            # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
            raise PerceptionRejected('Invalid or low keypoint confidence')
    # --- 조건 분기: gripper.frame_id != target.frame_id or gripper.timestamp != target.timestamp를 만족할 때 아래 블록을 실행합니다. ---
    if gripper.frame_id != target.frame_id or gripper.timestamp != target.timestamp:
        # 검증 실패/오류를 예외로 전달하여 이 경로의 후속 처리를 중단합니다.
        raise PerceptionRejected('Keypoints must belong to the same captured frame')
    # 값 준비/갱신: camera, gripper, gripper_height_m, max_age_s, now, relative_xy, target, target_height_m → result. 다음 사용: result.update(frame_id=gripper.frame_id, target_landmark=target.label, keypoint_confidences=[float(gripper.confidence), float(target.confidence)]) 에 전달됩니다.
    result = relative_xy(camera, gripper.pixel, target.pixel,
                         gripper_height_m=gripper_height_m, object_height_m=target_height_m,
                         timestamp=gripper.timestamp, now=now, max_age_s=max_age_s)
    result.update(frame_id=gripper.frame_id, target_landmark=target.label,
                  keypoint_confidences=[float(gripper.confidence), float(target.confidence)])
    # --- 결과 반환: result를 호출 지점으로 돌려보내 후속 계산/출력에 사용합니다. ---
    return result

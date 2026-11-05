"""Validate image keypoints before height-aware front alignment.

This module is a detector output contract, not a detector or motion policy.
No bbox-center or simulator-pose fallback is provided.
"""
from dataclasses import dataclass
import numpy as np

from .geometry import PerceptionRejected
from .planar_alignment import relative_xy


@dataclass(frozen=True)
class FrontKeypoint:
    label: str
    pixel: tuple[float, float]
    confidence: float
    visible: bool
    frame_id: str
    timestamp: float
    camera: str = 'front'


def alignment_from_keypoints(camera, gripper, target, *, gripper_height_m,
                             target_height_m, now, min_confidence=.5, max_age_s=.5):
    """Validate a same-frame pair and return measured target-minus-gripper XY.

    Supported targets: cube top-face center or box opening center at rim height.
    Heights must refer to these exact landmarks. Confidence is not accuracy.
    """
    if not np.isfinite(min_confidence) or not 0 < min_confidence <= 1:
        raise ValueError('Invalid keypoint confidence threshold')
    if gripper.label != 'grasp_center' or target.label not in {'cube_top_center', 'box_opening_center'}:
        raise PerceptionRejected('Wrong alignment landmark semantics')
    for point in (gripper, target):
        if point.camera != 'front' or not isinstance(point.frame_id, str) or not point.frame_id:
            raise PerceptionRejected('Missing front frame identity')
        if point.visible is not True:
            raise PerceptionRejected('Occluded or unknown landmark visibility')
        if (not np.isfinite(point.confidence) or not 0 <= point.confidence <= 1
                or point.confidence < min_confidence):
            raise PerceptionRejected('Invalid or low keypoint confidence')
    if gripper.frame_id != target.frame_id or gripper.timestamp != target.timestamp:
        raise PerceptionRejected('Keypoints must belong to the same captured frame')
    result = relative_xy(camera, gripper.pixel, target.pixel,
                         gripper_height_m=gripper_height_m, object_height_m=target_height_m,
                         timestamp=gripper.timestamp, now=now, max_age_s=max_age_s)
    result.update(frame_id=gripper.frame_id, target_landmark=target.label,
                  keypoint_confidences=[float(gripper.confidence), float(target.confidence)])
    return result

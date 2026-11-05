"""Height-aware front alignment geometry, independent of detectors and simulator truth.

Pixels must already be undistorted. Camera axes follow MuJoCo/OpenGL:
+X right, +Y up, viewing -Z. Heights refer to the measured keypoints,
not an object's body origin. Output is a measurement, never a motion command.
"""
from dataclasses import dataclass

import numpy as np

from .geometry import PerceptionRejected


@dataclass(frozen=True)
class PlanarCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_world: np.ndarray

    def __post_init__(self):
        if (not isinstance(self.width, int) or not isinstance(self.height, int)
                or self.width <= 0 or self.height <= 0):
            raise ValueError('Invalid image dimensions')
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
            raise ValueError('Invalid intrinsics')
        transform = np.array(self.camera_to_world, dtype=float, copy=True)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-6)):
            raise ValueError('Invalid camera-to-world rigid transform')
        transform.flags.writeable = False
        object.__setattr__(self, 'camera_to_world', transform)

    def point_at_height(self, pixel, height_m):
        """Intersect a measured pixel ray with world Z=height_m; no depth input."""
        uv = np.asarray(pixel, dtype=float)
        if uv.shape != (2,) or not np.isfinite(uv).all() or not np.isfinite(height_m):
            raise PerceptionRejected('Invalid keypoint or height')
        if not (0 <= uv[0] < self.width and 0 <= uv[1] < self.height):
            raise PerceptionRejected('Keypoint outside image')
        direction = self.camera_to_world[:3, :3] @ np.array([
            (uv[0] - self.cx) / self.fx, -(uv[1] - self.cy) / self.fy, -1.])
        if abs(direction[2]) / np.linalg.norm(direction) < 1e-3:
            raise PerceptionRejected('Ray nearly parallel to height plane')
        origin = self.camera_to_world[:3, 3]
        distance = (height_m - origin[2]) / direction[2]
        if distance <= 0:
            raise PerceptionRejected('Height plane behind camera')
        return origin + distance * direction


def relative_xy(camera, gripper_pixel, object_pixel, *, gripper_height_m,
                object_height_m, timestamp, now, max_age_s=0.5):
    """Return object minus gripper XY from two keypoints in the SAME front frame.

    Caller must supply measured/calibrated heights and a common timestamp clock.
    No detector confidence, convergence, collision or reachability claim is made.
    """
    if not np.isfinite([timestamp, now, max_age_s]).all() or max_age_s <= 0:
        raise PerceptionRejected('Invalid observation clock or age limit')
    age = now - timestamp
    if age < 0 or age > max_age_s:
        raise PerceptionRejected('Future or stale front observation')
    gripper = camera.point_at_height(gripper_pixel, gripper_height_m)
    target = camera.point_at_height(object_pixel, object_height_m)
    error = target[:2] - gripper[:2]
    return {'gripper_world': gripper.tolist(), 'object_world': target.tolist(),
            'error_xy_m': error.tolist(), 'error_norm_m': float(np.linalg.norm(error)),
            'timestamp': float(timestamp), 'age_s': float(age)}

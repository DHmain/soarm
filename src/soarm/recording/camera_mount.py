"""Measured front mount for standalone motion generation, separate from saved training scenes."""
import mujoco
import numpy as np


def configure_front_camera(task):
    # +X is forward toward the cube; robot-left is +Y. Lens is under a
    # mount tilted 20 degrees, interpreted as 20 degrees from downward vertical.
    # User-approved simulation world position; yaw projects along +X.
    # Physical lens/pole offsets and optical calibration remain provisional.
    position = np.array([-.04, .12, .55])
    heading = np.array([1., 0.])
    tilt = np.deg2rad(20.)
    forward = np.r_[np.sin(tilt) * heading, -np.cos(tilt)]
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack([right, up, -forward])
    camera = task.model.camera('front')
    camera.pos[:] = position
    mujoco.mju_mat2Quat(camera.quat, rotation.ravel())
    mujoco.mj_forward(task.model, task.data)
    return {
        'position_world_m': position.tolist(), 'forward_world': forward.tolist(),
        'mount_tilt_deg': 20., 'optical_axis_deg_from_down': 20.,
        'robot_left': '+Y', 'forward': '+X', 'height_reference': 'table z=0',
        'assumptions': ['User-approved world position (-0.04, +0.12, +0.55) m; lens/pole offsets unmeasured',
                        'Camera underneath mount: 20 degrees from downward vertical',
                        'XY projection of viewing direction parallel to +X; optical roll keeps world up',
                        'Existing 48 degree vertical FOV retained; intrinsics not measured'],
        'scope': 'Standalone teacher only; historical detector scenes unchanged',
    }

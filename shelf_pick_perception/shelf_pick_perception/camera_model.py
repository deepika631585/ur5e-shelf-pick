"""Camera maths for the fixed shelf camera (numpy only, no ROS).

project():         3D point in the world -> pixel (u, v) and depth (used for labels)
pixel_to_world():  pixel + depth -> 3D point in the world (used at run time)
Frames: "world" = robot base frame; the optical frame is the usual ROS camera
frame (z forward, x right, y down).
"""

import math

import numpy as np

# optical axes expressed in the camera-body frame: x_opt = -y_body,
# y_opt = -z_body, z_opt = x_body  (same as ROS camera_link -> *_optical_frame)
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


def rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_quaternion(r):
    """3x3 rotation -> (x, y, z, w)."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x = 0.25 * s, (r[2, 1] - r[1, 2]) / s
        y, z = (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x = (r[2, 1] - r[1, 2]) / s, 0.25 * s
        y, z = (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s
        y, z = 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s
        y, z = (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return (x, y, z, w)


class CameraModel:
    def __init__(self, position, rpy, width, height, hfov, fx=None, fy=None, cx=None, cy=None):
        self.position = np.asarray(position, dtype=float)
        self.width, self.height = int(width), int(height)
        # Gazebo: focal length from the horizontal field of view, square pixels
        f = (width / 2.0) / math.tan(hfov / 2.0)
        self.fx = fx if fx is not None else f
        self.fy = fy if fy is not None else f
        self.cx = cx if cx is not None else width / 2.0
        self.cy = cy if cy is not None else height / 2.0
        self.r_world_body = rpy_to_matrix(*rpy)
        self.r_world_optical = self.r_world_body @ R_BODY_OPTICAL

    @classmethod
    def from_scene(cls, scene):
        from shelf_pick_description.geometry import camera_rpy
        c = scene.raw['camera']
        return cls(c['position'], camera_rpy(scene), c['width'], c['height'], c['hfov'])

    def set_intrinsics(self, fx, fy, cx, cy):
        """Use the exact values from the camera_info topic when available."""
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy

    def world_to_optical(self, pts):
        pts = np.atleast_2d(pts)
        return (pts - self.position) @ self.r_world_optical

    def project(self, pts_world):
        """-> (N,2) pixel coordinates and (N,) depth along the optical z axis."""
        p = self.world_to_optical(pts_world)
        z = p[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.fx * p[:, 0] / z + self.cx
            v = self.fy * p[:, 1] / z + self.cy
        return np.stack([u, v], axis=1), z

    def pixel_to_world(self, u, v, depth):
        """Pixel (u, v) with depth (metres along optical z) -> world point."""
        x = (u - self.cx) / self.fx * depth
        y = (v - self.cy) / self.fy * depth
        p_opt = np.array([x, y, depth])
        return self.position + self.r_world_optical @ p_opt

    def ray_world(self, u, v):
        """Unit direction in world of the ray through pixel (u, v)."""
        d = self.r_world_optical @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return d / np.linalg.norm(d)

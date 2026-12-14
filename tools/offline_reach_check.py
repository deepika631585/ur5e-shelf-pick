#!/usr/bin/env python3
"""Offline reach check for the layout (numpy + pyyaml, no ROS).

It rebuilds the UR5e kinematics from the official UR5e parameters and solves IK
for every pick and place pose in scene.yaml. It also checks that the joints stay
out of the shelf and tray. This is only a quick check while designing the layout;
the real check is reach_test with MoveIt.

    python3 tools/offline_reach_check.py
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'shelf_pick_description'))
from shelf_pick_description.geometry import item_targets, load_scene, place_targets  # noqa: E402

PI = math.pi
# (xyz, rpy) of each revolute joint origin, UR5e default_kinematics.yaml
JOINTS = [
    ((0, 0, 0.1625), (0, 0, 0)),               # shoulder_pan
    ((0, 0, 0), (1.570796327, 0, 0)),          # shoulder_lift
    ((-0.425, 0, 0), (0, 0, 0)),               # elbow
    ((-0.3922, 0, 0.1333), (0, 0, 0)),         # wrist_1
    ((0, -0.0997, 0), (1.570796327, 0, 0)),    # wrist_2
    ((0, 0.0996, 0), (1.570796326589793, PI, PI)),  # wrist_3
]
NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']
# joint limits from ur_description/config/ur5e/joint_limits.yaml (elbow is +-pi)
LIMITS = [(-2 * PI, 2 * PI)] * 2 + [(-PI, PI)] + [(-2 * PI, 2 * PI)] * 3


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = map(lambda f: f, (math.cos(r), math.sin(r), math.cos(p),
                                               math.sin(p), math.cos(y), math.sin(y)))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def tf(xyz, r):
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = xyz
    return t


def rotz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


BASE = tf((0, 0, 0), rpy(0, 0, PI))                       # base_link -> base_link_inertia
FLANGE = tf((0, 0, 0), rpy(0, -PI / 2, -PI / 2))          # wrist_3 -> flange
TOOL0 = tf((0, 0, 0), rpy(PI / 2, 0, PI / 2))             # flange -> tool0


def fk(q, return_points=False):
    t = BASE.copy()
    pts = []
    for (xyz, r), qi in zip(JOINTS, q):
        t = t @ tf(xyz, rpy(*r)) @ tf((0, 0, 0), rotz(qi))
        pts.append(t[:3, 3].copy())
    t = t @ FLANGE @ TOOL0
    return (t, pts) if return_points else t


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def err(T, p, R):
    e_p = p - T[:3, 3]
    Re = R @ T[:3, :3].T
    e_r = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return np.concatenate([e_p, e_r])


def ik(p, R, seed, iters=300):
    q = np.array(seed, dtype=float)
    for _ in range(iters):
        T = fk(q)
        e = err(T, p, R)
        if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
            return q
        J = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = 1e-6
            J[:, i] = -(err(fk(q + dq), p, R) - e) / 1e-6
        lam = 0.05
        q = q + J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
        q = np.clip(q, [l for l, _ in LIMITS], [h for _, h in LIMITS])
    return None


def inside(pt, box, margin):
    return all(abs(pt[i] - box.pos[i]) <= box.size[i] / 2 + margin for i in range(3))


def main():
    scene_path = os.path.join(HERE, '..', 'shelf_pick_description', 'config', 'scene.yaml')
    scene = load_scene(scene_path)
    obstacles = [b for b in scene.shelf_boxes + scene.drop_boxes if b.collision]

    # Sanity check of the FK: with all joints at 0 the UR5e DH model puts the
    # tool at (a2+a3, -(d4+d6), d1-d5) = (-0.8172, -0.2329, 0.0628) in the UR
    # "base" frame. ROS base_link is "base" turned 180 deg about z, so in
    # base_link/world we expect (+0.8172, +0.2329, 0.0628).
    t0 = fk([0] * 6)
    print(f'FK check, all joints 0: tool0 at {np.round(t0[:3, 3], 4)} '
          '(expected from UR5e DH parameters: [0.8172 0.2329 0.0628])')

    targets = []
    for name, item in scene.items.items():
        t = item_targets(scene, item.pos)
        targets += [(f'{name}/pre_grasp', t.pre_grasp), (f'{name}/grasp', t.grasp),
                    (f'{name}/lift', t.lift), (f'{name}/retreat', t.retreat)]
    for slot, (name, item) in enumerate(scene.items.items()):
        p = place_targets(scene, slot, item.full_height)
        targets += [(f'{name}/pre_place', p.pre_place), (f'{name}/place', p.place),
                    (f'{name}/slide_out', p.retreat)]

    rng = np.random.default_rng(0)
    seeds = [np.array([0, -1.57, 1.57, -1.57, -1.57, 0])] + \
        [rng.uniform(-PI, PI, 6) for _ in range(40)]
    ok_all = True
    for name, pose in targets:
        p, R = np.array(pose.pos), quat_to_R(pose.quat)
        n_sol, n_clear, best = 0, 0, None
        for s in seeds:
            q = ik(p, R, s)
            if q is None:
                continue
            n_sol += 1
            _, pts = fk(q, return_points=True)
            # joint centres above the floor and not inside shelf/bin (3 cm margin)
            clear = all(pt[2] > 0.02 for pt in pts[1:]) and \
                not any(inside(pt, b, 0.03) for pt in pts[1:] for b in obstacles)
            if clear:
                n_clear += 1
                best = q
        status = 'PASS' if n_clear else 'FAIL'
        ok_all &= bool(n_clear)
        print(f'[{status}] {name:20s} tool0 at {np.round(p, 3)}  '
              f'IK solutions found: {n_sol:2d}/{len(seeds)}, clear of shelf: {n_clear:2d}'
              + (f'  e.g. q(deg)={np.round(np.degrees(best)).astype(int).tolist()}'
                 if best is not None else ''))
    print('ALL TARGETS REACHABLE (offline check)' if ok_all else 'SOME TARGETS FAILED')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())

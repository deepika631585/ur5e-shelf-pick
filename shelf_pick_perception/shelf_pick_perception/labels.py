"""Works out where an item appears in the camera image (for the training labels).

Points on the item surface are projected into the image, points hidden behind
the shelf or another item are removed, and the 2D box around the rest is the label.
"""

import math

import numpy as np


def surface_points(item, pos, yaw=0.0, n=24):
    """Points on the item surface (world frame). item: geometry.Item."""
    x, y, z = pos
    pts = []
    if item.shape == 'cylinder':
        r, h = item.radius, item.height
        for k in range(n):
            a = 2 * math.pi * k / n
            for dz in (-h / 2, -h / 4, 0.0, h / 4, h / 2):
                pts.append((x + r * math.cos(a), y + r * math.sin(a), z + dz))
        pts.append((x, y, z + h / 2))
    else:
        sx, sy, sz = item.size
        c, s = math.cos(yaw), math.sin(yaw)
        for fx in np.linspace(-0.5, 0.5, 5):
            for fy in np.linspace(-0.5, 0.5, 5):
                for fz in np.linspace(-0.5, 0.5, 5):
                    if max(abs(fx), abs(fy), abs(fz)) < 0.5:
                        continue   # surface only
                    lx, ly = fx * sx, fy * sy
                    pts.append((x + c * lx - s * ly, y + s * lx + c * ly, z + fz * sz))
    return np.array(pts)


def _ray_hits_box(origin, direction, length, box, eps=1e-4):
    """Slab test: does the segment origin -> origin + direction*length hit the box?"""
    lo = np.array(box.pos) - np.array(box.size) / 2
    hi = np.array(box.pos) + np.array(box.size) / 2
    tmin, tmax = 0.0, length - 0.003
    for i in range(3):
        if abs(direction[i]) < eps:
            if origin[i] < lo[i] or origin[i] > hi[i]:
                return False
            continue
        t1 = (lo[i] - origin[i]) / direction[i]
        t2 = (hi[i] - origin[i]) / direction[i]
        t1, t2 = min(t1, t2), max(t1, t2)
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return False
    return True


def visible_mask(cam, pts, occluders):
    """True for each point not hidden behind any occluder box."""
    out = np.ones(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        d = p - cam.position
        L = np.linalg.norm(d)
        d = d / L
        for b in occluders:
            if _ray_hits_box(cam.position, d, L, b):
                out[i] = False
                break
    return out


def item_bbox(cam, item, pos, yaw, occluders, min_visible=0.35):
    """2D box [x1, y1, x2, y2] of the visible part of the item, or None if
    the item is mostly hidden or outside the image."""
    pts = surface_points(item, pos, yaw)
    uv, z = cam.project(pts)
    in_front = z > 0.05
    in_img = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    # only points facing the camera can be seen: drop the far half of the item
    centre = np.array(pos)
    to_cam = cam.position - centre
    facing = ((pts - centre) @ to_cam) > -1e-6
    cand = in_front & in_img & facing
    if cand.sum() < 4:
        return None
    vis = np.zeros(len(pts), dtype=bool)
    vis[cand] = visible_mask(cam, pts[cand], occluders)
    if vis.sum() < min_visible * cand.sum():
        return None
    u, v = uv[vis, 0], uv[vis, 1]
    x1, y1, x2, y2 = u.min(), v.min(), u.max(), v.max()
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]

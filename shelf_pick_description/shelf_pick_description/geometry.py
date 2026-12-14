"""Positions and sizes of everything in the cell, computed from scene.yaml.

No ROS code here on purpose, so the same numbers are used by the world
generator, the MoveIt scene, the pick/place poses and the offline checks.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import math

import yaml

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (x, y, z, w)

# Orientation of the UR "tool0" frame whose z-axis (the approach direction)
# points horizontally into the shelf (+x).  This is a +90 deg rotation about y.
Q_TOOL_FORWARD: Quat = (0.0, 0.7071067811865476, 0.0, 0.7071067811865476)
# Tool z-axis horizontal towards +y (the tray side), fingers still horizontal,
# so a held item stays upright: Q_TOOL_FORWARD turned 90 deg about world z.
Q_TOOL_LEFT: Quat = (-0.5, 0.5, 0.5, 0.5)
# So an item placed in the tray is turned by this much about z compared with
# how it stood on the shelf (used to add it to MoveIt the right way round).
TRAY_ITEM_YAW = math.pi / 2


@dataclass
class Box:
    """An axis-aligned box. pos is the box centre."""
    name: str
    size: Vec3
    pos: Vec3
    color: Tuple[float, float, float] = (0.7, 0.7, 0.7)
    collision: bool = True   # False = visual only (e.g. price labels)


@dataclass
class Item:
    name: str
    shape: str                      # 'cylinder' or 'box'
    pos: Vec3                       # centre of the item
    mass: float
    color: Tuple[float, float, float]
    radius: float = 0.0             # cylinder only
    height: float = 0.0             # cylinder only
    size: Vec3 = (0.0, 0.0, 0.0)    # box only

    @property
    def full_height(self) -> float:
        return self.height if self.shape == 'cylinder' else self.size[2]


@dataclass
class Pose:
    pos: Vec3
    quat: Quat


@dataclass
class ItemTargets:
    pre_grasp: Pose
    grasp: Pose
    lift: Pose
    retreat: Pose   # lifted and pulled back until the item is outside the shelf


@dataclass
class Scene:
    raw: dict
    frame_id: str
    shelf_boxes: List[Box] = field(default_factory=list)
    drop_boxes: List[Box] = field(default_factory=list)
    camera_boxes: List[Box] = field(default_factory=list)
    items: Dict[str, Item] = field(default_factory=dict)


def load_scene(path: str) -> Scene:
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    scene = Scene(raw=raw, frame_id=raw.get('frame_id', 'world'))
    scene.shelf_boxes = _shelf_boxes(raw['shelf'])
    scene.drop_boxes = _tray_boxes(raw['drop_area'])
    if 'camera' in raw:
        c = raw['camera']['position']
        scene.camera_boxes = [Box('camera_body', (0.12, 0.12, 0.10), tuple(c), (0.1, 0.1, 0.1))]
    for it in raw['items']:
        item = _make_item(it, raw['shelf'])
        scene.items[item.name] = item
    return scene


def _shelf_boxes(s: dict) -> List[Box]:
    fx, d, w = s['front_x'], s['depth'], s['width']
    t, pt = s['board_thickness'], s['panel_thickness']
    tops = s['board_tops']
    height = tops[-1]
    col = tuple(s['color'])
    lab = tuple(s['label_color'])
    cx = fx + d / 2.0
    boxes = [
        # two side panels, floor to roof
        Box('shelf_side_left', (d, pt, height), (cx, w / 2 - pt / 2, height / 2), col),
        Box('shelf_side_right', (d, pt, height), (cx, -w / 2 + pt / 2, height / 2), col),
        # back panel
        Box('shelf_back', (pt, w, height), (fx + d - pt / 2, 0.0, height / 2), col),
    ]
    inner_w = w - 2 * pt
    for i, top in enumerate(tops):
        boxes.append(Box(f'shelf_board_{i}', (d, inner_w, t), (cx, 0.0, top - t / 2), col))
        # thin price-label strip on the front edge of each board that holds items
        if 0 < i < len(tops) - 1:
            boxes.append(Box(f'shelf_label_{i}', (0.004, inner_w, 0.03),
                             (fx - 0.002, 0.0, top - 0.015), lab, collision=False))
    return boxes


def _tray_boxes(d: dict) -> List[Box]:
    (cx, cy), (sx, sy) = d['center'], d['size']
    top, lh, lt = d['top_z'], d['lip_height'], d['lip_thickness']
    col, stand = tuple(d['color']), tuple(d['stand_color'])
    lz = top + lh / 2
    return [
        Box('tray_stand', (sx, sy, top - 0.02), (cx, cy, (top - 0.02) / 2), stand),
        Box('tray_plate', (sx, sy, 0.02), (cx, cy, top - 0.01), col),
        Box('tray_lip_front', (lt, sy, lh), (cx + sx / 2 - lt / 2, cy, lz), col),
        Box('tray_lip_back', (lt, sy, lh), (cx - sx / 2 + lt / 2, cy, lz), col),
        Box('tray_lip_left', (sx, lt, lh), (cx, cy + sy / 2 - lt / 2, lz), col),
        Box('tray_lip_right', (sx, lt, lh), (cx, cy - sy / 2 + lt / 2, lz), col),
    ]


def _make_item(it: dict, s: dict) -> Item:
    top = s['board_tops'][it['board']]
    x = s['front_x'] + it['inset']
    if it['shape'] == 'cylinder':
        h = it['height']
        return Item(it['name'], 'cylinder', (x, it['y'], top + h / 2), it['mass'],
                    tuple(it['color']), radius=it['radius'], height=h)
    if it['shape'] == 'box':
        size = tuple(it['size'])
        return Item(it['name'], 'box', (x, it['y'], top + size[2] / 2), it['mass'],
                    tuple(it['color']), size=size)
    raise ValueError(f"unknown shape {it['shape']!r} for item {it['name']!r}")


def item_targets(scene: Scene, item_pos: Vec3) -> ItemTargets:
    """tool0 poses for picking an item whose centre is at item_pos.

    item_pos can be the configured position (reach test) or, later, the
    position estimated by the camera.  The fingertips end up at the item
    centre, approaching horizontally from the front (-x side).
    """
    g = scene.raw['grasp']
    x, y, z = item_pos
    gx = x - g['tcp_offset']
    zl = z + g['lift_height']
    retreat_x = scene.raw['shelf']['front_x'] - g.get('retreat_before_front', 0.07) - g['tcp_offset']
    return ItemTargets(
        pre_grasp=Pose((gx - g['pre_grasp_back_off'], y, z), Q_TOOL_FORWARD),
        grasp=Pose((gx, y, z), Q_TOOL_FORWARD),
        lift=Pose((gx, y, zl), Q_TOOL_FORWARD),
        retreat=Pose((min(retreat_x, gx - g['pre_grasp_back_off']), y, zl), Q_TOOL_FORWARD),
    )


@dataclass
class PlaceTargets:
    pre_place: Pose   # above the slot
    place: Pose       # item bottom place_clearance above the tray
    retreat: Pose     # after opening: slid straight back, fingers clear of the item
    item_center: Vec3  # where the item ends up


def slot_count(scene: Scene) -> int:
    return len(scene.raw['drop_area']['slots'])


def place_targets(scene: Scene, slot: int, item_height: float) -> PlaceTargets:
    """tool0 poses for placing a held item upright in tray slot number `slot`.

    The hand approaches the tray pointing +y, so tool0 is tcp_offset
    behind the fingertip point along -y."""
    d, g = scene.raw['drop_area'], scene.raw['grasp']
    sx, sy = d['slots'][slot % len(d['slots'])]
    zc = d['top_z'] + g['place_clearance'] + item_height / 2   # item centre = tcp height
    ty = sy - g['tcp_offset']
    return PlaceTargets(
        pre_place=Pose((sx, ty, zc + g['place_approach_height']), Q_TOOL_LEFT),
        place=Pose((sx, ty, zc), Q_TOOL_LEFT),
        retreat=Pose((sx, ty - g['place_retreat'], zc), Q_TOOL_LEFT),
        item_center=(sx, sy, d['top_z'] + item_height / 2),
    )


def camera_rpy(scene: Scene) -> Vec3:
    """Roll, pitch, yaw of the camera body so that its +x axis (Gazebo's
    viewing direction) points from `position` to `look_at`."""
    c = scene.raw['camera']
    (px, py, pz), (tx, ty, tz) = c['position'], c['look_at']
    dx, dy, dz = tx - px, ty - py, tz - pz
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))   # positive pitch looks down
    return (0.0, pitch, yaw)

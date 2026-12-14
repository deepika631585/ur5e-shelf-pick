"""Unit tests for the camera maths and the labels (no ROS needed).

    cd <repo>
    PYTHONPATH=shelf_pick_description:shelf_pick_perception python3 -m pytest -q shelf_pick_perception/test
"""
import os

import numpy as np

from shelf_pick_description.geometry import load_scene
from shelf_pick_perception.camera_model import CameraModel
from shelf_pick_perception.labels import item_bbox

SCENE = os.path.join(os.path.dirname(__file__), '..', '..', 'shelf_pick_description',
                     'config', 'scene.yaml')


def test_pixel_world_round_trip():
    s = load_scene(SCENE)
    cam = CameraModel.from_scene(s)
    p = np.array([0.67, 0.18, 0.36])
    uv, z = cam.project(p[None])
    back = cam.pixel_to_world(uv[0, 0], uv[0, 1], z[0])
    assert np.allclose(back, p, atol=1e-9)


def test_shelf_front_inside_image():
    s = load_scene(SCENE)
    cam = CameraModel.from_scene(s)
    corners = np.array([(0.55, y, z) for y in (-0.45, 0.45) for z in (0.0, 0.94)])
    uv, z = cam.project(corners)
    assert (z > 0).all()
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < cam.width).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < cam.height).all()


def test_items_get_boxes_and_left_item_is_left_in_image():
    s = load_scene(SCENE)
    cam = CameraModel.from_scene(s)
    occ = [b for b in s.shelf_boxes if b.collision]
    boxes = {n: item_bbox(cam, it, it.pos, 0.0, occ) for n, it in s.items.items()}
    assert all(b is not None for b in boxes.values())
    # cola_can stands at +y (robot's left) -> left half of the image
    assert boxes['cola_can'][0] < cam.width / 2

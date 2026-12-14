"""Collects labelled training/test images from the Gazebo camera.

For every image it moves the items to random places on the shelf (Gazebo
set_pose), waits a moment, saves the camera image, and works out each item's
box in the image from its known position. The known positions are only used to
make labels; the robot never uses them when it runs an order.

Run while the simulation is running:
    ros2 run shelf_pick_perception collect_dataset --split train --count 300 --seed 1
    ros2 run shelf_pick_perception collect_dataset --split test  --count 60  --seed 999
Extra images with the items close together (used for the v2 model):
    ros2 run shelf_pick_perception collect_dataset --split train_close --count 150 --seed 5 --close-prob 0.8
    ros2 run shelf_pick_perception collect_dataset --split test_close  --count 40  --seed 77 --close-prob 1.0
Images go to ~/shelf_pick_data/<split>/images, labels to labels.json.
If it stops early, run the same command again and it continues.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image

from shelf_pick_description.geometry import load_scene
from shelf_pick_perception.camera_model import CameraModel
from shelf_pick_perception.labels import item_bbox


def default_scene_file():
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('shelf_pick_description'),
                        'config', 'scene.yaml')


LAST_ERROR = ''


def set_pose(world, name, x, y, z, yaw, tries=5):
    """Move a Gazebo model. Gazebo on WSL is sometimes slow to answer, so
    wait up to 5 s per try and retry a few times before giving up."""
    global LAST_ERROR
    qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
    req = (f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
           f'orientation: {{x: 0, y: 0, z: {qz:.5f}, w: {qw:.5f}}}')
    cmd = ['gz', 'service', '-s', f'/world/{world}/set_pose', '--reqtype', 'gz.msgs.Pose',
           '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', req]
    for attempt in range(tries):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and 'true' in r.stdout:
            return True
        LAST_ERROR = (r.stdout + r.stderr).strip()[:200] or f'exit code {r.returncode}'
        time.sleep(0.5 * (attempt + 1))
    return False


def item_box(item, pose):
    """Axis-aligned box around an item, used as an occluder for labelling."""
    from shelf_pick_description.geometry import Box
    x, y, z, yaw = pose
    if item.shape == 'cylinder':
        size = (2 * item.radius, 2 * item.radius, item.height)
    else:
        sx, sy, sz = item.size
        c, s_ = abs(math.cos(yaw)), abs(math.sin(yaw))
        size = (sx * c + sy * s_, sx * s_ + sy * c, sz)
    return Box(item.name, size, (x, y, z))


def random_layout(scene, rng, min_gap=0.13, close_prob=0.0, close_range=(0.095, 0.16)):
    """Random non-overlapping spots: {item: (x, y, z, yaw)}.

    Default (close_prob=0): each item on a random level, centres on the same
    level at least min_gap apart - exactly how the first dataset was made
    (same random-number sequence, so old datasets stay reproducible).
    With probability close_prob a scene is instead built "close together":
    all items on ONE level, each next to the previous one with centres
    close_range apart (0.095 m centre distance = about 1.7 cm edge gap
    between the can and the box). This covers the layout the first model
    never saw (the box then scored only 0.33).
    """
    s = scene.raw['shelf']
    boards = [1, 2]                       # the two levels that hold items
    half_w = s['width'] / 2 - s['panel_thickness'] - 0.07
    if close_prob > 0 and rng.random() < close_prob:
        return _close_layout(scene, rng, boards, half_w, close_range)
    placed = []
    out = {}
    for name, item in scene.items.items():
        for _ in range(200):
            board = rng.choice(boards)
            y = rng.uniform(-half_w, half_w)
            inset = rng.uniform(0.08, 0.18)
            if all(b != board or abs(y - py) > min_gap for b, py in placed):
                break
        placed.append((board, y))
        top = s['board_tops'][board]
        yaw = rng.uniform(-0.4, 0.4) if item.shape == 'box' else 0.0
        out[name] = (s['front_x'] + inset, y, top + item.full_height / 2, yaw)
    return out


def _close_layout(scene, rng, boards, half_w, close_range):
    s = scene.raw['shelf']
    board = rng.choice(boards)
    top = s['board_tops'][board]
    names = list(scene.items)
    rng.shuffle(names)                    # random left/right order
    n = len(names)
    span = close_range[1] * (n - 1)
    y = rng.uniform(-half_w, half_w - span) if half_w * 2 > span else -half_w
    out = {}
    for i, name in enumerate(names):
        if i > 0:
            y += rng.uniform(*close_range)
        item = scene.items[name]
        inset = rng.uniform(0.09, 0.16)
        yaw = rng.uniform(-0.25, 0.25) if item.shape == 'box' else 0.0
        out[name] = (s['front_x'] + inset, min(y, half_w), top + item.full_height / 2, yaw)
    return {k: out[k] for k in scene.items}


class Collector(Node):
    def __init__(self, topic):
        super().__init__('collect_dataset')
        self.last = None
        self.create_subscription(Image, topic, self._on_image, 2)

    def _on_image(self, msg):
        self.last = (time.monotonic(), msg)

    def fresh_image(self, after, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.last and self.last[0] > after:
                return self.last[1]
        return None


def image_to_numpy(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding.lower().startswith('bgr'):
        arr = arr[:, :, ::-1]
    return np.ascontiguousarray(arr)


def park_arm(node):
    """Move the arm out of the camera's view (READY_TRAY)."""
    from shelf_pick_motion.arm_poses import READY_TRAY
    from shelf_pick_motion.motion_client import MotionClient
    motion = MotionClient(node)
    if not motion.wait_until_ready(30.0):
        node.get_logger().warn('MoveIt not available - make sure the arm is out of view')
        return
    res = motion.move_to_joints(READY_TRAY)
    node.get_logger().info(f'arm parked out of view: {res.message}')


def main(argv=None):
    argv = sys.argv if argv is None else argv
    ap = argparse.ArgumentParser(description='Collect labelled images from Gazebo')
    ap.add_argument('--split', default='train', help='train or test')
    ap.add_argument('--count', type=int, default=300)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.expanduser('~/shelf_pick_data'))
    ap.add_argument('--scene', default=None)
    ap.add_argument('--world', default='shelf_world')
    ap.add_argument('--settle', type=float, default=0.6, help='seconds to let items settle')
    ap.add_argument('--fresh', action='store_true', help='ignore existing images and start again from image 0')
    ap.add_argument('--min-gap', type=float, default=0.13,
                    help='min centre distance of items on the same level (normal scenes)')
    ap.add_argument('--close-prob', type=float, default=0.0,
                    help='fraction of scenes with all items close together on one level')
    args = ap.parse_args(remove_ros_args(argv)[1:])

    scene = load_scene(args.scene or default_scene_file())
    cam = CameraModel.from_scene(scene)
    occluders = [b for b in scene.shelf_boxes if b.collision]
    topic = f"/{scene.raw['camera']['name']}/image"

    rclpy.init(args=argv)
    node = Collector(topic)
    park_arm(node)
    out_dir = os.path.join(args.out, args.split)
    os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
    labels_path = os.path.join(out_dir, 'labels.json')
    labels = []
    if os.path.exists(labels_path) and not args.fresh:
        with open(labels_path) as f:
            labels = json.load(f)['samples']
        print(f'Resuming: {len(labels)} images already in {out_dir} (use --fresh to start over)')
    start = len(labels)
    # different random stream when resuming, so new scenes differ from old ones
    rng = random.Random(args.seed * 100003 + start)

    def save_labels():
        with open(labels_path, 'w') as f:
            json.dump({'classes': list(scene.items), 'samples': labels}, f, indent=1)

    print(f'Collecting {args.split} images {start}..{args.count - 1} into {out_dir} '
          f'(camera topic {topic})')
    t_start = time.monotonic()
    skipped, i = 0, start
    while i < args.count:
        layout = random_layout(scene, rng, min_gap=args.min_gap, close_prob=args.close_prob)
        ok = all(set_pose(args.world, n, x, y, z + 0.003, yaw) for n, (x, y, z, yaw) in layout.items())
        if not ok:
            skipped += 1
            print(f'  set_pose failed after retries ({LAST_ERROR}); skipping this scene '
                  f'[{skipped} skipped]', flush=True)
            if skipped >= 20:
                print('  too many failures - is Gazebo still running? Stopping; run the same '
                      'command again to resume.')
                break
            time.sleep(2.0)
            continue
        time.sleep(args.settle)
        msg = node.fresh_image(after=time.monotonic())
        if msg is None:
            print('  no camera image received - check the bridge (ros2 topic hz', topic, ')')
            break
        img = image_to_numpy(msg)
        boxes, names = [], []
        for n, (x, y, z, yaw) in layout.items():
            # other items can hide part of this one when they stand close together
            others = [item_box(scene.items[m], layout[m]) for m in layout if m != n]
            bb = item_bbox(cam, scene.items[n], (x, y, z), yaw, occluders + others)
            if bb is not None:
                boxes.append(bb)
                names.append(n)
        fname = f'{args.split}_{i:04d}.png'
        PILImage.fromarray(img).save(os.path.join(out_dir, 'images', fname))
        labels.append({'file': fname, 'boxes': boxes, 'labels': names,
                       'poses': {n: list(v) for n, v in layout.items()}})
        i += 1
        if i % 10 == 0:
            save_labels()
            rate = (i - start) / (time.monotonic() - t_start)
            print(f'  {i}/{args.count} images  ({rate:.1f} img/s)', flush=True)
    save_labels()
    # put the items back where scene.yaml says
    for n, item in scene.items.items():
        set_pose(args.world, n, item.pos[0], item.pos[1], item.pos[2] + 0.003, 0.0)
    print(f'Done: {len(labels)} images, labels in {labels_path}')
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())

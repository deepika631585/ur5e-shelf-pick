"""Perception node: finds a requested item with the camera and the trained model.

Service /locate_item (shelf_pick_interfaces/LocateItem): item name in,
found / confidence / item centre in the world frame out.

How a detection becomes a 3D position:
  1. run the detector on the latest colour image, keep the best box of that item
  2. take the median depth in the middle of the box
  3. pixel + depth -> 3D point on the front of the item (camera pose from scene.yaml)
  4. go half the item depth further along the camera ray to get the centre, and
     set the height from the shelf level it stands on
The grasp pose is this centre with the gripper horizontal, pointing into the shelf.

For debugging it logs every candidate box with its score (also the ones below
the 0.6 cutoff), publishes /perception/debug_image, and saves a picture to
~/shelf_pick_data/debug/ when an item is not found.
"""

import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from shelf_pick_description.geometry import load_scene
from shelf_pick_interfaces.srv import LocateItem
from shelf_pick_perception.camera_model import CameraModel
from shelf_pick_perception.collect_dataset import image_to_numpy


def draw_box(img, box, color, t=2):
    h, w, _ = img.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(0, x1), min(w - 1, x2)
    y1, y2 = max(0, y1), min(h - 1, y2)
    img[y1:y1 + t, x1:x2] = color
    img[y2 - t + 1:y2 + 1, x1:x2] = color
    img[y1:y2, x1:x1 + t] = color
    img[y1:y2, x2 - t + 1:x2 + 1] = color


class DetectorNode(Node):
    def __init__(self):
        super().__init__('item_detector')
        share = get_package_share_directory('shelf_pick_description')
        self.declare_parameter('scene_file', os.path.join(share, 'config', 'scene.yaml'))
        self.declare_parameter('model_path',
                               os.path.expanduser('~/shelf_pick_data/models/detector.pt'))
        self.declare_parameter('score_threshold', 0.6)
        # candidates down to this score are logged (and drawn), not used
        self.declare_parameter('log_threshold', 0.05)
        self.declare_parameter('debug_dir', os.path.expanduser('~/shelf_pick_data/debug'))
        self.declare_parameter('save_debug_images', 'failures')   # none | failures | all
        self.scene = load_scene(self.get_parameter('scene_file').value)
        self.cam = CameraModel.from_scene(self.scene)
        cam_name = self.scene.raw['camera']['name']
        self.rgb = None
        self.depth = None
        self.create_subscription(Image, f'/{cam_name}/image', self._on_rgb, 2)
        self.create_subscription(Image, f'/{cam_name}/depth_image', self._on_depth, 2)
        self.create_subscription(CameraInfo, f'/{cam_name}/camera_info', self._on_info, 2)
        self.debug_pub = self.create_publisher(Image, '/perception/debug_image', 2)
        self.model, self.classes = None, None
        self._load_model()
        self.create_service(LocateItem, 'locate_item', self._on_locate)
        self.get_logger().info('locate_item service ready')

    def _load_model(self):
        path = self.get_parameter('model_path').value
        if not os.path.exists(path):
            self.get_logger().warn(f'No trained model at {path} yet. Train it first '
                                   '(see README, "Train the perception model").')
            return
        from shelf_pick_perception.detector import load_model
        self.model, self.classes = load_model(path)
        self.get_logger().info(f'Loaded detector {path}, classes {self.classes[1:]}')

    def _on_rgb(self, msg):
        self.rgb = msg

    def _on_depth(self, msg):
        self.depth = msg

    def _on_info(self, msg):
        if msg.k[0] > 0:
            self.cam.set_intrinsics(msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _depth_array(self):
        m = self.depth
        if m.encoding == '32FC1':
            return np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)
        if m.encoding == '16UC1':
            return np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.width) / 1000.0
        raise ValueError(f'unsupported depth encoding {m.encoding}')

    def _on_locate(self, req, res):
        name = req.item
        res.position.header.frame_id = self.scene.frame_id
        if self.model is None:
            res.found, res.message = False, 'no trained model loaded'
            return res
        if name not in self.classes[1:]:
            res.found, res.message = False, f"unknown item '{name}' (known: {self.classes[1:]})"
            return res
        if self.rgb is None or self.depth is None:
            res.found, res.message = False, 'no camera images received yet'
            return res
        from shelf_pick_perception.detector import predict
        img = image_to_numpy(self.rgb)
        thr = float(self.get_parameter('score_threshold').value)
        low = float(self.get_parameter('log_threshold').value)
        raw = predict(self.model, img, low)          # everything, for the log
        dets = [d for d in raw if d[1] >= thr]       # what is actually used
        self._log_candidates(name, raw, thr)
        self._publish_debug(img, raw, name, thr)
        mine = [d for d in dets if self.classes[d[0]] == name]
        if not mine:
            below = [d for d in raw if self.classes[d[0]] == name]
            best = max((d[1] for d in below), default=0.0)
            res.found = False
            res.confidence = float(best)
            res.message = (f"'{name}' not detected (score >= {thr}); best raw {name} score "
                           f"{best:.2f}; saw: {[self.classes[d[0]] for d in dets] or 'nothing'}")
            self._save_debug(img, raw, name, thr, failed=True)
            return res
        centre, score, rejected = None, 0.0, []
        for label, sc, box in sorted(mine, key=lambda d: -d[1]):
            c = self._centre_from_box(name, box)
            if c is None:
                rejected.append('no depth')
            elif not self._on_shelf(c):
                rejected.append(f'outside shelf at ({c[0]:.2f}, {c[1]:.2f})')
            else:
                centre, score = c, sc
                break
        if centre is None:
            res.found = False
            res.message = f"'{name}' seen but not on the shelf ({'; '.join(rejected)})"
            return res
        res.found = True
        res.confidence = score
        res.position.header.stamp = self.get_clock().now().to_msg()
        res.position.point.x, res.position.point.y, res.position.point.z = map(float, centre)
        res.message = (f"'{name}' at ({centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f}) "
                       f"score {score:.2f}")
        self.get_logger().info(res.message)
        self._save_debug(img, raw, name, thr, failed=False)
        return res

    def _log_candidates(self, wanted, raw, thr):
        """One line per candidate, including those below the cutoff."""
        lines = []
        for label, score, box in sorted(raw, key=lambda d: -d[1]):
            used = 'USED ' if score >= thr else 'below'
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            lines.append(f'{self.classes[label]:10s} {score:.3f} {used} centre px '
                         f'({c[0]:.0f},{c[1]:.0f}) size {box[2] - box[0]:.0f}x{box[3] - box[1]:.0f}')
        self.get_logger().info(f'locate {wanted}: {len(raw)} candidates (cutoff {thr}):\n  ' +
                               ('\n  '.join(lines) if lines else 'none'))

    def _save_debug(self, img, raw, wanted, thr, failed):
        mode = self.get_parameter('save_debug_images').value
        if mode == 'none' or (mode == 'failures' and not failed):
            return
        from PIL import Image as PILImage
        out = self._annotate(img, raw, wanted, thr)
        d = self.get_parameter('debug_dir').value
        os.makedirs(d, exist_ok=True)
        stamp = self.get_clock().now().nanoseconds // 1_000_000
        path = os.path.join(d, f'locate_{wanted}_{"FAILED" if failed else "ok"}_{stamp}.png')
        PILImage.fromarray(out).save(path)
        self.get_logger().info(f'saved debug image {path}')

    def _annotate(self, img, raw, wanted, thr):
        """green: wanted item, used; yellow: wanted item, below cutoff;
        orange: other item, used; grey: other item, below cutoff."""
        out = img.copy()
        for label, score, box in raw:
            mine = self.classes[label] == wanted
            colour = ((0, 255, 0) if score >= thr else (255, 255, 0)) if mine else \
                ((255, 160, 0) if score >= thr else (128, 128, 128))
            draw_box(out, box, colour, 2 if score >= thr else 1)
        return out

    def _on_shelf(self, c):
        """Only items inside the shelf can be picked (not ones already in the tray)."""
        sh = self.scene.raw['shelf']
        return (sh['front_x'] - 0.02 <= c[0] <= sh['front_x'] + sh['depth']
                and abs(c[1]) <= sh['width'] / 2)

    def _centre_from_box(self, name, box):
        depth = self._depth_array()
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # middle 40 % of the box, valid depths only
        hw, hh = 0.2 * (x2 - x1), 0.2 * (y2 - y1)
        u0, u1 = int(max(0, cx - hw)), int(min(depth.shape[1], cx + hw + 1))
        v0, v1 = int(max(0, cy - hh)), int(min(depth.shape[0], cy + hh + 1))
        patch = depth[v0:v1, u0:u1]
        patch = patch[np.isfinite(patch) & (patch > 0.05)]
        if patch.size == 0:
            return None
        d = float(np.median(patch))
        front = self.cam.pixel_to_world(cx, cy, d)
        item = self.scene.items[name]
        half_depth = item.radius if item.shape == 'cylinder' else item.size[0] / 2
        ray = self.cam.ray_world(cx, cy)
        ray_h = np.array([ray[0], ray[1], 0.0])
        ray_h /= np.linalg.norm(ray_h)
        centre_xy = front[:2] + ray_h[:2] * half_depth
        # snap to the shelf level the item stands on
        tops = self.scene.raw['shelf']['board_tops'][:-1]
        bottom = front[2] - item.full_height / 2
        top = min(tops, key=lambda t: abs(t - bottom))
        z = top + item.full_height / 2
        return (float(centre_xy[0]), float(centre_xy[1]), z)

    def _publish_debug(self, img, raw, wanted, thr):
        out = self._annotate(img, raw, wanted, thr)
        msg = Image()
        msg.header = self.rgb.header
        msg.height, msg.width = out.shape[:2]
        msg.encoding = 'rgb8'
        msg.step = msg.width * 3
        msg.data = out.tobytes()
        self.debug_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

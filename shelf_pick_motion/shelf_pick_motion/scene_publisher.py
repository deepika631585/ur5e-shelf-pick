"""Adds the shelf, the tray and the camera to MoveIt's planning scene.

MoveIt only avoids objects it knows about. This reads the same scene.yaml that
was used to make the Gazebo world and sends the boxes to /apply_planning_scene.
Runs once and exits (started by sim.launch.py).
"""

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

from shelf_pick_description.geometry import load_scene


def default_scene_file():
    return os.path.join(get_package_share_directory('shelf_pick_description'),
                        'config', 'scene.yaml')


def _pose(xyz, quat=(0.0, 0.0, 0.0, 1.0)):
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, xyz)
    (p.orientation.x, p.orientation.y,
     p.orientation.z, p.orientation.w) = map(float, quat)
    return p


def boxes_to_collision_object(object_id, boxes, frame_id):
    """One CollisionObject made of several boxes (only boxes with collision=True)."""
    obj = CollisionObject()
    obj.id = object_id
    obj.header.frame_id = frame_id
    obj.pose = _pose((0, 0, 0))   # boxes below are given in world coordinates
    for b in boxes:
        if not b.collision:
            continue
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(v) for v in b.size]
        obj.primitives.append(prim)
        obj.primitive_poses.append(_pose(b.pos))
    obj.operation = CollisionObject.ADD
    return obj


def item_to_collision_object(item, frame_id):
    obj = CollisionObject()
    obj.id = item.name
    obj.header.frame_id = frame_id
    obj.pose = _pose(item.pos)
    prim = SolidPrimitive()
    if item.shape == 'cylinder':
        prim.type = SolidPrimitive.CYLINDER
        prim.dimensions = [float(item.height), float(item.radius)]
    else:
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(v) for v in item.size]
    obj.primitives.append(prim)
    obj.primitive_poses.append(_pose((0, 0, 0)))
    obj.operation = CollisionObject.ADD
    return obj


class ScenePublisher(Node):
    def __init__(self):
        super().__init__('scene_publisher')
        self.declare_parameter('scene_file', default_scene_file())
        # Items are not added by default: the reach test needs to get close to
        # them, and later the pick logic manages them itself.
        self.declare_parameter('include_items', False)
        self.declare_parameter('wait_timeout', 120.0)
        self.client = self.create_client(ApplyPlanningScene, 'apply_planning_scene')

    def run(self) -> bool:
        scene_file = self.get_parameter('scene_file').value
        timeout = float(self.get_parameter('wait_timeout').value)
        scene = load_scene(scene_file)
        self.get_logger().info(f'Loaded layout from {scene_file}')

        self.get_logger().info('Waiting for MoveIt (/apply_planning_scene) ...')
        if not self.client.wait_for_service(timeout_sec=timeout):
            self.get_logger().error(f'MoveIt not available after {timeout:.0f} s - is move_group running?')
            return False

        ps = PlanningScene()
        ps.is_diff = True
        ps.world.collision_objects.append(
            boxes_to_collision_object(scene.raw['shelf']['name'], scene.shelf_boxes, scene.frame_id))
        ps.world.collision_objects.append(
            boxes_to_collision_object(scene.raw['drop_area']['name'], scene.drop_boxes, scene.frame_id))
        if scene.camera_boxes:
            ps.world.collision_objects.append(
                boxes_to_collision_object('camera', scene.camera_boxes, scene.frame_id))
        if self.get_parameter('include_items').value:
            for item in scene.items.values():
                ps.world.collision_objects.append(item_to_collision_object(item, scene.frame_id))

        future = self.client.call_async(ApplyPlanningScene.Request(scene=ps))
        rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)
        if future.result() is None or not future.result().success:
            self.get_logger().error('MoveIt rejected the planning scene update')
            return False
        names = [o.id for o in ps.world.collision_objects]
        n = sum(len(o.primitives) for o in ps.world.collision_objects)
        self.get_logger().info(f'Planning scene updated: {names} ({n} collision boxes)')
        return True


def main(args=None):
    rclpy.init(args=args)
    node = ScenePublisher()
    ok = node.run()
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()

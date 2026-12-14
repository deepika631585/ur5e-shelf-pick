"""Runs once at start-up (started by sim.launch.py).

Gazebo locks every item to the hand when the robot spawns (DetachableJoint
behaviour), so this releases all items and opens the gripper, then exits.
"""

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from shelf_pick_description.geometry import load_scene
from shelf_pick_motion.gripper_client import GripperClient


def main(args=None):
    rclpy.init(args=args)
    node = Node('gripper_init')
    node.declare_parameter('scene_file', os.path.join(
        get_package_share_directory('shelf_pick_description'), 'config', 'scene.yaml'))
    scene = load_scene(node.get_parameter('scene_file').value)
    gripper = GripperClient(node, scene.items.keys())
    log = node.get_logger()
    log.info(f'Releasing items {list(scene.items)} (Gazebo attaches them at start-up) ...')
    ok = gripper.release_all(timeout=60.0)
    if ok:
        log.info('All items released.')
    else:
        log.error(f'Could not confirm release, states: {gripper.state}. '
                  'Is the Gazebo bridge running?')
    gripper.open()
    log.info('Gripper opened.')
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()

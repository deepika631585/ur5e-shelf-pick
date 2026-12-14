"""Reach and pick test using the item positions from scene.yaml (no camera).

I used this to check the shelf/tray layout and the gripper before the camera part.
    ros2 run shelf_pick_motion reach_test             # only plans, the arm does not move
    ros2 run shelf_pick_motion reach_test --execute   # moves through the pick and place poses
    ros2 run shelf_pick_motion reach_test --pick      # really picks both items and places them
When something fails it prints a short diagnosis (reachable or not, colliding links).
Restart the simulation after --pick because the items are then in the tray.
"""

import argparse
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from shelf_pick_description.geometry import (Pose, TRAY_ITEM_YAW, item_targets, load_scene,
                                              place_targets)
from shelf_pick_motion.arm_poses import HOME, READY_SHELF, READY_TRAY
from shelf_pick_motion.gripper_client import GripperClient
from shelf_pick_motion.motion_client import MotionClient, MotionResult
from shelf_pick_motion.scene_publisher import default_scene_file

def fmt(pose: Pose) -> str:
    return '(' + ', '.join(f'{v:+.3f}' for v in pose.pos) + ')'


class ReachTest:
    def __init__(self, node, scene, motion, gripper=None):
        self.node, self.scene, self.motion, self.gripper = node, scene, motion, gripper
        self.results = []   # (label, ok, message)
        self.diagnose = True

    def record(self, label, res, pose=None):
        tag = 'PASS' if res.success else 'FAIL'
        print(f'  [{tag}] {label:34s} {res.message} ({res.seconds:.1f} s)', flush=True)
        self.results.append((label, res.success, res.message))
        if not res.success and pose is not None and self.diagnose:
            print('         diagnosing ...', flush=True)
            for line in self.motion.diagnose_pose(pose):
                print('         ' + line, flush=True)
        return res.success

    def plan_only(self, items):
        print('\nPlan-only reach test (the arm does not move)')
        self.record('ready_shelf (from current pose)', self.motion.move_to_joints(READY_SHELF, True))
        self.record('ready_tray (from ready_shelf)',
                    self.motion.move_to_joints(READY_TRAY, True, start_joints=READY_SHELF))
        for name in items:
            t = item_targets(self.scene, self.scene.items[name].pos)
            res = self.motion.move_to_pose(t.pre_grasp, plan_only=True, seeds=[READY_SHELF],
                                           start_joints=READY_SHELF)
            self.record(f'{name}/pre_grasp {fmt(t.pre_grasp)}', res, t.pre_grasp)
            if res.success and res.joints:
                # the real pick slides in, lifts and backs out in straight lines
                # from the pre-grasp pose, so check exactly that
                res2 = self.motion.plan_cartesian([t.grasp, t.lift, t.retreat], res.joints)
                self.record(f'{name}/in+lift+retreat (straight lines)', res2)
        for slot, name in enumerate(items):
            p = place_targets(self.scene, slot, self.scene.items[name].full_height)
            res = self.motion.move_to_pose(p.pre_place, plan_only=True, seeds=[READY_TRAY],
                                           start_joints=READY_TRAY)
            self.record(f'{name}/pre_place slot {slot} {fmt(p.pre_place)}', res, p.pre_place)
            if res.success and res.joints:
                res2 = self.motion.plan_cartesian([p.place, p.retreat], res.joints)
                self.record(f'{name}/lower+slide out (straight lines)', res2)

    def execute(self, items):
        pick = self.gripper is not None
        print('\nExecuting the pick sequence ' +
              ('WITH the gripper (real pick and place)' if pick else 'without gripping') +
              ' - watch Gazebo / RViz', flush=True)
        if pick:
            self.gripper.open()
        self.record('ready (facing shelf)', self.motion.move_to_joints(READY_SHELF))
        for slot, name in enumerate(items):
            item = self.scene.items[name]
            # NOTE: this test uses the item positions from scene.yaml (ground
            # truth). The order pipeline uses the camera instead.
            t = item_targets(self.scene, item.pos)
            lifted_center = (item.pos[0], item.pos[1], t.lift.pos[2])
            shape = (('cylinder', item.height, item.radius) if item.shape == 'cylinder'
                     else ('box',) + tuple(item.size))
            steps = [
                ('pre_grasp', lambda: self.motion.move_to_pose(t.pre_grasp, seeds=[READY_SHELF])),
                ('approach (straight in)', lambda: self.motion.move_cartesian([t.grasp])),
            ]
            if pick:
                steps.append(('close gripper + hold', lambda: self._grip(name)))
            steps.append(('lift (straight up)', lambda: self.motion.move_cartesian([t.lift])))
            if pick:
                steps.append(('tell MoveIt the item is in hand',
                              lambda: self._moveit_attach(name, shape, lifted_center)))
            steps.append(('back out of shelf (straight)',
                          lambda: self.motion.move_cartesian([t.retreat])))
            p = place_targets(self.scene, slot, item.full_height)
            gentle = self.scene.raw['grasp'].get('place_speed', 0.1)
            steps += [
                ('above tray slot', lambda: self.motion.move_to_pose(p.pre_place, seeds=[READY_TRAY])),
                ('lower gently (straight down)',
                 lambda: self.motion.move_cartesian([p.place], speed=gentle)),
            ]
            if pick:
                steps.append(('open gripper (place)', lambda: self._release(name)))
            steps.append(('slide hand out (straight)',
                          lambda: self.motion.move_cartesian([p.retreat], speed=gentle)))
            if pick:
                steps.append(('tell MoveIt where the item now is',
                              lambda: self._mark_placed(name, shape, p.item_center)))
            lift = self.scene.raw['grasp'].get('place_exit_lift', 0.15)
            steps.append(('lift hand clear of the tray (straight up)',
                          lambda: self.motion.move_cartesian(
                              [Pose((p.retreat.pos[0], p.retreat.pos[1], p.retreat.pos[2] + lift),
                                    p.retreat.quat)])))
            for label, step in steps:
                if not self.record(f'{name}/{label}', step()):
                    print(f'  stopping {name}: step failed', flush=True)
                    if pick:
                        self.gripper.release(name)
                    break
            self.record('ready (facing shelf)', self.motion.move_to_joints(READY_SHELF))
        self.record('home', self.motion.move_to_joints(HOME))

    def _grip(self, name):
        t0 = time.monotonic()
        ok = self.gripper.grasp(name)
        return MotionResult(ok, self.gripper.last_message, time.monotonic() - t0)

    def _moveit_attach(self, name, shape, center):
        t0 = time.monotonic()
        self.gripper.attach_in_moveit(name, shape, center)
        return MotionResult(True, 'attached collision object', time.monotonic() - t0)

    def _mark_placed(self, name, shape, center):
        t0 = time.monotonic()
        margin = self.scene.raw['grasp'].get('placed_item_margin', 0.01)
        ok = self.gripper.mark_placed(name, shape, center, yaw=TRAY_ITEM_YAW, pad=margin)
        return MotionResult(ok, 'placed item added to planning scene (turned 90 deg)' if ok
                            else 'MoveIt did not confirm the placed item', time.monotonic() - t0)

    def _release(self, name):
        t0 = time.monotonic()
        ok = self.gripper.release(name)
        return MotionResult(ok, 'item released' if ok else 'Gazebo did not confirm detach',
                            time.monotonic() - t0)

    def summary(self) -> bool:
        passed = sum(ok for _, ok, _ in self.results)
        print(f'\nRESULT: {passed}/{len(self.results)} reach targets OK')
        for label, ok, msg in self.results:
            if not ok:
                print(f'  failed: {label}: {msg}')
        return passed == len(self.results)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    ap = argparse.ArgumentParser(description='UR5e shelf reach test')
    ap.add_argument('--execute', action='store_true', help='move the arm (default: plan only)')
    ap.add_argument('--pick', action='store_true',
                    help='really grasp the items and place them gently in the tray')
    ap.add_argument('--items', nargs='*', help='item names (default: all in scene.yaml)')
    ap.add_argument('--scene', default=None, help='path to scene.yaml')
    ap.add_argument('--speed', type=float, default=0.3, help='velocity scaling 0..1')
    ap.add_argument('--planning-time', type=float, default=10.0, help='seconds per plan')
    ap.add_argument('--no-diagnose', action='store_true', help='skip failure diagnosis')
    args = ap.parse_args(remove_ros_args(argv)[1:])

    rclpy.init(args=argv)
    node = Node('reach_test')
    scene = load_scene(args.scene or default_scene_file())
    items = args.items or list(scene.items)
    unknown = [i for i in items if i not in scene.items]
    if unknown:
        print(f'Unknown item(s): {unknown}. Known: {list(scene.items)}')
        return 2

    motion = MotionClient(node, frame_id=scene.frame_id,
                          velocity_scaling=args.speed, acceleration_scaling=args.speed,
                          planning_time=args.planning_time)
    print('Waiting for MoveIt (move_group) ...', flush=True)
    if not motion.wait_until_ready(timeout=60.0):
        print('MoveIt is not running. Start sim.launch.py first.')
        return 1

    gripper = GripperClient(node, scene.items.keys()) if args.pick else None
    test = ReachTest(node, scene, motion, gripper)
    test.diagnose = not args.no_diagnose
    if args.execute or args.pick:
        test.execute(items)
    else:
        test.plan_only(items)
    ok = test.summary()
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

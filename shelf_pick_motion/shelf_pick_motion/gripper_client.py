"""Small helper to control the gripper from Python.

- Fingers: we publish a target position (0.0 = closed, 0.06 m = open) on
  /gripper/left_finger/cmd_pos and /gripper/right_finger/cmd_pos.
- Holding: in Gazebo a friction-only grasp slips, so after the fingers close we
  switch on a Gazebo DetachableJoint that locks the item to the hand, and switch
  it off again when we release.
- Before locking we check the finger positions. If both fingers closed almost
  completely there is nothing between them, so the grasp is reported as missed.
- MoveIt is told when an item is in the hand, so planned paths keep it clear of the shelf.
"""

import math
import time

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64, String

OPEN = 0.06     # m per finger
CLOSED = 0.0    # commanded "closed": the fingers stop on the item and squeeze
# If both fingers end up nearly fully closed, they closed on nothing.
EMPTY_GRASP = 0.004   # m per finger

TOUCH_LINKS = ['gripper_base', 'gripper_left_finger', 'gripper_right_finger',
               'wrist_3_link', 'tool0']


class GripperClient:
    def __init__(self, node, item_names):
        self.node = node
        self.items = list(item_names)
        self._left = node.create_publisher(Float64, '/gripper/left_finger/cmd_pos', 10)
        self._right = node.create_publisher(Float64, '/gripper/right_finger/cmd_pos', 10)
        self._attach = {n: node.create_publisher(Empty, f'/gripper/{n}/attach', 10)
                        for n in self.items}
        self._detach = {n: node.create_publisher(Empty, f'/gripper/{n}/detach', 10)
                        for n in self.items}
        self.state = {n: 'unknown' for n in self.items}
        qos = QoSProfile(depth=10, durability=DurabilityPolicy.VOLATILE)
        for n in self.items:
            node.create_subscription(String, f'/gripper/{n}/state',
                                     lambda msg, n=n: self.state.__setitem__(n, msg.data), qos)
        self._scene = node.create_client(ApplyPlanningScene, 'apply_planning_scene')
        self.fingers = {}
        node.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self.last_message = ''

    def _on_joints(self, msg):
        for n, p in zip(msg.name, msg.position):
            if n.startswith('gripper_') and n.endswith('_finger_joint'):
                self.fingers[n] = p

    # --------------------------------------------------------------- basics
    def trace(self, text):
        self.node.get_logger().info(f'GRIPPER {text}')

    def fingers_text(self):
        if len(self.fingers) < 2:
            return 'finger positions unknown (no joint states yet)'
        l = self.fingers.get('gripper_left_finger_joint', float('nan'))
        r = self.fingers.get('gripper_right_finger_joint', float('nan'))
        return f'fingers L={l * 1000:.1f} mm R={r * 1000:.1f} mm (opening {(l + r) * 1000:.0f} mm)'

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def set_fingers(self, value, settle=1.0):
        for _ in range(3):                     # repeat: publishers may still be connecting
            self._left.publish(Float64(data=float(value)))
            self._right.publish(Float64(data=float(value)))
            self.spin_for(0.05)
        self.spin_for(settle)

    def open(self, settle=1.0):
        self.set_fingers(OPEN, settle)

    def close(self, settle=1.2):
        self.set_fingers(CLOSED, settle)

    # ------------------------------------------------------- hold / release
    def grasp(self, item) -> bool:
        """Close on the item and lock it to the hand. Returns True on success.

        The lock (Gazebo DetachableJoint) would also "hold" an item the
        fingers missed, so we first check the finger positions: if both
        fingers closed (almost) completely, nothing is between them and the
        grasp is reported as missed instead of locking the item.

        Call attach_in_moveit() after lifting the item off the shelf (while it
        still touches the board MoveIt would count that as a collision)."""
        self.trace(f'{item}: close command sent; before: {self.fingers_text()}')
        self.close()
        gap = self.finger_gap()
        self.trace(f'{item}: after closing: {self.fingers_text()}')
        if gap is not None and gap < 2 * EMPTY_GRASP:
            self.last_message = f'grasp missed: fingers closed on nothing (opening {gap*1000:.0f} mm)'
            self.trace(f'{item}: {self.last_message}; opening again')
            self.open()
            return False
        self._send(self._attach[item])
        ok = self._wait_state(item, 'attached', 2.0)
        self.trace(f'{item}: hold requested, Gazebo state now "{self.state[item]}"')
        self.last_message = (f'item held (finger opening {gap*1000:.0f} mm)' if ok and gap is not None
                             else 'item held' if ok else 'Gazebo did not confirm the hold')
        return ok

    def finger_gap(self):
        """Sum of both finger openings in metres, or None if unknown."""
        if len(self.fingers) < 2:
            return None
        return sum(self.fingers.values())

    def attach_in_moveit(self, item, shape, center_world):
        """Tell MoveIt the hand now carries the item, so planned paths keep
        it clear of the shelf. shape: ('cylinder', h, r) or ('box', sx, sy, sz)."""
        self._moveit_attach(item, shape, center_world)

    def release(self, item) -> bool:
        """Unlock the item and open the fingers. Returns True if Gazebo confirms."""
        self.trace(f'{item}: release requested; {self.fingers_text()}')
        self._send(self._detach[item])
        ok = self._wait_state(item, 'detached', 2.0)
        self.open()
        self._moveit_detach(item)
        self.trace(f'{item}: Gazebo state now "{self.state[item]}", {self.fingers_text()}')
        return ok

    def release_all(self, timeout=20.0) -> bool:
        """Used at start-up: Gazebo's DetachableJoint attaches every item when
        the robot spawns, so detach them all until Gazebo confirms."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            pending = [n for n in self.items if self.state[n] != 'detached']
            if not pending:
                return True
            for n in pending:
                self._detach[n].publish(Empty())
            self.spin_for(0.5)
        return False

    def detach_in_moveit(self, item):
        """Forget the held item in MoveIt only (Gazebo keeps holding it)."""
        self._moveit_detach(item)

    def mark_placed(self, item, shape, center_world, yaw=0.0, pad=0.0) -> bool:
        """Add a placed item to MoveIt's world so later moves avoid it.

        yaw: how far the item is turned about z compared with how it stood on
        the shelf (items are placed in the tray with the hand turned 90 deg).
        pad: extra margin (m) added on every side, because the item may stand
        a few mm away from the planned spot. Returns True if MoveIt accepted it."""
        obj = self._collision_object(item, shape, center_world, yaw, pad)
        ps = PlanningScene(is_diff=True)
        ps.robot_state.is_diff = True
        ps.world.collision_objects = [obj]
        return self._apply(ps)

    # ------------------------------------------------------------ internals
    def _send(self, pub):
        for _ in range(3):
            pub.publish(Empty())
            self.spin_for(0.05)

    def _wait_state(self, item, wanted, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.state[item] == wanted:
                return True
            self.spin_for(0.05)
        return False

    def _apply(self, scene: PlanningScene) -> bool:
        if not self._scene.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().warn('apply_planning_scene not available')
            return False
        fut = self._scene.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
        res = fut.result()
        return bool(res is not None and res.success)

    def _moveit_attach(self, item, shape, pose_world):
        """shape: ('cylinder', height, radius) or ('box', sx, sy, sz); pose_world: (x, y, z)."""
        obj = self._collision_object(item, shape, pose_world)
        aco = AttachedCollisionObject(link_name='tool0', object=obj, touch_links=TOUCH_LINKS)
        ps = PlanningScene(is_diff=True)
        ps.robot_state.is_diff = True
        ps.robot_state.attached_collision_objects = [aco]
        self._apply(ps)

    def _collision_object(self, item, shape, pose_world, yaw=0.0, pad=0.0):
        obj = CollisionObject()
        obj.id = item
        obj.header.frame_id = 'world'
        prim = SolidPrimitive()
        if shape[0] == 'cylinder':
            prim.type = SolidPrimitive.CYLINDER
            prim.dimensions = [float(shape[1]) + 2 * pad, float(shape[2]) + pad]
        else:
            prim.type = SolidPrimitive.BOX
            prim.dimensions = [float(v) + 2 * pad for v in shape[1:]]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pose_world)
        p.orientation.z = math.sin(yaw / 2)
        p.orientation.w = math.cos(yaw / 2)
        obj.pose.orientation.w = 1.0
        obj.primitives = [prim]
        obj.primitive_poses = [p]
        obj.operation = CollisionObject.ADD
        return obj

    def _moveit_detach(self, item):
        aco = AttachedCollisionObject(link_name='tool0')
        aco.object.id = item
        aco.object.operation = CollisionObject.REMOVE
        ps = PlanningScene(is_diff=True)
        ps.robot_state.is_diff = True
        ps.robot_state.attached_collision_objects = [aco]
        gone = CollisionObject(id=item, operation=CollisionObject.REMOVE)
        gone.header.frame_id = 'world'
        ps.world.collision_objects = [gone]
        self._apply(ps)

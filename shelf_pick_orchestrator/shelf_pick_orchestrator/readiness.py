"""Checks that the simulation is really ready before the first move.

I added this after an order sent right after start-up failed with
START_STATE_IN_COLLISION: MoveIt did not have the joint states yet, so it used
0 for every joint, and in that pose the arm is inside the shelf.

The checks (all must pass):
  1. sim clock is running (more than 3 s)
  2. fresh joint states for the 6 arm joints and the 2 fingers
  3. arm controller and joint_state_broadcaster are active
  4. shelf, tray and camera are in MoveIt's planning scene
  5. MoveIt says the current robot pose is collision free
     (if not, the colliding parts are printed)
"""

import time

import rclpy
from controller_manager_msgs.srv import ListControllers
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene
from rclpy.time import Time
from sensor_msgs.msg import JointState

UR_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
FINGER_JOINTS = ['gripper_left_finger_joint', 'gripper_right_finger_joint']


class SystemReadiness:
    def __init__(self, node, motion, scene_objects, arm_controller,
                 min_sim_time=3.0, max_age=1.0):
        self.node = node
        self.motion = motion
        self.scene_objects = list(scene_objects)
        self.controllers = [arm_controller, 'joint_state_broadcaster']
        self.min_sim_time = min_sim_time
        self.max_age = max_age
        self.joint_stamp = {}         # joint name -> last header stamp (Time)
        node.create_subscription(JointState, '/joint_states', self._on_joints, 20)
        self._ctrl = node.create_client(ListControllers, '/controller_manager/list_controllers')
        self._scene = node.create_client(GetPlanningScene, 'get_planning_scene')

    def _on_joints(self, msg):
        stamp = Time.from_msg(msg.header.stamp, clock_type=self.node.get_clock().clock_type)
        for name in msg.name:
            self.joint_stamp[name] = stamp

    # ------------------------------------------------------------ checks
    def _call(self, client, request, timeout=5.0):
        if not client.wait_for_service(timeout_sec=1.0):
            return None
        fut = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        return fut.result() if fut.done() else None

    def check_clock(self):
        now = self.node.get_clock().now().nanoseconds / 1e9
        ok = now >= self.min_sim_time
        return ok, f'sim time {now:.2f} s (need >= {self.min_sim_time:.1f} s)'

    def check_joints(self):
        now = self.node.get_clock().now()
        missing, stale = [], []
        for j in UR_JOINTS + FINGER_JOINTS:
            if j not in self.joint_stamp:
                missing.append(j)
            elif (now - self.joint_stamp[j]).nanoseconds / 1e9 > self.max_age:
                stale.append(j)
        if missing or stale:
            return False, f'missing {missing} stale {stale}'
        return True, f'{len(UR_JOINTS) + len(FINGER_JOINTS)} joints fresh'

    def check_controllers(self):
        res = self._call(self._ctrl, ListControllers.Request())
        if res is None:
            return False, 'controller_manager not answering'
        states = {c.name: c.state for c in res.controller}
        bad = {n: states.get(n, 'not loaded') for n in self.controllers if states.get(n) != 'active'}
        return (not bad), ('active: ' + ', '.join(self.controllers)) if not bad else f'not active: {bad}'

    def check_scene(self):
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        res = self._call(self._scene, req)
        if res is None:
            return False, 'MoveIt get_planning_scene not answering'
        have = {o.id for o in res.scene.world.collision_objects}
        missing = [o for o in self.scene_objects if o not in have]
        return (not missing), (f'objects {sorted(have)}' if not missing else f'missing {missing}')

    def check_start_state(self):
        valid, contacts = self.motion.current_state_report()
        if valid is None:
            return False, 'check_state_validity not answering'
        if valid:
            return True, 'current robot state is collision-free'
        return False, 'current state in collision: ' + (', '.join(contacts) or 'no contacts reported')

    def check(self):
        results = []
        for name, fn in (('sim clock', self.check_clock), ('joint states', self.check_joints),
                         ('controllers', self.check_controllers),
                         ('planning scene', self.check_scene), ('start state', self.check_start_state)):
            ok, detail = fn()
            results.append((name, ok, detail))
            if not ok:
                break          # later checks depend on earlier ones
        return all(r[1] for r in results) and len(results) == 5, results

    def wait(self, timeout=300.0, log_every=5.0):
        """Block until every check passes. Returns (ok, results)."""
        end = time.monotonic() + timeout
        last_log = 0.0
        results = []
        while rclpy.ok() and time.monotonic() < end:
            # let /clock and /joint_states arrive between checks
            t_spin = time.monotonic() + 0.5
            while time.monotonic() < t_spin:
                rclpy.spin_once(self.node, timeout_sec=0.05)
            ok, results = self.check()
            if ok:
                return True, results
            if time.monotonic() - last_log > log_every:
                last_log = time.monotonic()
                name, _, detail = results[-1]
                self.node.get_logger().info(f'waiting for readiness - {name}: {detail}')
        return False, results

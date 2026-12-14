"""Python helper for MoveIt.

It talks to the move_group node that the MoveIt launch already starts, using its
normal ROS 2 actions and services (/move_action, /compute_cartesian_path,
/execute_trajectory, /compute_ik, /check_state_validity, /compute_fk).
So no extra library and no C++ is needed.

Main functions:
  move_to_pose()   IK first, then plan to the joint angles (see the comments there)
  move_to_joints() plan and move to given joint angles
  move_cartesian() straight-line move; only runs if the whole line is possible
The calls wait until the motion is done.
"""

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import rclpy
from geometry_msgs.msg import Pose as PoseMsg
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint,
                             MoveItErrorCodes, OrientationConstraint,
                             PositionConstraint)
from moveit_msgs.srv import GetCartesianPath, GetPositionFK, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from shape_msgs.msg import SolidPrimitive

def _error_names():
    """Map MoveIt error numbers to names, e.g. 1 -> 'SUCCESS', -1 -> 'PLANNING_FAILED'.

    ROS 2 message constants live on the message's metaclass, so we look there.
    """
    names = {}
    for key in dir(type(MoveItErrorCodes)) + dir(MoveItErrorCodes):
        if key.isupper() and not key.startswith('_'):
            try:
                value = getattr(MoveItErrorCodes, key)
            except AttributeError:
                continue
            if isinstance(value, int):
                names[value] = key
    return names


ERROR_NAMES = _error_names()


# Joint limits of the UR5e (ur_description joint_limits.yaml): every joint
# turns +-360 deg except the elbow (+-180 deg).
JOINT_LIMIT = [2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi]


def unwind(q, ref):
    """Shift each joint by whole turns (2*pi) to be as close as possible to ref.

    The hand pose is unchanged (a full turn is a full turn) but the arm moves
    much less. Example: wrist at -258 deg with ref -90 deg -> +102 deg.
    """
    out = []
    for v, r, lim in zip(q, ref, JOINT_LIMIT):
        best = v
        for k in (-2, -1, 1, 2):
            c = v + k * 2 * math.pi
            if abs(c) <= lim + 1e-6 and abs(c - r) < abs(best - r):
                best = c
        out.append(best)
    return out


@dataclass
class MotionResult:
    success: bool
    message: str
    seconds: float = 0.0
    joints: Optional[Dict[str, float]] = None   # goal joint angles, when known


def to_pose_msg(pose) -> PoseMsg:
    """Accepts shelf_pick_description.geometry.Pose or a geometry_msgs Pose."""
    if isinstance(pose, PoseMsg):
        return pose
    p = PoseMsg()
    p.position.x, p.position.y, p.position.z = map(float, pose.pos)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, pose.quat)
    return p


class MotionClient:
    def __init__(self, node, group='ur_manipulator', ee_link='tool0', frame_id='world',
                 velocity_scaling=0.3, acceleration_scaling=0.3, planning_time=5.0,
                 planning_attempts=5):
        self.node = node
        self.group = group
        self.ee_link = ee_link
        self.frame_id = frame_id
        self.velocity_scaling = velocity_scaling
        self.acceleration_scaling = acceleration_scaling
        self.planning_time = planning_time
        self.planning_attempts = planning_attempts
        self._move = ActionClient(node, MoveGroup, 'move_action')
        self._exec = ActionClient(node, ExecuteTrajectory, 'execute_trajectory')
        self._cart = node.create_client(GetCartesianPath, 'compute_cartesian_path')
        self._ik = node.create_client(GetPositionIK, 'compute_ik')
        self._validity = node.create_client(GetStateValidity, 'check_state_validity')
        self._fk = node.create_client(GetPositionFK, 'compute_fk')

    # ---------------------------------------------------------------- setup
    def wait_until_ready(self, timeout=60.0) -> bool:
        ok = self._move.wait_for_server(timeout_sec=timeout)
        ok = ok and self._exec.wait_for_server(timeout_sec=timeout)
        ok = ok and self._cart.wait_for_service(timeout_sec=timeout)
        ok = ok and self._ik.wait_for_service(timeout_sec=timeout)
        ok = ok and self._validity.wait_for_service(timeout_sec=timeout)
        return ok

    # ---------------------------------------------------------------- goals
    def move_to_pose(self, pose, plan_only=False, seeds=None, pos_tol=0.002,
                     rot_tol=0.01, start_joints=None) -> MotionResult:
        """Plan (and unless plan_only, execute) so that ee_link reaches pose.

        Why two steps: given only a pose, MoveIt's planner must find joint
        angles itself, using the KDL solver with a 5 ms budget per try. For
        poses where the arm is folded or turned far round it often fails
        (this happened in the first reach test). So we first ask MoveIt's
        /compute_ik service for collision-free joint solutions near good
        guesses (see ik_candidates), and plan to the nearest one; if that
        plan fails, the next candidate is tried (up to 3). Only if no IK
        solution is found do we fall back to a plain pose goal.
        """
        t0 = time.monotonic()
        cands = self.ik_candidates(pose, seeds)
        if cands:
            self.node.get_logger().info(
                'IK candidates (deg, nearest to the seed first): ' +
                ' | '.join(f'{[round(math.degrees(v)) for v in q]} d={d:.2f}' for q, d in cands))
        tried = []
        for rank, (q, dist) in enumerate(cands[:3]):
            res = self.move_to_joints(dict(zip(self.UR_JOINTS, q)), plan_only,
                                      start_joints=start_joints, attempts=2)
            deg = [round(math.degrees(v)) for v in q]
            if res.success:
                res.joints = dict(zip(self.UR_JOINTS, q))
                res.seconds = time.monotonic() - t0
                res.message += f' (IK + joint goal #{rank + 1}, deg {deg})'
                return res
            tried.append(f'#{rank + 1} {deg}: {res.message}')
        if tried:
            return MotionResult(False, 'all IK candidates failed: ' + '; '.join(tried),
                                time.monotonic() - t0)
        res = self._pose_goal(pose, plan_only, pos_tol, rot_tol, start_joints)
        res.seconds = time.monotonic() - t0
        res.message += ' (pose goal, IK found nothing)'
        return res

    def ik_candidates(self, pose, seeds, per_seed=3, spread=0.25):
        """Collision-free IK solutions, closest to the first seed first.

        MoveIt's /compute_ik restarts from random guesses when its first try
        from our seed does not converge in time, so one call can return an
        unusual arm shape (seen: shoulder turned -186 deg, elbow down) that
        needs a huge sweep to reach. We therefore ask several times from the
        seed and from slightly shifted seeds, unwind every answer towards the
        seed, and sort by distance (largest single-joint change, radians).
        The usual elbow-up shape near the seed comes first, so poses that
        already worked keep using the same arm shape.
        """
        rng = random.Random(1)
        seed_lists = [[s[j] for j in self.UR_JOINTS] for s in (seeds or [])]
        ref = seed_lists[0] if seed_lists else None
        tries = []
        for sl in seed_lists:
            tries.append(sl)
            for _ in range(per_seed - 1):
                tries.append([v + rng.uniform(-spread, spread) for v in sl])
        tries.append(None)                                  # current state
        found = []
        for seed in tries:
            sol = self._solve_ik(pose, avoid_collisions=True, seed=seed, timeout=0.5)
            if sol is None:
                continue
            pos = dict(zip(sol.joint_state.name, sol.joint_state.position))
            q = [pos[j] for j in self.UR_JOINTS]
            r = ref if ref is not None else (seed if seed is not None else [0.0] * 6)
            q = unwind(q, r)
            d = max(abs(a - b) for a, b in zip(q, r))
            if all(max(abs(a - b) for a, b in zip(q, q2)) > 0.05 for q2, _ in found):
                found.append((q, d))
        found.sort(key=lambda c: c[1])
        return found

    def _pose_goal(self, pose, plan_only, pos_tol, rot_tol, start_joints=None) -> MotionResult:
        msg = to_pose_msg(pose)
        pc = PositionConstraint()
        pc.header.frame_id = self.frame_id
        pc.link_name = self.ee_link
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[pos_tol])
        region_pose = PoseMsg()
        region_pose.position = msg.position
        region_pose.orientation.w = 1.0
        pc.constraint_region = BoundingVolume(primitives=[sphere], primitive_poses=[region_pose])
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = self.frame_id
        oc.link_name = self.ee_link
        oc.orientation = msg.orientation
        oc.absolute_x_axis_tolerance = rot_tol
        oc.absolute_y_axis_tolerance = rot_tol
        oc.absolute_z_axis_tolerance = rot_tol
        oc.weight = 1.0
        return self._send_goal(Constraints(position_constraints=[pc],
                                           orientation_constraints=[oc]), plan_only, start_joints)

    def move_to_joints(self, joints: Dict[str, float], plan_only=False, tol=0.01,
                       start_joints=None, attempts=3) -> MotionResult:
        """Plan (and execute) to joint angles. start_joints: plan as if the arm
        started there (only meaningful with plan_only=True)."""
        cons = Constraints()
        for name, value in joints.items():
            cons.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(value),
                tolerance_above=tol, tolerance_below=tol, weight=1.0))
        return self._send_goal(cons, plan_only, start_joints, attempts)

    def plan_cartesian(self, poses: List, start_joints: Dict[str, float],
                       min_fraction=0.999, step=0.01) -> MotionResult:
        """Check (without moving) that ee_link can follow the poses in straight
        lines, starting from start_joints. This is how the real pick moves."""
        t0 = time.monotonic()
        req = GetCartesianPath.Request()
        req.header.frame_id = self.frame_id
        req.start_state.is_diff = True
        req.start_state.joint_state.name = list(start_joints)
        req.start_state.joint_state.position = [float(v) for v in start_joints.values()]
        req.group_name = self.group
        req.link_name = self.ee_link
        req.waypoints = [to_pose_msg(p) for p in poses]
        req.max_step = step
        req.avoid_collisions = True
        res = self._call(self._cart.call_async(req), 30.0)
        if res is None:
            return MotionResult(False, 'cartesian path service timed out', time.monotonic() - t0)
        ok = res.fraction >= min_fraction
        return MotionResult(ok, f'{res.fraction:.0%} of the straight-line path is possible',
                            time.monotonic() - t0)

    def move_cartesian(self, poses: List, min_fraction=0.999, step=0.01,
                       speed=None) -> MotionResult:
        """Move ee_link through the poses in straight lines, then execute.

        Only a COMPLETE straight-line path is executed (min_fraction 0.999).
        A partial path is never executed or counted as success; instead the
        first waypoint that could not be reached is diagnosed (no IK near the
        arm's current shape, or which links/objects collide there).
        speed (0..1) overrides the velocity/acceleration scaling, e.g. 0.1
        for gentle placing."""
        t0 = time.monotonic()
        req = GetCartesianPath.Request()
        req.header.frame_id = self.frame_id
        req.start_state.is_diff = True
        req.group_name = self.group
        req.link_name = self.ee_link
        req.waypoints = [to_pose_msg(p) for p in poses]
        req.max_step = step
        req.avoid_collisions = True
        vel = self.velocity_scaling if speed is None else speed
        acc = self.acceleration_scaling if speed is None else speed
        for field, value in (('max_velocity_scaling_factor', vel),
                             ('max_acceleration_scaling_factor', acc)):
            if hasattr(req, field):          # field names differ between MoveIt versions
                setattr(req, field, value)
        res = self._call(self._cart.call_async(req), 30.0)
        if res is None:
            return MotionResult(False, 'cartesian path service timed out')
        if res.fraction < min_fraction:
            why = self._diagnose_cartesian_stop(res.solution, poses[-1], step)
            return MotionResult(False, f'only {res.fraction:.1%} of the straight-line path is '
                                       f'possible, nothing executed; {why}',
                                time.monotonic() - t0)
        goal = ExecuteTrajectory.Goal(trajectory=res.solution)
        result = self._run_action(self._exec, goal, 60.0)
        if result is None:
            return MotionResult(False, 'trajectory execution timed out')
        ok = result.error_code.val == MoveItErrorCodes.SUCCESS
        return MotionResult(ok, f'{self._code(result.error_code.val)} '
                                f'({res.fraction:.1%} of straight line planned)', time.monotonic() - t0)

    def _diagnose_cartesian_stop(self, trajectory, goal_pose, step):
        """Why did the straight line stop? Look 1 step past the last reached point."""
        try:
            jt = trajectory.joint_trajectory
            if not jt.points:
                return 'no point of the path was reachable'
            last = dict(zip(jt.joint_names, jt.points[-1].positions))
            seed = [last[j] for j in self.UR_JOINTS]
            # where is the hand at the last reached point?
            fk_req = GetPositionFK.Request()
            fk_req.header.frame_id = self.frame_id
            fk_req.fk_link_names = [self.ee_link]
            fk_req.robot_state.joint_state.name = list(self.UR_JOINTS)
            fk_req.robot_state.joint_state.position = seed
            fk = self._call(self._fk.call_async(fk_req), 5.0) if self._fk.wait_for_service(2.0) else None
            if fk is None or not fk.pose_stamped:
                return 'could not compute where the path stopped'
            reached = fk.pose_stamped[0].pose
            g = to_pose_msg(goal_pose)
            a = (reached.position.x, reached.position.y, reached.position.z)
            b = (g.position.x, g.position.y, g.position.z)
            dist = math.dist(a, b)
            f = min(1.0, step / dist) if dist > 1e-6 else 1.0
            nxt = PoseMsg()
            nxt.position.x, nxt.position.y, nxt.position.z = [u + f * (v - u) for u, v in zip(a, b)]
            nxt.orientation = g.orientation
            where = (f'stopped at hand ({a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}), '
                     f'{dist * 100:.1f} cm short of the goal')
            sol = self._solve_ik(nxt, avoid_collisions=False, seed=seed, timeout=0.5)
            if sol is None:
                return where + '; next waypoint: no IK solution near the current arm shape ' \
                               '(reach / joint limit / wrist singularity)'
            jump = max(abs(p - s) for p, s in zip(
                [dict(zip(sol.joint_state.name, sol.joint_state.position))[j] for j in self.UR_JOINTS],
                seed))
            req = GetStateValidity.Request(robot_state=sol, group_name=self.group)
            val = self._call(self._validity.call_async(req), 5.0)
            if val is not None and not val.valid:
                pairs = sorted({' <-> '.join(sorted((c.contact_body_1, c.contact_body_2)))
                                for c in val.contacts})
                return where + '; next waypoint in collision: ' + (', '.join(pairs) or 'no pairs reported')
            return where + f'; next waypoint is collision-free with IK (largest joint change ' \
                           f'{math.degrees(jump):.0f} deg) - likely an IK jump/convergence limit'
        except Exception as e:   # diagnosis must never break the motion call
            return f'diagnosis failed: {e!r}'

    # ------------------------------------------------------------ diagnosis
    UR_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

    def diagnose_pose(self, pose, tries=8) -> List[str]:
        """Explain why MoveIt cannot reach a pose. Returns printable lines.

        Step 1: inverse kinematics IGNORING collisions, from several random
                start guesses. No solution at all -> the pose is out of reach.
        Step 2: inverse kinematics WITH collision checking. A solution here
                means the goal is fine and only the path search failed.
        Step 3: for each collision-ignoring solution, ask MoveIt which bodies
                touch, and count how often each pair appears.
        """
        if not (self._ik.wait_for_service(timeout_sec=5.0)
                and self._validity.wait_for_service(timeout_sec=5.0)):
            return ['diagnosis unavailable: compute_ik / check_state_validity services not found']
        rng = random.Random(0)
        free_solutions = []
        for _ in range(tries):
            seed = [rng.uniform(-3.1, 3.1) for _ in self.UR_JOINTS]
            sol = self._solve_ik(pose, avoid_collisions=False, seed=seed)
            if sol is not None:
                free_solutions.append(sol)
        if not free_solutions:
            return [f'step 1: no IK solution in {tries} tries even ignoring collisions '
                    '-> pose is out of reach / orientation impossible for the arm']
        lines = [f'step 1: {len(free_solutions)}/{tries} IK solutions when ignoring collisions '
                 '-> the arm CAN reach this pose kinematically']
        ok = self._solve_ik(pose, avoid_collisions=True, seed=None, timeout=2.0)
        if ok is not None:
            lines.append('step 2: a collision-free IK solution exists '
                         f'(deg {self._deg(ok)}) -> goal is valid; the path planner '
                         'ran out of time. Try a longer planning time.')
            return lines
        lines.append('step 2: no collision-free IK solution found in 2 s '
                     '-> the solutions found collide with something')
        counts = {}
        for sol in free_solutions:
            req = GetStateValidity.Request(robot_state=sol, group_name=self.group)
            res = self._call(self._validity.call_async(req), 10.0)
            if res is None:
                continue
            pairs = {tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts}
            if not pairs and not res.valid:
                pairs = {('(invalid state, no contacts reported)', 'e.g. joint limits / constraints')}
            for p in pairs:
                counts[p] = counts.get(p, 0) + 1
        lines.append(f'step 3: collisions seen across the {len(free_solutions)} solutions:')
        for (a, b), n in sorted(counts.items(), key=lambda kv: -kv[1]):
            lines.append(f'        {a:>22s} <-> {b:<22s} in {n}/{len(free_solutions)} solutions')
        return lines

    def current_state_report(self):
        """Is MoveIt's CURRENT robot state collision-free?

        Returns (valid, ['link_a <-> object_b', ...]), or (None, []) if the
        check_state_validity service does not answer. Collision checking is
        MoveIt's normal one (the same as for planning)."""
        if not self._validity.wait_for_service(timeout_sec=2.0):
            return None, []
        req = GetStateValidity.Request(group_name=self.group)
        req.robot_state.is_diff = True          # empty diff = current state
        res = self._call(self._validity.call_async(req), 10.0)
        if res is None:
            return None, []
        pairs = sorted({' <-> '.join(sorted((c.contact_body_1, c.contact_body_2)))
                        for c in res.contacts})
        return bool(res.valid), pairs

    def _solve_ik(self, pose, avoid_collisions, seed, timeout=0.5):
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = self.group
        ik.ik_link_name = self.ee_link
        ik.avoid_collisions = avoid_collisions
        ik.pose_stamped.header.frame_id = self.frame_id
        ik.pose_stamped.pose = to_pose_msg(pose)
        ik.timeout.sec = int(timeout)
        ik.timeout.nanosec = int((timeout % 1.0) * 1e9)
        ik.robot_state.is_diff = True
        if seed is not None:
            ik.robot_state.joint_state.name = list(self.UR_JOINTS)
            ik.robot_state.joint_state.position = [float(v) for v in seed]
        res = self._call(self._ik.call_async(req), timeout + 10.0)
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        return res.solution

    def _deg(self, robot_state):
        js = robot_state.joint_state
        pos = dict(zip(js.name, js.position))
        return [round(math.degrees(pos[j])) for j in self.UR_JOINTS if j in pos]

    # ------------------------------------------------------------- internals
    def _send_goal(self, constraints: Constraints, plan_only: bool,
                   start_joints=None, attempts=3) -> MotionResult:
        """Planning is random (OMPL). If MoveIt rejects a plan, try again
        (up to `attempts` times) before reporting failure."""
        t0 = time.monotonic()
        res = None
        for i in range(attempts):
            res = self._send_goal_once(constraints, plan_only, start_joints)
            if res.success:
                break
            self.node.get_logger().warn(f'motion attempt {i + 1}/{attempts} failed: {res.message}')
        res.seconds = time.monotonic() - t0
        return res

    def _send_goal_once(self, constraints, plan_only, start_joints) -> MotionResult:
        t0 = time.monotonic()
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = self.group
        r.num_planning_attempts = self.planning_attempts
        r.allowed_planning_time = self.planning_time
        r.max_velocity_scaling_factor = self.velocity_scaling
        r.max_acceleration_scaling_factor = self.acceleration_scaling
        r.workspace_parameters.header.frame_id = self.frame_id
        r.workspace_parameters.min_corner.x = r.workspace_parameters.min_corner.y = -1.5
        r.workspace_parameters.min_corner.z = -0.1
        r.workspace_parameters.max_corner.x = r.workspace_parameters.max_corner.y = 1.5
        r.workspace_parameters.max_corner.z = 1.8
        r.start_state.is_diff = True
        if start_joints:
            r.start_state.joint_state.name = list(start_joints)
            r.start_state.joint_state.position = [float(v) for v in start_joints.values()]
        r.goal_constraints = [constraints]
        o = goal.planning_options
        o.plan_only = plan_only
        o.look_around = False
        o.replan = False
        o.planning_scene_diff.is_diff = True
        o.planning_scene_diff.robot_state.is_diff = True
        result = self._run_action(self._move, goal, self.planning_time + 60.0)
        if result is None:
            return MotionResult(False, 'move_group did not answer in time', time.monotonic() - t0)
        ok = result.error_code.val == MoveItErrorCodes.SUCCESS
        return MotionResult(ok, self._code(result.error_code.val), time.monotonic() - t0)

    def _run_action(self, client, goal, timeout):
        handle = self._call(client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            return None
        wrapped = self._call(handle.get_result_async(), timeout)
        return None if wrapped is None else wrapped.result

    def _call(self, future, timeout) -> Optional[object]:
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        return future.result() if future.done() else None

    @staticmethod
    def _code(val) -> str:
        return ERROR_NAMES.get(val, f'error code {val}')

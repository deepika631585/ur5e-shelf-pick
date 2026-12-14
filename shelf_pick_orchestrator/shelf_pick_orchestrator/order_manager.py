"""Order manager node: listens on /order and does the whole pick and place.

Topics and services:
  /order          (sub)  shelf_pick_interfaces/Order        order_id + list of item names
  /order_status   (pub)  shelf_pick_interfaces/OrderStatus  progress of each order
  /locate_item    (srv)  asks the camera node where an item is
  MoveIt and the gripper through shelf_pick_motion

Steps for every item (each step is published on /order_status):
  check name   -> unknown name: ITEM_FAILED
  park arm     -> arm turned to the tray side so the camera can see the shelf
  LOCATING     -> ask /locate_item; not found: ITEM_FAILED
  PICKING      -> pre-grasp, straight in, close gripper, lift, back out
  PLACING      -> above the next free tray slot, lower slowly, open, slide out,
                  lift the open hand straight up clear of the tray
  ITEM_DONE
After all items: ORDER_DONE, or ORDER_FAILED with how many were delivered.
If a step fails the arm recovers (the item is put back if possible) and the node
keeps running, so the next order still works. Orders that arrive while one is
running wait in a queue.

Orders are only started after the readiness checks pass (readiness.py). Then
the node prints "Ready for orders on /order".

Example:
  ros2 topic pub --once /order shelf_pick_interfaces/msg/Order \
      "{order_id: 'o1', items: ['cola_can']}"
  ros2 topic echo /order_status
"""

import collections
import os
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from shelf_pick_description.geometry import (Pose, TRAY_ITEM_YAW, item_targets, load_scene,
                                              place_targets, slot_count)
from shelf_pick_interfaces.msg import Order, OrderStatus
from shelf_pick_interfaces.srv import LocateItem
from shelf_pick_motion.arm_poses import HOME, READY_SHELF, READY_TRAY
from shelf_pick_motion.gripper_client import GripperClient
from shelf_pick_motion.motion_client import MotionClient
from shelf_pick_orchestrator.readiness import SystemReadiness


class StepFailed(Exception):
    pass


class OrderManager(Node):
    def __init__(self):
        super().__init__('order_manager')
        share = get_package_share_directory('shelf_pick_description')
        self.declare_parameter('scene_file', os.path.join(share, 'config', 'scene.yaml'))
        self.declare_parameter('speed', 0.3)
        self.declare_parameter('arm_controller', 'scaled_joint_trajectory_controller')
        self.declare_parameter('min_sim_time', 3.0)
        self.scene = load_scene(self.get_parameter('scene_file').value)
        self.aliases = {}
        for it in self.scene.raw['items']:
            self.aliases[it['name'].lower()] = it['name']
            for a in it.get('aliases', []):
                self.aliases[a.lower()] = it['name']
        speed = float(self.get_parameter('speed').value)
        self.motion = MotionClient(self, frame_id=self.scene.frame_id,
                                   velocity_scaling=speed, acceleration_scaling=speed)
        self.gripper = GripperClient(self, self.scene.items.keys())
        self.locate = self.create_client(LocateItem, 'locate_item')
        self.status_pub = self.create_publisher(OrderStatus, '/order_status', 10)
        self.create_subscription(Order, '/order', self._on_order, 10)
        scene_objects = [self.scene.raw['shelf']['name'], self.scene.raw['drop_area']['name']]
        if self.scene.camera_boxes:
            scene_objects.append('camera')
        self.readiness = SystemReadiness(
            self, self.motion, scene_objects,
            arm_controller=self.get_parameter('arm_controller').value,
            min_sim_time=float(self.get_parameter('min_sim_time').value))
        self.ready = False
        self._holding = None     # item locked in the hand (Gazebo)
        self._pick = None        # {'name', 't' (ItemTargets), 'stage'} while picking
        self.queue = collections.deque()
        self.next_slot = 0
        self.order_count = 0
        self.get_logger().info('order_manager started; /order is subscribed. Orders are queued '
                               'until the system readiness checks pass.')

    # ------------------------------------------------------------------ io
    def _on_order(self, msg):
        self.order_count += 1
        oid = msg.order_id or f'order_{self.order_count}'
        self.queue.append((oid, list(msg.items)))
        note = '' if self.ready else '; waiting for the system to be ready'
        self.status(oid, '', OrderStatus.RECEIVED,
                    f'received {list(msg.items)} (queue length {len(self.queue)}){note}',
                    0, len(msg.items))

    def status(self, oid, item, state, text, done, total):
        m = OrderStatus()
        m.stamp = self.get_clock().now().to_msg()
        m.order_id, m.item, m.state, m.message = oid, item, state, text
        m.items_done, m.items_total = done, total
        self.status_pub.publish(m)
        # rclpy remembers the severity used at each source line, so error and
        # info must be called from different lines (one shared call crashed
        # with "Logger severity cannot be changed between calls").
        line = f'[{oid}] {item + ": " if item else ""}{text}'
        if state in (OrderStatus.ITEM_FAILED, OrderStatus.ORDER_FAILED):
            self.get_logger().error(line)
        else:
            self.get_logger().info(line)

    # ---------------------------------------------------------------- main
    def run(self):
        if not self.motion.wait_until_ready(120.0):
            self.get_logger().error('MoveIt not available after 120 s; still waiting')
        self.become_ready()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if not self.queue:
                continue
            oid, items = self.queue.popleft()
            try:
                self.process(oid, items)
            except Exception as e:    # never let one order kill the node
                self.get_logger().error(f'[{oid}] internal error: {e!r}')
                self.status(oid, '', OrderStatus.ORDER_FAILED, f'internal error: {e!r}',
                            0, len(items))
                self.safe_recover()

    def become_ready(self):
        """Wait (forever, with progress messages) until all readiness checks pass."""
        while rclpy.ok():
            ok, results = self.readiness.wait(timeout=60.0)
            if ok:
                break
            name, _, detail = results[-1] if results else ('?', False, 'no result')
            self.get_logger().warn(f'still not ready after 60 s - {name}: {detail}')
        self.ready = True
        for name, _, detail in results:
            self.get_logger().info(f'  ready check {name}: {detail}')
        self.get_logger().info(
            f'Ready for orders on /order. Items: {list(self.scene.items)}; aliases: '
            f'{sorted(k for k in self.aliases if k not in self.scene.items)}')

    def safe_recover(self):
        try:
            self.recover()
        except Exception as e:
            self.get_logger().error(f'recovery failed: {e!r}')
            self._holding, self._pick = None, None

    def process(self, oid, names):
        total, done = len(names), 0
        failures = []
        # re-check readiness right before moving (e.g. Gazebo was restarted)
        ok, results = self.readiness.check()
        if not ok:
            ok, results = self.readiness.wait(timeout=60.0)
        if not ok:
            name, _, detail = results[-1]
            self.status(oid, '', OrderStatus.ORDER_FAILED,
                        f'system not ready ({name}: {detail}); nothing was moved', 0, total)
            return
        for raw_name in names:
            name = self.aliases.get(raw_name.strip().lower())
            if name is None:
                msg = f"unknown item '{raw_name}' (known: {list(self.scene.items)})"
                self.status(oid, raw_name, OrderStatus.ITEM_FAILED, msg, done, total)
                failures.append(raw_name)
                continue
            try:
                self.fulfil_item(oid, name, done, total)
                done += 1
                self.status(oid, name, OrderStatus.ITEM_DONE, 'placed in the tray', done, total)
            except StepFailed as e:
                failures.append(name)
                self.status(oid, name, OrderStatus.ITEM_FAILED, str(e), done, total)
                self.safe_recover()
        self.motion.move_to_joints(READY_TRAY)   # park; a failure here is reported by the next order
        if failures:
            self.status(oid, '', OrderStatus.ORDER_FAILED,
                        f'{done}/{total} items delivered; failed: {failures}', done, total)
        else:
            self.status(oid, '', OrderStatus.ORDER_DONE, f'all {total} items delivered', done, total)

    def trace(self, name, text):
        self.get_logger().info(f'TRACE [{name}] {text}')

    def step(self, what, result):
        if result.success:
            self.trace(self._pick['name'] if self._pick else '-', f'{what}: OK, {result.message}')
        if not result.success:
            text = f'{what} failed: {result.message}'
            if 'START_STATE_IN_COLLISION' in result.message:
                valid, contacts = self.motion.current_state_report()
                text += ('; colliding: ' + (', '.join(contacts) or 'MoveIt reported no contact pairs')
                         if valid is False else f'; current-state check now says valid={valid}')
            raise StepFailed(text)
        return result

    def fulfil_item(self, oid, name, done, total):
        item = self.scene.items[name]
        # 1. park the arm out of the camera view, then look
        self.step('moving arm out of camera view', self.motion.move_to_joints(READY_TRAY))
        time.sleep(0.5)                      # let a fresh camera frame arrive
        self.status(oid, name, OrderStatus.LOCATING, 'looking for it with the camera', done, total)
        res = self.call_locate(name)
        if res is None:
            raise StepFailed('perception service /locate_item not available')
        if not res.found:
            raise StepFailed(res.message)
        centre = (res.position.point.x, res.position.point.y, res.position.point.z)
        self.status(oid, name, OrderStatus.PICKING,
                    f'found at ({centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f}), '
                    f'confidence {res.confidence:.2f}; picking', done, total)
        # 2. pick (6D grasp pose = detected centre + horizontal gripper orientation)
        t = item_targets(self.scene, centre)
        self._pick = {'name': name, 't': t, 'stage': 'approach'}
        self.step('moving to pre-grasp', self.motion.move_to_pose(t.pre_grasp, seeds=[READY_SHELF]))
        self.step('approaching', self.motion.move_cartesian([t.grasp]))
        if not self.gripper.grasp(name):
            raise StepFailed(self.gripper.last_message)
        self._holding = name
        self._pick['stage'] = 'held_in_shelf'
        self.trace(name, f'gripped: {self.gripper.last_message}')
        self.step('lifting', self.motion.move_cartesian([t.lift]))
        self._pick['stage'] = 'lifted'
        shape = (('cylinder', item.height, item.radius) if item.shape == 'cylinder'
                 else ('box',) + tuple(item.size))
        self.gripper.attach_in_moveit(name, shape, (centre[0], centre[1], t.lift.pos[2]))
        self.step('backing out of the shelf', self.retreat_out(name, item, t))
        self._pick['stage'] = 'out_of_shelf'
        # 3. place gently in the next free tray slot
        if self.next_slot >= slot_count(self.scene):
            raise StepFailed('delivery tray is full')
        p = place_targets(self.scene, self.next_slot, item.full_height)
        gentle = self.scene.raw['grasp'].get('place_speed', 0.1)
        self.status(oid, name, OrderStatus.PLACING, f'placing in tray slot {self.next_slot}',
                    done, total)
        self.step('moving above the tray slot', self.motion.move_to_pose(p.pre_place, seeds=[READY_TRAY]))
        self._pick['stage'] = 'above_tray'
        self.step('lowering', self.motion.move_cartesian([p.place], speed=gentle))
        self.gripper.release(name)
        self._holding = None
        self._pick = None
        self.step('sliding hand out', self.motion.move_cartesian([p.retreat], speed=gentle))
        g = self.scene.raw['grasp']
        margin = g.get('placed_item_margin', 0.01)
        added = self.gripper.mark_placed(name, shape, p.item_center, yaw=TRAY_ITEM_YAW, pad=margin)
        cx, cy, cz = p.item_center
        self.trace(name, f'placed item added to the MoveIt planning scene at ({cx:.3f}, {cy:.3f}, {cz:.3f}), '
                         f'turned 90 deg, {margin * 100:.0f} cm margin: '
                         f'{"OK" if added else "NOT confirmed by MoveIt"}')
        self.next_slot += 1
        # 4. lift the open hand straight up, clear of the items in the tray,
        #    before any free (joint-space) move turns the arm away
        lift = g.get('place_exit_lift', 0.15)
        x, y, z = p.retreat.pos
        up = self.motion.move_cartesian([Pose((x, y, z + lift), p.retreat.quat)])
        if up.success:
            self.trace(name, f'lifting hand clear of the tray: OK, {up.message}')
        else:
            # the item is already placed, so this does not fail the item; the
            # next move is still planned with the placed items as obstacles
            self.get_logger().warn(f'TRACE [{name}] lifting hand clear of the tray not possible '
                                   f'(nothing moved): {up.message}')

    def retreat_out(self, name, item, t):
        """Back straight out of the shelf with the item.

        First the normal retreat (item 7 cm in front of the shelf). If that
        straight line is not COMPLETELY possible, try a shorter one that still
        brings the whole item 2 cm clear of the shelf front. Both must be
        100 % possible; a partial path is never executed."""
        full = self.motion.move_cartesian([t.retreat])
        if full.success:
            return full
        self.trace(name, f'full retreat not possible: {full.message}')
        sh, g = self.scene.raw['shelf'], self.scene.raw['grasp']
        half_depth = item.radius if item.shape == 'cylinder' else item.size[0] / 2
        x_short = sh['front_x'] - half_depth - 0.02 - g['tcp_offset']
        if x_short >= t.lift.pos[0] - 0.01:
            return full
        short = Pose((x_short, t.lift.pos[1], t.lift.pos[2]), t.lift.quat)
        res = self.motion.move_cartesian([short])
        if res.success:
            res.message = f'shorter retreat used (item 2 cm clear of the shelf): {res.message}'
        else:
            res.message = f'full retreat: {full.message} | shorter retreat: {res.message}'
        return res

    def call_locate(self, name, timeout=20.0):
        if not self.locate.wait_for_service(timeout_sec=5.0):
            return None
        fut = self.locate.call_async(LocateItem.Request(item=name))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def recover(self):
        """After a failure: never drop a held item in mid-air if it can be put back.

        If the item is held near the shelf (gripped, lifted, or backed out),
        move back along the same straight lines, set it down where it was
        picked, release, and back out with open fingers. Only if that is not
        possible is it released where it is. Then park the arm."""
        held, pick = self._holding, self._pick
        if held and pick and pick['stage'] in ('held_in_shelf', 'lifted', 'out_of_shelf'):
            if self.put_back(held, pick):
                self.trace(held, 'recovery: item put back on the shelf where it was picked')
            else:
                self.trace(held, 'recovery: put-back not possible; releasing the item here')
                self.gripper.release(held)
        elif held:
            self.trace(held, f'recovery: releasing at stage {pick["stage"] if pick else "?"}')
            self.gripper.release(held)
        else:
            self.gripper.open()
        self._holding, self._pick = None, None
        res = self.motion.move_to_joints(READY_TRAY)
        if not res.success:
            self.motion.move_to_joints(HOME)

    def put_back(self, name, pick):
        t, stage = pick['t'], pick['stage']
        # MoveIt would count the item touching the shelf board as a collision,
        # so drop the attached object in MoveIt (Gazebo still holds the item)
        self.gripper.detach_in_moveit(name)
        path = {'held_in_shelf': [], 'lifted': [t.grasp], 'out_of_shelf': [t.lift, t.grasp]}[stage]
        if path:
            res = self.motion.move_cartesian(path)
            self.trace(name, f'put-back: moving back to the pick spot: {res.message}')
            if not res.success:
                return False
        self.gripper.release(name)
        res = self.motion.move_cartesian([t.pre_grasp])
        self.trace(name, f'put-back: backing out with open fingers: {res.message}')
        return True

def main(args=None):
    rclpy.init(args=args)
    node = OrderManager()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

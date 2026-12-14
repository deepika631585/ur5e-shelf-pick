# UR5e shelf pick and place

I set up a UR5e in Gazebo to take a yellow snack box and a red cola can from a shelf and put them in a tray. I send the item names to `/order` and follow the robot's progress on `/order_status`. The camera finds each item, MoveIt 2 plans the move, and the two-finger gripper picks it up.

[Run the demo](#run-the-demo) · [Try other tests](#try-other-tests) · [Find your way around the code](#find-your-way-around-the-code) · [Report (PDF)](docs/REPORT.pdf) · [Test log](docs/TEST_LOG.md)

## Demo videos

1. [Standard layout](videos/01-standard-layout.mp4) — I send an order for both items in their starting positions. Watch the arm put them into separate tray slots.
2. [Moved items and an unknown order](videos/02-moved-items-and-pizza.mp4) — I request pizza to check how the system handles an unknown item. Then I send a valid order with the box on the middle shelf and the can on the upper shelf.
3. [Items close together](videos/03-close-together.mp4) — I put both items side by side on the upper shelf and use the v2 detector to find and pick them.

## Run the demo

I tested on Ubuntu 24.04 under WSL2 with ROS 2 Jazzy, Gazebo Harmonic, and MoveIt 2. The detector ran on my laptop's CPU. The submission ZIP includes the trained model at **`models/detector_v2.pt`**. The demo uses live camera images, so you can run it without my training images.

### 1. Install and build

With ROS 2 Jazzy Desktop already installed, run these commands in Ubuntu:

```bash
sudo apt update
sudo apt install -y ros-jazzy-ur-simulation-gz ros-jazzy-ur-moveit-config \
  ros-jazzy-ur-robot-driver ros-jazzy-ros-gz-bridge python3-colcon-common-extensions \
  python3-pip python3-yaml python3-pil git
python3 -m pip install --user --break-system-packages torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu
mkdir -p "$HOME/shelf_ws/src"
```

Extract the ZIP and put its `ur5e_shelf_pick` folder in `~/shelf_ws/src/`. If you have the GitHub link, you can clone the repo into that same folder instead. Then build:

```bash
cd "$HOME/shelf_ws"
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

Expect six packages to finish. If Colcon finds zero packages, check that the project folders containing `package.xml` are under `~/shelf_ws/src/`.

### 2. Put the model in place

```bash
mkdir -p "$HOME/shelf_pick_data/models"
```

Copy the model from the extracted project. If your workspace uses a different path, adjust the first path below.

```bash
cp "$HOME/shelf_ws/src/ur5e_shelf_pick/models/detector_v2.pt" \
  "$HOME/shelf_pick_data/models/"
ls -lh "$HOME/shelf_pick_data/models/detector_v2.pt"
```

### 3. Launch, watch, and send an order

Open three Ubuntu terminals and run this in **each** one. If you built in another workspace, use that workspace's `install/setup.bash` in all three terminals.

```bash
source /opt/ros/jazzy/setup.bash
source "$HOME/shelf_ws/install/setup.bash"
```

**Terminal 1 · Start the simulation**

```bash
ros2 launch shelf_pick_bringup sim.launch.py \
  model_path:="$HOME/shelf_pick_data/models/detector_v2.pt"
```

Wait for `Loaded detector` with the v2 filename, then `Ready for orders on /order`.

**Terminal 3 · Watch the order status**

```bash
ros2 topic echo /order_status
```

Leave this running. If it says the topic is unknown, wait for the ready message and run it again.

**Terminal 2 · Send the order**

```bash
ros2 topic pub --once /order shelf_pick_interfaces/msg/Order \
  "{order_id: 'review_demo', items: ['snack_box', 'cola_can']}"
```

In Gazebo, check that the box is upright in slot 0 and the can is upright in slot 1. In Terminal 3, look for `state: 6`, `items_done: 2`, and `all 2 items delivered`. While it runs, states 1–4 mean looking, picking, placing, and item delivered. State 5 means an item failed and state 7 means the order failed.

## Try other tests

**Unknown item.** In Terminal 2, send:

```bash
ros2 topic pub --once /order shelf_pick_interfaces/msg/Order \
  "{order_id: 'unknown_demo', items: ['pizza']}"
```

Terminal 3 should report an unknown item, then finish at state 7. The arm should stay still. I followed this with a valid order in the same session with an empty tray.

**Moved items.** Start with an empty tray. Before sending the two-item order, move the can a little on the middle shelf. This command sets its position in meters:

```bash
gz service -s /world/shelf_world/set_pose --reqtype gz.msgs.Pose \
  --reptype gz.msgs.Boolean --timeout 5000 \
  --req 'name: "cola_can", position: {x: 0.70, y: 0.10, z: 0.364}'
```

Use a new order ID when you repeat the order. Keep items upright on the middle or upper shelf. Start around `x = 0.63–0.73 m` and `|y| ≤ 0.34 m`, with room for the open fingers. The middle-shelf heights are 0.364 m for the can and 0.378 m for the box. On the upper shelf, use 0.684 m and 0.698 m.

**Items side by side.** I also tested both items on the upper shelf with v2. The test log records the measured positions and scores for `v2_close_pick`. Leave a gap so the camera can see both items and the gripper has room to approach.

After a full order, press **Ctrl+C** in Terminal 1 and run the launch command again to reset the items and clear the two tray slots. Wait for the ready message before sending another order.

## Find your way around the code

The quickest place to follow the program is `order_manager.py`. It receives the order, asks `/locate_item` for the item's position, calls the motion and gripper code, and reports the result. The camera uses color to recognize the item and depth to find its position in the scene.

| Where to look | What it does |
|---|---|
| [`shelf_pick_bringup/launch/`](shelf_pick_bringup/launch/) | `sim.launch.py` starts Gazebo and the pick-and-place system. `moveit.launch.py` sets up planning. |
| [`shelf_pick_description/config/scene.yaml`](shelf_pick_description/config/scene.yaml) | Positions and sizes for the shelf, tray, camera, and items. The description package also contains the robot and gripper models. |
| [`shelf_pick_interfaces/`](shelf_pick_interfaces/) | `Order.msg` defines what to send, `OrderStatus.msg` defines progress messages, and `LocateItem.srv` defines the camera request and reply. |
| [`shelf_pick_perception/shelf_pick_perception/`](shelf_pick_perception/shelf_pick_perception/) | `detector_node.py` finds items in the live image. `camera_model.py` helps turn the detection into a position. The collection, training, and evaluation scripts are here too. |
| [`shelf_pick_motion/shelf_pick_motion/`](shelf_pick_motion/shelf_pick_motion/) | `motion_client.py` asks MoveIt to plan. `gripper_client.py` opens and closes the fingers and controls how Gazebo holds the item during transport. |
| [`shelf_pick_orchestrator/shelf_pick_orchestrator/`](shelf_pick_orchestrator/shelf_pick_orchestrator/) | `order_manager.py` runs the order step by step. `readiness.py` checks that the simulation and controllers are ready. |

## What I found in testing

On the original 60-image test set, v2 found all 60 cans and all 60 boxes with no extra detections. On 40 images with the items close together, it found all 40 of each and gave two extra detections. I scored those image tests at **0.50** confidence with **IoU ≥ 0.50**. The live robot accepts detections from **0.60**.

When I put the box on the bottom shelf, it scored **0.13**. The robot skipped it and delivered the can. I trained on the middle and upper shelves, so this run showed a detection failure. The arm never attempted to reach the bottom-shelf box. In a separate run near a side wall, the camera found the box but the open gripper ran out of room. I had to restart the simulation.

The [report](docs/REPORT.md) explains what I built, why I fine-tuned the detector, and what I changed after the gripper knocked over a box in the tray. The [test log](docs/TEST_LOG.md) has the individual runs.

<details>
<summary>Optional training and developer checks</summary>

For image collection, launch with `pipeline:=false` so Gazebo can start before you have a trained model. Use Terminal 2 for the commands below. Data and models are saved under `~/shelf_pick_data/`.

```bash
# images (about 0.5 images per second on my laptop)
ros2 run shelf_pick_perception collect_dataset --split train --count 300 --seed 1
ros2 run shelf_pick_perception collect_dataset --split test  --count 60  --seed 999
ros2 run shelf_pick_perception collect_dataset --split train_close --count 150 --seed 5 --close-prob 0.8
ros2 run shelf_pick_perception collect_dataset --split test_close  --count 40  --seed 77 --close-prob 1.0

# Stop the simulation in Terminal 1 before training.
# First model (v1), starting from torchvision's COCO weights
ros2 run shelf_pick_perception train_detector --epochs 10
# final model (v2): v1 fine-tuned on the original + close-together images
ros2 run shelf_pick_perception train_detector --data $HOME/shelf_pick_data/train $HOME/shelf_pick_data/train_close \
    --init-model $HOME/shelf_pick_data/models/detector.pt --out $HOME/shelf_pick_data/models/detector_v2.pt \
    --epochs 5 --lr 0.005

# scores on held-out images
ros2 run shelf_pick_perception evaluate_detector --model $HOME/shelf_pick_data/models/detector_v2.pt --data $HOME/shelf_pick_data/test
ros2 run shelf_pick_perception evaluate_detector --model $HOME/shelf_pick_data/models/detector_v2.pt --data $HOME/shelf_pick_data/test_close
```

Other checks I used (run the Python commands from the repository root):
- `ros2 run shelf_pick_motion reach_test` (MoveIt reach test with known positions; add `--pick` to also pick)
- `python3 tools/offline_reach_check.py` and `python3 tools/dataset_stats.py <labels.json>`
- `PYTHONPATH=shelf_pick_description:shelf_pick_perception python3 -m pytest -q shelf_pick_perception/test`


</details>

## Third-party code and assets


| What | Licence | Status |
|---|---|---|
| Universal Robots ROS 2 packages (`ur_description`, `ur_simulation_gz`, `ur_moveit_config`, `ur_robot_driver`) | BSD-3-Clause | listed in the challenge |
| MoveIt 2 | BSD-3-Clause | listed in the challenge |
| ROS 2 Jazzy (incl. `xacro`, `tf2_ros`, `ros2_control`) | Apache-2.0 / BSD | required by the challenge |
| Gazebo Harmonic and `ros_gz_bridge` | Apache-2.0 | used by the official `ur_simulation_gz` |
| PyTorch, torchvision | BSD-3-Clause | approved in the challenge forum |
| NumPy | BSD-3-Clause | approved in the challenge forum |
| Pillow (image files) | MIT-CMU (HPND) | ⚠ not asked about in the forum (comes with Ubuntu / torchvision) |
| PyYAML | MIT | ⚠ not asked about in the forum (comes with ROS 2) |
| pytest (unit tests only) | MIT | ⚠ not asked about in the forum (dev tool) |
| Pretrained weights `fasterrcnn_mobilenet_v3_large_320_fpn` (COCO), downloaded by torchvision when training v1 | torchvision model zoo; trained on the COCO dataset | ⚠ approval not confirmed; v1 and v2 start from these weights |

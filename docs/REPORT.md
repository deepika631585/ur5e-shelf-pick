# UR5e vision-guided pick and place

**Topcoder simulation challenge**

I set up a UR5e robot in Gazebo to pick a yellow snack box and a red cola can from a shelf. I send an order with the items I want. The robot uses a camera to find them, picks them up with a two-finger gripper, and puts them in a tray. I can follow each step in the terminal and see where an order failed.

I tested the robot with both items in their usual places and with both close together on the upper shelf. Both orders finished. While I was testing, the gripper knocked over the box after putting it in the tray. I ran the same order again after the fix, and the box stayed upright. I also tested two layouts that failed. I explain what happened on page 5.

## Contents

| Page | Section | What you will find |
|---|---|---|
| 2 | System and code guide | The six ROS 2 packages, the main files, and how they work together |
| 3 | Camera and detector | Training data, confidence scores, and held-out evaluation |
| 4 | Gripping, motion, and order handling | How the robot approaches, grips, places, and reports each item |
| 5 | Test results and operating limits | Successful runs, bottom-shelf detection, and side-wall collision |
| 6 | Run and review the demo | Setup, model file, terminal commands, and evidence to check |


# System and code guide

I used the official Universal Robots simulation packages for the arm and MoveIt 2 to plan its movements. In Gazebo, I set up a three-level shelf, a two-slot tray, and a fixed camera that gives both color and depth images. I’ve listed the main files below so you can find each part in the project.

![Gazebo cell with the UR5e, two items on the upper shelf, a delivery tray, and a camera mount.](images/gazebo_scene_close_items.jpg)

| Package | Files and purpose |
|---|---|
| `shelf_pick_bringup` | `sim.launch.py` starts the simulator, camera bridge, detector, and order manager. `moveit.launch.py` configures planning for the cell. |
| `shelf_pick_description` | `config/scene.yaml` defines the scene. `generate_world.py` builds the Gazebo world. `geometry.py` calculates grasp and tray poses. Xacro files describe the UR5e and gripper. |
| `shelf_pick_interfaces` | `Order.msg`, `OrderStatus.msg`, and `LocateItem.srv` define order requests, progress reports, and detector requests. |
| `shelf_pick_perception` | `detector_node.py` handles live detection. `camera_model.py` handles camera geometry. `collect_dataset.py`, `train_detector.py`, and `evaluate_detector.py` collect images, train the model, and check how well it detects each item. |
| `shelf_pick_motion` | `motion_client.py` calls MoveIt. `gripper_client.py` commands the fingers and attachment. `scene_publisher.py` adds obstacles. `reach_test.py` tests motion separately. |
| `shelf_pick_orchestrator` | `order_manager.py` runs the sequence. `readiness.py` checks the simulator, joint states, controllers, planning scene, and starting pose. |


# Camera and detector

## From an image to a grasp target

I used the color image to identify the item and draw a box around it. The code uses depth to estimate how far away the item is, then converts the center of the detection to a position in the simulation. The order manager asks for that position through `/locate_item`. The gripper approaches upright items from the front, and MoveIt checks whether the arm can follow that path.

## What a confidence score means

Confidence is the model’s score for how strongly it recognizes an item. The score runs from 0 to 1, and the live demo accepts detections at **0.60** or above. When I first put the can beside the box, the box scored **0.33**, so the robot skipped it. After fine-tuning, I tried a similar setup and the box scored **0.85**. The robot picked it successfully. I moved the items by hand, so the two layouts were slightly different. Even with a high score, the robot still has to plan the move and grip the item.

## Training and evaluation

I started with a pretrained Faster R-CNN model with a MobileNetV3 backbone and trained it on 300 labeled images from Gazebo. To improve detection when the items were close, I added 150 training images and continued from my saved model for **five epochs at a learning rate of 0.005**. I kept 40 close-spacing images separate for testing.

| Model and held-out set | Can | Box | Mean overlap, can / box | False positives |
|---|---|---|---|---|
| Original, 60 images | 60/60 | 59/60 | 0.91 / 0.88 | 0 |
| V2, same 60 images | 60/60 | 60/60 | 0.90 / 0.88 | 0 |
| V2, 40 close-spacing images | 40/40 | 40/40 | 0.87 / 0.85 | 2 |

For the image tests, I used a **0.50 confidence cutoff**. I counted a detection as a match when its box overlapped the labeled box enough to reach **IoU ≥ 0.50**. IoU is the shared area divided by the total area covered by the two boxes. The v2 mean center errors were 1.3 and 2.4 pixels on the original set, and 2.1 and 2.9 pixels on the close-spacing set, for the can and box respectively. I checked whether each item actually landed in the tray by watching Gazebo.


# Gripping, motion, and order handling

## From order to delivery

1. The Python order manager receives item names on `/order`. Readiness checks cover the simulation clock, fresh joint states, active controllers, expected scene objects, and a collision-free start pose.
2. The arm parks clear of the camera view. The detector returns a position and score for the requested item, or an explanation if it cannot locate one.
3. MoveIt plans to a point in front of the product. The arm approaches on a straight line, closes the two fingers, lifts the item, and withdraws. The motion client rejects an incomplete straight-line plan.
4. The arm lowers the product into the next tray slot and releases it. The hand backs out. MoveIt treats the spot where the item was placed as an obstacle, with a little extra space around it. The hand tries to lift straight up before turning away.
5. The order manager publishes progress and the final result on `/order_status`. An unknown name is reported as an item failure. A valid item can still be processed later in the order if the robot is in a usable state.

## What the simulated gripper does

I use position commands to open and close the two fingers. When finger feedback is available, the code checks how far the fingers closed. Gazebo uses a detachable joint to hold the item during transport and releases that joint at the tray. MoveIt includes the carried item when planning the motion.

## What changed after testing

**Startup and reporting.** In an early run, MoveIt rejected the arm’s starting position and the order manager crashed while writing the error. The updated code checks that the robot is ready and logs errors on a separate line of code. I tested this by ordering `pizza` and then sending a valid order in the same session. I also tested a valid first order after restarting Gazebo.

**Keeping the box upright.** While testing once, I saw the open gripper knock over the box it had just placed in the tray. After the fix, I ran the same order again. This time, the gripper lifted before turning away, and the box stayed upright while the arm went back for the can. MoveIt uses the planned tray slot to work out where the box is.


# Test results and operating limits

| Scenario | What happened |
|---|---|
| Usual item positions after the tray fix | Both items delivered to separate slots. The box stayed upright while the arm went for the can. |
| Moved items within the working area | The box on the middle shelf and can on the upper shelf were both delivered in the tested layout. |
| Close together on upper shelf, v2 | Both items detected and delivered. In `v2_close_pick`, scores were 0.85 for the box and 1.00 for the can. |
| Unknown request, `pizza` | Item and order failure reported. The order manager stayed available and handled a later valid request. |
| Box on the bottom shelf | Box score **0.13**, below the live cutoff of **0.60**. The arm skipped the box and delivered the can, ending at **1/2**. |
| Box near side wall on middle shelf | Box detected at **0.79**. The straight approach was **0% plannable**. The next move reported `gripper_left_finger <-> retail_shelf`. The order ended at **0/2** and the simulation was restarted. |

## Why the bottom-shelf box did not get picked

I collected training images on the middle and upper shelves only. In the code, those levels are `boards = [1, 2]`. When I moved the box to the bottom shelf, it scored **0.13** and the order manager skipped it before asking MoveIt to plan a grasp. That test tells me the camera model missed the box. I would need images from the bottom shelf and a separate motion test to see whether the arm can pick it there.

When I put the box close to the side wall, the camera found it. The problem came later. The open gripper needed more room, and MoveIt reported contact between the left finger and the shelf. I had to restart the simulation. A useful next improvement would be to check the space by the wall before the arm approaches.

## Layout for reviewer tests

Use upright items on the middle or upper shelf, visible in the fixed camera. For the demo, I suggest starting within **x = 0.63 to 0.73 m** and **|y| ≤ 0.34 m**, in world coordinates. Use space beside the items for the open fingers. These dimensions guide setup. The path for each placement still has to pass MoveIt's checks. The tray has two slots, so reset the scene between full two-item demos.


# Run and review the demo

**Test environment:** Ubuntu 24.04.5 LTS on WSL2, ROS 2 Jazzy, Gazebo Harmonic, and MoveIt 2. The Intel Core i5-1235U laptop had 16 GB RAM and Intel Iris Xe integrated graphics. The demo ran on CPU.

## 1. Build and get the model

Follow the dependency installation and workspace build commands in `README.md`. Place the project under `$HOME/shelf_ws/src` if you use the paths below. The expected build summary is **six packages finished**.

I included the trained model at `models/detector_v2.pt` in the submission ZIP. Copy it to `$HOME/shelf_pick_data/models/` before launching. The README gives the copy command. The demo uses live camera images. The saved image datasets are only needed for training and offline evaluation.

## 2. Launch and send the order

Run this setup in each of the three Ubuntu terminals:

~~~bash
source /opt/ros/jazzy/setup.bash
source "$HOME/shelf_ws/install/setup.bash"
~~~

**Terminal 1.** Launch the scene, then wait for `Loaded detector` with `detector_v2.pt` and `Ready for orders on /order`.

~~~bash
ros2 launch shelf_pick_bringup sim.launch.py \
  model_path:="$HOME/shelf_pick_data/models/detector_v2.pt"
~~~

**Terminal 3.** Start the status listener.

~~~bash
ros2 topic echo /order_status
~~~

**Terminal 2.** Send the two-item order.

~~~bash
ros2 topic pub --once /order shelf_pick_interfaces/msg/Order \
  "{order_id: 'review_demo', items: ['snack_box', 'cola_can']}"
~~~

## 3. Confirm the outcome

The box should go into slot 0 and the can into slot 1. Check both items in Gazebo and look for **`state: 6`** and **`all 2 items delivered`** in Terminal 3. To check rejection of an unknown item, restart the simulation and send the same message with a new order ID and `items: ['pizza']`. The expected final state is **7**. Restarting restores the shelf layout and clears the tray.

For detailed setup and third-party assets, see `README.md`. For the test history, see `docs/TEST_LOG.md`.

## Recorded demos

1. [Standard layout](https://github.com/deepika631585/ur5e-shelf-pick/releases/download/v1.0/01-standard-layout.mp4.mp4) — I send an order for both items in their starting positions. Watch the arm put them into separate tray slots.
2. [Moved items and an unknown order](https://github.com/deepika631585/ur5e-shelf-pick/releases/download/v1.0/02-moved-items-and-pizza.mp4.mp4) — I request pizza to check how the system handles an unknown item. Then I send a valid order with the box on the middle shelf and the can on the upper shelf.
3. [Items close together](https://github.com/deepika631585/ur5e-shelf-pick/releases/download/v1.0/03-close-together.mp4.mp4) — I put both items side by side on the upper shelf and use the v2 detector to find and pick them.

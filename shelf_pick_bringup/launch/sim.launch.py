"""Starts the whole system with one command.

What gets started:
  1. Gazebo + UR5e + controllers (official ur_sim_control.launch.py, with our
     world file and our robot description that includes the gripper)
  2. MoveIt + RViz (moveit.launch.py in this package)
  3. ros_gz_bridge for the gripper topics and for the camera images
  4. gripper_init: releases the items and opens the gripper at start-up
  5. scene_publisher: adds the shelf, tray and camera to MoveIt
  6. a static TF for the camera pose
  7. detector_node (/locate_item) and order_manager (/order)
     -> these two can be skipped with pipeline:=false

Usage:
    ros2 launch shelf_pick_bringup sim.launch.py model_path:="$HOME/shelf_pick_data/models/detector_v2.pt"
    ros2 launch shelf_pick_bringup sim.launch.py gazebo_gui:=false   # lighter
"""

import os

import yaml
from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def bridge_node(context):
    """ros_gz_bridge for the gripper. Item names come from scene.yaml."""
    scene_file = LaunchConfiguration('scene_file').perform(context)
    with open(scene_file) as f:
        items = [it['name'] for it in yaml.safe_load(f)['items']]
    args = [
        # ROS -> Gazebo (']'): finger position commands
        '/gripper/left_finger/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
        '/gripper/right_finger/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
        # Gazebo -> ROS ('['): finger joint states
        '/gripper/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
    ]
    for name in items:
        args += [
            f'/gripper/{name}/attach@std_msgs/msg/Empty]gz.msgs.Empty',
            f'/gripper/{name}/detach@std_msgs/msg/Empty]gz.msgs.Empty',
            f'/gripper/{name}/state@std_msgs/msg/String[gz.msgs.StringMsg',
        ]
    return [Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gripper_bridge',
        output='screen',
        arguments=args,
        # finger joint states join the arm's joint states for TF and MoveIt
        remappings=[('/gripper/joint_states', '/joint_states')],
        parameters=[{'use_sim_time': True}],
    )]


def camera_nodes(context):
    """Camera bridge + static TF world -> camera_link -> camera_optical_frame."""
    from shelf_pick_description.geometry import camera_rpy, load_scene
    scene = load_scene(LaunchConfiguration('scene_file').perform(context))
    c = scene.raw['camera']
    r, p, y = camera_rpy(scene)
    name = c['name']
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='camera_bridge',
        output='screen', parameters=[{'use_sim_time': True}],
        arguments=[f'/{name}/image@sensor_msgs/msg/Image[gz.msgs.Image',
                   f'/{name}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
                   f'/{name}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'])
    tf_body = Node(
        package='tf2_ros', executable='static_transform_publisher', name='camera_tf',
        arguments=['--x', str(c['position'][0]), '--y', str(c['position'][1]),
                   '--z', str(c['position'][2]), '--roll', str(r), '--pitch', str(p),
                   '--yaw', str(y), '--frame-id', scene.frame_id, '--child-frame-id', 'camera_link'])
    tf_optical = Node(
        package='tf2_ros', executable='static_transform_publisher', name='camera_optical_tf',
        arguments=['--roll', '-1.5707963', '--pitch', '0', '--yaw', '-1.5707963',
                   '--frame-id', 'camera_link', '--child-frame-id', c['frame']])
    return [bridge, tf_body, tf_optical]


def generate_launch_description():
    ur_type = LaunchConfiguration('ur_type')
    scene_file = LaunchConfiguration('scene_file')
    desc_share = FindPackageShare('shelf_pick_description')

    args = [
        DeclareLaunchArgument('ur_type', default_value='ur5e'),
        DeclareLaunchArgument('world_file', default_value=PathJoinSubstitution(
            [desc_share, 'worlds', 'shelf_world.sdf'])),
        DeclareLaunchArgument('description_file', default_value=PathJoinSubstitution(
            [desc_share, 'urdf', 'ur5e_cell.urdf.xacro'])),
        DeclareLaunchArgument('scene_file', default_value=PathJoinSubstitution(
            [desc_share, 'config', 'scene.yaml'])),
        DeclareLaunchArgument('gazebo_gui', default_value='true'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('pipeline', default_value='true',
                              description='start the detector and the order manager'),
        DeclareLaunchArgument('model_path', default_value=os.path.expanduser(
            '~/shelf_pick_data/models/detector.pt')),
    ]

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('ur_simulation_gz'), 'launch', 'ur_sim_control.launch.py'])),
        launch_arguments={
            'ur_type': ur_type,
            'world_file': LaunchConfiguration('world_file'),
            'description_file': LaunchConfiguration('description_file'),
            'gazebo_gui': LaunchConfiguration('gazebo_gui'),
            'launch_rviz': 'false',
        }.items(),
    )

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('shelf_pick_bringup'), 'launch', 'moveit.launch.py'])),
        launch_arguments={'ur_type': ur_type, 'use_sim_time': 'true',
                          'launch_rviz': LaunchConfiguration('launch_rviz')}.items(),
    )

    gripper_init = Node(
        package='shelf_pick_motion', executable='gripper_init', output='screen',
        parameters=[{'use_sim_time': True, 'scene_file': scene_file}])

    scene_publisher = Node(
        package='shelf_pick_motion', executable='scene_publisher', output='screen',
        parameters=[{'use_sim_time': True, 'scene_file': scene_file}])

    detector = Node(
        package='shelf_pick_perception', executable='detector_node', output='screen',
        condition=IfCondition(LaunchConfiguration('pipeline')),
        parameters=[{'use_sim_time': True, 'scene_file': scene_file,
                     'model_path': LaunchConfiguration('model_path')}])
    order_manager = Node(
        package='shelf_pick_orchestrator', executable='order_manager', output='screen',
        condition=IfCondition(LaunchConfiguration('pipeline')),
        parameters=[{'use_sim_time': True, 'scene_file': scene_file}])

    return LaunchDescription(args + [sim, moveit, OpaqueFunction(function=bridge_node),
                                     OpaqueFunction(function=camera_nodes),
                                     gripper_init, scene_publisher, detector, order_manager])

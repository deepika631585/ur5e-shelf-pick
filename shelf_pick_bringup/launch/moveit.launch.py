"""MoveIt (move_group + RViz) for the UR5e with our gripper.

This is the same setup as the official ur_moveit_config launch file. The only
difference is the SRDF: ours also describes the gripper, so MoveIt knows which
gripper parts are allowed to touch the wrist.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_setup(context, *args, **kwargs):
    ur_type = LaunchConfiguration('ur_type').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context) == 'true'
    srdf = Path(get_package_share_directory('shelf_pick_description')) / 'srdf' / 'ur5e_cell.srdf.xacro'

    moveit_config = (
        MoveItConfigsBuilder(robot_name='ur', package_name='ur_moveit_config')
        .robot_description_semantic(srdf, {'name': 'ur'})
        .to_moveit_configs()
    )
    del ur_type  # the SRDF does not depend on the UR type

    # Check collisions more densely along OMPL paths. The official config does
    # not set this, so MoveIt's default (0.005 of the joint-space size) is used,
    # which with the UR's +-360 deg joints is a big step: in a test the gripper
    # swept through an item standing in the tray between two checked states.
    # 0.0005 means at most ~0.035 rad of joint motion between checks.
    ompl = moveit_config.planning_pipelines.get('ompl')
    if isinstance(ompl, dict):
        ompl.setdefault('ur_manipulator', {})['longest_valid_segment_fraction'] = 0.0005

    wait_robot_description = Node(
        package='ur_robot_driver', executable='wait_for_robot_description', output='screen')

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[moveit_config.to_dict(),
                    {'use_sim_time': use_sim_time,
                     'publish_robot_description_semantic': True}],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_moveit',
        output='log',
        condition=IfCondition(LaunchConfiguration('launch_rviz')),
        arguments=['-d', str(Path(get_package_share_directory('ur_moveit_config'))
                             / 'config' / 'moveit.rviz')],
        parameters=[moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics,
                    moveit_config.planning_pipelines,
                    moveit_config.joint_limits,
                    {'use_sim_time': use_sim_time}],
    )

    return [
        wait_robot_description,
        RegisterEventHandler(OnProcessExit(target_action=wait_robot_description,
                                           on_exit=[move_group, rviz])),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('ur_type', default_value='ur5e'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        OpaqueFunction(function=launch_setup),
    ])

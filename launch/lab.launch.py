"""Real UR10e + real Hand-E (via the UR tool flange) in one launch. Built like sim.launch.py.

    ros2 launch throw_robot lab.launch.py kinematics_params_file:=<calibration.yaml> [robot_ip:=...]

UR part: ur_robot_driver ur_control.launch.py, global namespace (/controller_manager, /robot_description).
  headless_mode:=true -> the driver sends the URScript itself: no External Control program on the pendant,
  but the robot must be in REMOTE CONTROL mode. The arm controller can then be active as soon as it connects.
  use_tool_communication stays false: the gripper's own socat (below) creates /tmp/ttyUR, not the UR driver
  (two socat processes on the same path would clash).
Gripper part: Hand-E driver under /gripper (same reason as in sim.launch.py: its files hard-code absolute
  /controller_manager and /robot_description). Real hardware over the tool flange RS485:
  the Hand-E hardware plugin itself forks `socat pty,link=/tmp/ttyUR,... tcp:<robot_ip>:54321` in on_init
  (robotiq_hande_driver hardware/src/socat_manager.cpp). socat is a child process of ros2_control_node, not a
  ROS node, so the /gripper namespace does not affect it (file path + TCP only).
  WARNING: on activation the plugin sends the Robotiq activation sequence (reset + activate) -> the fingers
  may move. Fingers empty, hands away.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.descriptions import ParameterValue
from launch_ros.parameter_descriptions import ParameterFile
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument('tf_prefix', default_value=''),   # needed by the gripper controller YAML
        DeclareLaunchArgument('robot_ip', default_value='192.168.56.101', description='UR10e IP address'),
        # No default on purpose: every UR has its own factory calibration. Extract it once with
        #   ros2 launch ur_calibration calibration_correction.launch.py robot_ip:=<ip> target_filename:=<file>
        DeclareLaunchArgument('kinematics_params_file',
                              description='Calibration YAML of THIS robot (ur_calibration output)'),
        DeclareLaunchArgument('gripper_frequency_hz', default_value='10',
                              description='Hand-E driver frequency_hz (Modbus polling) and controller update_rate'),
    ]
    robot_ip = LaunchConfiguration('robot_ip')
    gripper_hz = LaunchConfiguration('gripper_frequency_hz')

    ur = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('ur_robot_driver'), 'launch', 'ur_control.launch.py'])),
        launch_arguments={
            'ur_type': 'ur10e',
            'robot_ip': robot_ip,
            # declared by ur_rsp.launch.py (included by ur_control), reaches it through the launch context
            'kinematics_params_file': LaunchConfiguration('kinematics_params_file'),
            'headless_mode': 'true',
            'launch_rviz': 'true',
            'use_tool_communication': 'false',
        }.items(),
    )

    gripper_description = Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([FindPackageShare('robotiq_hande_description'),
                              'urdf', 'robotiq_hande_gripper.urdf.xacro']),
        ' use_fake_hardware:=false',
        ' tty_port:=/tmp/ttyUR',
        ' create_socat_tty:=true',
        ' socat_ip_address:=', robot_ip,
        ' socat_port:=54321',
        ' frequency_hz:=', gripper_hz,
    ])
    gripper_controllers = ParameterFile(
        PathJoinSubstitution([FindPackageShare('robotiq_hande_driver'),
                              'bringup', 'config', 'hande_controller.yaml']),
        allow_substs=True,
    )
    gripper = GroupAction([
        PushRosNamespace('gripper'),
        Node(
            package='controller_manager', executable='ros2_control_node',
            # second entry overrides update_rate: 10 from the driver's hande_controller.yaml
            parameters=[gripper_controllers, {'update_rate': ParameterValue(gripper_hz, value_type=int)}],
            remappings=[('~/robot_description', 'robot_description')],  # -> /gripper/robot_description
            output='both',
        ),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': ParameterValue(gripper_description, value_type=str)}],
            output='both',
        ),
        Node(
            package='controller_manager', executable='spawner',
            arguments=['joint_state_broadcaster', 'gripper_action_controller',
                       '--controller-manager', '/gripper/controller_manager'],
        ),
    ])

    return LaunchDescription(args + [ur, gripper])

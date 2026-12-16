"""Real UR10e + real Hand-E (via the UR tool flange) in one launch. Built like sim.launch.py.

    ros2 launch throw_robot lab.launch.py        # then press Play (ExternalControl.urp) on the pendant

By default this is exactly the tested 2-terminal start in one terminal:
    ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ip>
    ros2 launch throw_robot gripper.launch.py
Optional: kinematics_params_file:=<calibration.yaml> (default: UR's default calibration, like the plain launch),
          headless_mode:=true, robot_ip:=..., gripper_frequency_hz:=...

UR part: ur_robot_driver ur_control.launch.py, global namespace (/controller_manager, /robot_description).
  headless_mode false (default): load ExternalControl.urp on the pendant and press Play.
  headless_mode:=true -> the driver sends the URScript itself: no External Control program on the pendant,
  but the robot must be in REMOTE CONTROL mode. The arm controller can then be active as soon as it connects.
  use_tool_communication stays false: the gripper's own socat (below) creates /tmp/ttyUR, not the UR driver
  (two socat processes on the same path would clash).
Gripper part (launch/gripper.launch.py, included): Hand-E driver under /gripper (same reason as in sim.launch.py: its files hard-code absolute
  /controller_manager and /robot_description). Real hardware over the tool flange RS485:
  the Hand-E hardware plugin itself forks `socat pty,link=/tmp/ttyUR,... tcp:<robot_ip>:54321` in on_init
  (robotiq_hande_driver hardware/src/socat_manager.cpp). socat is a child process of ros2_control_node, not a
  ROS node, so the /gripper namespace does not affect it (file path + TCP only).
  WARNING: on activation the plugin sends the Robotiq activation sequence (reset + activate) -> the fingers
  may move. Fingers empty, hands away.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument('tf_prefix', default_value=''),   # needed by the gripper controller YAML
        DeclareLaunchArgument('robot_ip', default_value='192.168.56.101', description='UR10e IP address'),
        # Default = UR's generic calibration (what the plain ur_control launch uses). Better: this robot's own
        # factory calibration, extracted once with
        #   ros2 launch ur_calibration calibration_correction.launch.py robot_ip:=<ip> target_filename:=<file>
        DeclareLaunchArgument('kinematics_params_file',
                              default_value=PathJoinSubstitution([FindPackageShare('ur_description'), 'config',
                                                                  'ur10e', 'default_kinematics.yaml']),
                              description='Calibration YAML of THIS robot (ur_calibration output)'),
        DeclareLaunchArgument('headless_mode', default_value='false',
                              description='false: ExternalControl.urp + Play on the pendant (tested); '
                                          'true: no program, pendant in Remote Control mode'),
        DeclareLaunchArgument('gripper_delay', default_value='10.0',
                              description='Seconds before the gripper part starts (arm first, like the tested '
                                          '2-terminal start; arm controllers are loaded by then)'),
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
            'headless_mode': LaunchConfiguration('headless_mode'),
            'launch_rviz': 'true',
            'use_tool_communication': 'false',
        }.items(),
    )

    # Gripper: the same file you can start on its own next to a plain UR driver. Started gripper_delay s AFTER
    # the arm: on 2026-12-16 both together -> gripper activation failed 2 s after start (before Play) and the
    # dead gripper's spawner blocked the arm's spawner (shared lock file) -> no arm controllers at all.
    gripper = TimerAction(period=LaunchConfiguration('gripper_delay'), actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('throw_robot'), 'launch', 'gripper.launch.py'])),
        launch_arguments={'robot_ip': robot_ip, 'gripper_frequency_hz': gripper_hz}.items(),
    )])

    return LaunchDescription(args + [ur, gripper])

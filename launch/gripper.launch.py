"""Real Hand-E ONLY (via the UR tool flange), under /gripper. Run it NEXT TO the UR driver:

    ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur10e robot_ip:=<ip>    # terminal 1
    ros2 launch throw_robot gripper.launch.py                                          # terminal 2

Why /gripper: the Hand-E driver's own launch hard-codes /controller_manager and /robot_description, the same
names the UR driver uses -> two /controller_manager nodes, the gripper controller never gets loaded and its
action disappears. Here the gripper gets /gripper/controller_manager, /gripper/robot_description and the action
/gripper/gripper_action_controller/gripper_cmd (what throw_lab.yaml expects). lab.launch.py includes this file.

The Hand-E hardware plugin itself forks `socat pty,link=/tmp/ttyUR,... tcp:<robot_ip>:54321` (on_init);
the namespace does not affect it. The UR driver must NOT use use_tool_communication:=true (second socat on the
same /tmp/ttyUR). WARNING: on activation the plugin sends the Robotiq activation sequence -> fingers may move.

If the activation fails, the gripper ros2_control_node dies (exit -6). Then this launch shuts down COMPLETELY
(in lab.launch.py: the arm driver too) with a clear message, instead of running on half-broken.
A crashed ros2_control_node leaves its socat child running (orphan, still connected to <robot_ip>:54321) ->
the handler also stops that socat (SIGTERM: socat removes /tmp/ttyUR itself), so the next start is clean.
The spawner gives up after 15 s: by default it waits forever for its controller manager while holding a lock
file shared by ALL spawners on this PC (~/.ros/locks/ros2-control-controller-spawner.lock) -> a dead gripper
blocked the UR driver's spawner, the arm controllers were never loaded (seen 2026-12-16).
"""
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, GroupAction, LogInfo,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.descriptions import ParameterValue
from launch_ros.parameter_descriptions import ParameterFile
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument('tf_prefix', default_value=''),   # needed by the gripper controller YAML
        DeclareLaunchArgument('robot_ip', default_value='192.168.56.101',
                              description='UR10e IP address (socat connects to <robot_ip>:54321)'),
        DeclareLaunchArgument('gripper_frequency_hz', default_value='10',
                              description='Hand-E driver frequency_hz (Modbus polling) and controller update_rate'),
    ]
    robot_ip = LaunchConfiguration('robot_ip')
    gripper_hz = LaunchConfiguration('gripper_frequency_hz')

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
    control_node = Node(
        package='controller_manager', executable='ros2_control_node',
        # second entry overrides update_rate: 10 from the driver's hande_controller.yaml
        parameters=[gripper_controllers, {'update_rate': ParameterValue(gripper_hz, value_type=int)}],
        remappings=[('~/robot_description', 'robot_description')],  # -> /gripper/robot_description
        output='both',
    )
    gripper = GroupAction([
        PushRosNamespace('gripper'),
        control_node,
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': ParameterValue(gripper_description, value_type=str)}],
            output='both',
        ),
        Node(
            package='controller_manager', executable='spawner',
            arguments=['joint_state_broadcaster', 'gripper_action_controller',
                       '--controller-manager', '/gripper/controller_manager',
                       '--controller-manager-timeout', '15'],   # never wait forever holding the spawner lock
        ),
    ])
    # only one /tmp/ttyUR can exist per PC, so this pattern matches only the gripper's socat
    stop_socat = ExecuteProcess(cmd=['pkill', '-TERM', '-f', 'socat pty,link=/tmp/ttyUR'], output='log')
    stop_if_gripper_dies = RegisterEventHandler(OnProcessExit(
        target_action=control_node,
        on_exit=[
            LogInfo(msg='GRIPPER DRIVER STOPPED (activation failed? check the errors above, the pendant Tool I/O '
                        'settings and that the robot is ON) -> shutting down the whole launch, start it again'),
            stop_socat,
            # shut down only AFTER pkill finished (a Shutdown right away would SIGINT pkill before it runs)
            RegisterEventHandler(OnProcessExit(
                target_action=stop_socat,
                on_exit=[EmitEvent(event=Shutdown(reason='gripper ros2_control_node exited'))],
            )),
        ],
    ))

    return LaunchDescription(args + [gripper, stop_if_gripper_dies])

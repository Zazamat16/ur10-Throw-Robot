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
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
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

    return LaunchDescription(args + [gripper])

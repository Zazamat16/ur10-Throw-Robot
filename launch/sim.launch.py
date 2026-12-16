from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution,
                                  PythonExpression)
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.descriptions import ParameterValue
from launch_ros.parameter_descriptions import ParameterFile
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # Needed by $(var tf_prefix) in the gripper's controller YAML
    tf_prefix_arg = DeclareLaunchArgument('tf_prefix', default_value='')

    # Gripper loop rate. Goes to BOTH places that set it in the driver:
    #  - controller_manager update_rate (controllers + /gripper/joint_states run at this rate; sim + real)
    #  - xacro frequency_hz (Modbus polling thread of the REAL driver; the fake hardware ignores it)
    gripper_hz_arg = DeclareLaunchArgument(
        'gripper_frequency_hz', default_value='10',
        description='Hand-E controller_manager update_rate and driver frequency_hz (Hz)')
    gripper_hz = LaunchConfiguration('gripper_frequency_hz')

    # Start pose of the mock arm. false: UR default (upright, base 0). true: config/sim_start_lab.yaml
    # (where the real robot stands), via our wrapper xacro = the original UR xacro + other start pose.
    start_arg = DeclareLaunchArgument(
        'start_at_lab_pose', default_value='false', choices=['true', 'false'],
        description='Start the mock arm at config/sim_start_lab.yaml instead of the UR default pose')
    ur_xacro = PathJoinSubstitution([FindPackageShare('ur_robot_driver'), 'urdf', 'ur.urdf.xacro'])
    lab_xacro = PathJoinSubstitution([FindPackageShare('throw_robot'), 'urdf', 'ur_sim_lab_start.urdf.xacro'])
    description_file = PythonExpression(
        ["'", lab_xacro, "' if '", LaunchConfiguration('start_at_lab_pose'), "' == 'true' else '", ur_xacro, "'"])

    # UR10e mock: global namespace
    ur = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('ur_robot_driver'), 'launch', 'ur_control.launch.py'])),
        launch_arguments={
            'ur_type': 'ur10e',
            'robot_ip': '0.0.0.0',
            'use_mock_hardware': 'true',
            'launch_rviz': 'false',  # we start our own RViz below (shows arm + gripper)
            'description_file': description_file,
        }.items(),
    )

    # Hand-E: same files as the driver's preview launch, but under /gripper
    gripper_description = Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([FindPackageShare('robotiq_hande_description'),
                              'urdf', 'robotiq_hande_gripper.urdf.xacro']),
        ' use_fake_hardware:=true',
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

    # RViz with two RobotModel displays: /robot_description (arm) + /gripper/robot_description.
    # Both models share one TF tree: the gripper URDF's root link is tool0.
    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', PathJoinSubstitution([FindPackageShare('throw_robot'), 'config', 'sim.rviz'])],
        output='log',
    )

    return LaunchDescription([tf_prefix_arg, gripper_hz_arg, start_arg, ur, gripper, rviz])
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from throw_robot.throw_node import Abort, detect_robot, robot_refusal

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


class MoveArm(Node):
    def __init__(self):
        super().__init__('move_arm')
        # Same interlock as throw_node (move_arm has no speed checks at all -> sim only by default)
        self.declare_parameter('arm.allow_real_robot', False)
        kind, plugins = detect_robot(self)
        self.get_logger().info(f'Robot: {kind.upper()} ({", ".join(plugins) or "no /robot_description"})')
        refusal = robot_refusal(kind, plugins, self.get_parameter('arm.allow_real_robot').value, 'move_arm')
        if refusal:
            raise Abort(refusal)
        self.client = ActionClient(
            self, FollowJointTrajectory,
            '/scaled_joint_trajectory_controller/follow_joint_trajectory')

        self.declare_parameter('sequence', ['home'])
        self.declare_parameter('durations', [3.0])
        sequence = self.get_parameter('sequence').value
        durations = self.get_parameter('durations').value

        self.poses = []
        for name, dt in zip(sequence, durations):
            param = f'poses.{name}'
            if not self.has_parameter(param):
                self.declare_parameter(param, [0.0] * 6)
            positions = list(self.get_parameter(param).value)
            self.poses.append((positions, dt))
            self.get_logger().info(f'{name}: {positions} in {dt}s')

    def send(self, poses):
        """poses: list of (joint positions in rad, seconds to reach it from the previous pose)"""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        t = 0.0
        for positions, dt in poses:
            t += dt
            point = JointTrajectoryPoint()
            point.positions = positions
            point.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            goal.trajectory.points.append(point)

        self.get_logger().info('Waiting for controller...')
        self.client.wait_for_server()
        return self.client.send_goal_async(goal)


def main():
    rclpy.init()
    try:
        node = MoveArm()
    except Abort as e:
        rclpy.logging.get_logger('move_arm').error(f'ABORTED: {e}')
        rclpy.try_shutdown()
        return 1

    goal_future = node.send(node.poses)
    rclpy.spin_until_future_complete(node, goal_future)
    handle = goal_future.result()
    if not handle.accepted:
        node.get_logger().error('Goal rejected')
        return

    result_future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    code = result_future.result().result.error_code
    node.get_logger().info(f'Done, error_code = {code} (0 = success)')

    node.destroy_node()
    rclpy.shutdown()
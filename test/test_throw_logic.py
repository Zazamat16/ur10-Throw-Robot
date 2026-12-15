"""Offline tests for throw_node logic the simulation cannot reach (no ROS graph needed).

Run:  cd ~/ros2_ws && colcon test --packages-select throw_robot && colcon test-result --verbose
  or: python3 -m pytest src/throw_robot/test/test_throw_logic.py
"""
from action_msgs.msg import GoalStatus
from control_msgs.action import ParallelGripperCommand
import pytest
import rclpy.logging
from throw_robot.throw_node import Abort, cubic, ThrowNode


def node_with_gripper_result(status, stalled, reached_goal, position):
    """ThrowNode without __init__ (no action servers); the gripper returns a fixed result."""
    node = ThrowNode.__new__(ThrowNode)
    node.log = rclpy.logging.get_logger('test_throw_logic')
    node.gripper_closed = 0.0
    result = ParallelGripperCommand.Result(stalled=stalled, reached_goal=reached_goal)
    result.state.position = [position]
    node.send_gripper = lambda position: None
    node.gripper_result = lambda future, what: (status, result)
    return node


def test_real_grasp_aborted_and_stalled_is_ok():
    # Real Hand-E with allow_stalling: false reports a grasped ball as ABORTED + stalled
    node_with_gripper_result(GoalStatus.STATUS_ABORTED, True, False, 0.019).close_gripper()


def test_empty_gripper_only_warns():
    node_with_gripper_result(GoalStatus.STATUS_SUCCEEDED, False, True, 0.0).close_gripper()


def test_canceled_close_aborts():
    with pytest.raises(Abort):
        node_with_gripper_result(GoalStatus.STATUS_CANCELED, False, False, 0.01).close_gripper()


def test_rest_to_rest_peak_speed_is_1_5_times_average():
    lo, hi, vmax = cubic(0.0, 0.0, 1.0, 0.0, 2.0)
    assert (lo, hi) == (0.0, 1.0)
    assert vmax == pytest.approx(1.5 * 1.0 / 2.0, rel=1e-3)


def test_release_velocity_bounds():
    # 1 rad in 1 s from rest: |v| <= 3 rad/s stays inside, above that it swings back first
    lo, _, _ = cubic(0.0, 0.0, 1.0, 3.0, 1.0)
    assert lo > -1e-9
    lo, _, _ = cubic(0.0, 0.0, 1.0, 4.0, 1.0)
    assert lo < -0.01
    # |v| >= 1.5 rad/s: fastest at the release point
    _, _, vmax = cubic(0.0, 0.0, 1.0, 1.5, 1.0)
    assert vmax == pytest.approx(1.5, rel=1e-3)


def test_wrong_sign_overshoots():
    _, hi, _ = cubic(0.0, 0.0, 1.0, -1.0, 1.0)
    assert hi > 1.0

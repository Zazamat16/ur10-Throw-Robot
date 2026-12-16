"""Offline tests for throw_node logic the simulation cannot reach (no ROS graph needed).

Run:  cd ~/ros2_ws && colcon test --packages-select throw_robot && colcon test-result --verbose
  or: python3 -m pytest src/throw_robot/test/test_throw_logic.py
"""
from action_msgs.msg import GoalStatus
from control_msgs.action import ParallelGripperCommand
import pytest
import rclpy.logging
from throw_robot.throw_node import (Abort, big_turns, crossing_time, cubic, hardware_kind, ReleasePredictor,
                                   robot_refusal, ThrowNode)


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


# ---------------------------------------------------------------- /joint_states release trigger
def run_predictor(predictor, start, vel, dt=0.002, steps=1000, give_velocity=True):
    """Feed constant-velocity samples every dt; return the first decision (or None)."""
    for k in range(steps):
        t = k * dt
        decision = predictor.update(t, start + vel * t, vel if give_velocity else None)
        if decision is not None:
            return decision
    return None


@pytest.mark.parametrize('direction', [1.0, -1.0])
def test_predicts_exact_crossing_in_both_directions(direction):
    # from 0 towards release = direction * 1.0 at 2.5 rad/s -> crosses at t = 0.4 s
    pred = ReleasePredictor(release=direction * 1.0, arm_threshold=direction * 1.0,
                            direction=direction, latency=0.0)
    t_open, predicted = run_predictor(pred, 0.0, direction * 2.5)
    assert predicted
    assert t_open == pytest.approx(0.4, abs=1e-9)


def test_latency_opens_earlier_by_latency():
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0 - 2.5 * 0.05, direction=1.0, latency=0.05)
    t_open, predicted = run_predictor(pred, 0.0, 2.5)
    assert predicted
    assert t_open == pytest.approx(0.4 - 0.05, abs=1e-9)


def test_never_fires_if_swing_starts_past_the_trigger():
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0, direction=1.0, latency=0.0)
    assert run_predictor(pred, 1.1, 2.5) is None
    assert not pred.armed


def test_message_gap_over_the_crossing_sends_now_marked_late():
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0, direction=1.0, latency=0.0)
    for k in range(10):                       # 500 Hz, far away from the release pose
        assert pred.update(k * 0.002, 0.1 + k * 0.001, 0.5) is None
    assert pred.update(0.5, 1.05, 2.5) == (0.5, False)   # next sample is already past it


def test_without_velocity_uses_finite_difference():
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0, direction=1.0, latency=0.0)
    t_open, predicted = run_predictor(pred, 0.0, 2.5, give_velocity=False)
    assert predicted
    assert t_open == pytest.approx(0.4, abs=1e-9)


def test_processing_delay_extends_the_horizon():
    # crossing 3 ms after this sample: beyond one period (2 ms) ...
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0, direction=1.0, latency=0.0)
    pred.armed = True
    assert pred.update(0.0, 1.0 - 2.5 * 0.003, 2.5, now=0.0) is None
    # ... but if we process it 1.5 ms late, the next one is only seen at 3.5 ms -> schedule now
    pred = ReleasePredictor(release=1.0, arm_threshold=1.0, direction=1.0, latency=0.0)
    pred.armed = True
    t_open, predicted = pred.update(0.0, 1.0 - 2.5 * 0.003, 2.5, now=0.0015)
    assert predicted and t_open == pytest.approx(0.003)


def test_crossing_time_interpolates_both_directions():
    assert crossing_time([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)], 1.5, 1.0) == pytest.approx(1.5)
    assert crossing_time([(0.0, 0.0), (1.0, -1.0)], -0.25, -1.0) == pytest.approx(0.25)
    assert crossing_time([(0.0, 0.0), (1.0, 1.0)], 5.0, 1.0) is None


def test_big_turns_flags_a_pose_one_turn_off():
    pick = [4.45, -1.19, 2.13, -2.39, 4.71, 3.09]
    sim_placeholder = [0.0, -2.20, 2.00, -1.57, -1.57, 0.0]
    joints = [j for j, _ in big_turns(pick, sim_placeholder)]
    assert joints == ['shoulder_pan_joint', 'wrist_2_joint']   # wrist_3 3.09 -> 0.0 is 177 deg: not > 180
    assert big_turns(pick, [4.45, -1.90, 2.13, -2.39, 4.71, 3.09]) == []


MOCK_URDF = '<ros2_control name="ur10e" type="system">\n  <hardware>\n    <plugin>mock_components/GenericSystem</plugin>'
REAL_URDF = '<ros2_control name="ur10e" type="system">\n  <hardware>\n    <plugin>ur_robot_driver/URPositionHardwareInterface</plugin>'


def test_hardware_kind_tells_mock_from_real():
    assert hardware_kind(MOCK_URDF) == ('sim', ['mock_components/GenericSystem'])
    assert hardware_kind(REAL_URDF) == ('real', ['ur_robot_driver/URPositionHardwareInterface'])
    assert hardware_kind(MOCK_URDF + REAL_URDF)[0] == 'real'     # any real hardware -> real
    assert hardware_kind('<robot/>')[0] == 'unknown'
    assert hardware_kind(None)[0] == 'unknown'


def test_real_or_unknown_robot_refused_unless_allowed():
    assert robot_refusal('sim', [], allowed=False) is None
    assert 'REAL ROBOT' in robot_refusal('real', ['ur_robot_driver/URPositionHardwareInterface'], allowed=False)
    assert 'UNKNOWN' in robot_refusal('unknown', [], allowed=False)
    assert robot_refusal('real', ['x'], allowed=True) is None

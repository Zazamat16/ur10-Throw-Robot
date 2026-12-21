"""Offline tests for throw_node logic the simulation cannot reach (no ROS graph needed).

Run:  cd ~/ros2_ws && colcon test --packages-select throw_robot && colcon test-result --verbose
  or: python3 -m pytest src/throw_robot/test/test_throw_logic.py
"""
import os

from action_msgs.msg import GoalStatus
from control_msgs.action import ParallelGripperCommand
import pytest
import rclpy
import rclpy.context
import rclpy.logging
from throw_robot.throw_node import (Abort, big_turns, crossing_time, cubic, hardware_kind, ReleasePredictor,
                                    robot_refusal, SwingPlan, ThrowConfig, ThrowNode, trigger_joint)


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


# ---------------------------------------------------------------- planned-trajectory latency compensation
# shoulder_lift of config/throw_lab_fast.yaml (20 deg design): accelerating swing, gripper latency 0.25 s
FAST = dict(windup=-0.7485, release=-0.54, velocity=0.379, duration=1.1)


def test_swing_plan_is_the_controller_spline():
    plan = SwingPlan(**FAST)
    lo, hi, vmax = cubic(FAST['windup'], 0.0, FAST['release'], FAST['velocity'], FAST['duration'])
    assert plan.position(0.0) == pytest.approx(FAST['windup']) and plan.velocity(0.0) == pytest.approx(0.0)
    assert plan.position(1.1) == pytest.approx(FAST['release']) and plan.velocity(1.1) == pytest.approx(0.379)
    assert lo == pytest.approx(FAST['windup']) and hi == pytest.approx(FAST['release'])
    for tau in (0.05, 0.3, 0.77, 1.05):
        assert plan.time_at(plan.position(tau)) == pytest.approx(tau, abs=1e-9)
        h = 1e-6
        assert plan.velocity(tau) == pytest.approx((plan.position(tau + h) - plan.position(tau - h)) / 2e-6,
                                                   abs=1e-6)


def run_planned_swing(direction, scaling, latency=0.25, use_plan=True, dt=0.002):
    """Feed /joint_states-like samples of the planned swing, run by the controller at `scaling` (slider):
    real time t -> trajectory time tau = scaling * t. Returns (send time + latency) - real release time, i.e.
    how late the fingers start to open (> 0 = late)."""
    sign = direction
    plan = SwingPlan(sign * FAST['windup'], sign * FAST['release'], sign * FAST['velocity'], FAST['duration'])
    t_release = FAST['duration'] / scaling
    trigger = plan.position(FAST['duration'] - latency)
    pred = ReleasePredictor(release=plan.r, arm_threshold=trigger, direction=sign, latency=latency,
                            plan=plan if use_plan else None)
    k = 0
    while True:
        t = k * dt + 0.0007     # samples not aligned with the plan (exactly on the open time = float edge case)
        tau = min(scaling * t, FAST['duration'])
        decision = pred.update(t, plan.position(tau), scaling * plan.velocity(tau))
        if decision is not None:
            t_open, predicted = decision
            assert predicted
            return t_open + latency - t_release
        k += 1
        assert t < 2 * t_release, 'never fired'


@pytest.mark.parametrize('direction', [1.0, -1.0])
@pytest.mark.parametrize('scaling', [1.0, 0.33])
def test_planned_trigger_opens_exactly_on_an_accelerating_swing(direction, scaling):
    assert run_planned_swing(direction, scaling) == pytest.approx(0.0, abs=1e-6)


def test_old_constant_speed_trigger_was_late_on_the_same_swing():
    # what the mock measured before the fix (RELEASE ERROR +28.78 ms = this + ~0.7 ms timer delay)
    assert run_planned_swing(1.0, 1.0, use_plan=False) == pytest.approx(0.0281, abs=0.001)


def test_planned_trigger_without_latency_fires_at_the_release():
    assert run_planned_swing(1.0, 1.0, latency=0.0) == pytest.approx(0.0, abs=1e-6)


def test_crossing_time_interpolates_both_directions():
    assert crossing_time([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)], 1.5, 1.0) == pytest.approx(1.5)
    assert crossing_time([(0.0, 0.0), (1.0, -1.0)], -0.25, -1.0) == pytest.approx(0.25)
    assert crossing_time([(0.0, 0.0), (1.0, 1.0)], 5.0, 1.0) is None


def test_trigger_joint_is_shoulder_lift_unless_it_stands_still():
    w = [4.45, -1.0, 0.5, -3.0, 4.71, 3.09]
    assert trigger_joint(w, [4.45, -0.9, 1.5, -2.0, 4.71, 3.09]) == 'shoulder_lift_joint'   # lift moves 0.1
    assert trigger_joint(w, [4.45, -1.0, 0.9, -2.0, 4.71, 3.09]) == 'wrist_1_joint'         # lift still
    assert trigger_joint(w, [4.45, -1.01, 1.5, -2.9, 4.71, 3.09]) == 'elbow_joint'          # elbow toss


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


# ---------------------------------------------------------------- flip stop + cell limits in the real configs
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config')
OLD_CANDLE = [4.45, -1.5708, 0.0, -2.7828, 4.71, 3.0892]   # the vertical candle (2026-12-17, replaced)


def load_config(name, *overrides):
    """Load a params file through ThrowConfig (the code throw_node and check_throw use). No robot needed."""
    args = ['--ros-args', '--params-file', os.path.join(CONFIG, name)]
    for o in overrides:
        args += ['-p', o]
    context = rclpy.context.Context()
    rclpy.init(args=args, context=context)
    try:
        node = ThrowConfig('throw_node', context=context)
        out = {'flip': node.flip, 'legs': {r: [(w, n, t) for w, _, n, t in node.transfer_legs(r)]
                                           for r in ('to_windup', 'to_pick')},
               'poses': node.poses, 'peak': node.swing_peak, 'notes': node.notes, 'timing': node.timing,
               'heights': dict(node.move_heights), 'max_height': node.max_height,
               'release_vel': node.release_vel, 'acc': node.swing_peak_acc, 'max_acc': node.max_acc,
               'design': node.design_swing, 'speed_scale': node.speed_scale}
        node.destroy_node()
        return out
    finally:
        rclpy.shutdown(context=context)


def test_lab_config_without_flip_unchanged():
    c = load_config('throw_lab.yaml')
    assert not c['flip']
    assert c['legs']['to_windup'] == [('pick -> windup', 'windup', 3.0)]
    assert c['legs']['to_pick'] == [('follow -> pick', 'pick', 4.0)]
    # cell limits: checked for every move; the gentle lab toss stays far below the 1.55 m limit
    assert set(c['heights']) == {'pick -> windup', 'windup -> release (swing)', 'release -> follow', 'follow -> pick'}
    assert max(e['high'] for e in c['heights'].values()) == pytest.approx(1.376, abs=0.01)


@pytest.mark.parametrize('name,limit', [('throw_lab_fast.yaml', 1.9), ('throw_lab_flip_slow.yaml', 1.0)])
def test_flip_configs_route_through_the_flip_and_stay_under_the_ceiling(name, limit):
    c = load_config(name)
    assert c['flip'] and c['peak'] <= limit
    assert [w for w, _, _ in c['legs']['to_windup']] == ['pick -> flip', 'flip -> windup']
    assert [w for w, _, _ in c['legs']['to_pick']] == ['follow -> flip', 'flip -> pick']
    assert c['poses']['flip'][2] == 0.0                                # elbow stretched: changes sign here
    assert not any('turns' in n for n in c['notes'])                   # no leg turns a joint > 180 deg
    assert len(c['heights']) == 6
    assert all(e['high'] <= c['max_height'] == 1.55 for e in c['heights'].values())
    assert 0.0 < max(e['res'] for e in c['heights'].values()) < 0.01  # sampling resolution < 1 cm


@pytest.mark.parametrize('name,limit', [('throw_lab_toss.yaml', 1.3), ('throw_lab_toss_slow.yaml', 1.0)])
def test_toss_configs_need_no_flip_and_stay_under_the_ceiling(name, limit):
    c = load_config(name)
    assert not c['flip'] and c['peak'] <= limit
    assert c['legs']['to_windup'] == [('pick -> windup', 'windup', c['timing']['to_windup'])]
    # elbow up (positive) in every swing pose with a margin from the stretched-arm singularity
    assert all(c['poses'][k][2] >= 0.2 for k in ('pick', 'windup', 'release', 'follow'))
    assert max(e['high'] for e in c['heights'].values()) <= c['max_height']


def test_slow_flip_config_has_the_same_poses_as_the_fast_one():
    fast, slow = load_config('throw_lab_fast.yaml'), load_config('throw_lab_flip_slow.yaml')
    assert fast['poses'] == slow['poses']
    assert slow['timing']['swing'] > fast['timing']['swing'] and slow['peak'] < fast['peak']


def test_flip_config_without_leg_timing_is_refused():
    with pytest.raises(Abort, match='flip_to_windup'):
        load_config('throw_lab_fast.yaml', 'timing.flip_to_windup:=-1.0')


def test_old_candle_config_is_refused():
    # A file with poses.candle must not be silently ignored (that would flip the elbow next to the table)
    with pytest.raises(Abort, match='renamed to poses.flip'):
        load_config('throw_lab.yaml', 'poses.candle:=' + str(OLD_CANDLE))


def test_ceiling_refuses_the_old_vertical_candle():
    # The vertical candle as flip pose: the ball reached 1.69 m > 1.55 m (ceiling 1.75 m - 0.20 m margin)
    timing = [f'timing.{n}:=3.5' for n in ('to_flip', 'flip_to_windup', 'follow_to_flip', 'flip_to_pick')]
    with pytest.raises(Abort, match=r'pick -> flip: highest point 1\.6\d\d m \(ball'):
        load_config('throw_lab.yaml', 'poses.flip:=' + str(OLD_CANDLE), *timing)


def test_ceiling_and_pan_range_refuse_a_config():
    with pytest.raises(Abort, match='highest point 1.376 m'):              # lab toss under a 1.30 m limit
        load_config('throw_lab.yaml', 'safety.max_height:=1.30')
    with pytest.raises(Abort, match='shoulder_pan 4.4500 rad .* outside the allowed pan range'):
        load_config('throw_lab.yaml', 'safety.pan_range:=[5.0, 6.0]')
    with pytest.raises(Abort, match='safety.pan_range must be'):
        load_config('throw_lab.yaml', 'safety.pan_range:=[5.0, 4.0]')


# ---------------------------------------------------------------- tuning knobs (swing.speed_scale, acceleration)
def test_speed_scale_keeps_the_path_and_scales_velocities_and_times():
    base, slow = load_config('throw_lab_toss.yaml'), load_config('throw_lab_toss.yaml', 'swing.speed_scale:=0.9')
    assert slow['poses'] == base['poses']                                       # same windup / release / follow
    assert slow['timing']['swing'] == pytest.approx(base['timing']['swing'] / 0.9)
    assert slow['timing']['follow'] == pytest.approx(base['timing']['follow'] / 0.9)
    assert slow['release_vel'] == pytest.approx([v * 0.9 for v in base['release_vel']])
    assert slow['design'] == base['design']                                     # the file values, unscaled
    assert slow['peak'] == pytest.approx(base['peak'] * 0.9, rel=1e-3)
    assert slow['acc'] == pytest.approx(base['acc'] * 0.81, rel=1e-6)           # acceleration ~ k^2
    assert base['acc'] == pytest.approx(4.84, abs=0.01) and base['max_acc'] == 5.0
    assert max(e['high'] for e in slow['heights'].values()) == pytest.approx(
        max(e['high'] for e in base['heights'].values()), abs=0.003)            # same path -> same heights


def test_speed_scale_over_the_limits_is_refused_with_the_largest_that_fits():
    with pytest.raises(Abort, match=r'acceleration 5\.\d+ rad/s\^2 > arm\.max_joint_acceleration 5\.0.*at most 1\.01'):
        load_config('throw_lab_toss.yaml', 'swing.speed_scale:=1.05')
    load_config('throw_lab_toss.yaml', 'swing.speed_scale:=1.05', 'arm.max_joint_acceleration:=6.0',
                'arm.max_joint_velocity:=1.4')                                  # raised on purpose: accepted
    for bad in ('0.0', '2.0'):
        with pytest.raises(Abort, match='swing.speed_scale must be in'):
            load_config('throw_lab_toss.yaml', f'swing.speed_scale:={bad}')



def test_toss_fast_file_is_the_toss_with_the_real_lab_knobs():
    # the working real setup 2026-12-21 = the toss file + -p swing.speed_scale:=1.3 -p arm.max_joint_velocity:=1.7
    # -p arm.max_joint_acceleration:=8.5: same scaled swing, same path, same limits
    fast = load_config('throw_lab_toss_fast.yaml')
    cmd = load_config('throw_lab_toss.yaml', 'swing.speed_scale:=1.3', 'arm.max_joint_velocity:=1.7',
                      'arm.max_joint_acceleration:=8.5')
    for key in ('poses', 'timing', 'release_vel', 'design', 'peak', 'acc', 'max_acc', 'heights'):
        assert fast[key] == cmd[key], key
    assert fast['peak'] == pytest.approx(1.64, abs=0.01) and fast['acc'] == pytest.approx(8.18, abs=0.01)

@pytest.mark.parametrize('name', ['throw_lab.yaml', 'throw_lab_fast.yaml', 'throw_lab_flip_slow.yaml',
                                  'throw_lab_toss.yaml', 'throw_lab_toss_slow.yaml', 'throw_lab_toss_fast.yaml',
                                  'throw_lab_toss_low.yaml', 'throw_sim.yaml'])
def test_every_config_fits_its_acceleration_limit(name):
    c = load_config(name)
    assert c['acc'] <= c['max_acc']


def test_trial_log_round_trip(tmp_path):
    from throw_robot.tuning import append_trial, params_file_from_argv, read_trials, set_landing, TRIAL_FIELDS
    path = str(tmp_path / 'sub' / 'trials.csv')
    for n in (1, 2):
        append_trial(path, {'time': f't{n}', 'robot': 'sim', 'cycle': n, 'speed_scale': 1.0})
    rows = read_trials(path)
    assert [r['cycle'] for r in rows] == ['1', '2'] and list(rows[0]) == TRIAL_FIELDS
    assert set_landing(path, 1.4234)[0] == 2                                    # last row without a landing
    assert set_landing(path, 1.38, note='slipped')[0] == 1
    rows = read_trials(path)
    assert (rows[0]['landing_m'], rows[0]['note'], rows[1]['landing_m']) == ('1.380', 'slipped', '1.423')
    with pytest.raises(ValueError, match='already has a landing'):
        set_landing(path, 1.0)
    assert params_file_from_argv(['x', '--ros-args', '--params-file', '/a/b.yaml', '-p', 'c:=1']) == '/a/b.yaml'
    with open(path, 'w') as f:
        f.write('other,columns\n')
    with pytest.raises(ValueError, match='other columns'):
        append_trial(path, {})


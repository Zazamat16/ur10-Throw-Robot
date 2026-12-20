"""throw_node: pick a ball, swing the arm, open the gripper mid-swing.

Everything configurable comes from ROS parameters (see config/throw_sim.yaml, config/throw_lab.yaml):
    ros2 run throw_robot throw_node --ros-args --params-file <path to throw_sim.yaml>

Cycle:  open -> wait -> close (grasp check) -> windup -> swing (release mid-swing) -> back to pick
Release trigger (release.trigger): 'joint_states' (default, ~500 Hz + one-shot timer at the predicted
crossing) or 'feedback' (old: FollowJointTrajectory feedback, 20 Hz).
Tuning knobs (command line, no file editing): swing.speed_scale (same path, k times faster: release velocities
x k, swing + follow times / k) and gripper.latency (when "open" is sent). Every finished swing is appended to
log.trials_file (CSV, tools/tune_throw.py reads it; you add where the ball landed).
Cell limits (safety.*): every point of arm + Hand-E + ball stays below safety.max_height along EVERY move
(interpolated, arm_geometry.py), shoulder_pan stays inside safety.pan_range; checked before anything moves.
Any rejected goal / failed action raises Abort: the node stops and leaves the robot where it is.
"""
import datetime
import math
import os
import re
import signal
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.exceptions import InvalidParameterTypeException, ParameterUninitializedException
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.wait_for_message import wait_for_message
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, ParallelGripperCommand
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from throw_robot.arm_geometry import (ArmGeometry, hermite_samples, LABEL, line_samples, pan_problem)
from throw_robot.tuning import (append_trial, cubic_peak_acceleration, DEFAULT_TRIALS, fmt_values,
                                params_file_from_argv, SPEED_SCALE_RANGE)

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
SWING_JOINTS = ['shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint']  # only these may move in the swing
MIN_TRIGGER_TRAVEL = 0.05               # rad: the trigger joint must travel at least this far in the swing


def trigger_joint(windup, release):
    """The joint whose position decides when the gripper opens: shoulder_lift if it travels >= 0.05 rad from
    windup to release (every big-swing config), else the swing joint that travels the most (an elbow-only or
    elbow + wrist_1 toss: shoulder_lift stands still there)."""
    def travel(j):
        k = JOINTS.index(j)
        return abs(release[k] - windup[k])
    if travel('shoulder_lift_joint') >= MIN_TRIGGER_TRAVEL:
        return 'shoulder_lift_joint'
    return max(SWING_JOINTS, key=travel)
TRIGGERS = ('joint_states', 'feedback')
POSE_NAMES = ['pick', 'windup', 'release', 'follow']
TIMINGS = ['to_pick', 'pick_wait', 'to_windup', 'windup_hold', 'swing', 'follow']
# Optional flip stop (poses.flip): the transfers go pick -> flip -> windup and follow -> flip -> pick (the elbow
# changes sign there, away from the table, see tools/design_throw.py section 10). These timings then replace
# to_windup; to_pick is still used for the very first move from wherever the arm stands to pick.
FLIP_TIMINGS = ['to_flip', 'flip_to_windup', 'follow_to_flip', 'flip_to_pick']
ZERO = [0.0] * len(JOINTS)
RESPONSE_TIMEOUT = 5.0   # s, max wait for any action server to accept/reject a goal
STATUS = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_ABORTED: 'ABORTED',
          GoalStatus.STATUS_CANCELED: 'CANCELED', GoalStatus.STATUS_UNKNOWN: 'UNKNOWN'}


class Abort(Exception):
    """Stop throwing and leave the robot where it is (message says why)."""


def to_duration(seconds):
    ns = int(round(seconds * 1e9))
    return Duration(sec=ns // 10**9, nanosec=ns % 10**9)


def point(positions, velocities, t):
    return JointTrajectoryPoint(positions=list(positions), velocities=list(velocities),
                                time_from_start=to_duration(t))


def cubic(p0, v0, p1, v1, duration, steps=200):
    """Sample the cubic the trajectory controller uses between two waypoints that have positions AND
    velocities. Returns (lowest position, highest position, highest |velocity|) on that segment."""
    lo, hi, vmax = min(p0, p1), max(p0, p1), 0.0
    m0, m1 = v0 * duration, v1 * duration          # velocities scaled to the segment (s = 0..1)
    for k in range(steps + 1):
        s = k / steps
        p = ((2*s**3 - 3*s**2 + 1) * p0 + (s**3 - 2*s**2 + s) * m0
             + (-2*s**3 + 3*s**2) * p1 + (s**3 - s**2) * m1)
        v = ((6*s**2 - 6*s) * p0 + (3*s**2 - 4*s + 1) * m0
             + (-6*s**2 + 6*s) * p1 + (3*s**2 - 2*s) * m1) / duration
        lo, hi, vmax = min(lo, p), max(hi, p), max(vmax, abs(v))
    return lo, hi, vmax


def stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class SwingPlan:
    """The planned windup -> release segment of ONE joint: the cubic Hermite spline the trajectory controller
    follows between the windup point (at rest) and the release point (velocity v), duration T.

        q(tau) = h00 * windup + h01 * release + h11 * T * v,   s = tau / T,
        h00 = 2s^3 - 3s^2 + 1,  h01 = -2s^3 + 3s^2,  h11 = s^3 - s^2     (h10 * 0: starts at rest)

    check_config refuses swings that overshoot (|v| T > 3 * distance), so q is monotonic on [0, T] and the planned
    time of any position can be found by bisection (time_at)."""

    def __init__(self, windup, release, velocity, duration):
        self.w, self.r, self.v, self.T = windup, release, velocity, duration

    def position(self, tau):
        s = min(max(tau / self.T, 0.0), 1.0)
        return ((2 * s**3 - 3 * s**2 + 1) * self.w + (-2 * s**3 + 3 * s**2) * self.r
                + (s**3 - s**2) * self.T * self.v)

    def velocity(self, tau):
        s = min(max(tau / self.T, 0.0), 1.0)
        return ((6 * s**2 - 6 * s) * self.w + (-6 * s**2 + 6 * s) * self.r) / self.T + (3 * s**2 - 2 * s) * self.v

    def time_at(self, pos):
        """Planned time (0..T) at which the joint passes pos (clamped to the segment)."""
        sign = 1.0 if self.r >= self.w else -1.0
        lo, hi = 0.0, self.T
        for _ in range(50):                 # 2^-50 * T: far below a microsecond
            mid = 0.5 * (lo + hi)
            if sign * (self.position(mid) - pos) < 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


class ReleasePredictor:
    """Decide from /joint_states samples of the trigger joint WHEN to send 'open'.

    Plain Python (no ROS) so it can be unit-tested. Times are seconds on the stamp clock.
    The gripper needs `latency` seconds from 'open' to moving fingers, so 'open' must go out `latency` seconds
    BEFORE the arm reaches the release pose.

    With a plan (SwingPlan, what throw_node uses): the measured position gives the planned time tau on the
    spline, and measured speed / planned speed at tau gives the controller's speed scaling sc (pendant slider;
    the scaled_joint_trajectory_controller runs the trajectory clock at sc times real time). The arm then needs
    (T - tau) / sc real seconds to the release, so 'open' goes out when tau reaches T - sc * latency. This uses
    the planned position, velocity AND acceleration (the whole spline), so an arm that is still speeding up
    is handled exactly; at 100 % slider the open point is the planned position at T - latency.

    Without a plan (old behaviour, kept for the tests): the arm is assumed to keep its current speed for
    `latency` seconds, i.e. open at release - v_measured * latency. On an accelerating swing that opens LATE
    (mock 2026-12-17, 20 deg design, latency 0.25 s: +28.8 ms).
    """

    def __init__(self, release, arm_threshold, direction, latency, period=0.002, plan=None):
        self.release = release              # release pose of the trigger joint (rad)
        self.arm_threshold = arm_threshold  # must first be seen on the windup side of this
        self.direction = direction          # +1 / -1: direction of the swing
        self.latency = latency
        self.period = period                # expected time between messages, learned (average)
        self.plan = plan                    # SwingPlan of the trigger joint, or None
        self.scaling = None                 # last speed-scaling estimate (for the log)
        self.armed = False
        self.done = False
        self.last = None                    # (stamp, position) of the previous sample

    def update(self, stamp, pos, vel=None, now=None):
        """Feed one sample. Returns None (keep waiting) or (t_open, predicted).

        predicted=True:  open point comes before we will process the next message -> send at t_open.
        predicted=False: open point already passed (e.g. message gap) -> send now, late.
        now: time this sample is processed (same clock as stamp). The next message is processed
        about period + (now - stamp) after this stamp, so that is the prediction horizon.
        """
        if self.last is not None and stamp > self.last[0]:
            dt = stamp - self.last[0]
            self.period += 0.05 * (dt - self.period)
            if vel is None:                 # driver without velocities: finite difference
                vel = (pos - self.last[1]) / dt
        self.last = (stamp, pos)
        if self.done or vel is None:
            return None
        if not self.armed:
            # Same protection as before: never fire if the swing starts past the trigger.
            self.armed = self.direction * (pos - self.arm_threshold) < 0.0
            return None
        speed = self.direction * vel                                  # > 0: moving towards release
        if self.plan is not None:
            return self._update_planned(stamp, pos, speed, now)
        to_open = self.direction * (self.release - pos) - max(speed, 0.0) * self.latency
        if to_open <= 0.0:
            self.done = True
            return stamp, False
        if speed <= 1e-6:
            return None
        t_open = stamp + to_open / speed
        horizon = self.period + (max(0.0, now - stamp) if now is not None else 0.0)
        if t_open <= stamp + horizon:
            self.done = True
            return t_open, True
        return None


    def _update_planned(self, stamp, pos, speed, now):
        plan = self.plan
        tau = plan.time_at(pos)
        planned_speed = self.direction * plan.velocity(tau)
        # speed scaling: 1.0 = full speed. The controller never runs faster than planned -> clamp to 1; near
        # the windup (planned speed ~0) the ratio means nothing -> assume full speed (the open point is far away)
        sc = min(max(speed / planned_speed, 0.01), 1.0) if planned_speed > 1e-3 else 1.0
        self.scaling = sc
        tau_open = plan.T - sc * self.latency          # planned time at which 'open' must go out
        if tau >= tau_open:
            self.done = True
            return stamp, False
        if speed <= 1e-6:
            return None
        t_open = stamp + (tau_open - tau) / sc
        horizon = self.period + (max(0.0, now - stamp) if now is not None else 0.0)
        if t_open <= stamp + horizon:
            self.done = True
            return t_open, True
        return None


def crossing_time(trace, target, direction):
    """Interpolated time when the recorded (stamp, position) trace first passes target."""
    for (t0, p0), (t1, p1) in zip(trace, trace[1:]):
        if direction * (p0 - target) < 0.0 <= direction * (p1 - target):
            return t0 + (t1 - t0) * (target - p0) / (p1 - p0)
    return None


def big_turns(start, target, limit=math.pi):
    """Joints that would turn more than `limit` (default 180 deg) between two poses.

    Usually a pose recorded one full turn (2*pi) off, e.g. wrist_2 4.71 vs -1.57.
    """
    return [(j, b - a) for a, b, j in zip(start, target, JOINTS) if abs(b - a) > limit]


# ---------------------------------------------------------------- sim or real robot?
SIM_PLUGINS = ('mock_components/', 'gz_ros2_control/', 'ign_ros2_control/', 'fake_components/')


def hardware_kind(description):
    """Classify a URDF by its ros2_control <hardware><plugin>: ('sim' | 'real' | 'unknown', plugins).
    The UR mock uses mock_components/GenericSystem, the real arm ur_robot_driver/URPositionHardwareInterface.
    Anything that is not clearly a simulator counts as real (fail-safe)."""
    plugins = re.findall(r'<hardware>\s*<plugin>\s*([^<\s]+)', description or '')
    if not plugins:
        return 'unknown', plugins
    return ('sim' if all(pl.startswith(SIM_PLUGINS) for pl in plugins) else 'real'), plugins


def detect_robot(node, topic='/robot_description', timeout=5.0):
    """Read the arm's robot_description (latched topic) -> hardware_kind(). Read-only."""
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    ok, msg = wait_for_message(String, node, topic, qos_profile=qos, time_to_wait=timeout)
    return hardware_kind(msg.data if ok else None)


def robot_refusal(kind, plugins, allowed, program='throw_node'):
    """Error text if `program` must not move this robot, else None."""
    if kind == 'sim' or allowed:
        return None
    what = (f'REAL ROBOT ({", ".join(plugins)})' if kind == 'real'
            else 'robot type UNKNOWN (no robot_description received; treated as real)')
    return (f'{what} but arm.allow_real_robot is false -> {program} refuses to move it. Only with the lab '
            f"supervisor's OK: add -p arm.allow_real_robot:=true")


class ThrowConfig(Node):
    """Parameters + all checks that need no robot. Shared by throw_node and check_throw.

    Never creates action clients, so on its own it can't move anything.
    """

    def __init__(self, name='throw_node', **node_kwargs):
        super().__init__(name, **node_kwargs)      # node_kwargs: e.g. context= (tests)
        self.log = self.get_logger()
        self.notes = []          # warnings from the checks (also printed by check_throw)
        self.load_parameters()
        self.check_config()

    # ---------------------------------------------------------------- parameters
    def param(self, name, default):
        """Declare and read one parameter. default = a value, or a Parameter.Type when the YAML
        must provide it (safety-relevant values like poses have no silent default)."""
        try:
            self.declare_parameter(name, default)
            return self.get_parameter(name).value
        except ParameterUninitializedException:
            raise Abort(f"parameter '{name}' missing: run with --ros-args --params-file <throw_*.yaml>")
        except InvalidParameterTypeException as e:
            raise Abort(f"parameter '{name}' has the wrong type (write 3.0, not 3): {e}")

    def optional_param(self, name, ptype):
        """Declare and read a parameter that may be missing: None if the YAML does not set it."""
        try:
            self.declare_parameter(name, ptype)
            return self.get_parameter(name).value
        except ParameterUninitializedException:
            return None
        except InvalidParameterTypeException as e:
            raise Abort(f"parameter '{name}' has the wrong type: {e}")

    def transfer_legs(self, route):
        """Rest-to-rest legs of a transfer: [(label, start pose, target name, duration)].
        route 'to_windup' starts at pick, 'to_pick' at follow (the swing's end)."""
        p, t = self.poses, self.timing
        if route == 'to_windup':
            legs = ([('flip', t['to_flip']), ('windup', t['flip_to_windup'])] if self.flip
                    else [('windup', t['to_windup'])])
            start = 'pick'
        else:
            legs = ([('flip', t['follow_to_flip']), ('pick', t['flip_to_pick'])] if self.flip
                    else [('pick', t['to_pick'])])
            start = 'follow'
        out = []
        for name, duration in legs:
            out.append((f'{start} -> {name}', p[start], name, duration))
            start = name
        return out

    def load_parameters(self):
        need_float, need_list = Parameter.Type.DOUBLE, Parameter.Type.DOUBLE_ARRAY
        self.cycles = self.param('cycles', 1)
        self.arm_action = self.param(
            'arm.action', '/scaled_joint_trajectory_controller/follow_joint_trajectory')
        self.joint_states_topic = self.param('arm.joint_states_topic', '/joint_states')
        self.max_vel = self.param('arm.max_joint_velocity', need_float)
        # Our own conservative swing limit (NOT a UR spec; the designer uses the same 5.0): speed_scale k raises
        # the swing's accelerations by k^2. Raise it only on purpose (lab supervisor):
        # -p arm.max_joint_acceleration:=8.0
        self.max_acc = self.param('arm.max_joint_acceleration', 5.0)
        # Safety interlock: without it, throw_node only moves a SIMULATED arm (see detect_robot)
        self.allow_real = self.param('arm.allow_real_robot', False)
        self.description_topic = self.param('arm.description_topic', '/robot_description')
        self.gripper_action = self.param('gripper.action', Parameter.Type.STRING)
        self.gripper_joint = self.param('gripper.joint', 'robotiq_hande_left_finger_joint')
        self.gripper_open = self.param('gripper.open_position', 0.025)
        self.gripper_closed = self.param('gripper.closed_position', 0.0)
        self.latency = self.param('gripper.latency', 0.0)
        self.gripper_timeout = self.param('gripper.timeout', 5.0)
        self.trigger_mode = self.param('release.trigger', 'joint_states')
        self.speed_scale = self.param('swing.speed_scale', 1.0)
        self.trials_file = self.param('log.trials_file', DEFAULT_TRIALS)   # '' = no log
        self.poses = {n: list(self.param(f'poses.{n}', need_list)) for n in POSE_NAMES}
        if self.optional_param('poses.candle', need_list) is not None:
            raise Abort('poses.candle was renamed to poses.flip (and timing.*candle* to *flip*): the vertical '
                        'candle breaks the ceiling limit. Use a current config (tools/design_throw.py)')
        flip = self.optional_param('poses.flip', need_list)
        self.flip = flip is not None
        if self.flip:
            self.poses['flip'] = list(flip)
        names = [n for n in TIMINGS if not (self.flip and n == 'to_windup')]
        names += FLIP_TIMINGS if self.flip else []
        self.timing = {n: self.param(f'timing.{n}', need_float) for n in names}
        # Cell limits (no defaults: they describe the real cell, see config/throw_lab.yaml)
        self.max_height = self.param('safety.max_height', need_float)
        self.pan_range = list(self.param('safety.pan_range', need_list))
        self.ball_radius = self.param('safety.ball_radius', 0.025)
        # Release velocity per joint (rad/s). Joints not in SWING_JOINTS are always 0.
        self.release_vel = list(ZERO)
        for joint in SWING_JOINTS:
            default = 0.0 if joint == 'wrist_1_joint' else need_float   # wrist_1 is optional
            self.release_vel[JOINTS.index(joint)] = self.param(
                f'swing.release_velocity.{joint}', default)
        # TUNING KNOB swing.speed_scale = k: the SAME swing path (same windup / release / follow poses, same spline
        # shapes), k times faster: velocities x k, times / k. Accelerations grow with k^2 (checked below).
        self.design_swing = {'release_vel': list(self.release_vel), 'swing': self.timing['swing'],
                             'follow': self.timing['follow']}
        if self.speed_scale > 0.0:
            k = self.speed_scale
            self.release_vel = [v * k for v in self.release_vel]
            self.timing['swing'] /= k
            self.timing['follow'] /= k

    # ---------------------------------------------------------------- checks before moving
    def check_move_speed(self, start, target, duration, what):
        """A rest-to-rest move (cubic, zero velocity at both ends) peaks at 1.5 * distance / time."""
        peak, joint = max((1.5 * abs(b - a) / duration, j) for a, b, j in zip(start, target, JOINTS))
        if peak > self.max_vel:
            turn = max(abs(b - a) for a, b, j in zip(start, target, JOINTS) if j == joint)
            hint = (f'it turns {math.degrees(turn):.0f} deg: CHECK THE POSE FIRST (one turn off?), '
                    f'do not just make the timing longer' if turn > math.pi
                    else 'make that timing longer')
            raise Abort(f'{what}: {joint} would reach {peak:.2f} rad/s > arm.max_joint_velocity '
                        f'{self.max_vel} -> {hint}')
        return peak

    def path_problems(self, samples, what):
        """Highest point of arm + Hand-E + ball along the sampled motion (+ sampling resolution) must stay below
        safety.max_height; shoulder_pan inside safety.pan_range at both ends (it changes monotonically in
        between). Returns (extremes, [problems])."""
        e = self.geometry.extremes(samples)
        problems = []
        if e['high'] > self.max_height:
            problems.append(f"{what}: highest point {e['high']:.3f} m ({LABEL[e['high_part']]}, "
                            f"{e['high_at']:.0%} of the move) > safety.max_height {self.max_height} m "
                            f"(ceiling minus margin): change the poses, not the timing")
        for q, end in ((samples[0], 'start'), (samples[-1], 'end')):
            problem = pan_problem(q, self.pan_range, f'{what} ({end})')
            if problem:
                problems.append(problem + ' -> move the arm / fix the pose (safety.pan_range = cell layout)')
        return e, problems

    def check_path(self, samples, what):
        e, problems = self.path_problems(samples, what)
        if problems:
            raise Abort('\n  '.join(problems))
        return e

    def swing_samples(self):
        w, r, f = (self.poses[n] for n in ('windup', 'release', 'follow'))
        return (hermite_samples(w, ZERO, r, self.release_vel, self.timing['swing']),
                hermite_samples(r, self.release_vel, f, ZERO, self.timing['follow']))

    def check_config(self):
        errors, notes = [], []
        if self.max_height <= 0.0:
            errors.append(f'safety.max_height must be > 0 (is {self.max_height})')
        if len(self.pan_range) != 2 or self.pan_range[0] >= self.pan_range[1]:
            errors.append(f'safety.pan_range must be [min, max] with min < max (is {self.pan_range})')
        for name, q in self.poses.items():
            if len(q) != len(JOINTS):
                errors.append(f'poses.{name} needs {len(JOINTS)} values, has {len(q)}')
        for name, t in self.timing.items():
            if t < 0.0 or (t == 0.0 and name != 'pick_wait'):
                errors.append(f'timing.{name} must be > 0 (is {t})')
        if self.latency < 0.0:
            errors.append(f'gripper.latency must be >= 0 (is {self.latency})')
        lo, hi = SPEED_SCALE_RANGE
        if not lo <= self.speed_scale <= hi:
            errors.append(f'swing.speed_scale must be in [{lo}, {hi}] (is {self.speed_scale}; 1.0 = as designed)')
        if self.max_acc <= 0.0:
            errors.append(f'arm.max_joint_acceleration must be > 0 (is {self.max_acc})')
        if self.trigger_mode not in TRIGGERS:
            errors.append(f"release.trigger must be one of {TRIGGERS} (is '{self.trigger_mode}')")
        if errors:
            raise Abort('bad config:\n  ' + '\n  '.join(errors))

        w, r, f = self.poses['windup'], self.poses['release'], self.poses['follow']
        t_swing, t_follow = self.timing['swing'], self.timing['follow']
        for i, joint in enumerate(JOINTS):
            if joint not in SWING_JOINTS and not (abs(w[i] - r[i]) < 1e-6 and abs(r[i] - f[i]) < 1e-6):
                errors.append(f'{joint} must stay fixed during the swing, but windup/release/follow '
                              f'= {w[i]}/{r[i]}/{f[i]}')

        # Simulate both swing segments exactly like the controller's spline will.
        self.swing_peak = self.swing_peak_acc = 0.0
        for joint in SWING_JOINTS:
            i, v = JOINTS.index(joint), self.release_vel[JOINTS.index(joint)]
            segments = (('windup->release', w[i], 0.0, r[i], v, t_swing),
                        ('release->follow', r[i], v, f[i], 0.0, t_follow))
            for seg, p0, v0, p1, v1, dur in segments:
                lo, hi, vmax = cubic(p0, v0, p1, v1, dur)
                acc = cubic_peak_acceleration(p0, v0, p1, v1, dur)
                self.swing_peak = max(self.swing_peak, vmax)
                self.swing_peak_acc = max(self.swing_peak_acc, acc)
                if acc > self.max_acc:
                    k = self.speed_scale
                    errors.append(f'{joint} {seg}: acceleration {acc:.2f} rad/s^2 > arm.max_joint_acceleration '
                                  f'{self.max_acc}' + (f' (swing.speed_scale {k} multiplies it by {k * k:.2f}: at '
                                                       f'most {k * math.sqrt(self.max_acc / acc):.3f} fits)'
                                                       if k != 1.0 else ''))
                if lo < min(p0, p1) - 1e-3 or hi > max(p0, p1) + 1e-3:
                    errors.append(
                        f'{joint} {seg}: release velocity {v:+.2f} rad/s makes the arm overshoot '
                        f'(planned {p0:+.2f} -> {p1:+.2f}, spline reaches {lo:+.2f}..{hi:+.2f}). '
                        f'Velocity must point in the direction of motion and |v| * time must be '
                        f'<= 3 * distance ({3 * abs(p1 - p0) / dur:.2f} rad/s here).')
                if vmax > self.max_vel:
                    errors.append(f'{joint} {seg}: peak speed {vmax:.2f} rad/s > '
                                  f'arm.max_joint_velocity {self.max_vel}')
                if seg == 'windup->release' and vmax > abs(v) + 0.01:
                    notes.append(f'{joint}: speed peaks at {vmax:.2f} rad/s BEFORE the release '
                                 f'({abs(v):.2f} rad/s), the arm slows down into the release. '
                                 f'For max speed at release use >= '
                                 f'{1.5 * abs(r[i] - w[i]) / t_swing:.2f} rad/s.')

        # Release trigger on the position of one swing joint (shoulder_lift unless it stands still)
        self.trigger_joint = trigger_joint(w, r)
        i = JOINTS.index(self.trigger_joint)
        travel = r[i] - w[i]
        if abs(travel) < MIN_TRIGGER_TRAVEL:
            errors.append(f'no swing joint travels >= {MIN_TRIGGER_TRAVEL} rad windup -> release: nothing can '
                          f'trigger the release')
        self.direction = 1.0 if travel > 0 else -1.0
        # Open point at 100 % speed = where the PLANNED spline is `latency` s before the release (not
        # release - v * latency: the arm is usually still accelerating, that would open late).
        self.trigger_plan = SwingPlan(w[i], r[i], self.release_vel[i], t_swing)
        self.trigger = self.trigger_plan.position(t_swing - self.latency)
        if self.latency >= t_swing:
            errors.append(f'gripper.latency {self.latency} s too large: must be shorter than timing.swing '
                          f'({t_swing} s), the open point would lie before the windup pose')

        if errors:
            raise Abort('bad config:\n  ' + '\n  '.join(errors))
        legs = self.transfer_legs('to_windup') + self.transfer_legs('to_pick')
        for what, a, name, _ in legs:
            for joint, d in big_turns(a, self.poses[name]):
                notes.append(f'{what}: {joint} turns {math.degrees(d):+.0f} deg (> 180). '
                             f'Pose recorded one turn (360 deg) off?')
        self.notes = notes
        for note in notes:
            self.log.warn(note)

        # Rest-to-rest moves whose start pose we already know (each leg stops: flip too)
        for what, a, name, duration in legs:
            self.check_move_speed(a, self.poses[name], duration, what)
        # Ceiling + pan range along every move of the cycle (interpolated, every point of the housings)
        self.geometry = ArmGeometry(self.ball_radius)
        swing, follow = self.swing_samples()
        moves = (self.transfer_legs('to_windup')
                 + [('windup -> release (swing)', None, None, None), ('release -> follow', None, None, None)]
                 + self.transfer_legs('to_pick'))
        self.move_heights, problems = [], []
        for what, a, name, _ in moves:
            samples = (swing if what.startswith('windup') else follow if what.startswith('release')
                       else line_samples(a, self.poses[name]))
            e, p = self.path_problems(samples, what)
            self.move_heights.append((what, e))
            problems += p
        if problems:
            table = '\n  '.join(f"{what:26s} highest {e['high']:.3f} m ({LABEL[e['high_part']]})"
                                 for what, e in self.move_heights)
            raise Abort('cell limits broken:\n  ' + '\n  '.join(problems)
                        + f'\nHighest point per move (limit {self.max_height} m):\n  ' + table)
        top = max(self.move_heights, key=lambda m: m[1]['high'])
        scale = '' if self.speed_scale == 1.0 else f' (swing.speed_scale {self.speed_scale})'
        self.log.info(
            f'Config OK: {self.cycles} cycle(s), swing {t_swing:.3f} s + follow {t_follow:.3f} s{scale}, '
            f'peak swing speed {self.swing_peak:.2f} rad/s (limit {self.max_vel}), '
            f'acceleration {self.swing_peak_acc:.2f} rad/s^2 (limit {self.max_acc}), '
            f'release trigger ({self.trigger_mode}) {self.trigger_joint} = {self.trigger:+.4f} rad '
            f'(release pose {r[i]:+.4f}, latency {self.latency} s); highest point {top[1]["high"]:.3f} m '
            f'({LABEL[top[1]["high_part"]]}, {top[0]}) <= safety.max_height {self.max_height} m')


class ThrowNode(ThrowConfig):
    def __init__(self):
        super().__init__('throw_node')

        # Sim or real? Checked BEFORE any action client exists, so a refusal can't send anything.
        kind, plugins = detect_robot(self, self.description_topic)
        self.robot_kind = kind
        self.log.info(f'Robot: {kind.upper()} ({", ".join(plugins) or "no " + self.description_topic})')
        refusal = robot_refusal(kind, plugins, self.allow_real)
        if refusal:
            raise Abort(refusal)
        if kind != 'sim':
            self.log.warn('REAL ROBOT, allowed by arm.allow_real_robot=true: low pendant speed, hand on the e-stop')

        # Main executor (this thread): actions + feedback. wait() spins it in 0.1 s steps (Ctrl+C).
        self.exe = SingleThreadedExecutor()
        self.exe.add_node(self)
        self.arm_send_future = None   # set while an arm goal may be running (needed to cancel it)

        # Release executor (background thread): /joint_states (~500 Hz) + the one-shot release timer
        # on a small helper node. Its own executor spins all the time, so these callbacks run while
        # the main thread waits for the swing. (rclpy's MultiThreadedExecutor starved them to ~10 Hz.)
        self.release_state = None     # dict while a swing is running
        self.latest_q = None          # latest arm positions (JOINTS order) from /joint_states
        self.release_lock = threading.Lock()
        self.rel_node = Node('throw_node_release')
        self.rel_node.create_subscription(JointState, self.joint_states_topic, self.on_joint_states, 50)
        self.rel_exe = SingleThreadedExecutor()
        self.rel_exe.add_node(self.rel_node)
        self.rel_thread = threading.Thread(target=self.rel_exe.spin, daemon=True)
        self.rel_thread.start()

        self.arm = ActionClient(self, FollowJointTrajectory, self.arm_action)
        self.gripper = ActionClient(self, ParallelGripperCommand, self.gripper_action)
        try:
            for client, name in ((self.arm, self.arm_action), (self.gripper, self.gripper_action)):
                self.log.info(f'Waiting for action server {name} ...')
                if not client.wait_for_server(timeout_sec=10.0):
                    raise Abort(f'action server {name} not found (check `ros2 action list` and the YAML)')
        except BaseException:
            self.stop_release_thread()   # main() gets no node object to clean up -> do it here
            raise

    def stop_release_thread(self):
        """Stop the release executor and wait for its thread (must happen before rclpy shuts down)."""
        self.rel_exe.shutdown(timeout_sec=1.0)
        self.rel_thread.join(timeout=2.0)
        self.rel_node.destroy_node()

    # ---------------------------------------------------------------- ROS helpers
    def wait(self, future, timeout=None, what=''):
        """Spin until the future is done (in 0.1 s steps so Ctrl+C gets through).
        With a timeout: raise Abort if it isn't done in time."""
        end = None if timeout is None else time.monotonic() + timeout
        while not future.done():
            if end is not None and time.monotonic() > end:
                raise Abort(f'{what}: no answer within {timeout} s')
            self.exe.spin_until_future_complete(future, timeout_sec=0.1)
        return future.result()

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def current_arm_positions(self, timeout=5.0):
        """Fresh arm joint positions from /joint_states, in JOINTS order."""
        self.latest_q = None                    # wait for a message that arrives after this call
        end = time.monotonic() + timeout
        while self.latest_q is None and time.monotonic() < end:
            time.sleep(0.01)                    # filled by the release thread
        if self.latest_q is None:
            raise Abort(f'no arm joint positions on {self.joint_states_topic} within {timeout} s')
        return self.latest_q

    def on_joint_states(self, msg):
        """~500 Hz. Keeps latest_q; during a swing records the trigger joint and runs the predictor."""
        pos = dict(zip(msg.name, msg.position))
        if not all(j in pos for j in JOINTS):   # skip messages without the arm (e.g. gripper)
            return
        self.latest_q = [pos[j] for j in JOINTS]
        st = self.release_state
        if st is None:
            return
        k = msg.name.index(self.trigger_joint)
        stamp, p = stamp_sec(msg.header.stamp), msg.position[k]
        vel = msg.velocity[k] if len(msg.velocity) > k else None
        st['trace'].append((stamp, p, vel))
        if st['mode'] != 'joint_states':
            return
        decision = st['predictor'].update(stamp, p, vel, now=self.now())
        if decision is None:
            return
        t_open, predicted = decision
        st.update(t_predicted=t_open, predicted=predicted, sample=(stamp, p, vel))
        delay = t_open - self.now()
        if delay <= 0.0:
            self.send_release(st, 'now (no prediction)' if not predicted else 'now (predicted time passed)')
        else:
            st['timer'] = self.rel_node.create_timer(delay, self.on_release_timer)

    def on_release_timer(self):
        st = self.release_state
        if st is None or st.get('timer') is None:
            return
        st['timer'].cancel()                    # one-shot
        self.send_release(st, 'timer')

    def send_release(self, st, source):
        """Send 'open' (exactly once) and log where the arm is."""
        with self.release_lock:
            if st['open_future'] is not None:
                return
            st['open_future'] = self.send_gripper(self.gripper_open)
            st['t_send'] = self.now()
        st['source'] = source
        stamp, p, vel = st['trace'][-1] if st['trace'] else (st['t_send'], float('nan'), None)
        p_now = p + (vel or 0.0) * (st['t_send'] - stamp)   # extrapolate the last sample to send time
        msg = (f'RELEASE ({st["mode"]}, {source}): open sent at t={st["t_send"] - st["t0"]:.4f} s '
               f'after swing start, ROS time {st["t_send"]:.4f}')
        if 't_predicted' in st:
            msg += (f'\n         predicted open time t={st["t_predicted"] - st["t0"]:.4f} s '
                    f'(send - predicted = {(st["t_send"] - st["t_predicted"]) * 1000:+.2f} ms), '
                    f'from sample {self.trigger_joint}={st["sample"][1]:+.4f} rad at {st["sample"][2] or 0:+.3f} rad/s')
            if st['predictor'].scaling is not None:
                msg += f', speed scaling {st["predictor"].scaling:.2f}'
        msg += (f'\n         {self.trigger_joint} at send: {p_now:+.4f} rad (last sample {p:+.4f}, '
                f'{(st["t_send"] - stamp) * 1000:.1f} ms old)')
        self.log.info(msg)

    def run_arm(self, points, what, feedback_callback=None):
        """Send one trajectory and wait for it. Raises Abort on rejection or any error."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = points
        self.arm_send_future = self.arm.send_goal_async(goal, feedback_callback=feedback_callback)
        handle = self.wait(self.arm_send_future, RESPONSE_TIMEOUT, f'{what} (arm goal response)')
        if not handle.accepted:
            self.arm_send_future = None
            raise Abort(f'{what}: arm goal REJECTED')
        response = self.wait(handle.get_result_async())
        self.arm_send_future = None
        res = response.result
        if response.status != GoalStatus.STATUS_SUCCEEDED or res.error_code != 0:
            raise Abort(f'{what}: arm failed, status {STATUS.get(response.status, response.status)}, '
                        f'error_code {res.error_code} ({res.error_string or "no message"})')

    def move_arm(self, name, duration):
        """Normal move to poses[name]: one point with zero velocity -> smooth start and stop."""
        target = self.poses[name]
        start = self.current_arm_positions()
        peak = self.check_move_speed(start, target, duration, f'move to {name}')
        self.check_path(line_samples(start, target), f'move to {name}')
        self.log.info(f'Arm -> {name} ({duration:.1f} s, peak {peak:.2f} rad/s)')
        self.run_arm([point(target, ZERO, duration)], f'move to {name}')

    def move_route(self, route):
        """Transfer to windup or back to pick, through the flip pose if poses.flip is set: ONE trajectory whose
        points all have zero velocity -> the arm stops briefly at the flip pose (each leg rest-to-rest)."""
        prev, t, points, parts = self.current_arm_positions(), 0.0, [], []
        for _, _, name, duration in self.transfer_legs(route):
            target = self.poses[name]
            peak = self.check_move_speed(prev, target, duration, f'move to {name}')
            self.check_path(line_samples(prev, target), f'move to {name}')
            t += duration
            points.append(point(target, ZERO, t))
            parts.append(f'{name} ({duration:.1f} s, peak {peak:.2f} rad/s)')
            prev = target
        self.log.info('Arm -> ' + ' -> '.join(parts))
        self.run_arm(points, 'move to ' + self.transfer_legs(route)[-1][2])

    def stop_arm(self):
        """Cancel a running arm goal (Ctrl+C / crash). The controller then holds the current position."""
        future = self.arm_send_future
        if future is None:
            return
        self.exe.spin_until_future_complete(future, timeout_sec=1.0)
        if not future.done() or not future.result().accepted:
            return
        self.log.warn('Cancelling arm goal: arm stops and holds its position')
        cancel = future.result().cancel_goal_async()
        self.exe.spin_until_future_complete(cancel, timeout_sec=2.0)
        self.arm_send_future = None

    def gripper_goal(self, position):
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [self.gripper_joint]
        goal.command.position = [position]
        return goal

    def send_gripper(self, position):
        return self.gripper.send_goal_async(self.gripper_goal(position))

    def gripper_result(self, send_future, what):
        """Wait for a gripper goal: accepted, then a result within gripper.timeout."""
        handle = self.wait(send_future, RESPONSE_TIMEOUT, f'{what} (gripper goal response)')
        if not handle.accepted:
            raise Abort(f'{what}: gripper goal REJECTED')
        # An inactive gripper controller ACCEPTS goals but never answers -> timeout, not hang.
        try:
            response = self.wait(handle.get_result_async(), self.gripper_timeout, what)
        except Abort:
            handle.cancel_goal_async()
            raise Abort(f'{what}: no gripper result within gripper.timeout = {self.gripper_timeout} s '
                        f'(controller inactive / gripper not responding?)')
        return response.status, response.result

    def open_gripper(self, what):
        status, res = self.gripper_result(self.send_gripper(self.gripper_open), what)
        if status != GoalStatus.STATUS_SUCCEEDED or not res.reached_goal:
            raise Abort(f'{what}: gripper did not open (status {STATUS.get(status, status)}, '
                        f'stalled={res.stalled}, position={res.state.position[0]*1000:.1f} mm)')

    def close_gripper(self):
        status, res = self.gripper_result(self.send_gripper(self.gripper_closed), 'close gripper')
        # With allow_stalling: false the controller reports a grasp (fingers blocked by the ball)
        # as ABORTED + stalled=True. That is the GOOD case here, so don't treat it as an error.
        if status not in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED):
            raise Abort(f'close gripper: status {STATUS.get(status, status)}')
        mm = res.state.position[0] * 1000 if res.state.position else float('nan')
        if res.stalled:
            self.log.info(f'Grasp OK: fingers stalled at {mm:.1f} mm -> ball in gripper')
        else:
            self.log.warn(f'NO BALL? fingers closed without stalling (reached_goal={res.reached_goal}, '
                          f'position {mm:.1f} mm). Expected in sim: the fake gripper has no ball.')

    # ---------------------------------------------------------------- the throw
    def swing(self):
        """windup -> release (with velocity) -> follow, one trajectory. Open mid-swing."""
        w, r, f = self.poses['windup'], self.poses['release'], self.poses['follow']
        t_hold = self.timing['windup_hold']
        t_release = t_hold + self.timing['swing']
        t_end = t_release + self.timing['follow']
        points = [point(w, ZERO, t_hold),                    # start at rest at windup
                  point(r, self.release_vel, t_release),     # pass release at the given speed
                  point(f, ZERO, t_end)]                     # stop at follow-through
        i = JOINTS.index(self.trigger_joint)
        st = {'mode': self.trigger_mode, 'open_future': None, 'trace': [], 'feedbacks': 0,
              'armed': False, 'timer': None,
              'predictor': ReleasePredictor(r[i], self.trigger, self.direction, self.latency,
                                            plan=self.trigger_plan)}

        def on_feedback(msg):                   # only used with release.trigger: feedback
            st['feedbacks'] += 1
            if st['mode'] != 'feedback':
                return
            fb = msg.feedback
            pos = fb.actual.positions[fb.joint_names.index(self.trigger_joint)]
            past = self.direction * (pos - self.trigger) >= 0.0   # works for both swing directions
            if not st['armed']:
                st['armed'] = not past          # only arm after seeing the windup side
                return
            if past:
                self.send_release(st, f'feedback at {pos:+.4f} rad')

        self.log.info(f'Swing: hold {t_hold:.2f} s, to release at {t_release:.2f} s, '
                      f'stop at {t_end:.2f} s, trigger: {self.trigger_mode}')
        st['t0'] = self.now()
        self.release_state = st                 # from now on on_joint_states records + predicts
        try:
            self.run_arm(points, 'swing', on_feedback)
        finally:
            self.release_state = None
            if st['timer'] is not None:
                st['timer'].cancel()
                self.rel_node.destroy_timer(st['timer'])
        self.report_release(st, r[i])
        self.last_swing = st

        if st['open_future'] is None:
            raise Abort(f'swing finished but {self.trigger_joint} never reached the open point '
                        f'(armed={st["armed"] or st["predictor"].armed}): gripper NOT opened, '
                        f'ball may still be in the gripper')
        status, res = self.gripper_result(st['open_future'], 'release')
        if status != GoalStatus.STATUS_SUCCEEDED or not res.reached_goal:
            raise Abort(f'release: gripper did not open fully (status {STATUS.get(status, status)})')

    def report_release(self, st, release):
        """Same measurement for both triggers: when did the arm REALLY pass the release pose
        (interpolated from /joint_states), and how far off was the 'open' command?"""
        trace = st['trace']
        duration = self.now() - st['t0']
        rate = (len(trace) - 1) / (trace[-1][0] - trace[0][0]) if len(trace) > 1 else 0.0
        self.log.info(f'Swing done in {duration:.2f} s: /joint_states {rate:.0f} Hz, '
                      f'feedback {st["feedbacks"] / duration:.0f} Hz')
        t_cross = crossing_time([(t, p) for t, p, _ in trace], release, self.direction)
        if t_cross is None or 't_send' not in st:
            return
        k = min(range(len(trace)), key=lambda j: abs(trace[j][0] - t_cross))
        speed = abs(trace[k][2]) if trace[k][2] is not None else 0.0
        error = st['t_send'] - (t_cross - self.latency)   # > 0: opened too late
        st['result'] = {'error': error, 'speed': speed}
        self.log.info(f'RELEASE ERROR ({st["mode"]}): {error * 1000:+.2f} ms = '
                      f'{error * speed * 1000:+.1f} mrad at {speed:.2f} rad/s '
                      f'(arm passed release pose at t={t_cross - st["t0"]:.4f} s)')
        self.last_release_error = error

    def cycle(self, n):
        self.log.info(f'--- cycle {n}/{self.cycles} ---')
        self.open_gripper('open at pick')
        if self.timing['pick_wait'] > 0:
            self.log.info(f'Gripper open, waiting {self.timing["pick_wait"]:.1f} s for the ball')
            time.sleep(self.timing['pick_wait'])
        self.close_gripper()
        self.move_route('to_windup')
        self.swing()
        self.log_trial(n, self.last_swing)
        self.move_route('to_pick')

    def log_trial(self, n, st):
        """One CSV row per finished swing (log.trials_file). Never stops the throw: a failure is only logged."""
        if not self.trials_file:
            return
        i = JOINTS.index(self.trigger_joint)
        res = st.get('result', {})
        planned = abs(self.release_vel[i])
        slider = st['predictor'].scaling if st['predictor'].scaling is not None else (
            res['speed'] / planned if res and planned > 0 else '')
        row = {'time': datetime.datetime.now().isoformat(timespec='seconds'), 'robot': self.robot_kind,
               'config': os.path.basename(params_file_from_argv(sys.argv)), 'cycle': n,
               'speed_scale': self.speed_scale, 'latency': self.latency, 'trigger': self.trigger_mode,
               'slider': f'{slider:.3f}' if slider != '' else '',
               'release_error_ms': f"{res['error'] * 1000:.2f}" if res else '',
               'arm_speed_at_release': f"{res['speed']:.4f}" if res else '',
               'planned_speed_at_release': f'{planned:.4f}',
               'swing_time': f"{self.timing['swing']:.6g}", 'follow_time': f"{self.timing['follow']:.6g}",
               'windup': fmt_values(self.poses['windup']), 'release': fmt_values(self.poses['release']),
               'follow': fmt_values(self.poses['follow']), 'release_velocity': fmt_values(self.release_vel)}
        try:
            path = append_trial(self.trials_file, row)
            self.log.info(f'Trial logged: {path} (add where the ball landed: '
                          f'python3 tools/tune_throw.py land <metres> --trials {path})')
        except (OSError, ValueError) as e:
            self.log.warn(f'trial log NOT written ({e}); the throw itself is not affected')

    def run(self):
        self.move_arm('pick', self.timing['to_pick'])
        for n in range(1, self.cycles + 1):
            self.cycle(n)
        self.log.info(f'All {self.cycles} cycle(s) done')


def main():
    # We handle Ctrl+C ourselves: rclpy's default handler shuts ROS down immediately, and then we
    # could no longer cancel the arm goal (the controller would finish the trajectory).
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    log = rclpy.logging.get_logger('throw_node')
    node, code = None, 0
    try:
        node = ThrowNode()
        node.run()
    except Abort as e:
        log.error(f'ABORTED: {e}')
        code = 1
    except KeyboardInterrupt:
        log.warn('Ctrl+C')
        code = 130
    finally:
        if node is not None:
            node.stop_arm()   # no-op unless an arm goal is still running
            node.stop_release_thread()   # before rclpy shuts down, else C++ terminate (exit 250)
            node.destroy_node()
        rclpy.try_shutdown()
    return code

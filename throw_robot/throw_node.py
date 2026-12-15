"""throw_node: pick a ball, swing the arm, open the gripper mid-swing.

Everything configurable comes from ROS parameters (see config/throw_sim.yaml, config/throw_lab.yaml):
    ros2 run throw_robot throw_node --ros-args --params-file <path to throw_sim.yaml>

Cycle:  open -> wait -> close (grasp check) -> windup -> swing (release on feedback) -> back to pick
Any rejected goal / failed action raises Abort: the node stops and leaves the robot where it is.
"""
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.exceptions import InvalidParameterTypeException, ParameterUninitializedException
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, ParallelGripperCommand
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
SWING_JOINTS = ['shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint']  # only these may move in the swing
TRIGGER_JOINT = 'shoulder_lift_joint'   # its feedback position decides when the gripper opens
POSE_NAMES = ['pick', 'windup', 'release', 'follow']
TIMINGS = ['to_pick', 'pick_wait', 'to_windup', 'windup_hold', 'swing', 'follow']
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


class ThrowNode(Node):
    def __init__(self):
        super().__init__('throw_node')
        self.log = self.get_logger()
        self.load_parameters()
        self.check_config()

        # Own executor: wait() spins it in short steps, so Ctrl+C is noticed within 0.1 s.
        self.exe = SingleThreadedExecutor()
        self.exe.add_node(self)
        self.arm_send_future = None   # set while an arm goal may be running (needed to cancel it)

        self.arm = ActionClient(self, FollowJointTrajectory, self.arm_action)
        self.gripper = ActionClient(self, ParallelGripperCommand, self.gripper_action)
        for client, name in ((self.arm, self.arm_action), (self.gripper, self.gripper_action)):
            self.log.info(f'Waiting for action server {name} ...')
            if not client.wait_for_server(timeout_sec=10.0):
                raise Abort(f'action server {name} not found (check `ros2 action list` and the YAML)')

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

    def load_parameters(self):
        need_float, need_list = Parameter.Type.DOUBLE, Parameter.Type.DOUBLE_ARRAY
        self.cycles = self.param('cycles', 1)
        self.arm_action = self.param(
            'arm.action', '/scaled_joint_trajectory_controller/follow_joint_trajectory')
        self.joint_states_topic = self.param('arm.joint_states_topic', '/joint_states')
        self.max_vel = self.param('arm.max_joint_velocity', need_float)
        self.gripper_action = self.param('gripper.action', Parameter.Type.STRING)
        self.gripper_joint = self.param('gripper.joint', 'robotiq_hande_left_finger_joint')
        self.gripper_open = self.param('gripper.open_position', 0.025)
        self.gripper_closed = self.param('gripper.closed_position', 0.0)
        self.latency = self.param('gripper.latency', 0.0)
        self.gripper_timeout = self.param('gripper.timeout', 5.0)
        self.poses = {n: list(self.param(f'poses.{n}', need_list)) for n in POSE_NAMES}
        self.timing = {n: self.param(f'timing.{n}', need_float) for n in TIMINGS}
        # Release velocity per joint (rad/s). Joints not in SWING_JOINTS are always 0.
        self.release_vel = list(ZERO)
        for joint in SWING_JOINTS:
            default = 0.0 if joint == 'wrist_1_joint' else need_float   # wrist_1 is optional
            self.release_vel[JOINTS.index(joint)] = self.param(
                f'swing.release_velocity.{joint}', default)

    # ---------------------------------------------------------------- checks before moving
    def check_move_speed(self, start, target, duration, what):
        """A rest-to-rest move (cubic, zero velocity at both ends) peaks at 1.5 * distance / time."""
        peak, joint = max((1.5 * abs(b - a) / duration, j) for a, b, j in zip(start, target, JOINTS))
        if peak > self.max_vel:
            raise Abort(f'{what}: {joint} would reach {peak:.2f} rad/s > arm.max_joint_velocity '
                        f'{self.max_vel} -> make that timing longer')
        return peak

    def check_config(self):
        errors, notes = [], []
        for name, q in self.poses.items():
            if len(q) != len(JOINTS):
                errors.append(f'poses.{name} needs {len(JOINTS)} values, has {len(q)}')
        for name, t in self.timing.items():
            if t < 0.0 or (t == 0.0 and name != 'pick_wait'):
                errors.append(f'timing.{name} must be > 0 (is {t})')
        if self.latency < 0.0:
            errors.append(f'gripper.latency must be >= 0 (is {self.latency})')
        if errors:
            raise Abort('bad config:\n  ' + '\n  '.join(errors))

        w, r, f = self.poses['windup'], self.poses['release'], self.poses['follow']
        t_swing, t_follow = self.timing['swing'], self.timing['follow']
        for i, joint in enumerate(JOINTS):
            if joint not in SWING_JOINTS and not (abs(w[i] - r[i]) < 1e-6 and abs(r[i] - f[i]) < 1e-6):
                errors.append(f'{joint} must stay fixed during the swing, but windup/release/follow '
                              f'= {w[i]}/{r[i]}/{f[i]}')

        # Simulate both swing segments exactly like the controller's spline will.
        self.swing_peak = 0.0
        for joint in SWING_JOINTS:
            i, v = JOINTS.index(joint), self.release_vel[JOINTS.index(joint)]
            segments = (('windup->release', w[i], 0.0, r[i], v, t_swing),
                        ('release->follow', r[i], v, f[i], 0.0, t_follow))
            for seg, p0, v0, p1, v1, dur in segments:
                lo, hi, vmax = cubic(p0, v0, p1, v1, dur)
                self.swing_peak = max(self.swing_peak, vmax)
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

        # Release trigger on the shoulder_lift feedback position
        i = JOINTS.index(TRIGGER_JOINT)
        travel = r[i] - w[i]
        if abs(travel) < 0.05:
            errors.append(f'{TRIGGER_JOINT} must move during the swing (it triggers the release)')
        self.direction = 1.0 if travel > 0 else -1.0
        self.trigger = r[i] - self.release_vel[i] * self.latency
        if abs(self.release_vel[i] * self.latency) >= abs(travel):
            errors.append(f'gripper.latency {self.latency} s too large: trigger {self.trigger:+.3f} rad '
                          f'would lie before the windup pose')

        if errors:
            raise Abort('bad config:\n  ' + '\n  '.join(errors))
        for note in notes:
            self.log.warn(note)

        # Rest-to-rest moves whose start pose we already know
        self.check_move_speed(self.poses['pick'], w, self.timing['to_windup'], 'pick -> windup')
        self.check_move_speed(f, self.poses['pick'], self.timing['to_pick'], 'follow -> pick')
        self.log.info(
            f'Config OK: {self.cycles} cycle(s), swing {t_swing:.2f} s + follow {t_follow:.2f} s, '
            f'peak swing speed {self.swing_peak:.2f} rad/s (limit {self.max_vel}), '
            f'release trigger {TRIGGER_JOINT} = {self.trigger:+.4f} rad '
            f'(release pose {r[i]:+.4f}, latency {self.latency} s)')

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

    def current_arm_positions(self, timeout=5.0):
        """Latest arm joint positions from /joint_states, in JOINTS order."""
        got = {}

        def callback(msg):
            pos = dict(zip(msg.name, msg.position))
            if all(j in pos for j in JOINTS):   # skip messages that don't contain the arm (e.g. gripper)
                got['q'] = [pos[j] for j in JOINTS]

        sub = self.create_subscription(JointState, self.joint_states_topic, callback, 10)
        end = time.monotonic() + timeout
        while 'q' not in got and time.monotonic() < end:
            self.exe.spin_once(timeout_sec=0.1)
        self.destroy_subscription(sub)
        if 'q' not in got:
            raise Abort(f'no arm joint positions on {self.joint_states_topic} within {timeout} s')
        return got['q']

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
        self.log.info(f'Arm -> {name} ({duration:.1f} s, peak {peak:.2f} rad/s)')
        self.run_arm([point(target, ZERO, duration)], f'move to {name}')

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
        """windup -> release (with velocity) -> follow, one trajectory. Open on feedback."""
        w, r, f = self.poses['windup'], self.poses['release'], self.poses['follow']
        t_hold = self.timing['windup_hold']
        t_release = t_hold + self.timing['swing']
        t_end = t_release + self.timing['follow']
        points = [point(w, ZERO, t_hold),                    # start at rest at windup
                  point(r, self.release_vel, t_release),     # pass release at the given speed
                  point(f, ZERO, t_end)]                     # stop at follow-through
        i = JOINTS.index(TRIGGER_JOINT)
        v = self.release_vel[i]
        state = {'armed': False, 'open_future': None, 'feedbacks': 0}

        def on_feedback(msg):
            fb = msg.feedback
            state['feedbacks'] += 1
            k = fb.joint_names.index(TRIGGER_JOINT)
            pos = fb.actual.positions[k]
            past = self.direction * (pos - self.trigger) >= 0.0   # works for both swing directions
            if not state['armed']:
                # Only arm once we've seen the joint on the windup side of the trigger,
                # so a wrong start pose can never cause an instant release.
                state['armed'] = not past
                return
            if past and state['open_future'] is None:
                state['open_future'] = self.send_gripper(self.gripper_open)
                elapsed = time.monotonic() - state['t0']
                now = self.get_clock().now().nanoseconds * 1e-9
                late = abs(pos - self.trigger)
                late_ms = f', ~{late / abs(v) * 1000:.0f} ms after crossing' if v else ''
                self.log.info(
                    f'RELEASE: open sent at t={elapsed:.3f} s after swing start (release pose planned at '
                    f'{t_release:.3f} s), ROS time {now:.3f}\n'
                    f'         {TRIGGER_JOINT}: actual {pos:+.4f} rad, '
                    f'desired {fb.desired.positions[k]:+.4f}, '
                    f'trigger {self.trigger:+.4f} -> {late * 1000:.1f} mrad past{late_ms}')

        self.log.info(f'Swing: hold {t_hold:.2f} s, to release at {t_release:.2f} s, '
                      f'stop at {t_end:.2f} s')
        state['t0'] = time.monotonic()
        self.run_arm(points, 'swing', on_feedback)
        duration = time.monotonic() - state['t0']
        self.log.info(f'Swing done in {duration:.2f} s, {state["feedbacks"]} feedback msgs '
                      f'(~{state["feedbacks"] / duration:.0f} Hz)')

        if state['open_future'] is None:
            raise Abort(f'swing finished but {TRIGGER_JOINT} never passed the trigger '
                        f'{self.trigger:+.4f} rad (armed={state["armed"]}): gripper NOT opened, '
                        f'ball may still be in the gripper')
        status, res = self.gripper_result(state['open_future'], 'release')
        if status != GoalStatus.STATUS_SUCCEEDED or not res.reached_goal:
            raise Abort(f'release: gripper did not open fully (status {STATUS.get(status, status)})')

    def cycle(self, n):
        self.log.info(f'--- cycle {n}/{self.cycles} ---')
        self.open_gripper('open at pick')
        if self.timing['pick_wait'] > 0:
            self.log.info(f'Gripper open, waiting {self.timing["pick_wait"]:.1f} s for the ball')
            time.sleep(self.timing['pick_wait'])
        self.close_gripper()
        self.move_arm('windup', self.timing['to_windup'])
        self.swing()
        self.move_arm('pick', self.timing['to_pick'])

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
            node.destroy_node()
        rclpy.try_shutdown()
    return code

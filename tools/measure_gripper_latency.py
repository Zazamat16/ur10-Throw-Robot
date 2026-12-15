#!/usr/bin/env python3
"""Measure the gripper delay: command sent -> finger position starts to change.

Sends close/open N times through the gripper action and, for each command, finds the first
gripper joint_states message whose position moved more than --threshold from where it was.
Delay = that message's header stamp - time the goal was sent (same ROS clock, so Python
delays in this script don't count). Prints every trial, then mean / std / min / max.

Mock (sim.launch.py running):
    python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20
Real gripper (lab NUC, check the names with `ros2 action list` / `ros2 topic list` first):
    python3 tools/measure_gripper_latency.py -n 20 \\
        --action /gripper_action_controller/gripper_cmd --joint-states /joint_states
The arm does not move. Keep fingers and objects out of the gripper while it runs.

What this measures on real hardware: until the motion shows up in ROS (driver polling at
frequency_hz + controller update_rate). The mechanical delay of the fingers themselves is not
included; measuring that needs e.g. a slow-motion video.
"""
import argparse
import random
import statistics
import time

import rclpy
from control_msgs.action import ParallelGripperCommand
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState


class LatencyProbe:
    def __init__(self, node, args):
        self.node, self.args = node, args
        self.client = ActionClient(node, ParallelGripperCommand, args.action)
        self.samples = []            # (stamp, position) of the gripper joint
        node.create_subscription(JointState, args.joint_states, self.on_joint_states, 100)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def on_joint_states(self, msg):
        if self.args.joint in msg.name:
            pos = msg.position[msg.name.index(self.args.joint)]
            self.samples.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, pos))

    def spin_until(self, condition, timeout):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)
        return condition()

    def command(self, position):
        """Send one goal and return (delay until motion starts or None, final position)."""
        if not self.spin_until(lambda: self.samples, 5.0):
            raise SystemExit(f'no messages with {self.args.joint} on {self.args.joint_states}')
        start_pos = self.samples[-1][1]
        if abs(position - start_pos) < 2 * self.args.threshold:
            return None, start_pos   # already there: nothing would move
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [self.args.joint]
        goal.command.position = [position]
        first_new = len(self.samples)
        # Random wait WITHOUT spinning, right before sending. spin_once() returns right after a
        # joint_states message, so without this every command would be sent at the same point of
        # the gripper's control cycle and the spread (0..1 cycle) would be hidden.
        time.sleep(random.uniform(0.0, self.args.jitter))
        t_send = self.now()
        send_future = self.client.send_goal_async(goal)

        def moved():
            return any(stamp > t_send and abs(pos - start_pos) > self.args.threshold
                       for stamp, pos in self.samples[first_new:])

        self.spin_until(send_future.done, 5.0)
        handle = send_future.result() if send_future.done() else None
        if handle is None or not handle.accepted:
            raise SystemExit('gripper goal rejected / no answer: is the controller active?')
        self.spin_until(moved, self.args.timeout)
        delay = next((stamp - t_send for stamp, pos in self.samples[first_new:]
                      if stamp > t_send and abs(pos - start_pos) > self.args.threshold), None)
        result_future = handle.get_result_async()
        self.spin_until(result_future.done, self.args.timeout)   # let it finish (or stall) first
        self.spin_until(lambda: False, self.args.pause)            # settle, keep receiving states
        return delay, self.samples[-1][1]


def report(name, delays):
    if not delays:
        print(f'{name}: no successful trials')
        return
    ms = [d * 1000 for d in delays]
    spread = statistics.stdev(ms) if len(ms) > 1 else 0.0
    print(f'{name:5s}: n={len(ms):2d}  mean {statistics.mean(ms):6.1f} ms  std {spread:5.1f} ms  '
          f'min {min(ms):6.1f}  max {max(ms):6.1f}  (median {statistics.median(ms):.1f})')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('-n', '--trials', type=int, default=10, help='open/close pairs (default 10)')
    parser.add_argument('--action', default='/gripper/gripper_action_controller/gripper_cmd')
    parser.add_argument('--joint-states', default='/gripper/joint_states')
    parser.add_argument('--joint', default='robotiq_hande_left_finger_joint')
    parser.add_argument('--open', type=float, default=0.025, help='open position (m)')
    parser.add_argument('--closed', type=float, default=0.0, help='closed position (m)')
    parser.add_argument('--threshold', type=float, default=0.0005,
                        help='position change that counts as "started moving" (m, default 0.5 mm)')
    parser.add_argument('--pause', type=float, default=0.5, help='wait after each move (s)')
    parser.add_argument('--jitter', type=float, default=0.1,
                        help='random wait 0..jitter s before each command, >= one control cycle (default 0.1)')
    parser.add_argument('--timeout', type=float, default=5.0, help='max wait per move (s)')
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node('measure_gripper_latency')
    probe = LatencyProbe(node, args)
    try:
        if not probe.client.wait_for_server(timeout_sec=10.0):
            raise SystemExit(f'action server {args.action} not found')
        probe.spin_until(lambda: len(probe.samples) > 20, 3.0)
        stamps = [s for s, _ in probe.samples]
        if len(stamps) > 1:
            print(f'{args.joint_states}: {(len(stamps) - 1) / (stamps[-1] - stamps[0]):.0f} Hz')
        probe.command(args.open)              # start open (untimed), so every close/open moves
        delays = {'open': [], 'close': []}
        for trial in range(1, args.trials + 1):
            for name, target in (('close', args.closed), ('open', args.open)):
                delay, final = probe.command(target)
                text = f'{delay * 1000:6.1f} ms' if delay is not None else '   no motion'
                print(f'trial {trial:2d} {name:5s}: {text}  (final position {final * 1000:5.1f} mm)')
                if delay is not None:
                    delays[name].append(delay)
        print('--- command sent -> gripper position starts changing')
        report('open', delays['open'])
        report('close', delays['close'])
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

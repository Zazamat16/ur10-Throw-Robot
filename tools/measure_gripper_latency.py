#!/usr/bin/env python3
"""Measure the gripper delay: command sent -> finger position starts to change.

Sends close/open N times (default 20 pairs) through the gripper action and, for each command, finds the
first gripper joint_states message whose position moved more than --threshold from where it was.
Delay = that message's header stamp - time the goal was sent (same ROS clock, so Python
delays in this script don't count). Prints every trial, then per command: mean / std / min / max /
median, the uniform-equivalent half width sqrt(3) * std (what tools/design_throw.py calls the jitter,
sensitivity.jitter_ms) and a text histogram. Saves every trial to a CSV:
    <out-dir>/gripper_latency_<setup>_<rate>Hz_<YYYY-MM-DD_HHMM>.csv
setup = mock / real, read from the gripper's robot_description (hardware plugin), so mock and real
measurements never get mixed up; rate = the measured gripper joint_states rate (= controller update rate),
or --rate-hz.

Mock (sim.launch.py running) or real gripper (lab.launch.py / gripper.launch.py running; the default names
are the /gripper/... ones both use):
    python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py -n 20
Compare runs (no ROS graph needed), e.g. 10 / 25 / 50 Hz in the lab:
    python3 ~/ros2_ws/src/throw_robot/tools/measure_gripper_latency.py --compare ~/gripper_latency/*.csv
The arm does not move. Keep fingers and objects out of the gripper while it runs.

What this measures on real hardware: until the motion shows up in ROS (driver polling at
frequency_hz + controller update_rate). The mechanical delay of the fingers themselves is not
included; measuring that needs e.g. a slow-motion video.
"""
import argparse
import csv
import datetime
import math
import os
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


# ---------------------------------------------------------------- statistics / files (plain Python, tested)
def stats(ms):
    """Summary of delays in ms. half_width = sqrt(3) * std: half width of the uniform distribution with this std
    (a delay spread evenly over one control cycle of length c has std c / sqrt(12) -> half width c / 2)."""
    if not ms:
        return None
    std = statistics.stdev(ms) if len(ms) > 1 else 0.0
    return {'n': len(ms), 'mean': statistics.mean(ms), 'std': std, 'min': min(ms), 'max': max(ms),
            'median': statistics.median(ms), 'half_width': math.sqrt(3) * std}


def histogram(ms, width=10.0, bar=40):
    """Text histogram lines, bins of `width` ms (widened so there are at most 15 bins)."""
    if not ms:
        return []
    while (max(ms) - min(ms)) / width > 15:
        width *= 2
    lo = math.floor(min(ms) / width) * width
    counts = {}
    for x in ms:
        b = lo + math.floor((x - lo) / width) * width
        counts[b] = counts.get(b, 0) + 1
    top = max(counts.values())
    lines, b = [], lo
    while b <= max(ms):
        c = counts.get(b, 0)
        lines.append(f'  {b:6.0f}-{b + width:<6.0f} ms | {"#" * round(c / top * bar):<{bar}} {c}')
        b += width
    return lines


def report(name, ms):
    st = stats(ms)
    if st is None:
        print(f'{name}: no successful trials')
        return
    print(f"{name:5s}: n={st['n']:2d}  mean {st['mean']:6.1f} ms  std {st['std']:5.1f} ms  min {st['min']:6.1f}  "
          f"max {st['max']:6.1f}  median {st['median']:6.1f}  "
          f"-> jitter half width sqrt(3)*std {st['half_width']:5.1f} ms")
    for line in histogram(ms):
        print(line)


CSV_FIELDS = ['date', 'setup', 'rate_hz', 'trial', 'command', 'delay_ms', 'final_position_mm']


def csv_name(setup, rate_hz, when):
    return f"gripper_latency_{setup}_{rate_hz:g}Hz_{when.strftime('%Y-%m-%d_%H%M')}.csv"


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    """-> (label, {'open': [ms...], 'close': [ms...]}); trials without motion (empty delay) are skipped."""
    delays, label = {'open': [], 'close': []}, os.path.basename(path)
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            label = f"{row['setup']} {float(row['rate_hz']):g} Hz {row['date'][:16]}"
            if row['delay_ms'] and row['command'] in delays:
                delays[row['command']].append(float(row['delay_ms']))
    return label, delays


def compare(paths):
    runs = [read_csv(p) for p in paths]
    for command in ('open', 'close'):
        print(f'\n{command}: command sent -> gripper position starts changing (ms)')
        print(f"  {'run':34s} {'n':>3s} {'mean':>7s} {'std':>6s} {'min':>7s} {'max':>7s} {'median':>7s} "
              f"{'sqrt3*std':>9s}")
        for label, delays in runs:
            st = stats(delays[command])
            if st is None:
                print(f'  {label:34s}   - no data')
                continue
            print(f"  {label:34s} {st['n']:3d} {st['mean']:7.1f} {st['std']:6.1f} {st['min']:7.1f} "
                  f"{st['max']:7.1f} {st['median']:7.1f} {st['half_width']:9.1f}")
    print('\ngripper.latency = the OPEN mean; tools/design_throw.py sensitivity.jitter_ms ~ sqrt3*std of open.')


def detect_setup(node, topic):
    """'mock' / 'real' / 'unknown' from the gripper's robot_description (ros2_control hardware plugin)."""
    try:
        from throw_robot.throw_node import detect_robot
    except ImportError:
        return 'unknown'
    kind, _ = detect_robot(node, topic, timeout=3.0)
    return {'sim': 'mock', 'real': 'real'}.get(kind, 'unknown')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('-n', '--trials', type=int, default=20, help='open/close pairs (default 20)')
    parser.add_argument('--description', default='/gripper/robot_description',
                        help='gripper robot_description topic, tells mock from real (default /gripper/...)')
    parser.add_argument('--rate-hz', type=float,
                        help='gripper rate for the file name (default: measured joint_states rate, rounded)')
    parser.add_argument('--out-dir', default='~/gripper_latency', help='CSV folder (default ~/gripper_latency)')
    parser.add_argument('--no-csv', action='store_true', help='do not save a CSV')
    parser.add_argument('--compare', nargs='+', metavar='CSV', help='only compare saved runs (no ROS needed)')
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
    if args.compare:
        compare(args.compare)
        return

    rclpy.init()
    node = rclpy.create_node('measure_gripper_latency')
    probe = LatencyProbe(node, args)
    rows, setup, rate, delays = [], 'unknown', 0, {'open': [], 'close': []}
    try:
        if not probe.client.wait_for_server(timeout_sec=10.0):
            raise SystemExit(f'action server {args.action} not found')
        setup = detect_setup(node, args.description)
        probe.spin_until(lambda: len(probe.samples) > 20, 3.0)
        stamps = [s for s, _ in probe.samples]
        measured = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
        rate = args.rate_hz if args.rate_hz is not None else round(measured)
        print(f'gripper: {setup.upper()} ({args.description}), {args.joint_states}: {measured:.1f} Hz'
              f' -> file label {rate:g} Hz')
        when = datetime.datetime.now()
        rows = []
        probe.command(args.open)              # start open (untimed), so every close/open moves
        for trial in range(1, args.trials + 1):
            for name, target in (('close', args.closed), ('open', args.open)):
                delay, final = probe.command(target)
                text = f'{delay * 1000:6.1f} ms' if delay is not None else '   no motion'
                print(f'trial {trial:2d} {name:5s}: {text}  (final position {final * 1000:5.1f} mm)')
                if delay is not None:
                    delays[name].append(delay * 1000)
                rows.append({'date': when.isoformat(timespec='seconds'), 'setup': setup, 'rate_hz': rate,
                             'trial': trial, 'command': name,
                             'delay_ms': f'{delay * 1000:.2f}' if delay is not None else '',
                             'final_position_mm': f'{final * 1000:.2f}'})
    except KeyboardInterrupt:
        print('\ninterrupted: reporting the trials done so far')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not rows:
        return
    print(f'--- {setup} gripper, {rate:g} Hz: command sent -> gripper position starts changing')
    report('open', delays['open'])
    report('close', delays['close'])
    if not args.no_csv:
        folder = os.path.expanduser(args.out_dir)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, csv_name(setup, rate, when))
        write_csv(path, rows)
        print(f'saved {path}')
    return


if __name__ == '__main__':
    main()

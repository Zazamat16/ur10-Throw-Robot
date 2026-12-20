"""check_throw: validate a throw config WITHOUT moving anything. Run it before throw_node.

    ros2 run throw_robot check_throw --ros-args --params-file <path to throw_lab.yaml>

Uses throw_node's own parameter loading and checks (ThrowConfig), so both always agree.
Offline checks: poses, speeds, spline overshoot, fixed joints, release trigger, big joint turns.
Live checks (only if the driver is running, all read-only): current arm position -> pick,
action servers present, their controllers active (= Play pressed on the pendant).
It never creates an action client, so it cannot send a goal to the arm or the gripper.
Exit code 0 = READY, 1 = NOT READY.
"""
import math
import time

import rclpy
from controller_manager_msgs.srv import ListControllers
from rclpy.action import get_action_names_and_types
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import JointState
from throw_robot.arm_geometry import LABEL, line_samples
from throw_robot.throw_node import Abort, big_turns, detect_robot, JOINTS, robot_refusal, ThrowConfig


def controller_of(action):
    """'/gripper/gripper_action_controller/gripper_cmd' -> ('/gripper/controller_manager', 'gripper_action_controller')."""
    parts = action.strip('/').split('/')
    namespace = '/'.join(parts[:-2])
    return ('/' + namespace + '/controller_manager').replace('//', '/'), parts[-2]


def controller_states(node, manager, timeout=3.0):
    """{name: state} from <manager>/list_controllers (read-only service), or None."""
    client = node.create_client(ListControllers, manager + '/list_controllers')
    try:
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        future = client.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done():
            return None
        return {c.name: c.state for c in future.result().controller}
    finally:
        node.destroy_client(client)


def deg(rad):
    return f'{math.degrees(rad):+7.1f} deg'


def main():
    rclpy.init()
    problems, warnings = [], []
    print('=== check_throw: nothing will move ===')
    try:
        node = ThrowConfig('throw_node')   # same name as throw_node, so the same YAML section applies
    except Abort as e:
        print(f'\nNOT READY - config error:\n{e}')
        rclpy.try_shutdown()
        return 1
    warnings += node.notes

    # ---- summary of what throw_node would do
    p, t = node.poses, node.timing
    print('\nPoses [pan, lift, elbow, wrist_1, wrist_2, wrist_3] (rad):')
    for name in ('pick', 'flip', 'windup', 'release', 'follow'):
        if name in p:
            print(f'  {name:8s} [' + ', '.join(f'{x:+.4f}' for x in p[name]) + ']')
    print('\nMoves (joint changes; only joints that move)'
          + (': transfers stop at the flip pose' if node.flip else '') + ':')
    moves = ([(what, a, p[name], dur) for what, a, name, dur in node.transfer_legs('to_windup')]
             + [('windup -> release (swing)', p['windup'], p['release'], t['swing']),
                ('release -> follow', p['release'], p['follow'], t['follow'])]
             + [(what, a, p[name], dur) for what, a, name, dur in node.transfer_legs('to_pick')])
    for what, a, b, dur in moves:
        changes = ', '.join(f'{j.replace("_joint", "")} {deg(y - x)}'
                            for x, y, j in zip(a, b, JOINTS) if abs(y - x) > 1e-6)
        print(f'  {what:26s} {dur:4.1f} s: {changes or "no motion"}')
    print(f'\nCell limits: every point of arm + Hand-E + ball (r {node.ball_radius} m) below safety.max_height '
          f'{node.max_height} m along each move (interpolated); shoulder_pan in [{node.pan_range[0]:.4f}, '
          f'{node.pan_range[1]:.4f}] rad:')
    for what, e in node.move_heights:
        print(f"  {what:26s} highest {e['high']:.3f} m ({LABEL[e['high_part']]:13s} {e['high_at']:4.0%})   "
              f"lowest forearm..ball {e['low']:+.3f} m ({LABEL[e['low_part']]})")
    print(f'\nSwing peak speed {node.swing_peak:.2f} rad/s (limit arm.max_joint_velocity {node.max_vel}), '
          f'acceleration {node.swing_peak_acc:.2f} rad/s^2 (limit arm.max_joint_acceleration {node.max_acc}), '
          f'release trigger: {node.trigger_mode}, gripper.latency {node.latency} s, cycles {node.cycles}')
    d = node.design_swing
    print(f'Tuning knobs: swing.speed_scale {node.speed_scale} (swing {d["swing"]:.4g} -> '
          f'{node.timing["swing"]:.4g} s, '
          f'follow {d["follow"]:.4g} -> {node.timing["follow"]:.4g} s, same path), gripper.latency {node.latency} s; '
          f'trial log: {node.trials_file or "off"}')

    # ---- live, read-only checks
    print('\nLive checks (read-only):')
    kind, plugins = detect_robot(node, node.description_topic)
    banner = {'sim': 'SIMULATION', 'real': 'REAL ROBOT', 'unknown': 'UNKNOWN (treated as real)'}[kind]
    print(f'  ######## TARGET: {banner} ({", ".join(plugins) or "no " + node.description_topic}) ########')
    refusal = robot_refusal(kind, plugins, node.allow_real)
    if refusal:
        problems.append(refusal)
    elif kind != 'sim':
        warnings.append('REAL ROBOT and arm.allow_real_robot=true: throw_node WILL move the real arm. '
                        'Low pendant speed, hand on the e-stop.')
    pos = {}
    for _ in range(5):   # skip messages without the arm (e.g. a gripper on the same topic)
        ok, msg = wait_for_message(JointState, node, node.joint_states_topic, time_to_wait=3.0)
        if not ok:
            break
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in JOINTS):
            break
    if all(j in pos for j in JOINTS):
        current = [pos[j] for j in JOINTS]
        print('  current  [' + ', '.join(f'{x:+.4f}' for x in current) + ']')
        try:
            peak = node.check_move_speed(current, p['pick'], t['to_pick'], 'first move: current -> pick')
            e = node.check_path(line_samples(current, p['pick']), 'first move: current -> pick')
            print(f'  first move current -> pick: {t["to_pick"]:.1f} s, peak {peak:.2f} rad/s, highest point '
                  f"{e['high']:.3f} m ({LABEL[e['high_part']]})  OK")
        except Abort as e:
            problems.append(str(e))
        for joint, d in big_turns(current, p['pick']):
            warnings.append(f'first move current -> pick: {joint} turns {math.degrees(d):+.0f} deg (> 180). '
                            f'Pose recorded one turn (360 deg) off?')
    else:
        print(f'  no arm positions on {node.joint_states_topic} (driver not running?) -> skipped')

    # Discovery (learning which other nodes/actions exist) takes a while in a fresh process, longer with several
    # controller managers -> keep looking for up to 10 s (throw_node's wait_for_server also waits 10 s).
    wanted = {node.arm_action, node.gripper_action}
    deadline = time.monotonic() + 10.0
    while True:
        rclpy.spin_once(node, timeout_sec=0.2)
        actions = {name for name, _ in get_action_names_and_types(node)}
        if wanted <= actions or time.monotonic() > deadline:
            break
    for label, action in (('arm', node.arm_action), ('gripper', node.gripper_action)):
        if action not in actions:
            problems.append(f'{label} action {action} not found (driver not running / wrong name in YAML?)')
            continue
        manager, controller = controller_of(action)
        states = controller_states(node, manager)
        state = states.get(controller, 'not loaded') if states is not None else 'unknown (no list_controllers)'
        print(f'  {label:7s} action {action}: found, controller {controller}: {state}')
        if state != 'active':
            problems.append(f'{label} controller {controller} is {state}'
                            + (' -> press Play on the pendant (External Control)' if label == 'arm' else ''))

    # ---- verdict
    for w in warnings:
        print(f'\nWARNING: {w}')
    if problems:
        print('\nNOT READY:\n  - ' + '\n  - '.join(problems))
    else:
        print('\nREADY: config valid and robot side looks good. Check the warnings (if any), '
              'then run throw_node with the SAME params file.')
    node.destroy_node()
    rclpy.try_shutdown()
    return 1 if problems else 0

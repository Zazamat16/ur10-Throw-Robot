#!/usr/bin/env python3
"""Offline throw designer for the UR10e + Robotiq Hand-E. Plain Python (numpy, PyYAML; matplotlib only for the
plot), no ROS needed to run it.

Given a target (horizontal distance from the robot base axis + height) and a release angle it computes
  1. where the ball leaves the gripper            (forward kinematics, release pose given or searched)
  2. the release speed that hits the target        (projectile motion, no air drag)
  3. the joint velocities giving that tool velocity (planar Jacobian of shoulder_lift / elbow / wrist_1)
  4. windup / follow poses and swing / follow times that satisfy throw_node's spline rule and the limits
  5. how far the ball misses when the gripper opens early/late or the speed slider is below 100 %
and prints a ready-to-paste block for config/throw_lab.yaml plus a plot of the arm and the ball path.

Usage (from ~/ros2_ws/src/throw_robot; inputs default to config/design_throw.yaml):
  python3 tools/design_throw.py                                   # search the release pose
  python3 tools/design_throw.py --distance 1.8 --angle 35         # override inputs
  python3 tools/design_throw.py --release-pose 4.45 -1.6 0.8 -2.39 4.71 3.0892   # fixed release pose
  python3 tools/design_throw.py --out-yaml /tmp/throw_designed.yaml   # complete throw_node params file
  python3 tools/design_throw.py --evaluate config/throw_lab.yaml      # where does an EXISTING config throw?
Afterwards, ALWAYS: check_throw with the new params, run it in the simulation, then the real robot at low speed.

Model limits (state them in the report):
  * no air drag, no ball spin; the ball leaves exactly at the tool point with the tool velocity at the moment
    the gripper opens (the fingers' opening time is treated as part of gripper.latency);
  * the robot follows the planned trajectory exactly AND at 100 % speed: the scaled_joint_trajectory_controller
    slows the whole trajectory down with the pendant slider, so every velocity is multiplied by the slider value;
  * nominal UR10e DH parameters unless tool.kinematics_file gives this robot's calibration;
  * the only obstacles it knows are the base plane (min_height), a wall behind the robot (max_behind) and the
    upper arm (min_self_distance): NOT the real cell. The simulation and a slow real run stay mandatory.
"""
import argparse
import copy
import math
import os
import sys

import numpy as np
import yaml

G = 9.81                     # m/s^2
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
PLANAR = [1, 2, 3]           # shoulder_lift, elbow, wrist_1: the only joints throw_node may move in the swing
LIFT = 1                     # throw_node triggers the release on the shoulder_lift position (TRIGGER_JOINT)
POSITION_LIMITS = [(-2 * math.pi, 2 * math.pi)] * 6
POSITION_LIMITS[2] = (-math.pi, math.pi)          # UR10e elbow: +-180 deg (ur_description joint_limits.yaml)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(os.path.dirname(HERE), 'config', 'design_throw.yaml')


# ---------------------------------------------------------------------------------------------------------------
# 1. Forward kinematics
# ---------------------------------------------------------------------------------------------------------------
# Denavit-Hartenberg parameters (standard convention) published by Universal Robots for the UR10e.
# Each joint i contributes the homogeneous transform
#     T_{i-1,i}(q_i) = Rot_z(q_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(alpha_i)
# and the flange (ROS frame tool0) is  T_06 = T_01 T_12 T_23 T_34 T_45 T_56.
# Joint i rotates about the z axis of frame i-1 (through its origin).
# Base frame: z up, origin on the base mounting plate on the base axis. It is the robot's "base" frame = ROS
# base_link_inertia (ROS base_link is the same frame turned 180 deg about z).
# Check: all joints 0 -> tool0 at (-1.18425, -0.2907, 0.06085) m = (a2 + a3, -(d4 + d6), d1 - d5).
UR10E_DH = {
    'd':     [0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655],
    'a':     [0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0],
    'alpha': [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
}
# The ball point (TCP) lies tcp_offset along the tool0 z axis. Hand-E: 0.011 coupling + 0.099 body + 0.0465
# fingers = 0.157 m to the fingertips; the ball centre is a little closer (depends on the ball).


def rot_x(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_y(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rot_z(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def trans(x, y, z):
    t = np.eye(4)
    t[:3, 3] = (x, y, z)
    return t


def rpy(roll, pitch, yaw):
    """URDF convention: fixed-axis roll about x, then pitch about y, then yaw about z = Rz * Ry * Rx."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def dh(theta, d, a, alpha):
    return rot_z(theta) @ trans(0, 0, d) @ trans(a, 0, 0) @ rot_x(alpha)


# A calibration file (ur_calibration output, same format as ur_description/config/ur10e/default_kinematics.yaml)
# gives each joint's origin as x y z roll pitch yaw relative to the previous link, URDF style:
#     T = prod_i [ Trans(x_i, y_i, z_i) * RPY(roll_i, pitch_i, yaw_i) * Rot_z(q_i) ] * T_wrist3->tool0
# with the fixed wrist_3 -> flange -> tool0 rotations of ur_description/urdf/ur_macro.xacro.
# For the default file this equals the DH model to 1e-9 m (test_design_throw.py checks it).
KINEMATICS_LINKS = ['shoulder', 'upper_arm', 'forearm', 'wrist_1', 'wrist_2', 'wrist_3']
WRIST3_TO_TOOL0 = rpy(0.0, -math.pi / 2, -math.pi / 2) @ rpy(math.pi / 2, 0.0, math.pi / 2)


class Arm:
    def __init__(self, tcp_offset=0.157, kinematics_file=None):
        self.tcp_offset = tcp_offset
        self.origins = None                       # None = DH model
        self.source = 'nominal UR10e DH parameters'
        if kinematics_file:
            path = os.path.expanduser(kinematics_file)
            with open(path) as f:
                k = yaml.safe_load(f)['kinematics']
            self.origins = [trans(k[n]['x'], k[n]['y'], k[n]['z']) @ rpy(k[n]['roll'], k[n]['pitch'], k[n]['yaw'])
                            for n in KINEMATICS_LINKS]
            self.source = f'calibration file {path}'

    def frames(self, q):
        """Return (axis_frames, tool0). axis_frames[i] = pose whose z axis is joint i's rotation axis and whose
        origin lies on that axis (0 = shoulder_pan ... 5 = wrist_3)."""
        axis_frames, t = [], np.eye(4)
        if self.origins is None:
            for i in range(6):
                axis_frames.append(t)
                t = t @ dh(q[i], UR10E_DH['d'][i], UR10E_DH['a'][i], UR10E_DH['alpha'][i])
            return axis_frames, t
        for i, origin in enumerate(self.origins):
            t = t @ origin
            axis_frames.append(t)
            t = t @ rot_z(q[i])
        return axis_frames, t @ WRIST3_TO_TOOL0

    def tcp(self, q):
        _, tool0 = self.frames(q)
        return (tool0 @ np.array([0.0, 0.0, self.tcp_offset, 1.0]))[:3]

    def points(self, q):
        """Named 3D points of the arm (for drawing and clearance checks)."""
        axis_frames, tool0 = self.frames(q)
        pts = {'base': np.zeros(3)}
        # DH frame 1 = shoulder, 2 = elbow, 3..5 = wrists. A calibration-file chain puts some of these points
        # elsewhere on the SAME joint axis: wrist_1 0.174 m (= d4) along it, i.e. the same spot in the throwing
        # plane; wrist_2 / wrist_3 axes are not parallel to the plane, so those two marker points shift by up
        # to ~0.12 m between the models. tool0 and the ball point are exact in both.
        for name, i in (('shoulder', 1), ('elbow', 2), ('wrist_1', 3), ('wrist_2', 4), ('wrist_3', 5)):
            pts[name] = axis_frames[i][:3, 3]
        pts['tool0'] = tool0[:3, 3]
        pts['tcp'] = (tool0 @ np.array([0.0, 0.0, self.tcp_offset, 1.0]))[:3]
        return pts


# ---------------------------------------------------------------------------------------------------------------
# 2. The throwing plane
# ---------------------------------------------------------------------------------------------------------------
# shoulder_lift, elbow and wrist_1 have PARALLEL, horizontal axes (direction a). A rotation about such an axis
# moves every point perpendicular to a, and gravity is perpendicular to a as well. So with shoulder_pan, wrist_2
# and wrist_3 fixed, the whole swing AND the ball's flight stay in one vertical plane. In that plane we use
#     s = p . u   horizontal, u = unit vector perpendicular to a, pointing "forward" (the side the pick is on)
#     z = p . e_z height above the base plane
# The plane is shifted sideways from the base axis by  e = p_tcp . a  (constant during the swing; about 0.3 m
# for the UR10e because of the shoulder/wrist offsets d4, d6 and the tool). A target at horizontal distance D
# from the base axis therefore lies at  s_target = sqrt(D^2 - e^2)  in the plane, and shoulder_pan has to turn
# the plane through the target (the script prints the target's base-frame position to mark it on the floor).
class Plane:
    def __init__(self, arm, q_ref):
        axis_frames, _ = arm.frames(q_ref)
        a = axis_frames[LIFT][:3, 2]
        if abs(a[2]) > 1e-6:
            raise ValueError('shoulder_lift axis is not horizontal?')
        self.a = a / np.linalg.norm(a)
        u = np.cross(self.a, [0.0, 0.0, 1.0])
        self.u = u / np.linalg.norm(u)
        if arm.tcp(q_ref) @ self.u < 0:             # "forward" = towards the pick position
            self.u = -self.u
        self.e = float(arm.tcp(q_ref) @ self.a)     # sideways offset of the plane from the base axis

    def sz(self, p):
        return float(p @ self.u), float(p[2])

    def to_base(self, s, z):
        return s * self.u + self.e * self.a + np.array([0.0, 0.0, z])


# ---------------------------------------------------------------------------------------------------------------
# 3. Ballistics (no air drag)
# ---------------------------------------------------------------------------------------------------------------
# The ball leaves at (s0, z0) with speed v at angle alpha above the horizontal:
#     s(t) = s0 + v cos(alpha) t,        z(t) = z0 + v sin(alpha) t - g t^2 / 2
# With ds = s_target - s0 (> 0) and dz = h - z0, eliminate t = ds / (v cos(alpha)):
#     dz = ds tan(alpha) - g ds^2 / (2 v^2 cos^2(alpha))
#  => v^2 = g ds^2 / ( 2 cos^2(alpha) (ds tan(alpha) - dz) )        (only possible if ds tan(alpha) > dz)
# Flight time t_f = ds / (v cos(alpha)); highest point z0 + (v sin(alpha))^2 / (2 g) if alpha > 0.
# We also require the ball to come DOWN onto the target (vertical speed v sin(alpha) - g t_f <= 0): a target
# above the release point could otherwise be "hit" on the way up, which is useless for a cup or a bin.
def release_speed(ds, dz, alpha):
    """Speed that hits (ds, dz) from the release point at angle alpha (rad) while descending, else None."""
    denom = 2.0 * math.cos(alpha) ** 2 * (ds * math.tan(alpha) - dz)
    if ds <= 0.0 or denom <= 0.0:
        return None
    v = math.sqrt(G * ds * ds / denom)
    if v * math.sin(alpha) - G * ds / (v * math.cos(alpha)) > 1e-12:
        return None
    return v


def landing(s0, z0, vs, vz, h):
    """Where the ball crosses the height h on the way DOWN: returns (s, t) or None if it never gets there.
    z0 + vz t - g t^2/2 = h  ->  t = (vz + sqrt(vz^2 + 2 g (z0 - h))) / g   (the later root)."""
    disc = vz * vz + 2.0 * G * (z0 - h)
    if disc < 0.0:
        return None
    t = (vz + math.sqrt(disc)) / G
    return s0 + vs * t, t


# ---------------------------------------------------------------------------------------------------------------
# 4. Jacobian: joint velocities -> tool velocity
# ---------------------------------------------------------------------------------------------------------------
# Joint k turning at qd_k about axis w_k through point o_k moves the TCP p with velocity  qd_k * w_k x (p - o_k).
# Only the three planar joints move, so in plane coordinates
#     [v_s, v_z]^T = J qd,      J (2x3), column k = [ (w_k x (p - o_k)) . u ,  (w_k x (p - o_k)) . e_z ]
# Two equations, three unknowns: every  qd = qd_p + lambda * n  works, where n spans the null space of J
# (turning the three joints in that ratio only turns the gripper; the ball point stays where it is).
# Ways to pick one solution (search.velocity_mode):
#   lift_elbow  wrist_1 still (qd_wrist1 = 0) -> a unique 2x2 solve (what the current throw_lab.yaml does)
#   pinv        minimum norm sum(qd_k^2) = Moore-Penrose pseudo-inverse  qd = J^T (J J^T)^-1 v
#   minmax      minimum worst-case use of the speed limits  max_k |qd_k| / qd_max_k  along the solution line.
#               Every term is |linear in lambda|, their maximum is convex and piecewise linear, so the optimum
#               lies where two terms are equal (or one is zero): evaluate all those candidates, keep the best.
def planar_jacobian(arm, q, plane):
    axis_frames, tool0 = arm.frames(q)
    p = (tool0 @ np.array([0.0, 0.0, arm.tcp_offset, 1.0]))[:3]
    jac = np.zeros((2, 3))
    for c, k in enumerate(PLANAR):
        w, o = axis_frames[k][:3, 2], axis_frames[k][:3, 3]
        v = np.cross(w, p - o)
        jac[:, c] = (v @ plane.u, v[2])
    return jac, p


def solve_joint_velocities(jac, v, limits, mode='minmax'):
    """Joint velocities of (shoulder_lift, elbow, wrist_1) giving the in-plane tool velocity v = (v_s, v_z)."""
    if mode == 'lift_elbow':
        return np.append(np.linalg.solve(jac[:, :2], v), 0.0)   # LinAlgError if singular
    qd_p = np.linalg.pinv(jac) @ v
    if mode == 'pinv':
        return qd_p
    if mode != 'minmax':
        raise ValueError(f'unknown velocity_mode {mode}')
    n = np.cross(jac[0], jac[1])                       # J n = 0
    if np.linalg.norm(n) < 1e-12:
        return qd_p
    c, m = qd_p / limits, n / limits
    candidates = [0.0]
    for i in range(3):
        if abs(m[i]) > 1e-12:
            candidates.append(-c[i] / m[i])
        for j in range(i + 1, 3):
            for sign in (1.0, -1.0):                   # c_i + l m_i = +-(c_j + l m_j)
                den = m[i] - sign * m[j]
                if abs(den) > 1e-12:
                    candidates.append((sign * c[j] - c[i]) / den)
    best = min(candidates, key=lambda lam: float(np.max(np.abs(c + lam * m))))
    return qd_p + best * n


# ---------------------------------------------------------------------------------------------------------------
# 5. Swing timing: windup / follow from throw_node's spline rule
# ---------------------------------------------------------------------------------------------------------------
# throw_node sends ONE trajectory windup (v = 0) -> release (v = qd) -> follow (v = 0); the controller joins
# points that have positions AND velocities with cubic (Hermite) splines. For one joint on windup -> release
# (duration T, distance D = r - w, end velocity v):
#     q(t) = w + c2 t^2 + c3 t^3,   c2 = (3D - vT) / T^2,   c3 = (vT - 2D) / T^3
#     acceleration at the start  2 c2 >= 0          <=>  vT <= 3D    else the arm first moves BACKWARDS
#                                                                    (overshoot: throw_node aborts)
#     acceleration at the release (4vT - 6D)/T^2 >= 0  <=>  vT >= 1.5D  else the speed peaks BEFORE the release
#                                                                    (throw_node warns)
# We take the middle, vT = 2D  =>  c3 = 0: a pure parabola = CONSTANT acceleration qd/T from rest. All joints
# share the profile (t/T)^2, so the arm moves along a straight line in joint space and reaches the release speed
# exactly at the release pose. Same for release -> follow with constant deceleration qd/T_f:
#     windup = release - qd T / 2,        follow = release + qd T_f / 2
# T (T_f) = the LONGEST time in limits.swing_time (follow_time) that keeps the acceleration qd/T below
# limits.joint_acceleration, every pose along the way inside the joint limits and clear of the base plane,
# the wall behind and the upper arm, and that keeps the release trigger working: shoulder_lift must travel
# >= 0.05 rad and T/2 > gripper latency (throw_node fires "open" latency*qd before the release pose, which must
# still lie after the windup pose).
def pose_problem(ctx, q, no_height=()):
    """None if the pose is fine, else a short reason. no_height: points exempt from min_height (the ball point
    on the transfer moves: at pick it is down at the table on purpose)."""
    for i, (lo, hi) in enumerate(POSITION_LIMITS):
        if not lo <= q[i] <= hi:
            return f'{JOINTS[i]} outside its limits'
    pts = ctx['arm'].points(q)
    lim = ctx['limits']
    for name, p in pts.items():
        s, z = ctx['plane'].sz(p)
        if name not in ('base', 'shoulder') + tuple(no_height) and z < lim['min_height']:
            return f'{name} below min_height'
        if s < -lim['max_behind']:
            return f'{name} more than max_behind behind the base'
    # in-plane distance of the wrists/tool from the upper arm segment shoulder -> elbow
    a = np.array(ctx['plane'].sz(pts['shoulder']))
    b = np.array(ctx['plane'].sz(pts['elbow']))
    for name in ('wrist_2', 'wrist_3', 'tool0', 'tcp'):
        p = np.array(ctx['plane'].sz(pts[name]))
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        if np.linalg.norm(p - (a + t * (b - a))) < lim['min_self_distance']:
            return f'{name} too close to the upper arm'
    return None


def path_problem(ctx, q0, q1, samples=25, no_height=()):
    """Check poses along the straight joint-space line q0 -> q1. Every segment throw_node sends moves on such a
    line: all joints of one segment share the same time profile (constant acceleration in the swing, the
    rest-to-rest cubic on the transfer moves), only the speed along the line differs."""
    for k in range(samples + 1):
        reason = pose_problem(ctx, q0 + (q1 - q0) * k / samples, no_height)
        if reason:
            return reason
    return None


def choose_time(ctx, q_release, qd6, segment):
    """Longest feasible time for 'swing' (windup -> release) or 'follow' (release -> follow).
    Returns (time, end_pose, None) or (None, None, reason)."""
    lim = ctx['limits']
    lo, hi = lim['swing_time'] if segment == 'swing' else lim['follow_time']
    sign = -1.0 if segment == 'swing' else 1.0
    peak = float(np.max(np.abs(qd6)))
    reason = 'no time in range'
    for T in np.arange(hi, lo - 1e-9, -lim['time_step']):
        T = round(float(T), 3)
        if peak / T > lim['joint_acceleration']:
            return None, None, f'acceleration > limits.joint_acceleration even at {T:.2f} s'
        if segment == 'swing':
            if abs(qd6[LIFT]) * T / 2 < 0.05:
                return None, None, 'shoulder_lift travels < 0.05 rad (release trigger needs it)'
            if T / 2 <= ctx['latency']:
                return None, None, f'swing too short for gripper latency {ctx["latency"]} s (need T > 2*latency)'
        q_end = q_release + sign * qd6 * T / 2
        reason = path_problem(ctx, q_release, q_end)
        if reason is None:
            return T, q_end, None
    return None, None, reason


# ---------------------------------------------------------------------------------------------------------------
# 6. Design: evaluate one release pose, search over shoulder_lift / elbow
# ---------------------------------------------------------------------------------------------------------------
def evaluate_release(ctx, q_r):
    """Release-pose part of a design: tool point, needed speed, joint velocities. dict with 'problem' if not ok."""
    plane, lim = ctx['plane'], ctx['limits']
    jac, p = planar_jacobian(ctx['arm'], q_r, plane)
    s0, z0 = plane.sz(p)
    d = {'release': np.array(q_r, dtype=float), 's0': s0, 'z0': z0, 'problem': None}
    if ctx['s_target'] - s0 < ctx['min_flight']:
        d['problem'] = 'release too close to the target (release.min_flight_distance)'
        return d
    v = release_speed(ctx['s_target'] - s0, ctx['height'] - z0, ctx['alpha'])
    if v is None:
        d['problem'] = 'target not reachable at this angle from here'
        return d
    v_vec = v * np.array([math.cos(ctx['alpha']), math.sin(ctx['alpha'])])
    limits3 = np.array(lim['joint_velocity'])[PLANAR]
    try:
        qd3 = solve_joint_velocities(jac, v_vec, limits3, ctx['mode'])
    except np.linalg.LinAlgError:
        d['problem'] = 'singular arm configuration'
        return d
    qd6 = np.zeros(6)
    qd6[PLANAR] = qd3
    d.update(speed=v, v_vec=v_vec, qd=qd6, usage=float(np.max(np.abs(qd3) / limits3)))
    if d['usage'] > 1.0:
        d['problem'] = 'joint speed limit exceeded'
    elif v > lim['tool_speed']:
        d['problem'] = 'tool speed limit exceeded'
    else:
        d['problem'] = pose_problem(ctx, d['release'])
    return d


def complete_design(ctx, d):
    """Add windup/follow poses and times. Sets d['problem'] if no feasible timing exists."""
    T, w, why = choose_time(ctx, d['release'], d['qd'], 'swing')
    if T is None:
        d['problem'] = f'swing: {why}'
        return d
    Tf, f, why = choose_time(ctx, d['release'], d['qd'], 'follow')
    if Tf is None:
        d['problem'] = f'follow: {why}'
        return d
    d.update(T=T, Tf=Tf, windup=w, follow=f, accel=float(np.max(np.abs(d['qd']))) / min(T, Tf))
    # Transfer moves pick -> windup and follow -> pick (rest-to-rest, peak speed 1.5 * distance / time): must be
    # clear too, and slow enough for throw_node's arm.max_joint_velocity of the reference params.
    pick = ctx['q_ref']
    for name, a, b in (('pick -> windup', pick, w), ('follow -> pick', f, pick)):
        why = path_problem(ctx, a, b, no_height=('tcp',))
        if why:
            d['problem'] = f'{name}: {why}'
            return d
    vmax = float(ctx['reference'].get('arm', {}).get('max_joint_velocity', 1.0))
    timing = ctx['reference']['timing']

    def transfer_time(a, b, current):
        needed = 1.5 * float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) / vmax
        return max(float(current), math.ceil(needed * 2) / 2)          # round up to 0.5 s

    d['to_windup'] = transfer_time(pick, w, timing['to_windup'])
    d['to_pick'] = transfer_time(f, pick, timing['to_pick'])
    return d


def search(ctx, cfg):
    lifts = np.arange(*_range(cfg['search']['shoulder_lift']))
    elbows = np.arange(*_range(cfg['search']['elbow']))
    candidates, rejected = [], {}
    for lift in lifts:
        for elbow in elbows:
            q = ctx['q_ref'].copy()
            q[1], q[2] = lift, elbow
            d = evaluate_release(ctx, q)
            if d['problem']:
                rejected[d['problem']] = rejected.get(d['problem'], 0) + 1
            else:
                candidates.append(d)
    candidates.sort(key=lambda d: d['usage'])          # least peak joint-speed use first
    designs = []
    for d in candidates:
        complete_design(ctx, d)
        if d['problem']:
            key = d['problem'].split(':')[0] + ': ' + d['problem'].split(': ', 1)[1].split(' (')[0]
            rejected[key] = rejected.get(key, 0) + 1
            continue
        if any(np.max(np.abs(d['release'] - o['release'])) < 0.2 for o in designs):
            continue                                   # list clearly different alternatives only
        designs.append(d)
        if len(designs) >= cfg['search']['top']:
            break
    return designs, len(lifts) * len(elbows), rejected


def _range(spec):
    lo, hi, step = (float(x) for x in spec)
    return lo, hi + step / 2, step


# ---------------------------------------------------------------------------------------------------------------
# 7. Sensitivity: what if the gripper opens early/late, or the speed slider is below 100 %?
# ---------------------------------------------------------------------------------------------------------------
# Opening dt late releases the ball from the follow spline:  q = r + qd dt - qd dt^2 / (2 T_f),
# qdot = qd (1 - dt / T_f); opening early (dt < 0) from the windup spline: q = r + qd dt + qd dt^2 / (2 T),
# qdot = qd (1 + dt / T). The ball then flies from FK(q) with J(q) qdot. The pendant slider k (< 1) slows the
# whole trajectory down: same poses, every velocity times k.
def state_at(d, dt):
    if dt <= 0.0:
        return d['release'] + d['qd'] * dt + d['qd'] * dt * dt / (2 * d['T']), d['qd'] * (1 + dt / d['T'])
    return d['release'] + d['qd'] * dt - d['qd'] * dt * dt / (2 * d['Tf']), d['qd'] * (1 - dt / d['Tf'])


def ball_from(ctx, q, qdot6, scale=1.0):
    jac, p = planar_jacobian(ctx['arm'], q, ctx['plane'])
    vs, vz = jac @ (np.asarray(qdot6)[PLANAR] * scale)
    s0, z0 = ctx['plane'].sz(p)
    return s0, z0, float(vs), float(vz)


def miss(ctx, q, qdot6, scale=1.0):
    s0, z0, vs, vz = ball_from(ctx, q, qdot6, scale)
    hit = landing(s0, z0, vs, vz, ctx['height'])
    return None if hit is None else hit[0] - ctx['s_target']


# ---------------------------------------------------------------------------------------------------------------
# 8. Output
# ---------------------------------------------------------------------------------------------------------------
def fmt_pose(q):
    return '[' + ', '.join(f'{x:.4f}' for x in q) + ']'


def yaml_block(ctx, d):
    pick = ctx['reference']['poses']['pick']
    t = dict(ctx['reference']['timing'], swing=d['T'], follow=d['Tf'], to_windup=d['to_windup'],
             to_pick=d['to_pick'])
    lines = [
        f"    # --- tools/design_throw.py: target {ctx['distance']:.2f} m, height {ctx['height']:.2f} m, "
        f"release {math.degrees(ctx['alpha']):.0f} deg at {d['speed']:.2f} m/s ---",
        '    poses:',
        f'      pick:    {fmt_pose(pick)}',
        f"      windup:  {fmt_pose(d['windup'])}",
        f"      release: {fmt_pose(d['release'])}",
        f"      follow:  {fmt_pose(d['follow'])}",
        '    swing:',
        '      release_velocity:',
    ]
    lines += [f'        {JOINTS[k]}: {d["qd"][k]:.4f}' for k in PLANAR]
    lines.append('    timing:')
    lines += [f'      {k}: {float(v):.2f}' for k, v in t.items()]
    return '\n'.join(lines)


class _ParamsDumper(yaml.SafeDumper):
    """Lists inline ([a, b, c]) and dicts as blocks, like our hand-written params files."""


_ParamsDumper.add_representer(
    list, lambda dumper, data: dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True))


def params_file(ctx, d):
    """Complete throw_node params dict: the reference file with the designed swing put in."""
    params = copy.deepcopy(ctx['reference_file'])
    p = params['throw_node']['ros__parameters']
    p['poses'].update(**{k: [round(float(x), 4) for x in d[k]] for k in ('windup', 'release', 'follow')})
    p['swing']['release_velocity'] = {JOINTS[k]: float(round(d['qd'][k], 4)) for k in PLANAR}
    p['timing'].update(swing=float(d['T']), follow=float(d['Tf']), to_windup=float(d['to_windup']),
                       to_pick=float(d['to_pick']))
    return params


def report(ctx, d):
    deg = math.degrees
    lim = ctx['limits']
    s0, z0 = d['s0'], d['z0']
    t_f = (ctx['s_target'] - s0) / (d['speed'] * math.cos(ctx['alpha']))
    apex = z0 + max(0.0, d['v_vec'][1]) ** 2 / (2 * G)
    print(f"Release pose      {fmt_pose(d['release'])}")
    print(f'  ball point      s = {s0:+.3f} m (forward), z = {z0:+.3f} m (height)')
    print(f"  ball            {d['speed']:.2f} m/s at {deg(ctx['alpha']):.0f} deg, flight {t_f:.2f} s, "
          f'highest point {apex:.2f} m')
    print('  joint speeds    ' + ', '.join(
        f"{JOINTS[k].replace('_joint', '')} {d['qd'][k]:+.3f} rad/s "
        f"({abs(d['qd'][k]) / lim['joint_velocity'][k]:.0%} of limit)" for k in PLANAR))
    print(f"Swing             windup -> release {d['T']:.2f} s, release -> follow {d['Tf']:.2f} s, "
          f"peak joint acceleration {d['accel']:.2f} rad/s^2")
    print(f"  windup          {fmt_pose(d['windup'])}")
    print(f"  follow          {fmt_pose(d['follow'])}")
    print(f"Transfer moves    pick -> windup {d['to_windup']:.1f} s, follow -> pick {d['to_pick']:.1f} s "
          f"(slow enough for arm.max_joint_velocity of the reference params; paths clear)")
    pick_elbow = ctx['q_ref'][2]
    if pick_elbow * d['release'][2] < 0:
        print(f"  WARNING: elbow changes sign (pick {pick_elbow:+.2f}, release {d['release'][2]:+.2f} rad): the "
              f'arm flips between "elbow up" and "elbow down" and passes the STRETCHED arm on the transfer moves. '
              f'Watch that motion in the sim, or teach a pick with the same elbow sign, or limit search.elbow.')
    node_limit = ctx['reference'].get('arm', {}).get('max_joint_velocity')
    peak = float(np.max(np.abs(d['qd'])))
    if node_limit is not None and peak > node_limit:
        print(f'  NOTE: peak joint speed {peak:.2f} rad/s > arm.max_joint_velocity {node_limit} in the reference '
              f'params: throw_node refuses it until that limit is raised (a safety decision: lab supervisor).')
    print('Sensitivity (landing error along the throw, + = too far):')
    for dt in (-0.05, -0.01, 0.01, 0.05):
        q, qdot = state_at(d, dt)
        m = miss(ctx, q, qdot)
        print(f"  gripper opens {dt * 1000:+4.0f} ms  -> {'never lands' if m is None else f'{m * 100:+6.1f} cm'}")
    for k in (0.9, 0.5):
        m = miss(ctx, d['release'], d['qd'], k)
        print(f"  speed slider {k:4.0%}    -> {'never lands' if m is None else f'{m * 100:+6.1f} cm'}"
              f'  (throws only work at 100 %)')


def plot(ctx, designs, path, title):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('(matplotlib not installed: no plot)')
        return
    d = designs[0]
    plane, arm = ctx['plane'], ctx['arm']
    fig, ax = plt.subplots(figsize=(11, 6.5))
    order = ['base', 'shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0', 'tcp']
    for name, q, style in (('windup', d['windup'], ':'), ('release', d['release'], '-'),
                           ('follow', d['follow'], '--')):
        pts = arm.points(q)
        xy = np.array([plane.sz(pts[n]) for n in order])
        ax.plot(xy[:, 0], xy[:, 1], style, color='0.3', marker='o', ms=3, lw=2, label=f'arm at {name}')
    if 'pick' in ctx['reference']['poses']:
        pts = arm.points(ctx['reference']['poses']['pick'])
        xy = np.array([plane.sz(pts[n]) for n in order])
        ax.plot(xy[:, 0], xy[:, 1], '-', color='0.8', lw=1, label='arm at pick')
    path_pts = [plane.sz(arm.tcp(state_at(d, dt)[0]))
                for dt in np.linspace(-d['T'], d['Tf'], 80)]
    ax.plot(*np.array(path_pts).T, color='tab:blue', lw=1, label='ball point during swing')

    def flight(q, qdot, scale=1.0):
        s0, z0, vs, vz = ball_from(ctx, q, qdot, scale)
        hit = landing(s0, z0, vs, vz, ctx['height'])
        t = np.linspace(0, hit[1] if hit else 1.0, 60)
        return s0 + vs * t, z0 + vz * t - G * t * t / 2

    ax.plot(*flight(d['release'], d['qd']), color='tab:red', lw=2, label='ball (planned)')
    for dt, c in ((-0.05, 'tab:orange'), (0.05, 'tab:purple')):
        q, qdot = state_at(d, dt)
        ax.plot(*flight(q, qdot), color=c, lw=1, ls='--', label=f'gripper opens {dt * 1000:+.0f} ms')
    ax.plot(ctx['s_target'], ctx['height'], 'kx', ms=12, mew=3, label='target')
    ax.axhline(0.0, color='k', lw=0.8)
    ax.axhline(ctx['limits']['min_height'], color='k', lw=0.5, ls=':', label='min_height')
    ax.axvline(-ctx['limits']['max_behind'], color='k', lw=0.5, ls='-.', label='max_behind')
    ax.set_xlabel('s: forward in the throwing plane [m] (0 = base axis)')
    ax.set_ylabel('z: height above the base plane [m]')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'Plot: {os.path.abspath(path)}')


# ---------------------------------------------------------------------------------------------------------------
# Setup / CLI
# ---------------------------------------------------------------------------------------------------------------
def load_params(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    return data, data['throw_node']['ros__parameters']


def make_context(cfg, config_dir):
    ref_path = cfg['reference_params']
    if not os.path.isabs(ref_path):
        ref_path = os.path.join(config_dir, ref_path)
    ref_file, ref = load_params(ref_path)
    tool = cfg.get('tool', {})
    arm = Arm(float(tool.get('tcp_offset', 0.157)), tool.get('kinematics_file'))
    q_ref = np.array(ref['poses']['pick'], dtype=float)
    plane = Plane(arm, q_ref)
    distance, height = float(cfg['target']['distance']), float(cfg['target']['height'])
    if distance <= abs(plane.e):
        raise SystemExit(f'target distance {distance} m must be larger than the plane offset {abs(plane.e):.3f} m')
    limits = dict(cfg['limits'])
    limits['joint_velocity'] = [float(x) for x in limits['joint_velocity']]
    return {
        'arm': arm, 'plane': plane, 'q_ref': q_ref, 'reference': ref, 'reference_file': ref_file,
        'reference_path': ref_path, 'distance': distance, 'height': height,
        's_target': math.sqrt(distance ** 2 - plane.e ** 2),
        'alpha': math.radians(float(cfg['release']['angle_deg'])), 'limits': limits,
        'min_flight': float(cfg['release'].get('min_flight_distance', 0.0)),
        'mode': cfg['search']['velocity_mode'],
        'latency': max(float(cfg.get('gripper_latency', 0.0)), float(ref.get('gripper', {}).get('latency', 0.0))),
    }


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.distance is not None:
        cfg['target']['distance'] = args.distance
    if args.height is not None:
        cfg['target']['height'] = args.height
    if args.angle is not None:
        cfg['release']['angle_deg'] = args.angle
    if args.release_pose is not None:
        cfg['release']['pose'] = args.release_pose
    if args.min_flight is not None:
        cfg['release']['min_flight_distance'] = args.min_flight
    if args.mode is not None:
        cfg['search']['velocity_mode'] = args.mode
    if args.tcp_offset is not None:
        cfg.setdefault('tool', {})['tcp_offset'] = args.tcp_offset
    if args.kinematics is not None:
        cfg.setdefault('tool', {})['kinematics_file'] = args.kinematics
    if args.reference is not None:
        cfg['reference_params'] = os.path.abspath(args.reference)
    if args.swing_time is not None:
        cfg['limits']['swing_time'] = [args.swing_time, args.swing_time]
    if args.follow_time is not None:
        cfg['limits']['follow_time'] = [args.follow_time, args.follow_time]
    return cfg


def evaluate_params(ctx, path, scales):
    """Where does an existing throw_node params file throw? (forward problem, no design)"""
    _, p = load_params(path)
    r = np.array(p['poses']['release'], dtype=float)
    qd = np.zeros(6)
    for k in PLANAR:
        qd[k] = float(p['swing']['release_velocity'].get(JOINTS[k], 0.0))
    print(f'Evaluating {path} ({ctx["arm"].source}, ball point {ctx["arm"].tcp_offset} m from tool0)')
    for k in scales:
        s0, z0, vs, vz = ball_from(ctx, r, qd, k)
        hit = landing(s0, z0, vs, vz, ctx['height'])
        speed = math.hypot(vs, vz)
        where = 'never reaches that height' if hit is None else (
            f'lands at s = {hit[0]:.2f} m = {math.hypot(hit[0], ctx["plane"].e):.2f} m from the base axis '
            f'after {hit[1]:.2f} s')
        print(f'  speed slider {k:4.0%}: release at s = {s0:+.2f} m, z = {z0:.2f} m, {speed:.2f} m/s at '
              f'{math.degrees(math.atan2(vz, vs)):+.0f} deg -> {where} (height {ctx["height"]} m)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=DEFAULT_CONFIG, help='input YAML (default: config/design_throw.yaml)')
    ap.add_argument('--distance', type=float, help='m, horizontal distance base axis -> target')
    ap.add_argument('--height', type=float, help='m, target height in the base frame')
    ap.add_argument('--angle', type=float, help='deg, release direction above horizontal')
    ap.add_argument('--min-flight', type=float, help='m, minimum horizontal flight distance of the ball')
    ap.add_argument('--release-pose', type=float, nargs=6, metavar='Q', help='fixed release pose (no search)')
    ap.add_argument('--mode', choices=['minmax', 'lift_elbow', 'pinv'], help='joint velocity choice')
    ap.add_argument('--tcp-offset', type=float, help='m, ball point along tool0 z')
    ap.add_argument('--kinematics', help='calibration YAML of THIS robot (ur_calibration output)')
    ap.add_argument('--reference', help='throw_node params file to start from (default from the config)')
    ap.add_argument('--swing-time', type=float, help='s, fix windup -> release time')
    ap.add_argument('--follow-time', type=float, help='s, fix release -> follow time')
    ap.add_argument('--plot', default='design_throw.png', help='plot file (default design_throw.png)')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--out-yaml', help='also write a COMPLETE throw_node params file with this design')
    ap.add_argument('--evaluate', metavar='PARAMS', help='only predict where an existing params file throws')
    ap.add_argument('--speed-scaling', type=float, nargs='+', default=[1.0, 0.33],
                    help='slider values for --evaluate (default 1.0 0.33)')
    args = ap.parse_args(argv)
    cfg = load_config(args)
    ctx = make_context(cfg, os.path.dirname(os.path.abspath(args.config)))
    plane = ctx['plane']
    if args.evaluate:
        evaluate_params(ctx, args.evaluate, args.speed_scaling)
        return 0

    target_xyz = plane.to_base(ctx['s_target'], ctx['height'])
    print(f"Kinematics: {ctx['arm'].source}; ball point {ctx['arm'].tcp_offset} m from tool0")
    print(f"Throwing plane from the pick pose of {ctx['reference_path']}: offset {plane.e:+.3f} m from the base "
          f"axis; target {ctx['distance']:.2f} m from the base axis = s {ctx['s_target']:.3f} m in the plane, "
          f"base frame xyz ({target_xyz[0]:+.3f}, {target_xyz[1]:+.3f}, {target_xyz[2]:+.3f}) m")
    print(f"Release angle {cfg['release']['angle_deg']} deg, min flight {ctx['min_flight']} m, "
          f"velocity mode {ctx['mode']}, "
          f"gripper latency {ctx['latency']} s\n")

    if cfg['release'].get('pose') is not None:
        d = evaluate_release(ctx, np.array(cfg['release']['pose'], dtype=float))
        if not d['problem']:
            complete_design(ctx, d)
        if d['problem']:
            print(f"NOT FEASIBLE: {d['problem']}")
            if 'qd' in d:
                print(f"  needs {d['speed']:.2f} m/s from s = {d['s0']:+.2f} m, z = {d['z0']:.2f} m: " + ', '.join(
                    f"{JOINTS[k].replace('_joint', '')} {d['qd'][k]:+.2f} rad/s "
                    f"({abs(d['qd'][k]) / ctx['limits']['joint_velocity'][k]:.0%} of limit)" for k in PLANAR))
            return 1
        designs = [d]
    else:
        designs, tried, rejected = search(ctx, cfg)
        print(f'Searched {tried} release poses (shoulder_lift x elbow).')
        if not designs:
            print('NO FEASIBLE DESIGN. Most common reasons:')
            for why, n in sorted(rejected.items(), key=lambda x: -x[1])[:6]:
                print(f'  {n:6d}  {why}')
            return 1
        print('Best designs (lowest peak use of the joint speed limits first):')
        for i, o in enumerate(designs):
            print(f"  {i + 1}. release lift {o['release'][1]:+.2f} elbow {o['release'][2]:+.2f}: "
                  f"{o['speed']:.2f} m/s, peak {o['usage']:.0%} of limit, swing {o['T']:.2f} s, "
                  f"follow {o['Tf']:.2f} s")
        print()

    d = designs[0]
    report(ctx, d)
    landed = miss(ctx, d['release'], d['qd'])
    print(f'Consistency check: simulated release lands {landed * 1000:+.1f} mm from the target\n')
    print('Paste into config/throw_lab.yaml (under ros__parameters, replacing those sections):')
    print(yaml_block(ctx, d))
    if args.out_yaml:
        with open(args.out_yaml, 'w') as f:
            f.write('# Generated by tools/design_throw.py from ' + ctx['reference_path'] + '\n')
            f.write('# Check it: check_throw with this file, then the simulation, then the real robot slowly.\n')
            yaml.dump(params_file(ctx, d), f, Dumper=_ParamsDumper, sort_keys=False, default_flow_style=False)
        print(f'\nWrote {os.path.abspath(args.out_yaml)}')
    if not args.no_plot:
        plot(ctx, designs, args.plot,
             f"Target {ctx['distance']} m / {ctx['height']} m, release {math.degrees(ctx['alpha']):.0f} deg, "
             f"{d['speed']:.2f} m/s; swing {d['T']:.2f} s, follow {d['Tf']:.2f} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())

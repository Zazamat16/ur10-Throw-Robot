#!/usr/bin/env python3
"""Offline throw designer for the UR10e + Robotiq Hand-E. Plain Python (numpy, PyYAML; matplotlib only for the
plots), no ROS needed to run it.

Given a target (horizontal distance from the robot base axis + height) and a release angle it computes
  1. where the ball leaves the gripper            (forward kinematics, release pose given or searched)
  2. the release speed that hits the target        (projectile motion, no air drag)
  3. the joint velocities giving that tool velocity (planar Jacobian of shoulder_lift / elbow / wrist_1)
  4. windup / follow poses and swing / follow times that satisfy throw_node's spline rule and the limits
  5. how far the ball misses when the gripper opens early/late or the release speed is off (timing sensitivity)
  6. optionally the release angle (20-55 deg) with the smallest landing spread for the gripper jitter
  7. the pick pose to teach when the throw uses the other elbow branch than the current pick
and prints a ready-to-paste block for config/throw_lab.yaml, can write a complete params file, and saves plots
to docs/ for the report.

Usage (from ~/ros2_ws/src/throw_robot; inputs default to config/design_throw.yaml):
  python3 tools/design_throw.py                                   # one angle (release.angle_deg)
  python3 tools/design_throw.py --sweep                           # search the angle too (20-55 deg)
  python3 tools/design_throw.py --sweep --out-yaml config/throw_lab_fast.yaml    # write the fast config
  python3 tools/design_throw.py --branch positive --min-flight 0.6 # keep the current elbow-up pick
  python3 tools/design_throw.py --release-pose 4.45 -1.6 0.8 -2.39 4.71 3.0892   # fixed release pose
  python3 tools/design_throw.py --evaluate config/throw_lab.yaml      # where does an EXISTING config throw?
Afterwards, ALWAYS: check_throw with the new params, run it in the simulation, then the real robot at low speed.

Model limits (state them in the report):
  * no air drag, no ball spin; the ball leaves exactly at the tool point with the tool velocity at the moment
    the gripper opens (the fingers' opening time is treated as part of gripper.latency);
  * the robot follows the planned trajectory exactly AND at 100 % speed: the scaled_joint_trajectory_controller
    slows the whole trajectory down with the pendant slider, so every velocity is multiplied by the slider value;
  * gripper timing (keep MOCK, REAL and MODEL apart):
      MODEL (assumption) for the jitter: the opening delay varies uniformly by +-half a gripper control cycle
        around its mean (the mean is compensated by gripper.latency): +-50 ms at 10 Hz, +-10 ms at 50 Hz.
        Basis: the MOCK gripper (measure_gripper_latency.py, 20 pairs, 2026-12-15): delay = 1..2 cycles,
        10 Hz 102-198 ms, 50 Hz 21-40 ms. The real gripper's jitter has NOT been measured properly yet.
      gripper_latency 0.25 s = PRELIMINARY REAL value: mean of only 5 opens at 10 Hz (2026-12-16, 207-323 ms);
        re-measure with -n 20 or more before trusting it;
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
LIFT, ELBOW = 1, 2           # throw_node triggers the release on the shoulder_lift position (TRIGGER_JOINT)
POSITION_LIMITS = [(-2 * math.pi, 2 * math.pi)] * 6
POSITION_LIMITS[ELBOW] = (-math.pi, math.pi)      # UR10e elbow: +-180 deg (ur_description joint_limits.yaml)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DEFAULT_CONFIG = os.path.join(PKG, 'config', 'design_throw.yaml')
DEFAULT_DOCS = os.path.join(PKG, 'docs')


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
# The plane is shifted sideways from the base axis by  e = p_tcp . a  (constant during the swing; about 0.17 m
# here because of the shoulder/wrist offsets d4, d6 and the tool). A target at horizontal distance D from the
# base axis therefore lies at  s_target = sqrt(D^2 - e^2)  in the plane, and shoulder_pan has to turn the plane
# through the target (the script prints the target's base-frame position to mark it on the floor).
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
# 3. Elbow branch and the pick pose to teach (inverse kinematics in the plane)
# ---------------------------------------------------------------------------------------------------------------
# shoulder -> elbow -> wrist_1 is a planar two-link arm (links |a2| = 0.6127 m, |a3| = 0.57155 m). For a given
# wrist_1 position there are two solutions, mirror images about the shoulder-wrist line: the elbow on one side
# or the other. Their elbow angles have opposite signs (elbow_branch "positive" / "negative"; our current pick,
# elbow +2.13 at the table, is positive). Going from one branch to the other means passing the stretched arm
# (elbow 0): a large sweeping motion. So the pick should be in the same branch as the throw.
# Same ball point AND same gripper orientation in the other branch: the gripper orientation in the plane only
# depends on the sum lift + elbow + wrist_1 (parallel axes) and the ball point sits at a fixed offset from the
# wrist_1 axis for a fixed sum. So keep the sum, solve the two-link problem for the wrist_1 point in the other
# branch (Newton iteration on the forward kinematics, works for DH and calibration files alike), and
#     wrist_1 = sum - lift - elbow.
def branch_sign(branch):
    return {'positive': 1.0, 'negative': -1.0}.get(branch, 0.0)


def wrap_near(x, ref):
    """x + k * 2 pi closest to ref (same physical angle, fewest turns away from ref)."""
    return x + 2 * math.pi * round((ref - x) / (2 * math.pi))


def planar_ik(arm, plane, q_ref, tcp_sz, branch):
    """Joint values with pan / wrist_2 / wrist_3 and the gripper orientation of q_ref whose ball point lies at
    tcp_sz (plane coordinates), elbow in the given branch. None if out of reach.

    Closed form (law of cosines) for the two-link arm shoulder -> elbow -> wrist_1 in the plane:
        r = |W - S|,  cos(gamma) = (r^2 - L1^2 - L2^2) / (2 L1 L2),  gamma = +-acos(...)   (the two branches)
        phi1 = atan2(W - S) - atan2(L2 sin(gamma), L1 + L2 cos(gamma))     (direction of the upper arm)
    The link lengths L1, L2 and how the link directions depend on the joint angles (direction = k * angle + c)
    are read from the forward kinematics, so a calibration file works too. The result is checked with the
    forward kinematics (Newton polish if a calibrated chain is not exactly planar)."""
    sign = branch_sign(branch)
    q_ref = np.asarray(q_ref, dtype=float)
    total = q_ref[1] + q_ref[2] + q_ref[3]

    def joints(q):                     # in-plane points of the lift, elbow and wrist_1 axes
        f = arm.frames(q)[0]
        return [np.array(plane.sz(f[k][:3, 3])) for k in (1, 2, 3)]

    def angle(v):
        return math.atan2(v[1], v[0])

    S, E, W = joints(q_ref)
    L1, L2 = np.linalg.norm(E - S), np.linalg.norm(W - E)
    q2 = q_ref.copy()
    q2[1] += 0.1
    S2, E2, W2 = joints(q2)
    k = 1.0 if math.remainder(angle(E2 - S2) - angle(E - S), 2 * math.pi) > 0 else -1.0
    c1 = angle(E - S) - k * q_ref[1]
    c2 = angle(W - E) - k * (q_ref[1] + q_ref[2])
    w_target = W + np.subtract(tcp_sz, plane.sz(arm.tcp(q_ref)))   # W - tcp is fixed for a fixed orientation
    d = w_target - S
    r = float(np.linalg.norm(d))
    cos_g = (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(cos_g) > 1.0:
        return None
    for gamma in (math.acos(cos_g), -math.acos(cos_g)):
        phi1 = angle(d) - math.atan2(L2 * math.sin(gamma), L1 + L2 * math.cos(gamma))
        q = q_ref.copy()
        q[1] = (phi1 - c1) / k
        q[2] = ((phi1 + gamma - c2) / k) - q[1]
        q[2] = math.remainder(q[2], 2 * math.pi)        # elbow in [-pi, pi]: the sign is the branch
        if q[2] * sign <= 0.02:
            continue
        for _ in range(20):                               # polish (exact chains: already done)
            r_err = np.array(plane.sz(arm.frames(q)[0][3][:3, 3])) - w_target
            if np.linalg.norm(r_err) < 1e-10:
                break
            jac = np.zeros((2, 2))
            for c, kk in enumerate((1, 2)):
                h = np.zeros(6)
                h[kk] = 1e-7
                jac[:, c] = (np.array(plane.sz(arm.frames(q + h)[0][3][:3, 3]))
                             - np.array(plane.sz(arm.frames(q - h)[0][3][:3, 3]))) / 2e-7
            q[1:3] -= np.linalg.lstsq(jac, r_err, rcond=None)[0]
        q[1] = wrap_near(q[1], q_ref[1])
        q[3] = wrap_near(total - q[1] - q[2], q_ref[3])
        if np.linalg.norm(np.subtract(plane.sz(arm.tcp(q)), tcp_sz)) < 1e-6 and q[2] * sign > 0.02:
            return q
    return None


def choose_pick(ctx, branch, raise_spec, shift_spec=(0.0, 0.0, 0.05)):
    """Pick pose in the requested elbow branch. Same ball point as the reference pick if possible; else the
    lowest ball position raised on a stand (and, if needed, moved along the throw: pick.shift) at which the arm
    stays clear of the table AND of the stand column below the ball (pick.stand_half_width), with the elbow bent
    at least pick.min_elbow_bend (a nearly stretched arm at the edge of its reach leaves no margin). Returns
    (pick, raise_m, note)."""
    ref = ctx['q_ref_original']
    if branch_sign(branch) == 0.0 or ref[ELBOW] * branch_sign(branch) > 0:
        return ref.copy(), 0.0, 'reference pick (already in this branch)'
    s, z = ctx['plane'].sz(ctx['arm'].tcp(ref))
    lo, hi, step = (float(x) for x in raise_spec)
    s_lo, s_hi, s_step = (float(x) for x in shift_spec)
    shifts = sorted(np.arange(s_lo, s_hi + s_step / 2, s_step), key=abs)       # prefer the original spot
    for dz in np.arange(lo, hi + step / 2, step):
        for ds in shifts:
            q = planar_ik(ctx['arm'], ctx['plane'], ref, (s + ds, z + dz), branch)
            if q is None or abs(q[ELBOW]) < ctx['min_elbow_bend']:     # nearly stretched: no margin, avoid
                continue
            ctx['stand'] = (s + ds, z + dz) if dz > 1e-9 else None
            if pose_problem(ctx, q, no_height=('tcp',)) is None:
                where = 'same ball point' if abs(ds) < 1e-9 else f'ball moved {ds:+.2f} m along the throw'
                return q, float(dz), (f'{where}, other elbow branch' if dz < 1e-9 else
                                      f'{where}, {dz:.2f} m higher on a stand')
            ctx['stand'] = None
    return None, None, f'no {branch}-elbow pick up to {hi:.2f} m above the reference ball position'


# ---------------------------------------------------------------------------------------------------------------
# 4. Ballistics (no air drag)
# ---------------------------------------------------------------------------------------------------------------
# The ball leaves at (s0, z0) with speed v at angle alpha above the horizontal:
#     s(t) = s0 + v cos(alpha) t,        z(t) = z0 + v sin(alpha) t - g t^2 / 2
# With ds = s_target - s0 (> 0) and dz = h - z0, eliminate t = ds / (v cos(alpha)):
#     dz = ds tan(alpha) - g ds^2 / (2 v^2 cos^2(alpha))
#  => v^2 = g ds^2 / ( 2 cos^2(alpha) (ds tan(alpha) - dz) )        (only possible if ds tan(alpha) > dz)
# Flight time t_f = ds / (v cos(alpha)); highest point z0 + (v sin(alpha))^2 / (2 g) if alpha > 0.
# We also require the ball to come DOWN onto the target (vertical speed v sin(alpha) - g t_f <= 0): a target
# above the release point could otherwise be "hit" on the way up, which is useless for a cup or a bin.
#
# The maximum-range angle. For a fixed speed v, released H = z0 - h above the target height, the range is
#     R(alpha) = v cos(alpha) / g * ( v sin(alpha) + sqrt(v^2 sin^2(alpha) + 2 g H) )
# It is largest at  tan(alpha*) = v / sqrt(v^2 + 2 g H)   (45 deg for H = 0, LOWER when released above the
# target). At alpha* dR/dalpha = 0: a small error in the release DIRECTION does not move the landing point (to
# first order), and alpha* is also the angle that needs the LEAST speed for a given distance. Away from alpha*
# every direction error moves the landing point. Section 7 shows how this enters the timing sensitivity.
def release_speed(ds, dz, alpha):
    """Speed that hits (ds, dz) from the release point at angle alpha (rad) while descending, else None."""
    denom = 2.0 * math.cos(alpha) ** 2 * (ds * math.tan(alpha) - dz)
    if ds <= 0.0 or denom <= 0.0:
        return None
    v = math.sqrt(G * ds * ds / denom)
    if v * math.sin(alpha) - G * ds / (v * math.cos(alpha)) > 1e-12:
        return None
    return v


def max_range_angle(v, height_above_target):
    return math.atan(v / math.sqrt(v * v + 2 * G * max(height_above_target, -v * v / (2 * G) + 1e-9)))


def landing(s0, z0, vs, vz, h):
    """Where the ball crosses the height h on the way DOWN: returns (s, t) or None if it never gets there.
    z0 + vz t - g t^2/2 = h  ->  t = (vz + sqrt(vz^2 + 2 g (z0 - h))) / g   (the later root)."""
    disc = vz * vz + 2.0 * G * (z0 - h)
    if disc < 0.0:
        return None
    t = (vz + math.sqrt(disc)) / G
    return s0 + vs * t, t


# ---------------------------------------------------------------------------------------------------------------
# 5. Jacobian: joint velocities -> tool velocity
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
# 6. Swing timing: windup / follow from throw_node's spline rule
# ---------------------------------------------------------------------------------------------------------------
# throw_node sends ONE trajectory windup (v = 0) -> release (v = qd) -> follow (v = 0); the controller joins
# points that have positions AND velocities with cubic (Hermite) splines. For one joint on windup -> release
# (duration T, distance D = r - w, end velocity v):
#     q(t) = w + c2 t^2 + c3 t^3,   c2 = (3D - vT) / T^2,   c3 = (vT - 2D) / T^3
#     acceleration at the start    2 c2 = 2 v (3/k - 1) / T       with k = vT / D
#     acceleration at the release  2 c2 + 6 c3 T = v (4 - 6/k) / T
#   k <= 3 else the arm first moves BACKWARDS (overshoot: throw_node aborts);
#   k >= 1.5 else the speed peaks BEFORE the release (throw_node warns). We allow 1.5 <= k <= 3 (swing.vt_ratio):
#   k = 2   (default): c3 = 0, a parabola = CONSTANT acceleration v/T, speed still rising at the release;
#   k = 1.5: zero acceleration AT the release (speed at its peak), 2v/T at the start.
# release -> follow (duration T_f, distance D_f, k_f = v T_f / D_f), q = r + v t + b2 t^2 + b3 t^3:
#     b2 = (3 D_f - 2 v T_f) / T_f^2,  b3 = (v T_f - 2 D_f) / T_f^3
#     acceleration right after the release  2 b2 = v (6/k_f - 4) / T_f   (k_f = 2: constant deceleration v/T_f)
# All joints of a segment use the same k, so they share one time profile and the arm moves along a straight line
# in joint space. Poses:   windup = release - qd T / k,    follow = release + qd T_f / k_f.
# T (T_f) = the LONGEST time in limits.swing_time (follow_time) that keeps the accelerations below
# limits.joint_acceleration, every pose along the way inside the joint limits and clear of the base plane, the
# wall behind and the upper arm, and that keeps the release trigger working: shoulder_lift must travel >= 0.05 rad
# and the latency-compensated trigger point (release - qd * latency) must still lie after the windup pose,
# i.e. T > k * latency.
def accel_factors(k_w, k_f):
    """Largest |joint acceleration| as a multiple of |qd|/T (windup) and |qd|/T_f (follow)."""
    return max(abs(2 * (3 / k_w - 1)), abs(4 - 6 / k_w)), max(abs(6 / k_f - 4), abs(2 - 6 / k_f))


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
    # the ball stand (elbow-down pick): a column from the table up to the ball, pick.stand_half_width wide (in the
    # plane). The whole arm from the shoulder to tool0 (links sampled every ~2 cm, drawn LINK_RADIUS thick) must
    # stay clear of it; only the gripper (tool0 -> ball point) reaches down onto the ball.
    stand = ctx.get('stand')
    if stand is not None:
        s_b, z_top = stand
        chain = ['shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0']
        xy = [np.array(ctx['plane'].sz(pts[n])) for n in chain]
        for name, a, b in zip(chain[1:], xy, xy[1:]):
            for t in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / 0.02) + 1)):
                s, z = a + t * (b - a)
                if abs(s - s_b) < ctx['stand_half_width'] + LINK_RADIUS and z < z_top + LINK_RADIUS:
                    return f'arm (link to {name}) hits the ball stand'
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
    line: all joints of one segment share the same time profile (swing splines with one k, the rest-to-rest
    cubic on the transfer moves), only the speed along the line differs."""
    for k in range(samples + 1):
        reason = pose_problem(ctx, q0 + (q1 - q0) * k / samples, no_height)
        if reason:
            return reason
    return None


def choose_time(ctx, q_release, qd6, segment):
    """Longest feasible time for 'swing' (windup -> release) or 'follow' (release -> follow).
    Returns (time, end_pose, None) or (None, None, reason)."""
    lim = ctx['limits']
    k_w, k_f = ctx['vt_ratio']
    lo, hi = lim['swing_time'] if segment == 'swing' else lim['follow_time']
    sign, k = (-1.0, k_w) if segment == 'swing' else (1.0, k_f)
    factor = accel_factors(k_w, k_f)[0 if segment == 'swing' else 1]
    peak = float(np.max(np.abs(qd6)))
    reason = 'no time in range'
    for T in np.arange(hi, lo - 1e-9, -lim['time_step']):
        T = round(float(T), 3)
        if factor * peak / T > lim['joint_acceleration']:
            return None, None, 'acceleration > limits.joint_acceleration'
        if segment == 'swing':
            if abs(qd6[LIFT]) * T / k < 0.05:
                return None, None, 'shoulder_lift travels < 0.05 rad (release trigger needs it)'
            if T <= k * ctx['latency']:
                return None, None, 'swing too short for the gripper latency (need T > vt_ratio * latency)'
        q_end = q_release + sign * qd6 * T / k
        reason = path_problem(ctx, q_release, q_end)
        if reason is None:
            return T, q_end, None
    return None, None, reason


# ---------------------------------------------------------------------------------------------------------------
# 7. Timing sensitivity: what if the gripper opens early/late, or the release speed is off?
# ---------------------------------------------------------------------------------------------------------------
# Opening dt early (dt < 0) releases the ball from the windup spline, dt late from the follow spline (section 6).
# The ball then flies from FK(q(dt)) with J(q(dt)) qdot(dt). We report the landing error (+ = too far) for
# +-10, +-25, +-50 ms and +-5 % release speed, and the SPREAD = max - min landing error over a whole jitter window
# [-J, +J] (the gripper opens somewhere in it). J = half a gripper control cycle: 50 ms at 10 Hz, 10 ms at 50 Hz
# (a MODEL taken from the mock gripper, see the docstring; not measured on the real gripper).
#
# Why the spread depends on the angle and on the swing profile (first order; sensitivity() checks it numerically):
# a free ball's landing point R does not change along its own flight path: moving the release point by v dt
# while the velocity changes by -g e_z dt leaves R unchanged. The arm however changes the ball velocity by
# a_tcp dt (the acceleration of the ball point on the arm). So opening dt late moves the landing point by
#     dR/d(dt) = dR/d(velocity) . (a_tcp + g e_z)
# Split the bracket along the ball velocity (tangential t) and across it (normal n):
#     dR/d(dt) = dR/dv * (a_t + g sin(alpha))          <- SPEED term
#              + (1/v) dR/dalpha * (a_n + g cos(alpha)) <- ANGLE term
# The maximum-range angle effect (section 4): at alpha* dR/dalpha = 0, so the ANGLE term vanishes, and the
# rotating arm's large normal (centripetal, v^2/r) acceleration does not matter. Our best designs always end up
# within a few degrees of alpha* (it is also the angle that needs the least speed for the distance), so this
# term stays below ~1 mm/ms. What is left is the SPEED term, dR/dv ~ 2 R / v (range grows ~v^2):
#   * g sin(alpha): released later, the ball has "missed" the deceleration gravity would have given it along
#     its path -> a FLATTER throw (small alpha) is less sensitive;
#   * a_t: the ball point is still accelerating at the release (vt_ratio 2 = constant acceleration ~ v/T)
#     -> opening EARLY gives a slower ball. Lower angles need less speed, so a_t is smaller too. After the
#     release the follow decelerates (a_t < 0) and partly cancels g sin(alpha): opening LATE costs much less.
# Result for the 1.5 m target (2026-12-17): the spread grows steadily with the angle (20 deg: 24 cm, 30 deg:
# 44 cm for +-50 ms); vt_ratio 1.5 (no joint acceleration at the release) lowers it further (20 deg: 18 cm).
# The flip side of flat throws: the ball arrives flatter (see 'arrives at' in the report): worse for a cup.


def state_at(d, dt):
    """Joint positions and velocities dt seconds after the planned release (negative = before)."""
    k_w, k_f = d.get('vt_ratio', (2.0, 2.0))
    r, v = d['release'], d['qd']
    if dt <= 0.0:
        T = d['T']
        tau = T + dt                                   # time since the windup pose
        D = v * T / k_w
        c2, c3 = (3 * D - v * T) / T ** 2, (v * T - 2 * D) / T ** 3
        return r - D + c2 * tau ** 2 + c3 * tau ** 3, 2 * c2 * tau + 3 * c3 * tau ** 2
    Tf = d['Tf']
    Df = v * Tf / k_f
    b2, b3 = (3 * Df - 2 * v * Tf) / Tf ** 2, (v * Tf - 2 * Df) / Tf ** 3
    return r + v * dt + b2 * dt ** 2 + b3 * dt ** 3, v + 2 * b2 * dt + 3 * b3 * dt ** 2


def ball_from(ctx, q, qdot6, scale=1.0):
    jac, p = planar_jacobian(ctx['arm'], q, ctx['plane'])
    vs, vz = jac @ (np.asarray(qdot6)[PLANAR] * scale)
    s0, z0 = ctx['plane'].sz(p)
    return s0, z0, float(vs), float(vz)


def miss(ctx, q, qdot6, scale=1.0):
    s0, z0, vs, vz = ball_from(ctx, q, qdot6, scale)
    hit = landing(s0, z0, vs, vz, ctx['height'])
    return None if hit is None else hit[0] - ctx['s_target']


def spread(ctx, d, window, samples=21):
    """max - min landing error when the gripper opens anywhere in [-window, +window] s."""
    errors = []
    for dt in np.linspace(-window, window, samples):
        m = miss(ctx, *state_at(d, dt))
        if m is None:
            return math.inf
        errors.append(m)
    return max(errors) - min(errors)


# throw_node's OLD release trigger (until 2026-12-17) compensated the gripper latency L assuming CONSTANT speed:
# it sent "open" when
#     q_lift(t) + qdot_lift(t) * L  reaches  q_lift(release)
# (q, qdot measured on /joint_states). But the arm is still ACCELERATING during the last L seconds of the swing,
# so it covers that distance in less than L: the gripper opened LATE by a fixed amount (systematic, same every
# throw), unlike the jitter. Mock check 2026-12-17 (20 deg design, L = 0.25 s): predicted +28.1 ms, throw_node
# measured RELEASE ERROR +28.78 ms (+ the usual ~0.7 ms timer delay).
# FIXED 2026-12-17: throw_node now triggers on its PLANNED spline (SwingPlan / ReleasePredictor in throw_node.py:
# open when the trajectory time reaches T - scaling * L); mock RELEASE ERROR after the fix +0.3 / +2.0 ms.
# This function stays to show what the old trigger would have done (report + tests).
def node_trigger_offset(ctx, d):
    """Seconds the gripper opens after the planned release with throw_node's constant-speed latency
    compensation (+ = late). 0 without latency."""
    lat = ctx['latency']
    if lat <= 0.0:
        return 0.0
    r, sign = d['release'][LIFT], math.copysign(1.0, d['qd'][LIFT])

    def f(t):
        q, qd = state_at(d, t)
        return sign * (q[LIFT] + qd[LIFT] * lat - r)

    lo, hi = -d['T'], 0.0                   # f(lo) < 0 (at the windup, at rest), f(0) = |v| L > 0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi + lat


def sensitivity(ctx, d):
    sens = {'timing': {}, 'speed': {}, 'spread': {}}
    for ms in ctx['sens']['timing_ms']:
        for dt in (-ms, ms):
            sens['timing'][dt] = miss(ctx, *state_at(d, dt / 1000.0))
    for f in (-ctx['sens']['speed_error'], ctx['sens']['speed_error']):
        sens['speed'][f] = miss(ctx, d['release'], d['qd'], 1.0 + f)
    for ms in ctx['sens']['timing_ms']:
        sens['spread'][ms] = spread(ctx, d, ms / 1000.0)
    vals = [m for m in sens['speed'].values() if m is not None]
    sens['speed_spread'] = max(vals) - min(vals) if len(vals) == 2 else math.inf
    # first-order decomposition at the release (see the comment above)
    eps = 1e-4

    def tool_velocity(dt):
        s0, z0, vs, vz = ball_from(ctx, *state_at(d, dt))
        return np.array([vs, vz])

    v0 = tool_velocity(0.0)
    t_hat = v0 / np.linalg.norm(v0)
    m0 = miss(ctx, *state_at(d, 0.0))
    sens['slope'] = {'early': (m0 - miss(ctx, *state_at(d, -eps))) / eps,
                     'late': (miss(ctx, *state_at(d, eps)) - m0) / eps}
    sens['a_t'] = {'early': float((v0 - tool_velocity(-eps)) @ t_hat / eps),
                   'late': float((tool_velocity(eps) - v0) @ t_hat / eps)}
    sens['g_sin'] = G * t_hat[1]
    sens['node_offset'] = node_trigger_offset(ctx, d)
    sens['node_offset_miss'] = miss(ctx, *state_at(d, sens['node_offset']))
    sens['alpha_star'] = max_range_angle(float(np.linalg.norm(v0)), d['z0'] - ctx['height'])
    return sens


# ---------------------------------------------------------------------------------------------------------------
# 8. Design: evaluate one release pose, search over shoulder_lift / elbow (one elbow branch), sweep the angle
# ---------------------------------------------------------------------------------------------------------------
def evaluate_release(ctx, q_r):
    """Release-pose part of a design: tool point, needed speed, joint velocities. dict with 'problem' if not ok."""
    plane, lim = ctx['plane'], ctx['limits']
    jac, p = planar_jacobian(ctx['arm'], q_r, plane)
    s0, z0 = plane.sz(p)
    d = {'release': np.array(q_r, dtype=float), 's0': s0, 'z0': z0, 'problem': None,
         'alpha': ctx['alpha'], 'vt_ratio': tuple(ctx['vt_ratio'])}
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
    elif float(np.max(np.abs(qd3))) > lim['node_max_joint_velocity']:
        d['problem'] = 'faster than limits.node_max_joint_velocity'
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
    fw, ff = accel_factors(*ctx['vt_ratio'])
    peak = float(np.max(np.abs(d['qd'])))
    d.update(T=T, Tf=Tf, windup=w, follow=f, accel=max(fw * peak / T, ff * peak / Tf))
    # Transfer moves pick -> windup and follow -> pick (rest-to-rest, peak speed 1.5 * distance / time): must be
    # clear too, and slow enough for throw_node's arm.max_joint_velocity of the reference params. With the
    # candle strategy each transfer is two rest-to-rest legs through the candle pose (section 10).
    pick, via = ctx['q_ref'], candle_pose(ctx, w)
    if via is None:
        routes = (('to_windup', [('pick -> windup', pick, w)]), ('to_pick', [('follow -> pick', f, pick)]))
    else:
        d['candle'] = via
        routes = (('to_windup', [('pick -> candle', pick, via), ('candle -> windup', via, w)]),
                  ('to_pick', [('follow -> candle', f, via), ('candle -> pick', via, pick)]))
    vmax = float(ctx['reference'].get('arm', {}).get('max_joint_velocity', 1.0))
    timing = ctx['reference']['timing']
    d['legs'] = []
    for key, legs in routes:
        total = 0.0
        for name, a, b in legs:
            # the ball point may be low only on legs that start or end at the pick (it is at the table there)
            why = path_problem(ctx, a, b, no_height=('tcp',) if 'pick' in name else ())
            if why:
                d['problem'] = f'{name}: {why}'
                return d
            needed = 1.5 * float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) / vmax
            t = math.ceil(needed * 2) / 2                              # round up to 0.5 s
            if len(legs) == 1:
                t = max(float(timing[key]), t)                        # never faster than the reference
            t = max(t, 1.0)
            d['legs'].append((name, np.asarray(a, dtype=float), np.asarray(b, dtype=float), t))
            total += t
        d[key] = total
    return d


def objective(ctx, d):
    """Ranking: 'spread' = landing spread for the configured gripper jitter; 'usage' = joint-speed use."""
    if ctx['objective'] == 'usage':
        return d['usage']
    return spread(ctx, d, ctx['sens']['jitter_ms'] / 1000.0)


def search(ctx, cfg):
    lifts = np.arange(*_range(cfg['search']['shoulder_lift']))
    elbows = np.arange(*_range(cfg['search']['elbow']))
    sign = branch_sign(ctx['branch'])
    if sign:
        elbows = elbows[elbows * sign > 0.02]          # only the chosen elbow branch (no flip)
    candidates, rejected = [], {}
    for lift in lifts:
        for elbow in elbows:
            # pan, wrist_1, wrist_2, wrist_3 from the REFERENCE pick (the taught pick may differ in wrist_1)
            q = ctx['q_ref_original'].copy()
            q[1], q[2] = lift, elbow
            d = evaluate_release(ctx, q)
            if d['problem']:
                rejected[d['problem']] = rejected.get(d['problem'], 0) + 1
            else:
                candidates.append(d)
    candidates.sort(key=lambda d: d['usage'])
    designs = []
    for d in candidates[:cfg['search'].get('max_complete', 400)]:
        complete_design(ctx, d)
        if d['problem']:
            key = d['problem'].split(' (')[0]
            rejected[key] = rejected.get(key, 0) + 1
            continue
        d['score'] = objective(ctx, d)
        designs.append(d)
    designs.sort(key=lambda d: d['score'])
    distinct = []
    for d in designs:                                  # list clearly different alternatives only
        if all(np.max(np.abs(d['release'] - o['release'])) >= 0.2 for o in distinct):
            distinct.append(d)
        if len(distinct) >= cfg['search']['top']:
            break
    return distinct, len(lifts) * len(elbows), rejected


def sweep_angles(ctx, cfg):
    """Best design per release angle. Returns a list of (angle_deg, design or None)."""
    lo, hi, step = (float(x) for x in cfg['sweep']['angle_deg'])
    rows = []
    for ang in np.arange(lo, hi + step / 2, step):
        ctx['alpha'] = math.radians(float(ang))
        designs, _, _ = search(ctx, cfg)
        d = designs[0] if designs else None
        if d is not None:
            d['sens'] = sensitivity(ctx, d)
        rows.append((float(ang), d))
        tag = 'no feasible design' if d is None else (
            f"{d['speed']:.2f} m/s, peak {d['usage']:.0%}, spread +-10 ms {d['sens']['spread'][10] * 100:5.1f} cm, "
            f"+-50 ms {d['sens']['spread'][50] * 100:5.1f} cm, +-5 % speed {d['sens']['speed_spread'] * 100:5.1f} cm")
        print(f'  {ang:5.1f} deg: {tag}', flush=True)
    return rows


def _range(spec):
    lo, hi, step = (float(x) for x in spec)
    return lo, hi + step / 2, step


# ---------------------------------------------------------------------------------------------------------------
# 10. Pick strategies: elbow-down pick on a stand vs elbow-up pick + elbow flip through a "candle" pose
# ---------------------------------------------------------------------------------------------------------------
# The fast throws need the elbow-down branch (section 3). Two ways to get there from a ball:
#   stand:  teach an elbow-down pick. At table height the elbow would be in the table, so the ball sits on a
#           stand (pick.raise). Every cycle stays in one branch.
#   candle: keep the current elbow-up pick (ball on the table) and flip the elbow every cycle through the
#           "candle" (arm pointing straight up: lift -90 deg, elbow 0, the stretched arm far above the table).
#           Each transfer becomes two rest-to-rest legs: pick -> candle -> windup and follow -> candle -> pick.
#           pick.candle = [lift, elbow, wrist_1]; wrist_1 null = halfway between the pick's and the windup's
#           wrist_1 (the wrist turn is split over both legs instead of added).
#           throw_node sends ONE move per transfer today; running this needs a via point there (not built yet).
# cycle_metrics() samples the whole cycle (transfers as straight joint-space lines, the swing on its splines)
# and reports what the two options cost:
#   * clearance: lowest elbow / wrist point over the cycle (joint AXES: the housings are ~0.06-0.08 m thicker);
#   * swept area: area in the throwing plane covered by the arm (shoulder -> ball point, drawn 0.12 m thick) over
#     the cycle, 1 cm raster. A plane projection: a proxy for how much space must be kept free, not a 3D volume;
#   * cycle time and the peak joint speed of every transfer leg (1.5 * distance / time).
LINK_RADIUS = 0.06          # m, half the drawn arm thickness for the swept area (UR10e links are ~0.12-0.15 m)


def candle_pose(ctx, windup):
    """Via pose for the candle strategy, or None for the stand strategy."""
    if ctx.get('strategy') != 'candle':
        return None
    lift, elbow, wrist_1 = ctx['candle_spec']
    q = np.array(ctx['q_ref'], dtype=float)
    q[1], q[2] = float(lift), float(elbow)
    q[3] = 0.5 * (ctx['q_ref'][3] + windup[3]) if wrist_1 is None else float(wrist_1)
    return q


def cycle_samples(ctx, d, n_leg=40, n_swing=60):
    """[(segment name, q), ...] over one cycle: transfers (straight joint lines) + swing (splines)."""
    out = []
    for name, a, b, _ in d['legs']:
        if name.endswith('-> pick'):
            continue                                        # the return trip is listed after the swing
        out += [(name, a + (b - a) * k / n_leg) for k in range(n_leg + 1)]
    out += [('swing', state_at(d, dt)[0]) for dt in np.linspace(-d['T'], d['Tf'], n_swing)]
    for name, a, b, _ in d['legs']:
        if name.endswith('-> pick') or name.startswith('follow'):
            if not name.startswith('pick'):
                out += [(name, a + (b - a) * k / n_leg) for k in range(n_leg + 1)]
    return out


def swept_mask(ctx, qs, cell=0.01, extent=((-1.6, 1.8), (-0.3, 2.0))):
    """Boolean raster (z rows, s columns) of the throwing plane covered by the arm in any of the poses qs."""
    (s0, s1), (z0, z1) = extent
    S, Z = np.meshgrid(np.arange(s0, s1, cell), np.arange(z0, z1, cell))
    mask = np.zeros(S.shape, dtype=bool)
    order = ['shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0', 'tcp']
    for q in qs:
        pts = ctx['arm'].points(q)
        xy = [np.array(ctx['plane'].sz(pts[n])) for n in order]
        for a, b in zip(xy, xy[1:]):
            ab = b - a
            L2 = float(ab @ ab)
            t = np.zeros(S.shape) if L2 < 1e-12 else np.clip(((S - a[0]) * ab[0] + (Z - a[1]) * ab[1]) / L2, 0, 1)
            mask |= (S - (a[0] + t * ab[0])) ** 2 + (Z - (a[1] + t * ab[1])) ** 2 <= LINK_RADIUS ** 2
    return mask, (S, Z), cell


def cycle_metrics(ctx, d):
    samples = cycle_samples(ctx, d)
    low = (math.inf, None, None)
    for name, q in samples:
        pts = ctx['arm'].points(q)
        for part in ('elbow', 'wrist_1', 'wrist_2', 'wrist_3'):
            z = ctx['plane'].sz(pts[part])[1]
            if z < low[0]:
                low = (z, part, name)
    pick_pts = ctx['arm'].points(ctx['q_ref'])
    mask, _, cell = swept_mask(ctx, [q for _, q in samples])
    transfers = [q for name, q in samples if name != 'swing']
    t_mask, _, _ = swept_mask(ctx, transfers)
    timing = ctx['reference']['timing']
    cycle = (float(timing['pick_wait']) + d['to_windup'] + float(timing['windup_hold']) + d['T'] + d['Tf']
             + d['to_pick'])
    legs = []
    for name, a, b, t in d['legs']:
        dq = np.abs(b - a)
        k = int(np.argmax(dq))
        legs.append((name, t, 1.5 * float(dq[k]) / t, JOINTS[k].replace('_joint', ''), float(dq[k])))
    return {'low': low, 'pick_elbow_z': ctx['plane'].sz(pick_pts['elbow'])[1],
            'pick_ball_z': ctx['plane'].sz(pick_pts['tcp'])[1], 'area': mask.sum() * cell ** 2,
            'transfer_area': t_mask.sum() * cell ** 2, 'cycle': cycle, 'legs': legs,
            'swing_peak': float(np.max(np.abs(d['qd']))), 'mask': mask}


def compare_strategies(cfg, config_dir, docs, plot=True):
    rows = []
    for strategy in ('stand', 'candle'):
        c = copy.deepcopy(cfg)
        c.setdefault('pick', {})['strategy'] = strategy
        ctx = make_context(c, config_dir)
        designs, _, rejected = search(ctx, c)
        if not designs:
            print(f'{strategy}: NO FEASIBLE DESIGN ({sorted(rejected.items(), key=lambda x: -x[1])[:3]})')
            continue
        d = designs[0]
        rows.append((strategy, ctx, d, cycle_metrics(ctx, d)))
    print(f"\nPick strategy comparison (release {cfg['release']['angle_deg']} deg, best design of each):")
    for strategy, ctx, d, m in rows:
        z, part, seg = m['low']
        print(f"\n  {strategy.upper()}: pick {fmt_pose(ctx['q_ref'])} ({ctx['pick_note']})")
        if d.get('candle') is not None:
            print(f"    candle pose      {fmt_pose(d['candle'])}")
        print(f"    ball at pick     {m['pick_ball_z']:+.2f} m, elbow axis at pick {m['pick_elbow_z']:+.2f} m above "
              f"the base plane")
        print(f"    lowest elbow/wrist axis over the cycle: {z:+.3f} m ({part}, {seg})")
        print(f"    swept area in the plane: {m['area']:.2f} m^2 (transfers alone {m['transfer_area']:.2f} m^2)")
        print(f"    release {fmt_pose(d['release'])}, {d['speed']:.2f} m/s, swing peak {m['swing_peak']:.2f} rad/s, "
              f"spread +-50 ms {spread(ctx, d, 0.05) * 100:.1f} cm")
        print(f"    cycle time {m['cycle']:.1f} s (to_windup {d['to_windup']:.1f} s, to_pick {d['to_pick']:.1f} s)")
        for name, t, v, joint, dq in m['legs']:
            print(f"      {name:18s} {t:4.1f} s, biggest turn {joint} {math.degrees(dq):5.0f} deg, peak "
                  f"{v:.2f} rad/s")
    if len(rows) == 2:
        (_, _, _, a), (_, _, _, b) = rows
        print(f"\n  candle - stand: cycle {b['cycle'] - a['cycle']:+.1f} s, swept area "
              f"{b['area'] - a['area']:+.2f} m^2, lowest elbow/wrist {b['low'][0] - a['low'][0]:+.3f} m")
    if plot and rows:
        plot_strategies(rows, os.path.join(docs, 'pick_strategy_compare.png'))
    return rows


def plot_strategies(rows, path):
    plt = _plt()
    if plt is None:
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(7 * len(rows), 6.5), sharey=True)
    axes = np.atleast_1d(axes)
    order = ['base', 'shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0', 'tcp']
    for ax, (strategy, ctx, d, m) in zip(axes, rows):
        _, (S, Z), cell = swept_mask(ctx, [ctx['q_ref']])
        ax.contourf(S, Z, m['mask'].astype(float), levels=[0.5, 1.5], colors=['tab:blue'], alpha=0.18)
        poses = [('pick', ctx['q_ref'], '0.55', '-')]
        if d.get('candle') is not None:
            poses.append(('candle', d['candle'], 'tab:green', '-'))
        poses += [('windup', d['windup'], '0.3', ':'), ('release', d['release'], 'k', '-')]
        for label, q, color, style in poses:
            pts = ctx['arm'].points(q)
            xy = np.array([ctx['plane'].sz(pts[n]) for n in order])
            ax.plot(xy[:, 0], xy[:, 1], style, color=color, marker='o', ms=3, lw=2, label=f'arm at {label}')
        ax.axhline(0.0, color='k', lw=1)
        ax.axhline(ctx['limits']['min_height'], color='k', lw=0.5, ls=':', label='min_height')
        if m['pick_ball_z'] > 0.05:
            s_b = ctx['plane'].sz(ctx['arm'].tcp(ctx['q_ref']))[0]
            hw = ctx['stand_half_width']
            ax.add_patch(plt.Rectangle((s_b - hw, 0), 2 * hw, m['pick_ball_z'] - 0.03, color='tab:brown',
                                       alpha=0.5, label='stand'))
        z, part, seg = m['low']
        ax.set_title(f"{strategy}: cycle {m['cycle']:.1f} s, swept {m['area']:.2f} m^2,\nlowest elbow/wrist axis "
                     f"{z:.2f} m ({part}, {seg})", fontsize=10)
        ax.set_xlabel('s: forward in the throwing plane [m]')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
    axes[0].set_ylabel('z: height above the base plane [m]')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'Plot: {os.path.relpath(path)}')


# ---------------------------------------------------------------------------------------------------------------
# 9. Output
# ---------------------------------------------------------------------------------------------------------------
def fmt_pose(q):
    return '[' + ', '.join(f'{x:.4f}' for x in q) + ']'


def cm(m):
    return 'never lands' if m is None or not math.isfinite(m) else f'{m * 100:+6.1f} cm'


LEG_TIMINGS = {'pick -> candle': 'to_candle', 'candle -> windup': 'candle_to_windup',
               'follow -> candle': 'follow_to_candle', 'candle -> pick': 'candle_to_pick'}


def design_timing(ctx, d):
    """throw_node timing.* for a design. With the candle stop: the four leg times replace to_windup, and to_pick
    stays the reference value (throw_node uses it only for the first move from wherever the arm stands)."""
    t = dict(ctx['reference']['timing'], swing=d['T'], follow=d['Tf'])
    if d.get('candle') is None:
        t.update(to_windup=d['to_windup'], to_pick=d['to_pick'])
    else:
        t.pop('to_windup', None)
        t.update({LEG_TIMINGS[name]: dur for name, _, _, dur in d['legs']})
    return {k: float(v) for k, v in t.items()}


def slowed(d, limit):
    """The same swing (same windup / release / follow poses and joint-space path), only slower: release
    velocities * k, swing and follow times / k, so that no swing joint exceeds 0.95 * limit. The ball then flies
    slower and lands SHORT: a motion test, not a throw."""
    k = min(1.0, 0.95 * limit / float(np.max(np.abs(d['qd']))))
    s = dict(d)
    s['T'] = math.ceil(d['T'] / k * 100) / 100                    # round the times UP to 10 ms ...
    s['Tf'] = math.ceil(d['Tf'] / k * 100) / 100
    s['qd'] = d['qd'] * d['T'] / s['T']                           # ... and keep v * T (the poses) unchanged
    s['slow_factor'] = d['T'] / s['T']
    return s


def yaml_block(ctx, d):
    lines = [
        f"    # --- tools/design_throw.py: target {ctx['distance']:.2f} m, height {ctx['height']:.2f} m, "
        f"release {math.degrees(d['alpha']):.1f} deg at {d['speed']:.2f} m/s ---",
        '    poses:',
        f"      pick:    {fmt_pose(ctx['q_ref'])}",
    ]
    if d.get('candle') is not None:
        lines.append(f"      candle:  {fmt_pose(d['candle'])}")
    lines += [
        f"      windup:  {fmt_pose(d['windup'])}",
        f"      release: {fmt_pose(d['release'])}",
        f"      follow:  {fmt_pose(d['follow'])}",
        '    swing:',
        '      release_velocity:',
    ]
    lines += [f'        {JOINTS[k]}: {d["qd"][k]:.4f}' for k in PLANAR]
    lines.append('    timing:')
    lines += [f'      {k}: {v:.2f}' for k, v in design_timing(ctx, d).items()]
    return '\n'.join(lines)


class _ParamsDumper(yaml.SafeDumper):
    """Lists inline ([a, b, c]) and dicts as blocks, like our hand-written params files."""


_ParamsDumper.add_representer(
    list, lambda dumper, data: dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True))


def params_file(ctx, d, max_joint_velocity=None):
    """Complete throw_node params dict: the reference file with the designed swing (pick, candle) put in, the
    node speed limit = max_joint_velocity (default limits.node_max_joint_velocity) and gripper.latency set to the
    design's latency."""
    params = copy.deepcopy(ctx['reference_file'])
    p = params['throw_node']['ros__parameters']
    rounded = {k: [round(float(x), 4) for x in d[k]] for k in ('windup', 'release', 'follow')}
    if ctx['pick_changed']:
        rounded['pick'] = [round(float(x), 4) for x in ctx['q_ref']]
    if d.get('candle') is not None:
        rounded['candle'] = [round(float(x), 4) for x in d['candle']]
    pick = rounded.get('pick', p['poses']['pick'])
    for name in ('candle', 'windup', 'release', 'follow'):     # pan / wrist_2 / wrist_3: EXACTLY the pick's
        if name in rounded:
            for k in (0, 4, 5):
                rounded[name][k] = pick[k]
    poses = {}
    for name in ('pick', 'candle', 'windup', 'release', 'follow'):      # keep the cycle order in the file
        if name in rounded or name in p['poses']:
            poses[name] = rounded.get(name, p['poses'].get(name))
    p['poses'] = poses
    p['swing']['release_velocity'] = {JOINTS[k]: float(round(d['qd'][k], 4)) for k in PLANAR}
    p['timing'] = design_timing(ctx, d)
    p['arm']['max_joint_velocity'] = float(max_joint_velocity or ctx['limits']['node_max_joint_velocity'])
    p['gripper']['latency'] = float(ctx['latency'])
    return params


def write_params(ctx, d, path, slow=False):
    """Write a throw_node params file. slow=True: the same swing time-stretched to the REFERENCE
    arm.max_joint_velocity (throw_lab.yaml: 1.0) for a first real run (see slowed())."""
    lim = ctx['limits']
    ref_limit = float(ctx['reference'].get('arm', {}).get('max_joint_velocity', 1.0))
    header = [
        f'# Generated by tools/design_throw.py from {os.path.relpath(ctx["reference_path"], PKG)} '
        f'(do not edit by hand: re-run the tool).',
    ]
    if slow:
        fast = d
        d = slowed(d, ref_limit)
        landed = miss(ctx, d['release'], d['qd'])
        header += [
            f"# SLOW MOTION TEST of the {math.degrees(fast['alpha']):.0f} deg throw: same poses and path as the fast "
            f"version, swing at {d['slow_factor']:.0%} speed",
            f"# (peak {float(np.max(np.abs(d['qd']))):.2f} rad/s <= arm.max_joint_velocity {ref_limit}). The ball "
            f"flies at ~{fast['speed'] * d['slow_factor']:.2f} m/s and lands "
            f"{'nowhere near' if landed is None else f'{-landed:.2f} m SHORT of'} the target: NOT a real throw.",
            '# Use it first: low pendant slider, no ball, then with a ball. Lab supervisor present.',
        ]
        limit = ref_limit
    else:
        header += [
            f"# FAST throw: target {ctx['distance']:.2f} m / height {ctx['height']:.2f} m, release "
            f"{math.degrees(d['alpha']):.1f} deg at {d['speed']:.2f} m/s, elbow branch {ctx['branch']}.",
            f"# arm.max_joint_velocity {lim['node_max_joint_velocity']} (swing peak "
            f"{float(np.max(np.abs(d['qd']))):.2f} rad/s). Only works at 100 % speed slider (the slider scales "
            f"every velocity).",
        ]
        limit = None
    header += [
        f'# Transfer moves are timed for {ref_limit} rad/s.',
        f"# gripper.latency {ctx['latency']} s = PRELIMINARY: mean of only 5 real opens at 10 Hz (2026-12-16). "
        f"Measure >= 20 pairs, then update.",
        "# Use ONLY with the lab supervisor's OK: check_throw with this file -> simulation -> real robot.",
    ]
    if d.get('candle') is not None:
        header.append('# Pick = the current elbow-up pick; the transfers stop at poses.candle (arm straight up, '
                      '~1.7 m high: check the ceiling) to flip the elbow high above the table.')
    if ctx['pick_changed']:
        elbow_z = ctx['plane'].sz(ctx['arm'].points(ctx['q_ref'])['elbow'])[1]
        header.append(f'# NEW PICK POSE (elbow branch {ctx["branch"]}, {ctx["pick_note"]}): teach/verify it on the '
                      f'pendant before the first run.')
        header.append(f'# Elbow AXIS at the pick only {elbow_z:.2f} m above the table (housing ~0.07 m thick): '
                      f'compare with the candle strategy (--pick-strategy compare, README).')
    with open(path, 'w') as f:
        f.write('\n'.join(header) + '\n')
        yaml.dump(params_file(ctx, d, limit), f, Dumper=_ParamsDumper, sort_keys=False, default_flow_style=False)
    print(f'\nWrote {os.path.abspath(path)}' + (f' (slow: {d["slow_factor"]:.0%} speed)' if slow else ''))


def report(ctx, d):
    deg = math.degrees
    lim = ctx['limits']
    s0, z0 = d['s0'], d['z0']
    t_f = (ctx['s_target'] - s0) / (d['speed'] * math.cos(d['alpha']))
    apex = z0 + max(0.0, d['v_vec'][1]) ** 2 / (2 * G)
    print(f"Release pose      {fmt_pose(d['release'])}")
    print(f'  ball point      s = {s0:+.3f} m (forward), z = {z0:+.3f} m (height)')
    vz_end = d['v_vec'][1] - G * t_f
    print(f"  ball            {d['speed']:.2f} m/s at {deg(d['alpha']):.1f} deg, flight {t_f:.2f} s, "
          f'highest point {apex:.2f} m, arrives at {deg(math.atan2(-vz_end, d["v_vec"][0])):.0f} deg downwards')
    print('  joint speeds    ' + ', '.join(
        f"{JOINTS[k].replace('_joint', '')} {d['qd'][k]:+.3f} rad/s "
        f"({abs(d['qd'][k]) / lim['joint_velocity'][k]:.0%} of limit)" for k in PLANAR))
    print(f"Swing             windup -> release {d['T']:.2f} s, release -> follow {d['Tf']:.2f} s "
          f"(vt_ratio {d['vt_ratio'][0]}/{d['vt_ratio'][1]}), peak joint acceleration {d['accel']:.2f} rad/s^2")
    print(f"  windup          {fmt_pose(d['windup'])}")
    print(f"  follow          {fmt_pose(d['follow'])}")
    print('Transfer moves    ' + ', '.join(f'{name} {dur:.1f} s' for name, _, _, dur in d['legs'])
          + ' (each rest-to-rest, slow enough for arm.max_joint_velocity of the reference params; paths clear)')
    if d.get('candle') is not None:
        print(f"  candle stop     {fmt_pose(d['candle'])} (arm straight up: elbow flips high above the table)")
    print(f"Pick to teach     {fmt_pose(ctx['q_ref'])}  (elbow branch {ctx['branch']}: {ctx['pick_note']})")
    if ctx['pick_changed']:
        ref = ctx['q_ref_original']
        print(f"  differs from the reference pick {fmt_pose(ref)}: lift {ctx['q_ref'][1] - ref[1]:+.3f}, elbow "
              f"{ctx['q_ref'][2] - ref[2]:+.3f}, wrist_1 {ctx['q_ref'][3] - ref[3]:+.3f} rad; same pan/wrist_2/"
              f"wrist_3 and the same gripper orientation")
    peak = float(np.max(np.abs(d['qd'])))
    node_limit = ctx['reference'].get('arm', {}).get('max_joint_velocity')
    if node_limit is not None and peak > node_limit:
        print(f'  NOTE: peak joint speed {peak:.2f} rad/s > arm.max_joint_velocity {node_limit} of the reference '
              f'params: use a separate params file with the higher limit (--out-yaml), lab supervisor decides.')
    s = d.get('sens') or sensitivity(ctx, d)
    d['sens'] = s
    print('Timing sensitivity (landing error along the throw, + = too far):')
    for ms in ctx['sens']['timing_ms']:
        print(f"  gripper opens -/+{ms:2d} ms: {cm(s['timing'][-ms])} / {cm(s['timing'][ms])}   "
              f"spread over [-{ms}, +{ms}] ms: {s['spread'][ms] * 100:5.1f} cm")
    e = ctx['sens']['speed_error']
    print(f"  release speed -/+{e:.0%}:  {cm(s['speed'][-e])} / {cm(s['speed'][e])}   spread "
          f"{s['speed_spread'] * 100:5.1f} cm")
    print(f"  gripper rate (MODEL jitter = +-half cycle) 10 Hz +-50 ms: spread "
          f"{s['spread'].get(50, math.nan) * 100:.1f} cm;  "
          f"50 Hz (+-10 ms): {s['spread'].get(10, math.nan) * 100:.1f} cm")
    print(f"  why (first order): landing moves {s['slope']['early']:+.1f} mm per ms when opening early, "
          f"{s['slope']['late']:+.1f} mm/ms late. Tangential acceleration of the ball point "
          f"{s['a_t']['early']:+.1f} m/s^2 before / {s['a_t']['late']:+.1f} after the release, plus "
          f"g sin(alpha) = {s['g_sin']:+.1f}; max-range angle for this speed and height "
          f"{deg(s['alpha_star']):.1f} deg")
    print(f"  throw_node trigger: uses the planned spline (since 2026-12-17) -> no systematic offset; the OLD "
          f"constant-speed compensation would open {s['node_offset'] * 1000:+.1f} ms late -> "
          f"{cm(s['node_offset_miss'])}")
    for k in (0.9, 0.5):
        print(f"  speed slider {k:4.0%}: {cm(miss(ctx, d['release'], d['qd'], k))}  (throws only work at 100 %)")


def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print('(matplotlib not installed: no plots)')
        return None


def plot_design(ctx, d, path, title):
    plt = _plt()
    if plt is None:
        return
    plane, arm = ctx['plane'], ctx['arm']
    fig, ax = plt.subplots(figsize=(11, 6.5))
    order = ['base', 'shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0', 'tcp']

    def stick(q, style, color, label, lw=2):
        pts = arm.points(q)
        xy = np.array([plane.sz(pts[n]) for n in order])
        ax.plot(xy[:, 0], xy[:, 1], style, color=color, marker='o', ms=3, lw=lw, label=label)

    stick(ctx['q_ref'], '-', '0.75', 'arm at pick', lw=1.5)
    for name, style in (('windup', ':'), ('release', '-'), ('follow', '--')):
        stick(d[name], style, '0.3', f'arm at {name}')
    path_pts = [plane.sz(arm.tcp(state_at(d, dt)[0])) for dt in np.linspace(-d['T'], d['Tf'], 80)]
    ax.plot(*np.array(path_pts).T, color='tab:blue', lw=1, label='ball point during swing')

    def flight(q, qdot, scale=1.0):
        s0, z0, vs, vz = ball_from(ctx, q, qdot, scale)
        hit = landing(s0, z0, vs, vz, ctx['height'])
        t = np.linspace(0, hit[1] if hit else 1.0, 60)
        return s0 + vs * t, z0 + vz * t - G * t * t / 2

    ax.plot(*flight(d['release'], d['qd']), color='tab:red', lw=2, label='ball (planned)')
    for dt, c in ((-0.05, 'tab:orange'), (0.05, 'tab:purple')):
        ax.plot(*flight(*state_at(d, dt)), color=c, lw=1, ls='--', label=f'gripper opens {dt * 1000:+.0f} ms')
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
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'Plot: {os.path.relpath(path)}')


def plot_sensitivity(ctx, d, path, title):
    plt = _plt()
    if plt is None:
        return
    dts = np.linspace(-0.06, 0.06, 121)
    errs = [miss(ctx, *state_at(d, dt)) for dt in dts]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(-50, 50, color='tab:red', alpha=0.08, label='model jitter, 10 Hz gripper (+-50 ms)')
    ax.axvspan(-10, 10, color='tab:green', alpha=0.2, label='model jitter, 50 Hz gripper (+-10 ms)')
    ax.plot(dts * 1000, np.array(errs, dtype=float) * 100, color='k', lw=2, label='landing error')
    for f, c in ((-ctx['sens']['speed_error'], 'tab:blue'), (ctx['sens']['speed_error'], 'tab:orange')):
        m = miss(ctx, d['release'], d['qd'], 1 + f)
        if m is not None:
            ax.axhline(m * 100, color=c, ls=':', label=f'release speed {f:+.0%}')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('gripper opens late (+) / early (-) [ms]')
    ax.set_ylabel('landing error along the throw [cm]')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'Plot: {os.path.relpath(path)}')


def plot_sweep(rows, path, title):
    plt = _plt()
    if plt is None:
        return
    ok = [(a, d) for a, d in rows if d is not None]
    if not ok:
        return
    ang = [a for a, _ in ok]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ang, [d['sens']['spread'][50] * 100 for _, d in ok], 'o-', color='tab:red',
            label='spread, +-50 ms (model: 10 Hz gripper)')
    ax.plot(ang, [d['sens']['spread'][25] * 100 for _, d in ok], 'o-', color='tab:orange',
            label='spread, +-25 ms (model: 20 Hz gripper)')
    ax.plot(ang, [d['sens']['spread'][10] * 100 for _, d in ok], 'o-', color='tab:green',
            label='spread, +-10 ms (model: 50 Hz gripper)')
    ax.plot(ang, [d['sens']['speed_spread'] * 100 for _, d in ok], 's--', color='tab:blue',
            label='spread, release speed +-5 %')
    first = True
    for a, d in rows:
        if d is None:
            ax.axvspan(a - 1, a + 1, color='0.85', label='no feasible design' if first else None)
            first = False
    ax.set_xlabel('release angle [deg]')
    ax.set_ylabel('landing spread [cm]')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'Plot: {os.path.relpath(path)}')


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
    q_pick = np.array(ref['poses']['pick'], dtype=float)
    plane = Plane(arm, q_pick)
    distance, height = float(cfg['target']['distance']), float(cfg['target']['height'])
    if distance <= abs(plane.e):
        raise SystemExit(f'target distance {distance} m must be larger than the plane offset {abs(plane.e):.3f} m')
    limits = dict(cfg['limits'])
    limits['joint_velocity'] = [float(x) for x in limits['joint_velocity']]
    limits.setdefault('node_max_joint_velocity', max(limits['joint_velocity']))
    sens = {'timing_ms': [10, 25, 50], 'speed_error': 0.05, 'jitter_ms': 50}
    sens.update(cfg.get('sensitivity', {}))
    ctx = {
        'arm': arm, 'plane': plane, 'q_ref': q_pick.copy(), 'q_ref_original': q_pick, 'reference': ref,
        'reference_file': ref_file, 'reference_path': ref_path, 'distance': distance, 'height': height,
        's_target': math.sqrt(distance ** 2 - plane.e ** 2),
        'alpha': math.radians(float(cfg['release']['angle_deg'])), 'limits': limits,
        'min_flight': float(cfg['release'].get('min_flight_distance', 0.0)),
        'mode': cfg['search']['velocity_mode'], 'branch': cfg['search'].get('elbow_branch', 'any'),
        'objective': cfg['search'].get('objective', 'spread'), 'sens': sens,
        'vt_ratio': tuple(float(k) for k in cfg.get('swing', {}).get('vt_ratio', (2.0, 2.0))),
        'latency': max(float(cfg.get('gripper_latency', 0.0)), float(ref.get('gripper', {}).get('latency', 0.0))),
    }
    if not all(1.5 <= k <= 3.0 for k in ctx['vt_ratio']):
        raise SystemExit('swing.vt_ratio must lie in [1.5, 3] (throw_node overshoot / peak-speed rule)')
    pick_cfg = cfg.get('pick', {})
    ctx['stand'], ctx['stand_half_width'] = None, float(pick_cfg.get('stand_half_width', 0.05))
    ctx['min_elbow_bend'] = float(pick_cfg.get('min_elbow_bend', 1.0))
    ctx['strategy'] = pick_cfg.get('strategy', 'stand')
    ctx['candle_spec'] = pick_cfg.get('candle', [-math.pi / 2, 0.0, None])
    other_branch = branch_sign(ctx['branch']) * q_pick[ELBOW] < 0
    if ctx['strategy'] == 'candle' and other_branch:
        pick, raised, note = q_pick.copy(), 0.0, 'reference pick kept, elbow flips through the candle pose'
    else:
        if ctx['strategy'] == 'candle':
            ctx['strategy'] = 'stand'                  # same branch: nothing to flip, no candle needed
        pick, raised, note = choose_pick(ctx, ctx['branch'], pick_cfg.get('raise', [0.0, 0.6, 0.02]),
                                         pick_cfg.get('shift', [-0.4, 0.6, 0.05]))
    if pick is None:
        raise SystemExit(f'elbow branch {ctx["branch"]}: {note}')
    ctx.update(q_ref=pick, pick_raise=raised, pick_note=note,
               pick_changed=bool(np.max(np.abs(pick - q_pick)) > 1e-9))
    return ctx


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    simple = {('target', 'distance'): args.distance, ('target', 'height'): args.height,
              ('release', 'angle_deg'): args.angle, ('release', 'pose'): args.release_pose,
              ('release', 'min_flight_distance'): args.min_flight, ('search', 'velocity_mode'): args.mode,
              ('search', 'elbow_branch'): args.branch, ('search', 'objective'): args.objective}
    for (section, key), value in simple.items():
        if value is not None:
            cfg.setdefault(section, {})[key] = value
    if args.pick_strategy in ('stand', 'candle'):
        cfg.setdefault('pick', {})['strategy'] = args.pick_strategy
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
    if args.vt_ratio is not None:
        cfg.setdefault('swing', {})['vt_ratio'] = args.vt_ratio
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
    ap.add_argument('--sweep', action='store_true', help='also search the release angle (sweep.angle_deg)')
    ap.add_argument('--min-flight', type=float, help='m, minimum horizontal flight distance of the ball')
    ap.add_argument('--release-pose', type=float, nargs=6, metavar='Q', help='fixed release pose (no search)')
    ap.add_argument('--branch', choices=['positive', 'negative', 'any'], help='elbow branch (pick and throw)')
    ap.add_argument('--objective', choices=['spread', 'usage'], help='how to rank designs')
    ap.add_argument('--pick-strategy', choices=['stand', 'candle', 'compare'],
                    help='elbow-down pick on a stand, or elbow-up pick + candle flip; compare = both (section 10)')
    ap.add_argument('--mode', choices=['minmax', 'lift_elbow', 'pinv'], help='joint velocity choice')
    ap.add_argument('--vt-ratio', type=float, nargs=2, metavar=('SWING', 'FOLLOW'),
                    help='v*T/distance of the swing and follow splines, each in [1.5, 3] (default 2 2)')
    ap.add_argument('--tcp-offset', type=float, help='m, ball point along tool0 z')
    ap.add_argument('--kinematics', help='calibration YAML of THIS robot (ur_calibration output)')
    ap.add_argument('--reference', help='throw_node params file to start from (default from the config)')
    ap.add_argument('--swing-time', type=float, help='s, fix windup -> release time')
    ap.add_argument('--follow-time', type=float, help='s, fix release -> follow time')
    ap.add_argument('--docs', default=DEFAULT_DOCS, help='folder for the plots (default: docs/ of the package)')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--out-yaml', help='also write a COMPLETE throw_node params file with this design')
    ap.add_argument('--out-yaml-slow', help='also write the same swing slowed down to the reference '
                    'arm.max_joint_velocity (first real run: motion test, the ball lands short)')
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
    if args.pick_strategy == 'compare':
        if not args.no_plot:
            os.makedirs(args.docs, exist_ok=True)
        rows = compare_strategies(cfg, os.path.dirname(os.path.abspath(args.config)), args.docs,
                                  plot=not args.no_plot)
        return 0 if rows else 1

    target_xyz = plane.to_base(ctx['s_target'], ctx['height'])
    print(f"Kinematics: {ctx['arm'].source}; ball point {ctx['arm'].tcp_offset} m from tool0")
    print(f"Throwing plane from the pick pose of {os.path.relpath(ctx['reference_path'])}: offset {plane.e:+.3f} m "
          f"from the base axis; target {ctx['distance']:.2f} m from the base axis = s {ctx['s_target']:.3f} m in "
          f"the plane, base frame xyz ({target_xyz[0]:+.3f}, {target_xyz[1]:+.3f}, {target_xyz[2]:+.3f}) m")
    print(f"Elbow branch {ctx['branch']} (pick: {ctx['pick_note']}), min flight {ctx['min_flight']} m, velocity "
          f"mode {ctx['mode']}, swing profile vt_ratio {ctx['vt_ratio']}, gripper latency {ctx['latency']} s, "
          f"ranking by {ctx['objective']}"
          + (f" (jitter +-{ctx['sens']['jitter_ms']} ms)" if ctx['objective'] == 'spread' else '') + '\n')

    rows = None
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
    elif args.sweep:
        print('Angle sweep (best design per angle, ranked by ' + ctx['objective'] + '):')
        rows = sweep_angles(ctx, cfg)
        ok = [(a, x) for a, x in rows if x is not None]
        if not ok:
            print('NO FEASIBLE DESIGN at any angle.')
            return 1
        best_angle, d = min(ok, key=lambda r: r[1]['score'])
        ctx['alpha'] = math.radians(best_angle)
        print(f'\nBest angle for jitter +-{ctx["sens"]["jitter_ms"]} ms: {best_angle:.1f} deg\n')
    else:
        designs, tried, rejected = search(ctx, cfg)
        print(f'Searched {tried} release poses (shoulder_lift x elbow, elbow branch {ctx["branch"]}).')
        if not designs:
            print('NO FEASIBLE DESIGN. Most common reasons:')
            for why, n in sorted(rejected.items(), key=lambda x: -x[1])[:6]:
                print(f'  {n:6d}  {why}')
            return 1
        print(f'Best designs (ranked by {ctx["objective"]}):')
        for i, o in enumerate(designs):
            print(f"  {i + 1}. release lift {o['release'][1]:+.2f} elbow {o['release'][2]:+.2f}: "
                  f"{o['speed']:.2f} m/s, peak {o['usage']:.0%} of limit, swing {o['T']:.2f} s, "
                  f"follow {o['Tf']:.2f} s, score {o['score'] * (100 if ctx['objective'] == 'spread' else 1):.2f}")
        print()
        d = designs[0]

    report(ctx, d)
    landed = miss(ctx, d['release'], d['qd'])
    print(f'Consistency check: simulated release lands {landed * 1000:+.1f} mm from the target\n')
    print('Block for a throw_node params file (under ros__parameters, replacing those sections):')
    print(yaml_block(ctx, d))
    if args.out_yaml:
        write_params(ctx, d, args.out_yaml)
    if args.out_yaml_slow:
        write_params(ctx, d, args.out_yaml_slow, slow=True)
    if not args.no_plot:
        os.makedirs(args.docs, exist_ok=True)
        tag = f"{ctx['branch']}_{math.degrees(d['alpha']):.0f}deg"
        title = (f"Target {ctx['distance']} m / {ctx['height']} m, elbow {ctx['branch']}, release "
                 f"{math.degrees(d['alpha']):.1f} deg at {d['speed']:.2f} m/s\nswing {d['T']:.2f} s, "
                 f"follow {d['Tf']:.2f} s, vt_ratio {d['vt_ratio'][0]}/{d['vt_ratio'][1]}")
        plot_design(ctx, d, os.path.join(args.docs, f'throw_design_{tag}.png'), title)
        plot_sensitivity(ctx, d, os.path.join(args.docs, f'throw_timing_{tag}.png'), title)
        if rows:
            plot_sweep(rows, os.path.join(args.docs, f'throw_angle_sweep_{ctx["branch"]}.png'),
                       f"Landing spread vs release angle (best design per angle)\ntarget {ctx['distance']} m, "
                       f"elbow {ctx['branch']}, vt_ratio {ctx['vt_ratio'][0]}/{ctx['vt_ratio'][1]}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

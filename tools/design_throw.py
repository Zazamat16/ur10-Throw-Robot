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
  7. the pick pose to teach when the throw uses the other elbow branch than the current pick, or (default) the
     low FLIP pose the elbow changes sign at on every transfer
  8. the CELL LIMITS for every move, on the interpolated trajectory and for every point of the housings (3D
     envelope throw_robot/arm_geometry.py, the same code check_throw / throw_node use): highest point below the
     reference params' safety.max_height (ceiling 1.75 m - 0.20 m), shoulder_pan inside safety.pan_range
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
  * the only obstacles it knows are the base plane (min_height), a wall behind the robot (max_behind), the
    upper arm (min_self_distance), the ceiling (safety.max_height, 3D) and the allowed pan range: NOT the rest of
    the real cell. The simulation and a slow real run stay mandatory.
"""
import argparse
import copy
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the package root
from throw_robot.arm_geometry import (ArmGeometry, hermite_samples, LABEL, line_samples,  # noqa: E402
                                      pan_problem, REACH_PARTS, STEP)

G = 9.81                     # m/s^2
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
PLANAR = [1, 2, 3]           # shoulder_lift, elbow, wrist_1: the only joints throw_node may move in the swing
LIFT, ELBOW, WRIST1 = 1, 2, 3
MIN_TRIGGER_TRAVEL = 0.05     # rad, = throw_node: the trigger joint must travel this far windup -> release
TRIGGER_MARGIN = 0.1          # s: the open command goes out >= this long after the swing starts (section 6)


def trigger_index(windup, release):
    """= throw_node.trigger_joint(): the joint whose position triggers the release. shoulder_lift if it travels
    >= 0.05 rad, else the swing joint (lift / elbow / wrist_1) that travels the most (a toss)."""
    travel = np.abs(np.asarray(release, dtype=float) - np.asarray(windup, dtype=float))
    if travel[LIFT] >= MIN_TRIGGER_TRAVEL:
        return LIFT
    return PLANAR[int(np.argmax(travel[PLANAR]))]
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

    def frames_batch(self, Q):
        """frames() for n poses at once: (axis_frames (n, 6, 4, 4), tool0 (n, 4, 4)). Same chain, numpy-batched
        (the toss search screens ~10^5 release poses)."""
        Q = np.atleast_2d(np.asarray(Q, dtype=float))
        n = len(Q)

        def rz(theta):
            m = np.zeros((n, 4, 4))
            c, s = np.cos(theta), np.sin(theta)
            m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c, -s, s, c
            m[:, 2, 2] = m[:, 3, 3] = 1.0
            return m

        t = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        axes = []
        if self.origins is None:
            for i in range(6):
                axes.append(t)
                const = (trans(0.0, 0.0, UR10E_DH['d'][i]) @ trans(UR10E_DH['a'][i], 0.0, 0.0)
                         @ rot_x(UR10E_DH['alpha'][i]))
                t = t @ rz(Q[:, i]) @ const
            return np.stack(axes, axis=1), t
        for i, origin in enumerate(self.origins):
            t = t @ origin
            axes.append(t)
            t = t @ rz(Q[:, i])
        return np.stack(axes, axis=1), t @ WRIST3_TO_TOOL0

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


def planar_jacobian_batch(arm, Q, plane):
    """planar_jacobian() for n poses: J (n, 2, 3), ball point s0, z0 (n,), gripper axis (tool0 z) in plane
    coordinates (n, 2)."""
    A, T0 = arm.frames_batch(Q)
    p = T0[:, :3, 2] * arm.tcp_offset + T0[:, :3, 3]
    jac = np.zeros((len(p), 2, 3))
    for c, k in enumerate(PLANAR):
        v = np.cross(A[:, k, :3, 2], p - A[:, k, :3, 3])
        jac[:, 0, c], jac[:, 1, c] = v @ plane.u, v[:, 2]
    axis = np.stack([T0[:, :3, 2] @ plane.u, T0[:, 2, 2]], axis=1)
    return jac, p @ plane.u, p[:, 2], axis


def release_speed_batch(ds, dz, alpha):
    """release_speed() for arrays (alpha scalar or array); NaN where the target can't be hit descending."""
    ds, dz, alpha = np.broadcast_arrays(np.asarray(ds, float), np.asarray(dz, float), np.asarray(alpha, float))
    c = np.cos(alpha)
    denom = 2.0 * c ** 2 * (ds * np.tan(alpha) - dz)
    ok = (ds > 0.0) & (denom > 0.0) & (c > 0.05)
    v = np.full(ds.shape, np.nan)
    v[ok] = np.sqrt(G * ds[ok] ** 2 / denom[ok])
    with np.errstate(invalid='ignore', divide='ignore'):
        rising = v * np.sin(alpha) - G * ds / (v * c) > 1e-12      # still going up at the target: useless
    v[rising] = np.nan
    return v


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
# wall behind and the upper arm, and that keeps the release trigger working: the trigger joint (shoulder_lift,
# or for a toss the swing joint that travels most) must travel >= 0.05 rad, and the open command (sent `latency`
# before the release on the PLANNED spline) must come after the arm has started moving: T > latency + 0.1 s.
# (Until 2026-12-17 the rule was T > k * latency, from the old constant-speed trigger whose open POSITION
# release - qd * latency had to lie after the windup. throw_node itself only refuses latency >= T.)
def accel_factors(k_w, k_f):
    """Largest |joint acceleration| as a multiple of |qd|/T (windup) and |qd|/T_f (follow)."""
    return max(abs(2 * (3 / k_w - 1)), abs(4 - 6 / k_w)), max(abs(6 / k_f - 4), abs(2 - 6 / k_f))


def pose_problem(ctx, q, no_height=()):
    """None if the pose is fine, else a short reason. no_height: points exempt from min_height (the ball point
    on the transfer moves: at pick it is down at the table on purpose)."""
    for i, (lo, hi) in enumerate(POSITION_LIMITS):
        if not lo <= q[i] <= hi:
            return f'{JOINTS[i]} outside its limits'
    sign = branch_sign(ctx.get('branch'))
    if ctx.get('min_elbow') is not None and (q[ELBOW] * sign if sign else abs(q[ELBOW])) < ctx['min_elbow']:
        return 'elbow too straight (toss.min_elbow: keep away from the stretched-arm singularity)'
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
    def stop(why):                     # shorter times can't help any more: report why the longer ones failed
        return None, None, why if reason == 'no time in range' else f'{reason} (every longer time); {why}'

    if ctx.get('toss', {}).get('swing', 'shortest') == 'shortest' and ctx.get('style') == 'toss':
        # reach and toss: the SHORTEST time the acceleration limit and the trigger allow = the smallest windup /
        # follow motion (a toss, not a big swing). Longer times only if the short path is blocked.
        for T in np.arange(lo, hi + 1e-9, lim['time_step']):
            T = round(float(T), 3)
            if factor * peak / T > lim['joint_acceleration']:
                reason = 'acceleration > limits.joint_acceleration'
                continue
            if segment == 'swing' and (float(np.max(np.abs(qd6[PLANAR]))) * T / k < MIN_TRIGGER_TRAVEL
                                       or T <= ctx['latency'] + TRIGGER_MARGIN):
                reason = 'swing too short for the release trigger / gripper latency'
                continue
            q_end = q_release + sign * qd6 * T / k
            reason = path_problem(ctx, q_release, q_end)
            if reason is None:
                return T, q_end, None
        return None, None, reason

    for T in np.arange(hi, lo - 1e-9, -lim['time_step']):
        T = round(float(T), 3)
        if factor * peak / T > lim['joint_acceleration']:
            return stop('acceleration > limits.joint_acceleration')
        if segment == 'swing':
            if float(np.max(np.abs(qd6[PLANAR]))) * T / k < MIN_TRIGGER_TRAVEL:
                return stop('no swing joint travels >= 0.05 rad (the release trigger needs one)')
            if T <= ctx['latency'] + TRIGGER_MARGIN:
                return stop('swing too short for the gripper latency (need T > latency + 0.1 s)')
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
    windup = d['windup'] if 'windup' in d else state_at(d, -d['T'])[0]
    k = trigger_index(windup, d['release'])
    r, sign = d['release'][k], math.copysign(1.0, d['qd'][k])

    def f(t):
        q, qd = state_at(d, t)
        return sign * (q[k] + qd[k] * lat - r)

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


def swing_moves(ctx, d, step=STEP):
    """The swing as the controller will run it: windup -> release (Hermite, release velocity) -> follow."""
    z = np.zeros(6)
    return [('windup -> release (swing)', hermite_samples(d['windup'], z, d['release'], d['qd'], d['T'], step)),
            ('release -> follow', hermite_samples(d['release'], d['qd'], d['follow'], z, d['Tf'], step))]


COARSE_STEP = 0.03          # rad: first pass; the fine STEP only where the coarse result is not clear-cut


def adaptive_extremes(ctx, make, low_parts=REACH_PARTS, low_limit=None):
    """extremes() of the samples make(step) returns: first coarse (its larger resolution bound included), the fine
    STEP only if a limit (max_height, low_limit) lies inside the coarse uncertainty. Same verdict as the fine check,
    ~10x faster for clear cases."""
    g = ctx['geometry']
    e = g.extremes(make(COARSE_STEP), low_parts)
    hi_unsure = e['high'] > ctx['max_height'] >= e['high'] - 2 * e['res']
    lo_unsure = low_limit is not None and e['low'] < low_limit <= e['low'] + 2 * e['res']
    return g.extremes(make(STEP), low_parts) if hi_unsure or lo_unsure else e


def ceiling_problem(ctx, what, samples):
    """samples: (n, 6) array, or a function step -> samples (then checked coarse first)."""
    e = (adaptive_extremes(ctx, samples) if callable(samples) else ctx['geometry'].extremes(samples))
    samples = samples(COARSE_STEP) if callable(samples) else samples
    if e['high'] > ctx['max_height']:
        return f"{what}: {LABEL[e['high_part']]} {e['high']:.2f} m above max_height {ctx['max_height']}"
    for q in (samples[0], samples[-1]):
        problem = pan_problem(q, ctx['pan_range'], what)
        if problem:
            return problem
    return None


def complete_design(ctx, d, transfers=True):
    """Add windup/follow poses and times (+ the transfer moves unless transfers=False).
    Sets d['problem'] if no feasible timing exists."""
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
    for k, (what, _) in enumerate(swing_moves(ctx, d, COARSE_STEP)):   # ceiling along the real (spline) swing
        why = ceiling_problem(ctx, what, lambda step, k=k: swing_moves(ctx, d, step)[k][1])
        if why:
            d['problem'] = f'swing above max_height ({why})'
            return d
    if ctx.get('swing_clearance') is not None:        # toss: housings near the table, checked in 3D
        low = min(ctx['geometry'].extremes(S)['low'] for _, S in swing_moves(ctx, d, COARSE_STEP))
        if low < ctx['swing_clearance']:
            d['problem'] = 'swing: forearm..ball below toss.min_clearance above the table'
            return d
    if transfers:
        add_transfers(ctx, d)
    return d


def leg_time(ctx, a, b, single_key=None):
    """Rest-to-rest leg time: peak 1.5 * distance / time within the REFERENCE arm.max_joint_velocity, rounded up
    to 0.5 s, at least 1 s (a single-leg transfer never faster than the reference timing)."""
    vmax = float(ctx['reference'].get('arm', {}).get('max_joint_velocity', 1.0))
    needed = 1.5 * float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) / vmax
    t = max(math.ceil(needed * 2) / 2, 1.0)
    if single_key:
        t = max(float(ctx['reference']['timing'][single_key]), t)
    return t


def add_transfers(ctx, d):
    """Transfer moves pick -> windup and follow -> pick (rest-to-rest; peak speed 1.5 * distance / time): clear,
    under the ceiling, inside the pan range and slow enough for throw_node's arm.max_joint_velocity of the
    reference params. Flip strategy: each transfer = two legs through the low flip pose (section 10)."""
    pick, w, f = ctx['q_ref'], d['windup'], d['follow']
    if ctx.get('strategy') == 'flip':
        flip, why = choose_flip(ctx, d)
        if flip is None:
            d['problem'] = f'flip: {why}'
            return d
        d['flip'] = flip
        routes = (('to_windup', [('pick -> flip', pick, flip), ('flip -> windup', flip, w)]),
                  ('to_pick', [('follow -> flip', f, flip), ('flip -> pick', flip, pick)]))
    else:
        routes = (('to_windup', [('pick -> windup', pick, w)]), ('to_pick', [('follow -> pick', f, pick)]))
    d['legs'] = []
    for key, legs in routes:
        total = 0.0
        for name, a, b in legs:
            if 'flip' not in name:          # flip legs: checked in 3D by choose_flip (pan leaves the plane)
                # the ball point may be low only on legs that start or end at the pick (it is at the table there)
                why = (path_problem(ctx, a, b, no_height=('tcp',) if 'pick' in name else ())
                       or ceiling_problem(ctx, name, lambda step, a=a, b=b: line_samples(a, b, step)))
                if why:
                    d['problem'] = f'{name}: {why}'
                    return d
            t = leg_time(ctx, a, b, key if len(legs) == 1 else None)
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

    def reject(d):
        key = d['problem'].split(' (')[0]
        rejected[key] = rejected.get(key, 0) + 1

    for d in candidates[:cfg['search'].get('max_complete', 400)]:
        complete_design(ctx, d, transfers=False)
        if d['problem']:
            reject(d)
            continue
        d['score'] = objective(ctx, d)
        designs.append(d)
    designs.sort(key=lambda d: d['score'])
    distinct = []
    for d in designs:                                  # list clearly different alternatives only
        if all(np.max(np.abs(d['release'] - o['release'])) >= 0.2 for o in distinct):
            add_transfers(ctx, d)                      # in score order: only as many as needed
            if d['problem']:
                reject(d)
                continue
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
# 10. Pick strategies: elbow-down pick on a stand vs elbow-up pick + elbow flip through a low "flip" pose
# ---------------------------------------------------------------------------------------------------------------
# The fast throws need the elbow-down branch (section 3). Two ways to get there from a ball:
#   stand: teach an elbow-down pick. At table height the elbow would be in the table, so the ball sits on a
#          stand (pick.raise). Every cycle stays in one branch.
#   flip:  keep the current elbow-up pick (ball on the table) and change the elbow's sign every cycle at a FLIP
#          pose: pick -> flip -> windup and follow -> flip -> pick, each leg rest-to-rest (throw_node poses.flip).
#          The first version flipped through a vertical "candle" (arm straight up); its ball point reached
#          1.69 m, over the ceiling limit (1.75 m - 0.20 m margin). The flip pose now is
#            - the arm STRETCHED (elbow 0: the elbow changes sign exactly there),
#            - TILTED by shoulder_lift (searched), so it stays under the ceiling,
#            - wrist_1 (searched) folding the gripper sideways / down: the hand does not stick up above the wrist,
#            - shoulder_pan turned into FREE SPACE: pick.flip.pan_range = where the stretched arm may point (from
#              the cell layout); the pan in that range closest to the pick's (least rotation), wrist_2/3 = pick.
#          Rules (3D envelope, every point of the housings, on the interpolated legs):
#            - highest point <= safety.max_height on every leg (incl. the sampling resolution),
#            - at the flip pose every point from the forearm to the ball >= pick.flip.min_clearance above the
#              table (base plane); on the legs nothing from the forearm on sinks below the lower of that clearance
#              and the leg's end poses (the hand starts at the table at the pick),
#            - shoulder_pan inside safety.pan_range, wrist / hand away from the upper arm (min_self_distance),
#            - leg times from throw_lab.yaml's 1.0 rad/s (rounded up to 0.5 s).
#          Ranking: shortest total leg time, then the SMALLEST horizontal reach of the flip pose (less space swept
#          over the cell), then the lowest highest point.
# cycle_metrics() samples the whole cycle (transfers as straight joint-space lines, the swing on its splines)
# and reports, from the 3D envelope: highest point, lowest point of the forearm / wrist housings, the swept
# FOOTPRINT (top view: floor area the arm + hand pass over, 2 cm raster), cycle time and leg speeds.
FOOTPRINT_CELL = 0.02       # m
LINK_RADIUS = 0.06          # m, arm thickness / 2 for the 2D stand check (UR10e links are ~0.12-0.15 m)


def flip_candidates(ctx):
    """Every flip pose on the (lift, wrist_1) grid that passes the pose-only rules, cached per context:
    (Q (n, 6), horizontal reach (n,), highest point (n,), lowest reach point (n,))."""
    spec, g, pick = ctx['flip_spec'], ctx['geometry'], ctx['q_ref']
    key = (tuple(np.round(pick, 9)), repr(spec), ctx['max_height'], g.ball_radius, tuple(ctx['pan_range']),
           repr(ctx['limits']))
    if key in _FLIP_CACHE:                     # same pick / spec / limits: same candidates (tests: many contexts)
        ctx['flip_cache'], ctx['flip_legs'] = _FLIP_CACHE[key]
        return ctx['flip_cache']
    lo, hi = spec['pan_range']
    pan = min(max(float(pick[0]), lo), hi)               # least rotation into the free space
    lifts = np.arange(*_range(spec['lift']))
    w1s = np.arange(*_range(spec['wrist_1']))
    L, W = np.meshgrid(lifts, w1s, indexing='ij')
    Q = np.tile(pick, (L.size, 1))
    Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3] = pan, L.ravel(), 0.0, W.ravel()
    high, _ = g.highest(Q)
    low, _ = g.lowest(Q)
    ok = (high <= ctx['max_height']) & (low >= spec['min_clearance'])
    ok &= np.array([pose_problem(ctx, np.r_[pick[0], q[1:]], no_height=('tcp', 'tool0')) is None
                    if k else False for k, q in zip(ok, Q)])     # self distance (in the arm's own plane)
    Q, high, low = Q[ok], high[ok], low[ok]
    reach = np.zeros(len(Q))
    for k in range(0, len(Q), 500):                       # max horizontal distance of any reach point
        pts = g.part_points(Q[k:k + 500])
        reach[k:k + 500] = np.max([np.linalg.norm(pts[n][..., :2], axis=2).max(axis=1) for n in REACH_PARTS],
                                  axis=0)
    ctx['flip_cache'], ctx['flip_legs'] = (Q, reach, high, low), {}
    _FLIP_CACHE[key] = (ctx['flip_cache'], ctx['flip_legs'])
    return ctx['flip_cache']


_FLIP_CACHE = {}


def flip_leg_problem(ctx, name, a, b):
    g, clear = ctx['geometry'], ctx['flip_spec']['min_clearance']
    ends = g.lowest(np.array([a, b]))[0]
    floor = min(clear, float(ends.min())) - 1e-6
    # rule for the low side: the SAMPLED minimum (not minus resolution: the end poses themselves sit exactly on
    # the floor value) must not go below the floor -> compare e['low'] + res with floor, coarse first
    e = g.extremes(line_samples(a, b, COARSE_STEP))
    if e['high'] - e['res'] > ctx['max_height'] or e['low'] + e['res'] < floor:
        return f"{name}: {'over max_height' if e['high'] - e['res'] > ctx['max_height'] else 'sinks too low'}"
    if e['high'] > ctx['max_height'] or e['low'] + e['res'] < floor + 2 * e['res']:
        e = g.extremes(line_samples(a, b))                # not clear-cut: fine samples
    if e['high'] > ctx['max_height']:
        return f"{name}: {LABEL[e['high_part']]} {e['high']:.2f} m over max_height"
    if e['low'] + e['res'] < floor:
        return f"{name}: {LABEL[e['low_part']]} sinks to {e['low'] + e['res']:.2f} m"
    for q in (a, b):
        problem = pan_problem(q, ctx['pan_range'], name)
        if problem:
            return problem
    for q in line_samples(a, b, 0.06):                    # self distance in the arm's own plane (as before)
        if pose_problem(ctx, np.r_[ctx['q_ref'][0], q[1:]], no_height=tuple(PARTS_2D)) is not None:
            return f'{name}: wrist / hand too close to the upper arm'
    return None


PARTS_2D = ('base', 'shoulder', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'tool0', 'tcp')


def choose_flip(ctx, d, tries=200):
    """Best flip pose for design d (needs its windup / follow): (q, None) or (None, reason)."""
    Q, reach, high, _ = flip_candidates(ctx)
    if not len(Q):
        return None, 'no flip pose fits under max_height with the table clearance'
    pick, w, f = ctx['q_ref'], d['windup'], d['follow']
    vmax = float(ctx['reference'].get('arm', {}).get('max_joint_velocity', 1.0))

    def t(a, b):                                          # leg_time(), vectorized over the candidates
        return np.maximum(np.ceil(1.5 * np.abs(b - a).max(axis=-1) / vmax * 2) / 2, 1.0)
    total = t(pick, Q) + t(Q, w) + t(f, Q) + t(Q, pick)
    order = np.lexsort((high, np.round(reach, 2), total))
    last = 'no candidate'
    memo = ctx['flip_legs']                               # pick <-> flip legs do not depend on the design
    for k in order[:tries]:
        q = Q[k]
        if k not in memo:
            memo[k] = (flip_leg_problem(ctx, 'pick -> flip', pick, q)
                       or flip_leg_problem(ctx, 'flip -> pick', q, pick))
        last = memo[k]
        for name, a, b in (('flip -> windup', q, w), ('follow -> flip', f, q)):
            if last:
                break
            last = flip_leg_problem(ctx, name, a, b)
        if not last:
            return q, None
    return None, last


def cycle_moves(ctx, d):
    """[(move name, samples (n, 6))] over one cycle in order: transfer to windup, swing, transfer back."""
    legs = [(name, line_samples(a, b)) for name, a, b, _ in d['legs']]
    to_windup = [m for m in legs if m[0].startswith('pick')] + [m for m in legs if m[0].endswith('-> windup')
                                                               and not m[0].startswith('pick')]
    back = [m for m in legs if m[0].startswith('follow')] + [m for m in legs if m[0].endswith('-> pick')
                                                            and not m[0].startswith('follow')]
    return to_windup + swing_moves(ctx, d) + back


def footprint(ctx, Qs, cell=FOOTPRINT_CELL, extent=2.0):
    """Top view raster (x, y in the base frame) of everything the arm + hand + ball cover in the poses Qs.
    Every part is convex, so its top view is the convex polygon of its projected hull vertices."""
    from scipy.spatial import ConvexHull
    ax = np.arange(-extent, extent, cell) + cell / 2
    X, Y = np.meshgrid(ax, ax, indexing='ij')
    mask = np.zeros(X.shape, dtype=bool)
    pts = ctx['geometry'].part_points(Qs)
    r = ctx['geometry'].ball_radius
    for name, P in pts.items():
        for xy in P[..., :2]:
            if name == 'ball':
                c = xy[0]
                mask |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 <= r * r
                continue
            h = ConvexHull(xy)
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            i0, i1 = np.searchsorted(ax, [lo[0], hi[0]])
            j0, j1 = np.searchsorted(ax, [lo[1], hi[1]])
            sub_x, sub_y = X[i0:i1, j0:j1], Y[i0:i1, j0:j1]
            inside = np.all(sub_x[..., None] * h.equations[:, 0] + sub_y[..., None] * h.equations[:, 1]
                            + h.equations[:, 2] <= 1e-9, axis=-1)
            mask[i0:i1, j0:j1] |= inside
    return mask, (X, Y), cell


def cycle_metrics(ctx, d):
    g = ctx['geometry']
    moves = cycle_moves(ctx, d)
    per_move, trace = [], []
    for name, S in moves:
        e = g.extremes(S, low_parts=REACH_PARTS[:4])            # lowest: forearm/elbow + wrist housings
        per_move.append((name, e))
        zmax, _ = g.highest(S)
        zmin, _ = g.lowest(S, REACH_PARTS[:4])
        trace.append((name, zmax, zmin))
    high = max(per_move, key=lambda m: m[1]['high'])
    low = min(per_move, key=lambda m: m[1]['low'])
    poses = np.vstack([S[::max(1, len(S) // 40)] for _, S in moves])
    mask, _, cell = footprint(ctx, poses)
    timing = ctx['reference']['timing']
    cycle = (float(timing['pick_wait']) + d['to_windup'] + float(timing['windup_hold']) + d['T'] + d['Tf']
             + d['to_pick'])
    legs = []
    for name, a, b, t in d['legs']:
        dq = np.abs(b - a)
        k = int(np.argmax(dq))
        legs.append((name, t, 1.5 * float(dq[k]) / t, JOINTS[k].replace('_joint', ''), float(dq[k])))
    return {'high': high, 'low': low, 'per_move': per_move, 'trace': trace, 'area': mask.sum() * cell ** 2,
            'mask': mask, 'cycle': cycle, 'legs': legs, 'swing_peak': float(np.max(np.abs(d['qd'])))}


def print_heights(m, limit):
    print(f'    highest point per move (limit {limit} m, incl. sampling resolution) / lowest forearm+wrist housing:')
    for name, e in m['per_move']:
        print(f"      {name:26s} {e['high']:.3f} m ({LABEL[e['high_part']]:13s})   lowest {e['low']:+.3f} m "
              f"({LABEL[e['low_part']]})")


def compare_strategies(cfg, config_dir, docs, plot=True):
    rows = []
    for strategy in ('stand', 'flip'):
        c = copy.deepcopy(cfg)
        c.setdefault('pick', {})['strategy'] = strategy
        ctx = make_context(c, config_dir)
        designs, _, rejected = search(ctx, c)
        if not designs:
            print(f'{strategy}: NO FEASIBLE DESIGN ({sorted(rejected.items(), key=lambda x: -x[1])[:3]})')
            continue
        d = designs[0]
        rows.append((strategy, ctx, d, cycle_metrics(ctx, d)))
    print(f"\nPick strategy comparison (release {cfg['release']['angle_deg']} deg, best design of each, ceiling "
          f"limit {rows[0][1]['max_height'] if rows else '?'} m):")
    for strategy, ctx, d, m in rows:
        print(f"\n  {strategy.upper()}: pick {fmt_pose(ctx['q_ref'])} ({ctx['pick_note']})")
        if d.get('flip') is not None:
            print(f"    flip pose        {fmt_pose(d['flip'])}")
        (hn, he), (ln, le) = m['high'], m['low']
        print(f"    highest point    {he['high']:.3f} m ({LABEL[he['high_part']]}, {hn})")
        print(f"    lowest forearm/wrist housing {le['low']:+.3f} m ({LABEL[le['low_part']]}, {ln})")
        print(f"    swept footprint (top view) {m['area']:.2f} m^2")
        print(f"    release {fmt_pose(d['release'])}, {d['speed']:.2f} m/s, swing peak {m['swing_peak']:.2f} rad/s, "
              f"spread +-10 ms {spread(ctx, d, 0.01) * 100:.1f} cm, +-50 ms {spread(ctx, d, 0.05) * 100:.1f} cm")
        print(f"    cycle time {m['cycle']:.1f} s (to_windup {d['to_windup']:.1f} s, to_pick {d['to_pick']:.1f} s)")
        for name, t, v, joint, dq in m['legs']:
            print(f"      {name:18s} {t:4.1f} s, biggest turn {joint} {math.degrees(dq):5.0f} deg, peak "
                  f"{v:.2f} rad/s")
        print_heights(m, ctx['max_height'])
    if len(rows) == 2:
        (_, _, _, a), (_, _, _, b) = rows
        print(f"\n  flip - stand: cycle {b['cycle'] - a['cycle']:+.1f} s, footprint {b['area'] - a['area']:+.2f} m^2, "
              f"highest {b['high'][1]['high'] - a['high'][1]['high']:+.3f} m, lowest housing "
              f"{b['low'][1]['low'] - a['low'][1]['low']:+.3f} m")
    if plot and rows:
        plot_strategies(rows, os.path.join(docs, 'pick_strategy_compare.png'))
    return rows


def plot_strategies(rows, path):
    plt = _plt()
    if plt is None:
        return
    fig, axes = plt.subplots(2, len(rows), figsize=(7 * len(rows), 11), squeeze=False)
    for col, (strategy, ctx, d, m) in enumerate(rows):
        ax = axes[0, col]
        _, (X, Y), cell = footprint(ctx, ctx['q_ref'][None])
        ax.contourf(X, Y, m['mask'].astype(float), levels=[0.5, 1.5], colors=['tab:blue'], alpha=0.25)
        g = ctx['geometry']
        poses = [('pick', ctx['q_ref'], '0.4')]
        if d.get('flip') is not None:
            poses.append(('flip', d['flip'], 'tab:green'))
        poses += [('release', d['release'], 'k')]
        for label, q, color in poses:
            F = g.frames(q[None])
            chain = ['shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link',
                     'wrist_3_link', 'tool0']
            xy = np.array([F[n][1][0, :2] for n in chain])
            ax.plot(xy[:, 0], xy[:, 1], '-o', color=color, ms=3, lw=2, label=f'arm at {label} (joint frames)')
        lo, hi = ctx['pan_range']
        for a in (lo, hi):                                # allowed pan range: direction of a stretched arm
            q = np.array(ctx['q_ref'], dtype=float)
            q[0], q[1], q[2] = a, 0.0, 0.0
            tip = g.frames(q[None])['wrist_1_link'][1][0, :2]
            ax.plot([0, 1.9 * tip[0] / np.linalg.norm(tip)], [0, 1.9 * tip[1] / np.linalg.norm(tip)], ':',
                    color='tab:red')
        ax.plot([], [], ':', color='tab:red', label='safety.pan_range')
        ax.set_title(f"{strategy}: swept footprint {m['area']:.2f} m^2 (top view)", fontsize=10)
        ax.set_xlabel('x [m] (base_link)')
        ax.set_ylabel('y [m]')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='lower left')
        ax = axes[1, col]
        x0 = 0
        for name, zmax, zmin in m['trace']:
            x = x0 + np.linspace(0, 1, len(zmax))
            ax.plot(x, zmax, color='tab:red', lw=1.5)
            ax.plot(x, zmin, color='tab:blue', lw=1.5)
            ax.axvline(x0, color='0.8', lw=0.8)
            ax.text(x0 + 0.5, 0.02, name.replace(' (swing)', ''), rotation=90, fontsize=7, ha='center', va='bottom')
            x0 += 1
        ax.plot([], [], color='tab:red', label='highest point (arm + Hand-E + ball)')
        ax.plot([], [], color='tab:blue', label='lowest forearm / wrist housing')
        ax.axhline(ctx['max_height'] + 0.20, color='k', lw=1.5, label='ceiling')
        ax.axhline(ctx['max_height'], color='k', ls='--', lw=1, label=f"limit {ctx['max_height']} m")
        ax.axhline(0.0, color='tab:brown', lw=1.5, label='table / base plane')
        if strategy == 'flip':
            ax.axhline(ctx['flip_spec']['min_clearance'], color='tab:green', ls=':', label='flip min_clearance')
        (hn, he) = m['high']
        ax.set_title(f"{strategy}: highest {he['high']:.2f} m ({LABEL[he['high_part']]}, {hn}), "
                     f"cycle {m['cycle']:.1f} s", fontsize=10)
        ax.set_xticks([])
        ax.set_xlabel('moves of one cycle (each scaled to the same width)')
        ax.set_ylabel('height above the robot base [m]')
        ax.set_ylim(-0.1, 1.9)
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'Plot: {os.path.relpath(path)}')


# ---------------------------------------------------------------------------------------------------------------
# 9. Output
# ---------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------
# 11. Reach and toss (--style toss)
# ---------------------------------------------------------------------------------------------------------------
# Instead of the big swing: reach toward the target and toss with as few joints as possible. shoulder_pan stays
# the pick's (the throwing plane goes through the target, section 2), wrist_2 / wrist_3 stay fixed. Joint sets,
# in this order of preference (toss.joint_sets):
#   elbow          only the elbow turns. The ball point then moves perpendicular to the line elbow axis -> ball,
#                  v = qd_e * (w_e x (p - o_e)) = qd_e * J_e: the release DIRECTION is fixed by the pose, so the
#                  angle alpha is a RESULT (atan2 of J_e, pointed forward), the speed comes from section 4 and
#                  qd_e = v / |J_e|.
#   elbow+wrist_1  two joints, two equations (v_s, v_z) = [J_e J_w1] (qd_e, qd_w1): exactly one solution for
#                  every release angle -> searched over toss.angle_deg.
#   all three      shoulder_lift too (search.velocity_mode, minmax): ONLY if no 1- or 2-joint toss exists.
# Release poses: grid shoulder_lift x elbow x wrist_1 (wrist_1 decides where the ball sits relative to the elbow
# axis, i.e. the toss direction; searched relative to the pick's wrist_1). Rules on top of every swing-search
# check (joint and tool speed limits, spline rule, min_height / max_behind / self distance, ceiling and pan range
# along the spline, transfers):
#   * |elbow| >= toss.min_elbow on the WHOLE swing (windup, release, follow: the elbow never gets near the
#     stretched-arm singularity and never changes sign -> no flip needed when the branch is the pick's);
#   * horizontal flight between toss.min_flight_distance (our own rule: just dropping the ball into the funnel is
#     not a throw) and that + toss.max_extra_flight (REACH toward the target: else the lowest-speed design walks
#     back to the base and throws overhand from 1.5 m high);
#   * forearm .. ball housings >= toss.min_clearance above the base plane (table) along the swing, in 3D;
#   * the ball must not be thrown into the palm: angle between ball velocity and the gripper axis (tool0 z,
#     fingertip direction) < 90 deg (reported as "exit angle");
#   * the ball's flight stays below safety.max_height;
#   * swing and follow take the SHORTEST time the acceleration limit and the trigger allow (toss.swing: shortest):
#     a small windup, not a big swing. (The swing search takes the longest: lowest acceleration.)
# Screening is batched (Arm.frames_batch: all ~10^5 poses at once); per joint set and 5-degree angle bucket the
# toss.per_angle candidates with the lowest joint-speed use get windup / follow / times (section 6) and the
# landing spread (section 7). Ranking: designs with peak joint speed <= toss.max_joint_velocity (default 1.0 =
# throw_lab.yaml) by spread; if there is none, the LOWEST limit any toss needs (rounded up to 0.1 rad/s) and the
# best spread within it.
TOSS_SETS = {'elbow': [ELBOW], 'elbow+wrist_1': [ELBOW, WRIST1], 'all three': [LIFT, ELBOW, WRIST1]}


def toss_grid(ctx):
    spec, ref = ctx['toss'], ctx['q_ref_original']
    lifts = np.arange(*_range(spec['lift']))
    elbows = np.arange(*_range(spec['elbow']))
    sign = branch_sign(ctx['branch'])
    elbows = elbows[(elbows * sign if sign else np.abs(elbows)) >= spec['min_elbow']]
    wrists = ref[WRIST1] + np.arange(*_range(spec['wrist_1']))          # relative to the pick's wrist_1
    wrists = wrists[np.abs(wrists) <= 2 * math.pi]
    L, E, W = np.meshgrid(lifts, elbows, wrists, indexing='ij')
    Q = np.tile(ref, (L.size, 1))
    Q[:, LIFT], Q[:, ELBOW], Q[:, WRIST1] = L.ravel(), E.ravel(), W.ravel()
    return Q


def minmax_batch(jac, v):
    """solve_joint_velocities(..., np.ones(3), 'minmax') for n poses: the joint velocities (n, 3) with J qd = v
    and the smallest max |qd| (same candidate enumeration along the null space, vectorized)."""
    qd_p = np.einsum('nij,nj->ni', np.linalg.pinv(jac), v)
    nv = np.cross(jac[:, 0, :], jac[:, 1, :])
    lams = [np.zeros(len(v))]
    with np.errstate(divide='ignore', invalid='ignore'):
        for i in range(3):
            lams.append(np.where(np.abs(nv[:, i]) > 1e-12, -qd_p[:, i] / nv[:, i], np.nan))
            for j in range(i + 1, 3):
                for sign in (1.0, -1.0):
                    den = nv[:, i] - sign * nv[:, j]
                    lams.append(np.where(np.abs(den) > 1e-12, (sign * qd_p[:, j] - qd_p[:, i]) / den, np.nan))
    lam = np.stack(lams, axis=1)                                             # (n, 10)
    cand = qd_p[:, None, :] + lam[:, :, None] * nv[:, None, :]
    worst = np.where(np.isnan(lam), np.inf, np.max(np.abs(cand), axis=2))
    best = np.argmin(worst, axis=1)
    return cand[np.arange(len(v)), best]


def toss_swing_ok(ctx, q, qd, samples=5):
    """Batched pre-check of the SHORTEST windup and follow the acceleration limit allows (the most likely to fit):
    elbow margin + sign, joint limits, elbow / wrists / tool0 / ball above min_height and not more than max_behind
    behind the base, at `samples` points per segment. The full check (choose_time) follows for the survivors."""
    lim = ctx['limits']
    k_w, k_f = ctx['vt_ratio']
    f_w, f_f = accel_factors(k_w, k_f)
    peak = np.max(np.abs(qd), axis=1)
    t_w = np.maximum(f_w * peak / lim['joint_acceleration'], ctx['latency'] + TRIGGER_MARGIN + 0.05)
    t_f = np.maximum(f_f * peak / lim['joint_acceleration'], lim['follow_time'][0])
    ok = (t_w <= lim['swing_time'][1]) & (t_f <= lim['follow_time'][1])
    sign = branch_sign(ctx['branch'])
    for end in (q - qd * (t_w / k_w)[:, None], q + qd * (t_f / k_f)[:, None]):
        for f in np.linspace(1.0 / samples, 1.0, samples):
            x = q + (end - q) * f
            e = x[:, ELBOW] * sign if sign else np.abs(x[:, ELBOW])
            ok &= (e >= ctx['min_elbow']) & np.all(np.abs(x) <= 2 * math.pi, axis=1)
            A, T0 = ctx['arm'].frames_batch(x)
            pts = [A[:, k, :3, 3] for k in (2, 3, 4, 5)] + [T0[:, :3, 3], T0[:, :3, 2] * ctx['arm'].tcp_offset
                                                             + T0[:, :3, 3]]
            for pt in pts:
                ok &= (pt[:, 2] >= lim['min_height']) & (pt @ ctx['plane'].u >= -lim['max_behind'])
    return ok


def toss_screen(ctx, Q, chunk=20000):
    """Batched screening of release poses for every joint set. Returns {set: [(q, alpha, v, qd6, usage), ...]}
    (the toss.per_angle best per 5-degree bucket, by joint-speed use)."""
    lim, spec = ctx['limits'], ctx['toss']
    jv = np.array(lim['joint_velocity'])
    lo_a, hi_a, step_a = _range(spec['angle_deg'])
    angles = np.radians(np.arange(lo_a, hi_a, step_a))
    keep = {name: {} for name in ctx['toss']['joint_sets']}

    def add(name, q, alpha, v, qd, axis):
        v_s, v_z = v * np.cos(alpha), v * np.sin(alpha)
        apex = z0c + np.where(v_z > 0, v_z ** 2 / (2 * G), 0.0)
        usage = np.max(np.abs(qd) / jv, axis=1)
        peak = np.max(np.abs(qd), axis=1)                 # ranking key: throw_node's limit is the same for all
        exit_cos = (v_s * axis[:, 0] + v_z * axis[:, 1]) / np.maximum(v, 1e-9)
        good = (np.isfinite(v) & (usage <= 1.0) & (v <= lim['tool_speed']) & (apex <= ctx['max_height'])
                & (exit_cos > 0.0) & (np.degrees(alpha) >= lo_a - 1e-9) & (np.degrees(alpha) <= hi_a))
        idx = np.flatnonzero(good)
        if len(idx):                                      # swing pre-check only for the survivors (cost)
            good[idx] = toss_swing_ok(ctx, q[idx], qd[idx])
        for k in np.flatnonzero(good):
            bucket = keep[name].setdefault(int(round(math.degrees(alpha[k] if np.ndim(alpha) else alpha) / 5)), [])
            bucket.append((peak[k], q[k], float(alpha[k] if np.ndim(alpha) else alpha), float(v[k]), qd[k]))
        for b, items in keep[name].items():                       # keep the buckets small while screening
            if len(items) > 4 * spec['per_angle']:
                items.sort(key=lambda x: x[0])
                del items[spec['per_angle']:]

    for c0 in range(0, len(Q), chunk):
        q = Q[c0:c0 + chunk]
        J, s0, z0, axis = planar_jacobian_batch(ctx['arm'], q, ctx['plane'])
        ds, dz = ctx['s_target'] - s0, ctx['height'] - z0
        ok = (ds >= ctx['min_flight']) & (ds <= ctx['max_flight']) & (z0 >= lim['min_height'])
        q, J, ds, dz, axis, z0c = q[ok], J[ok], ds[ok], dz[ok], axis[ok], z0[ok]
        if not len(q):
            continue
        if 'elbow' in keep:                                       # direction fixed by the pose
            je = J[:, :, 1]
            sg = np.where(je[:, 0] >= 0, 1.0, -1.0)               # forward (towards the target)
            alpha = np.arctan2(sg * je[:, 1], sg * je[:, 0])
            v = release_speed_batch(ds, dz, alpha)
            qd = np.zeros((len(q), 6))
            qd[:, ELBOW] = sg * v / np.linalg.norm(je, axis=1)
            add('elbow', q, alpha, v, qd, axis)
        for name in ('elbow+wrist_1', 'all three'):
            if name not in keep:
                continue
            for a in angles:
                v = release_speed_batch(ds, dz, a)
                vv = np.stack([v * math.cos(a), v * math.sin(a)], axis=1)
                qd = np.zeros((len(q), 6))
                if name == 'elbow+wrist_1':
                    M = J[:, :, 1:3]
                    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
                    det = np.where(np.abs(det) < 1e-6, np.nan, det)
                    qd[:, ELBOW] = (M[:, 1, 1] * vv[:, 0] - M[:, 0, 1] * vv[:, 1]) / det
                    qd[:, WRIST1] = (-M[:, 1, 0] * vv[:, 0] + M[:, 0, 0] * vv[:, 1]) / det
                else:                                             # = toss_design's choice, batched
                    qd[:, PLANAR] = minmax_batch(J, np.nan_to_num(vv))
                v = np.where(np.all(np.isfinite(qd), axis=1), v, np.nan)
                qd = np.nan_to_num(qd)
                add(name, q, np.full(len(q), a), v, qd, axis)
    out = {}
    for name, buckets in keep.items():
        out[name] = []
        for items in buckets.values():
            items.sort(key=lambda x: x[0])
            out[name] += [(q, a, v, qd, u) for u, q, a, v, qd in items[:spec['per_angle']]]
    return out


def toss_design(ctx, q, alpha, v, qd6, name):
    """Design dict of one screened toss (exact recomputation with the scalar functions)."""
    jac, p = planar_jacobian(ctx['arm'], q, ctx['plane'])
    s0, z0 = ctx['plane'].sz(p)
    v_vec = v * np.array([math.cos(alpha), math.sin(alpha)])
    if name == 'all three':
        # minmax with EQUAL weights = the smallest peak |qd|: for the toss the binding limit is throw_node's one
        # arm.max_joint_velocity for every joint, not the hardware limits (those are checked via 'usage')
        qd6 = np.zeros(6)
        qd6[PLANAR] = solve_joint_velocities(jac, v_vec, np.ones(3), 'minmax')
    d = {'release': np.array(q, dtype=float), 's0': s0, 'z0': z0, 'alpha': alpha, 'speed': v, 'v_vec': v_vec,
         'qd': np.array(qd6, dtype=float), 'vt_ratio': tuple(ctx['vt_ratio']), 'toss_joints': name,
         'problem': None}
    d['usage'] = float(np.max(np.abs(d['qd'][PLANAR]) / np.array(ctx['limits']['joint_velocity'])[PLANAR]))
    axis = ctx['arm'].frames(q)[1][:3, 2]
    d['exit_angle'] = math.degrees(math.acos(np.clip((v_vec[0] * (axis @ ctx['plane'].u) + v_vec[1] * axis[2])
                                                     / v, -1.0, 1.0)))
    d['problem'] = pose_problem(ctx, d['release'])
    return d


def _with_transfers(ctx, d, rejected):
    """add_transfers once per design (cached in the design); False + counted reason if a transfer is refused."""
    if 'legs' not in d and not d['problem']:
        add_transfers(ctx, d)
        if d['problem']:
            key = d['problem'].split(' (')[0]
            rejected[key] = rejected.get(key, 0) + 1
    return not d['problem']


def search_toss(ctx, cfg):
    """Returns (designs, node limit, per-set summary, rejected reasons, best complete design per joint set).
    Limit = toss.max_joint_velocity if a complete toss (transfers included) fits in it, else the lowest limit a
    complete toss needs (rounded up to 0.1 rad/s). Within the limit: fewest joints first ("shoulder_lift only if
    needed"), then the smallest landing spread. Transfers are checked lazily (they cost the most)."""
    cands = toss_screen(ctx, toss_grid(ctx))
    rejected, summary, per_set, done = {}, {}, {}, []
    for name in ctx['toss']['joint_sets']:
        designs = []
        for q, alpha, v, qd6, _ in cands.get(name, []):
            d = toss_design(ctx, q, alpha, v, qd6, name)
            if not d['problem']:
                complete_design(ctx, d, transfers=False)
            if d['problem']:
                key = d['problem'].split(' (')[0]
                rejected[key] = rejected.get(key, 0) + 1
                continue
            d['peak'] = float(np.max(np.abs(d['qd'])))
            d['score'] = objective(ctx, d)
            designs.append(d)
        best = next((d for d in sorted(designs, key=lambda x: x['score'])
                     if _with_transfers(ctx, d, rejected)), None)
        low = next((d for d in sorted(designs, key=lambda x: x['peak'])
                    if _with_transfers(ctx, d, rejected)), None)
        per_set[name] = best
        summary[name] = (f'{sum(1 for d in designs if not d["problem"])} feasible' + (
            f", lowest peak {low['peak']:.2f} rad/s, best spread {best['score'] * 100:.1f} cm "
            f"(+-{ctx['sens']['jitter_ms']} ms)" if best else '') + ' (complete: swing + transfers)')
        done += [d for d in designs if not d['problem']]
    if not done:
        return [], None, summary, rejected, per_set
    limit = float(ctx['toss']['max_joint_velocity'])
    by_peak = sorted(done, key=lambda x: x['peak'])
    if not any(d['peak'] <= limit + 1e-9 and _with_transfers(ctx, d, rejected) for d in by_peak):
        low = next((d for d in by_peak if _with_transfers(ctx, d, rejected)), None)
        if low is None:
            return [], None, summary, rejected, per_set
        limit = math.ceil(low['peak'] * 10 - 1e-9) / 10                       # the lowest limit a toss needs
    order = list(TOSS_SETS)
    pool = sorted((x for x in done if x['peak'] <= limit + 1e-9 and not x['problem']),
                  key=lambda x: (order.index(x['toss_joints']), x['score']))
    distinct = []
    for d in pool:
        if (all(np.max(np.abs(d['release'] - o['release'])) >= 0.1 for o in distinct)
                and _with_transfers(ctx, d, rejected)):
            distinct.append(d)
        if len(distinct) >= cfg['search']['top']:
            break
    return distinct, limit, summary, rejected, per_set


def compare_toss(cfg, config_dir, flights=(0.3, 0.5, 0.7)):
    """Flip swing (cfg as it is, style swing) vs reach and toss at several min flight distances: one table."""
    rows = []
    c = copy.deepcopy(cfg)
    c['style'] = 'swing'
    ctx = make_context(c, config_dir)
    designs, _, _ = search(ctx, c)
    if designs:
        rows.append(('flip swing', ctx, designs[0], ctx['limits']['node_max_joint_velocity']))
    for flight in flights:
        c = copy.deepcopy(cfg)
        c['style'] = 'toss'
        c['toss']['min_flight_distance'] = flight
        ctx = make_context(c, config_dir)
        designs, limit, summary, _, per_set = search_toss(ctx, c)
        print(f'toss, min flight {flight} m: ' + '; '.join(f'{k}: {v}' for k, v in summary.items()), flush=True)
        if designs:
            ctx['limits']['node_max_joint_velocity'] = limit
            rows.append((f'toss {flight} m', ctx, designs[0], limit))
        else:
            rows.append((f'toss {flight} m', ctx, None, None))
        two = per_set.get('elbow+wrist_1')           # the best toss with at most 2 joints, whatever it needs
        if two is not None and (not designs or designs[0]['toss_joints'] != 'elbow+wrist_1'):
            c2 = make_context(c, config_dir)
            lim2 = math.ceil(two['peak'] * 10 - 1e-9) / 10
            c2['limits']['node_max_joint_velocity'] = lim2
            rows.append((f'2-joint {flight} m', c2, two, lim2))
    table = []
    for name, ctx, d, limit in rows:
        if d is None:
            table.append((name, None))
            continue
        d['sens'] = sens = sensitivity(ctx, d)
        m = cycle_metrics(ctx, d)
        table.append((name, {
            'joints': d.get('toss_joints', 'lift+elbow+wrist_1'),
            'release': fmt_pose(d['release']), 'from_base': math.hypot(d['s0'], ctx['plane'].e),
            'flight': ctx['s_target'] - d['s0'], 'speed': d['speed'], 'angle': math.degrees(d['alpha']),
            'qd': ' / '.join(f"{d['qd'][k]:+.2f}" for k in PLANAR), 'peak': float(np.max(np.abs(d['qd']))),
            'limit': limit, 'spread10': sens['spread'][10], 'spread50': sens['spread'][50],
            'speed5': sens['speed_spread'], 'cycle': m['cycle'], 'high': m['high'][1]['high'],
            'high_where': f"{LABEL[m['high'][1]['high_part']]}, {m['high'][0]}", 'low': m['low'][1]['low'],
            'flip': 'yes' if d.get('flip') is not None else 'no', 'T': d['T'],
            'exit': d.get('exit_angle')}))
    print('\nFlip swing vs reach and toss (1.5 m target):')
    fmt = [('joints moving', 'joints', '{}'), ('release pose', 'release', '{}'),
           ('ball from base axis [m]', 'from_base', '{:.2f}'), ('flight [m]', 'flight', '{:.2f}'),
           ('ball speed [m/s]', 'speed', '{:.2f}'), ('release angle [deg]', 'angle', '{:+.0f}'),
           ('lift / elbow / wrist_1 [rad/s]', 'qd', '{}'), ('peak joint speed [rad/s]', 'peak', '{:.2f}'),
           ('arm.max_joint_velocity needed', 'limit', '{}'), ('swing windup->release [s]', 'T', '{:.2f}'),
           ('spread +-10 ms [cm]', 'spread10', '{:.1%}'), ('spread +-50 ms [cm]', 'spread50', '{:.1%}'),
           ('spread +-5 % speed [cm]', 'speed5', '{:.1%}'), ('cycle time [s]', 'cycle', '{:.1f}'),
           ('highest point [m]', 'high', '{:.3f}'), ('  where', 'high_where', '{}'),
           ('lowest forearm/wrist [m]', 'low', '{:+.3f}'), ('elbow flip needed', 'flip', '{}'),
           ('exit angle to gripper axis [deg]', 'exit', '{:.0f}')]
    for label, key, f in fmt:
        cells = []
        for _, r in table:
            if r is None:
                cells.append('no feasible toss')
            elif r[key] is None:
                cells.append('-')
            else:
                val = r[key] * 100 if f == '{:.1%}' else r[key]
                cells.append(('{:.1f}' if f == '{:.1%}' else f).format(val))
        print(f'  {label:34s} ' + ' | '.join(cells))
    print('  columns: ' + ' | '.join(name for name, _ in table))
    return table


def fmt_pose(q):
    return '[' + ', '.join(f'{x:.4f}' for x in q) + ']'


def cm(m):
    return 'never lands' if m is None or not math.isfinite(m) else f'{m * 100:+6.1f} cm'


LEG_TIMINGS = {'pick -> flip': 'to_flip', 'flip -> windup': 'flip_to_windup',
               'follow -> flip': 'follow_to_flip', 'flip -> pick': 'flip_to_pick'}


def design_timing(ctx, d):
    """throw_node timing.* for a design. With the flip stop: the four leg times replace to_windup, and to_pick
    stays the reference value (throw_node uses it only for the first move from wherever the arm stands)."""
    t = dict(ctx['reference']['timing'], swing=d['T'], follow=d['Tf'])
    if d.get('flip') is None:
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
    if d.get('flip') is not None:
        lines.append(f"      flip:    {fmt_pose(d['flip'])}")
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
    """Complete throw_node params dict: the reference file with the designed swing (pick, flip) put in, the
    node speed limit = max_joint_velocity (default limits.node_max_joint_velocity) and gripper.latency set to the
    design's latency."""
    params = copy.deepcopy(ctx['reference_file'])
    p = params['throw_node']['ros__parameters']
    rounded = {k: [round(float(x), 4) for x in d[k]] for k in ('windup', 'release', 'follow')}
    if ctx['pick_changed']:
        rounded['pick'] = [round(float(x), 4) for x in ctx['q_ref']]
    if d.get('flip') is not None:
        rounded['flip'] = [round(float(x), 4) for x in d['flip']]
    pick = rounded.get('pick', p['poses']['pick'])
    for name in ('flip', 'windup', 'release', 'follow'):       # pan (not the flip) / wrist_2 / wrist_3:
        if name in rounded:                                    # EXACTLY the pick's
            for k in ((4, 5) if name == 'flip' else (0, 4, 5)):
                rounded[name][k] = pick[k]
    poses = {}
    for name in ('pick', 'flip', 'windup', 'release', 'follow'):        # keep the cycle order in the file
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
            *([f"# REACH AND TOSS with {d['toss_joints']} (trigger joint "
               f"{JOINTS[trigger_index(d['windup'], d['release'])].replace('_joint', '')}), min flight "
               f"{ctx['min_flight']} m, |elbow| >= {ctx['min_elbow']} rad on the whole swing, no elbow flip."]
              if d.get('toss_joints') else []),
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
    if d.get('flip') is not None:
        hi = max(ctx['geometry'].extremes(S)['high'] for _, S in cycle_moves(ctx, d))
        turn = math.degrees(d['flip'][0] - ctx['q_ref'][0])
        where = (f"pan {turn:+.0f} deg from the pick: check that direction is free" if abs(turn) >= 0.5
                 else "same pan as the pick: no base turn")
        header.append(f"# Pick = the current elbow-up pick; the transfers stop at poses.flip (stretched arm, tilted, "
                      f"{where}) where the elbow changes sign.")
        header.append(f"# Highest point of the whole cycle {hi:.3f} m <= safety.max_height {ctx['max_height']} m "
                      f"(checked again by check_throw / throw_node).")
    if ctx['pick_changed']:
        elbow_z = ctx['plane'].sz(ctx['arm'].points(ctx['q_ref'])['elbow'])[1]
        header.append(f'# NEW PICK POSE (elbow branch {ctx["branch"]}, {ctx["pick_note"]}): teach/verify it on the '
                      f'pendant before the first run.')
        header.append(f'# Elbow AXIS at the pick only {elbow_z:.2f} m above the table (housing ~0.07 m thick): '
                      f'compare with the flip strategy (--pick-strategy compare, README).')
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
    trig = JOINTS[trigger_index(d['windup'], d['release'])].replace('_joint', '')
    if d.get('toss_joints'):
        elbows = [d[k][ELBOW] for k in ('windup', 'release', 'follow')]
        print(f"  TOSS with       {d['toss_joints']} (pan / wrist_2 / wrist_3 fixed"
              + ('' if d['qd'][LIFT] else ', shoulder_lift fixed') + f"), release trigger joint {trig}; ball "
              f"{math.hypot(s0, ctx['plane'].e):.2f} m from the base axis at release, flight "
              f"{ctx['s_target'] - s0:.2f} m; "
              f"exit angle {d['exit_angle']:.0f} deg from the gripper axis (< 90: not into the palm); elbow "
              f"{min(elbows):+.2f}..{max(elbows):+.2f} rad over the swing (|elbow| >= {ctx['min_elbow']})")
    else:
        print(f"  release trigger joint {trig}")
    print(f"Swing             windup -> release {d['T']:.2f} s, release -> follow {d['Tf']:.2f} s "
          f"(vt_ratio {d['vt_ratio'][0]}/{d['vt_ratio'][1]}), peak joint acceleration {d['accel']:.2f} rad/s^2")
    print(f"  windup          {fmt_pose(d['windup'])}")
    print(f"  follow          {fmt_pose(d['follow'])}")
    print('Transfer moves    ' + ', '.join(f'{name} {dur:.1f} s' for name, _, _, dur in d['legs'])
          + ' (each rest-to-rest, slow enough for arm.max_joint_velocity of the reference params; paths clear)')
    if d.get('flip') is not None:
        print(f"  flip stop       {fmt_pose(d['flip'])} (stretched arm, tilted, pan "
              f"{math.degrees(d['flip'][0] - ctx['q_ref'][0]):+.0f} deg: the elbow changes sign here)")
    print_heights({'per_move': [(name, ctx['geometry'].extremes(S, REACH_PARTS[:4]))
                                for name, S in cycle_moves(ctx, d)]}, ctx['max_height'])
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
    ctx['style'] = cfg.get('style', 'swing')
    if ctx['style'] not in ('swing', 'toss'):
        raise SystemExit(f"style must be swing or toss (is {ctx['style']})")
    if ctx['style'] == 'toss':
        t = dict(cfg['toss'])
        t['joint_sets'] = list(t.get('joint_sets', list(TOSS_SETS)))
        unknown = set(t['joint_sets']) - set(TOSS_SETS)
        if unknown:
            raise SystemExit(f'toss.joint_sets: unknown {sorted(unknown)} (known: {list(TOSS_SETS)})')
        t['min_elbow'] = float(t.get('min_elbow', 0.2))
        t['per_angle'] = int(t.get('per_angle', 6))
        ctx['toss'] = t
        ctx['branch'] = t.get('elbow_branch', 'positive')
        ctx['min_flight'] = float(t.get('min_flight_distance', 0.5))
        ctx['max_flight'] = ctx['min_flight'] + float(t.get('max_extra_flight', 0.2))
        ctx['min_elbow'] = t['min_elbow']
        ctx['swing_clearance'] = float(t.get('min_clearance', 0.10))
    pick_cfg = cfg.get('pick', {})
    ctx['stand'], ctx['stand_half_width'] = None, float(pick_cfg.get('stand_half_width', 0.05))
    ctx['min_elbow_bend'] = float(pick_cfg.get('min_elbow_bend', 1.0))
    ctx['strategy'] = pick_cfg.get('strategy', 'stand')
    if ctx['strategy'] not in ('stand', 'flip'):
        raise SystemExit(f"pick.strategy must be stand or flip (is {ctx['strategy']}; 'candle' was replaced by "
                         f"'flip': the vertical candle breaks the ceiling limit)")
    flip = dict(pick_cfg.get('flip', {}))
    ctx['flip_spec'] = {'pan_range': [float(x) for x in flip.get('pan_range', [q_pick[0], q_pick[0]])],
                        'lift': flip.get('lift', [-3.14, 0.0, 0.02]),
                        'wrist_1': flip.get('wrist_1', [-6.28, 6.28, 0.05]),
                        'min_clearance': float(flip.get('min_clearance', 0.25))}
    # Cell limits: from the reference params' safety section (throw_lab.yaml = one place for the cell)
    safety = ref.get('safety', {})
    if 'max_height' not in safety or 'pan_range' not in safety:
        raise SystemExit(f'{ref_path}: safety.max_height and safety.pan_range missing (cell limits)')
    ctx['max_height'] = float(safety['max_height'])
    ctx['pan_range'] = [float(x) for x in safety['pan_range']]
    ctx['geometry'] = ArmGeometry(float(safety.get('ball_radius', 0.025)))
    lo, hi = ctx['flip_spec']['pan_range']
    if not (ctx['pan_range'][0] <= lo <= hi <= ctx['pan_range'][1]):
        raise SystemExit(f'pick.flip.pan_range {[lo, hi]} must lie inside safety.pan_range {ctx["pan_range"]}')
    if pan_problem(q_pick, ctx['pan_range'], 'reference pick'):
        raise SystemExit(pan_problem(q_pick, ctx['pan_range'], 'reference pick'))
    other_branch = branch_sign(ctx['branch']) * q_pick[ELBOW] < 0
    if ctx['strategy'] == 'flip' and other_branch:
        pick, raised, note = q_pick.copy(), 0.0, 'reference pick kept, elbow flips at the flip pose'
    else:
        if ctx['strategy'] == 'flip':
            ctx['strategy'] = 'stand'                  # same branch: nothing to flip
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
              ('toss' if args.style == 'toss' else 'release', 'min_flight_distance'): args.min_flight,
              ('search', 'velocity_mode'): args.mode,
              ('search', 'elbow_branch'): args.branch, ('search', 'objective'): args.objective}
    for (section, key), value in simple.items():
        if value is not None:
            cfg.setdefault(section, {})[key] = value
    if args.style in ('swing', 'toss'):
        cfg['style'] = args.style
    if args.pick_strategy in ('stand', 'flip'):
        cfg.setdefault('pick', {})['strategy'] = args.pick_strategy
    if args.flip_pan_range is not None:
        cfg.setdefault('pick', {}).setdefault('flip', {})['pan_range'] = args.flip_pan_range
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
    ap.add_argument('--pick-strategy', choices=['stand', 'flip', 'compare'],
                    help='elbow-down pick on a stand, or elbow-up pick + low flip pose; compare = both (section 10)')
    ap.add_argument('--flip-pan-range', type=float, nargs=2, metavar=('MIN', 'MAX'),
                    help='shoulder_pan range (rad) where the stretched arm may point during the flip (free space)')
    ap.add_argument('--style', choices=['swing', 'toss', 'compare'], default='swing',
                    help='big swing (default), reach and toss (section 11), or compare = flip swing vs toss at '
                         'min flight 0.3 / 0.5 / 0.7 m')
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
    if args.style == 'compare':
        rows = compare_toss(cfg, os.path.dirname(os.path.abspath(args.config)))
        return 0 if rows else 1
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
    if ctx['style'] == 'toss':
        print(f"Reach and toss: joint sets {ctx['toss']['joint_sets']}, flight {ctx['min_flight']}.."
              f"{ctx['max_flight']:.2f} m, "
              f"|elbow| >= {ctx['min_elbow']}, clearance {ctx['swing_clearance']} m, node limit target "
              f"{ctx['toss']['max_joint_velocity']} rad/s")
        designs, limit, summary, rejected, _ = search_toss(ctx, cfg)
        for name, text in summary.items():
            print(f'  {name:14s} {text}')
        if not designs:
            print('NO FEASIBLE TOSS. Most common reasons:')
            for why, n in sorted(rejected.items(), key=lambda x: -x[1])[:6]:
                print(f'  {n:6d}  {why}')
            return 1
        ctx['limits']['node_max_joint_velocity'] = limit
        fits = 'fits' if limit <= ctx['toss']['max_joint_velocity'] else 'NEEDS MORE than'
        print(f"Node limit: {limit} rad/s ({fits} toss.max_joint_velocity {ctx['toss']['max_joint_velocity']})")
        print('Best tosses within that limit (fewest joints first, then spread):')
        for i, o in enumerate(designs):
            print(f"  {i + 1}. {o['toss_joints']:13s} release {fmt_pose(o['release'])}: {o['speed']:.2f} m/s at "
                  f"{math.degrees(o['alpha']):+.0f} deg, peak {o['peak']:.2f} rad/s, spread +-50 ms "
                  f"{o['score'] * 100:.1f} cm")
        print()
        d = designs[0]
    elif cfg['release'].get('pose') is not None:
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
        tag = (f"toss_{ctx['min_flight']:.1f}m" if ctx['style'] == 'toss'
               else f"{ctx['branch']}_{math.degrees(d['alpha']):.0f}deg")
        title = (('Reach and toss (' + d['toss_joints'] + '), ' if d.get('toss_joints') else '')
                 + f"Target {ctx['distance']} m / {ctx['height']} m, elbow {ctx['branch']}, release "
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

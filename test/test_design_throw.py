"""Tests for tools/design_throw.py (offline throw designer; plain Python, no ROS graph needed).

Run:  python3 -m pytest src/throw_robot/test/test_design_throw.py     (from ~/ros2_ws)
"""
import math
import os
import sys

import numpy as np
import pytest
import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, 'tools'))
import design_throw as dt  # noqa: E402

CONFIG = os.path.join(PKG, 'config', 'design_throw.yaml')
UR_KINEMATICS = '/opt/ros/jazzy/share/ur_description/config/ur10e/default_kinematics.yaml'
PICK = np.array([4.45, -1.186, 2.13, -2.39, 4.71, 3.0892328])


def context(**changes):
    """Design context from config/design_throw.yaml with a coarse search grid (fast tests)."""
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg['search']['shoulder_lift'] = [-3.1, 0.0, 0.1]
    cfg['search']['elbow'] = [-3.1, 3.1, 0.1]
    for path, value in changes.items():
        section, key = path.split('.')
        cfg[section][key] = value
    return dt.make_context(cfg, os.path.dirname(CONFIG)), cfg


def test_fk_zero_pose_matches_ur_values():
    # All joints 0: tool0 at (a2 + a3, -(d4 + d6), d1 - d5) = the value Universal Robots documents
    p = dt.Arm(tcp_offset=0.0).tcp(np.zeros(6))
    assert p == pytest.approx([-1.18425, -0.2907, 0.06085], abs=1e-9)


@pytest.mark.skipif(not os.path.exists(UR_KINEMATICS), reason='ur_description not installed')
def test_calibration_file_format_equals_dh_model():
    # The URDF-style chain (what a ur_calibration file contains) must give the same TCP and joint points
    # (the joint points used for clearance may sit elsewhere on the same axis: compare them in the plane)
    dh_arm, file_arm = dt.Arm(0.157), dt.Arm(0.157, UR_KINEMATICS)
    plane = dt.Plane(dh_arm, PICK)
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = PICK.copy()
        q[dt.PLANAR] = rng.uniform(-math.pi, math.pi, 3)
        assert file_arm.tcp(q) == pytest.approx(dh_arm.tcp(q), abs=1e-8)
        for name in ('elbow', 'wrist_1', 'tool0', 'tcp'):    # wrist_2/3 markers sit elsewhere on their axes
            assert plane.sz(file_arm.points(q)[name]) == pytest.approx(plane.sz(dh_arm.points(q)[name]),
                                                                   abs=1e-8), name


def test_planar_joints_keep_the_ball_in_one_plane():
    # lift/elbow/wrist_1 axes are parallel: the TCP's sideways coordinate never changes
    arm = dt.Arm(0.157)
    plane = dt.Plane(arm, PICK)
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = PICK.copy()
        q[dt.PLANAR] = rng.uniform(-math.pi, math.pi, 3)
        assert arm.tcp(q) @ plane.a == pytest.approx(plane.e, abs=1e-9)


def test_jacobian_matches_finite_differences():
    arm = dt.Arm(0.157)
    plane = dt.Plane(arm, PICK)
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = PICK.copy()
        q[dt.PLANAR] = rng.uniform(-math.pi, math.pi, 3)
        jac, _ = dt.planar_jacobian(arm, q, plane)
        for c, k in enumerate(dt.PLANAR):
            h = np.zeros(6)
            h[k] = 1e-6
            dp = (arm.tcp(q + h) - arm.tcp(q - h)) / 2e-6
            assert jac[:, c] == pytest.approx([dp @ plane.u, dp[2]], abs=1e-6)


def test_release_speed_hits_the_target():
    rng = np.random.default_rng(4)
    for _ in range(100):
        ds, dz, alpha = rng.uniform(0.3, 2.0), rng.uniform(-1.5, 0.5), math.radians(rng.uniform(-10, 60))
        v = dt.release_speed(ds, dz, alpha)
        if v is None:      # impossible, or the ball would pass the target on its way UP
            continue
        s, _ = dt.landing(0.0, 0.0, v * math.cos(alpha), v * math.sin(alpha), dz)
        assert s == pytest.approx(ds, abs=1e-9)
    # textbook case: 45 deg from ground level, range R needs v^2 = g R
    assert dt.release_speed(2.0, 0.0, math.radians(45)) == pytest.approx(math.sqrt(dt.G * 2.0))
    assert dt.release_speed(1.0, 1.0, math.radians(30)) is None     # aiming below a target above the line


def test_velocity_modes_give_the_tool_velocity_and_minmax_is_best():
    rng = np.random.default_rng(5)
    limits = np.array([2.094, 3.142, 3.142])
    for _ in range(100):
        jac, v = rng.normal(size=(2, 3)), rng.normal(size=2)
        sols = {m: dt.solve_joint_velocities(jac, v, limits, m) for m in ('minmax', 'pinv', 'lift_elbow')}
        for qd in sols.values():
            assert jac @ qd == pytest.approx(v, abs=1e-8)
        assert sols['lift_elbow'][2] == 0.0
        usage = {m: np.max(np.abs(qd) / limits) for m, qd in sols.items()}
        assert usage['minmax'] <= min(usage['pinv'], usage['lift_elbow']) + 1e-9
        # brute force along the whole solution line: nothing beats minmax
        n = np.cross(jac[0], jac[1])
        lams = np.linspace(-50, 50, 20001) / max(np.linalg.norm(n), 1e-9)
        brute = min(np.max(np.abs(sols['pinv'] + lam * n) / limits) for lam in lams)
        assert usage['minmax'] <= brute + 1e-6


def test_constant_acceleration_swing_satisfies_throw_node_rule():
    # windup = release - v T / 2 must pass throw_node's own spline check: no overshoot, speed peaks AT release
    throw_node = pytest.importorskip('throw_robot.throw_node')
    for v, T in ((1.2, 0.55), (-1.8, 0.7), (0.8, 2.0)):
        r = 0.3
        w, f = r - v * T / 2, r + v * 0.7 / 2
        lo, hi, vmax = throw_node.cubic(w, 0.0, r, v, T)
        assert lo >= min(w, r) - 1e-9 and hi <= max(w, r) + 1e-9
        assert vmax == pytest.approx(abs(v), rel=1e-3)
        lo, hi, vmax = throw_node.cubic(r, v, f, 0.0, 0.7)
        assert lo >= min(r, f) - 1e-9 and hi <= max(r, f) + 1e-9


def test_state_at_reproduces_windup_release_follow():
    d = {'release': np.array([0.0, -0.3, -2.2, -2.4, 4.7, 3.1]), 'qd': np.array([0, 1.2, 1.8, 1.8, 0, 0]),
         'T': 0.55, 'Tf': 0.7}
    q, qdot = dt.state_at(d, -d['T'])
    assert q == pytest.approx(d['release'] - d['qd'] * d['T'] / 2) and qdot == pytest.approx(np.zeros(6))
    q, qdot = dt.state_at(d, 0.0)
    assert q == pytest.approx(d['release']) and qdot == pytest.approx(d['qd'])
    q, qdot = dt.state_at(d, d['Tf'])
    assert q == pytest.approx(d['release'] + d['qd'] * d['Tf'] / 2) and qdot == pytest.approx(np.zeros(6))


def test_search_finds_a_design_that_hits_and_respects_the_limits():
    throw_node = pytest.importorskip('throw_robot.throw_node')
    ctx, cfg = context()
    designs, _, _ = dt.search(ctx, cfg)
    assert designs
    lim = ctx['limits']
    for d in designs:
        assert abs(dt.miss(ctx, d['release'], d['qd'])) < 1e-3          # lands on the target
        assert d['usage'] <= 1.0 and d['speed'] <= lim['tool_speed']
        for k in (0, 4, 5):                                             # pan, wrist_2, wrist_3 fixed
            assert d['windup'][k] == d['release'][k] == d['follow'][k] == PICK[k]
        assert d['T'] / 2 > ctx['latency']
        for k in dt.PLANAR:                                             # throw_node accepts the splines
            lo, hi, vmax = throw_node.cubic(d['windup'][k], 0.0, d['release'][k], d['qd'][k], d['T'])
            assert lo >= min(d['windup'][k], d['release'][k]) - 1e-6
            assert hi <= max(d['windup'][k], d['release'][k]) + 1e-6
            assert vmax == pytest.approx(abs(d['qd'][k]), abs=1e-3)
        for q in (d['windup'], d['release'], d['follow']):
            assert dt.pose_problem(ctx, q) is None


def test_params_file_is_a_complete_throw_node_config():
    ctx, cfg = context()
    d = dt.search(ctx, cfg)[0][0]
    params = yaml.safe_load(yaml.dump(dt.params_file(ctx, d), Dumper=dt._ParamsDumper))
    p = params['throw_node']['ros__parameters']
    for name in ('pick', 'windup', 'release', 'follow'):
        assert len(p['poses'][name]) == 6
    assert set(p['swing']['release_velocity']) == {dt.JOINTS[k] for k in dt.PLANAR}
    assert all(isinstance(t, float) for t in p['timing'].values())     # throw_node refuses ints
    assert p['arm']['allow_real_robot'] is False                        # interlock untouched
    # transfer moves slow enough for the reference speed limit (1.5 * distance / time)
    vmax = p['arm']['max_joint_velocity']
    assert 1.5 * np.max(np.abs(np.subtract(p['poses']['windup'], p['poses']['pick']))) / p['timing']['to_windup'] \
        <= vmax + 1e-9


def test_elbow_up_cannot_throw_a_metre_to_the_target():
    # Documented design result (2026-12-17): keeping the pick's elbow-up configuration, a 1 m flight to the
    # 1.5 m target is not possible within the joint speed limits; 0.6 m is.
    ctx, cfg = context(**{'release.min_flight_distance': 1.0})
    cfg['search']['elbow'] = [0.0, 3.1, 0.1]
    assert dt.search(ctx, cfg)[0] == []
    ctx, cfg = context(**{'release.min_flight_distance': 0.6})
    cfg['search']['elbow'] = [0.0, 3.1, 0.1]
    assert dt.search(ctx, cfg)[0]

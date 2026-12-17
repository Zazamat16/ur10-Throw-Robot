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
    """Design context from config/design_throw.yaml with a smaller search grid (fast tests). The feasible region
    of the no-flip (elbow-down) designs is narrow (a few 0.05 rad grid cells), so the grid keeps the 0.05 step
    but only covers lift -1.5..0 and elbow -3.1..0 (elbow +0..3.1 for the elbow-up tests)."""
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg['search']['shoulder_lift'] = [-1.5, 0.0, 0.05]
    cfg['search']['elbow'] = [-3.1, 3.1, 0.05]
    for path, value in changes.items():
        section, key = path.split('.')
        cfg[section][key] = value
    return dt.make_context(cfg, os.path.dirname(CONFIG)), cfg


def narrow(cfg):
    """Search only the window where the documented 20-30 deg elbow-down designs lie (speed)."""
    cfg['search']['shoulder_lift'] = [-0.8, -0.2, 0.05]
    cfg['search']['elbow'] = [-2.2, -1.4, 0.05]
    return cfg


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
        assert d['T'] > ctx['latency'] + dt.TRIGGER_MARGIN                # open goes out after the start
        for k in dt.PLANAR:                                             # throw_node accepts the splines
            lo, hi, vmax = throw_node.cubic(d['windup'][k], 0.0, d['release'][k], d['qd'][k], d['T'])
            assert lo >= min(d['windup'][k], d['release'][k]) - 1e-6
            assert hi <= max(d['windup'][k], d['release'][k]) + 1e-6
            assert vmax == pytest.approx(abs(d['qd'][k]), abs=1e-3)
        for q in (d['windup'], d['release'], d['follow']):
            assert dt.pose_problem(ctx, q) is None


def check_params(ctx, d, p, vmax_node):
    for name in ('pick', 'windup', 'release', 'follow'):
        assert len(p['poses'][name]) == 6
    assert set(p['swing']['release_velocity']) == {dt.JOINTS[k] for k in dt.PLANAR}
    assert all(isinstance(t, float) for t in p['timing'].values())     # throw_node refuses ints
    assert p['arm']['allow_real_robot'] is False                        # interlock untouched
    assert p['arm']['max_joint_velocity'] == vmax_node
    assert max(abs(v) for v in p['swing']['release_velocity'].values()) <= vmax_node
    assert p['gripper']['latency'] == ctx['latency']
    for name in ('flip', 'windup', 'release', 'follow'):              # fixed joints EXACTLY the pick's
        if name in p['poses']:
            for k in ((4, 5) if name == 'flip' else (0, 4, 5)):        # the flip turns the pan on purpose
                assert p['poses'][name][k] == p['poses']['pick'][k]
    assert p['safety'] == ctx['reference_file']['throw_node']['ros__parameters']['safety']   # cell limits kept


def test_params_file_flip_is_a_complete_throw_node_config():
    ctx, cfg = context(**{'release.angle_deg': 20.0})
    assert ctx['strategy'] == 'flip'                                    # chosen 2026-12-17
    d = dt.search(ctx, narrow(cfg))[0][0]
    params = yaml.safe_load(yaml.dump(dt.params_file(ctx, d), Dumper=dt._ParamsDumper))
    p = params['throw_node']['ros__parameters']
    check_params(ctx, d, p, ctx['limits']['node_max_joint_velocity'])
    assert p['poses']['pick'] == pytest.approx(PICK)                    # the real-tested pick, unchanged
    assert p['poses']['pick'][dt.ELBOW] > 0 > p['poses']['release'][dt.ELBOW]
    assert p['poses']['flip'][dt.ELBOW] == 0.0                          # stretched arm: the elbow changes sign
    assert 'to_windup' not in p['timing']
    legs = [('pick', 'flip', 'to_flip'), ('flip', 'windup', 'flip_to_windup'),
            ('follow', 'flip', 'follow_to_flip'), ('flip', 'pick', 'flip_to_pick')]
    vmax = ctx['reference']['arm']['max_joint_velocity']                # transfers timed for throw_lab's 1.0
    for a, b, t in legs:
        assert 1.5 * np.max(np.abs(np.subtract(p['poses'][b], p['poses'][a]))) / p['timing'][t] <= vmax + 1e-9


def test_params_file_stand():
    ctx, cfg = context(**{'release.angle_deg': 20.0, 'pick.strategy': 'stand'})
    d = dt.search(ctx, narrow(cfg))[0][0]
    p = yaml.safe_load(yaml.dump(dt.params_file(ctx, d), Dumper=dt._ParamsDumper))['throw_node']['ros__parameters']
    check_params(ctx, d, p, 1.9)
    assert 'flip' not in p['poses'] and 'to_windup' in p['timing']
    assert p['poses']['pick'][dt.ELBOW] < 0 and p['poses']['release'][dt.ELBOW] < 0     # no elbow flip


def test_slow_version_keeps_the_path_and_the_limit():
    throw_node = pytest.importorskip('throw_robot.throw_node')
    ctx, cfg = context(**{'release.angle_deg': 20.0})
    d = dt.search(ctx, narrow(cfg))[0][0]
    s = dt.slowed(d, 1.0)
    assert np.max(np.abs(s['qd'])) <= 0.95 + 1e-9 < np.max(np.abs(d['qd']))
    assert s['qd'] * s['T'] == pytest.approx(d['qd'] * d['T'])         # same windup pose (vT / 2 = D)
    assert s['qd'] * s['Tf'] == pytest.approx(d['qd'] * d['Tf'], rel=0.02)
    for k in dt.PLANAR:                                                 # throw_node: no overshoot, peak <= 1.0
        lo, hi, vmax = throw_node.cubic(d['windup'][k], 0.0, d['release'][k], s['qd'][k], s['T'])
        assert min(d['windup'][k], d['release'][k]) - 1e-3 <= lo and hi <= max(d['windup'][k], d['release'][k]) + 1e-3
        assert vmax <= 1.0
    assert dt.miss(ctx, s['release'], s['qd']) < -0.3                   # motion test: the ball lands short


def test_elbow_up_cannot_throw_a_metre_to_the_target():
    # Documented design result (2026-12-17): keeping the pick's elbow-up configuration, a 1 m flight to the
    # 1.5 m target is not possible within the joint speed limits; 0.6 m is.
    # (with the hardware speed limits, not the 1.9 rad/s node limit of the fast config)
    full = {'search.elbow_branch': 'positive', 'limits.node_max_joint_velocity': 3.142}
    ctx, cfg = context(**{'release.min_flight_distance': 1.0, **full})
    cfg['search']['shoulder_lift'] = [-3.1, 0.0, 0.1]
    assert not ctx['pick_changed']                                      # current pick is elbow-up already
    assert dt.search(ctx, cfg)[0] == []
    ctx, cfg = context(**{'release.min_flight_distance': 0.6, **full})
    cfg['search']['shoulder_lift'] = [-3.1, 0.0, 0.1]
    designs = dt.search(ctx, cfg)[0]
    assert designs and all(d['release'][dt.ELBOW] > 0 for d in designs)


def test_pick_in_the_other_elbow_branch_keeps_ball_point_and_gripper_orientation():
    arm = dt.Arm(0.157)
    plane = dt.Plane(arm, PICK)
    s, z = plane.sz(arm.tcp(PICK))
    for dz in (0.0, 0.2, 0.4):
        q = dt.planar_ik(arm, plane, PICK, (s, z + dz), 'negative')
        assert q is not None and q[dt.ELBOW] < 0
        assert plane.sz(arm.tcp(q)) == pytest.approx((s, z + dz), abs=1e-6)
        assert math.remainder(q[1] + q[2] + q[3] - PICK[1] - PICK[2] - PICK[3], 2 * math.pi) == \
            pytest.approx(0.0, abs=1e-9)                                # same gripper orientation in the plane
        for k in (0, 4, 5):
            assert q[k] == PICK[k]
    assert dt.planar_ik(arm, plane, PICK, (s + 3.0, z), 'negative') is None     # out of reach


def test_elbow_down_pick_needs_a_stand_that_the_arm_clears():
    # Documented result (2026-12-17): at the current ball position the elbow-down arm would put its elbow into
    # the table. Raising the ball straight up (0.40 m) is NOT enough: the stand column under the ball would then
    # go through the elbow / upper arm. The tool also moves the ball along the throw: 0.26 m higher and 0.40 m
    # further out, elbow bent >= pick.min_elbow_bend.
    ctx, _ = context(**{'pick.strategy': 'stand'})
    assert ctx['branch'] == 'negative' and ctx['pick_changed'] and ctx['strategy'] == 'stand'
    assert ctx['pick_raise'] == pytest.approx(0.26, abs=0.021)
    assert abs(ctx['q_ref'][dt.ELBOW]) >= ctx['min_elbow_bend']
    assert ctx['stand'] is not None
    assert dt.pose_problem(ctx, ctx['q_ref'], no_height=('tcp',)) is None
    # the first (2026-12-17 morning) stand pick: ball 0.40 m straight up -> the arm hits the stand
    s, z = ctx['plane'].sz(ctx['arm'].tcp(PICK))
    old = dt.planar_ik(ctx['arm'], ctx['plane'], PICK, (s, z + 0.40), 'negative')
    ctx['stand'] = (s, z + 0.40)
    assert 'stand' in dt.pose_problem(ctx, old, no_height=('tcp',))


def test_closed_form_ik_matches_forward_kinematics_with_calibration_file():
    if not os.path.exists(UR_KINEMATICS):
        pytest.skip('ur_description not installed')
    for arm in (dt.Arm(0.157), dt.Arm(0.157, UR_KINEMATICS)):
        plane = dt.Plane(arm, PICK)
        s, z = plane.sz(arm.tcp(PICK))
        for branch in ('negative', 'positive'):
            for target in ((s, z), (s + 0.3, z + 0.3), (s - 0.2, z + 0.5)):
                q = dt.planar_ik(arm, plane, PICK, target, branch)
                assert q is not None and q[dt.ELBOW] * dt.branch_sign(branch) > 0
                assert plane.sz(arm.tcp(q)) == pytest.approx(target, abs=1e-6)
    # the elbow-up solution at the reference ball point is the reference pick itself
    arm = dt.Arm(0.157)
    plane = dt.Plane(arm, PICK)
    assert dt.planar_ik(arm, plane, PICK, plane.sz(arm.tcp(PICK)), 'positive') == pytest.approx(PICK, abs=1e-9)


def test_flip_strategy_keeps_the_pick_and_flips_low_under_the_ceiling():
    ctx, cfg = context(**{'release.angle_deg': 20.0})
    assert ctx['strategy'] == 'flip' and not ctx['pick_changed']        # elbow-up pick on the table kept
    d = dt.search(ctx, narrow(cfg))[0][0]
    assert d['release'][dt.ELBOW] < 0 < ctx['q_ref'][dt.ELBOW]          # flips every cycle ...
    flip = d['flip']
    assert flip[dt.ELBOW] == 0.0                                        # ... at a stretched arm,
    lo, hi = ctx['flip_spec']['pan_range']                               # pan in the free range, least turn:
    assert flip[0] == pytest.approx(min(max(ctx['q_ref'][0], lo), hi))  # every side free -> no turn at all
    names = [leg[0] for leg in d['legs']]
    assert names == ['pick -> flip', 'flip -> windup', 'follow -> flip', 'flip -> pick']
    assert d['to_windup'] == pytest.approx(d['legs'][0][3] + d['legs'][1][3])
    vmax = ctx['reference']['arm']['max_joint_velocity']
    for _, a, b, t in d['legs']:
        assert 1.5 * np.max(np.abs(b - a)) / t <= vmax + 1e-9                # every leg slow enough
    g = ctx['geometry']
    assert g.lowest(flip[None])[0][0] >= ctx['flip_spec']['min_clearance']  # forearm .. ball >= 0.25 m up
    for name, S in dt.cycle_moves(ctx, d):                               # every move, interpolated, every point
        assert g.extremes(S)['high'] <= ctx['max_height'] == 1.55, name


def test_the_vertical_candle_breaks_the_ceiling():
    ctx, _ = context(**{'release.angle_deg': 20.0})
    candle = np.array([4.45, -1.5708, 0.0, -2.7828, 4.71, 3.0892])
    why = dt.ceiling_problem(ctx, 'pick -> candle', dt.line_samples(ctx['q_ref'], candle))
    assert why is not None and 'ball' in why                            # hand pointing up: ball at 1.69 m


def test_flip_vs_stand_clearance_height_and_cycle_time():
    # Documented comparison (2026-12-17, 20 deg, ceiling limit 1.55 m): the flip keeps the arm higher above the
    # table but comes closer to the ceiling and costs cycle time
    m = {}
    for strategy in ('stand', 'flip'):
        ctx, cfg = context(**{'pick.strategy': strategy, 'release.angle_deg': 20.0})
        d = dt.search(ctx, narrow(cfg))[0][0]
        m[strategy] = dt.cycle_metrics(ctx, d)
    assert m['flip']['low'][1]['low'] > m['stand']['low'][1]['low'] + 0.1
    assert m['stand']['high'][1]['high'] < m['flip']['high'][1]['high'] <= 1.55
    assert m['flip']['cycle'] > m['stand']['cycle']
    assert m['flip']['area'] < m['stand']['area'] + 0.05                 # no base turn: no extra floor area
    for strategy in m:
        assert all(v <= 1.0 + 1e-9 for _, _, v, _, _ in m[strategy]['legs'])


@pytest.mark.parametrize('k_w,k_f', [(1.5, 2.0), (2.0, 2.0), (3.0, 1.5), (1.5, 3.0)])
def test_state_at_follows_throw_node_splines_for_any_vt_ratio(k_w, k_f):
    throw_node = pytest.importorskip('throw_robot.throw_node')
    v, T, Tf, r = 1.3, 0.6, 0.8, 0.2
    d = {'release': np.full(6, r), 'qd': np.full(6, v), 'T': T, 'Tf': Tf, 'vt_ratio': (k_w, k_f)}
    w, f = r - v * T / k_w, r + v * Tf / k_f
    for frac in np.linspace(0.0, 1.0, 11):                              # compare with throw_node's own cubic
        q, _ = dt.state_at(d, -T + frac * T)
        # Hermite basis; the windup velocity is 0, so its basis function (h10) drops out
        h00 = 2 * frac ** 3 - 3 * frac ** 2 + 1
        h01 = -2 * frac ** 3 + 3 * frac ** 2
        h11 = frac ** 3 - frac ** 2
        assert q[0] == pytest.approx(h00 * w + h01 * r + h11 * T * v, abs=1e-12)
    assert dt.state_at(d, Tf)[0][0] == pytest.approx(f) and dt.state_at(d, Tf)[1][0] == pytest.approx(0.0)
    lo, hi, vmax = throw_node.cubic(w, 0.0, r, v, T)                    # no overshoot (k <= 3)
    assert lo >= w - 1e-9 and hi <= r + 1e-9
    if k_w >= 1.5:                                                      # speed peaks at the release
        assert vmax == pytest.approx(v, rel=1e-3)


def test_max_range_angle_has_zero_angle_sensitivity():
    for v, H in ((2.5, 0.0), (2.8, 1.0), (2.0, 1.4)):
        a = dt.max_range_angle(v, H)

        def rng(al):
            return dt.landing(0.0, H, v * math.cos(al), v * math.sin(al), 0.0)[0]
        assert (rng(a + 1e-5) - rng(a - 1e-5)) / 2e-5 == pytest.approx(0.0, abs=1e-6)
        assert rng(a) > max(rng(a - 0.1), rng(a + 0.1))
    assert dt.max_range_angle(3.0, 0.0) == pytest.approx(math.pi / 4)


def test_timing_slope_matches_the_first_order_formula():
    # dR/d(dt) = dR/d(velocity) . (a_tcp + g e_z), the formula explained in section 7 of the tool
    ctx, cfg = context()
    d = dt.search(ctx, cfg)[0][0]
    s = dt.sensitivity(ctx, d)
    s0, z0 = d['s0'], d['z0']
    v0 = np.array(dt.ball_from(ctx, *dt.state_at(d, 0.0))[2:])

    def rng(vel):
        return dt.landing(s0, z0, vel[0], vel[1], ctx['height'])[0]
    grad = np.array([(rng(v0 + h) - rng(v0 - h)) / 2e-6 for h in (np.array([1e-6, 0]), np.array([0, 1e-6]))])
    for side, sign in (('early', -1), ('late', 1)):
        acc = (np.array(dt.ball_from(ctx, *dt.state_at(d, sign * 1e-5))[2:]) - v0) / (sign * 1e-5)
        assert s['slope'][side] == pytest.approx(grad @ (acc + [0.0, dt.G]), rel=0.02)
    # spread grows with the window, and the window [-J, J] contains both single-sided errors
    assert 0 < s['spread'][10] < s['spread'][25] < s['spread'][50]
    assert s['spread'][50] >= abs(s['timing'][50] - s['timing'][-50]) - 1e-9
    assert s['speed'][-0.05] < 0 < s['speed'][0.05]


def test_flatter_release_is_less_sensitive_to_gripper_jitter():
    # Documented result (2026-12-17): for the 1.5 m target the landing spread for +-50 ms grows with the
    # release angle (speed term g sin(alpha) + arm acceleration, see section 7)
    spreads = []
    for ang in (20.0, 25.0):                 # flip: 30+ deg infeasible (joint speeds)
        ctx, cfg = context(**{'release.angle_deg': ang})
        d = dt.search(ctx, narrow(cfg))[0][0]
        spreads.append(dt.spread(ctx, d, 0.05))
    assert spreads[0] < spreads[1]


def test_node_trigger_offset():
    # constant speed through the release -> throw_node's compensation is exact; accelerating swing -> late
    ctx, _ = context()
    ctx['latency'] = 0.25
    d = {'release': np.zeros(6), 'qd': np.array([0, 0.4, 1.8, 1.8, 0, 0]), 'T': 1.1, 'Tf': 1.0,
         'vt_ratio': (2.0, 2.0)}
    off = dt.node_trigger_offset(ctx, d)
    # constant acceleration a = v / T from v0 at the send time: v0 t + a t^2 / 2 = v0 L  (analytic)
    a, v = 0.4 / 1.1, 0.4
    t_send = -0.25 + off                    # relative to the release
    v0 = v + a * t_send
    assert v0 * (-t_send) + a * t_send ** 2 / 2 == pytest.approx(v0 * 0.25, abs=1e-9)
    # mock 2026-12-17 (20 deg design): throw_node RELEASE ERROR +28.78 ms = this + ~0.7 ms Python timer delay
    assert off == pytest.approx(0.0281, abs=0.0005)
    d['qd'] = -d['qd']                                      # other swing direction: same offset
    assert dt.node_trigger_offset(ctx, d) == pytest.approx(off, abs=1e-9)
    ctx['latency'] = 0.0
    assert dt.node_trigger_offset(ctx, d) == 0.0


# ---------------------------------------------------------------- reach and toss (section 11)
def toss_context(**toss):
    """Toss context on a small grid around the documented 0.5 m design (release lift -1.09, elbow +0.46,
    wrist_1 -3.43 = pick wrist_1 - 1.04): seconds instead of ~1.5 min."""
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg['style'] = 'toss'
    cfg['toss'].update(lift=[-1.3, -0.9, 0.05], elbow=[0.3, 0.75, 0.05], wrist_1=[-1.3, -0.8, 0.1])
    cfg['toss'].update(toss)
    return dt.make_context(cfg, os.path.dirname(CONFIG)), cfg


def test_batched_kinematics_and_minmax_equal_the_scalar_versions():
    rng = np.random.default_rng(4)
    Q = rng.uniform(-3, 3, size=(50, 6))
    ctx, _ = toss_context()
    J, s0, z0, _ = dt.planar_jacobian_batch(ctx['arm'], Q, ctx['plane'])
    for k in range(len(Q)):
        jac, p = dt.planar_jacobian(ctx['arm'], Q[k], ctx['plane'])
        assert J[k] == pytest.approx(jac, abs=1e-12) and (s0[k], z0[k]) == pytest.approx(ctx['plane'].sz(p))
    jac, v = rng.normal(size=(100, 2, 3)), rng.normal(size=(100, 2))
    expect = [dt.solve_joint_velocities(jac[k], v[k], np.ones(3), 'minmax') for k in range(100)]
    assert dt.minmax_batch(jac, v) == pytest.approx(np.array(expect), abs=1e-9)


def test_trigger_joint_rule_is_the_same_as_throw_node():
    throw_node = pytest.importorskip('throw_robot.throw_node')
    rng = np.random.default_rng(6)
    for _ in range(200):
        w = rng.uniform(-3, 3, 6)
        r = w.copy()
        r[dt.PLANAR] += rng.choice([0.0, 0.03, 0.3, 1.0], size=3) * rng.choice([-1, 1], size=3)
        assert dt.JOINTS[dt.trigger_index(w, r)] == throw_node.trigger_joint(list(w), list(r))


def test_elbow_only_toss_swings_the_ball_into_the_table():
    # Documented 2026-12-17: an elbow-only toss to 0.5-0.7 m needs >= 2.36 rad/s and every such pose (that keeps
    # |elbow| >= 0.2) needs a windup that puts the ball below the table -> nothing survives the screening
    ctx, _ = toss_context(joint_sets=['elbow'], lift=[-3.14, 0.0, 0.1], elbow=[-3.14, 3.14, 0.1],
                          wrist_1=[-3.14, 3.14, 0.2])
    assert dt.toss_screen(ctx, dt.toss_grid(ctx))['elbow'] == []


def test_toss_hits_the_target_without_flip_and_within_the_rules():
    ctx, cfg = toss_context()
    designs, limit, summary, _, _ = dt.search_toss(ctx, cfg)
    assert designs and limit <= 1.2                                     # documented: 1.2 rad/s needed
    d = designs[0]
    assert d['toss_joints'] == 'all three' and d['peak'] <= limit
    assert d.get('flip') is None and not ctx['pick_changed']            # elbow-up all cycle: no flip
    assert abs(dt.miss(ctx, d['release'], d['qd'])) < 1e-6              # hits the funnel
    assert ctx['min_flight'] <= ctx['s_target'] - d['s0'] <= ctx['max_flight'] + 1e-9
    assert all(d[k][dt.ELBOW] >= ctx['min_elbow'] for k in ('windup', 'release', 'follow'))
    assert d['exit_angle'] < 90.0                                       # not into the palm
    assert dt.spread(ctx, d, 0.05) < 0.10                               # far below the flip swing's 24 cm
    for name, S in dt.cycle_moves(ctx, d):
        assert ctx['geometry'].extremes(S)['high'] <= ctx['max_height'], name
    p = yaml.safe_load(yaml.dump(dt.params_file(ctx, d, limit), Dumper=dt._ParamsDumper))
    p = p['throw_node']['ros__parameters']
    assert 'flip' not in p['poses'] and 'to_windup' in p['timing']
    assert p['arm']['max_joint_velocity'] == limit

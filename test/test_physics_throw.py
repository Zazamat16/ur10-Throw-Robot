"""Tests for tools/physics_throw.py (MuJoCo physics replay).

Need the MuJoCo venv and a sourced ROS environment (xacro + robot descriptions):
    ~/venvs/mujoco/bin/python -m pytest test/test_physics_throw.py        (from ~/ros2_ws/src/throw_robot)
With the system python3 (no mujoco) they are skipped, so `python3 -m pytest src/throw_robot/test/` still passes.
In the venv, ROS's pytest plugins (found via PYTHONPATH) need packages the venv lacks: switch them off with
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/venvs/mujoco/bin/python -m pytest test/test_physics_throw.py
NO module-level pytest.skip / importorskip here: with ROS's launch_testing plugin a module-level skip skipped the
WHOLE test folder (0 tests collected, found 2026-12-20) -> per-test skipif marker instead.
"""
import math
import os
import shutil
import sys

import numpy as np
import pytest

try:
    import mujoco
except ImportError:
    mujoco = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tools'))
import physics_throw as pt  # noqa: E402  (works without mujoco; only simulate() needs it)

pytestmark = pytest.mark.skipif(mujoco is None or shutil.which('xacro') is None,
                                reason='needs ~/venvs/mujoco/bin/python and a sourced ROS environment (xacro)')

# FROZEN copy (test/data): the live config/throw_lab_toss.yaml is tuned in the lab and may change any time
TOSS = os.path.join(HERE, 'data', 'toss_reference.yaml')


@pytest.fixture
def phys(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, 'OUT', str(tmp_path))          # model, cache and runs go to the test's own folder
    p = pt.load_physics()
    p['scene']['return_mechanism']['file'] = ''
    p['sim'].update(start='windup', return_to_pick=False, after=0.6, settle=0.2)
    return p


def run(phys, **kw):
    return pt.simulate(TOSS, phys, model_dir=os.path.join(pt.OUT, 'model'), verbose=False, **kw)


def test_ball_point_matches_the_designer(phys):
    # MuJoCo model (URDF base_link) vs design_throw's DH model (UR base frame = base_link turned 180 deg)
    th = pt.tt.load_throw(TOSS)
    ctx = pt.throw_context(th, phys)
    m, _ = pt.build_model(phys, ctx, os.path.join(pt.OUT, 'model'), verbose=False)
    d = mujoco.MjData(m)
    qa = [m.joint(j).qposadr[0] for j in pt.JOINTS]
    rng = np.random.default_rng(3)
    for q in rng.uniform(-math.pi, math.pi, size=(20, 6)):
        d.qpos[qa] = q
        mujoco.mj_forward(m, d)
        ref = pt.to_world(ctx['arm'].tcp(q))
        assert d.site_xpos[m.site('ball_center').id] == pytest.approx(ref, abs=1e-6)


def test_plan_is_the_controller_spline():
    # hermite() (position, velocity, acceleration) = tune_throw's controller Hermite; acceleration = d/dt velocity
    p0, v0, p1, v1, T = np.array([0.1, -1.0]), np.array([0.0, 0.3]), np.array([0.9, 0.2]), np.array([1.2, 0.0]), 0.7
    for t in np.linspace(0.0, T, 9):
        q, qd, qdd = pt.hermite(p0, v0, p1, v1, T, t)
        q_ref, qd_ref = pt.tt.hermite_state(p0, v0, p1, v1, T, t)
        assert q == pytest.approx(q_ref, abs=1e-12) and qd == pytest.approx(qd_ref, abs=1e-12)
        e = 1e-6
        num = (pt.hermite(p0, v0, p1, v1, T, min(t + e, T))[1] - pt.hermite(p0, v0, p1, v1, T, max(t - e, 0))[1]) / (
            min(t + e, T) - max(t - e, 0))
        assert qdd == pytest.approx(num, abs=1e-4)


def test_on_time_release_matches_the_model(phys):
    res = run(phys, gripper_delay=0.25)                     # delay = latency: fingers start at the release pose
    a, ev = res['a'], res['events']
    assert res['track_max'] < 1e-3                          # perfect servo really follows the plan
    assert a['grip']['margin'] > 100                        # friction reserve of the grip
    assert 0.0 < a['release_t'] - ev['open'] < 0.03         # free once the fingers moved the squash depth
    assert a['finger_travel_mm'] == pytest.approx(1.4, abs=0.5)
    mp, mv, _ = a['model_at_release']
    assert np.linalg.norm(a['release_pos'] - mp) < 0.002   # same place as the rigid-ball model
    assert abs(np.linalg.norm(a['release_vel']) - np.linalg.norm(mv)) < 0.1
    tch = a['touch']
    assert tch is not None and abs(tch['lateral']) < 0.01   # no sideways push from the opening fingers
    assert abs(tch['axis_dist'] - tch['model_on_open'][1]) < 0.03


def test_late_gripper_lands_shorter(phys):
    # toss: release still accelerating at the release pose, follow brakes -> a late gripper throws SHORT
    on_time = run(phys, gripper_delay=0.25)['a']['touch']['axis_dist']
    late = run(phys, gripper_delay=0.30)['a']['touch']['axis_dist']
    assert late < on_time - 0.05


def test_concave_mechanism_keeps_its_shape(phys, tmp_path):
    # A U-chute where the ball lands: it must land ON THE CHUTE FLOOR (centre z = wall + radius), not on a
    # convex lid over the walls (= what MuJoCo would do with the plain STL)
    stl = pt.make_test_chute(str(tmp_path / 'chute_mm.stl'), units='mm')
    th = pt.tt.load_throw(TOSS)
    ctx = pt.throw_context(th, phys)
    st = pt.tt.state_at(th, 0.0)
    hit, _ = pt.model_cross(ctx, pt.model_ball(ctx, *st)[2], 0.03)
    u = pt.to_world(ctx['plane'].u)
    phys['scene']['return_mechanism'].update(file=stl, units='mm', frame='base_link', position=[hit[0], hit[1], 0.0],
                                             rpy_deg=[0.0, 0.0, math.degrees(math.atan2(u[1], u[0]))])
    res = run(phys, gripper_delay=0.25)
    assert res['info']['mechanism']['parts'] >= 3
    tch = res['a']['touch']
    assert tch['pos'][2] == pytest.approx(0.01 + phys['ball']['radius'], abs=0.004)
    assert any(dist < pt.CLEARANCE_MAX for dist, *_ in res['clearance'].values())


def test_pendant_frame_and_units(tmp_path):
    pos, R = pt.mechanism_pose({'frame': 'base', 'position': [0.3, -0.2, 0.1], 'rpy_deg': [0, 0, 0]})
    assert pos == pytest.approx([-0.3, 0.2, 0.1])                           # pendant Base: x, y flipped
    assert R == pytest.approx(pt.rot_z(math.pi))
    stl = pt.make_test_chute(str(tmp_path / 'c.stl'), length=0.6, units='mm')
    V, F = pt.stl_mesh(stl, pt.UNITS['mm'])
    assert V[:, 0].max() - V[:, 0].min() == pytest.approx(0.6)
    with pytest.raises(ValueError):
        pt.mechanism_pose({'frame': 'tool0'})


def test_hull_stl_is_closed_and_outward(tmp_path):
    P = np.random.default_rng(0).normal(size=(200, 3))
    V, F = pt.hull_mesh(P)
    path = str(tmp_path / 'h.stl')
    pt.write_stl(path, V, F)
    V2, F2 = pt.stl_mesh(path)
    tri = V2[F2]
    volume = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    from scipy.spatial import ConvexHull
    assert volume == pytest.approx(ConvexHull(P).volume, rel=1e-5)        # positive = faces point outward

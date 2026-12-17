"""Tests for throw_robot/arm_geometry.py: the 3D envelope behind the ceiling check (numpy only, no ROS).

Run:  python3 -m pytest src/throw_robot/test/test_arm_geometry.py     (from ~/ros2_ws)
"""
import os
import sys

import numpy as np
import pytest

from throw_robot.arm_geometry import (ArmGeometry, hermite, hermite_samples, line_samples, PARTS, REACH_PARTS,
                                      STEP)

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, 'tools'))
import design_throw as dt  # noqa: E402

PICK = [4.45, -1.186, 2.13, -2.39, 4.71, 3.0892328]
CANDLE = [4.45, -1.5708, 0.0, -2.7828, 4.71, 3.0892]
G = ArmGeometry(0.025)


def test_kinematics_match_the_designer():
    # URDF chain (arm_hulls.CHAIN) vs the designer's UR10e DH model: same fingertip point for random poses
    # (z exactly; x/y up to the 180 deg turn between base_link and the DH base frame)
    arm = dt.Arm(float(np.linalg.norm(G.tcp)))
    Q = np.random.default_rng(3).uniform(-3.0, 3.0, size=(100, 6))
    F = G.frames(Q)
    tcp = np.einsum('nij,j->ni', F['tool0'][0], G.tcp) + F['tool0'][1]
    ref = np.array([arm.tcp(q) for q in Q])
    assert tcp[:, 2] == pytest.approx(ref[:, 2], abs=1e-9)
    assert tcp[:, :2] == pytest.approx(-ref[:, :2], abs=1e-9)


def test_highest_point_includes_the_housings_and_the_ball():
    h = G.heights(np.array([CANDLE]))
    ball_top = h['ball'][0][0]
    assert ball_top == pytest.approx(1.688, abs=0.002)        # the old candle: over the 1.55 m limit
    z, i = G.highest(np.array([CANDLE]))
    assert PARTS[i[0]] == 'ball' and z[0] == ball_top
    # housings are thicker than the joint axes: the forearm housing reaches ~6 cm beyond the elbow axis
    elbow_axis_z = G.frames(np.array([PICK]))['forearm_link'][1][0, 2]
    assert G.heights(np.array([PICK]))['forearm_link'][1][0] < elbow_axis_z - 0.05


def test_sampling_resolution_bounds_the_true_maximum():
    # Between two samples no point can rise more than r_max * (summed joint motion): the coarse samples plus
    # that bound must never be below the maximum found with 20x denser samples.
    rng = np.random.default_rng(7)
    for _ in range(5):
        a, b = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6)
        coarse = line_samples(a, b, step=0.05)
        fine = line_samples(a, b, step=0.0025)
        e = G.extremes(coarse)
        assert G.highest(fine)[0].max() <= e['high'] + 1e-9
        assert G.lowest(fine)[0].min() >= e['low'] - 1e-9
    S = line_samples(PICK, CANDLE)
    assert np.abs(np.diff(S, axis=0)).sum(axis=1).max() <= STEP + 1e-12
    assert G.extremes(S)['res'] == pytest.approx(G.r_max * STEP, rel=0.01)


def test_hermite_samples_follow_the_controller_spline():
    p0, p1 = np.array(PICK), np.array(CANDLE)
    v1 = np.array([0.0, 0.3, 0.5, 0.0, 0.0, 0.0])
    S = hermite_samples(p0, np.zeros(6), p1, v1, 1.2)
    assert S[0] == pytest.approx(p0) and S[-1] == pytest.approx(p1)
    assert np.abs(np.diff(S, axis=0)).sum(axis=1).max() <= STEP
    # derivative at the end = v1 (numerically)
    t = np.array([1.2 - 1e-6, 1.2])
    assert np.diff(hermite(p0, np.zeros(6), p1, v1, 1.2, t), axis=0)[0] / 1e-6 == pytest.approx(v1, abs=1e-4)


def test_reach_parts_and_ball_at_the_pick():
    # at the pick the fingertips are at the table (base plane): the ball sphere reaches just below z = 0
    zmin, i = G.lowest(np.array([PICK]))
    assert REACH_PARTS[i[0]] == 'ball' and -0.05 < zmin[0] < 0.0


def test_shoulder_pan_never_changes_a_height():
    # pan turns the whole arm about the vertical base axis: a base turn can't help (or hurt) the ceiling check
    Q = np.random.default_rng(5).uniform(-3.0, 3.0, size=(50, 6))
    turned = Q.copy()
    turned[:, 0] += 0.79
    for part in PARTS:
        assert G.heights(turned)[part][0] == pytest.approx(G.heights(Q)[part][0], abs=1e-12)
        assert G.heights(turned)[part][1] == pytest.approx(G.heights(Q)[part][1], abs=1e-12)

"""Tests for tools/tune_throw.py (offline tuning helper). No ROS needed."""
import os
import sys

import numpy as np
import pytest

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, 'tools'))
sys.path.insert(0, PKG)
import design_throw as dt  # noqa: E402
import tune_throw as tt  # noqa: E402
from throw_robot.arm_geometry import hermite  # noqa: E402
from throw_robot.tuning import append_trial, fmt_values  # noqa: E402

# FROZEN copy (test/data): the live config/throw_lab_toss.yaml is tuned in the lab and may change any time
TOSS = os.path.join(PKG, 'test', 'data', 'toss_reference.yaml')


def test_model_equals_the_designer():
    th = tt.load_throw(TOSS)
    m = tt.model(th['pick'])
    ctx = dict(m, s_target=np.sqrt(m['target'] ** 2 - m['plane'].e ** 2))
    miss = dt.miss(ctx, th['release'], th['v'])              # designer: landing error along the throwing plane
    assert tt.landing(th) == pytest.approx(np.hypot(ctx['s_target'] + miss, m['plane'].e), abs=1e-9)
    assert tt.landing(th) == pytest.approx(1.582, abs=0.002)                   # documented (x1.15 toss)


def test_hermite_state_is_the_controller_spline():
    rng = np.random.default_rng(3)
    p0, v0, p1, v1 = rng.normal(size=(4, 6))
    for t in np.linspace(0.0, 0.7, 8):
        q, qd = tt.hermite_state(p0, v0, p1, v1, 0.7, t)
        assert q == pytest.approx(hermite(p0, v0, p1, v1, 0.7, np.array([t]))[0], abs=1e-12)
        e = 1e-6
        fd = (tt.hermite_state(p0, v0, p1, v1, 0.7, t + e)[0]
              - tt.hermite_state(p0, v0, p1, v1, 0.7, t - e)[0]) / (2 * e)
        assert qd == pytest.approx(fd, abs=1e-6)


def test_speed_scale_keeps_the_path_and_limits_scale_as_expected():
    th, fast = tt.load_throw(TOSS), tt.load_throw(TOSS, 1.1)
    for f in np.linspace(-1.0, 1.0, 9):                     # same pose at the same FRACTION of the segment
        a = tt.state_at(th, f * (th['T'] if f < 0 else th['Tf']))
        b = tt.state_at(fast, f * (fast['T'] if f < 0 else fast['Tf']))
        assert b[0] == pytest.approx(a[0], abs=1e-12) and b[1] == pytest.approx(a[1] * 1.1, abs=1e-12)
    la, lb = tt.swing_limits(th), tt.swing_limits(fast)
    assert lb['peak_vel'] == pytest.approx(la['peak_vel'] * 1.1, rel=1e-6)
    assert lb['peak_acc'] == pytest.approx(la['peak_acc'] * 1.21, rel=1e-6)
    assert la['peak_acc'] == pytest.approx(4.84, abs=0.01) and not la['problems']
    assert tt.max_scale(th) == pytest.approx(np.sqrt(5.0 / la['peak_acc']), rel=1e-6)   # acceleration binds
    assert lb['problems'] and 'acceleration' in lb['problems'][1]


def test_early_and_late_opening_both_throw_short():
    th = tt.load_throw(TOSS)
    on_time = tt.landing(th)
    assert tt.landing(th, -0.05) < on_time and tt.landing(th, +0.05) < on_time
    assert tt.landing(th, -th['T'] - 0.01) is None                             # before the swing even starts


def write_trials(path, settings, delay, bias, robot='real'):
    """Fake lab data made with the model itself: known real gripper delay + bias."""
    for k, lat in settings:
        th = tt.load_throw(TOSS, k, lat)
        landed = tt.landing(th, delay - lat) + bias
        append_trial(path, {'time': 't', 'robot': robot, 'config': 'throw_lab_toss.yaml', 'cycle': 1,
                            'speed_scale': k, 'latency': lat, 'slider': '1.000', 'release_error_ms': '0.0',
                            'swing_time': th['T'], 'follow_time': th['Tf'], 'windup': fmt_values(th['windup']),
                            'release': fmt_values(th['release']), 'follow': fmt_values(th['follow']),
                            'release_velocity': fmt_values(th['v']), 'landing_m': f'{landed:.4f}'})


def test_fit_recovers_the_real_gripper_delay_and_bias(tmp_path):
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(1.0, 0.25), (1.0, 0.15), (0.95, 0.20), (1.0, 0.10)], delay=0.12, bias=-0.06)
    f = tt.fit(path, TOSS, verbose=False)
    assert f['delay'] == pytest.approx(0.12, abs=0.002) and f['bias'] == pytest.approx(-0.06, abs=0.002)
    assert f['fit_bias'] and f['rms'] < 0.001
    s = tt.suggest(TOSS, path, verbose=False)
    assert s['latency'] == pytest.approx(0.12, abs=0.0026)                    # open on time
    assert s['reaches'] and s['landing'] == pytest.approx(1.5, abs=0.002) and not s['problems']


def test_one_setting_cannot_separate_delay_and_bias_and_says_so(tmp_path):
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(1.0, 0.25)] * 3, delay=0.15, bias=0.0)               # all at the same knobs
    f = tt.fit(path, TOSS, verbose=False)
    assert not f['fit_bias'] and f['bias'] == 0.0
    # 100 ms early: a late opening that throws just as short also fits -> reported as ambiguous
    assert f['delay'] == pytest.approx(0.15, abs=0.002) or any(abs(a - 0.15) < 0.003 for a in f['alternatives'])
    assert f['alternatives']


def test_sim_trials_are_ignored_unless_asked(tmp_path):
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(1.0, 0.25), (1.0, 0.15)], delay=0.2, bias=0.0, robot='sim')
    assert tt.fit(path, TOSS, verbose=False) is None
    assert tt.fit(path, TOSS, include_sim=True, verbose=False)['delay'] == pytest.approx(0.2, abs=0.002)


def test_suggest_reports_when_the_limits_stop_it(tmp_path):
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(1.0, 0.25), (1.0, 0.15)], delay=0.25, bias=-0.30)    # lands 30 cm short of the model
    s = tt.suggest(TOSS, path, verbose=False)
    assert not s['reaches'] and not s['problems']                             # best it can do inside the limits
    assert s['speed_scale'] <= tt.max_scale(tt.load_throw(TOSS, 1.0, s['latency'])) + 1e-9


def test_slider_noise_is_not_a_second_knob_setting(tmp_path):
    # found in the mock 2026-12-20: same knobs, measured slider 0.984 / 0.991 -> was counted as 2 settings and a
    # meaningless +36 cm bias was fitted
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(0.95, 0.2), (0.95, 0.2)], delay=0.15, bias=0.0)
    rows = open(path).read().replace(',1.000,', ',0.984,', 1)
    open(path, 'w').write(rows)
    f = tt.fit(path, TOSS, verbose=False)
    assert not f['fit_bias'] and f['bias'] == 0.0
    assert tt.trial_slider({'slider': '0.984'}) == 1.0 and tt.trial_slider({'slider': '0.5'}) == 0.5


def test_pick_with_another_pan_does_not_hide_the_trials(tmp_path):
    # 2026-12-21: pick taught on the pendant at pan 4.4455, swing stays at 4.45 -> fit skipped EVERY trial
    # (compared the trials' pan with the PICK) and the model took its throwing plane from the pick
    path = str(tmp_path / 'trials.csv')
    write_trials(path, [(1.0, 0.25), (1.0, 0.15), (0.95, 0.20)], delay=0.12, bias=-0.06)
    text = open(TOSS).read()
    old_pick = '      pick: [4.45, -1.186, 2.13, -2.39, 4.71, 3.0892328]'
    assert old_pick in text
    other = tmp_path / 'other_pick.yaml'
    other.write_text(text.replace(old_pick, '      pick: [4.4455, -0.7177, 1.3453, -2.3778, 4.7077, 3.0892328]'))
    assert tt.landing(tt.load_throw(str(other))) == pytest.approx(tt.landing(tt.load_throw(TOSS)), abs=1e-12)
    f = tt.fit(path, str(other), verbose=False)
    assert f is not None and f['n'] == 3
    assert f['delay'] == pytest.approx(0.12, abs=0.002) and f['bias'] == pytest.approx(-0.06, abs=0.002)

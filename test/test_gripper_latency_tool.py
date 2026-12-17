"""Tests for the plain-Python parts of tools/measure_gripper_latency.py (statistics, histogram, CSV, compare).

Run:  python3 -m pytest src/throw_robot/test/test_gripper_latency_tool.py     (from ~/ros2_ws, sourced)
"""
import datetime
import math
import os
import sys

import pytest

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, 'tools'))
import measure_gripper_latency as mgl  # noqa: E402


def test_stats_and_uniform_half_width():
    # delays spread evenly over one 100 ms control cycle (10 Hz) -> half width ~50 ms (the designer's jitter)
    ms = [150 + 100 * (k + 0.5) / 1000 - 50 for k in range(1000)]
    st = mgl.stats(ms)
    assert st['n'] == 1000 and st['mean'] == pytest.approx(150.0)
    assert st['half_width'] == pytest.approx(50.0, rel=0.01)
    assert st['min'] == pytest.approx(100.05) and st['max'] == pytest.approx(199.95)
    assert mgl.stats([]) is None
    assert mgl.stats([42.0])['std'] == 0.0


def test_histogram_counts_every_sample():
    ms = [207, 227, 323, 269, 226, 250, 251, 299]
    lines = mgl.histogram(ms)
    assert sum(int(line.split()[-1]) for line in lines) == len(ms)
    assert len(lines) <= 15
    assert len(mgl.histogram(list(range(0, 1000, 7)))) <= 15            # wide range -> wider bins
    assert mgl.histogram([]) == []


def test_csv_name_has_setup_rate_and_date():
    when = datetime.datetime(2026, 12, 17, 15, 30)
    assert mgl.csv_name('real', 25, when) == 'gripper_latency_real_25Hz_2026-12-17_1530.csv'
    assert mgl.csv_name('mock', 10.0, when) == 'gripper_latency_mock_10Hz_2026-12-17_1530.csv'


def test_csv_round_trip_and_compare(tmp_path, capsys):
    paths = []
    for rate, base in ((10, 250.0), (50, 40.0)):
        rows = []
        for trial in range(1, 6):
            for command, extra in (('close', 30.0), ('open', 0.0)):
                rows.append({'date': '2026-12-17T15:30:00', 'setup': 'real', 'rate_hz': rate, 'trial': trial,
                             'command': command, 'delay_ms': f'{base + extra + trial:.2f}',
                             'final_position_mm': '0.50'})
        rows.append({'date': '2026-12-17T15:30:00', 'setup': 'real', 'rate_hz': rate, 'trial': 6,
                     'command': 'open', 'delay_ms': '', 'final_position_mm': '24.70'})   # no motion: skipped
        path = tmp_path / f'run_{rate}.csv'
        mgl.write_csv(path, rows)
        paths.append(str(path))
    label, delays = mgl.read_csv(paths[0])
    assert label == 'real 10 Hz 2026-12-17T15:30'
    assert delays['open'] == [251.0, 252.0, 253.0, 254.0, 255.0]
    assert len(delays['close']) == 5
    mgl.compare(paths)
    out = capsys.readouterr().out
    assert 'real 10 Hz' in out and 'real 50 Hz' in out
    assert f"{math.sqrt(3) * mgl.stats(delays['open'])['std']:9.1f}" in out

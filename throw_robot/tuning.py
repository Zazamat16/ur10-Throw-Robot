"""Tuning helpers shared by throw_node (writes the trial log) and tools/tune_throw.py (reads it). No ROS imports.

Trial log = one CSV row per finished swing. throw_node fills everything except landing_m and note; you add
where the ball landed (horizontal distance from the robot's base axis, metres), e.g.
    python3 tools/tune_throw.py land 1.42
"""
import csv
import os

SPEED_SCALE_RANGE = (0.3, 1.5)          # swing.speed_scale outside this is almost surely a typo
DEFAULT_TRIALS = '~/throw_trials/trials.csv'
# Poses / velocities are space-separated, YAML joint order (pan, lift, elbow, wrist_1, wrist_2, wrist_3).
TRIAL_FIELDS = ['time', 'robot', 'config', 'cycle', 'speed_scale', 'latency', 'trigger', 'slider',
                'release_error_ms', 'arm_speed_at_release', 'planned_speed_at_release', 'swing_time', 'follow_time',
                'windup', 'release', 'follow', 'release_velocity', 'landing_m', 'note']


def cubic_peak_acceleration(p0, v0, p1, v1, duration):
    """Largest |acceleration| of the controller's cubic between (p0, v0) and (p1, v1). The acceleration of a
    cubic is linear in time, so the largest value is at one of the two ends."""
    T = duration
    c2 = (3 * (p1 - p0) - (2 * v0 + v1) * T) / T ** 2
    c3 = (-2 * (p1 - p0) + (v0 + v1) * T) / T ** 3
    return max(abs(2 * c2), abs(2 * c2 + 6 * c3 * T))


def params_file_from_argv(argv):
    """The --params-file given on the command line (for the trial log), '' if none."""
    for a, b in zip(argv, argv[1:]):
        if a == '--params-file':
            return b
    return ''


def fmt_values(values):
    return ' '.join(f'{v:.6g}' for v in values)


def parse_values(text):
    return [float(x) for x in text.split()]


def append_trial(path, row):
    """Append one swing to the trial CSV (header written when the file is new). Returns the absolute path."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new:
        with open(path, newline='') as f:
            header = next(csv.reader(f), [])
        if header != TRIAL_FIELDS:
            raise ValueError(f'{path} has other columns (older format?): use another log.trials_file')
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in TRIAL_FIELDS})
    return path


def read_trials(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_trials(path, rows):
    """Rewrite the whole file (used to fill in landing_m / note)."""
    path = os.path.expanduser(path)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in TRIAL_FIELDS})
    os.replace(tmp, path)


def set_landing(path, landing_m, row=None, note=None):
    """Fill landing_m (and optionally note) of trial `row` (1-based), or of the LAST row that has no landing yet.
    Returns (row number, row)."""
    rows = read_trials(path)
    if not rows:
        raise ValueError(f'no trials in {path}')
    if row is None:
        open_rows = [i for i, r in enumerate(rows) if not r.get('landing_m')]
        if not open_rows:
            raise ValueError('every trial already has a landing: give --row N to overwrite one')
        i = open_rows[-1]
    else:
        if not 1 <= row <= len(rows):
            raise ValueError(f'row must be 1..{len(rows)}')
        i = row - 1
    rows[i]['landing_m'] = f'{float(landing_m):.3f}'
    if note is not None:
        rows[i]['note'] = note
    write_trials(path, rows)
    return i + 1, rows[i]

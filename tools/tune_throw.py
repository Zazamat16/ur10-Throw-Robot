#!/usr/bin/env python3
"""tune_throw.py: offline helper for throw_node's two tuning knobs (no ROS, moves nothing).

Knobs (throw_node command line, no file editing):
    -p swing.speed_scale:=1.05    same swing path, 5 % faster (release velocities x k, swing + follow times / k)
    -p gripper.latency:=0.15      "open" is sent this long before the arm reaches the release pose

The model = tools/design_throw.py (UR10e kinematics, ball point 0.157 m along tool0, no air drag). The one thing it
can't know is the REAL gripper delay (command -> fingers let go): `gripper_delay` below. If it differs from the
latency setting, the ball leaves early (delay < latency) or late (delay > latency).

Python:
    import sys; sys.path.insert(0, 'tools'); import tune_throw as tt
    tt.predict('config/throw_lab_toss.yaml', speed_scale=1.05, latency=0.15, gripper_delay=0.10)
    tt.table('config/throw_lab_toss.yaml', scales=[0.95, 1.0, 1.05], latencies=[0.1, 0.15, 0.2, 0.25])
    tt.land(1.42)                                  # where the last logged throw landed (m from the base axis)
    tt.suggest('config/throw_lab_toss.yaml')       # fit the real gripper delay + model bias, propose knobs
Command line (from ~/ros2_ws/src/throw_robot):
    python3 tools/tune_throw.py predict --scale 1.05 --latency 0.15 --gripper-delay 0.10
    python3 tools/tune_throw.py table --scales 0.95 1 1.05 --latencies 0.1 0.15 0.2 0.25 --gripper-delay 0.1
    python3 tools/tune_throw.py land 1.42 [--row N] [--note "ball slipped"]
    python3 tools/tune_throw.py show
    python3 tools/tune_throw.py suggest [--target 1.5] [--include-sim]
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)
import design_throw as dt  # noqa: E402
from throw_robot.arm_geometry import ArmGeometry, hermite_samples, LABEL  # noqa: E402
from throw_robot.tuning import (cubic_peak_acceleration, DEFAULT_TRIALS, parse_values, read_trials,  # noqa: E402
                                set_landing, SPEED_SCALE_RANGE)

DEFAULT_CONFIG = os.path.join(PKG, 'config', 'throw_lab_toss.yaml')
DESIGN_CONFIG = os.path.join(PKG, 'config', 'design_throw.yaml')
PLANAR = dt.PLANAR                       # shoulder_lift, elbow, wrist_1
OFFSETS_MS = (-100, -50, 0, 50, 100)
SLIDER_FULL = 0.97                       # measured slider >= this = 100 % (measurement noise)


# ---------------------------------------------------------------------------------------------------------------
# A throw = the swing throw_node will send (after speed_scale), as plain numbers
# ---------------------------------------------------------------------------------------------------------------
def load_throw(config, speed_scale=1.0, latency=None):
    """Read a throw_node params file and apply the knobs exactly like throw_node does."""
    with open(config) as f:
        p = yaml.safe_load(f)['throw_node']['ros__parameters']
    v = np.zeros(6)
    for k in PLANAR:
        v[k] = float(p['swing']['release_velocity'].get(dt.JOINTS[k], 0.0))
    arm, safety = p.get('arm', {}), p.get('safety', {})
    th = {'name': os.path.basename(config), 'pick': np.array(p['poses']['pick'], dtype=float),
          'windup': np.array(p['poses']['windup'], dtype=float),
          'release': np.array(p['poses']['release'], dtype=float),
          'follow': np.array(p['poses']['follow'], dtype=float), 'v': v,
          'T': float(p['timing']['swing']), 'Tf': float(p['timing']['follow']),
          'latency': float(p.get('gripper', {}).get('latency', 0.0)) if latency is None else float(latency),
          'max_vel': float(arm['max_joint_velocity']), 'max_acc': float(arm.get('max_joint_acceleration', 5.0)),
          'max_height': float(safety.get('max_height', 1.55)), 'ball_radius': float(safety.get('ball_radius', 0.025)),
          'speed_scale': 1.0}
    return scaled(th, speed_scale)


def scaled(th, k):
    """Same path, k times faster (= swing.speed_scale, and also what the pendant slider does: k = slider)."""
    out = dict(th)
    out.update(v=th['v'] * k, T=th['T'] / k, Tf=th['Tf'] / k, speed_scale=th['speed_scale'] * k)
    return out


def throw_from_trial(row, template):
    """The swing a logged trial REALLY ran (scaled values are in the row); limits/pick from the template."""
    th = dict(template)
    th.update(windup=np.array(parse_values(row['windup'])), release=np.array(parse_values(row['release'])),
              follow=np.array(parse_values(row['follow'])), v=np.array(parse_values(row['release_velocity'])),
              T=float(row['swing_time']), Tf=float(row['follow_time']), latency=float(row['latency']),
              speed_scale=float(row['speed_scale'] or 1.0), name=row.get('config', ''))
    return th


def trial_slider(row):
    """Pendant slider of a logged throw. throw_node measures it (measured / planned speed); at 100 % that reads
    0.98-1.00 (noise), so readings >= 0.97 count as 100 % and only a clearly lowered slider is used."""
    s = float(row.get('slider') or 1.0)
    return 1.0 if s >= SLIDER_FULL else s


def hermite_state(p0, v0, p1, v1, T, t):
    """Position and velocity of the controller's cubic (Hermite) segment at time t in [0, T]."""
    s = t / T
    h = (2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2)
    d = (6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s)
    q = h[0] * p0 + h[1] * T * v0 + h[2] * p1 + h[3] * T * v1
    qd = (d[0] * p0 + d[1] * T * v0 + d[2] * p1 + d[3] * T * v1) / T
    return q, qd


def state_at(th, dt_s):
    """Joint positions + velocities dt_s seconds after the arm passes the release pose (negative = before).
    None if that is before the swing starts (the ball would leave at the windup)."""
    zero = np.zeros(6)
    if dt_s <= 0.0:
        t = th['T'] + dt_s
        if t < 0.0:
            return None
        return hermite_state(th['windup'], zero, th['release'], th['v'], th['T'], t)
    if dt_s >= th['Tf']:
        return th['follow'], zero
    return hermite_state(th['release'], th['v'], th['follow'], zero, th['Tf'], dt_s)


# ---------------------------------------------------------------------------------------------------------------
# Model: where does the ball land?
# ---------------------------------------------------------------------------------------------------------------
_MODEL = {}


def model(pose, design_config=DESIGN_CONFIG):
    """Kinematics + throwing plane (from a SWING pose: since 2026-12-21 the pick may have another pan/wrist_2) +
    target, cached per pan / wrist setting."""
    key = (design_config, tuple(np.round(pose, 6)))
    if key not in _MODEL:
        with open(design_config) as f:
            cfg = yaml.safe_load(f)
        tool = cfg.get('tool', {})
        arm = dt.Arm(float(tool.get('tcp_offset', 0.157)), tool.get('kinematics_file'))
        _MODEL[key] = {'arm': arm, 'plane': dt.Plane(arm, pose), 'height': float(cfg['target']['height']),
                       'target': float(cfg['target']['distance'])}
    return _MODEL[key]


def ball(th, dt_s=0.0):
    """Ball state when the fingers let go dt_s after the release pose: dict (speed, angle, landing) or None."""
    st = state_at(th, dt_s)
    if st is None:
        return None
    m = model(th['release'])                    # throwing plane = the swing's pan/wrists (not the pick's)
    s0, z0, vs, vz = dt.ball_from(m, st[0], st[1])
    hit = dt.landing(s0, z0, vs, vz, m['height'])
    return {'speed': math.hypot(vs, vz), 'angle': math.degrees(math.atan2(vz, vs)), 'height': z0,
            'landing': None if hit is None else math.hypot(hit[0], m['plane'].e)}


def landing(th, opening_error=0.0):
    """Landing distance from the base axis (m) when the gripper lets go `opening_error` s after the planned
    moment (+ = late, - = early). None = the ball never comes down to the target height / leaves before the swing."""
    b = ball(th, opening_error)
    return None if b is None else b['landing']


# ---------------------------------------------------------------------------------------------------------------
# Limits: the same rules throw_node checks for the swing
# ---------------------------------------------------------------------------------------------------------------
def swing_limits(th):
    """Peak joint speed + acceleration of both swing segments, and what breaks a limit."""
    zero = np.zeros(6)
    segs = ((th['windup'], zero, th['release'], th['v'], th['T']),
            (th['release'], th['v'], th['follow'], zero, th['Tf']))
    peak_v = peak_a = 0.0
    for p0, v0, p1, v1, T in segs:
        for t in np.linspace(0.0, T, 201):
            peak_v = max(peak_v, float(np.max(np.abs(hermite_state(p0, v0, p1, v1, T, t)[1]))))
        for k in PLANAR:
            peak_a = max(peak_a, cubic_peak_acceleration(p0[k], v0[k], p1[k], v1[k], T))
    problems = []
    if peak_v > th['max_vel'] + 1e-9:
        problems.append(f"peak speed {peak_v:.2f} rad/s > arm.max_joint_velocity {th['max_vel']}")
    if peak_a > th['max_acc'] + 1e-9:
        problems.append(f"acceleration {peak_a:.2f} rad/s^2 > arm.max_joint_acceleration {th['max_acc']}")
    if th['latency'] >= th['T']:
        problems.append(f"gripper.latency {th['latency']} s >= swing time {th['T']:.3f} s")
    lo, hi = SPEED_SCALE_RANGE
    if not lo <= th['speed_scale'] <= hi:
        problems.append(f"swing.speed_scale {th['speed_scale']:.3f} outside [{lo}, {hi}]")
    return {'peak_vel': peak_v, 'peak_acc': peak_a, 'problems': problems}


def max_scale(th):
    """Largest extra speed_scale factor on top of th that keeps speed and acceleration inside the limits
    (speed grows with k, acceleration with k^2)."""
    lim = swing_limits(th)
    return min(th['max_vel'] / lim['peak_vel'], math.sqrt(th['max_acc'] / lim['peak_acc']))


def swing_heights(th):
    """Highest point of arm + Hand-E + ball along swing and follow (the path does not depend on speed_scale)."""
    geo = ArmGeometry(th['ball_radius'])
    zero = np.zeros(6)
    out = []
    for what, S in (('windup -> release', hermite_samples(th['windup'], zero, th['release'], th['v'], th['T'])),
                    ('release -> follow', hermite_samples(th['release'], th['v'], th['follow'], zero, th['Tf']))):
        e = geo.extremes(S)
        out.append((what, e['high'], LABEL[e['high_part']]))
    return out


# ---------------------------------------------------------------------------------------------------------------
# User functions
# ---------------------------------------------------------------------------------------------------------------
def predict(config=DEFAULT_CONFIG, speed_scale=1.0, latency=None, gripper_delay=None, slider=1.0,
            offsets_ms=OFFSETS_MS, verbose=True):
    """What happens with these knobs? gripper_delay = the REAL gripper delay you assume (default: = latency, i.e.
    the gripper opens exactly on time). slider = pendant speed slider (1.0 = 100 %)."""
    th = load_throw(config, speed_scale, latency)
    delay = th['latency'] if gripper_delay is None else float(gripper_delay)
    err = delay - th['latency']                             # > 0: the fingers let go late
    run = scaled(th, slider)                                # what the arm really does at that slider
    lim = swing_limits(th)                                  # limits are checked at 100 % (= throw_node)
    b = ball(run, err)
    rows = [(ms, landing(run, err + ms / 1000.0)) for ms in offsets_ms]
    target = model(th['release'])['target']
    res = {'config': th['name'], 'speed_scale': speed_scale, 'latency': th['latency'], 'gripper_delay': delay,
           'opening_error_ms': err * 1000, 'slider': slider, 'ball': b, 'landing': None if b is None else b['landing'],
           'target': target, 'jitter': rows, 'max_extra_scale': max_scale(th), **lim}
    if verbose:
        print(f"{th['name']}: swing.speed_scale {speed_scale}, gripper.latency {th['latency']} s, real gripper "
              f"delay {delay} s -> fingers let go {err * 1000:+.0f} ms vs the release pose"
              + (f', slider {slider:.0%}' if slider != 1.0 else ''))
        print(f"  swing {th['T']:.3f} s + follow {th['Tf']:.3f} s, peak {lim['peak_vel']:.2f} rad/s "
              f"(limit {th['max_vel']}), acceleration {lim['peak_acc']:.2f} rad/s^2 (limit {th['max_acc']})")
        if b is None:
            print('  ball leaves before the swing starts: latency far too large for this swing')
        else:
            where = 'never comes down to the target height' if b['landing'] is None else (
                f"lands {b['landing']:.3f} m from the base axis ({(b['landing'] - target) * 100:+.1f} cm vs the "
                f"{target} m target)")
            print(f"  ball {b['speed']:.2f} m/s at {b['angle']:+.1f} deg from {b['height']:.2f} m high: {where}")
        print('  gripper jitter: ' + ', '.join(f'{ms:+d} ms -> ' + ('-' if x is None else f'{x:.2f} m')
                                               for ms, x in rows))
        print('  ' + ('LIMITS OK' if not lim['problems'] else 'REFUSED by throw_node: ' + '; '.join(lim['problems']))
              + f"; at most speed_scale {speed_scale * res['max_extra_scale']:.3f} fits the limits")
    return res


def table(config=DEFAULT_CONFIG, scales=(0.95, 1.0, 1.05), latencies=(0.1, 0.15, 0.2, 0.25), gripper_delay=None,
          verbose=True):
    """Landing distance for every speed_scale x latency (gripper_delay = assumed real delay, default = the
    config's latency). '!' = throw_node would refuse it (speed / acceleration / latency limit)."""
    base = load_throw(config)
    delay = base['latency'] if gripper_delay is None else float(gripper_delay)
    grid = {}
    for k in scales:
        for lat in latencies:
            th = load_throw(config, k, lat)
            grid[(k, lat)] = (landing(th, delay - lat), not swing_limits(th)['problems'])
    if verbose:
        print(f"{base['name']}: landing distance [m] from the base axis, real gripper delay {delay} s "
              f"(target {model(base['release'])['target']} m; '!' = refused by throw_node)")
        print('  speed_scale \\ latency ' + ''.join(f'{lat:>9.3f}' for lat in latencies))
        for k in scales:
            cells = ''.join(f"{'-' if x is None else f'{x:.3f}'}{'' if ok else '!':1s}".rjust(9)
                            for x, ok in (grid[(k, lat)] for lat in latencies))
            print(f'  {k:>21.3f} {cells}')
    return grid


def land(landing_m, trials=DEFAULT_TRIALS, row=None, note=None):
    """Write where the ball landed into the trial log (last row without a landing, or row N)."""
    n, r = set_landing(trials, landing_m, row, note)
    print(f"trial {n} ({r['time']}, {r['config']}, speed_scale {r['speed_scale']}, latency {r['latency']}): "
          f"landing {r['landing_m']} m" + (f", note '{r['note']}'" if r.get('note') else ''))
    return r


def show(trials=DEFAULT_TRIALS, config=DEFAULT_CONFIG):
    rows = read_trials(trials)
    template = load_throw(config)
    print(f'{len(rows)} trial(s) in {os.path.expanduser(trials)}; model = landing if the gripper opened exactly on '
          f'time')
    print('    #  time                 robot config                     scale  latency slider  error_ms  '
          'model_m  landed_m  note')
    for i, r in enumerate(rows, 1):
        th = scaled(throw_from_trial(r, template), trial_slider(r))
        x = landing(th)
        print(f"  {i:3d}  {r['time']:20s} {r['robot']:5s} {r['config'][:26]:26s} {float(r['speed_scale']):5.3f} "
              f"{float(r['latency']):7.3f} {r['slider'] or '-':>6s} {r['release_error_ms'] or '-':>9s} "
              f"{'-' if x is None else f'{x:.3f}':>8s} {r['landing_m'] or '-':>9s}  {r.get('note', '')}")
    return rows


def fit(trials=DEFAULT_TRIALS, config=DEFAULT_CONFIG, include_sim=False, verbose=True):
    """Fit the REAL gripper delay D (s) and a landing bias b (m, model error: drag, slip, calibration) to the logged
    throws that have a landing:  landed_i = model(swing_i, opening error D - latency_i + release_error_i) + b.
    b is only fitted when the trials used at least two different knob settings (else D and b can't be told apart).
    Returns dict(delay, bias, rms, n, alternatives) or None."""
    template = load_throw(config)
    used = []
    for r in read_trials(trials):
        if not r.get('landing_m') or (r['robot'] != 'real' and not include_sim):
            continue
        if abs(parse_values(r['release'])[0] - template['release'][0]) > 1e-3:
            continue                                        # other pan = other throwing plane
        th = scaled(throw_from_trial(r, template), trial_slider(r))
        knobs = (round(float(r['speed_scale'] or 1.0) * trial_slider(r), 2), round(float(r['latency']), 3))
        used.append((th, float(r['latency']), float(r['release_error_ms'] or 0.0) / 1000.0, float(r['landing_m']),
                     knobs))
    if not used:
        if verbose:
            print('no trials with a landing' + ('' if include_sim else ' on the REAL robot (--include-sim for mock)'))
        return None
    settings = {knobs for *_, knobs in used}                # different knob settings (not slider noise)
    fit_bias = len(settings) >= 2
    delays = np.arange(0.0, 0.5001, 0.001)
    sse = np.full(len(delays), np.inf)
    bias = np.zeros(len(delays))
    for j, D in enumerate(delays):
        pred = [landing(th, D - lat + e) for th, lat, e, _, _ in used]
        if any(p is None for p in pred):
            continue
        res = np.array([u[3] - p for u, p in zip(used, pred)])
        bias[j] = res.mean() if fit_bias else 0.0
        sse[j] = float(np.sum((res - bias[j]) ** 2))
    j = int(np.argmin(sse))
    rms = math.sqrt(sse[j] / len(used))
    # other local minima that fit almost as well (early vs late can look alike: landing peaks when on time)
    alts = []
    for i in range(len(delays)):                            # local minima (window +-10 ms), one per flat stretch
        window = sse[max(0, i - 10):i + 11]
        if (np.isfinite(sse[i]) and sse[i] <= window.min() and math.sqrt(sse[i] / len(used)) <= rms + 0.01
                and all(abs(delays[i] - x) > 0.02 for x in [delays[j]] + alts)):
            alts.append(float(delays[i]))
    out = {'delay': float(delays[j]), 'bias': float(bias[j]), 'rms': rms, 'n': len(used), 'fit_bias': fit_bias,
           'alternatives': alts}
    if verbose:
        if abs(out['bias']) > 0.25:
            print(f"  WARNING: model bias {out['bias'] * 100:+.0f} cm is large: check the measurements (distance from "
                  f"the base AXIS, first touch) and that the trials belong to this config")
        print(f"fit from {len(used)} throw(s), {len(settings)} knob setting(s): real gripper delay "
              f"{out['delay'] * 1000:.0f} ms" + (f", model bias {out['bias'] * 100:+.1f} cm" if fit_bias else
                                                 ' (bias NOT fitted: vary latency or speed_scale to get it)')
              + f", rms {rms * 100:.1f} cm")
        if alts:
            print('  AMBIGUOUS: delay ' + ', '.join(f'{a * 1000:.0f} ms' for a in alts) + ' fits about as well (early '
                  'and late opening both throw short). Throw at another gripper.latency to tell them apart.')
    return out


def suggest(config=DEFAULT_CONFIG, trials=DEFAULT_TRIALS, target=None, include_sim=False, verbose=True):
    """Knobs for the next throws: latency = the fitted real gripper delay (opens on time = furthest + least sensitive
    point), speed_scale so that model + bias hits the target. Without trials: the config's latency, no bias."""
    f = fit(trials, config, include_sim, verbose)
    th0 = load_throw(config)
    delay = th0['latency'] if f is None else f['delay']
    bias = 0.0 if f is None else f['bias']
    target = model(th0['release'])['target'] if target is None else float(target)
    latency = round(delay / 0.005) * 0.005
    base = load_throw(config, 1.0, latency)
    k_max = max_scale(base)
    lo = SPEED_SCALE_RANGE[0]

    def miss(k):
        x = landing(scaled(base, k), delay - latency)
        return -1.0 if x is None else x + bias - target

    if miss(min(k_max, SPEED_SCALE_RANGE[1])) < 0:          # even the fastest allowed throw is short
        k, reach = min(k_max, SPEED_SCALE_RANGE[1]), False
    elif miss(lo) > 0:
        k, reach = lo, False
    else:
        a, b = lo, min(k_max, SPEED_SCALE_RANGE[1])
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if miss(m) < 0 else (a, m)
        k, reach = b, True
    k = min(round(k, 3), math.floor(min(k_max, SPEED_SCALE_RANGE[1]) * 1000) / 1000)   # never round past a limit
    th = scaled(base, k)
    lim = swing_limits(th)
    ambiguous = f is not None and bool(f['alternatives'])
    out = {'speed_scale': k, 'latency': latency, 'delay': delay, 'bias': bias, 'reaches': reach, 'ambiguous': ambiguous,
           'landing': (landing(th, delay - latency) or 0.0) + bias, 'target': target, **lim}
    if verbose:
        print(f"suggestion for {th0['name']} (target {target} m):  -p swing.speed_scale:={k} "
              f"-p gripper.latency:={latency:.3f}")
        print(f"  model{' + bias' if bias else ''}: lands {out['landing']:.3f} m, peak {lim['peak_vel']:.2f} rad/s "
              f"(limit {th['max_vel']}), acceleration {lim['peak_acc']:.2f} rad/s^2 (limit {th['max_acc']})")
        if ambiguous:
            other = f['alternatives'][0]
            print(f"  NOT SURE YET: the throws also fit a real delay of {other * 1000:.0f} ms. Before trusting this, "
                  f"throw 2-3 balls at -p gripper.latency:={min(max(other, 0.05), 0.35):.2f} (the other candidate): "
                  f"then run suggest again")
        if not reach:
            need = load_throw(config, 1.0, latency)
            # speed_scale the target would need, ignoring the limits
            a, b = lo, SPEED_SCALE_RANGE[1]
            if miss(b) >= 0:
                for _ in range(60):
                    m = (a + b) / 2
                    a, b = (m, b) if miss(m) < 0 else (a, m)
                t = scaled(need, b)
                tl = swing_limits(t)
                print(f"  CAN'T REACH {target} m inside the limits. It would need speed_scale {b:.3f}: peak "
                      f"{tl['peak_vel']:.2f} rad/s, acceleration {tl['peak_acc']:.2f} rad/s^2 -> raise "
                      f"arm.max_joint_velocity / arm.max_joint_acceleration (lab supervisor), or redesign "
                      f"(design_throw.py --style toss --distance ...)")
            else:
                print(f"  CAN'T REACH {target} m even at speed_scale {SPEED_SCALE_RANGE[1]}: redesign")
    return out


# ---------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, trials=False):
        p.add_argument('--config', default=DEFAULT_CONFIG, help='throw_node params file (default throw_lab_toss.yaml)')
        if trials:
            p.add_argument('--trials', default=DEFAULT_TRIALS, help=f'trial log (default {DEFAULT_TRIALS})')
        return p

    p = common(sub.add_parser('predict', help='where does the ball land with these knobs?'))
    p.add_argument('--scale', type=float, default=1.0, help='swing.speed_scale')
    p.add_argument('--latency', type=float, help='gripper.latency setting (default: the config value)')
    p.add_argument('--gripper-delay', type=float, help='assumed REAL gripper delay (default: = latency)')
    p.add_argument('--slider', type=float, default=1.0, help='pendant speed slider, 1.0 = 100 %%')
    p = common(sub.add_parser('table', help='landing for speed_scale x latency'))
    p.add_argument('--scales', type=float, nargs='+', default=[0.95, 1.0, 1.05])
    p.add_argument('--latencies', type=float, nargs='+', default=[0.1, 0.15, 0.2, 0.25])
    p.add_argument('--gripper-delay', type=float, help='assumed REAL gripper delay (default: config latency)')
    p = sub.add_parser('land', help='write where the ball landed into the trial log')
    p.add_argument('metres', type=float, help='landing distance from the robot base axis (m)')
    p.add_argument('--row', type=int, help='trial number (default: the last one without a landing)')
    p.add_argument('--note', help='free text, e.g. "slipped"')
    p.add_argument('--trials', default=DEFAULT_TRIALS)
    common(sub.add_parser('show', help='list the logged trials'), trials=True)
    for name, text in (('fit', 'fit the real gripper delay + model bias'), ('suggest', 'knobs for the next throws')):
        p = common(sub.add_parser(name, help=text), trials=True)
        p.add_argument('--include-sim', action='store_true', help='also use trials from the mock')
        if name == 'suggest':
            p.add_argument('--target', type=float, help='landing distance to hit (default: design_throw.yaml)')
    a = ap.parse_args(argv)
    if a.cmd == 'predict':
        predict(a.config, a.scale, a.latency, a.gripper_delay, a.slider)
    elif a.cmd == 'table':
        table(a.config, a.scales, a.latencies, a.gripper_delay)
    elif a.cmd == 'land':
        land(a.metres, a.trials, a.row, a.note)
    elif a.cmd == 'show':
        show(a.trials, a.config)
    elif a.cmd == 'fit':
        fit(a.trials, a.config, a.include_sim)
    else:
        suggest(a.config, a.trials, a.target, a.include_sim)
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""physics_throw.py: MuJoCo PHYSICS replay of a throw_node config (offline, moves nothing, no ROS nodes).

What tune_throw / design_throw cannot tell you, and this can:
  - does the grip hold the ball through the transfers and the swing (no slip)?
  - when do the fingers REALLY let go (delay + finger travel), and does opening push the ball sideways?
  - where does the ball touch down, and what does it do afterwards on the return mechanism (your STL)?
  - how close do the arm and the gripper come to the mechanism and the floor (pick, swing, way back)?
The report compares every physics number with the same kinematic model tune_throw uses, so differences = physics.

Model (all in the robot frame base_link = MuJoCo world, z up, like the designer):
  ROBOT  built at run time from the SAME xacro/URDF as RViz and arm_hulls.py (ur_description ur10e, nominal
         kinematics + robotiq_hande_description). MuJoCo reads STL but not DAE: UR10e links use their collision
         STLs; the Hand-E DAE meshes become convex-hull STLs (written to ~/throw_physics/model/).
  ARM    a PERFECT SERVO: every arm joint gets a huge rotor inertia (armature) and the exact inverse-dynamics torque
         of the PLANNED motion (M qdd + bias) plus a small PD correction. So it follows throw_node's trajectory
         exactly (same cubic Hermite splines as the UR controller: transfers rest-to-rest, swing windup -> release
         at swing.release_velocity -> follow), and ball/finger forces cannot push it off. The real UR tracks
         within ~1 mm at these speeds; the question here is the ball, not the arm.
  GRIPPER two finger slide joints, each a force-limited position servo: 185 N and 150 mm/s = what our Hand-E driver
         always commands (speed 255, force 255). "open" is sent at T - gripper.latency (the throw_node trigger,
         perfect timing), the fingers start moving gripper_delay later (the REAL delay is the unknown: try values),
         from where they are, at finger_speed. The squeeze force vanishes the moment they start to open.
  BALL   free sphere (radius, mass, friction from config/physics_throw.yaml), centre ball.center_offset along tool0.
         Air drag optional (MuJoCo fluid model); off = vacuum like the designer.
  SCENE  floor plane + your return mechanism STL, split into convex parts by coacd (MuJoCo collides convex shapes
         only: a chute would otherwise be filled in), cached by file content. Arm/gripper do NOT collide with the
         scene (the arm is a perfect servo, it would plough through); instead the CLEARANCE to every scene part is
         measured every 10 ms and reported per move.
  CONTACT elliptic friction cone, impratio 10 (MuJoCo's advice for grasping: less creep), 0.5 ms time step.

Not modelled: the real gripper's delay and its jitter (gripper_delay is an input; measure it in the lab), the
pendant slider (run at 100 % like a real throw), finger pad shape beyond the URDF collision mesh, ball spin from
real pads, robot tracking error, cable/vibration.

Run (from ~/ros2_ws/src/throw_robot; ROS sourced for the robot description; the venv's Python, nothing to activate):
    ~/venvs/mujoco/bin/python tools/physics_throw.py                          # toss config, physics defaults
    ~/venvs/mujoco/bin/python tools/physics_throw.py --config config/throw_lab_fast.yaml --gripper-delay 0.2
    ~/venvs/mujoco/bin/python tools/physics_throw.py --scale 1.016 --latency 0.2 --gripper-delay 0.25 --view
    ~/venvs/mujoco/bin/python tools/physics_throw.py --stl ~/cad/return.stl    # STL placement from the yaml
    ~/venvs/mujoco/bin/python tools/physics_throw.py --where                   # positions to place your CAD
Outputs ~/throw_physics/runs/<config>_<time>.{csv,png}; model + meshes in ~/throw_physics/model/ (open the scene
alone with: ~/venvs/mujoco/bin/python -m mujoco.viewer --mjcf ~/throw_physics/model/scene.xml).
Environment setup: tools/physics_requirements.txt.
"""
import argparse
import csv
import datetime
import hashlib
import math
import os
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)
import design_throw as dt  # noqa: E402
import tune_throw as tt  # noqa: E402
from make_arm_hulls import read_dae, read_stl, rpy_matrix  # noqa: E402

try:
    import mujoco
except ImportError:                       # --where and the helpers work without it
    mujoco = None

DEFAULT_PHYSICS = os.path.join(PKG, 'config', 'physics_throw.yaml')
OUT = os.path.expanduser('~/throw_physics')
JOINTS = dt.JOINTS
FINGERS = ['robotiq_hande_left_finger_joint', 'robotiq_hande_right_finger_joint']
FINGER_OPEN = 0.025                      # m per finger (URDF limit)

# Contact groups (MuJoCo: two geoms touch if contype of one AND conaffinity of the other share a bit).
SCENE, BALL, ROBOT = 1, 2, 4
ROBOT_CT, ROBOT_CA = ROBOT, BALL         # robot touches only the ball (not itself, not the scene)
SCENE_CT, SCENE_CA = SCENE, BALL         # scene touches only the ball
BALL_CT, BALL_CA = BALL, SCENE | ROBOT

# Perfect-servo arm: rotor inertia per joint (kg m^2) and the PD that removes numerical drift (1/s^2, 1/s).
ARM_ARMATURE = 1.0e5
ARM_KP, ARM_KD = 2500.0, 100.0
FINGER_KP = 1.0e5                        # N/m: a 1 mm error already saturates the 185 N force limit
GRIP_SOLIMP = (0.95, 0.95, 0.001, 0.5, 2.0)   # with gripper.ball_stiffness (direct N/m, not mass-scaled)
CLEARANCE_EVERY = 0.01                   # s
CLEARANCE_MAX = 0.5                      # m: distances beyond this are reported as "> 0.5"


# ---------------------------------------------------------------------------------------------------------------
# 1. Small helpers: ROS package paths, meshes, rotations
# ---------------------------------------------------------------------------------------------------------------
def package_share(pkg):
    """share/<pkg> from AMENT_PREFIX_PATH (= what `ros2 pkg prefix` does, without starting a process)."""
    for prefix in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep):
        path = os.path.join(prefix, 'share', pkg)
        if prefix and os.path.isdir(path):
            return path
    raise RuntimeError(f'ROS package {pkg} not found: run in a terminal with ROS sourced '
                       '(source ~/ros2_ws/install/setup.bash)')


def resolve(url):
    if url.startswith('package://'):
        pkg, rel = url[len('package://'):].split('/', 1)
        return os.path.join(package_share(pkg), rel)
    return url[len('file://'):] if url.startswith('file://') else url


def run_xacro(path, *args):
    out = subprocess.run(['xacro', path, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'xacro {path} failed:\n{out.stderr}')
    return ET.fromstring(out.stdout)


def origin(elem):
    o = elem.find('origin') if elem is not None else None
    xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
    rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
    return np.array(xyz), np.array(rpy)


def quat(R):
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    q = np.zeros(4)
    if mujoco is not None:
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).flatten())
        return q
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0      # fallback (not used near w = 0)
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def fmt(v):
    return ' '.join(f'{float(x):.9g}' for x in np.ravel(v))


def pose_attrs(xyz, R):
    out = ''
    if np.any(np.abs(xyz) > 1e-12):
        out += f' pos="{fmt(xyz)}"'
    if np.any(np.abs(R - np.eye(3)) > 1e-12):
        out += f' quat="{fmt(quat(R))}"'
    return out


def hull_mesh(P):
    """Convex hull of points -> (vertices, faces) with faces turned outward (MuJoCo needs a positive volume)."""
    h = ConvexHull(P)
    keep = h.vertices
    index = {int(v): i for i, v in enumerate(keep)}
    V = P[keep]
    F = np.array([[index[int(a)] for a in s] for s in h.simplices])
    for k, (s, eq) in enumerate(zip(F, h.equations)):
        n = np.cross(V[s[1]] - V[s[0]], V[s[2]] - V[s[0]])
        if n @ eq[:3] < 0:
            F[k] = s[[0, 2, 1]]
    return V, F


def write_stl(path, V, F):
    """Binary STL."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(F), dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    rec['n'], rec['v'] = n, tri.reshape(-1, 9)
    with open(path, 'wb') as f:
        f.write(b'throw_robot physics_throw'.ljust(80, b' '))
        f.write(struct.pack('<I', len(F)))
        f.write(rec.tobytes())


def stl_mesh(path, scale=1.0):
    """STL -> shared-vertex mesh (V, F), scaled; degenerate triangles dropped."""
    P = read_stl(path) * scale
    V, inv = np.unique(np.round(P, 9), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# UR "base" frame (pendant Base feature) = base_link turned 180 deg about z. design_throw / tune_throw work in
# THIS frame (UR DH parameters; test_arm_geometry checks x, y = -x, -y of the URDF chain), MuJoCo in base_link.
BASE_TO_BASE_LINK = rot_z(math.pi)


def to_world(p):
    """Designer / pendant base frame -> base_link (MuJoCo world)."""
    return BASE_TO_BASE_LINK @ np.asarray(p, dtype=float)


def to_design(p):
    """base_link -> designer / pendant base frame (works on (3,) and (n, 3))."""
    return np.asarray(p, dtype=float) @ BASE_TO_BASE_LINK


# ---------------------------------------------------------------------------------------------------------------
# 2. Robot: URDF (UR10e + Hand-E) -> MJCF bodies
# ---------------------------------------------------------------------------------------------------------------
def robot_mjcf(model_dir):
    """MJCF <asset> and <worldbody> parts of UR10e + Hand-E, children of base_link (= world)."""
    ur = run_xacro(os.path.join(package_share('ur_description'), 'urdf', 'ur.urdf.xacro'), 'ur_type:=ur10e', 'name:=ur')
    he = run_xacro(os.path.join(package_share('robotiq_hande_description'), 'urdf',
                                'robotiq_hande_gripper.urdf.xacro'), 'use_fake_hardware:=true')
    links, children = {}, {}
    for root in (ur, he):
        for lk in root.findall('link'):
            links.setdefault(lk.get('name'), lk)
        for j in root.findall('joint'):
            children.setdefault(j.find('parent').get('link'), []).append(j)
    assets, made = [], set()

    def mesh_asset(name, elem):
        """Asset for a URDF <mesh>: STL used as is, DAE -> convex-hull STL. Returns the asset name."""
        mesh = elem.find('geometry/mesh')
        path = resolve(mesh.get('filename'))
        scale = np.array([float(s) for s in mesh.get('scale', '1 1 1').split()])
        if name in made:
            return name
        made.add(name)
        if path.lower().endswith('.stl'):
            assets.append(f'<mesh name="{name}" file="{path}"' + (f' scale="{fmt(scale)}"' if np.any(scale != 1)
                                                                   else '') + '/>')
        else:
            V, F = hull_mesh(read_dae(path) * scale)
            out = os.path.join(model_dir, f'{name}.stl')
            write_stl(out, V, F)
            assets.append(f'<mesh name="{name}" file="{out}"/>')
        return name

    def geoms(link_name, lk):
        out = []
        cols = [c for c in lk.findall('collision') if c.find('geometry/mesh') is not None]
        vis = [v for v in lk.findall('visual') if v.find('geometry/mesh') is not None]
        collide = cols if cols else vis           # Hand-E coupler/body: URDF collision = cylinders, use the box hull
        for i, e in enumerate(collide):
            xyz, rpy = origin(e)
            if cols and 'finger' in link_name:
                # Finger PAD = box fitted to the URDF collision mesh (it is a 11 x 21 x 42 mm block). Box-sphere
                # contact is exact; MuJoCo's general mesh-sphere search put the contact ~0.5 mm off the pinch
                # axis, and while the hand turned about that axis the stuck contact "walked" the ball 10 mm along
                # the pads (same 10.8 mm with any friction, gravity or ball size = not slip but geometry).
                mesh = e.find('geometry/mesh')
                P = read_dae(resolve(mesh.get('filename'))) * np.array(
                    [float(s) for s in mesh.get('scale', '1 1 1').split()])
                P = P @ rpy_matrix(*rpy).T + xyz              # link frame (right finger: turned 180 deg about z)
                lo, hi = P.min(axis=0), P.max(axis=0)
                out.append(f'<geom name="{link_name}_c{i}" type="box" size="{fmt((hi - lo) / 2)}" '
                           f'pos="{fmt((hi + lo) / 2)}" contype="{ROBOT_CT}" conaffinity="{ROBOT_CA}" group="0" '
                           'rgba=".75 .77 .8 1"/>')
                continue
            a = mesh_asset(f'{link_name}_c{i}', e)
            out.append(f'<geom name="{link_name}_c{i}" type="mesh" mesh="{a}"{pose_attrs(xyz, rpy_matrix(*rpy))} '
                       f'contype="{ROBOT_CT}" conaffinity="{ROBOT_CA}" group="0" rgba=".75 .77 .8 1"/>')
        if cols and 'finger' in link_name:        # fingers: show the full finger (DAE hull), touch with the pad
            for i, e in enumerate(vis):
                xyz, rpy = origin(e)
                a = mesh_asset(f'{link_name}_v{i}', e)
                out.append(f'<geom name="{link_name}_v{i}" type="mesh" mesh="{a}"{pose_attrs(xyz, rpy_matrix(*rpy))} '
                           'contype="0" conaffinity="0" group="1" mass="0" rgba=".25 .25 .28 1"/>')
        return out

    def inertial(lk):
        i = lk.find('inertial')
        if i is None or float(i.find('mass').get('value')) <= 0:
            return []
        xyz, rpy = origin(i)
        t = i.find('inertia')
        ixx, iyy, izz, ixy, ixz, iyz = (float(t.get(k, '0')) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'))
        # MuJoCo takes EITHER a rotation OR a full tensor: turn the tensor into the body frame, I' = R I R^T
        R = rpy_matrix(*rpy)
        In = R @ np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]) @ R.T
        full = [In[0, 0], In[1, 1], In[2, 2], In[0, 1], In[0, 2], In[1, 2]]
        return [f'<inertial pos="{fmt(xyz)}" mass="{float(i.find("mass").get("value")):.9g}" '
                f'fullinertia="{fmt(full)}"/>']

    def body(j, depth):
        link_name = j.find('child').get('link')
        lk = links[link_name]
        xyz, rpy = origin(j)
        pad = '  ' * depth
        lines = [f'{pad}<body name="{link_name}"{pose_attrs(xyz, rpy_matrix(*rpy))}>']
        kind = j.get('type')
        name = j.get('name')
        axis = j.find('axis').get('xyz') if j.find('axis') is not None else '0 0 1'
        if kind in ('revolute', 'continuous'):
            lines.append(f'{pad}  <joint name="{name}" type="hinge" axis="{axis}" armature="{ARM_ARMATURE:g}" '
                         'limited="false"/>')
        elif kind == 'prismatic':
            lim = j.find('limit')
            lines.append(f'{pad}  <joint name="{name}" type="slide" axis="{axis}" '
                         f'range="{lim.get("lower")} {lim.get("upper")}" damping="1"/>')
        lines += [pad + '  ' + s for s in inertial(lk) + geoms(link_name, lk)]
        if link_name == 'tool0':
            lines.append(f'{pad}  <site name="ball_center" pos="0 0 BALL_OFFSET" size="0.004" rgba="1 0 0 .5"/>')
        for c in children.get(link_name, []):
            lines += body(c, depth + 1)
        lines.append(f'{pad}</body>')
        return lines

    body_lines = []
    for j in children['base_link']:
        body_lines += body(j, 2)
    return assets, body_lines


# ---------------------------------------------------------------------------------------------------------------
# 3. Return mechanism: STL -> placed visual mesh + convex parts (coacd, cached)
# ---------------------------------------------------------------------------------------------------------------
UNITS = {'mm': 0.001, 'cm': 0.01, 'm': 1.0}


def mechanism_pose(cfg):
    """Pose of the STL's own frame in base_link: (position, rotation matrix)."""
    frame = cfg.get('frame', 'base_link')
    if frame not in ('base_link', 'base'):
        raise ValueError(f"return_mechanism.frame must be base_link or base, not {frame!r}")
    pos = np.array(cfg.get('position', [0.0, 0.0, 0.0]), dtype=float)
    R = rpy_matrix(*np.radians(np.array(cfg.get('rpy_deg', [0.0, 0.0, 0.0]), dtype=float)))
    if frame == 'base':
        return BASE_TO_BASE_LINK @ pos, BASE_TO_BASE_LINK @ R
    return pos, R


def convex_parts(path, scale, threshold, verbose=True):
    """coacd convex decomposition of the STL (metres, STL frame). Cached by file content + settings."""
    with open(path, 'rb') as f:
        key = hashlib.sha1(f.read() + f'{scale}|{threshold}'.encode()).hexdigest()[:16]
    cache = os.path.join(OUT, 'cache', key)
    if os.path.isdir(cache):
        files = sorted(os.path.join(cache, n) for n in os.listdir(cache) if n.endswith('.stl'))
        if files:
            return files, True
    import coacd
    coacd.set_log_level('error')
    V, F = stl_mesh(path, scale)
    if verbose:
        print(f'  splitting {os.path.basename(path)} ({len(F)} triangles) into convex parts (coacd, threshold '
              f'{threshold}); cached for the next runs ...', flush=True)
    t0 = time.time()
    parts = coacd.run_coacd(coacd.Mesh(V, F), threshold=threshold, seed=1)
    os.makedirs(cache + '.tmp', exist_ok=True)
    files = []
    for i, (pv, _pf) in enumerate(parts):
        hv, hf = hull_mesh(np.asarray(pv, dtype=float))
        out = os.path.join(cache + '.tmp', f'part_{i:03d}.stl')
        write_stl(out, hv, hf)
        files.append(out)
    os.replace(cache + '.tmp', cache)
    if verbose:
        print(f'  {len(files)} convex parts in {time.time() - t0:.1f} s')
    return [f.replace(cache + '.tmp', cache) for f in files], False


def mechanism_mjcf(cfg, scene_cfg, verbose=True):
    """(assets, worldbody lines, info) for the return mechanism, or empty if no file is set."""
    path = os.path.expanduser(cfg.get('file') or '')
    if not path:
        return [], [], None
    if not os.path.isfile(path):
        raise FileNotFoundError(f'return mechanism STL not found: {path}')
    units = cfg.get('units', 'mm')
    if units not in UNITS:
        raise ValueError(f'return_mechanism.units must be one of {list(UNITS)}, not {units!r}')
    scale = UNITS[units]
    pos, R = mechanism_pose(cfg)
    parts, cached = convex_parts(path, scale, float(cfg.get('decomposition_threshold', 0.05)), verbose)
    mu = float(scene_cfg.get('friction', 0.6))
    solref = fmt(scene_cfg.get('solref', [0.01, 1.0]))
    assets = [f'<mesh name="mech_visual" file="{path}" scale="{fmt([scale] * 3)}" inertia="shell"/>']
    lines = [f'    <body name="return_mechanism"{pose_attrs(pos, R)}>',
             '      <geom name="mech_visual" type="mesh" mesh="mech_visual" contype="0" conaffinity="0" group="1" '
             'rgba=".2 .55 .85 .6"/>']
    for i, f in enumerate(parts):
        assets.append(f'<mesh name="mech_part{i}" file="{f}"/>')
        lines.append(f'      <geom name="mech_part{i}" type="mesh" mesh="mech_part{i}" contype="{SCENE_CT}" '
                     f'conaffinity="{SCENE_CA}" friction="{mu} 0.005 0.0001" solref="{solref}" group="3" '
                     'rgba=".9 .6 .1 .35"/>')
    lines.append('    </body>')
    V, _ = stl_mesh(path, scale)
    world = V @ R.T + pos
    info = {'file': path, 'parts': len(parts), 'cached': cached, 'position': pos, 'R': R,
            'bbox': (world.min(axis=0), world.max(axis=0))}
    return assets, lines, info


# ---------------------------------------------------------------------------------------------------------------
# 4. The whole scene
# ---------------------------------------------------------------------------------------------------------------
def load_physics(path=DEFAULT_PHYSICS):
    with open(path) as f:
        return yaml.safe_load(f)


def throw_context(th, phys, design_config=tt.DESIGN_CONFIG):
    """Kinematic model with the ball where the physics has it (ball.center_offset), same plane/target as
    tune_throw."""
    base = tt.model(th['release'], design_config)
    arm = dt.Arm(float(phys['ball']['center_offset']))
    return {'arm': arm, 'plane': dt.Plane(arm, th['release']), 'height': base['height'], 'target': base['target']}


def build_model(phys, ctx, model_dir=None, verbose=True):
    """Write scene.xml (+ meshes) and compile it. Returns (MjModel, info)."""
    model_dir = model_dir or os.path.join(OUT, 'model')
    os.makedirs(model_dir, exist_ok=True)
    b, g, sc, sim = phys['ball'], phys['gripper'], phys['scene'], phys['sim']
    r = float(b['radius'])
    if not 0.0 < r < FINGER_OPEN:
        raise ValueError(f'ball.radius {r} m: must be between 0 and {FINGER_OPEN} (Hand-E opens 2 x 25 mm)')
    robot_assets, robot_bodies = robot_mjcf(model_dir)
    mech_assets, mech_bodies, mech = mechanism_mjcf(sc.get('return_mechanism', {}) or {}, sc, verbose)
    plane = ctx['plane']
    s_t = math.sqrt(max(ctx['target'] ** 2 - plane.e ** 2, 0.0))
    target = to_world(plane.to_base(s_t, ctx['height']))
    drag = bool(b.get('air_drag', False))
    force = float(g['force'])
    pad_mu = float(g['pad_friction'])
    floor = float(sc.get('floor_height', 0.0))
    xml = f"""<mujoco model="throw_robot physics">
  <compiler angle="radian" autolimits="true" boundmass="1e-5" boundinertia="1e-9"/>
  <option timestep="{float(sim['timestep'])}" integrator="implicitfast" cone="elliptic" impratio="10"{
      ' density="1.2" viscosity="1.8e-5"' if drag else ''}/>
  <visual>
    <headlight ambient=".45 .45 .45" diffuse=".55 .55 .55"/>
    <global azimuth="200" elevation="-15" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .86 .86" rgb2=".78 .78 .78" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="2 2" texuniform="true"/>
    {chr(10).join('    ' + a for a in robot_assets + mech_assets).strip()}
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true" diffuse=".5 .5 .5"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 {floor}" material="grid" contype="{SCENE_CT}"
          conaffinity="{SCENE_CA}" friction="{float(sc.get('friction', 0.6))} 0.005 0.0001"
          solref="{fmt(sc.get('solref', [0.01, 1.0]))}"/>
    <geom name="target" type="cylinder" size="0.05 0.001" pos="{fmt(target)}" contype="0" conaffinity="0"
          rgba="1 0.1 0.1 .8"/>
{chr(10).join(robot_bodies)}
{chr(10).join(mech_bodies)}
    <body name="ball" pos="0 0 1">
      <freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{r}" mass="{float(b['mass'])}" condim="6"
            friction="{fmt(b.get('friction', [0.1, 0.005, 0.0001]))}" solmix="1e-6" contype="{BALL_CT}"
            conaffinity="{BALL_CA}" rgba="1 .45 0 1"{' fluidshape="ellipsoid"' if drag else ''}/>
    </body>
  </worldbody>
  <equality>
    <!-- Hand-E fingers are geared together (URDF: right finger mimics left): without this the squeezing pair could
         slide sideways as a whole, both servos pushing 185 N against each other -->
    <joint name="finger_coupling" joint1="{FINGERS[1]}" joint2="{FINGERS[0]}" polycoef="0 1 0 0 0"
           solref="0.001 1"/>
    <!-- RIGID GRIP until the fingers start to open (switched off then; relpose set at the start). MuJoCo's soft
         contacts cannot hold a sphere pinched at two points for seconds: the ball "walks" ~10 mm along the pads
         while the hand turns, the same with any friction, gravity, mass or ball size and different per solver =
         numerics, not physics. The real friction reserve is computed instead (report: Grip). -->
    <weld name="grip" body1="ball" body2="tool0" solref="0.001 1"/>
  </equality>
  <actuator>
    <position name="left_finger" joint="{FINGERS[0]}" kp="{FINGER_KP:g}" dampratio="1" forcerange="{-force} {force}"
              ctrlrange="0 {FINGER_OPEN}"/>
    <position name="right_finger" joint="{FINGERS[1]}" kp="{FINGER_KP:g}" dampratio="1" forcerange="{-force} {force}"
              ctrlrange="0 {FINGER_OPEN}"/>
  </actuator>
</mujoco>
"""
    xml = xml.replace('BALL_OFFSET', f"{float(b['center_offset']):.9g}")
    path = os.path.join(model_dir, 'scene.xml')
    with open(path, 'w') as f:
        f.write(xml)
    m = mujoco.MjModel.from_xml_path(path)
    # Finger pads: their friction + stiff grip contact (the ball's solmix ~0 lets the other geom's values win).
    for j in FINGERS:
        body = m.jnt_bodyid[m.joint(j).id]
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == body and m.geom_contype[gid]:
                m.geom_friction[gid] = [pad_mu, 0.005, 0.0001]
                k = float(g['ball_stiffness'])            # negative solref = stiffness, damping (critical)
                m.geom_solref[gid] = (-k, -2.0 * math.sqrt(k * float(b['mass'])))
                m.geom_solimp[gid] = GRIP_SOLIMP
    return m, {'path': path, 'mechanism': mech, 'target': target, 'floor': floor}


# ---------------------------------------------------------------------------------------------------------------
# 5. The planned motion = what throw_node sends (cubic Hermite segments like the UR controller)
# ---------------------------------------------------------------------------------------------------------------
def hermite(p0, v0, p1, v1, T, t):
    s = t / T
    c = (p0, T * v0, p1, T * v1)
    h = (2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2)
    d = (6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s)
    dd = (12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2)
    return (sum(a * b for a, b in zip(h, c)), sum(a * b for a, b in zip(d, c)) / T,
            sum(a * b for a, b in zip(dd, c)) / T ** 2)


class Plan:
    def __init__(self):
        self.segs = []                    # (t0, T, p0, v0, p1, v1, label)
        self.t_end = 0.0

    def move(self, p0, v0, p1, v1, T, label):
        self.segs.append((self.t_end, float(T), np.array(p0, float), np.array(v0, float), np.array(p1, float),
                          np.array(v1, float), label))
        self.t_end += float(T)

    def hold(self, p, T, label):
        z = np.zeros(6)
        self.move(p, z, p, z, T, label)

    def at(self, t):
        for t0, T, p0, v0, p1, v1, label in self.segs:
            if t < t0 + T:
                return (*hermite(p0, v0, p1, v1, T, max(t - t0, 0.0)), label)
        t0, T, p0, v0, p1, v1, label = self.segs[-1]
        return p1, np.zeros(6), np.zeros(6), label


def read_route(config):
    with open(config) as f:
        p = yaml.safe_load(f)['throw_node']['ros__parameters']
    flip = p['poses'].get('flip')
    return (None if flip is None else np.array(flip, dtype=float)), p['timing']


def make_plan(th, config, phys, start=None, return_to_pick=None, after=None):
    """Plan + event times. th = tune_throw.load_throw(...) (knobs applied)."""
    sim = phys['sim']
    start = start or sim.get('start', 'pick')
    return_to_pick = sim.get('return_to_pick', True) if return_to_pick is None else return_to_pick
    after = float(sim.get('after', 3.0)) if after is None else float(after)
    flip, timing = read_route(config)
    zero = np.zeros(6)
    plan = Plan()
    first = th['pick'] if start == 'pick' else th['windup']
    plan.hold(first, float(sim.get('settle', 0.5)), f'settle at {start}')
    if start == 'pick':
        if flip is not None:
            plan.move(th['pick'], zero, flip, zero, timing['to_flip'], 'pick -> flip')
            plan.move(flip, zero, th['windup'], zero, timing['flip_to_windup'], 'flip -> windup')
        else:
            plan.move(th['pick'], zero, th['windup'], zero, timing['to_windup'], 'pick -> windup')
    elif start != 'windup':
        raise ValueError(f'sim.start must be pick or windup, not {start!r}')
    plan.hold(th['windup'], float(timing.get('windup_hold', 0.0)) or 1e-3, 'windup hold')
    t_swing = plan.t_end
    plan.move(th['windup'], zero, th['release'], th['v'], th['T'], 'swing')
    t_release = plan.t_end
    plan.move(th['release'], th['v'], th['follow'], zero, th['Tf'], 'follow')
    if return_to_pick:
        if flip is not None:
            plan.move(th['follow'], zero, flip, zero, timing['follow_to_flip'], 'follow -> flip')
            plan.move(flip, zero, th['pick'], zero, timing['flip_to_pick'], 'flip -> pick')
        else:
            plan.move(th['follow'], zero, th['pick'], zero, timing['to_pick'], 'follow -> pick')
    plan.hold(plan.at(plan.t_end)[0], max(after, 1e-3), 'after')
    return plan, {'swing_start': t_swing, 'release_plan': t_release, 'send': t_release - th['latency'],
                  'settle_end': plan.segs[0][1]}


# ---------------------------------------------------------------------------------------------------------------
# 6. Simulation
# ---------------------------------------------------------------------------------------------------------------
def simulate(config, phys, speed_scale=1.0, latency=None, gripper_delay=None, start=None, return_to_pick=None,
             after=None, model_dir=None, verbose=True):
    if mujoco is None:
        raise RuntimeError('mujoco is not installed for this Python: use ~/venvs/mujoco/bin/python '
                           '(setup: tools/physics_requirements.txt)')
    th = tt.load_throw(config, speed_scale, latency)
    delay = float(phys['gripper']['delay']) if gripper_delay is None else float(gripper_delay)
    ctx = throw_context(th, phys)
    m, info = build_model(phys, ctx, model_dir, verbose)
    plan, ev = make_plan(th, config, phys, start, return_to_pick, after)
    ev['open'] = ev['send'] + delay
    d = mujoco.MjData(m)
    r = float(phys['ball']['radius'])
    speed = float(phys['gripper']['finger_speed'])
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    va = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    fq = np.array([m.joint(j).qposadr[0] for j in FINGERS])
    bq, bv = m.joint('ball').qposadr[0], m.joint('ball').dofadr[0]
    ball_g = m.geom('ball').id
    site = m.site('ball_center').id
    finger_bodies = {m.jnt_bodyid[m.joint(j).id] for j in FINGERS}
    finger_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] in finger_bodies and m.geom_contype[g]}
    scene_g = {g for g in range(m.ngeom) if m.geom_contype[g] == SCENE_CT}
    robot_g = [g for g in range(m.ngeom) if m.geom_contype[g] == ROBOT_CT and m.body_weldid[m.geom_bodyid[g]] != 0]

    # Start: arm at the first pose, fingers just touching the ball, servos told "closed" -> they squeeze.
    q0 = plan.at(0.0)[0]
    d.qpos[qa] = q0
    d.qpos[fq] = r
    mujoco.mj_forward(m, d)
    d.qpos[bq:bq + 3] = d.site_xpos[site]
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)
    # weld the ball where it is now: relpose = pose of tool0 in the ball frame
    weld = m.equality('grip').id
    tool = m.body('tool0').id
    ball_body = m.body('ball').id
    rel_q, inv_q = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(inv_q, d.xquat[ball_body])
    mujoco.mju_mulQuat(rel_q, inv_q, d.xquat[tool])
    m.eq_data[weld, :3] = 0.0
    m.eq_data[weld, 3:6] = d.xmat[ball_body].reshape(3, 3).T @ (d.xpos[tool] - d.xpos[ball_body])
    m.eq_data[weld, 6:10] = rel_q
    m.eq_data[weld, 10] = 1.0
    d.eq_active[weld] = 1
    floor_gap = float(d.site_xpos[site][2]) - r - info['floor']

    n = int(math.ceil(plan.t_end / m.opt.timestep))
    T = np.zeros(n)
    Q = np.zeros((n, m.nq))
    BP, BV, REL = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    F_FINGER, F_SCENE, F_ROBOT = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    TRACK = np.zeros(n)
    labels, label_of = [], np.zeros(n, dtype=np.int16)
    clearance = {}                                    # phase -> (distance, robot geom, scene geom, t)
    open_from = None
    Mqdd, acc = np.zeros(m.nv), np.zeros(m.nv)
    fromto = np.zeros(6)
    next_clear = 0.0
    t_wall = time.time()
    for i in range(n):
        t = d.time
        q, qd, qdd, label = plan.at(t)
        if not labels or labels[-1] != label:
            labels.append(label)
        label_of[i] = len(labels) - 1
        # perfect servo: inverse dynamics of the PLANNED motion (+ PD on the tiny numerical drift)
        acc[:] = 0.0
        acc[va] = qdd + ARM_KP * (q - d.qpos[qa]) + ARM_KD * (qd - d.qvel[va])
        mujoco.mj_mulM(m, d, Mqdd, acc)
        d.qfrc_applied[va] = Mqdd[va] + d.qfrc_bias[va]
        # gripper: closed until the fingers start to open, then from where they are at finger_speed
        if t >= ev['open']:
            if open_from is None:
                open_from = float(d.qpos[fq[0]])
                d.eq_active[weld] = 0                 # from now on only the fingers hold (and release) the ball
            d.ctrl[:] = min(FINGER_OPEN, open_from + speed * (t - ev['open']))
        mujoco.mj_step(m, d)

        T[i] = d.time
        Q[i] = d.qpos
        BP[i] = d.qpos[bq:bq + 3]
        BV[i] = d.qvel[bv:bv + 3]
        REL[i] = d.site_xmat[site].reshape(3, 3)[:, 0]          # pinch axis (tool0 x) in the world
        TRACK[i] = np.max(np.abs(plan.at(d.time)[0] - d.qpos[qa]))
        if d.ncon:
            g1, g2 = d.contact.geom1, d.contact.geom2
            other = np.where(g1 == ball_g, g2, np.where(g2 == ball_g, g1, -1))
            for g in other[other >= 0]:
                if g in finger_g:
                    F_FINGER[i] = True
                elif g in scene_g:
                    F_SCENE[i] = True
                else:
                    F_ROBOT[i] = True
        if scene_g and d.time >= next_clear:
            next_clear += CLEARANCE_EVERY
            best = clearance.get(label, (np.inf, None, None, None))
            for g in robot_g:
                for s in scene_g:
                    dist = mujoco.mj_geomDistance(m, d, g, s, CLEARANCE_MAX, fromto)
                    if dist < best[0]:
                        best = (dist, g, s, d.time)
            clearance[label] = best
    wall = time.time() - t_wall

    res = {'config': os.path.basename(config), 'th': th, 'ctx': ctx, 'phys': phys, 'model': m, 'info': info,
           'plan': plan, 'events': ev, 'delay': delay, 'wall': wall, 'T': T, 'Q': Q, 'ball_pos': BP,
           'ball_vel': BV, 'pinch_axis': REL, 'floor_gap_at_start': floor_gap, 'c_finger': F_FINGER, 'c_scene': F_SCENE, 'c_robot': F_ROBOT,
           'labels': labels, 'label_of': label_of, 'track_max': float(TRACK.max()), 'fingers': Q[:, fq],
           'clearance': {k: (v[0], None if v[1] is None else m.geom(v[1]).name,
                             None if v[2] is None else m.geom(v[2]).name, v[3]) for k, v in clearance.items()}}
    analyse(res)
    return res


# ---------------------------------------------------------------------------------------------------------------
# 7. Analysis: grip, release, touch-down, return; physics vs the kinematic model
# ---------------------------------------------------------------------------------------------------------------
def model_ball(ctx, q, qd):
    """Kinematic ball state for joint state q, qd: (position, velocity) in base_link + plane coordinates."""
    s0, z0, vs, vz = dt.ball_from(ctx, q, qd)
    pl = ctx['plane']
    return to_world(pl.to_base(s0, z0)), to_world(vs * pl.u + np.array([0.0, 0.0, vz])), (s0, z0, vs, vz)


def model_cross(ctx, plane_state, z):
    """Where the model ball crosses height z on the way down: (point in base_link, distance from the base axis)
    or None."""
    hit = dt.landing(*plane_state, z)
    if hit is None:
        return None
    p = to_world(ctx['plane'].to_base(hit[0], z))
    return p, math.hypot(hit[0], ctx['plane'].e)


def analyse(res):
    T, ev, th, ctx = res['T'], res['events'], res['th'], res['ctx']
    cf = res['c_finger']
    a = {}
    # grip (the ball is welded until the fingers open): force the pads must give ALONG their faces,
    # m (a - g) minus its part along the pinch axis, vs what friction can give, 2 pads x pad_friction x force.
    phys = res['phys']
    held = np.where((T >= ev['settle_end']) & (T < ev['open']))[0]
    a['grip'] = None
    if len(held) > 10:
        h = max(1, int(round(0.002 / (T[1] - T[0]))))          # 2 ms central differences (smooth)
        k = held[(held >= h) & (held < len(T) - h)]
        P = res['ball_pos']
        acc = (P[k + h] - 2 * P[k] + P[k - h]) / ((T[k + h] - T[k]) ** 2)[:, None]
        need = float(phys['ball']['mass']) * (acc - np.array([0.0, 0.0, -9.81]))
        x = res['pinch_axis'][k]
        along = need - np.sum(need * x, axis=1, keepdims=True) * x
        tang = np.linalg.norm(along, axis=1)
        j = int(np.argmax(tang))
        cap = 2.0 * float(phys['gripper']['pad_friction']) * float(phys['gripper']['force'])
        a['grip'] = {'need': float(tang[j]), 'cap': cap, 'margin': cap / max(float(tang[j]), 1e-12),
                     'phase': res['labels'][res['label_of'][k[j]]], 'acc': float(np.linalg.norm(acc[j]))}
    # release = the last ball <-> finger contact after the fingers started to open (within 0.5 s)
    win = np.where(cf & (T >= ev['open'] - 1e-9) & (T < ev['open'] + 0.5))[0]
    if len(win):
        k = min(int(win[-1]) + 1, len(T) - 1)
    else:
        k = int(np.searchsorted(T, ev['open']))
    a['release_t'] = float(T[k])
    a['release_pos'], a['release_vel'] = res['ball_pos'][k].copy(), res['ball_vel'][k].copy()
    a['finger_travel_mm'] = float(res['fingers'][k, 0] - res['fingers'][np.searchsorted(T, ev['open']), 0]) * 1000
    # kinematic model: (1) tune_throw-style instant release at send + delay, (2) at the physics release moment
    for key, t_rel in (('model_on_open', ev['open']), ('model_at_release', a['release_t'])):
        st = tt.state_at(th, t_rel - ev['release_plan'])
        a[key] = None if st is None else model_ball(ctx, *st)
    # first touch of the scene after the release
    touch = np.where(res['c_scene'] & (T > a['release_t']))[0]
    a['touch'] = None
    if len(touch):
        k = touch[0]
        p = res['ball_pos'][k]
        a['touch'] = {'t': float(T[k]), 'pos': p.copy(), 'axis_dist': float(math.hypot(p[0], p[1])),
                      'lateral': float(to_design(p) @ ctx['plane'].a - ctx['plane'].e)}
        for key in ('model_on_open', 'model_at_release'):
            mb = a[key]
            a['touch'][key] = None if mb is None else model_cross(ctx, mb[2], float(p[2]))
    a['hit_robot_after_release'] = bool(np.any(res['c_robot'] & (T > a['release_t'] + 0.02)))
    # where the ball ends up vs where the gripper picks the next one
    pick_ball = to_world(ctx['arm'].tcp(th['pick']))
    a['pick_ball'] = pick_ball
    a['final_pos'], a['final_speed'] = res['ball_pos'][-1].copy(), float(np.linalg.norm(res['ball_vel'][-1]))
    a['final_to_pick'] = float(np.linalg.norm(a['final_pos'] - pick_ball))
    # tune_throw's own prediction (ball point 0.157 m, target height), for reference
    a['tune_landing'] = tt.landing(th, res['delay'] - th['latency'])
    a['center_landing'] = None
    if a['model_on_open'] is not None:
        hit = model_cross(ctx, a['model_on_open'][2], ctx['height'])
        a['center_landing'] = None if hit is None else hit[1]
    res['a'] = a


def report(res):
    a, ev, th, ctx, phys = res['a'], res['events'], res['th'], res['ctx'], res['phys']
    b, g = phys['ball'], phys['gripper']
    info = res['info']
    print(f"\n{res['config']}: swing.speed_scale {th['speed_scale']:g}, gripper.latency {th['latency']} s, "
          f"ASSUMED real gripper delay {res['delay']} s")
    print(f"  ball r {b['radius'] * 1000:.0f} mm, {b['mass'] * 1000:.0f} g, centre {b['center_offset']} m along tool0; "
          f"fingers {g['force']:.0f} N, {g['finger_speed'] * 1000:.0f} mm/s, pad friction {g['pad_friction']}; "
          f"air drag {'ON' if b.get('air_drag') else 'off'}")
    mech = info['mechanism']
    if mech:
        lo, hi = mech['bbox']
        print(f"  return mechanism {os.path.basename(mech['file'])}: {mech['parts']} convex parts"
              f"{' (cached)' if mech['cached'] else ''}, box x {lo[0]:.3f}..{hi[0]:.3f} y {lo[1]:.3f}..{hi[1]:.3f} "
              f"z {lo[2]:.3f}..{hi[2]:.3f} m (base_link)")
    else:
        print('  return mechanism: none (scene.return_mechanism.file empty) -> floor only')
    print(f"  simulated {res['plan'].t_end:.2f} s in {res['wall']:.1f} s; arm tracking error max "
          f"{res['track_max'] * 1000:.3f} mrad (perfect servo)")
    print('Grip')
    gr = a['grip']
    if gr:
        print(f"  rigid while held (MuJoCo can't pinch a sphere for seconds, see the model). Friction reserve: the "
              f"pads must give at most {gr['need']:.2f} N along their faces ({gr['phase']}, ball acceleration "
              f"{gr['acc']:.1f} m/s^2), friction gives 2 x {phys['gripper']['pad_friction']} x "
              f"{phys['gripper']['force']:.0f} N = {gr['cap']:.0f} N -> {gr['margin']:.0f}x margin"
              + ('' if gr['margin'] > 1 else '  !! THE BALL WOULD SLIP'))
    if res['floor_gap_at_start'] < 0:
        print(f"  ! at the start pose the ball overlaps the floor by {-res['floor_gap_at_start'] * 1000:.1f} mm "
              "(pick pose taught at table level, or scene.floor_height / ball.center_offset not as assumed)")
    print('Release')
    t0 = ev['release_plan']
    print(f"  times vs the arm passing the release pose: open sent {(ev['send'] - t0) * 1000:+.0f} ms, fingers move "
          f"{(ev['open'] - t0) * 1000:+.0f} ms, ball free {(a['release_t'] - t0) * 1000:+.1f} ms "
          f"(fingers {a['finger_travel_mm']:.2f} mm open by then)")
    v = a['release_vel']
    pl = ctx['plane']

    def vstr(vel):
        vel = to_design(vel)
        vh = float(vel @ pl.u)
        return (f"{np.linalg.norm(vel):.3f} m/s at {math.degrees(math.atan2(vel[2], vh)):+.1f} deg, sideways "
                f"{(vel @ pl.a) * 1000:+.0f} mm/s")
    print(f"  physics  ball {vstr(v)}, at {fmt(np.round(a['release_pos'], 3))}")
    if a['model_at_release'] is not None:
        mp, mv, _ = a['model_at_release']
        print(f"  model    ball {vstr(mv)} (same moment, rigid ball in the gripper); position differs "
              f"{np.linalg.norm(a['release_pos'] - mp) * 1000:.1f} mm")
    print('Touch-down')
    tch = a['touch']
    if tch is None:
        print('  the ball never touched the floor / mechanism')
    else:
        where = 'mechanism' if mech and tch['pos'][2] > info['floor'] + float(b['radius']) + 0.003 else 'floor'
        print(f"  physics  first touch ({where}) {tch['t'] - t0:.3f} s after the release pose, centre "
              f"{fmt(np.round(tch['pos'], 3))}: {tch['axis_dist']:.3f} m from the base axis, "
              f"{tch['lateral'] * 100:+.1f} cm sideways of the throwing plane")
        for key, what in (('model_at_release', 'model, released at the physics moment'),
                          ('model_on_open', 'model, released when the fingers START to move (= tune_throw)')):
            hit = tch[key]
            if hit is not None:
                print(f"  {what}: {hit[1]:.3f} m ({(tch['axis_dist'] - hit[1]) * 100:+.1f} cm physics - model)")
    if a['center_landing'] is not None and a['tune_landing'] is not None:
        print(f"  at target height {ctx['height']} m: model {a['center_landing']:.3f} m with the ball at "
              f"{b['center_offset']} m, tune_throw {a['tune_landing']:.3f} m with it at 0.157 m "
              f"(target {ctx['target']} m)")
    if a['hit_robot_after_release']:
        print('  !! the ball touched the robot again after the release')
    print('After')
    print(f"  ball ends at {fmt(np.round(a['final_pos'], 3))} (speed {a['final_speed']:.3f} m/s), "
          f"{a['final_to_pick'] * 100:.1f} cm from where the gripper picks ({fmt(np.round(a['pick_ball'], 3))})")
    if res['clearance']:
        print('Clearance arm + gripper vs floor/mechanism (min per move; < 0 = INSIDE)')
        for label in res['labels']:
            if label in res['clearance']:
                dist, rg, sg, t = res['clearance'][label]
                txt = f'> {CLEARANCE_MAX:.1f} m' if dist >= CLEARANCE_MAX else f'{dist * 100:6.1f} cm'
                flag = '  !! COLLISION' if dist <= 0 else ('  ! close' if dist < 0.03 else '')
                print(f"  {label:18s} {txt}  ({rg} vs {sg}){flag}")


def save(res, out_dir=None, plot=True):
    out_dir = out_dir or os.path.join(OUT, 'runs')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{os.path.splitext(res['config'])[0]}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    T = res['T']
    every = max(1, int(round(0.001 / res['model'].opt.timestep)))
    with open(stem + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'phase', 'ball_x', 'ball_y', 'ball_z', 'ball_vx', 'ball_vy', 'ball_vz', 'finger_left',
                    'finger_right', 'contact_finger', 'contact_scene', 'contact_robot'] + JOINTS)
        qa = [res['model'].joint(j).qposadr[0] for j in JOINTS]
        for i in range(0, len(T), every):
            w.writerow([f'{T[i]:.4f}', res['labels'][res['label_of'][i]], *np.round(res['ball_pos'][i], 5),
                        *np.round(res['ball_vel'][i], 4), *np.round(res['fingers'][i], 5), int(res['c_finger'][i]),
                        int(res['c_scene'][i]), int(res['c_robot'][i]), *np.round(res['Q'][i, qa], 5)])
    files = [stem + '.csv']
    if plot:
        files.append(plot_run(res, stem + '.png'))
    print('Saved ' + ', '.join(files))
    return files


def plot_run(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a, ev, ctx = res['a'], res['events'], res['ctx']
    pl = ctx['plane']
    T = res['T']
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.6, 1]})
    s = to_design(res['ball_pos']) @ pl.u
    z = res['ball_pos'][:, 2]
    k0 = int(np.searchsorted(T, ev['swing_start']))
    kr = int(np.searchsorted(T, a['release_t']))
    ax.plot(s[k0:kr + 1], z[k0:kr + 1], color='0.5', lw=2, label='ball in the gripper (swing)')
    ax.plot(s[kr:], z[kr:], color='tab:orange', lw=2, label='ball, physics')
    for key, style, what in (('model_on_open', '--', 'model: free when the fingers start to move'),
                             ('model_at_release', ':', 'model: free at the physics release')):
        mb = a[key]
        if mb is None:
            continue
        s0, z0, vs, vz = mb[2]
        tt_ = np.linspace(0, 1.5, 300)
        zz = z0 + vz * tt_ - 0.5 * dt.G * tt_ ** 2
        keep = zz > min(z.min(), res['info']['floor']) - 0.05
        ax.plot(s0 + vs * tt_[keep], zz[keep], style, color='tab:blue', label=what)
    mech = res['info']['mechanism']
    if mech:
        V, _ = stl_mesh(mech['file'], UNITS[res['phys']['scene']['return_mechanism'].get('units', 'mm')])
        W = V @ mech['R'].T + mech['position']
        ax.scatter(to_design(W) @ pl.u, W[:, 2], s=1, color='tab:green', alpha=0.2, label='return mechanism (all points)')
    s_t = math.sqrt(max(ctx['target'] ** 2 - pl.e ** 2, 0.0))
    ax.axhline(res['info']['floor'], color='k', lw=0.8)
    ax.plot([s_t], [ctx['height']], 'rv', ms=10, label=f"target {ctx['target']} m")
    ax.plot([to_design(a['pick_ball']) @ pl.u], [a['pick_ball'][2]], 'ks', label='pick (ball centre)')
    # view: pick .. touch-down + 0.6 m (and the whole mechanism); the ball may roll on out of view
    xs = [float(to_design(a['pick_ball']) @ pl.u), float(s[k0:kr + 1].min()), s_t]
    if a['touch'] is not None:
        xs.append(float(to_design(a['touch']['pos']) @ pl.u) + 0.6)
    if mech:
        xs += [float((to_design(W) @ pl.u).min()), float((to_design(W) @ pl.u).max())]
    ax.set_xlim(min(xs) - 0.2, max(xs) + 0.2)
    ax.set_xlabel('along the throw from the base axis, s [m]')
    ax.set_ylabel('height above base [m]')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title(f"{res['config']}: side view in the throwing plane")
    t0 = ev['release_plan']
    w = (T > ev['send'] - 0.05) & (T < max(a['release_t'], ev['open']) + 0.08)
    ms = (T[w] - t0) * 1000
    ax2.plot(ms, res['fingers'][w, 0] * 1000, label='finger opening [mm]')
    ax2.plot(ms, np.linalg.norm(res['ball_vel'][w], axis=1) * 10, label='ball speed [m/s x 10]')
    ax2.fill_between(ms, 0, 26, where=res['c_finger'][w], color='tab:red', alpha=0.12, label='ball touches finger')
    for n, (t, what, c) in enumerate(((ev['send'], 'open sent', 'k'), (ev['open'], 'fingers start', 'tab:purple'),
                                      (t0, 'release pose', 'tab:blue'), (a['release_t'], 'ball free', 'tab:red'))):
        ax2.axvline((t - t0) * 1000, color=c, ls='--', lw=1)
        ax2.text((t - t0) * 1000, 33.5 - 1.6 * n, ' ' + what, fontsize=7, va='top', ha='left', color=c)
    ax2.set_xlabel('time vs the arm passing the release pose [ms]')
    ax2.set_ylim(0, 34)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc='lower right')
    ax2.set_title(f"release (gripper delay {res['delay'] * 1000:.0f} ms, latency {res['th']['latency'] * 1000:.0f} ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def view(res, slowmo=1.0):
    """Replay the recorded run in MuJoCo's window (loops until you close it). slowmo 4 = four times slower."""
    import mujoco.viewer
    m = res['model']
    d = mujoco.MjData(m)
    T, Q = res['T'], res['Q']
    fps = 60.0
    print(f'Viewer: replaying {T[-1]:.1f} s at 1/{slowmo:g} speed, loops; close the window to quit. '
          'Tips: Tab/Shift+Tab = panels, double-click a body = select, Ctrl+right-drag = move it (no effect: replay).')
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            start = time.time()
            t_sim = 0.0
            while v.is_running() and t_sim <= T[-1]:
                k = min(int(np.searchsorted(T, t_sim)), len(T) - 1)
                d.qpos[:] = Q[k]
                mujoco.mj_forward(m, d)
                v.sync()
                t_sim += 1.0 / fps / slowmo
                time.sleep(max(0.0, start + t_sim * slowmo - time.time()))
            time.sleep(1.0)


# ---------------------------------------------------------------------------------------------------------------
# 8. --where: numbers to place the CAD (no MuJoCo needed)
# ---------------------------------------------------------------------------------------------------------------
def where(config, phys, speed_scale=1.0, latency=None, gripper_delay=None):
    th = tt.load_throw(config, speed_scale, latency)
    ctx = throw_context(th, phys)
    pl, arm = ctx['plane'], ctx['arm']
    delay = float(phys['gripper']['delay']) if gripper_delay is None else float(gripper_delay)

    def both(p):                       # p in the designer frame = pendant base
        pb, p = p, to_world(p)
        return (f"base_link [{p[0] * 1000:7.0f} {p[1] * 1000:7.0f} {p[2] * 1000:6.0f}] mm   pendant Base "
                f"[{pb[0] * 1000:7.0f} {pb[1] * 1000:7.0f} {pb[2] * 1000:6.0f}] mm")
    print(f"{os.path.basename(config)}, ball centre {phys['ball']['center_offset']} m along tool0, "
          f"gripper delay {delay} s, latency {th['latency']} s:")
    for name in ('pick', 'windup', 'release', 'follow'):
        print(f'  ball at {name:8s} {both(arm.tcp(th[name]))}')
    st = tt.state_at(th, delay - th['latency'])
    mb = model_ball(ctx, *st)
    floor = float(phys['scene'].get('floor_height', 0.0))
    for z, what in ((ctx['height'], 'target height'), (floor + float(phys['ball']['radius']), 'touching the floor')):
        hit = model_cross(ctx, mb[2], z)
        if hit is not None:
            print(f'  model landing ({what}, centre z {z:.3f}): {both(to_design(hit[0]))}, {hit[1]:.3f} m from the base axis')
    s_t = math.sqrt(max(ctx['target'] ** 2 - pl.e ** 2, 0.0))
    print(f"  target ({ctx['target']} m)        {both(pl.to_base(s_t, ctx['height']))}")
    u = to_world(pl.u)
    print(f'  throw direction u = [{u[0]:+.4f} {u[1]:+.4f} 0] (base_link) = '
          f'{math.degrees(math.atan2(u[1], u[0])):.1f} deg from base_link x; throwing plane '
          f'{pl.e * 1000:.0f} mm beside the base axis')
    print('  pendant Base = base_link turned 180 deg about z: x and y change sign, z is the same.')


# ---------------------------------------------------------------------------------------------------------------
# 9. A test shape (also handy to try the STL pipeline before the real CAD exists)
# ---------------------------------------------------------------------------------------------------------------
def make_test_chute(path, length=0.6, width=0.2, height=0.08, wall=0.01, units='mm'):
    """U-shaped open channel along x (floor + 2 side walls = 3 closed boxes), origin at the middle of its bottom.
    Concave as a whole: its convex hull would fill the channel up to the wall tops."""
    k = 1.0 / UNITS[units]
    boxes = [((-length / 2, -width / 2, 0.0), (length / 2, width / 2, wall)),
             ((-length / 2, -width / 2, wall), (length / 2, -width / 2 + wall, height)),
             ((-length / 2, width / 2 - wall, wall), (length / 2, width / 2, height))]
    Vs, Fs = [], []
    for lo, hi in boxes:
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        V, F = hull_mesh(c)
        Fs.append(F + sum(len(v) for v in Vs))
        Vs.append(V)
    write_stl(path, np.vstack(Vs) * k, np.vstack(Fs))
    return path


# ---------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=tt.DEFAULT_CONFIG, help='throw_node params file (default: toss)')
    ap.add_argument('--physics', default=DEFAULT_PHYSICS, help='physics settings (default config/physics_throw.yaml)')
    ap.add_argument('--scale', type=float, default=1.0, help='swing.speed_scale knob')
    ap.add_argument('--latency', type=float, help='gripper.latency knob (default: from --config)')
    ap.add_argument('--gripper-delay', type=float, help='ASSUMED real gripper delay (default: physics yaml)')
    ap.add_argument('--stl', help='return mechanism STL (overrides scene.return_mechanism.file)')
    ap.add_argument('--start', choices=['pick', 'windup'], help='start pose (default: physics yaml)')
    ap.add_argument('--no-return', action='store_true', help='stop the arm at the follow pose')
    ap.add_argument('--after', type=float, help='s simulated after the arm stops (default: physics yaml)')
    ap.add_argument('--air-drag', action='store_true', help='switch the air model on')
    ap.add_argument('--view', action='store_true', help='replay in the MuJoCo window afterwards')
    ap.add_argument('--slowmo', type=float, default=4.0, help='viewer: times slower than real (default 4)')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--where', action='store_true', help='print positions for placing the CAD, no simulation')
    args = ap.parse_args(argv)
    phys = load_physics(args.physics)
    if args.stl:
        phys['scene'].setdefault('return_mechanism', {})['file'] = args.stl
    if args.air_drag:
        phys['ball']['air_drag'] = True
    if args.where:
        where(args.config, phys, args.scale, args.latency, args.gripper_delay)
        return 0
    res = simulate(args.config, phys, args.scale, args.latency, args.gripper_delay, args.start,
                   False if args.no_return else None, args.after)
    report(res)
    save(res, plot=not args.no_plot)
    if args.view:
        view(res, args.slowmo)
    return 0


if __name__ == '__main__':
    sys.exit(main())

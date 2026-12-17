#!/usr/bin/env python3
"""Generate throw_robot/arm_hulls.py: the 3D envelope of UR10e + Hand-E for the height checks.

What it does (run once on a machine with ROS; the result is committed, so throw_node, check_throw and
tools/design_throw.py need neither ROS packages nor mesh files at run time):
  1. xacro -> URDF of the UR10e (ur_description, nominal kinematics) and of the Hand-E (robotiq_hande_description,
     root link tool0).
  2. The kinematic chain base_link -> ... -> tool0 -> Hand-E: every joint's origin (xyz, rpy) and axis.
  3. Per link, every vertex of its meshes, in the link frame (mesh origin from the URDF applied):
       - UR10e: collision (STL) AND visual (DAE) meshes together = motor housings, covers, tubes;
       - Hand-E: the VISUAL meshes (its collision model is two cylinders of radius 38.5 mm, but the body is a
         75 x 75 mm box: the box corners stick out 15 mm), fingers both CLOSED (0) and fully OPEN (25 mm), all
         put into one "hand" link in the tool0 frame.
  4. Per link the CONVEX HULL of those vertices. The highest / lowest point of a link in any pose is always one
     of its hull vertices (a linear function -- the height -- takes its maximum over a convex body at a corner),
     so checking the hull vertices checks EVERY point of the housing, not just the joint axes.
  5. Vertices rounded OUTWARD (away from the link's centre) to a 2 mm grid and the hull recomputed: ~10x fewer
     vertices; the hull grows by at most 2*sqrt(3) mm, never shrinks noticeably (rounding error listed below).
Run:  python3 tools/make_arm_hulls.py          (from src/throw_robot, sourced ROS environment)
"""
import os
import struct
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'throw_robot', 'arm_hulls.py')
GRID = 0.002                      # m, outward rounding of the hull vertices
UR_LINKS = ['base_link_inertia', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link',
            'wrist_2_link', 'wrist_3_link']


def share(pkg):
    out = subprocess.run(['ros2', 'pkg', 'prefix', pkg], capture_output=True, text=True, check=True).stdout.strip()
    return os.path.join(out, 'share', pkg)


def mesh_path(url):
    pkg, rel = url[len('package://'):].split('/', 1)
    return os.path.join(share(pkg), rel)


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def origin(elem):
    o = elem.find('origin') if elem is not None else None
    xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
    rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
    return xyz, rpy


def transform(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def read_stl(path):
    b = open(path, 'rb').read()
    if b[:5] == b'solid' and b'facet' in b[:400]:
        return np.array([ln.split()[1:4] for ln in b.decode().splitlines() if ln.strip().startswith('vertex')],
                        dtype=float)
    n = struct.unpack('<I', b[80:84])[0]
    rec = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    return rec['v'].reshape(-1, 3).astype(float)


def read_dae(path):
    """All vertex positions of a COLLADA file, with the node transforms (matrix/translate/rotate/scale) and the
    <unit> scale applied."""
    root = ET.parse(path).getroot()
    ns = {'c': root.tag.split('}')[0][1:]}
    unit = root.find('.//c:asset/c:unit', ns)
    scale = float(unit.get('meter', '1')) if unit is not None else 1.0
    geoms = {}
    for g in root.iterfind('.//c:library_geometries/c:geometry', ns):
        pts = []
        for v in g.iterfind('.//c:vertices', ns):
            sid = v.find('c:input[@semantic="POSITION"]', ns).get('source')[1:]
            src = g.find(f'.//c:source[@id="{sid}"]', ns)
            pts.append(np.array(src.find('c:float_array', ns).text.split(), dtype=float).reshape(-1, 3))
        geoms[g.get('id')] = np.vstack(pts)

    def node_T(node):
        T = np.eye(4)
        for e in node:
            tag = e.tag.split('}')[1]
            vals = np.array(e.text.split(), dtype=float) if e.text else None
            if tag == 'matrix':
                T = T @ vals.reshape(4, 4)
            elif tag == 'translate':
                T = T @ transform(vals, [0, 0, 0])
            elif tag == 'rotate':
                ax, ang = vals[:3] / np.linalg.norm(vals[:3]), np.radians(vals[3])
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.eye(4)
                R[:3, :3] = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
                T = T @ R
            elif tag == 'scale':
                T = T @ np.diag([*vals, 1.0])
        return T

    out = []

    def walk(node, T):
        T = T @ node_T(node)
        for ig in node.findall('c:instance_geometry', ns):
            out.append(apply(T, geoms[ig.get('url')[1:]]))
        for child in node.findall('c:node', ns):
            walk(child, T)

    scenes = root.findall('.//c:library_visual_scenes/c:visual_scene', ns)
    for scene in scenes:
        for node in scene.findall('c:node', ns):
            walk(node, np.eye(4))
    if not out:                                   # no scene graph: plain geometry
        out = list(geoms.values())
    return np.vstack(out) * scale


def read_mesh(url):
    path = mesh_path(url)
    return read_stl(path) if path.lower().endswith('.stl') else read_dae(path)


def link_points(link_elem, kinds=('collision', 'visual')):
    pts = []
    for kind in kinds:
        for e in link_elem.findall(kind):
            mesh = e.find('geometry/mesh')
            if mesh is None:
                continue
            P = read_mesh(mesh.get('filename')) * np.array([float(s) for s in mesh.get('scale', '1 1 1').split()])
            pts.append(apply(transform(*origin(e)), P))
    return np.vstack(pts)


def hull(P):
    """Convex hull vertices, rounded outward to GRID, hull recomputed. Returns (vertices, max rounding error)."""
    V = P[ConvexHull(P).vertices]
    c = V.mean(axis=0)
    Q = c + np.where(V >= c, np.ceil((V - c) / GRID), np.floor((V - c) / GRID)) * GRID
    Q = np.unique(np.round(Q, 4), axis=0)
    Q = Q[ConvexHull(Q).vertices]
    # How much the extent changed in any direction u (support function max_v u.v): check 4000 random directions.
    # >= 0 means the rounded hull contains the original one in that direction (conservative).
    u = np.random.default_rng(0).normal(size=(4000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    diff = (Q @ u.T).max(axis=0) - (V @ u.T).max(axis=0)
    return Q, (float(diff.min()), float(diff.max()))


def xacro(path, *args):
    return ET.fromstring(subprocess.run(['xacro', path, *args], capture_output=True, text=True, check=True).stdout)


def main():
    ur = xacro(os.path.join(share('ur_description'), 'urdf', 'ur.urdf.xacro'), 'ur_type:=ur10e', 'name:=ur')
    he = xacro(os.path.join(share('robotiq_hande_description'), 'urdf', 'robotiq_hande_gripper.urdf.xacro'),
               'use_fake_hardware:=true')
    chain = []                                     # base_link -> tool0
    by_child = {j.find('child').get('link'): j for j in ur.findall('joint')}
    link = 'tool0'
    while link != 'base_link':
        j = by_child[link]
        xyz, rpy = origin(j)
        axis = j.find('axis')
        chain.append({'name': j.get('name'), 'parent': j.find('parent').get('link'), 'child': link,
                      'xyz': xyz, 'rpy': rpy, 'type': j.get('type'),
                      'axis': [float(v) for v in axis.get('xyz').split()] if axis is not None else None})
        link = j.find('parent').get('link')
    chain.reverse()
    links = {lk.get('name'): lk for lk in ur.findall('link')}
    hulls, report = {}, []
    for name in UR_LINKS:
        hulls[name], err = hull(link_points(links[name]))
        report.append((name, len(hulls[name]), err))
    # Hand-E: everything in the tool0 frame. Its joints: tool0 -> coupler -> hande_link -> fingers / end.
    hj = {j.find('child').get('link'): j for j in he.findall('joint')}
    hl = {lk.get('name'): lk for lk in he.findall('link')}

    def to_tool0(link, finger=0.0):
        T = np.eye(4)
        while link != 'tool0':
            j = hj[link]
            Tj = transform(*origin(j))
            if j.get('type') == 'prismatic':
                Tj[:3, 3] += finger * np.array([float(v) for v in j.find('axis').get('xyz').split()])
            T = Tj @ T
            link = j.find('parent').get('link')
        return T

    hand = [apply(to_tool0('robotiq_hande_coupler'), link_points(hl['robotiq_hande_coupler'], ('visual',))),
            apply(to_tool0('robotiq_hande_link'), link_points(hl['robotiq_hande_link'], ('visual',)))]
    for finger in ('robotiq_hande_left_finger', 'robotiq_hande_right_finger'):
        for opening in (0.0, 0.025):
            hand.append(apply(to_tool0(finger, opening), link_points(hl[finger], ('visual', 'collision'))))
    hulls['hand'], err = hull(np.vstack(hand))
    report.append(('hand', len(hulls['hand']), err))
    tcp = to_tool0('robotiq_hande_end')[:3, 3]

    with open(OUT, 'w') as f:
        f.write('"""GENERATED by tools/make_arm_hulls.py (do not edit): UR10e + Hand-E envelope for the\n'
                'height checks.\n\n'
                'CHAIN: URDF joints base_link -> tool0 (ur_description, ur10e, nominal kinematics).\n'
                'HULLS: per link the convex hull vertices (m, link frame) of its meshes: UR10e collision + visual,\n'
                'Hand-E visual with fingers closed and open, in the tool0 frame.\n'
                f'Rounded outward to {GRID * 1000:.0f} mm.\n'
                'TCP: Hand-E fingertip point (robotiq_hande_end) in the tool0 frame.\n"""\n')
        f.write(f'GRID = {GRID}\n')
        f.write(f'TCP = {[round(float(v), 5) for v in tcp]}\n')
        f.write('CHAIN = [\n')
        for j in chain:
            f.write(f'    {j!r},\n')
        f.write(']\n')
        f.write('HULLS = {\n')
        for name, V in hulls.items():
            f.write(f'    {name!r}: [\n')
            for v in V:
                f.write(f'        ({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}),\n')
            f.write('    ],\n')
        f.write('}\n')
    print(f'Wrote {OUT}')
    for name, n, (lo, hi) in report:
        print(f'  {name:18s} {n:4d} hull vertices; rounding changed the extent in any direction by '
              f'{lo * 1000:+.1f} .. {hi * 1000:+.1f} mm')
    print(f'  TCP (fingertips) in tool0: {tcp.round(4)}')


if __name__ == '__main__':
    main()

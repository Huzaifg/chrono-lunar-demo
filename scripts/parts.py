"""Chrono VIPER meshes and the drum and grouser dimensions used in this run."""

import os
from math import cos, pi, sin
from pathlib import Path

import bpy
import numpy as np

s = bpy.context.scene
root = Path(os.environ["VIPER_DATA"])


def obj(name, data, parent=None):
    ob = bpy.data.objects.new(name, data)
    s.collection.objects.link(ob)
    if parent:
        ob.parent = parent
    return ob


def mesh(name, v, f, m=None, parent=None, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(v, [], f)
    data.update()
    if m:
        data.materials.append(m)
    if smooth:
        data.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    return obj(name, data, parent)


def material(name, c, metal=0, rough=0.6, glow=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    node = mat.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value = (*c, 1)
    node.inputs["Roughness"].default_value = rough
    node.inputs["Metallic"].default_value = metal
    node.inputs["Emission Color" if bpy.app.version[0] >= 4 else "Emission"].default_value = (*c, 1)
    node.inputs["Emission Strength"].default_value = glow
    return mat


ivory = material("Porcelain alloy", (0.68, 0.72, 0.75), 0.1, 0.48)
gun = material("Machined graphite", (0.05, 0.064, 0.083), 0.64, 0.29)
tread = material("Titanium", (0.175, 0.178, 0.178), 0.72, 0.39)
gold = material("Kapton", (0.77, 0.37, 0.035), 0.38, 0.5)
steel = material("Silver", (0.53, 0.57, 0.59), 0.78, 0.28)
blue = material("Solar glass", (0.042, 0.102, 0.18), 0.25, 0.38)
ink = material("Black", (0.012, 0.014, 0.021), 0.1, 0.4)


def box(name, p, d, m, parent=None, rot=(0, 0, 0), bevel=0):
    v = [(a * d[0] / 2, b * d[1] / 2, c * d[2] / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    ob = mesh(name, v, f, m, parent)
    ob.location = p
    ob.rotation_euler = rot
    if bevel:
        mod = ob.modifiers.new("Edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.harden_normals = bpy.app.version[0] >= 4
    return ob


def cyl(name, p, r, y, m, parent, segments=48):
    v = [
        (r * cos(i * 2 * pi / segments), j * y / 2, r * sin(i * 2 * pi / segments))
        for j in (-1, 1)
        for i in range(segments)
    ]
    f = [(i, i + segments, (i + 1) % segments + segments, (i + 1) % segments) for i in range(segments)]
    f += [tuple(range(segments)), tuple(reversed(range(segments, 2 * segments)))]
    ob = mesh(name, v, f, m, parent)
    ob.location = p
    return ob


def part(file, k, m):
    v = []
    f = []
    for line in (root / ("viper_" + file + ".obj")).read_text().splitlines():
        if line.startswith("v "):
            v.append(tuple(map(float, line.split()[1:4])))
        if line.startswith("f "):
            f.append(tuple(int(x.split("/")[0]) - 1 for x in line.split()[1:]))
    ob = mesh(file, v, f, m, bodies[k])
    if k == 0:
        for mat in (gun, blue, gold, steel):
            ob.data.materials.append(mat)
        for poly in ob.data.polygons:
            x, y, z = poly.center
            if max(v[ix][2] for ix in poly.vertices) < 0.33:
                poly.material_index = 1
            elif abs(y) > 0.69 and abs(poly.normal.y) > 0.8:
                poly.material_index = 2
            elif z > 1.33:
                poly.material_index = 4 if z < 1.82 else 1
            elif abs(x) > 0.72 and abs(poly.normal.x) > 0.92:
                poly.material_index = 0
            elif 0.86 < z < 0.92 and abs(poly.normal.z) > 0.96:
                poly.material_index = 1
    return ob


bodies = [obj("Pose %02d" % k, None) for k in range(17)]
part("chassis", 0, ivory)
for i in range(4):
    side = "L_" if i % 2 == 0 else "R_"
    for j, (file, m) in enumerate([("up_sus", steel), ("bt_sus", gold), ("steer", gun)]):
        part(side + file, 5 + i * 3 + j, m)
    w = bodies[i + 1]
    sign = 1 if i % 2 == 0 else -1
    cyl("Drum", (0, 0, 0), 0.1875, 0.25, tread, w, 72)
    for k in range(16):
        a = k * pi / 8
        box("Grouser", (0.198 * cos(a), 0, -0.198 * sin(a)), (0.02275, 0.25, 0.013), steel, w, (0, a, 0), 0.002)
        box(
            "Grip",
            (0.187 * cos(a + 0.196), 0, -0.187 * sin(a + 0.196)),
            (0.003, 0.248, 0.019),
            gun,
            w,
            (0, a + 0.196, 0),
        )
    for side in [-1, 1]:
        cyl("Ring", (0, side * 0.125, 0), 0.18, 0.008, steel, w, 72)
        cyl("Face", (0, side * 0.13, 0), 0.161, 0.006, gun, w, 72)
        cyl("Core", (0, side * 0.134, 0), 0.073, 0.016, gold, w)
        cyl("Cap", (0, side * 0.142, 0), 0.048, 0.01, steel, w)
        for k in range(8):
            a = k * pi / 4
            box("Spoke", (0.11 * cos(a), side * 0.135, -0.11 * sin(a)), (0.10, 0.009, 0.016), tread, w, (0, a, 0))
            cyl("Bolt", (0.172 * cos(a), side * 0.13, -0.172 * sin(a)), 0.006, 0.008, gun, w, 8)
            cyl("Bolt", (0.06 * cos(a), side * 0.144, -0.06 * sin(a)), 0.004, 0.008, ink, w, 8)
    box("Index", (0.117, sign * 0.141, 0), (0.078, 0.004, 0.013), ivory, w)

# Use one mesh per rigid-body frame.
bpy.context.view_layer.update()
for b in bodies:
    parts = list(b.children)
    if len(parts) < 2:
        continue
    bpy.ops.object.select_all(action="DESELECT")
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
bpy.ops.object.select_all(action="DESELECT")
for k, b in enumerate(bodies):
    b.rotation_mode = "QUATERNION"
    if k == 0:
        b.name = "Chassis"
    elif k <= 4:
        b.name = "Wheel " + ["LF", "RF", "LR", "RR"][k - 1]
    else:
        b.name = ["Upper arm ", "Lower arm ", "Upright "][(k - 5) % 3] + ["LF", "RF", "LR", "RR"][(k - 5) // 3]


def assign_pose(row):
    for k, b in enumerate(bodies):
        b.location = tuple(float(row[c + str(k)]) for c in ("x", "y", "z"))
        b.rotation_quaternion = tuple(float(row[c + str(k)]) for c in ("qw", "qx", "qy", "qz"))

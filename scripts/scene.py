"""Blender Cycles, with recorded world poses, material-surface displacement and raw SPH views."""

import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field import PITCH, RASTER, Surface, dem, samples

bpy.ops.wm.read_factory_settings(use_empty=True)
from particle_material import create_cloud
from parts import assign_pose, material, mesh, obj, s

s.render.engine = "CYCLES"
s.render.resolution_x = 1280
s.render.resolution_y = 720
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.compression = 10
s.render.image_settings.color_mode = "RGB"
s.render.use_persistent_data = True
s.render.fps = 25
s.cycles.samples = int(os.getenv("SAMPLES", "10"))
s.cycles.use_adaptive_sampling = False
s.cycles.max_bounces = 1
s.cycles.diffuse_bounces = 0
s.cycles.glossy_bounces = 1
s.cycles.use_denoising = True
s.cycles.denoiser = "OPENIMAGEDENOISE" if os.getenv("CPU") else "OPTIX"
if hasattr(s.cycles, "use_denoising_gpu"):
    s.cycles.use_denoising_gpu = not bool(os.getenv("CPU"))
s.cycles.sample_clamp_indirect = 2
s.view_settings.view_transform = "AgX" if bpy.app.version[0] >= 4 else "Filmic"
s.view_settings.look = "AgX - Medium High Contrast" if bpy.app.version[0] >= 4 else "Medium High Contrast"
s.view_settings.exposure = 0.20
if not os.getenv("CPU"):
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = os.getenv("CUDA_DEVICE", "OPTIX")
    pref.get_devices()
    for dev in pref.devices:
        dev.use = dev.type == pref.compute_device_type
    if not any(dev.use for dev in pref.devices):
        raise RuntimeError("No compatible Cycles device. Set CPU=1 for CPU rendering.")
    s.cycles.device = "GPU"

world = bpy.data.worlds.new("Lunar sky")
world.use_nodes = True
s.world = world
tree = world.node_tree
bg = tree.nodes["Background"]
bg.inputs[0].default_value = (0.82, 0.88, 1, 1)
f = tree.nodes.new("ShaderNodeLightPath")
amount = tree.nodes.new("ShaderNodeMath")
amount.operation = "SUBTRACT"
amount.inputs[0].default_value = 0.235
tree.links.new(f.outputs["Is Camera Ray"], amount.inputs[1])
cl = tree.nodes.new("ShaderNodeMath")
cl.operation = "MAXIMUM"
cl.inputs[1].default_value = 0
tree.links.new(amount.outputs[0], cl.inputs[0])
tree.links.new(cl.outputs[0], bg.inputs[1])
sun = obj("Low sun", bpy.data.lights.new("Sun", "SUN"))
sun.rotation_euler = Vector((-0.905, 0.43, -0.124)).to_track_quat("-Z", "Y").to_euler()
sun.data.energy = 8.8
sun.data.angle = 0.011
sun.data.color = (1, 0.971, 0.916)
cam = obj("Rover camera", bpy.data.cameras.new("Survey"))
cam.data.clip_start = 0.025
cam.data.clip_end = 1500
s.camera = cam
surf = Surface()

# The displacement attribute only shades the mesh where tracked particles have moved.
soil = material("LROC terrain", (0.275, 0.273, 0.269), 0, 0.93)
nt = soil.node_tree
bs = nt.nodes["Principled BSDF"]
bs.inputs["Specular IOR Level" if bpy.app.version[0] >= 4 else "Specular"].default_value = 0.17


def link(a, b):
    nt.links.new(a, b)


def add(ident):
    return nt.nodes.new("ShaderNode" + ident)


def mathnode(op, x, y):
    n = add("Math")
    n.operation = op
    for i, a in enumerate([x, y]):
        if isinstance(a, (float, int)):
            n.inputs[i].default_value = a
        else:
            link(a, n.inputs[i])
    return n.outputs[0]


p = add("NewGeometry").outputs["Position"]


def noise(scale, detail):
    tex = add("TexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = detail
    tex.inputs["Roughness"].default_value = 0.68
    link(p, tex.inputs["Vector"])
    return tex.outputs[0]


coarse = noise(1.4, 3)
fine = noise(46, 2)
grain = mathnode("ADD", mathnode("MULTIPLY", fine, 0.56), mathnode("MULTIPLY", coarse, 0.44))
bump = add("Bump")
bump.inputs["Strength"].default_value = 0.49
bump.inputs["Distance"].default_value = 0.008
link(grain, bump.inputs["Height"])
link(bump.outputs["Normal"], bs.inputs["Normal"])
nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
attr = add("Attribute")
attr.attribute_name = "travel"
wet = mathnode("MINIMUM", 1, mathnode("MULTIPLY", attr.outputs["Fac"], 175))
mix = add("MixRGB")
mix.inputs[1].default_value = (0.56, 0.55, 0.54, 1)
mix.inputs[2].default_value = (0.115, 0.135, 0.16, 1)
link(wet, mix.inputs[0])
mul = add("VectorMath")
mul.operation = "SCALE"
link(mix.outputs[0], mul.inputs[0])
link(grain, mul.inputs["Scale"])
link(mul.outputs[0], bs.inputs["Base Color"])


def grid(name, x, y, z, skip=False):
    h, w = z.shape
    verts = np.empty((h, w, 3), "f")
    verts[:, :, 0] = x
    verts[:, :, 1] = y[:, None]
    verts[:, :, 2] = z
    a = np.arange(h * w, dtype="i").reshape(h, w)[:-1, :-1]
    if skip:
        x0, x1, y0, y1 = skip
        a = a[~((x[:-1] >= x0) & (x[:-1] < x1) & (y[:-1, None] >= y0) & (y[:-1, None] < y1))]
    a = a.ravel()
    m = bpy.data.meshes.new(name)
    m.vertices.add(h * w)
    m.vertices.foreach_set("co", verts.ravel())
    m.loops.add(4 * a.size)
    m.polygons.add(a.size)
    m.loops.foreach_set("vertex_index", np.stack([a, a + 1, a + w + 1, a + w], axis=1).astype("i").ravel())
    m.polygons.foreach_set("loop_start", np.arange(a.size, dtype="i") * 4)
    m.polygons.foreach_set("use_smooth", np.ones(a.size, dtype=bool))
    m.materials.append(soil)
    m.update(calc_edges=True)
    return obj(name, m), verts


from geology import scatter
from terrain import detail_height
from timeline import shots

rows, xyz = samples()


def elevation(x, y):
    return dem(x, y) + detail_height(x, y)


far, _ = grid("LROC 3 m", np.arange(-345, 406, 3), np.arange(-375, 376, 3), RASTER, (-54, 99, -60, 60))
u, v = np.arange(-54, 99.01, 0.25), np.arange(-60, 60.01, 0.25)
mid, _ = grid("Quarter meter", u, v, elevation(u[None, :], v[:, None]), (-12, 60, -15, 15))
stride = int(os.environ.get("STRIDE", "4"))
x = np.r_[surf.x0, surf.x.reshape(-1, stride).mean(1), surf.x1]
y = np.r_[surf.y0, surf.y.reshape(-1, stride).mean(1), surf.y1]
z = elevation(x[None, :], y[:, None]).astype("f")
bed, verts = grid("Wheel tracks", x, y, z)
travel = bed.data.attributes.new(name="travel", type="FLOAT", domain="POINT")
mag = np.zeros_like(z)


def coarsen(a):
    return a.reshape(a.shape[0] // stride, stride, a.shape[1] // stride, stride).mean((1, 3))


def update(k):
    dz, motion = coarsen(surf.dz), coarsen(surf.moved)
    # Recess the context mesh below the current SPH window.
    X = PITCH * int(rows[k]["cx"])
    Y = PITCH * int(rows[k]["cy"])
    inside = (np.abs(x[1:-1] - X) < 3.76) & (np.abs(y[1:-1, None] - Y) < 3.76)
    dz[inside] = -0.16
    verts[1:-1, 1:-1, 2] = z[1:-1, 1:-1] + dz
    mag[1:-1, 1:-1] = motion
    bed.data.vertices.foreach_set("co", verts.ravel())
    travel.data.foreach_set("value", mag.ravel())
    bed.data.update()


rv, rf, ri = scatter(rows, elevation)
rocks = mesh("Basalt fragments", rv.tolist(), rf.tolist())
for gray in (0.085, 0.145, 0.204, 0.248):
    rocks.data.materials.append(material("Rock", (gray, gray * 0.984, gray * 0.942), 0.01, 0.85))
rocks.data.polygons.foreach_set("material_index", ri.astype("i"))
show_particles = create_cloud(surf)
q = Vector((1, -0.08, -0.41)).to_track_quat("-Z", "Y")


def camera(k, mode, frac):
    row = rows[k]
    assign_pose(row)
    pos = Vector(tuple(float(row[c + "0"]) for c in "xyz"))
    rot = Quaternion(tuple(float(row["q" + c + "0"]) for c in "wxyz"))

    def focus(location, aim, f):
        cam.location = location
        cam.rotation_euler = (aim - location).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = f

    yaw = math.atan2((rot @ Vector((1, 0, 0))).y, (rot @ Vector((1, 0, 0))).x)
    basis = Quaternion(Vector((0, 0, 1)), yaw)
    if mode == "SPH":
        focus(pos + basis @ Vector((-1.61, -1.63, 0.79)), pos + basis @ Vector((-0.77, -0.54, -0.185)), 41)
    elif mode == "FRONT":
        focus(pos + basis @ Vector((1.68, -1.62, 0.66)), pos + basis @ Vector((0.79, -0.56, -0.165)), 40)
    elif mode == "MAST":
        cam.location = pos + rot @ Vector((0.24, -0.64, 1.485))
        cam.rotation_euler = (rot @ q).to_euler()
        cam.data.lens = 16.1
    elif mode == "HIGH":
        focus(pos + Vector((-4, -9 + 4 * frac, 11 - 5 * frac)), pos + Vector((5 - 1.3 * frac, 0, 0.32)), 25)
    elif mode == "BOWL":
        fixed = Vector((11, 0, 0.54))
        aim = pos * 0.72 + fixed * 0.28 + Vector((0.12, 0, 0.74))
        focus(Vector((10.4 + 2.0 * frac, -6.14, 4.8)), aim, 32)
    elif mode == "TURN":
        focus(pos + Vector((4, -9, 12 - 4 * frac)), pos + Vector((-0.5, 1, 0.34)), 29)
    elif mode == "CROSS":
        focus(pos + Vector((-1, -3.15, 6.3)), pos + Vector((-0.33, -0.43, 0.13)), 35)
    elif mode == "OUT":
        focus(pos + Vector((-3 - 6 * frac, -4 - 6 * frac, 3 + 7 * frac)), pos + Vector((3, 0.65, 0.40)), 32)
    elif mode == "TRAIL":
        focus(pos + basis @ Vector((-4.1, -2.1, 1.32)), pos + basis @ Vector((-0.92, -0.20, 0.73)), 26)
    else:
        focus(pos + Vector((3.5, -4, 2.4)), pos + Vector((0, 0, 0.45)), 31)


def main():
    folder = Path(os.getenv("FRAMES", "frames"))
    folder.mkdir(exist_ok=True)
    selection = set(int(i) for i in os.getenv("ONLY", "").split(",") if i)
    prev = -1
    for j, (k, mode, a) in enumerate(shots()):
        if selection and j not in selection:
            continue
        path = folder / ("%04d.png" % j)
        if path.exists():
            continue
        start = time.monotonic()
        if k <= prev:
            surf.dz.fill(0)
            surf.moved.fill(0)
            prev = -1
        for i in range(prev + 1, k + 1):
            surf.update(rows[i], xyz[i])
        prev = k
        show_particles(rows[k], xyz[k])
        update(k)
        camera(k, mode, a)
        s.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        print("rendered", j, k, mode, round(time.monotonic() - start, 3), flush=True)


main()

"""Pictures of a walker's clip as walkers_check.mjs bent it, frame by frame, from the side and from the front, on a checkered floor that the
figure walks over as fast as the clip says (checkers) (a planted foot must stay on its square):
    blender -b --factory-startup -P engine/tools/walkers_look.py -- <check.bin> <out prefix> [every] [size]
Writes <out prefix>_side_<frame>.png and <out prefix>_front_<frame>.png (Cycles on the CPU, grey clay, the head a little darker)."""
import json, math, struct, sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
every = int(argv[2]) if len(argv) > 2 else 1
size = int(argv[3]) if len(argv) > 3 else 420
b = open(src, "rb").read()
n = struct.unpack("<I", b[:4])[0]; h = json.loads(b[4:4 + n]); o = 4 + n
nb, nh, F = h["body"]["verts"], h["head"]["verts"], h["frames"]
fb = np.frombuffer(b, "<u4", h["body"]["tris"] * 3, o).reshape(-1, 3); o += fb.nbytes
fh = np.frombuffer(b, "<u4", h["head"]["tris"] * 3, o).reshape(-1, 3); o += fh.nbytes
frames = np.frombuffer(b, "<f4", F * (nb + nh) * 3, o).reshape(F, nb + nh, 3)
per = h["metres"] / F                                         # metres the figure covers each frame

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = 24; sc.cycles.device = "CPU"; sc.render.threads_mode = "FIXED"; sc.render.threads = 24
sc.render.resolution_x = size; sc.render.resolution_y = int(size * 1.3); sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.8, .82, .85, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .9


def mat(name, c):
    m = bpy.data.materials.new(name); m.use_nodes = True; bsdf = m.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value = (*c, 1); bsdf.inputs["Roughness"].default_value = .7
    return m


def floor():
    """checkers"""
    me = bpy.data.meshes.new("floor"); s = 4.0; me.from_pydata([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], [], [(0, 1, 2, 3)]); ob = bpy.data.objects.new("floor", me); sc.collection.objects.link(ob)
    m = bpy.data.materials.new("floor"); m.use_nodes = True; nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); ch = nt.nodes.new("ShaderNodeTexChecker"); ch.inputs["Scale"].default_value = 10.0
    ch.inputs["Color1"].default_value = (.55, .55, .55, 1); ch.inputs["Color2"].default_value = (.35, .35, .35, 1)
    nt.links.new(tc.outputs["Object"], ch.inputs["Vector"]); nt.links.new(ch.outputs["Color"], bsdf.inputs["Base Color"])
    ob.data.materials.append(m)
    # Blender is z up: the figure's y up goes to Blender's z
    ob.rotation_euler = (math.radians(90), 0, 0)


floor()
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.5; so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so); so.rotation_euler = (math.radians(50), 0, math.radians(30))
mb, mh = mat("body", (.62, .6, .57)), mat("head", (.45, .38, .33))
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = 2.4; co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co

me = bpy.data.meshes.new("fig"); ob = bpy.data.objects.new("fig", me); sc.collection.objects.link(ob)
ob.rotation_euler = (math.radians(90), 0, 0)                     # figure's (x, y, z) -> Blender's (x, -z, y): looking +z becomes looking -y
ob.data.materials.append(mb); ob.data.materials.append(mh)
F2 = np.vstack([fb, fh + nb])
for f in range(0, F, every):
    v = frames[f].astype(float).copy(); v[:, 2] += f * per             # walks forward over the floor
    me.clear_geometry(); me.from_pydata(v.tolist(), [], F2.tolist())
    for p, poly in enumerate(me.polygons):
        poly.material_index = 0 if p < len(fb) else 1
    me.update()
    zc = f * per + .1
    for view, loc, rot in (("side", (3.0, -zc, .95), (math.radians(90), 0, math.radians(90))), ("front", (0, -zc - 3.0, .95), (math.radians(90), 0, 0))):
        co.location = loc; co.rotation_euler = rot
        sc.render.filepath = f"{out}_{view}_{f:02d}.png"; bpy.ops.render.render(write_still=True)
print("wrote", out)

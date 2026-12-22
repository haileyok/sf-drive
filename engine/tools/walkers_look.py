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
F = h["frames"]; pieces = h.get("pieces") or [h["body"], h["head"]]
faces, at = [], 0
for p in pieces:
    faces.append(np.frombuffer(b, "<u4", p["tris"] * 3, o).reshape(-1, 3) + at); o += p["tris"] * 12; at += p["verts"]
frames = np.frombuffer(b, "<f4", F * at * 3, o).reshape(F, at, 3)
per = 0.0 if h.get("goes") else h["metres"] / F             # metres the figure covers each frame (a clip that goes somewhere has it in its corners)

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
    me = bpy.data.meshes.new("floor"); s = 12.0; me.from_pydata([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], [], [(0, 1, 2, 3)]); ob = bpy.data.objects.new("floor", me); sc.collection.objects.link(ob)
    m = bpy.data.materials.new("floor"); m.use_nodes = True; nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); ch = nt.nodes.new("ShaderNodeTexChecker"); ch.inputs["Scale"].default_value = 10.0
    ch.inputs["Color1"].default_value = (.55, .55, .55, 1); ch.inputs["Color2"].default_value = (.35, .35, .35, 1)
    nt.links.new(tc.outputs["Object"], ch.inputs["Vector"]); nt.links.new(ch.outputs["Color"], bsdf.inputs["Base Color"])
    ob.data.materials.append(m)
    # Blender is z up: the figure's y up goes to Blender's z
    ob.rotation_euler = (math.radians(90), 0, 0)


floor()
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.5; so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so); so.rotation_euler = (math.radians(50), 0, math.radians(30))
looks = [mat("body", (.62, .6, .57)), mat("head", (.45, .38, .33)), mat("tail", (.55, .25, .10))]
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = 2.4; co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co

me = bpy.data.meshes.new("fig"); ob = bpy.data.objects.new("fig", me); sc.collection.objects.link(ob)
ob.rotation_euler = (math.radians(90), 0, 0)                     # figure's (x, y, z) -> Blender's (x, -z, y): looking +z becomes looking -y
for m in looks:
    ob.data.materials.append(m)
F2 = np.vstack(faces); which = np.concatenate([np.full(len(f), min(i, 2)) for i, f in enumerate(faces)])
for f in range(0, F, every):
    v = frames[f].astype(float).copy(); v[:, 2] += f * per             # walks forward over the floor
    me.clear_geometry(); me.from_pydata(v.tolist(), [], F2.tolist())
    me.polygons.foreach_set("material_index", which.astype(np.int32))
    me.update()
    zc = f * per + .1
    if h.get("goes"):                                                   # the camera goes along with the hips
        mid = v[:, [0, 2]].mean(0); zc = mid[1] + .1
    xc = mid[0] if h.get("goes") else 0.0
    # from a little above (8 degrees), so that the floor shows
    for view, loc, rot in (("side", (xc + 3.0, -zc, 1.37), (math.radians(82), 0, math.radians(90))), ("front", (xc, -zc - 3.0, 1.37), (math.radians(82), 0, 0))):
        co.location = loc; co.rotation_euler = rot
        sc.render.filepath = f"{out}_{view}_{f:02d}.png"; bpy.ops.render.render(write_still=True)
print("wrote", out)

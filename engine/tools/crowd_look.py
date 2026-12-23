"""A picture of a crowd frame as tools/crowd_shot.mjs bent it: textured, in its colour sets, on a grey ground, under a sun and a pale sky.
    blender -b --factory-startup -P engine/tools/crowd_look.py -- <shot.bin> <out.png> [width] [height] [samples]
The camera stands at the frame's eye and looks where it looked (or as the shot's `camera` says: { pos, at, lens }). Cycles on the CPU. Only to look at before believing."""
import json, math, struct, sys
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
W = int(argv[2]) if len(argv) > 2 else 1600
H = int(argv[3]) if len(argv) > 3 else 900
SAMPLES = int(argv[4]) if len(argv) > 4 else 48
b = open(src, "rb").read()
n = struct.unpack("<I", b[:4])[0]; h = json.loads(b[4:4 + n]); o = 4 + n
part = Path(h["dir"])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = SAMPLES; sc.cycles.device = "CPU"; sc.render.threads_mode = "FIXED"; sc.render.threads = 24
sc.render.resolution_x = W; sc.render.resolution_y = H; sc.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.62, 0.72, 0.86, 1); bg.inputs[1].default_value = 0.9


def material(i, q):
    m = bpy.data.materials.new(q.get("name", f"m{i}")); m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; L = nt.links
    bsdf = N["Principled BSDF"]
    attr = N.new("ShaderNodeVertexColor"); attr.layer_name = "col"
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs["Factor"].default_value = 1
    base = q.get("base", [1, 1, 1])
    tint = N.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs["Factor"].default_value = 1
    tint.inputs["B"].default_value = (*base, 1)
    if q.get("color") and (part / q["color"]).exists():
        tex = N.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(str(part / q["color"])); L.new(tex.outputs["Color"], tint.inputs["A"])
        if "cutout" in q.get("flags", []): L.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    else:
        tint.inputs["A"].default_value = (0.7, 0.7, 0.7, 1)
    L.new(tint.outputs["Result"], mix.inputs["A"]); L.new(attr.outputs["Color"], mix.inputs["B"]); L.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = min(1.0, max(0.3, float(q.get("rough", 0.8)) * 0.85))
    bsdf.inputs["Metallic"].default_value = float(q.get("metal", 0)) if q.get("family") == "metal" else 0.0
    if q.get("family") == "skin":
        bsdf.inputs["Subsurface Weight"].default_value = 0.15; bsdf.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2); bsdf.inputs["Subsurface Scale"].default_value = 0.01
    return m


mats = [material(i, q) for i, q in enumerate(h["materials"])]
lowest = []
for pc in h["pieces"]:
    V, T = pc["verts"], pc["tris"]
    pos = np.frombuffer(b, "<f4", V * 3, o).reshape(V, 3); o += V * 12
    uv = np.frombuffer(b, "<f4", V * 2, o).reshape(V, 2); o += V * 8
    col = np.frombuffer(b, "u1", V * 4, o).reshape(V, 4); o += V * 4
    idx = np.frombuffer(b, "<u4", T * 3, o).reshape(T, 3); o += T * 12
    mt = np.frombuffer(b, "<u2", T, o); o += (T * 2 + 3) & ~3
    lowest.append(pos[:, 1].min())
    me = bpy.data.meshes.new(pc["name"])
    # scene (x east, y up, z north) -> Blender (x east, y north, z up)
    me.from_pydata([(float(p[0]), float(p[2]), float(p[1])) for p in pos], [], [tuple(int(k) for k in t[::-1]) for t in idx])
    used = sorted(set(mt.tolist())); slot = {m: k for k, m in enumerate(used)}
    for m in used: me.materials.append(mats[m])
    me.polygons.foreach_set("material_index", [slot[m] for m in mt.tolist()])
    loops = idx[:, ::-1].reshape(-1)
    uvl = me.uv_layers.new(name="uv"); uvl.data.foreach_set("uv", np.c_[uv[loops, 0], 1 - uv[loops, 1]].reshape(-1).astype(np.float32))
    ca = me.color_attributes.new("col", "BYTE_COLOR", "POINT"); ca.data.foreach_set("color_srgb", (col.astype(np.float32) / 255).reshape(-1))
    me.polygons.foreach_set("use_smooth", [True] * T)
    ob = bpy.data.objects.new(pc["name"], me); sc.collection.objects.link(ob)

# the ground: the lines' free width as the shot brings it (pavement light, crossings dark), else a grey plane under the lowest foot
ex, ey, ez = h["eye"]
def plain(name, rgb):
    gm = bpy.data.materials.new(name); gm.use_nodes = True; gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85; return gm
if h.get("ground"):
    for name, tri, rgb in (("pavement", h["ground"][0], (0.42, 0.41, 0.39)), ("crossings", h["ground"][1], (0.12, 0.12, 0.13))):
        if not tri: continue
        P = np.array(tri, float).reshape(-1, 3)
        me = bpy.data.meshes.new(name); me.from_pydata([(p[0], p[2], p[1] - 0.004) for p in P], [], [(k + 2, k + 1, k) for k in range(0, len(P), 3)])
        me.materials.append(plain(name, rgb)); ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
else:
    bpy.ops.mesh.primitive_plane_add(size=600, location=(ex, ez, min(lowest) - 0.005 if lowest else ey - 1.7))
    bpy.context.object.data.materials.append(plain("ground", (0.32, 0.31, 0.3)))
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 4.5; sun.angle = math.radians(1.5)
so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so); so.rotation_euler = (math.radians(50), 0, math.radians(35))

cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co
c = h.get("camera") or {}
pos = c.get("pos") or [ex, ey, ez]
view = h.get("view") or [0, 1]
at = c.get("at") or [pos[0] + view[0] * 10, pos[1] - 0.6, pos[2] + view[1] * 10]
cam.lens = c.get("lens", 28)
co.location = (pos[0], pos[2], pos[1])
d = np.array([at[0] - pos[0], at[2] - pos[2], at[1] - pos[1]], float); d /= np.linalg.norm(d)
co.rotation_mode = "XYZ"; co.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0, math.atan2(d[1], d[0]) - math.pi / 2)
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("wrote", out)

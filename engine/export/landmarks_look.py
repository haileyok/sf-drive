"""Blender, CPU only: a picture of one dumped landmark (landmarks_dump.py) the way the part describes it, to check it without the graphics card.

  blender -b --factory-startup -P landmarks_look.py -- <dump>/<name>.json <out.png> --eye x,y,z --at x,y,z [--fov 60] [--hour 15] [--sun az,el]
                                                       [--spp 48] [--size 800x500] [--ev stops] [--normals corners.npy]

Model frame (metres, Z up, front -Y). Materials as the part has them: the sheet's colour times the tint, real glass (a clear sheet that reflects
by Fresnel), thin blinds, lamps that glow by their hours with the lights of the dump (lumens / 683 = watts). By day a sky of Blender's own with
the sun at `--sun` (degrees: direction round Z from +X, height); at night none. The film is scaled so that its 97th percentile is 0.8 (or by
2^ev), then a soft shoulder: compare pictures by what is in them, not by their brightness. --normals: one normal per corner, in the model's
frame (landmarks_prep.smooth on the dump), else flat faces.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
src, out = Path(a[0]), Path(a[1])
opt = {a[i][2:]: a[i + 1] for i in range(2, len(a) - 1) if a[i].startswith("--")}
vec = lambda s: tuple(float(v) for v in s.split(","))
hour = float(opt.get("hour", 15))
LMA = Path.home() / "scratch-ref/sf-drive/round7/assets/landmarks"

j = json.loads(src.read_text())
b = open(src.with_suffix(".bin"), "rb").read()
o = 0


def take(dt, n):
    global o
    x = np.frombuffer(b, dt, n, o)
    o += x.nbytes + (16 - x.nbytes % 16) % 16
    return x


n, t = j["corners"], j["tris"]
P = take(np.float32, n * 3).reshape(-1, 3)
UV = take(np.float32, n * 2).reshape(-1, 2)
C = take(np.float32, n * 3).reshape(-1, 3)
M = take(np.uint16, t)
X = take(np.uint32, t) if j.get("words") else np.zeros(t, np.uint32)

bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("lm")
me.from_pydata(P.tolist(), [], np.arange(n).reshape(-1, 3).tolist())
me.uv_layers.new(name="uv").data.foreach_set("uv", UV.ravel())
ca = me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER")
ca.data.foreach_set("color", np.column_stack([C, np.ones(n)]).astype(np.float32).ravel())
if "normals" in opt:
    me.polygons.foreach_set("use_smooth", [True] * t)
    me.normals_split_custom_set(np.load(opt["normals"]).astype(np.float32).reshape(-1, 3).tolist())


def burns(x):
    """the flag timed: from | to << 16 in hundredths of an hour"""
    on, off = (x & 0xffff) / 100, (x >> 16) / 100
    return True if on == off else (on <= hour < off) if on < off else (hour >= on or hour < off)


lit = np.array([burns(int(x)) for x in X])
# the same material, lit and not, are two slots
slots, mi = {}, np.zeros(t, int)
for i in range(t):
    k = (int(M[i]), bool(lit[i]) and bool((j["mats"][M[i]].get("engine") or {}).get("emit")))
    mi[i] = slots.setdefault(k, len(slots))


def node(nt, kind, **kw):
    x = nt.nodes.new(kind)
    for k, v in kw.items():
        x.inputs[k].default_value = v
    return x


def make(m, on):
    e = m.get("engine") or {}
    mat = bpy.data.materials.new(m["name"] + (" on" if on else ""))
    nt = mat.node_tree
    nt.nodes.clear()
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    tint = nt.nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "tint"
    col = tint.outputs["Color"]
    base = e.get("base") if "glass" not in e.get("flags", ()) else None
    c0 = base or m["color"]
    mul = node(nt, "ShaderNodeMix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
    mul.inputs[0].default_value = 1
    nt.links.new(col, mul.inputs[6])
    sheet = m.get("sheet")
    f = LMA / f"tex/{sheet}_c.webp" if sheet else None
    if "files" in e:                                      # a sheet of the engine's own (lm_mosaic.py)
        f = Path(e["files"]["color"])
    if f and f.exists():
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(str(f), check_existing=True)
        nt.links.new(im.outputs["Color"], mul.inputs[7])
    else:
        mul.inputs[7].default_value = (*c0, 1)
    flags = e.get("flags", [])
    rough, metal = e.get("rough", m["rough"]), e.get("metal", m["metal"])
    if "glass" in flags:
        tr = node(nt, "ShaderNodeBsdfTransparent", Color=(*e.get("base", (.9, .9, .9)), 1))
        gl = node(nt, "ShaderNodeBsdfGlossy", Roughness=.02)
        fr = node(nt, "ShaderNodeFresnel", IOR=1.52)
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(fr.outputs[0], mx.inputs[0])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(gl.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], outn.inputs[0])
        return mat
    bs = node(nt, "ShaderNodeBsdfPrincipled", Roughness=rough * rough if False else rough, Metallic=metal)
    nt.links.new(mul.outputs[2], bs.inputs["Base Color"])
    if "thin" in flags:
        p0 = (e.get("p") or [.25])[0]
        tl = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(mul.outputs[2], tl.inputs["Color"])
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = p0
        nt.links.new(bs.outputs[0], mx.inputs[1])
        nt.links.new(tl.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], outn.inputs[0])
        return mat
    if on:
        em = e["emit"]
        k = max(em)
        bs.inputs["Emission Color"].default_value = (*[v / k for v in em], 1)
        bs.inputs["Emission Strength"].default_value = math.pi * k / 683
    if "nocast" in flags:
        lp, tr, mx = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeBsdfTransparent"), nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
        nt.links.new(bs.outputs[0], mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], outn.inputs[0])
        return mat
    nt.links.new(bs.outputs[0], outn.inputs[0])
    return mat


for (m_, on), s in sorted(slots.items(), key=lambda q: q[1]):
    me.materials.append(make(j["mats"][m_], on))
me.polygons.foreach_set("material_index", mi)
ob = bpy.data.objects.new("lm", me)
sc = bpy.context.scene
sc.collection.objects.link(ob)

day = 6.5 < hour < 19.5
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
if day:
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    az, el = vec(opt.get("sun", "225,35"))
    sky.sun_elevation, sky.sun_rotation = math.radians(el), math.radians(az - 90)
    w.node_tree.links.new(sky.outputs[0], bg.inputs[0])
else:
    bg.inputs[0].default_value = (.002, .003, .006, 1)
    for L in j.get("lights", []):
        if L["when"] not in ("always", "night") and not (L["when"][0] <= hour < L["when"][1]):
            continue
        kind = "SPOT" if L["kind"] == "spot" else "POINT"
        ld = bpy.data.lights.new("l", kind)
        ld.energy = L["lumens"] / 683
        ld.shadow_soft_size = L.get("radius", .05)
        c = L.get("color") or ((1, .72, .45) if L.get("kelvin", 2850) < 3500 else (1, .95, .9))
        ld.color = c[:3]
        lo = bpy.data.objects.new("l", ld)
        lo.location = L["pos"]
        if kind == "SPOT":                  # lumens in the beam; Blender gives a spot the power of a whole point light
            ld.energy *= 2 / (1 - math.cos(math.radians(L["angle"][1])))
            ld.spot_size = math.radians(2 * L["angle"][1])
            ld.spot_blend = 1 - L["angle"][0] / max(1e-3, L["angle"][1])
            d = L["dir"]
            lo.rotation_mode = "QUATERNION"
            from mathutils import Vector
            lo.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(d))
        sc.collection.objects.link(lo)
if day:  # lamps that burn by day light the rooms too
    for L in j.get("lights", []):
        if L["when"] == "night" or (L["when"] != "always" and not (L["when"][0] <= hour < L["when"][1])):
            continue
        ld = bpy.data.lights.new("l", "POINT")
        ld.energy = L["lumens"] / 683
        ld.shadow_soft_size = L.get("radius", .05)
        ld.color = (1, .72, .45)
        lo = bpy.data.objects.new("l", ld)
        lo.location = L["pos"]
        sc.collection.objects.link(lo)

from mathutils import Vector  # noqa: E402
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
e_, t_ = Vector(vec(opt["eye"])), Vector(vec(opt["at"]))
cam.location = e_
cam.rotation_mode = "QUATERNION"
cam.rotation_quaternion = (t_ - e_).to_track_quat("-Z", "Y")
cam.data.angle = math.radians(float(opt.get("fov", 60)))
cam.data.clip_start = .05
W_, H_ = (int(v) for v in opt.get("size", "800x500").split("x"))
r = sc.render
r.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = int(opt.get("spp", 48))
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
r.resolution_x, r.resolution_y, r.resolution_percentage = W_, H_, 100
r.image_settings.file_format = "OPEN_EXR"
r.filepath = str(out.with_suffix(".exr"))
sc.view_settings.view_transform = "Standard"
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(str(out.with_suffix(".exr")))
px = np.array(im.pixels[:], np.float32).reshape(H_, W_, 4)[::-1, :, :3]
Y = px @ np.array([.2126, .7152, .0722])
x = px * (2 ** float(opt["ev"]) if "ev" in opt else .8 / max(1e-6, np.percentile(Y, 97)))
x = x / (1 + x * .35) * 1.35
x = np.clip(x, 0, 1)
x = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
im2 = bpy.data.images.new("o", W_, H_)
im2.pixels = np.dstack([x, np.ones((H_, W_))])[::-1].astype(np.float32).ravel()
im2.filepath_raw, im2.file_format = str(out), "PNG"
im2.save()
print(f"> {out}: {W_}x{H_}, {len(j.get('lights', []))} lights in the dump, hour {hour}")

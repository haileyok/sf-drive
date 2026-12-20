"""Pictures of a person on the processor, neutral light, to judge the model apart from the game: look.py -- <person> <out prefix> <shots> [samples] [hair] [clothes]
   shots: name:yaw,pitch,height,distance,lens,width,height;..."""
import bpy, sys, math, os
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A = sys.argv[sys.argv.index("--") + 1:]; name, out, shots = A[:3]; samples = int(A[3]) if len(A) > 3 else 48; opt = set(A[4:])
W = os.path.expanduser("~/scratch-ref/sf-drive/work/player/")
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene


def mesh(n, v, f, uv=None, mats=(), mi=None, smooth=True):
    me = bpy.data.meshes.new(n); q = [tuple(int(i) for i in p if i >= 0) for p in f]; used = np.unique(np.concatenate(q)); m = np.zeros(len(v), int); m[used] = np.arange(len(used))
    me.from_pydata(v[used].tolist(), [], [tuple(m[list(p)]) for p in q])
    if uv is not None:
        l = me.uv_layers.new(name="u"); w = np.concatenate([uv[k][:len(p)] for k, p in enumerate(q)]); l.data.foreach_set("uv", w.astype("f").ravel())
    for a in mats: me.materials.append(a)
    if mi is not None: me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", np.full(len(q), smooth)); o = bpy.data.objects.new(n, me); sc.collection.objects.link(o); return o


def nodes(n):
    m = bpy.data.materials.new(n); m.use_nodes = True; t = m.node_tree; return m, t, t.nodes["Principled BSDF"]


def img(t, path, raw=False, ext="EXTEND"):
    n = t.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(path, check_existing=True); n.image.colorspace_settings.name = "Non-Color" if raw else "sRGB"; n.image.alpha_mode = "CHANNEL_PACKED"; n.extension = ext; return n


def skin(n, c, nn, m, off=0):
    ma, t, p = nodes(n); L = t.links; a, b, d = img(t, c, ext="REPEAT"), img(t, nn, True, "REPEAT"), img(t, m, True, "REPEAT")
    L.new(a.outputs[0], p.inputs["Base Color"]); k = t.nodes.new("ShaderNodeNormalMap"); k.uv_map = "u"; L.new(b.outputs[0], k.inputs["Color"]); L.new(k.outputs[0], p.inputs["Normal"])
    s = t.nodes.new("ShaderNodeSeparateColor"); L.new(d.outputs[0], s.inputs[0]); L.new(s.outputs[0], p.inputs["Roughness"])
    p.inputs["Subsurface Weight"].default_value = 1; p.inputs["Subsurface Radius"].default_value = (1, .36, .2); th = t.nodes.new("ShaderNodeMapRange"); th.inputs[1].default_value = .08; th.inputs[2].default_value = .4; th.inputs[3].default_value = .0004; th.inputs[4].default_value = .0034; L.new(s.outputs[2], th.inputs[0]); L.new(th.outputs[0], p.inputs["Subsurface Scale"]); p.inputs["Specular IOR Level"].default_value = .42; return ma


D = np.load(W + name + "_head.npz"); v, f, u = D["v"], D["f"], D["u"]
mk = [skin("face", W + name + "_skin_face_c.png", W + name + "_skin_face_n.png", W + name + "_skin_face_m.png"), skin("back", W + name + "_skin_back_c.png", W + name + "_skin_back_n.png", W + name + "_skin_back_m.png")]
mo, _, p = nodes("mouth"); p.inputs["Base Color"].default_value = (.25, .06, .05, 1); mk.append(mo)
mi = np.zeros(14034, int); mi[9230:] = 1; mi[11144:] = 2
h = mesh("head", v, f[:14034], u, mk, mi); s = h.modifiers.new("s", "SUBSURF"); s.levels = s.render_levels = 1
# eyes: one outer skin with the picture on it, seen through a bulge of clear cornea
for q in "LR":
    m, t, p = nodes("eye"); L = t.links; im = img(t, W + name + "_eye.png"); L.new(im.outputs[0], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .5; p.inputs["Coat Weight"].default_value = 1; p.inputs["Coat Roughness"].default_value = .03
    p.inputs["Subsurface Weight"].default_value = .5; p.inputs["Subsurface Radius"].default_value = (1, .5, .3); p.inputs["Subsurface Scale"].default_value = .002
    mesh("eye", D["ev" + q], D["ef"], D["eu"][D["ef"].clip(0)], [m]).modifiers.new("s", "SUBSURF").render_levels = 1
if "wet" in opt or True:
    m, t, p = nodes("tear"); g = t.nodes.new("ShaderNodeBsdfGlossy"); g.inputs["Roughness"].default_value = .05; tr = t.nodes.new("ShaderNodeBsdfTransparent"); fr = t.nodes.new("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.34; mx = t.nodes.new("ShaderNodeMixShader")
    t.links.new(fr.outputs[0], mx.inputs[0]); t.links.new(tr.outputs[0], mx.inputs[1]); t.links.new(g.outputs[0], mx.inputs[2]); t.links.new(mx.outputs[0], t.nodes["Material Output"].inputs[0]); mesh("tear", v, f[24692:25018], None, [m])
if "body" in opt:
    B = np.load(W + "body.npz"); bv, bf = B["v2"], B["f2"]; c = bv[bf].mean(1); keep = c[:, 2] < 1.36
    B1 = B["f1"]; bv, bf, bu = B["v1"], B1, B["u1"]; c = bv[bf].mean(1); keep = c[:, 2] < 1.372 + .1 * np.clip(c[:, 1], 0, .1); tl = np.floor(bu.mean(1)).astype(int)[:, 0]; tiles = [2, 0, 1, 3, 4, 5, 6, 7, 8]
    ms = [skin("b%d" % k, *(W + name + "_skin_b%d_%s.png" % (k, e) for e in "cnm")) for k in tiles]
    from mathutils.kdtree import KDTree
    kd = KDTree(11248); [kd.insert(q, i) for i, q in enumerate(v[:11248])]; kd.balance()
    near = np.array([kd.find(Vector(q))[2] if q[2] > 1.3 else 1 for q in c]); keep &= near > .0035
    if "cloth" in opt: tl2 = np.floor(bu.mean(1)).astype(int)[:, 0]; keep = (tl2 == 2) | ((c[:, 2] < .22) & (c[:, 2] > .06)); z0 = np.zeros(len(c))
    cl, t, p = nodes("base layer"); p.inputs["Base Color"].default_value = (.16, .17, .18, 1); p.inputs["Roughness"].default_value = .85; p.inputs["Sheen Weight"].default_value = .3
    mesh("body", bv, bf[keep], bu[keep], ms, np.array([tiles.index(k) if k in tiles else 1 for k in tl])[keep]); x, z = np.abs(c[:, 0]), c[:, 2]
    top = (z < 1.36) & (z > .93) & (x < np.where(z > 1.1, .152 - .25 * np.clip(z - 1.22, 0, 1), np.where(z > 1.0, .165, .195))); short = (z <= .935) & (z > .70) & (x < .195)
    n = np.zeros_like(bv); cr = np.cross(bv[bf[:, 2]] - bv[bf[:, 0]], bv[bf[:, 3]] - bv[bf[:, 1]])
    for j in range(4): np.add.at(n, bf[:, j], cr)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]; g = mesh("layer", bv + n * .0022, bf[top | short], None, [cl]) if "cloth" not in opt else None
if "cloth" in opt:
    Q = np.load(W + name + "_cloth.npz"); me = bpy.data.meshes.new("cloth"); me.from_pydata(Q["v"].tolist(), [], Q["f"].tolist()); l = me.uv_layers.new(name="u"); l.data.foreach_set("uv", Q["uv"][Q["f"]].astype("f").ravel()); me.polygons.foreach_set("use_smooth", np.full(len(Q["f"]), True)); me.normals_split_custom_set_from_vertices(Q["n"].tolist()); a = me.color_attributes.new("k", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.stack([Q["kind"] == 4, Q["inside"], Q["kind"] == 2, Q["kind"] * 0 + 1], 1).astype("f").ravel())
    m, t, p = nodes("cloth"); L = t.links; ic, im = img(t, W + name + "_cloth_c.png"), img(t, W + name + "_cloth_n.png", True); sp = t.nodes.new("ShaderNodeSeparateColor"); L.new(im.outputs[0], sp.inputs[0]); cc = t.nodes.new("ShaderNodeCombineColor"); L.new(sp.outputs[0], cc.inputs[0]); L.new(sp.outputs[1], cc.inputs[1]); z = t.nodes.new("ShaderNodeVectorMath"); z.operation = "MULTIPLY_ADD"; L.new(im.outputs[0], z.inputs[0]); z.inputs[1].default_value = (2, 2, 0); z.inputs[2].default_value = (-1, -1, 0); dt = t.nodes.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"; L.new(z.outputs[0], dt.inputs[0]); L.new(z.outputs[0], dt.inputs[1])
    e = t.nodes.new("ShaderNodeMath"); e.operation = "SUBTRACT"; e.inputs[0].default_value = 1; L.new(dt.outputs["Value"], e.inputs[1]); r = t.nodes.new("ShaderNodeMath"); r.operation = "SQRT"; r.use_clamp = True; L.new(e.outputs[0], r.inputs[0]); h = t.nodes.new("ShaderNodeMath"); h.operation = "MULTIPLY_ADD"; h.inputs[1].default_value = h.inputs[2].default_value = .5; L.new(r.outputs[0], h.inputs[0]); L.new(h.outputs[0], cc.inputs[2]); k = t.nodes.new("ShaderNodeNormalMap"); k.uv_map = "u"; L.new(cc.outputs[0], k.inputs["Color"]); L.new(k.outputs[0], p.inputs["Normal"])
    L.new(ic.outputs[0], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .82; p.inputs["Sheen Weight"].default_value = .25; p.inputs["Sheen Roughness"].default_value = .5; me.materials.append(m); sc.collection.objects.link(bpy.data.objects.new("cloth", me))
if "hair" in opt: exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "look_hair.py")).read())
w = bpy.data.worlds.new("w"); w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.72, .84, 1, 1); bg.inputs[1].default_value = .55; sc.world = w


def area(loc, size, e, to, col=(1, 1, 1)):
    l = bpy.data.lights.new("a", "AREA"); l.size = size; l.energy = e; l.color = col; q = bpy.data.objects.new("a", l); sc.collection.objects.link(q); q.location = loc; q.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


area((-2.2, -2.6, 2.9), .7, 95, (0, 0, 1.4), (1, .95, .88)); area((2.6, -1.4, 1.7), 2, 22, (0, 0, 1.4)); area((1.2, 2.6, 2.6), 1, 60, (0, 0, 1.4))
g = mesh("floor", np.array([[-9, -9, -.022], [9, -9, -.022], [9, 9, -.022], [-9, 9, -.022]]), [(0, 1, 2, 3)]); m, t, p = nodes("floor"); p.inputs["Base Color"].default_value = (.3, .3, .3, 1); g.data.materials.append(m)
c = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", c); sc.collection.objects.link(cam); sc.camera = cam; c.clip_start = .02
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = .3
for s in shots.split(";"):
    n, q = s.split(":"); yaw, pitch, z, dist, lens, wd, hg = map(float, q.split(",")); a, b = math.radians(yaw), math.radians(pitch); mid = Vector((0, -.05, z))
    cam.location = mid + Vector((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b))) * dist; cam.rotation_euler = (math.pi / 2 - b, 0, a); c.lens = lens
    if dist < 1.5: c.dof.use_dof = False
    sc.render.resolution_x, sc.render.resolution_y = int(wd), int(hg); sc.render.filepath = out + n + ".png"; bpy.ops.render.render(write_still=True)

"""Pictures of the finished items, made from the exported files with the shading the game uses (see `material`).

  tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- sheet  out.png [kind ...]          all looks at true scale on concrete
  tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- wallsheet out.png [kind ...]      what is fixed to walls, on a wall
  tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- close  out.png kind[:look[:az]] ...  each one from about 1 m away
  tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- pairs  out_%d.png kind[:look] ...  fine form and, right of it, the coarse one (--lod 2: the far one), 48 a page
  tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- looks  out.png kind ...            every look of a few kinds, large
Options: --cpu   --lod 1   --spp 96   --size 2400x1350   --hdri <name>   --wall (a stucco wall behind)   --low (evening sun from the front left)
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCRATCH = Path.home() / "scratch-ref/sf-drive"
sys.path[:0] = [str(REPO / "pipeline")]
sys.path.append(str(SCRATCH / "tools/bpy-site"))
import sfm  # noqa: E402

A = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
SURF = json.loads((A / "surf/layers.json").read_text())
CAT = json.loads((A / "catalogue.json").read_text())
ARG = sys.argv[sys.argv.index("--") + 1:]
OPT = {}
for o in ("lod", "spp", "size", "hdri", "exposure", "fov", "sun", "dist", "eye"):
    if f"--{o}" in ARG:
        i = ARG.index(f"--{o}")
        OPT[o] = ARG.pop(i + 1)
        ARG.pop(i)
CPU = "--cpu" in ARG and (ARG.remove("--cpu") or True)  # no GPU touched: start it with CUDA_VISIBLE_DEVICES= and taskset
LOW = "--low" in ARG and (ARG.remove("--low") or True)
WALL = "--wall" in ARG and (ARG.remove("--wall") or True)


def material(layer):
    """THE shading of items. layer = the byte in isurf.r. The game has to do the same:

      s    = isurf.a * 255;  dirt = max(0, s - 128) / 127;  wear = max(0, 128 - s) / 128
      uv'  = uv / metres[layer]                 (label sheets, leaf, blade, rug: uv as it is)
      c, d, h = _c(uv').rgb (sRGB -> linear), _d(uv').rgb, _h(uv').r
      g    = _h of the grime layer at uv / 0.65
      col  = c / 0.3 * tint     (labels: c * tint)          tint = sRGB -> linear in the vertex shader
      rough = isurf.b + (d.b - 0.5)     (labels: isurf.b)   metal = isurf.g
      W    = smoothstep(0, 0.15, wear * 1.15 - (0.45 * (1 - h) + 0.55 * (1 - g)))      -> col, metal, rough = mix(.., under, W)
      D    = smoothstep(0, 0.60, dirt * 1.60 - (0.40 * h + 0.60 * g)) * 0.85            -> col = mix(col, dirtColour * (0.6 + 0.8 * g), D)
      rough = mix(rough, 0.95, D);  metal *= 1 - D        ambient light *= tint.a
      labels: h = 0.5, under = (.6, .57, .52), 0, .95, alpha test at 0.5
    """
    name = f"item_{layer}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, K = nt.nodes, nt.links.new
    b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    lab = layer >= 251
    L = SURF["layers"][layer] if not lab else {"metres": 1, "under": [.6, .57, .52], "underMetal": 0, "underRough": .95, "dirt": [.09, .078, .062], "trans": 0, "name": "label"}

    def node(t, **kw):
        n = N.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def math_(op, a, c=0.0, e=None):
        n = node("ShaderNodeMath", operation=op)
        for i, v in enumerate((a, c) if e is None else (a, c, e)):
            K(v, n.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(n.inputs[i], "default_value", v)
        return n.outputs[0]

    def smooth(v, lo, hi):
        n = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        K(v, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    def mix(f, a, c, blend="MIX"):
        n = node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, f), (6, a), (7, c)):
            if isinstance(v, bpy.types.NodeSocket):
                K(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v if i == 0 else (*v, 1)
        return n.outputs[2]

    def tex(f, uv, cs):
        t = node("ShaderNodeTexImage", interpolation="Cubic")
        t.image = bpy.data.images.load(str(f), check_existing=True)
        t.image.colorspace_settings.name = cs
        K(uv, t.inputs[0])
        return t
    uv = node("ShaderNodeUVMap", uv_map="uv").outputs[0]

    def scaled(k):
        n = node("ShaderNodeVectorMath", operation="SCALE")
        K(uv, n.inputs[0])
        n.inputs[3].default_value = k
        return n.outputs[0]
    tint = node("ShaderNodeAttribute", attribute_name="tint").outputs[0]
    s = node("ShaderNodeSeparateColor")
    K(node("ShaderNodeAttribute", attribute_name="surf").outputs[0], s.inputs[0])
    metal, rough, sd = s.outputs[0], s.outputs[1], s.outputs[2]
    g = tex(A / "surf/0_h.webp", scaled(1 / .65), "Non-Color").outputs[0]
    if lab:
        t = tex(A / ("labels.webp" if layer == 255 else f"labels_{255 - layer}.webp"), uv, "sRGB")
        t.interpolation = "Linear"
        col, h = mix(1.0, t.outputs[0], tint, "MULTIPLY"), .5
        al = math_("GREATER_THAN", t.outputs[1], .5)
        K(al, b.inputs["Alpha"])
        nrm = None
    else:
        q = scaled(1 / L["metres"])
        k = node("ShaderNodeVectorMath", operation="SCALE")
        K(tex(A / f"surf/{layer}_c.webp", q, "sRGB").outputs[0], k.inputs[0])
        k.inputs[3].default_value = 1 / SURF["mean"]
        n = node("ShaderNodeVectorMath", operation="MULTIPLY")
        K(k.outputs[0], n.inputs[0]), K(tint, n.inputs[1])
        col = n.outputs[0]
        h = tex(A / f"surf/{layer}_h.webp", q, "Non-Color").outputs[0]
        d = node("ShaderNodeSeparateColor")
        K(tex(A / f"surf/{layer}_d.webp", q, "Non-Color").outputs[0], d.inputs[0])
        rough = math_("ADD", rough, math_("SUBTRACT", d.outputs[2], .5))
        x, y = math_("MULTIPLY_ADD", d.outputs[0], 2, -1), math_("MULTIPLY_ADD", d.outputs[1], 2, -1)
        z = math_("SQRT", math_("MAXIMUM", math_("SUBTRACT", 1, math_("ADD", math_("MULTIPLY", x, x), math_("MULTIPLY", y, y))), .01))
        c = node("ShaderNodeCombineColor")
        K(d.outputs[0], c.inputs[0]), K(d.outputs[1], c.inputs[1]), K(math_("MULTIPLY_ADD", z, .5, .5), c.inputs[2])
        nm = node("ShaderNodeNormalMap", uv_map="uv")
        K(c.outputs[0], nm.inputs[1])
        nrm = nm.outputs[0]
    v = math_("MULTIPLY", sd, 255)
    dirt, wear = math_("MAXIMUM", math_("DIVIDE", math_("SUBTRACT", v, 128), 127), 0), math_("MAXIMUM", math_("DIVIDE", math_("SUBTRACT", 128, v), 128), 0)
    wb = math_("ADD", math_("MULTIPLY", math_("SUBTRACT", 1, h), .45), math_("MULTIPLY", math_("SUBTRACT", 1, g), .55))
    W = smooth(math_("SUBTRACT", math_("MULTIPLY", wear, 1.15), wb), 0, .15)
    db = math_("ADD", math_("MULTIPLY", h, .4), math_("MULTIPLY", g, .6))
    D = math_("MULTIPLY", smooth(math_("SUBTRACT", math_("MULTIPLY", dirt, 1.6), db), 0, .6), .85)
    col = mix(W, col, L["under"])
    lerp = lambda f, a, c: math_("ADD", math_("MULTIPLY", a, math_("SUBTRACT", 1, f)), math_("MULTIPLY", c, f))
    rough, metal = lerp(W, rough, L["underRough"]), lerp(W, metal, L["underMetal"])
    dk = node("ShaderNodeVectorMath", operation="SCALE")
    dk.inputs[0].default_value = L["dirt"]
    K(math_("MULTIPLY_ADD", g, .8, .6), dk.inputs[3])
    col = mix(D, col, dk.outputs[0])
    rough, metal = lerp(D, rough, .95), math_("MULTIPLY", metal, math_("SUBTRACT", 1, D))
    K(col, b.inputs["Base Color"])
    K(math_("MINIMUM", math_("MAXIMUM", rough, .04), 1), b.inputs["Roughness"])
    K(metal, b.inputs["Metallic"])
    if nrm:
        K(nrm, b.inputs["Normal"])
    if L["trans"]:
        out = next(n for n in N if n.type == "OUTPUT_MATERIAL")
        tr, mx = node("ShaderNodeBsdfTranslucent"), node("ShaderNodeMixShader")
        K(col, tr.inputs[0])
        mx.inputs[0].default_value = L["trans"]
        K(b.outputs[0], mx.inputs[1]), K(tr.outputs[0], mx.inputs[2]), K(mx.outputs[0], out.inputs[0])
    return m


LIB = {}


def item(kind, look, lod=0):
    """-> a mesh (cached) with everything of one look, in Blender's frame"""
    key = f"{kind}.v{look}.l{lod}"
    if key in bpy.data.meshes:
        return bpy.data.meshes[key]
    p = CAT[kind]["pack"]
    if p not in LIB:
        LIB[p] = {}
        for m in sfm.read(A / f"lib/{p}.sfm"):
            LIB[p].setdefault(m["name"], []).append(m)
    P, I, U, T, S, NN, o = [], [], [], [], [], [], 0
    for m in LIB[p][key]:
        # a sheet that is drawn from both sides: two faces in the same place shade each other black here (the game leaves out the one that looks away)
        P.append(m["position"] + (m["normal"][:, :3] / 127 * .0005 if m["material"] == "item_cut" else 0)), U.append(m["uv"]), T.append(m["itint"]), S.append(m["isurf"]), NN.append(m["normal"][:, :3]), I.append(m["index"] + o)
        o += len(m["position"])
    P, I, U, T, S, NN = map(np.concatenate, (P, I, U, T, S, NN))
    me = bpy.data.meshes.new(key)
    me.from_pydata(np.column_stack([-P[:, 0], -P[:, 2], P[:, 1]]).tolist(), [], I.tolist())
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    me.uv_layers.new(name="uv").data.foreach_set("uv", U[li].astype(np.float32).ravel())
    t = T.astype(np.float32) / 255
    t[:, :3] = np.where(t[:, :3] <= .04045, t[:, :3] / 12.92, ((t[:, :3] + .055) / 1.055) ** 2.4)
    me.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", t.ravel())
    q = np.ones((len(S), 4), np.float32)
    q[:, :3] = S[:, 1:4] / 255
    me.attributes.new("surf", "FLOAT_COLOR", "POINT").data.foreach_set("color", q.ravel())
    lay = S[I[:, 0], 0]
    ids = sorted(set(lay.tolist()))
    for l in ids:
        me.materials.append(material(l))
    me.polygons.foreach_set("material_index", np.searchsorted(ids, lay).astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(I), bool))
    n = NN.astype(np.float32) / 127
    me.normals_split_custom_set_from_vertices(np.column_stack([-n[:, 0], -n[:, 2], n[:, 1]]).tolist())
    me.update()
    return me


def put(kind, look, x, y, rz=0.0, lod=0):
    o = bpy.data.objects.new(f"{kind}.{look}", item(kind, look, lod))
    o.location, o.rotation_euler = (x, y, 0), (0, 0, math.radians(rz))
    bpy.context.scene.collection.objects.link(o)
    return o


def scene(spp, size):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    if CPU:
        s.cycles.device, s.cycles.denoiser = "CPU", "OPENIMAGEDENOISE"
    else:
        p = bpy.context.preferences.addons["cycles"].preferences
        p.compute_device_type = "OPTIX"
        p.get_devices()
        for d in p.devices:
            d.use = d.type == "OPTIX"
        s.cycles.device, s.cycles.denoiser = "GPU", "OPTIX"
    s.cycles.samples, s.cycles.use_denoising = spp, True
    s.cycles.use_adaptive_sampling = True
    s.render.resolution_x, s.render.resolution_y = size
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = float(OPT.get("exposure", -.1))
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    nt = w.node_tree
    e = nt.nodes.new("ShaderNodeTexEnvironment")
    e.image = bpy.data.images.load(str(SCRATCH / f"raw/props/hdri/{OPT.get('hdri', 'kloofendal_48d_partly_cloudy_puresky')}_2k.hdr"))
    mp, co = nt.nodes.new("ShaderNodeMapping"), nt.nodes.new("ShaderNodeTexCoord")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(float(OPT.get("sun", 20))))
    nt.links.new(co.outputs["Generated"], mp.inputs[0]), nt.links.new(mp.outputs[0], e.inputs[0])
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    nt.links.new(e.outputs[0], bg.inputs[0])
    if LOW:  # the picture's own sun stands at 48 degrees: dim it and hang a warm one low
        bg.inputs[1].default_value = .32
        l = bpy.data.lights.new("sun", "SUN")
        l.energy, l.angle, l.color = 3.2, math.radians(.6), (1.0, .74, .48)
        o = bpy.data.objects.new("sun", l)
        o.rotation_euler = (math.radians(76), 0, math.radians(-48))
        s.collection.objects.link(o)
    return s


def flat_mat(name, metres, tint=(1, 1, 1), folder="ph", rough=.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    co, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / metres,) * 3
    nt.links.new(co.outputs["Object"], mp.inputs[0])

    def t(k, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.projection, n.projection_blend = "BOX", .2
        n.image = bpy.data.images.load(str(sorted((SCRATCH / f"raw/{folder}/{name}").glob(f"{name}_{k}_*k.*"))[-1]))
        n.image.colorspace_settings.name = cs
        nt.links.new(mp.outputs[0], n.inputs[0])
        return n
    x = nt.nodes.new("ShaderNodeMix")
    x.data_type, x.blend_type = "RGBA", "MULTIPLY"
    x.inputs[0].default_value = 1
    x.inputs[7].default_value = (*tint, 1)
    nt.links.new(t("diff", "sRGB").outputs[0], x.inputs[6]), nt.links.new(x.outputs[2], b.inputs["Base Color"])
    n = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(t("nor_gl", "Non-Color").outputs[0], n.inputs[1]), nt.links.new(n.outputs[0], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = rough
    return m


def ground(w=60, slab=1.5):
    """concrete slabs with open joints"""
    m = flat_mat(OPT.get("ground", "granular_concrete"), float(OPT.get("metres", 2.2)), (1, 1, 1))
    n = int(w / slab)
    V, F = [], []
    for i in range(n):
        for j in range(n):
            x, y, g, k = (i - n / 2) * slab, (j - n / 2) * slab, .003, len(V)
            V += [(x + g, y + g, 0), (x + slab - g, y + g, 0), (x + slab - g, y + slab - g, 0), (x + g, y + slab - g, 0)]
            F.append((k, k + 1, k + 2, k + 3))
    k = len(V)
    V += [(-w, -w, -.006), (w, -w, -.006), (w, w, -.006), (-w, w, -.006)]
    F.append((k, k + 1, k + 2, k + 3))
    me = bpy.data.meshes.new("ground")
    me.from_pydata(V, [], F)
    me.materials.append(m)
    o = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def wall(y):
    m = flat_mat("plastered_wall_04", 3.2, (1.0, .93, .8))
    me = bpy.data.meshes.new("wall")
    me.from_pydata([(-30, y, 0), (30, y, 0), (30, y, 12), (-30, y, 12)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    o = bpy.data.objects.new("wall", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def terrace(h):
    """a retaining wall h high with its garden behind it, for what hangs over the edge"""
    me = bpy.data.meshes.new("wall")
    x = 30
    me.from_pydata([(-x, 0, 0), (x, 0, 0), (x, 0, h), (-x, 0, h), (x, .26, h), (-x, .26, h), (x, .26, h - .09), (-x, .26, h - .09), (x, 30, h - .09), (-x, 30, h - .09)], [], [(0, 1, 2, 3), (3, 2, 4, 5), (5, 4, 6, 7), (7, 6, 8, 9)])
    me.materials.append(flat_mat("granular_concrete", 2.2, (.9, .88, .84)))
    o = bpy.data.objects.new("wall", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def camera(pos, target, fov):
    s = bpy.context.scene
    c = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if c.name not in s.collection.objects:
        s.collection.objects.link(c)
    s.camera = c
    c.location = pos
    c.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    c.data.lens_unit, c.data.angle, c.data.clip_start = "FOV", math.radians(fov), .01
    return c


def render(path):
    s = bpy.context.scene
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def caption(path, words):
    from PIL import Image, ImageDraw
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    for (x, y), t in words:
        w = d.textlength(t)
        d.rectangle((x - w / 2 - 2, y, x + w / 2 + 2, y + 11), fill=(20, 20, 20))
        d.text((x - w / 2, y), t, fill=(255, 230, 90))
    im.save(path)


def project(p):
    from bpy_extras.object_utils import world_to_camera_view as f
    s = bpy.context.scene
    v = f(s, s.camera, Vector(p))
    return v.x * s.render.resolution_x, (1 - v.y) * s.render.resolution_y


def bounds(o):
    P = np.array([v for v in o.bound_box])
    M = np.array(o.matrix_world)
    P = P @ M[:3, :3].T + M[:3, 3]
    return P.min(0), P.max(0)


def fit(objs, pos, target, size, pad=1.03, low=.0):
    """aim, then cut the picture to what is there -> the picture keeps its width, its height follows"""
    s = bpy.context.scene
    c = camera(pos, target, 40)
    c.data.sensor_fit = "HORIZONTAL"
    s.render.resolution_x, s.render.resolution_y = size
    bpy.context.view_layer.update()
    P = []
    for o in objs:
        lo, hi = bounds(o)
        P += [project((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    P = np.array(P)
    lo, hi = P.min(0), P.max(0) + [0, low * size[0]]
    m, w = (lo + hi) / 2, (hi - lo) * pad
    k = w[0] / size[0]
    c.data.angle = 2 * math.atan(math.tan(math.radians(20)) * k)
    c.data.shift_x, c.data.shift_y = (m[0] / size[0] - .5) / k, -(m[1] - size[1] / 2) / size[0] / k
    s.render.resolution_y = int(size[0] * w[1] / w[0])
    bpy.context.view_layer.update()


def sheet(kinds, lod, size, out):
    """rows from tall at the back to small in front, on concrete at true scale"""
    hgt = {k: CAT[k]["size"][1] for k in kinds}
    order = sorted(kinds, key=lambda k: -hgt[k])
    widths = {k: CAT[k]["looks"] * (max(CAT[k]["size"][0], CAT[k]["size"][2] * .5) + .16) + .3 for k in kinds}
    best = None
    for rows in range(1, 30):
        target, cur, table = sum(widths.values()) / rows, 0, [[]]
        for k in order:
            if table[-1] and cur + widths[k] / 2 > target and len(table) < rows:
                table.append([])
                cur = 0
            table[-1].append(k)
            cur += widths[k]
        wide = max(sum(widths[k] for k in r) for r in table)
        deep = sum(max(CAT[k]["size"][2] for k in r) + max(.3, hgt[r[0]] * .95) for r in table)
        q = abs(math.log(wide / (deep * .62) / (size[0] / size[1])))
        if best is None or q < best[0]:
            best = q, table, wide
    _, table, wide = best
    y, words, objs = 0.0, [], []
    for r in table:
        dp = max(CAT[k]["size"][2] for k in r)
        y -= dp / 2 + max(.3, hgt[r[0]] * .95)  # the row in front does not hide the one behind
        stretch, x = wide / sum(widths[k] for k in r), -wide / 2
        for k in r:
            w, n = widths[k] * stretch, CAT[k]["looks"]
            for i in range(n):
                objs.append(put(k, i, x + (w - .3) / n * (i + .5), y, 0, lod))
            words.append(((x + w / 2 - .15, y - CAT[k]["size"][2] / 2 - .04, 0), k))
            x += w
        y -= dp / 2
    el, d = math.radians(38), wide * 1.6
    fit(objs, (0, y / 2 - d * math.cos(el), d * math.sin(el)), (0, y / 2, .1), size, low=.008)
    render(out)
    caption(out, [(project(p), t) for p, t in words])


def wallsheet(kinds, lod, size, out):
    """everything that is fixed to walls, on one tall stucco wall"""
    todo = []
    for k in kinds:
        g = []
        for i in range(CAT[k]["looks"]):
            v = np.empty(len(item(k, i, lod).vertices) * 3, np.float32)
            item(k, i, lod).vertices.foreach_get("co", v)
            v = v.reshape(-1, 3)
            g.append((i, v.min(0), v.max(0)))
        todo.append((k, g, max(b[2] - a[2] for _, a, b in g), sum(b[0] - a[0] + .12 for _, a, b in g) + .2))
    todo.sort(key=lambda t: -t[2])
    area = sum(t[3] * (t[2] + .3) for t in todo)
    wide = math.sqrt(area * 1.25 * size[0] / size[1])
    rows, cur = [[]], 0
    for t in todo:
        if cur + t[3] * .6 > wide:
            rows.append([])
            cur = 0
        rows[-1].append(t)
        cur += t[3]
    z, words, objs = .2, [], []
    for r in rows[::-1]:
        h, w = max(t[2] for t in r), sum(t[3] for t in r)
        x, gap = -wide / 2, max(0, (wide - w) / len(r))
        for k, g, hh, ww in r:
            x0 = x
            for i, lo, hi in g:
                o = put(k, i, x - lo[0], 0, 0, lod)
                o.location.z = z + (h - (hi[2] - lo[2])) / 2 - lo[2]
                objs.append(o)
                x += hi[0] - lo[0] + .12
            words.append((((x0 + x) / 2 - .06, 0, z - .03), k))
            x += .2 + gap
        z += h + .3
    m = flat_mat("plastered_wall_04", 3.2, (1.0, .95, .86))
    me = bpy.data.meshes.new("w")
    me.from_pydata([(-40, 0, -3), (40, 0, -3), (40, 0, 40), (-40, 0, 40)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("w", me))
    bpy.context.view_layer.update()
    d = wide * 1.5
    fit(objs, (-d * .16, -d, z * .62), (0, 0, z / 2), size, low=.008)
    render(out)
    caption(out, [(project(p), t) for p, t in words])


def pairs(names, form, out, spp, across=8, down=6, px=2560):
    """all kinds in little time: they stand on the steps of a wide stair, each as large as its step (small things smaller, or one would judge them by what nobody can see)"""
    e, W, H, D = math.radians(15), 2.36, 1.3, 1.5
    row = H * math.cos(e) + D * math.sin(e)
    for page in range(0, len(names), across * down):
        part = names[page:page + across * down]
        size = (px, int(px * (down * row + .1) / (across * W)))
        s = scene(spp, size)
        m = bpy.data.materials.new("step")
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.30, .29, .27, 1), .9
        V, F, words, x1 = [], [], [], across * W
        for r in range(down + 1):
            y, z, k = r * D, r * H, len(V)
            V += [(-9, y - D / 2, z), (x1 + 9, y - D / 2, z), (x1 + 9, y + D / 2, z), (-9, y + D / 2, z), (-9, y + D / 2, z + H), (x1 + 9, y + D / 2, z + H)]
            F += [(k, k + 1, k + 2, k + 3), (k + 3, k + 2, k + 5, k + 4)]
        me = bpy.data.meshes.new("steps")
        me.from_pydata(V, [], F)
        me.materials.append(m)
        s.collection.objects.link(bpy.data.objects.new("steps", me))
        for i, a in enumerate(part):
            k, *l = a.split(":")
            n, r, c = int(l[0]) if l else 0, down - 1 - i // across, i % across
            q = None
            for j, f in enumerate((0, form)):
                o = put(k, n, 0, 0, 0 if "mount" in CAT[k] else -25, f)
                bpy.context.view_layer.update()
                lo, hi = bounds(o)
                if q is None:
                    d = max(hi[0] - lo[0], (hi[2] - lo[2]) * math.cos(e) + (hi[1] - lo[1]) * math.sin(e), .02)
                    q = min(1.08, max(.45, d * 1.4)) / d, [(u + v) / 2 for u, v in zip(lo, hi)], lo[2]
                g, mid, low = q
                o.scale = (g, g, g)
                o.location = ((c + .27 + .5 * j) * W - mid[0] * g, r * D - mid[1] * g, r * H - low * g + .002)
            words.append((f"{k}.{n}  {len(item(k, n, 0).polygons)}/{len(item(k, n, form).polygons)}", ((c + .52) * W, r * D - D / 2, r * H)))
        cam = camera((x1 / 2, -40 * math.cos(e), 40 * math.sin(e)), (x1 / 2, 0, 0), 40)
        cam.data.type, cam.data.ortho_scale = "ORTHO", x1
        cam.location.z += (down * row / 2 - D / 2 * math.sin(e)) / math.cos(e)
        bpy.context.view_layer.update()
        p = Path(str(out).replace("%d", str(page // (across * down))))
        render(p)
        caption(p, [((project(v)[0], project(v)[1] - 13), t) for t, v in words])
        LIB.clear()
        print("WROTE", p, flush=True)


def main():
    mode, out, names = ARG[0], Path(ARG[1]), ARG[2:]
    lod, spp = int(OPT.get("lod", 0)), int(OPT.get("spp", 96))
    size = tuple(int(v) for v in OPT.get("size", "2560x1440" if mode == "sheet" else "900x900").split("x"))
    if mode == "pairs":
        return pairs(names, lod or 1, out, spp)
    scene(spp, size)
    ground()
    out.parent.mkdir(parents=True, exist_ok=True)
    if mode == "sheet":
        kinds = names or [k for k in CAT if "mount" not in CAT[k]]
        sheet(kinds, lod, size, out)
    elif mode == "wallsheet":
        wallsheet(names or [k for k in CAT if "mount" in CAT[k]], lod, size, out)
    else:
        jobs = []
        for a in names:
            k, *r = a.split(":")
            if mode == "looks":
                jobs += [(k, n, float(r[0]) if r else 25.0, lod) for n in range(CAT[k]["looks"])]
            else:
                jobs.append((k, int(r[0]) if r else 0, float(r[1]) if len(r) > 1 else 25.0, int(r[2]) if len(r) > 2 else lod))
        tmp = []
        for i, (k, n, az, form) in enumerate(jobs):
            o = put(k, n, 0, 0, 0, form)
            sz = Vector(o.dimensions) if o.dimensions.length else Vector((1, 1, 1))
            bpy.context.view_layer.update()
            sz = Vector(o.dimensions)
            hung, over = "mount" in CAT[k], k.startswith("hanging_") and "mount" in CAT[k]
            if over:
                o.location.z = .25 - bounds(o)[0][2]
                bpy.context.view_layer.update()
            elif hung:
                o.location.z = sum(CAT[k]["mount"]) / 2
                bpy.context.view_layer.update()
            elif bounds(o)[1][2] < .1 and bounds(o)[0][2] < -.2:      # it hangs, its origin is what it hangs from
                hung = True
                o.location.z = 4.0
                bpy.context.view_layer.update()
            w = terrace(o.location.z) if over else wall(.0 if hung else CAT[k]["size"][2] / 2 + .005) if WALL or CAT[k]["back"] else None
            r = sz.length / 2
            fov = float(OPT.get("fov", 42))
            dist = max(1.0 if mode == "close" else .5, r / math.sin(math.radians(fov / 2)) * .92)
            f = fov if dist > 1.001 else 2 * math.degrees(math.asin(min(.35, r * 1.12)))
            el = 26 if sz.z < 1 else 14
            a, e = math.radians(az), math.radians(el)
            t = Vector((0, 0, sz.z * .48))
            if hung:
                lo, hi = bounds(o)
                t, e = Vector((lo + hi) / 2), math.radians(14 if over else 4 if CAT[k].get("mount", [3])[0] < 2.5 else -16)
            if "dist" in OPT and not hung:                                                    # --dist 2 --eye 1.6: as one stands before it
                dist, f = float(OPT["dist"]), fov
                camera(Vector((math.sin(a) * dist, -math.cos(a) * dist, float(OPT.get("eye", 1.6)))), t, f)
            else:
                camera(t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist, t, f)
            p = out.with_name(f".{out.stem}_{i}.png")
            render(p)
            tris = len(o.data.polygons)
            caption(p, [((size[0] / 2, 4), f"{k}.v{n}.l{form}  {tris} tris  {dist:.2f} m")])
            tmp.append(p)
            bpy.data.objects.remove(o)
            if w:
                bpy.data.objects.remove(w)
        from PIL import Image
        cols = int(math.ceil(math.sqrt(len(tmp) * 1.4))) if mode == "close" else max(CAT[a.split(":")[0]]["looks"] for a in names)
        W, H = size
        im = Image.new("RGB", (W * min(cols, len(tmp)), H * math.ceil(len(tmp) / cols)))
        for i, p in enumerate(tmp):
            im.paste(Image.open(p), (i % cols * W, i // cols * H))
            os.remove(p)
        im.save(out)
    print("WROTE", out)


main()

"""Trees far away: the pictures for the impostors (material impostor_<kind>, drawn by src/props-dev/farTrees.ts) and the strips of bark in the leaf atlas
that let LOD1 be one draw.

Atlas: one row per look, one column per view; view k stands at the azimuth k * 45 degrees, at the game's local (-sin a, 0, cos a), k = 0 = the front.
  colour  albedo, alpha = coverage
  normal  r, g = normal in the plane of the picture (right, up), b = openness to the sky, a = depth: 0 .. 1 = -half .. half towards the camera
manifest.kinds[look].far = [row, half, hw, z0, z1, cx, cy, cz, rxy, rz]: half the width of a cell and of the tree in it, foot and top, centre and half axes
of the crown, all in metres in the game's axes at the look's own height.
"""
import math

import bpy
import numpy as np

import kit
import trees_kit as K
import trees_leaves as L

VIEWS, CELL, SS = 8, 96, 4
unit = K.unit


def bark_strip(files, box, bark, wide, high, run=None):
    """paint grown bark into the right half of the atlas cell for young bark. Returns the uv boxes (young, grown): 40 px per metre, so 45 m of
    distance is about one texel per pixel at 1440p"""
    import PIL.Image as PI
    x0, y0, cw, ch = box
    h = cw // 2
    out = {}
    for m, k in (("c", "RGBA"), ("n", "RGB"), ("orm", "RGB")):
        im = np.asarray(PI.open(files[m]).convert(k)).copy()
        f = im.shape[0] / 2048
        src = PI.open(bark[m]).convert("RGB")
        # half of the way round (the mesh mirrors it) x the length of the strip
        s = np.asarray(src.resize((max(2, int(wide * 40)), max(2, int(high * 40))), PI.LANCZOS))
        if run:                                                       # the foot once, then the part that goes on for ever (trees_grow.fold)
            a, b = int(run["stock"] * 40), int((run["stock"] + run["loop"]) * 40)
            s = s[::-1]
            s = np.concatenate([s[:a]] + [s[a:b]] * (ch // (b - a) + 1))[:ch][::-1]
        s = np.tile(s, (math.ceil(ch / s.shape[0]) + 1, math.ceil(h / s.shape[1]) + 1, 1))[:ch, :h]
        a, b, c, d = (int(round(v * f)) for v in (y0, y0 + ch, x0 + h, x0 + cw))
        s = np.asarray(PI.fromarray(s).resize((d - c, b - a), PI.LANCZOS))
        if m == "n":
            s = np.array([128, 128, 255], np.uint8) * .5 + s * .5
        im[a:b, c:d, :3] = s
        if k == "RGBA":
            im[a:b, c:d, 3] = 255
        PI.fromarray(im).save(files[m])
    uv = lambda xa, xb: [(xa + 4) / 2048, 1 - (y0 + ch - 4) / 2048, (xb - 4) / 2048, 1 - (y0 + 4) / 2048]
    return uv(x0, x0 + h), uv(x0 + h, x0 + cw)


def crown(prims, leaves):
    """centre and half axes of the leaves, in Blender's axes"""
    p = prims[leaves]["pos"]
    c = np.median(p, 0)
    c[2] = (np.percentile(p[:, 2], 2) + np.percentile(p[:, 2], 98)) / 2
    r = np.percentile(np.hypot(*(p[:, :2] - c[:2]).T), 92)
    return c, r, (np.percentile(p[:, 2], 98) - np.percentile(p[:, 2], 2)) / 2


def passes(mats):
    """two more ways to render a material: `ep` = position in the tree, `eo` = openness"""
    for m in mats:
        nt = m.node_tree
        if "ep" in m:
            continue
        leaf = nt.nodes[m["em"]]
        cut = leaf.type == "MIX_SHADER"
        tc = nt.nodes.new("ShaderNodeAttribute")
        tc.attribute_name = "at"
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "tree"
        for w, s in (("ep", tc.outputs["Vector"]), ("eo", at.outputs["Alpha"])):
            e = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(s, e.inputs[0])
            if cut:
                mx = nt.nodes.new("ShaderNodeMixShader")
                for i in (0, 1):
                    nt.links.new(leaf.inputs[i].links[0].from_socket, mx.inputs[i])
                nt.links.new(e.outputs[0], mx.inputs[2])
                e = mx
            m[w] = e.name
        # plain albedo, without the shade of the crown: that is a channel of its own here
        em = nt.nodes.new("ShaderNodeEmission")
        tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image.colorspace_settings.name == "sRGB")
        nt.links.new(tex.outputs[0], em.inputs[0])
        e = em
        if cut:
            e = nt.nodes.new("ShaderNodeMixShader")
            for i in (0, 1):
                nt.links.new(leaf.inputs[i].links[0].from_socket, e.inputs[i])
            nt.links.new(em.outputs[0], e.inputs[2])
        m["ec"] = e.name


def impostors(kind, obs, mats):
    """obs: [(LOD0 object, prims, slot of the leaves)] -> per look the numbers for the manifest; writes the two pictures"""
    passes(mats.values())
    info = []
    for ob, prims, _ in obs:
        co = np.concatenate([m["pos"] for m in prims.values()])
        info.append((float(np.hypot(co[:, 0], co[:, 1]).max()) * 1.01, float(max(co[:, 2].min(), -.25)), float(co[:, 2].max()) + .03))
        a = ob.data.attributes.get("at") or ob.data.attributes.new("at", "FLOAT_VECTOR", "POINT")
        v = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", v)
        a.data.foreach_set("vector", v / 80 + .5)                      # light can't be negative
    asp = min(2.0, max((b - a) / (2 * r) for r, a, b in info))
    ch = int(math.ceil(CELL * asp / 8) * 8)
    W, H = CELL * VIEWS, ch * len(obs)
    rgb, al, nr = np.zeros((H, W, 3)), np.zeros((H, W)), np.zeros((H, W, 4))
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            o.hide_render = True
    far = []
    for row, (ob, prims, leaves) in enumerate(obs):
        r, z0, z1 = info[row]
        half = max(r, (z1 - z0) / 2 * CELL / ch)
        # eight copies in a line, turned so that each one shows its view to the one camera
        cp = []
        for k in range(VIEWS):
            o = ob.copy()
            bpy.context.scene.collection.objects.link(o)
            o.hide_render = False
            o.location = ((k + .5 - VIEWS / 2) * 2 * half, 0, 0)
            o.rotation_euler = (0, 0, -2 * math.pi * k / VIEWS)
            cp.append(o)
        s, cam = L.raw_scene((W * SS, ch * SS), 12)
        cam.location = (0, -100, z0 + half * ch / CELL)
        cam.rotation_euler = (math.pi / 2, 0, 0)
        cam.data.ortho_scale = 2 * half * VIEWS
        s.cycles.max_bounces = 0
        im = {}
        for w in ("ec", "en", "ep", "eo"):
            L.set_pass(mats.values(), w)
            im[w] = L.down(L.render_float(L.DIR / f"_far_{kind}_{w}.exr"), SS)
        for o in cp:
            bpy.data.objects.remove(o)
        y0 = row * ch
        for k in range(VIEWS):
            sl = np.s_[:, k * CELL:(k + 1) * CELL]
            a = 2 * math.pi * k / VIEWS
            to, right = np.array([math.sin(a), -math.cos(a), 0]), np.array([math.cos(a), math.sin(a), 0])
            al_ = im["ec"][..., 3][sl].copy()
            al_[:1] = al_[:, :1] = al_[:, -1:] = 0
            n = im["en"][sl][..., :3] * 2 - 1
            nv = unit(np.stack([n @ right, n[..., 2], np.maximum(n @ to, 0) + .25], -1))
            d = (im["ep"][sl][..., :3] - .5) * 80 @ to / half
            x = np.dstack([nv[..., :2] * .5 + .5, im["eo"][sl][..., 0], np.clip(d * .5 + .5, 0, 1)])
            t = np.s_[y0:y0 + ch, k * CELL:(k + 1) * CELL]
            rgb[t] = L.dilate(im["ec"][sl][..., :3], al_, .3, 10)
            nr[t] = np.dstack([L.dilate(x[..., :3], al_, .3, 10), L.dilate(x[..., 1:], al_, .3, 10)[..., 2]])
            al[t] = al_
        _, xs = np.nonzero(al[y0:y0 + ch] > .2)
        xs = xs % CELL
        hw = min(max(CELL / 2 - xs.min(), xs.max() + 1 - CELL / 2) + 1, CELL / 2) / CELL * 2 * half
        c, rx, rz = crown(prims, leaves)
        far.append([round(float(v), 3) for v in (row, half, hw, z0, z1, -c[0], c[2], -c[1], rx, rz)])     # game: x = -x, y = z, z = -y
    s.cycles.max_bounces = 2
    al = L.balance_alpha(al, .4, 4, log=f"far {kind} {W}x{H}")
    import PIL.Image as PI
    L.save(f"impostor_{kind}", rgb, al)
    PI.fromarray((np.clip(nr, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(L.DIR / f"impostor_{kind}_normal.png")
    return far, dict(files={"c": str(L.DIR / f"impostor_{kind}_albedo.png"), "n": str(L.DIR / f"impostor_{kind}_normal.png")}, cutoff=.4, cell=[CELL, ch, W, H])

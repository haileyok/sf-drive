"""Many looks per tree kind (docs/VARIETY.md): grown by trees_grow.py from the seeds and traits in trees_looks_species.py, leaves and bark from
scans (trees_scan.py).

  blender -b -P blender/props/trees.py -- --kinds tree_pittosporum [--looks 0,2] [--sheets] [--no-impostor] [--keep-leaves] [--shots 5]

Writes <kind>.v<n>.glb (LOD0 of one look), <kind>.far.glb (LOD1 and LOD2 of all looks), tex/<slot>_{c,n,orm}.webp, and the entries, `looks` and
`materials` of the manifest. With --looks only those looks are grown and written to the scratch folder, for trying things out.
"""
import fcntl
import json
import math
import os
from pathlib import Path

import bpy
import numpy as np

import kit
import trees_grow as G
import trees_kit as K
import trees_leaves as L
import trees_scan as S
from trees_looks_species import SPECIES


def shared(kind, sp):
    """slot -> files and flags of the shared materials"""
    sheet = S.sheet(f"leaves_{kind}", sp["sheet"])
    M = {f"leaves_{kind}": dict(files=sheet["files"], cutoff=sheet["cutoff"], twoSided=True, trans=sp.get("trans", dict(k=.42, tint=(1.0, 1.0, .5)))),
         f"bark_{kind}": dict(files=S.bark(f"bark_{kind}", sp["bark"])),
         "tree_bits": dict(files=S.bits(), cutoff=.42)}
    if any(l.get("stakes") for l in sp["looks"]):
        M["tree_stake"] = dict(files=S.stake())
    return sheet, M


def cycles_mats(M):
    """what the game will do with the slots, for Cycles: `sh` shaded, `em` albedo times crown shade, `en` the vertex normals"""
    out = {}
    for n, d in M.items():
        pm = kit.PM(n)
        nt = pm.nt
        o = next(k for k in nt.nodes if k.type == "OUTPUT_MATERIAL")

        def img(m, cs):
            t = pm.node("ShaderNodeTexImage")
            t.image = bpy.data.images.load(d["files"][m], check_existing=True)
            t.image.colorspace_settings.name = cs
            t.image.alpha_mode = "CHANNEL_PACKED"
            return t
        c = img("c", "sRGB")
        at = pm.node("ShaderNodeAttribute", attribute_name="tree")
        nm = pm.node("ShaderNodeAttribute", attribute_name="nrm")
        em, en = pm.node("ShaderNodeEmission"), pm.node("ShaderNodeEmission")
        pm.link(pm.mix(1.0, c.outputs[0], pm.math("MULTIPLY_ADD", at.outputs["Alpha"], .8, .14), "MULTIPLY"), em.inputs[0])
        x = pm.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        pm.link(nm.outputs["Vector"], x.inputs[0])
        x.inputs[1].default_value = x.inputs[2].default_value = (.5, .5, .5)
        pm.link(x.outputs[0], en.inputs[0])
        nmap = pm.node("ShaderNodeNormalMap")
        pm.link(img("n", "Non-Color").outputs[0], nmap.inputs["Color"])
        b = pm.b
        pm.link(c.outputs[0], b.inputs["Base Color"])
        rg = pm.node("ShaderNodeSeparateColor")
        pm.link(img("orm", "Non-Color").outputs[0], rg.inputs[0])
        pm.link(rg.outputs[1], b.inputs["Roughness"])
        pm.link(nmap.outputs[0], b.inputs["Normal"])
        sh = b
        if "trans" in d:
            tl = pm.node("ShaderNodeBsdfTranslucent")
            pm.link(pm.mix(1.0, c.outputs[0], (1.25, 1.3, .55, 1), "MULTIPLY"), tl.inputs[0])
            sh = pm.node("ShaderNodeMixShader")
            sh.inputs[0].default_value = d["trans"]["k"]
            pm.link(b.outputs[0], sh.inputs[1])
            pm.link(tl.outputs[0], sh.inputs[2])
        for w, e in (("em", em), ("en", en), ("sh", sh)):
            if "cutoff" in d:
                tr = pm.node("ShaderNodeBsdfTransparent")
                mx = pm.node("ShaderNodeMixShader")
                pm.link(pm.math("GREATER_THAN", c.outputs[1], d["cutoff"]), mx.inputs[0])
                pm.link(tr.outputs[0], mx.inputs[1])
                pm.link(e.outputs[0], mx.inputs[2])
                e = mx
            pm.mat[w] = e.name
        pm.mat["out"] = o.name
        out[n] = pm.mat
    return out


def to_object(name, prims, mats):
    import trees as T
    ob = T.to_object(name, prims, mats)
    me = ob.data
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    vn = np.empty(len(me.vertices) * 3, np.float32)
    me.attributes["nrm"].data.foreach_get("vector", vn)
    vn = vn.reshape(-1, 3)
    # wood: the smooth normals of the fine mesh; leaves: their own faces, Cycles does the rest
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    leaf = np.array(["leaves" in m.name for m in me.materials])[mi]
    fn = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("normal", fn)
    ln = np.where(np.repeat(leaf, 3)[:, None], np.repeat(fn.reshape(-1, 3), 3, 0), vn[li])
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.normals_split_custom_set(ln.tolist())
    return ob


def bounds(prims):
    p = np.concatenate([m["pos"] for m in prims.values()])
    mn, mx = p.min(0), p.max(0)
    r = lambda *a: [round(float(x), 3) for x in a]
    return dict(size=r(mx[0] - mn[0], mx[2] - mn[2], mx[1] - mn[1]), min=r(-mx[0], mn[2], -mx[1]), max=r(-mn[0], mx[2], -mn[1]))


def shape(prims):
    b = bounds(prims)["size"]
    return b[1] / max(b[0], b[2])


def publish(kind, entries, looks, M):
    """entries, `looks` and `materials` in one step, under the lock of kit.manifest()"""
    f = kit.OUT_PROPS / "manifest.json"
    with open(f.with_name(".manifest.kit.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(f.read_text()) if f.exists() else {"kinds": {}}
        d["kinds"] = {k: v for k, v in d["kinds"].items() if v.get("family") != kind}
        d["kinds"].update({k: {"family": kind, **v} for k, v in entries.items()})
        d["kinds"] = dict(sorted(d["kinds"].items()))
        d.setdefault("looks", {})[kind] = looks
        d.setdefault("materials", {}).update(M)
        t = f.with_name(f".manifest.{os.getpid()}.tmp")
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, f)


def build(kind):
    import trees as T
    sp = SPECIES[kind]
    kit.reset()
    sheet, M = shared(kind, sp)
    tile = (sp["bark"]["wide"], sp["bark"]["high"])
    some = kit.flag("looks")
    ids = [int(x) for x in str(some).split(",")] if some else list(range(len(sp["looks"])))
    slot = {"bark": f"bark_{kind}", "leaves": f"leaves_{kind}", "bits": "tree_bits", "stake": "tree_stake"}
    base = {k: v for k, v in sp.items() if k not in ("sheet", "bark", "looks")}
    looks = []
    for n in ids:
        lk = {**base, **sp["looks"][n]}
        l0, l1, sk, info = G.tree(lk, lk["seed"], sheet, tile, lk.get("budget", 58000))
        l0, l1 = ({slot[k]: m for k, m in l.items() if m is not None} for l in (l0, l1))
        looks.append((n, lk, l0, l1))
        b = bounds(l0)
        kit.log(f"{kind}.v{n} ({lk.get('about', '')}): {K.tri_count(l0)} / {K.tri_count(l1)} tris, {b['size'][1]:.1f} m high, {b['size'][0]:.1f} x {b['size'][2]:.1f} m", info)
    mats = cycles_mats(M)
    obs = [to_object(f"{kind}.v{n}.l0", l0, mats) for n, _, l0, _ in looks]
    imp = None
    if not kit.flag("no-impostor") and not some:
        imp = T.impostors(kind, obs[:8], mats)
    out = kit.OUT_PROPS if not some else T.TMP / "try"
    out.mkdir(exist_ok=True)
    (out / "tex").mkdir(exist_ok=True)
    ent, far, stub = {}, [], {}
    for i, (n, lk, l0, l1) in enumerate(looks):
        key = f"{kind}.v{n}"
        near = f"{key}.glb"
        size = K.write_glb(out / near, [(f"{key}.l0", l0)], {s: {"pbrMetallicRoughness": {}} for s in l0}, {})
        lods = [dict(node=f"{key}.l0", tris=K.tri_count(l0), slots=sorted(l0), to=45), dict(node=f"{key}.l1", tris=K.tri_count(l1), slots=sorted(l1), to=225)]
        far.append((f"{key}.l1", l1))
        if imp:
            j = i if i < 8 else min(range(8), key=lambda q: abs(math.log(shape(looks[q][2]) / shape(l0))))     # the most similar of the eight rows
            c = dict(imp[j])
            f = bounds(l0)["max"][1] / bounds(looks[j][2])["max"][1]                                           # at this tree's height
            c.update(hw=c["hw"] * f, z1=c["z1"] * f, z0=c["z0"] * f)
            l2 = {f"impostor_{kind}": T.impostor_mesh(c)}
            far.append((f"{key}.l2", l2))
            lods.append(dict(node=f"{key}.l2", tris=K.tri_count(l2), slots=sorted(l2), to=2000))
        ent[key] = dict(glb=f"{kind}.far.glb", near=near, lods=lods, **bounds(l0), height=lk["H"], ref=sp["H"], about=lk.get("about", ""))
        import gzip
        kit.log(f"{near}: {size / 1e6:.2f} MB, gzipped {len(gzip.compress((out / near).read_bytes(), 6)) / 1e6:.2f} MB")
    if imp:
        M[f"impostor_{kind}"] = dict(files={"c": str(L.DIR / f"impostor_{kind}_albedo.png"), "n": str(L.DIR / f"impostor_{kind}_normal.png")}, cutoff=.4, trans=dict(k=.3, tint=(1, 1, .5)))
    used = {s for _, p in far for s in p} | {s for _, _, l0, _ in looks for s in l0}
    size = K.write_glb(out / f"{kind}.far.glb", far, {s: {"pbrMetallicRoughness": {}} for s in sorted({s for _, p in far for s in p})}, {})
    kit.log(f"{kind}.far.glb: {size / 1e6:.2f} MB")
    J, tot = {}, 0
    for s in sorted(used):
        d = M[s]
        e = {}
        for m, k, q in (("c", "color", 88), ("n", "normal", 84), ("orm", "orm", 80)):
            if m in d["files"]:
                b = T.webp(d["files"][m], q, (1024, 1024 if s.startswith("leaves") else 2048) if m == "orm" and s not in ("tree_bits", "tree_stake") else None)
                (out / "tex" / f"{s}_{m}.webp").write_bytes(b)
                e[k] = f"tex/{s}_{m}.webp"
                tot += len(b)
        if "cutoff" in d:
            e["cutoff"] = d["cutoff"]
        if d.get("twoSided"):
            e["twoSided"] = True
        if "trans" in d:
            e["translucency"] = d["trans"]
        J[s] = e
    kit.log(f"textures {tot / 1e6:.2f} MB")
    if not some:
        publish(kind, ent, len(looks), J)
    if kit.flag("sheets"):
        pictures(kind, [(o, l) for o, (_, l, _, _) in zip(obs, looks)], mats)


def scan_object(file, name):
    with bpy.data.libraries.load(str(S.PH / file / f"{file}.blend"), link=False) as (a, b):
        b.objects = [o for o in a.objects if o == name]
    o = b.objects[0]
    bpy.context.scene.collection.objects.link(o)
    o.location = (0, 0, 0)
    return o


def pictures(kind, obs, mats):
    """Cycles: every look whole, its foot at 2.5 m, its crown from below at 4 m; and one picture beside a finished scan"""
    s = bpy.context.scene
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.render.film_transparent = False
    s.cycles.max_bounces = 8
    s.cycles.transparent_max_bounces = 32
    L.set_pass(mats.values(), "sh")
    kit.world(kit.polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), 1.0, 40)
    g = kit.ground_plane(400)
    want = str(kit.flag("sheets"))
    for o, _ in obs:
        o.hide_render = True
    tmp, lab = [], []
    (kit.WORK / "tmp").mkdir(exist_ok=True)
    px = 900
    if want == "row":                                                # all looks at one scale, to compare outlines
        top = max(o.dimensions.z for o, _ in obs)
        for o, l in obs:
            o.hide_render = False
            tmp.append(kit.shoot(kit.WORK / "tmp" / f"{kind}_{len(tmp)}.png", (0, 0, top * .47), 25, 3, top * 1.65, 40, (640, 640), 48))
            lab.append(f"{o.name.split('.')[1]} {l['H']:.1f} m  {l.get('about', '')}")
            o.hide_render = True
        kit.montage(tmp, kit.SHEETS / f"{kind}_row.png", 4, lab)
        return
    for o, l in obs:
        o.hide_render = False
        H = o.dimensions.z
        for n, t, az, el, dist, fov in (("whole", (0, 0, H * .47), 25, 3, H * 1.75, 40), ("other side", (0, 0, H * .47), 160, 3, H * 1.75, 40), ("foot", (0, 0, .75), 25, 12, 2.6, 45), ("crown from the sidewalk", (.4, 0, l["hb"] + 1.0), 60, -22, 3.6, 60)):
            tmp.append(kit.shoot(kit.WORK / "tmp" / f"{kind}_{len(tmp)}.png", t, az, el, dist, fov, (px, px), 64))
            lab.append(f"{o.name} {l.get('about', '')}  {n}")
        o.hide_render = True
    kit.montage(tmp, kit.SHEETS / f"{kind}.png", 4, lab)
    if want == "scan":
        f, n = SPECIES[kind].get("beside", ("island_tree_01", "island_tree_01_LOD0"))
        sc = scan_object(f, n)
        k = 5.6 / sc.dimensions.z
        sc.scale = (k, k, k)
        o = obs[0][0]
        o.hide_render = False
        sc.location = (3.6, 0, 0)
        o.location = (-3.0, 0, 0)
        kit.shoot(kit.SHEETS / f"{kind}_beside_scan.png", (.3, 0, 3.4), 0, 2, 15, 48, (1800, 1100), 128)
        kit.shoot(kit.SHEETS / f"{kind}_beside_scan_near.png", (.4, 0, 3.6), 0, -12, 7.0, 62, (1800, 1100), 128)

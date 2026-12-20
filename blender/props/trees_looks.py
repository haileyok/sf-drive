"""Many looks per tree kind (docs/VARIETY.md): grown by trees_grow.py from the seeds and traits in trees_looks_species.py, leaves and bark from
scans (trees_scan.py).

  blender -b -P blender/props/trees.py -- --kinds tree_pittosporum [--looks 0,2] [--sheets] [--no-impostor] [--keep-leaves] [--shots 5]

In parts, so that growing (minutes, no graphics card) doesn't hold up others: --phase sheet (leaf atlas and bark), --phase grow [--looks 0,1,2,3]
(skeletons and leaves, into `grown`), --phase far (the pictures for the distance, seconds on the graphics card), --phase bark (only the bark again, no graphics card), --phase render (impostors, files, sheet); --phase files instead when only LOD1 has changed.

Writes <kind>.v<n>.glb (LOD0 of one look), <kind>.far.glb (LOD1 of all looks), tex/<slot>_{c,n,orm}.webp and <kind>.json (its part of the manifest)
to WORK/props/trees/stage; trees_publish.py brings them into the game. With --looks only those looks are grown, into the folder `try`.
"""
import json
import math
import pickle
from pathlib import Path

import bpy
import numpy as np

import kit
import trees_far as FT
import trees_grow as G
import trees_kit as K
import trees_leaves as L
import trees_palms as P
import trees_reach as R
import trees_scan as S
import trees_tone as TN
from trees_looks_species import SPECIES


def shared(kind, sp):
    """slot -> files and flags of the shared materials"""
    src = P if "palm" in sp else S
    sheet = src.sheet(f"leaves_{kind}", sp["sheet"])
    bark = src.bark(f"bark_{kind}", sp["bark"])
    if sp.get("calm"):
        K.calm(sheet["files"]["c"], sp["sheet"]["cells"], sp["calm"])
    box = next(c["box"] for c in sp["sheet"]["cells"] if c["type"] == "wood")
    sheet["young"], sheet["grown"] = FT.bark_strip(sheet["files"], box, bark, sp["bark"]["wide"], sp["bark"]["high"], sp.get("run"))
    M = {f"leaves_{kind}": dict(files=sheet["files"], cutoff=sheet["cutoff"], twoSided=True, trans=sp.get("trans", dict(k=.42, tint=(1.0, 1.0, .5)))),
         f"bark_{kind}": dict(files=bark),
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


def fragment(out, kind, entries, looks, M):
    """what trees_publish.py puts into the manifest"""
    (out / f"{kind}.json").write_text(json.dumps({"kinds": {k: {"family": kind, **v} for k, v in entries.items()}, "looks": {kind: looks}, "materials": M}, indent=1))


def build(kind):
    import trees as T
    sp = SPECIES[kind]
    phase, store = kit.flag("phase"), T.TMP / "grown" / kind
    if phase in ("grow", "files", "bark") or (phase == "sheet" and kit.flag("keep-leaves")):                                   # without the graphics card: kit.reset asks Cycles for it
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        kit.reset()
    if phase in (None, "sheet"):
        sheet, M = shared(kind, sp)
        store.mkdir(parents=True, exist_ok=True)
        (store / "shared.pkl").write_bytes(pickle.dumps((sheet, M)))
        if phase:
            return kit.log(f"{kind}: sheet done")
    else:
        sheet, M = pickle.loads((store / "shared.pkl").read_bytes())
        if phase == "bark":                                          # another bark, the leaves stay: no graphics card
            box = next(c["box"] for c in sp["sheet"]["cells"] if c["type"] == "wood")
            M[f"bark_{kind}"] = dict(files=S.bark(f"bark_{kind}", sp["bark"]))
            if sp.get("calm"):
                K.calm(sheet["files"]["c"], sp["sheet"]["cells"], sp["calm"])
            sheet["young"], sheet["grown"] = FT.bark_strip(sheet["files"], box, M[f"bark_{kind}"]["files"], sp["bark"]["wide"], sp["bark"]["high"], sp.get("run"))
            (store / "shared.pkl").write_bytes(pickle.dumps((sheet, M)))
            return kit.log(f"{kind}: bark done")
    tile = (sp["bark"]["wide"], sp["bark"]["high"])
    some = kit.flag("looks")
    ids = [int(x) for x in str(some).split(",")] if some else list(range(len(sp["looks"])))
    slot = {"bark": f"bark_{kind}", "leaves": f"leaves_{kind}", "bits": "tree_bits", "stake": "tree_stake"}
    base = {k: v for k, v in sp.items() if k not in ("sheet", "bark", "looks")}
    looks = []
    for n in ids:
        lk = {**base, **sp["looks"][n]}
        if phase in ("render", "files", "far"):
            lk, l0, l1 = pickle.loads((store / f"v{n}.pkl").read_bytes())
            if phase == "far":
                looks.append((n, lk, l0, l1))
                continue
            if "grown" in sheet and "palm" not in sp:
                l1[slot["leaves"]], k = K.unband(l1[slot["leaves"]], sheet["grown"], .45)
            if "palm" not in sp:
                l1[slot["leaves"]], k = K.rooted(l1[slot["leaves"]])
                kit.log(f"{kind}.v{n}: {k} limbs of LOD1 rooted, {K.tri_count(l1)} tris")
            for m, sag in ((slot["bark"], .003), (slot["bits"], .002)):      # the soil's thin skin over the foot follows a little sooner than the wood
                if m in l0 and "palm" not in sp:
                    l0[m] = K.rounder(l0[m], sag=sag)
            looks.append((n, lk, l0, l1))
            continue
        l0, l1, sk, info = (P if "palm" in sp else G).tree(lk, lk["seed"], sheet, tile, lk.get("budget", 58000))
        l0, l1 = ({slot[k]: m for k, m in l.items() if m is not None} for l in (l0, l1))
        looks.append((n, lk, l0, l1))
        b = bounds(l0)
        kit.log(f"{kind}.v{n} ({lk.get('about', '')}): {K.tri_count(l0)} / {K.tri_count(l1)} tris, {b['size'][1]:.1f} m high, {b['size'][0]:.1f} x {b['size'][2]:.1f} m", info)
        if phase:
            (store / f"v{n}.pkl").write_bytes(pickle.dumps((lk, l0, l1)))
    if phase in ("render", "files") and "grown" in sheet and "palm" not in sp:
        lv = slot["leaves"]
        for (n, _, _, l1), (m, k) in zip(looks, R.all_looks([(l1[lv], l0[slot["bark"]], l0[lv], sheet["grown"]) for _, _, l0, l1 in looks])):
            l1[lv] = m
            kit.log(f"{kind}.v{n}: {k} thin limbs added to LOD1, {K.tri_count(l1)} tris")
    if phase == "grow":
        return
    if phase == "far":                                               # seconds on the graphics card, several kinds in one job; --phase files does the rest
        mats = cycles_mats(M)
        far1, m = FT.impostors(kind, [(to_object(f"{kind}.v{n}.l0", l0, mats), l0, f"leaves_{kind}") for n, _, l0, _ in looks], mats)
        (store / "far.json").write_text(json.dumps([{f"{kind}.v{n}": f for (n, *_), f in zip(looks, far1)}, m]))
        return kit.log(f"{kind}: far pictures done")
    out = T.TMP / ("try" if some else "stage")
    old = json.loads((out / f"{kind}.json").read_text()) if phase == "files" else None       # LOD0 is as it was: pictures and textures stay
    mats = cycles_mats(M) if not old else {}
    obs = [to_object(f"{kind}.v{n}.l0", l0, mats) for n, _, l0, _ in looks] if not old else []
    far1 = [old["kinds"][f"{kind}.v{n}"]["far"] for n, *_ in looks] if old else None
    if old and (store / "far.json").exists():                         # rendered on their own since
        f, m = json.loads((store / "far.json").read_text())
        far1, M[f"impostor_{kind}"] = [f[f"{kind}.v{n}"] for n, *_ in looks], m
        old["materials"][f"impostor_{kind}"] |= {k: m[k] for k in ("cutoff", "cell")}
        if (store / "far.json").stat().st_mtime < max((store / f"v{n}.pkl").stat().st_mtime for n, *_ in looks):
            kit.log(f"{kind}: the far pictures are OLDER than the trees")
    if not kit.flag("no-impostor") and not old:
        far1, M[f"impostor_{kind}"] = FT.impostors(kind, [(o, l0, f"leaves_{kind}") for o, (_, _, l0, _) in zip(obs, looks)], mats)
    out.mkdir(exist_ok=True)
    (out / "tex").mkdir(exist_ok=True)
    ent, far, stub = {}, [], {}
    for i, (n, lk, l0, l1) in enumerate(looks):
        key = f"{kind}.v{n}"
        near = f"{key}.glb"
        size = K.write_glb(out / near, [(f"{key}.l0", l0)], {s: {"pbrMetallicRoughness": {}} for s in l0}, {})
        lods = [dict(node=f"{key}.l0", tris=K.tri_count(l0), slots=sorted(l0), to=45), dict(node=f"{key}.l1", tris=K.tri_count(l1), slots=sorted(l1), to=130)]
        far.append((f"{key}.l1", l1))
        ent[key] = dict(glb=f"{kind}.far.glb", near=near, lods=lods, **bounds(l0), height=lk["H"], ref=sp["H"], about=lk.get("about", ""), **dict(zip(("foot", "wide"), K.girth(l0[slot["bark"]]))), low=K.lowest(l0[slot["leaves"]]), under=K.under(l0[slot["leaves"]], l1[slot["leaves"]]), **({"street": True} if lk.get("street") else {}), **({"far": far1[i]} if far1 else {}))
        import gzip
        kit.log(f"{near}: {size / 1e6:.2f} MB, gzipped {len(gzip.compress((out / near).read_bytes(), 6)) / 1e6:.2f} MB")
    used = {s for _, p in far for s in p} | {s for _, _, l0, _ in looks for s in l0} | ({f"impostor_{kind}"} if far1 else set())
    size = K.write_glb(out / f"{kind}.far.glb", far, {s: {"pbrMetallicRoughness": {}} for s in sorted({s for _, p in far for s in p})}, {})
    kit.log(f"{kind}.far.glb: {size / 1e6:.2f} MB")
    import PIL.Image as PI
    J, tot, gpu = {}, 0, 0
    if old:                                                          # only what was painted anew since
        used = {s for s in used & set(M) if any(Path(f).stat().st_mtime > (out / "tex" / f"{s}_{m}.webp").stat().st_mtime for m, f in M[s]["files"].items())}
    for s in sorted(used):
        d = M[s]
        e = {}
        small = s not in ("tree_bits", "tree_stake") and not s.startswith("impostor")
        for m, k, q in (("c", "color", 88), ("n", "normal", 88 if s.startswith("impostor") else 84), ("orm", "orm", 80)):
            if m in d["files"]:
                w, h = PI.open(d["files"][m]).size
                f = {"c": 1, "n": 2 if s.startswith("leaves") else 1, "orm": 4 if s.startswith("leaves") else 2}[m] if small else 1     # GPU memory: see docs/PROPS.md
                b = T.webp(d["files"][m], q, (w // f, h // f) if f > 1 else None)
                (out / "tex" / f"{s}_{m}.webp").write_bytes(b)
                e[k] = f"tex/{s}_{m}.webp"
                tot += len(b)
                gpu += w // f * (h // f) * 4 * 4 / 3
        if "cutoff" in d:
            e["cutoff"] = d["cutoff"]
        if "cell" in d:
            e["cell"] = d["cell"]
        if d.get("twoSided"):
            e["twoSided"] = True
        if "trans" in d:
            e["translucency"] = d["trans"]
        J[s] = e
    kit.log(f"textures {tot / 1e6:.2f} MB, on the GPU {gpu / 1e6:.0f} MB")
    if old:
        return fragment(out, kind, ent, len(looks), old["materials"])
    fragment(out, kind, ent, len(looks), J)
    kit.log('tone', TN.apply(out, kind, TN.not_leaf(sp)))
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

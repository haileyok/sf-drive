"""The trees of sf-drive: grown, meshed, baked and exported by script.

  blender -b -P blender/props/trees.py -- [--kinds tree_plane,palm_canary] [--sheets] [--no-impostor] [--keep-leaves] [--lods 0,1]

One GLB per kind: three variants (v0-v2) x LOD0 (about 10 k triangles), LOD1 (about 2 k), LOD2 (impostor cards).
Growth model: trunk and main limbs are laid out towards the lobes of the crown, space colonisation fills the lobes with
branches, the pipe model gives the thickness. Leaves are twig cards (trees_leaves.py). docs/PROPS.md, section Trees, says
how the engine has to draw them.
"""
import io
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

import kit
import trees_kit as K
import trees_leaves as L
from trees_species import SPECIES

unit = K.unit
TMP = kit.WORK / "trees"
TMP.mkdir(exist_ok=True)


# ------------------------------------------------------------------ bark

def bark(name, sp):
    """a tile of `wide` metres round and `high` metres along the trunk, seamless, from a Poly Haven scan"""
    if callable(sp.get("make")):
        return sp["make"](name, sp, TMP / "tex")
    import PIL.Image as PI
    W, H = sp.get("size", (512, 1024))
    out = {}
    src = kit.polyhaven_tex(sp["src"], maps=("diff", "nor_gl"), res="2k")
    real = sp["real"]                                              # metres covered by the scan (width, height)
    rng = np.random.default_rng(5)
    for m, p in src.items():
        im = PI.open(p).convert("RGB")
        a = np.asarray(im).astype(np.float32) / 255
        if sp.get("turn"):
            a = np.rot90(a)
            if m == "nor_gl":
                a = np.stack([1 - a[..., 1], a[..., 0], a[..., 2]], -1)
        h, w = a.shape[:2]
        cw = min(w, int(w * sp["wide"] / real[0] * 1.15))
        x0 = int(sp.get("x0", .1) * (w - cw))
        ch = min(h, int(h * sp["high"] / real[1]))
        a = a[:ch, x0:x0 + cw]
        nw = int(cw / 1.15) if cw < w else cw
        if nw < cw:                                                # blend the overlap for a seamless tile
            ov = cw - nw
            t = np.linspace(0, 1, ov)[None, :, None]
            t = t * t * (3 - 2 * t)
            b = a[:, :nw].copy()
            b[:, :ov] = a[:, :ov] * t + a[:, nw:nw + ov] * (1 - t)
            a = b
        if ch < h * .98:
            ov = ch // 8
            t = np.linspace(0, 1, ov)[:, None, None]
            b = a[:ch - ov].copy()
            b[:ov] = a[:ov] * t + a[ch - ov:] * (1 - t)
            a = b
        im = PI.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((W, H), PI.LANCZOS)
        a = np.asarray(im).astype(np.float32) / 255
        if m == "diff":
            lin = L.srgb2lin(a)
            g = lin @ [.2126, .7152, .0722]
            sat = sp.get("sat", 1.0)
            lin = g[..., None] * (1 - sat) + lin * sat
            mean = lin.mean((0, 1))
            if sp.get("color"):
                lin = lin * (L.srgb2lin(L.hexc(sp["color"])) / mean) ** sp.get("tint", 1.0)
            c = sp.get("contrast", 1.0)
            mean = lin.mean((0, 1))
            lin = mean * (np.maximum(lin, 1e-4) / mean) ** c
            a = np.clip(L.lin2srgb(lin), 0, 1)
            if sp.get("moss"):
                pass
            out["albedo"] = TMP / f"tex/bark_{name}_albedo.png"
            PI.fromarray((a * 255 + .5).astype(np.uint8)).save(out["albedo"])
        else:
            n = a * 2 - 1
            n[..., :2] *= sp.get("bump", 1.0)
            n = unit(n)
            out["normal"] = TMP / f"tex/bark_{name}_normal.png"
            PI.fromarray(((n * .5 + .5) * 255 + .5).astype(np.uint8)).save(out["normal"])
    return out


# ------------------------------------------------------------------ broadleaf trees

def crown_lobes(sp, rng):
    """leaf masses: centres and radii inside the envelope of the crown; the first one is the top"""
    R, H, hb = sp["R"], sp["H"], sp["hb"]
    prof = np.array(sp["prof"], float)
    lo, hi = sp["lobe"]
    flat = sp.get("flat", .8)
    off = rng.normal(0, .07 * R, 2) + np.array(sp.get("lean", (0, 0)), float) * (H - hb)
    rad = lambda z: np.interp((z - hb) / (H - hb), prof[:, 0], prof[:, 1]) * R
    n = sp["nlobes"]
    C, A = [], []
    r = R * hi
    ztop = H - r * flat * .95
    C.append(np.array([*(off * 1.0 + rng.normal(0, .08 * R, 2)), ztop]))
    A.append(np.array([r, r, r * flat]))
    tries = 4000
    z = rng.uniform(hb, H, tries)
    a = rng.uniform(0, 2 * np.pi, tries)
    q = np.sqrt(rng.uniform(sp.get("hollow", .1), 1, tries))
    rl = R * rng.uniform(lo, hi, tries)
    zz = np.clip(z, hb + rl * flat * .75, H - rl * flat)
    rr = np.maximum(rad(zz) - rl * .72, 0) * q
    k = np.clip((zz - hb) / (H - hb), 0, 1)
    pts = np.stack([np.cos(a) * rr + off[0] * k, np.sin(a) * rr + off[1] * k, zz], 1)
    while len(C) < n:
        c = np.array(C)
        d = (np.linalg.norm((pts[:, None] - c[None]) / np.array([1, 1, flat]), axis=2) / (rl[:, None] + np.array(A)[None, :, 0])).min(1)
        i = int((d + rng.uniform(0, .12, tries)).argmax())
        if d[i] < sp.get("mingap", .42):
            break
        C.append(pts[i])
        A.append(np.array([rl[i], rl[i], rl[i] * flat]) * rng.uniform(.92, 1.08, 3))
    return np.array(C), np.array(A), off


def grow_broadleaf(sp, seed):
    rng = np.random.default_rng(seed)
    H, R, hb = sp["H"], sp["R"], sp["hb"]
    C, A, off = crown_lobes(sp, rng)
    sk = K.Skel()
    fork = sp["fork"] * rng.uniform(.92, 1.08)
    step = sp.get("step", .22)
    lean = np.array([*sp.get("lean", (0, 0)), 0.0])
    sweep = rng.normal(0, sp.get("sweep", .035), 2)
    inset = sp["card"][0] * sp.get("inset", .55)                    # the cards reach beyond the branch ends
    trunk_top = np.array([*(off * .25 + sweep * fork * 2), fork])
    leader = sp.get("leader", 0)                                    # share of the height the stem keeps on
    if leader:
        top = C[0] + np.array([0, 0, A[0][2] * .5])
        T = K.curve((0, 0, 0), unit(np.array([*sweep, 1])), top * [1, 1, leader], step * 1.2, rng, sp.get("wob", .012), d1=(0, 0, 1))
    else:
        T = K.curve((0, 0, 0), unit(np.array([*(sweep * 3), 1])), trunk_top, step * 1.2, rng, sp.get("wob", .02), d1=(*(off * .1), 1))
    base = sk.add((0, 0, 0), -1, 0, 0, (0, 0, 1))
    tr = [base] + sk.path(T, base, 0, 0)
    TP = np.array([sk.P[i] for i in tr])
    # stems that start at the ground or low down (multi-stemmed species)
    limb = 0
    limb_nodes = []
    order = list(range(len(C)))
    n1 = min(sp["limbs"], len(C))
    # main limbs: spread their targets
    if leader:
        tg = order[1:]
        rng.shuffle(tg)
    else:
        tg = [0]
        while len(tg) < n1:
            az = [math.atan2(*(C[i][:2] - off * .5)[::-1]) for i in order]
            best = max((i for i in order if i not in tg), key=lambda i: min(abs((az[i] - az[j] + math.pi) % (2 * math.pi) - math.pi) if j else .8 for j in tg)
                       + .25 * np.linalg.norm(C[i][:2] - off) / R - .15 * (C[i][2] - hb) / (H - hb) + rng.uniform(0, .25))
            tg.append(best)
    fang = sp.get("fang", (30, 55))
    zone = sp.get("zone", .7)
    slots = np.linspace(0, 1, max(n1, 2))
    for k, i in enumerate(tg):
        c = C[i]
        limb += 1
        if leader:
            hd = np.hypot(*(c[:2]))
            a = math.radians(rng.uniform(*fang))
            z = np.clip(c[2] - hd / math.tan(a), sp.get("first", hb * .9), TP[-1, 2] * .97)
            s = int(np.abs(TP[:, 2] - z).argmin())
        else:
            s = len(TP) - 1 - (0 if k == 0 else int(round(zone * slots[k % len(slots)] * rng.uniform(.6, 1.1) / (step * 1.2))))
            s = max(s, 2)
            a = math.radians(rng.uniform(*fang) * (.35 if k == 0 else 1))
        p = sk.P[tr[s]]
        h = unit(np.array([*(c - p)[:2], 0]) + 1e-6)
        d0 = h * math.sin(a) + np.array([0, 0, math.cos(a)])
        end = c + (np.array([0, 0, -A[i][2] * .15]) if not leader else 0)
        pts = K.curve(p, d0, end, step, rng, sp.get("lwob", .05), d1=unit(c - p) * .7 + np.array([0, 0, sp.get("rise", .45)]))
        limb_nodes += sk.path(pts, tr[s], 1, limb)
    # the other lobes hang on the limbs
    if not leader:
        load = {}
        for i in sorted(order, key=lambda i: np.linalg.norm(C[i] - TP[-1])):
            if i in tg:
                continue
            c = C[i]
            Q = np.array([sk.P[j] for j in limb_nodes])
            d = np.linalg.norm(Q - c, axis=1) + .9 * np.maximum(Q[:, 2] - c[2] + .2 * R, 0) + .25 * np.hypot(Q[:, 0] - c[0], Q[:, 1] - c[1])
            root = np.linalg.norm(Q - TP[-1], axis=1)
            d += np.where(root < .5, .6, 0) + .45 * np.array([load.get(sk.limb[j], 0) for j in limb_nodes]) * R / 4
            j = limb_nodes[int(d.argmin())]
            load[sk.limb[j]] = load.get(sk.limb[j], 0) + 1
            p = sk.P[j]
            d0 = unit(.8 * sk.D[j] + 1.0 * unit(c - p) + np.array([0, 0, .25]))
            pts = K.curve(p, d0, c, step, rng, sp.get("lwob", .05))
            limb_nodes += sk.path(pts, j, 1, sk.limb[j])
    # branches: space colonisation inside the lobes
    att = []
    for c, a in zip(C, A):
        a = np.maximum(a - inset * np.array([1, 1, .8]), a * .35)
        n = int(sp["dens"] * a.prod() * 4.19 ** 1) + 14
        v = unit(rng.normal(size=(n, 3))) * rng.uniform(0, 1, (n, 1)) ** (1 / sp.get("shell", 4))
        att.append(c + v * a)
    # the mantle: loose points under the whole outline, so that the masses close up into one canopy
    m = int(sp.get("mantle", 1.0) * sum(map(len, att)))
    if m:
        prof = np.array(sp["prof"], float)
        z = rng.uniform(hb, H, m * 4)
        kz = (z - hb) / (H - hb)
        rr = np.maximum(np.interp(kz, prof[:, 0], prof[:, 1]) * R - inset, .12)
        z = np.minimum(z, H - inset * .9)
        keep = rng.random(m * 4) < (rr / rr.max()) ** 1.0
        a = rng.uniform(0, 2 * np.pi, m * 4)
        q = rng.uniform(sp.get("mcore", .35), 1, m * 4) ** .5
        lump = 1 + .10 * np.sin(a * 3 + rng.uniform(0, 6) + kz * 5) + .07 * np.sin(a * 5 + rng.uniform(0, 6) - kz * 9)
        k = kz[:, None] * off
        att.append((np.stack([np.cos(a) * rr * q * lump, np.sin(a) * rr * q * lump, z], 1) + np.concatenate([k, 0 * z[:, None]], 1))[keep][:m])
    att = np.concatenate(att)
    # bites out of the outline: gaps between the masses, storm damage, the pruner's saw
    prof = np.array(sp["prof"], float)
    for _ in range(sp.get("bites", 5)):
        kz, a = rng.uniform(.05, .9), rng.uniform(0, 2 * np.pi)
        rr = np.interp(kz, prof[:, 0], prof[:, 1]) * R
        c = np.array([math.cos(a) * rr * 1.02 + off[0] * kz, math.sin(a) * rr * 1.02 + off[1] * kz, hb + (H - hb) * kz])
        br = R * rng.uniform(*sp.get("bite", (.22, .42)))
        att = att[np.linalg.norm((att - c) * [1, 1, 1.25], axis=1) > br]
    zmin = hb + rng.uniform(-.2, .25, len(att)) + sp.get("card_drop", 0)
    att = att[att[:, 2] > zmin]
    K.colonize(sk, att, step, sp.get("di", 2.2), sp.get("dk", .45), rng, 2, inertia=sp.get("inertia", .7), trop=sp.get("trop", (0, 0, .1)),
               noise=sp.get("noise", .16), frm=limb_nodes)
    sk.freeze()
    K.finish(sk, sp.get("rtip", .006), sp["r0"], sp.get("expo", 2.4), sp.get("smooth", 3))
    return sk, C, A, off, rng


def place_cards(sk, sp, C, A, off, rng, n, sheet, r_leaf=None):
    """twig cards at the ends and along the thin branches: base, direction, normal, picture"""
    P, par = sk.P, sk.par
    tip = np.array([len(k) == 0 for k in sk.kids])
    r_leaf = r_leaf or sp.get("rleaf", .02)
    thin = (sk.r < r_leaf) & (sk.lvl >= 1)
    ids = np.nonzero(thin | tip)[0]
    reps = np.where(tip[ids], sp.get("tipcards", 3), sp.get("sidecards", 1.0))
    # spread n cards over the candidates
    w = reps / reps.sum()
    cnt = np.floor(w * n + rng.random(len(ids))).astype(int)
    ids = np.repeat(ids, cnt)
    q = np.concatenate([np.arange(c) for c in cnt]) if len(cnt) else np.zeros(0)
    b = unit(P[ids] - P[par[ids]])
    t = rng.uniform(0, 1, len(ids))
    base = P[ids] * (1 - t[:, None] * .6) + P[par[ids]] * t[:, None] * .6
    istip = tip[ids] & (q == 0)
    base[istip] = P[ids][istip]
    lb = (np.linalg.norm((base[:, None] - C[None]) / A[None], axis=2)).argmin(1)
    cc = np.array([off[0] * .6, off[1] * .6, sp["hb"] + (sp["H"] - sp["hb"]) * .42])
    nl = unit((base - C[lb]) / A[lb])
    nc = unit((base - cc) / np.array([sp["R"], sp["R"], (sp["H"] - sp["hb"]) * .55]))
    out = unit(nl * .6 + nc * .6)
    up = np.array([0, 0, 1.0])
    o = sp.get("orient", {})
    s = np.where(istip, .35, 1.0)[:, None]
    # a twig that points straight at the viewer shows only its edge: most twigs run along the crown's skin, their leaves look out
    D = unit(b * o.get("branch", .35) + out * o.get("out", .3) * s + up * o.get("up", .25) + rng.normal(0, o.get("jit", .5), (len(ids), 3)) * (.5 + .5 * s))
    N = out * o.get("nout", .9) + up * o.get("nup", .25) + rng.normal(0, o.get("njit", .4), (len(ids), 3))
    N = unit(N - D * (N * D).sum(1)[:, None])
    flip = (N * out).sum(1) < 0
    N[flip] *= -1
    cell = rng.integers(0, len(sheet["cells"]), len(ids))
    sc = rng.uniform(.8, 1.15, len(ids))
    return dict(base=base, D=D, N=N, cell=cell, sc=sc, node=ids, lobe=lb, cc=cc)


def normals_of(sp, C, A, cs):
    """crown normals: every leaf mass shades like a cushion, the whole crown like a big one"""
    w = sp.get("round", (.55, .45, .12, .22))
    rad = np.array([sp["R"], sp["R"], (sp["H"] - sp["hb"]) * .55])

    def f(V, N, i):
        lb = cs["lobe"][i]
        nl = unit((V - C[lb]) / A[lb])
        nc = unit((V - cs["cc"]) / rad)
        return unit(nl * w[0] + nc * w[1] + np.array([0, 0, w[2]]) + N * w[3])
    return f


def build_broadleaf(kind, sp, v, sheet):
    seed = sp.get("seed", 11) * 100 + v
    if sp.get("vary"):
        sp = {**sp, **sp["vary"][v]}
    f = 1.0
    sk, C, A, off, rng = grow_broadleaf(sp, seed)
    cs = place_cards(sk, sp, C, A, off, rng, int(sp["cards"][0] * 1.25), sheet)
    # height: the leaves end at the reference height
    s0 = sp["scale"][0]
    ch = np.array([c["y1"] for c in sheet["cells"]])
    top = (cs["base"] + cs["D"] * (ch[cs["cell"]] * cs["sc"] * s0)[:, None])[:, 2]
    f = (sp["H"]) / np.sort(top)[-3]
    z = np.array([1 + (f - 1) * .5, 1 + (f - 1) * .5, f])
    sk.P, C, A = sk.P * z, C * z, A * z
    cs["base"], cs["cc"] = cs["base"] * z, cs["cc"] * z
    area = np.array([c["area"] for c in sheet["cells"]])[cs["cell"]] * (cs["sc"] * s0) ** 2
    mid = cs["base"] + cs["D"] * (ch[cs["cell"]] * cs["sc"] * s0 * .5)[:, None]
    sh = K.Shade(mid, area, k=sp.get("ext", .5))
    op = sh.open(mid)
    # light pruning: the inner twigs die, then the wanted number is drawn
    p = K.smooth(op, *sp.get("prune", (.10, .32))) + .02
    n0 = min(int(sp["cards"][0]), len(op))
    keep = rng.choice(len(op), n0, replace=False, p=p / p.sum())
    sub = lambda k: {a: (x[k] if a != "cc" else x) for a, x in cs.items()}
    c0 = sub(np.sort(keep))
    mid, area = mid[np.sort(keep)], area[np.sort(keep)]
    sh = K.Shade(mid, area, k=sp.get("ext", .5))
    lit = lambda q: np.clip(sh.open(q) * sp.get("aogain", 1.35), .04, 1)
    phase = np.concatenate([[0], rng.random(sk.limb.max() + 1)])
    nf = normals_of(sp, C, A, c0)
    lods = []
    # LOD0
    sides = lambda r: 14 if r > .11 else 10 if r > .06 else 8 if r > .035 else 6 if r > .018 else 4 if r > .009 else 3
    tile = (sp["bark"]["wide"], sp["bark"]["high"])
    rmin = sp.get("rmin", .0)
    ao_w = lambda q: np.clip(sh.open(q) * 1.3 + .16, .05, 1)
    for _ in range(8):
        w0 = K.wood(sk, tile, sides, tol=sp.get("tol", .4), rmin=rmin, flare=sp.get("flare", .45), phase=phase, ao=ao_w,
                    rng=np.random.default_rng(seed), lumps=sp.get("lumps", .05), buttress=sp.get("buttress", 5)).mesh()
        if len(w0["idx"]) <= sp.get("wood", 4600):
            break
        rmin = max(rmin * 1.12, sp.get("rtip", .006) * 1.02)
    fold = rng.uniform(*sp.get("fold", (.15, .6)), len(c0["base"])) * np.where(rng.random(len(c0["base"])) < sp.get("folddown", .7), -1, 1)
    leaf = K.Soup()
    K.cards(c0["base"], c0["D"], c0["N"], c0["cell"], c0["sc"] * s0, sheet, fold, nf, sk.sway[c0["node"]], phase[sk.limb[c0["node"]]], lit, leaf)
    lods.append({f"bark_{kind}": w0, f"leaves_{kind}": leaf.mesh()})
    # LOD1: fewer, bigger, flat cards; trunk and limbs only
    n1 = min(int(sp["cards"][1]), n0)
    k1 = np.sort(rng.choice(n0, n1, replace=False))
    c1 = {a: (x[k1] if a != "cc" else x) for a, x in c0.items()}
    s1 = sp["scale"][1]
    sides1 = lambda r: 8 if r > .09 else 6 if r > .05 else 4 if r > .02 else 3
    rm1 = sp["r0"] * .10
    for _ in range(14):
        w1 = K.wood(sk, tile, sides1, tol=.9, rmin=rm1, flare=sp.get("flare", .45), phase=phase, ao=ao_w, rng=np.random.default_rng(seed), lumps=0, collar=0).mesh()
        if len(w1["idx"]) <= sp.get("wood1", 620):
            break
        rm1 *= 1.15
    leaf = K.Soup()
    nf1 = normals_of(sp, C, A, c1)
    # keep the crown's outline: bigger cards start further in
    back = (ch[c1["cell"]] * c1["sc"] * (s1 - s0) * .75)[:, None]
    K.cards(c1["base"] - c1["D"] * back, c1["D"], c1["N"], c1["cell"], c1["sc"] * s1, sheet, 0 * k1, nf1, sk.sway[c1["node"]], phase[sk.limb[c1["node"]]], lit, leaf, folded=False)
    lods.append({f"bark_{kind}": w1, f"leaves_{kind}": leaf.mesh()})
    return lods


# ------------------------------------------------------------------ Blender objects from the arrays

def to_object(name, prims, mats):
    m = K.merge(list(prims.values()))
    me = bpy.data.meshes.new(name)
    nv, nf = len(m["pos"]), len(m["idx"])
    me.vertices.add(nv)
    me.vertices.foreach_set("co", m["pos"].astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", m["idx"].astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(nf, dtype=np.int32) * 3)
    mi = np.concatenate([np.full(len(p["idx"]), i) for i, p in enumerate(prims.values())]).astype(np.int32)
    for k in prims:
        me.materials.append(mats[k])
    me.polygons.foreach_set("material_index", mi)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", m["uv"][m["idx"].ravel()].astype(np.float32).ravel())
    a = me.attributes.new("tree", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", m["col"].astype(np.float32).ravel())
    n = me.attributes.new("nrm", "FLOAT_VECTOR", "POINT")
    n.data.foreach_set("vector", m["nrm"].astype(np.float32).ravel())
    me.update()
    me.validate()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def cycles_mats(kind, tex, cutoff, aok=1.0, gain=.88):
    """materials with three outputs: em = albedo x crown shade, en = rounded normal, sh = shaded (for the sheets)"""
    out = {}
    for part in ("bark", "leaves"):
        n = f"{part}_{kind}"
        pm = kit.PM(n)
        nt = pm.nt
        t = pm.node("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(tex[f"{n}_albedo"]), check_existing=True)
        t.image.alpha_mode = "CHANNEL_PACKED"
        at = pm.node("ShaderNodeAttribute", attribute_name="tree")
        nm = pm.node("ShaderNodeAttribute", attribute_name="nrm")
        ao = pm.mul(pm.math("POWER", at.outputs["Alpha"], aok), gain)    # far trees get no shadow map: their own shade is in the picture
        c = pm.mix(1.0, t.outputs[0], ao, "MULTIPLY")
        em = pm.node("ShaderNodeEmission")
        pm.link(c, em.inputs[0])
        en = pm.node("ShaderNodeEmission")
        x = pm.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        pm.link(nm.outputs["Vector"], x.inputs[0])
        x.inputs[1].default_value = x.inputs[2].default_value = (.5, .5, .5)
        pm.link(x.outputs[0], en.inputs[0])
        o = next(k for k in nt.nodes if k.type == "OUTPUT_MATERIAL")
        # shaded: diffuse + a translucent part, plain geometry normals
        tn = pm.node("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(str(tex[f"{n}_normal"]), check_existing=True)
        tn.image.colorspace_settings.name = "Non-Color"
        nmap = pm.node("ShaderNodeNormalMap")
        pm.link(tn.outputs[0], nmap.inputs["Color"])
        b = pm.b
        pm.link(t.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = .55 if part == "leaves" else .9
        pm.link(nmap.outputs[0], b.inputs["Normal"])
        sh = b
        if part == "leaves":
            tl = pm.node("ShaderNodeBsdfTranslucent")
            pm.link(pm.mix(1.0, t.outputs[0], (1.15, 1.25, .55, 1), "MULTIPLY"), tl.inputs[0])
            sh = pm.node("ShaderNodeMixShader")
            sh.inputs[0].default_value = .38
            pm.link(b.outputs[0], sh.inputs[1])
            pm.link(tl.outputs[0], sh.inputs[2])
        for w, e in (("em", em), ("en", en), ("sh", sh)):
            if part == "leaves":
                tr = pm.node("ShaderNodeBsdfTransparent")
                mx = pm.node("ShaderNodeMixShader")
                pm.link(pm.math("GREATER_THAN", t.outputs[1], cutoff), mx.inputs[0])
                pm.link(tr.outputs[0], mx.inputs[1])
                pm.link(e.outputs[0], mx.inputs[2])
                e = mx
            pm.mat[w] = e.name
        pm.mat["out"] = o.name
        out[n] = pm.mat
    return out


# ------------------------------------------------------------------ impostors

VIEWS = 8


def impostors(kind, obs, mats, cell=128):
    """atlas: one column per view (azimuth k * 45 degrees, k = 0 looks at the front), one row per variant"""
    import PIL.Image as PI
    ss = 4
    info = []
    for ob in obs:
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        info.append((float(np.hypot(co[:, 0], co[:, 1]).max()) * 1.01, float(max(co[:, 2].min(), -.3)), float(co[:, 2].max()) + .03))
    asp = max((b - a) / (2 * r) for r, a, b in info)
    ch = int(math.ceil(cell * asp / 8) * 8)
    W, H = cell * VIEWS, ch * len(obs)
    rgb, al, nr = np.zeros((H, W, 3)), np.zeros((H, W)), np.zeros((H, W, 3)) + .5
    others = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in others:
        o.hide_render = True
    out = []
    for v, ob in enumerate(obs):
        ob.hide_render = False
        r, z0, z1 = info[v]
        half = max(r, (z1 - z0) / 2 / (ch / cell))
        for k in range(VIEWS):
            a = 2 * math.pi * k / VIEWS
            s, cam = L.raw_scene((cell * ss, ch * ss), 16)
            to = np.array([math.sin(a), -math.cos(a), 0])           # towards the camera; k = 2 stands on Blender's +X
            right = np.array([math.cos(a), math.sin(a), 0])
            cam.location = to * 100 + np.array([0, 0, z0 + half * ch / cell])
            cam.rotation_euler = (math.pi / 2, 0, a)
            cam.data.ortho_scale = 2 * half * max(1, ch / cell)
            L.set_pass(mats.values(), "em")
            c = L.down(L.render_float(TMP / f"tex/_{kind}_c.exr"), ss)
            L.set_pass(mats.values(), "en")
            n = L.down(L.render_float(TMP / f"tex/_{kind}_n.exr"), ss)[..., :3] * 2 - 1
            nv = np.stack([n @ right, n[..., 2], np.maximum(n @ to, 0) + .25], -1)   # flatter than LOD0: the leaves scatter there
            nv = unit(nv) * .5 + .5
            x0, y0 = k * cell, v * ch
            c[:1, :, 3] = c[:, :1, 3] = c[:, -1:, 3] = 0
            rgb[y0:y0 + ch, x0:x0 + cell] = L.dilate(c[..., :3], c[..., 3], .3, 10)
            nr[y0:y0 + ch, x0:x0 + cell] = L.dilate(nv, c[..., 3], .3, 10)
            al[y0:y0 + ch, x0:x0 + cell] = c[..., 3]
        ob.hide_render = True
        ys, xs = np.nonzero(al[v * ch:(v + 1) * ch] > .2)
        xs = xs % cell
        m = max(cell / 2 - xs.min(), xs.max() + 1 - cell / 2) + 1    # symmetric, so that every view shares one quad
        m = min(m, cell / 2)
        top = max(ys.min() - 1, 0)
        out.append(dict(hw=m / cell * 2 * half, z0=z0, z1=z0 + (ch - top) / cell * 2 * half, u=(cell / 2 - m) / W, du=2 * m / W, step=cell / W,
                        v0=1 - (v + 1) * ch / H, v1=1 - (v * ch + top) / H))
    for o in others:
        o.hide_render = False
    al = L.balance_alpha(al, .4, 4, log=f"impostor {kind}")
    L.save(f"impostor_{kind}", rgb, al, nr)
    return out


def impostor_mesh(c):
    """four one-sided quads (views 0, 2, 4, 6) crossing in the trunk; quad k is marked by blue = k / 4"""
    s = K.Soup()
    for q in range(4):
        k = q * 2
        a = 2 * math.pi * k / VIEWS
        r, n = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0])
        V = np.array([r * x + [0, 0, z] for z in (c["z0"], c["z1"]) for x in (-c["hw"], c["hw"])])
        u0 = c["u"] + k * c["step"]
        U = np.array([(u, v) for v in (c["v0"], c["v1"]) for u in (u0, u0 + c["du"])])
        col = np.array([[0, 0, q / 4, 1]] * 2 + [[1, 0, q / 4, 1]] * 2)
        s.add(V, np.repeat(n[None], 4, 0), U, col, [(0, 1, 3), (0, 3, 2)])
    return s.mesh()


# ------------------------------------------------------------------ files

def webp(path, q, size=None):
    import PIL.Image as PI
    im = PI.open(path)
    if size:
        im = im.resize(size, PI.LANCZOS)
    b = io.BytesIO()
    im.save(b, "WEBP", quality=q, method=6, exact=True)
    return b.getvalue()


def materials(kind, sp, sheet):
    t = sp.get("trans", dict(k=.45, tint=(1.0, 1.0, .55)))
    M = {f"bark_{kind}": {"pbrMetallicRoughness": {"baseColorTexture": {"image": f"bark_{kind}_albedo"}, "metallicFactor": 0, "roughnessFactor": sp["bark"].get("rough", .92)},
                          "normalTexture": {"image": f"bark_{kind}_normal", "scale": 1.0}},
         f"leaves_{kind}": {"pbrMetallicRoughness": {"baseColorTexture": {"image": f"leaves_{kind}_albedo"}, "metallicFactor": 0, "roughnessFactor": sp.get("rough", .55)},
                            "normalTexture": {"image": f"leaves_{kind}_normal", "scale": sp.get("nscale", .8)}, "alphaMode": "MASK", "alphaCutoff": sheet["cutoff"], "doubleSided": True,
                            "extensions": {"KHR_materials_specular": {"specularFactor": sp.get("spec", .35)},
                                           "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": t["k"], "diffuseTransmissionColorFactor": list(t["tint"]),
                                                                                  "diffuseTransmissionColorTexture": {"image": f"leaves_{kind}_albedo"}}}},
         f"impostor_{kind}": {"pbrMetallicRoughness": {"baseColorTexture": {"image": f"impostor_{kind}_albedo"}, "metallicFactor": 0, "roughnessFactor": .85},
                              "normalTexture": {"image": f"impostor_{kind}_normal", "scale": 1.0}, "alphaMode": "MASK", "alphaCutoff": .4,
                              "extensions": {"KHR_materials_specular": {"specularFactor": sp.get("spec", .35)},
                                             "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": t["k"] * .75, "diffuseTransmissionColorFactor": list(t["tint"]),
                                                                                    "diffuseTransmissionColorTexture": {"image": f"impostor_{kind}_albedo"}}}}}
    return M


def build(kind):
    sp = {**SPECIES[kind]}
    kit.reset()
    sheet = L.sheet(sp.get("sheet", kind), sp["leaves"])
    tex = {f"leaves_{kind}_albedo": sheet["albedo"], f"leaves_{kind}_normal": sheet["normal"]}
    for m, p in bark(kind, sp["bark"]).items():
        tex[f"bark_{kind}_{m}"] = str(p)
    fn = BUILDERS[sp.get("build", "broadleaf")]
    trees = []
    for v in range(3):
        lods = fn(kind, sp, v, sheet)
        trees.append(lods)
        for i, l in enumerate(lods):
            p = np.concatenate([m["pos"] for m in l.values()])
            kit.log(f"{kind}.v{v}.l{i}: {K.tri_count(l)} tris", {k.split('_')[0]: len(m['idx']) for k, m in l.items()}, f"h {p[:, 2].max():.2f} w {np.ptp(p[:, 0]):.1f} x {np.ptp(p[:, 1]):.1f}")
    mats = cycles_mats(kind, tex, sheet["cutoff"])
    obs = [to_object(f"{kind}.v{v}.l0", t[0], mats) for v, t in enumerate(trees)]
    if not kit.flag("no-impostor"):
        cells = impostors(kind, obs, mats)
        for t, c in zip(trees, cells):
            t.append({f"impostor_{kind}": impostor_mesh(c)})
        for m in ("albedo", "normal"):
            tex[f"impostor_{kind}_{m}"] = str(L.DIR / f"impostor_{kind}_{m}.png")
    M = materials(kind, sp, sheet)
    used = {m for t in trees for l in t for m in l}
    M = {k: v for k, v in M.items() if k in used}
    img = {}
    for n, p in tex.items():
        if "leaves" in n:
            img[n] = webp(p, 86) if "albedo" in n else webp(p, 80, sp.get("nsize"))
        elif "bark" in n:
            img[n] = webp(p, 80) if "albedo" in n else webp(p, 78)
        else:
            img[n] = webp(p, 84) if "albedo" in n else webp(p, 80)
    nodes = [(f"{kind}.v{v}.l{i}", l) for v, t in enumerate(trees) for i, l in enumerate(t)]
    out = kit.OUT_PROPS / f"{kind}.glb"
    size = K.write_glb(out, nodes, M, img)
    kit.log(f"{kind}.glb {size / 1e6:.2f} MB, textures {sum(map(len, img.values())) / 1e6:.2f} MB", {k: len(b) // 1024 for k, b in img.items()})
    ent = {}
    for v, t in enumerate(trees):
        p = np.concatenate([m["pos"] for m in t[0].values()])
        mn, mx = p.min(0), p.max(0)
        ent[f"{kind}.v{v}"] = {"glb": out.name, "lods": [{"node": f"{kind}.v{v}.l{i}", "tris": K.tri_count(l), "slots": sorted(l), "to": sp.get("to", (45, 120, 2000))[i]} for i, l in enumerate(t)],
                               "size": [round(float(mx[0] - mn[0]), 3), round(float(mx[2] - mn[2]), 3), round(float(mx[1] - mn[1]), 3)],
                               "min": [round(float(-mx[0]), 3), round(float(mn[2]), 3), round(float(-mx[1]), 3)],
                               "max": [round(float(-mn[0]), 3), round(float(mx[2]), 3), round(float(-mn[1]), 3)],
                               "height": sp["H"], "translucency": sp.get("trans", dict(k=.45, tint=(1.0, 1.0, .55)))}
    K.locked_manifest(kit, kit.OUT_PROPS, kind, ent)
    if kit.flag("sheets"):
        sheets(kind, obs, mats)


def sheets(kind, obs, mats):
    """Cycles contact sheet: the three variants at 3 m (trunk and crown), 15 m and 100 m"""
    s = bpy.context.scene
    s.view_settings.view_transform = "AgX"
    s.render.film_transparent = False
    s.cycles.max_bounces = 6
    L.set_pass(mats.values(), "sh")
    kit.world(kit.polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), 1.0, 40)
    g = kit.ground_plane(400)
    for o in obs:
        o.hide_render = True
    H = max(o.dimensions.z for o in obs)
    tmp, lab = [], []
    for v, o in enumerate(obs):
        o.hide_render = False
        for n, tgt, az, el, dist, fov in (("3 m", (0, 0, 2.6), 30, -14, 3, 60), ("3 m", (0, 0, H * .62), 140, -25, 3.6, 60), ("15 m", (0, 0, H * .46), 20 + 60 * v, 0, 15 if H < 12 else H * 1.4, 46),
                                          ("100 m", (0, 0, H / 2), 80, 3, 100, 12)):
            p = kit.WORK / "tmp" / f"{kind}_{len(tmp)}.png"
            (kit.WORK / "tmp").mkdir(exist_ok=True)
            tmp.append(kit.shoot(p, tgt, az, el, dist, fov, (640, 640), 48))
            lab.append(f"{o.name}  {n}")
        o.hide_render = True
    kit.montage(tmp, kit.SHEETS / f"{kind}.png", 4, lab)
    for p in tmp:
        p.unlink()


import trees_palms
BUILDERS = {"broadleaf": build_broadleaf, "feather": trees_palms.build_feather}

if __name__ == "__main__":
    sys.modules["trees"] = sys.modules["__main__"]
    import trees_looks
    want = kit.flag("kinds")
    for k in (want.split(",") if want else {**SPECIES, **trees_looks.SPECIES}):
        (trees_looks.build if k in trees_looks.SPECIES else build)(k)

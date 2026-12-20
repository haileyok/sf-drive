"""What lies round the foot of a tree that stands in a lawn: a low mound of bare soil with fallen leaves, needles or bark, ragged at the edge.

  blender -b -P blender/props/trees_foot.py -- [--sheets]      into the staging folder; then trees_publish.py treefoot

Kind `treefoot`, 8 looks, one file and one material. Origin on the ground at the middle of the stem; put it at the same place as the tree, turned to the
slope of the ground (the tree itself stays upright). Its radius is about 1.0 m at scale 1: use scale = .5 + the tree's height / 16, .6 to 1.7.
The name does not begin with tree_: it must not sway, and the tree shader fades out what is seen from a flat angle.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kit
import trees_kit as K
import trees_leaves as L
import trees_looks as T
import trees_scan as S

SLOT = "treefoot"
PX, METRES = 960, 2.4                                                # one picture and how wide it is on the ground
# what covers the soil: leaves (number, colour), needles, chips, grass from the edge
RINGS = [dict(leaves=60, needles=0, twigs=26, grass=.55, tone="#5d4d3c"), dict(leaves=330, needles=0, twigs=20, grass=.35, tone="#54453a"),
         dict(leaves=14, needles=7000, twigs=46, grass=.30, tone="#5a4938"), dict(leaves=90, needles=900, twigs=60, grass=.75, tone="#66553f", chips=420)]


def paste(rgb, hgt, im, al, x, y, rot, size, tint, lift, shade):
    """a cut-out leaf onto the ground, with a soft shadow under it"""
    from scipy.ndimage import gaussian_filter, rotate, zoom
    f = size / im.shape[0]
    a = rotate(zoom(al, f, order=1), rot, order=1, reshape=True)
    c = np.dstack([rotate(zoom(im[..., j], f, order=1), rot, order=1, reshape=True, mode="nearest") for j in range(3)])
    h, w = a.shape
    x0, y0 = int(x - w / 2), int(y - h / 2)
    if x0 < 6 or y0 < 6 or x0 + w + 6 > rgb.shape[1] or y0 + h + 6 > rgb.shape[0]:
        return
    big = np.pad(a, 5)
    sh = gaussian_filter(big, 1.8)
    s = np.s_[y0 - 5 + 1:y0 - 5 + 1 + h + 10, x0 - 5 + 1:x0 - 5 + 1 + w + 10]
    if sh.shape == rgb[s].shape[:2]:
        rgb[s] *= 1 - shade * sh[..., None]
    s = np.s_[y0:y0 + h, x0:x0 + w]
    a = np.clip(a * 1.3 - .15, 0, 1)
    rgb[s] = rgb[s] * (1 - a[..., None]) + np.clip(c, 0, 1) * tint * a[..., None]
    g = np.mgrid[0:h, 0:w]
    hgt[s] = hgt[s] * (1 - a) + a * (hgt[s].max() + lift + .10 * math.sin(rot) * (g[1] - w / 2) + .10 * math.cos(rot) * (g[0] - h / 2))


def strokes(shape, rng, n, ln, width, colours, lo, hi, curve=.3):
    """many thin bent lines (needles, twigs, chips): colour, coverage"""
    import PIL.Image as PI
    import PIL.ImageDraw as PD
    q = 2
    im = PI.new("RGBA", (shape[1] * q, shape[0] * q), (0, 0, 0, 0))
    d = PD.Draw(im)
    c = np.array(shape) * q / 2
    for _ in range(n):
        r = rng.uniform(lo, hi) ** .6 * c[0]
        a, b = rng.uniform(0, 6.283, 2)
        p = c + r * np.array([math.cos(a), math.sin(a)])
        l = rng.uniform(.5, 1.2) * ln * q
        pts = []
        for i in range(4):
            pts.append(tuple(p))
            p = p + np.array([math.cos(b), math.sin(b)]) * l / 3
            b += rng.normal(0, curve)
        col = np.array(colours[rng.integers(len(colours))]) * rng.uniform(.6, 1.25)
        w = max(1, int(round(width * q * rng.uniform(.7, 1.3))))
        d.line([(x + 1.5 * q, y + 1.5 * q) for x, y in pts], fill=(20, 15, 10, 120), width=w)
        d.line(pts, fill=(*np.clip(col, 0, 255).astype(int).tolist(), 255), width=w)
    a = np.asarray(im.resize((shape[1], shape[0]), PI.LANCZOS)).astype(float) / 255
    return L.srgb2lin(a[..., :3] / np.maximum(a[..., 3:], .02)).clip(0, 1), a[..., 3]


def textures():
    import PIL.Image as PI
    from scipy.ndimage import gaussian_filter
    N = 2048
    rgb, al, hgt, rough = np.zeros((N, N, 3)), np.zeros((N, N)), np.zeros((N, N)), np.full((N, N), .95)
    soil = S._read(kit.polyhaven_tex("brown_mud_03", maps=("diff",), res="2k")["diff"], True)
    weeds = S._read(kit.polyhaven_tex("brown_mud_leaves_01", maps=("diff",), res="2k")["diff"], True)
    rs = lambda a, w: np.dstack([np.asarray(PI.fromarray(a[..., j].astype(np.float32)).resize((w, w), PI.LANCZOS)) for j in range(3)])
    dead = S.leafset("LeafSet011")
    small = []
    for d in dead:                                                   # fallen leaves at 128 px width for the ones that stand up
        c, a = L.dilate(d["rgb"], d["a"], .6, 200), d["a"]
        small.append((c, a))
    y, x = np.mgrid[0:PX, 0:PX]
    u, v = (x + .5) / PX * 2 - 1, (y + .5) / PX * 2 - 1
    r, th = np.hypot(u, v), np.arctan2(v, u)
    for i, k in enumerate(RINGS):
        rng = np.random.default_rng(40 + i)
        base = rs(np.roll(soil, (300 * i, 500 * i), (0, 1)), 1500)[100:100 + PX, 200:200 + PX]
        base = base * (L.srgb2lin(L.hexc(k["tone"])) / base.mean((0, 1))) ** .95
        g = rs(np.roll(weeds, (700 * i, 300 * i), (0, 1)), 1100)[:PX, :PX]
        green = np.clip((g[..., 1] - np.maximum(g[..., 0], g[..., 2])) / g.mean(-1) * 6, 0, 1)
        n1, n2 = S.tile_noise((PX, PX), rng, (4, 4), 6), S.tile_noise((PX, PX), rng, (13, 13), 4)
        im = base * (1 + .28 * n1[..., None]) * (1 - .30 * np.exp(-(r / .30) ** 2))[..., None]        # darker, damp near the stem
        h = gaussian_filter(base.mean(-1), 1.2) / base.mean() * .5 + n2 * .6
        gm = np.clip(green * np.clip((r - .62 + .3 * n1) * 4, 0, 1) * k["grass"] * 1.8, 0, 1)[..., None]
        im = im * (1 - gm) + (g * .45 + g.mean(-1, keepdims=True) * L.srgb2lin(L.hexc("#7c8250")) / L.srgb2lin(L.hexc("#7c8250")).mean() * .55) * .62 * gm
        ppm = PX / METRES
        if k.get("chips"):
            c, a = strokes((PX, PX), rng, k["chips"], .05 * ppm, 5, [(150, 118, 84), (116, 88, 62), (176, 148, 112)], 0, .95, .1)
            im, h = im * (1 - a[..., None]) + c * a[..., None], h + a * 1.4
        if k["needles"]:
            c, a = strokes((PX, PX), rng, k["needles"], .10 * ppm, 1.1, [(142, 98, 58), (118, 78, 48), (166, 122, 78), (96, 70, 48)], 0, .97, .12)
            im, h = im * (1 - a[..., None]) + c * a[..., None], h + a * .8
        c, a = strokes((PX, PX), rng, k["twigs"], .20 * ppm, 2.2, [(98, 82, 66), (74, 60, 48), (124, 108, 90)], 0, .95)
        im, h = im * (1 - a[..., None]) + c * a[..., None], h + a * 1.6
        for _ in range(k["leaves"]):
            c, a = small[int(rng.integers(len(small)))]
            rr, t = rng.uniform(.05, .95) ** .7 * PX / 2, rng.uniform(0, 6.283)
            dry = rng.random()
            tint = np.array([1, 1, 1]) * rng.uniform(.55, 1.05) * (np.array([1, .92, .8]) if dry < .6 else np.array([.72, .95, .55]) if dry > .88 else 1)
            paste(im, h, c, a, PX / 2 + rr * math.cos(t), PX / 2 + rr * math.sin(t), rng.uniform(0, 360), rng.uniform(.045, .085) * ppm, tint, .8, .55)
        edge = .80 + .07 * np.sin(th * 2 + i) + .05 * np.sin(th * 5 + 2 * i) + .16 * n1 + .10 * n2
        a = np.clip((edge - r) * 5 + .42 + .45 * n2, 0, 1) * (r < .985)
        X, Y = (i % 2) * PX, (i // 2) * PX
        s = np.s_[Y:Y + PX, X:X + PX]
        rgb[s], al[s], hgt[s] = im, a, h
    lw, lh = 128, 320                                                # single leaves down the right side
    cells = []
    for j, (c, a) in enumerate(small[:6]):
        im = np.asarray(PI.fromarray((np.clip(np.dstack([L.lin2srgb(np.clip(c, 0, 1)), a]), 0, 1) * 255).astype(np.uint8), "RGBA").resize((lw - 8, lh - 8), PI.LANCZOS)).astype(float) / 255
        s = np.s_[j * lh + 4:(j + 1) * lh - 4, 2 * PX + 4:2 * PX + lw - 4]
        rgb[s], al[s] = L.srgb2lin(im[..., :3]) * .85, im[..., 3]
        cells.append([(2 * PX + 4) / N, 1 - ((j + 1) * lh - 4) / N, (2 * PX + lw - 4) / N, 1 - (j * lh + 4) / N, a.shape[1] / a.shape[0]])
    rgb = L.dilate(rgb, al, .4, 60)
    gy, gx = np.gradient(hgt)
    nr = K.unit(np.dstack([-gx * 1.1, gy * 1.1, np.ones((N, N))])) * .5 + .5
    L.save(SLOT, rgb, al, nr)
    cav = np.clip(.75 + .25 * (hgt - gaussian_filter(hgt, 6)), .35, 1)
    PI.fromarray((np.dstack([cav, rough, 0 * rough]) * 255 + .5).astype(np.uint8)).save(L.DIR / f"{SLOT}_orm.png")
    return cells


def ring(i, rng, rad, seg, rings, cells, litter):
    """the mound and, near the camera, leaves that lie on it"""
    s = K.Soup()
    ph = rng.uniform(0, 6.283, 3)
    out = lambda r: np.clip(r / rad, 0, 1)                            # the rim dips under the grass, or it floats where the lawn is uneven
    z = lambda r, a: .012 + .052 * (1 - out(r) ** 1.5) - .030 * out(r) ** 5 + .010 * np.sin(a * 3 + ph[0]) * np.sin(out(r) * 5) + .006 * np.sin(a * 7 + ph[1] + r * 9)
    a = np.arange(seg) / seg * 2 * np.pi
    rr = np.linspace(0, 1, rings + 1)[1:] * rad
    V = [[0, 0, float(z(np.array(0.), 0.))]] + [[r * math.cos(b), r * math.sin(b), float(z(r, b))] for r in rr for b in a]
    V = np.array(V)
    rot = rng.uniform(0, 6.283)
    c, q = math.cos(rot), math.sin(rot)
    uv = np.stack([V[:, 0] * c - V[:, 1] * q, V[:, 0] * q + V[:, 1] * c], 1) / (rad * 2.04) + .5
    X, Y = (i % 2) * PX, (i // 2) * PX
    uv = np.stack([(X + uv[:, 0] * PX) / 2048, 1 - (Y + (1 - uv[:, 1]) * PX) / 2048], 1)
    F = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
    for j in range(rings - 1):
        for k in range(seg):
            p, p1, o, o1 = 1 + j * seg + k, 1 + j * seg + (k + 1) % seg, 1 + (j + 1) * seg + k, 1 + (j + 1) * seg + (k + 1) % seg
            F += [(p, o, o1), (p, o1, p1)]
    F = np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    s.add(V, K.unit(n), uv, np.ones((len(V), 4)), F)
    for _ in range(litter):
        r, b = rad * rng.uniform(.12, 1.02) ** .75, rng.uniform(0, 6.283)
        u0, v0, u1, v1, asp = cells[int(rng.integers(len(cells)))]
        ln = rng.uniform(.045, .085)
        w = ln * asp * .5
        d = np.array([math.cos(q := rng.uniform(0, 6.283)), math.sin(q), rng.normal(.0, .22)])
        d /= np.linalg.norm(d)
        x = K.unit(np.cross(d, [0, 0, 1]) + np.array([0, 0, rng.normal(0, .25)]))
        n = np.cross(x, d)
        fold, curl = rng.uniform(.1, .5) * rng.choice([-1, 1]), rng.uniform(-.5, .9)
        p = np.array([r * math.cos(b), r * math.sin(b), float(z(r, b)) + rng.uniform(.006, .016)])
        P, U = [], []
        for t in (-.5, 0, .5):
            lift = curl * (t * t) * ln
            for e in (-1, 0, 1):
                P.append(p + d * t * ln + x * e * w * (1 - .25 * abs(t)) + n * (abs(e) * w * math.sin(fold) + lift))
                U.append([u0 + (u1 - u0) * (e + 1) / 2, v0 + (v1 - v0) * (t + .5)])
        F = [(j * 3 + k, j * 3 + k + 1, j * 3 + k + 4) for j in range(2) for k in range(2)] + [(j * 3 + k, j * 3 + k + 4, j * 3 + k + 3) for j in range(2) for k in range(2)]
        s.add(P, np.tile(K.unit(n * np.sign(n[2] + 1e-9) + [0, 0, .6]), (9, 1)), U, np.ones((9, 4)), F)
    return {SLOT: s.mesh()}


def build():
    import trees as TT
    if kit.flag("sheets"):
        kit.reset()
    else:                                                            # nothing here needs the graphics card but the picture sheet
        bpy.ops.wm.read_factory_settings(use_empty=True)
    cells = textures()
    nodes, ent, look0 = [], {}, []
    for n in range(8):
        i, k = n % 4, RINGS[n % 4]
        rad = (1.0, .92, 1.12, 1.0, 1.22, 1.08, .86, 1.15)[n]
        litter = min(120, 25 + k["leaves"] // 3)
        l0, l1 = ring(i, np.random.default_rng(90 + n), rad, 30, 6, cells, litter), ring(i, np.random.default_rng(90 + n), rad, 12, 2, cells, 0)
        key = f"{SLOT}.v{n}"
        nodes += [(f"{key}.l0", l0), (f"{key}.l1", l1)]
        look0.append(l0)
        ent[key] = dict(glb=f"{SLOT}.glb", lods=[dict(node=f"{key}.l{q}", tris=K.tri_count(l), slots=[SLOT], to=t) for q, (l, t) in enumerate(((l0, 18), (l1, 170)))], **T.bounds(l0), radius=rad)
        kit.log(key, "tris", K.tri_count(l0), K.tri_count(l1))
    out = TT.TMP / "stage"
    (out / "tex").mkdir(parents=True, exist_ok=True)
    size = K.write_glb(out / f"{SLOT}.glb", nodes, {SLOT: {"pbrMetallicRoughness": {}}}, {})
    J, tot = {}, 0
    for m, k, q in (("albedo", "color", 86), ("normal", "normal", 82), ("orm", "orm", 78)):
        b = TT.webp(L.DIR / f"{SLOT}_{m}.png", q, (1024, 1024) if m == "orm" else None)
        f = f"tex/{SLOT}_{'c' if m == 'albedo' else 'n' if m == 'normal' else 'orm'}.webp"
        (out / f).write_bytes(b)
        J[k], tot = f, tot + len(b)
    T.fragment(out, SLOT, ent, 8, {SLOT: dict(**J, cutoff=.42, twoSided=True)})
    kit.log(f"{SLOT}: {size / 1e6:.2f} MB, textures {tot / 1e6:.2f} MB")
    if kit.flag("sheets"):
        M = {SLOT: dict(files={"c": str(L.DIR / f"{SLOT}_albedo.png"), "n": str(L.DIR / f"{SLOT}_normal.png"), "orm": str(L.DIR / f"{SLOT}_orm.png")}, cutoff=.42)}
        mats = T.cycles_mats(M)
        L.set_pass(mats.values(), "sh")
        kit.world(kit.polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), 1.0, 40)
        kit.ground_plane(60)
        tmp = []
        (kit.WORK / "tmp").mkdir(exist_ok=True)
        for n, l in enumerate(look0):
            o = T.to_object(f"foot{n}", l, mats)
            tmp.append(kit.shoot(kit.WORK / "tmp" / f"foot_{n}.png", (0, 0, .05), 25, 32, 3.0, 45, (700, 500), 48))
            o.hide_render = True
        kit.montage(tmp, kit.SHEETS / f"{SLOT}.png", 4, [f"{SLOT}.v{n}" for n in range(8)])


if __name__ == "__main__":
    build()

"""Scanned parts for the trees: single leaves and dead twigs cut out of Poly Haven's tree scans (CC0), bark tiles, soil.

The generator (trees_grow.py) puts them on its own skeletons. sheet(name, spec) models shoots with scanned leaves on them and
renders each into one cell of a 2K atlas: albedo with a little contact shade, view-space normals, occlusion/roughness, alpha.

Cell types: "top"   a whorl of leaves seen along the shoot's axis (mapped onto a shallow umbrella),
            "fan"   a third of a whorl, leaves that spread from (0, 0) upwards,
            "side"  a leafy twig that grows along +Y from (0, 0),
            "dead"  a bare twig, the scan's own picture,
            "mass"  a whole clump of whorls, for LOD1.
"""
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np

import kit
import trees_leaves as L

unit = L.unit
PH = kit.SCRATCH / "raw/ph"
ACG = kit.SCRATCH / "raw/acg_leaf/x"
DIR = L.DIR


# ------------------------------------------------------------------ cutting leaves out of the scans

def _file(name, prefix, m):
    c = sorted(p for p in (PH / name / "textures").iterdir() if p.name.startswith(f"{prefix}{m}_"))
    return c[0]


def _read(path, srgb=False):
    if path.suffix == ".exr":
        im = bpy.data.images.load(str(path))
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        return a.reshape(h, w, 4)[::-1, :, :3].astype(float)
    import PIL.Image as PI
    im = PI.open(path)
    a = np.asarray(im.convert("L" if im.mode in ("L", "I;16", "1") else "RGB")).astype(float) / 255
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    return L.srgb2lin(a) if srgb else a


# parts of the scans' atlases: (x, y, w, h) in pixels of the 2K pictures, tip up unless `turn` says otherwise
LEAVES = {
    "island": dict(scan="island_tree_01", prefix="island_tree_01_leaves_", boxes=[(337, 41, 354, 762), (33, 42, 265, 780), (1421, 43, 250, 805), (739, 68, 250, 672), (1059, 101, 271, 643),
                                                                                  (444, 1188, 283, 860), (865, 1238, 285, 810), (35, 1289, 338, 759)]),
}
# leaf sets of ambientCG (CC0): the leaves are found in the opacity map and turned tip up
for k, v in dict(maple="LeafSet010", hornbeam="LeafSet014", oblong="LeafSet022", sickle="LeafSet013", beech="LeafSet024", serrate="LeafSet001").items():
    LEAVES[k] = dict(acg=v)
LEAVES["spray"] = dict(acg="LeafSet019", spray=True)               # flat sprays of a cypress, tips to the left in the picture
for k in ("ginkgo", "brush", "comb"):
    LEAVES[k] = dict(drawn=k)                                       # no free scan of these: drawn below
TURN = {("LeafSet010", 1): 101, ("LeafSet014", 5): 180}              # degrees clockwise, where the stalk misleads leafset()
TWIGS = dict(scan="searsia_burchellii", prefix="searsia_burchellii_", boxes=[(45, 774, 437, 1017), (569, 1070, 373, 946), (1040, 570, 160, 420)])


def leafset(name):
    """[{rgb, a, n, r}] of an ambientCG leaf set, tip up, without the stalks (the generator draws its own)"""
    from scipy.ndimage import binary_opening, find_objects, label, rotate
    if name in _maps:
        return _maps[name]
    d = ACG / name
    f = lambda m: next(iter(d.glob(f"{name}_2K-JPG_{m}.jpg")))
    rgb, a, nr, r = _read(f("Color"), True), _read(f("Opacity"))[..., 0], _read(f("NormalGL")), _read(f("Roughness"))[..., 0]
    lb, _ = label(a > .5)
    out = []
    for i, sl in enumerate(find_objects(lb)):
        if (lb[sl] == i + 1).sum() < 8000:
            continue
        pad = 12
        q = tuple(slice(max(0, b.start - pad), b.stop + pad) for b in sl)
        own = lb[q] == i + 1
        blade = binary_opening(own, iterations=11)
        k, m = label(blade)
        if m > 1:
            blade = k == 1 + np.bincount(k.ravel())[1:].argmax()
        ys, xs = np.nonzero(blade)
        c = np.array([xs.mean(), ys.mean()])
        st = own & ~binary_opening(own, iterations=11)
        k, m = label(st)
        e, v = np.linalg.eigh(np.cov(np.stack([xs, ys])))
        ax, long = v[:, 1], e[1] > 1.5 * e[0]
        best, foot = 0, None
        for j in range(1, m + 1):                                  # the stalk is the thin piece that reaches farthest out
            y, x = np.nonzero(k == j)
            if len(x) > 60:
                reach = np.hypot(x - c[0], y - c[1]).max() * len(x) ** .25
                if reach > best:
                    best, foot = reach, np.array([x.mean(), y.mean()]) - c
        if foot is not None and not long:
            ax = -foot / np.linalg.norm(foot)
        elif foot is not None and abs(foot @ ax) / np.linalg.norm(foot) > .75:
            ax = ax * (-1 if foot @ ax > 0 else 1)
        else:                                                       # no stalk in the picture: the leaf is broader near its base
            t = (np.stack([xs, ys], 1) - c) @ ax
            ax = ax * (1 if (t ** 3).mean() > 0 else -1)
        t = math.degrees(math.atan2(ax[0], -ax[1])) - TURN.get((name, len(out)), 0)      # clockwise from straight up
        al = a[q] * binary_opening(blade, iterations=2)
        turn = lambda x, fill: rotate(x, t, order=1, reshape=True, mode="constant", cval=fill)
        o = {"a": np.clip(turn(al, 0), 0, 1), "r": turn(r[q], .5), "rgb": np.dstack([turn(rgb[q][..., j], 0) for j in range(3)]), "n": np.dstack([turn(nr[q][..., j], .5 + .5 * (j == 2)) for j in range(3)])}
        w, u = math.cos(math.radians(t)), math.sin(math.radians(t))
        x, y = o["n"][..., 0] * 2 - 1, o["n"][..., 1] * 2 - 1
        o["n"][..., 0], o["n"][..., 1] = (x * w - y * u) * .5 + .5, (x * u + y * w) * .5 + .5
        ys, xs = np.nonzero(o["a"] > .5)
        out.append({k: v[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy() for k, v in o.items()})
    _maps[name] = out
    return out


def parts(src):
    return drawn(src["drawn"]) if "drawn" in src else sprays(src["acg"]) if src.get("spray") else leafset(src["acg"]) if "acg" in src else src["boxes"]


def sprays(name):
    """whole sprays of a conifer scan with all their gaps, tip up"""
    from scipy.ndimage import binary_dilation, find_objects, label
    if name in _maps:
        return _maps[name]
    f = lambda m: next(iter((ACG / name).glob(f"{name}_2K-JPG_{m}.jpg")))
    rgb, a, nr, r = _read(f("Color"), True), _read(f("Opacity"))[..., 0], _read(f("NormalGL")), _read(f("Roughness"))[..., 0]
    lb, _ = label(binary_dilation(a > .4, iterations=6))
    out = []
    for i, sl in enumerate(find_objects(lb)):
        if (lb[sl] == i + 1).sum() < 40000:
            continue
        al = a[sl] * (lb[sl] == i + 1)
        o = {k: np.rot90(v, -1).copy() for k, v in dict(rgb=rgb[sl], a=al, n=nr[sl], r=r[sl]).items()}
        n = o["n"].copy()
        o["n"][..., 0], o["n"][..., 1] = n[..., 1], 1 - n[..., 0]
        out.append(o)
    _maps[name] = out
    return out


def drawn(kind):
    """leaves without a free scan: ginkgo fans, needle brushes of a pine, combs of flat needles (redwood, yew). Colour is only light and dark; the species gives the hue"""
    import PIL.Image as PI
    import PIL.ImageDraw as PD
    from scipy.ndimage import gaussian_filter
    if kind in _maps:
        return _maps[kind]
    rng = np.random.default_rng(77)
    out = []
    if kind == "ginkgo":
        for i in range(5):
            W, H = 900, 720
            y, x = np.mgrid[0:H, 0:W]
            dx, dy = (x - W / 2) / 420, (H - 30 - y) / 640             # 0,0 = where the stalk joins
            r, t = np.hypot(dx * .92, dy), np.arctan2(dx, np.maximum(dy, 1e-3))
            half = rng.uniform(1.0, 1.25)
            S1 = lambda q, n: sum(rng.normal(0, 1) / (k + 1) * np.sin(q * (3 + 4 * k) + rng.uniform(0, 6.3)) for k in range(n))
            rim = .90 + .035 * S1(t, 5) - .06 * np.abs(t / half) ** 3
            notch = rng.uniform(.15, .55) * np.exp(-(np.abs(t - rng.normal(0, .06)) / rng.uniform(.035, .09)) ** 1.2)
            side = half * (.35 + .65 * np.clip(r / .5, 0, 1) ** .55)
            a = np.clip((rim - notch - r) * 90, 0, 1) * np.clip((side - np.abs(t)) * 60 * np.maximum(r, .05), 0, 1) * (dy > 0)
            ve = .5 + .5 * np.sin(t * 95 + .5 * np.sin(t * 13))
            g = .30 * (1 + .16 * ve * np.clip(r * 2, 0, 1)) * (1 + .10 * gaussian_filter(rng.normal(0, 1, (H, W)), 22) * 40)
            hgt = ve * 1.6 + 5 * np.sin(t * 6 + i) * r
            out.append((a, np.clip(g, .1, .6), hgt))
    else:
        for i in range(6):
            W, H, q = (640, 900, 2) if kind == "brush" else (420, 1000, 2)
            im, dp = PI.new("L", (W * q, H * q), 0), PI.new("L", (W * q, H * q), 0)
            d, e = PD.Draw(im), PD.Draw(dp)
            px = H / (.20 if kind == "brush" else .16)                  # pixels per metre of the real thing
            items = []
            if kind == "brush":                                         # needles 9 to 14 cm, in threes, along the last 7 cm of the shoot
                for _ in range(210):
                    s_ = rng.random() ** .8
                    y0 = H - 12 - s_ * .075 * px
                    a = rng.normal(0, .55 - .25 * s_)
                    items.append((W / 2 + rng.normal(0, 3), y0, a, rng.uniform(.085, .135) * px * (.75 + .25 * math.cos(a)), rng.normal(0, .25), rng.uniform(.0011, .0016) * px))
            else:                                                       # needles 1.2 to 2 cm in two rows
                n = 62
                for k in range(n):
                    for sd in (-1, 1):
                        t = k / n
                        items.append((W / 2, H - 14 - t * .135 * px, sd * (1.12 - .45 * t + rng.normal(0, .06)), rng.uniform(.013, .019) * px * math.sin(math.pi * (.16 + .80 * t)) ** .5, -sd * .18, .0018 * px))
            wood = [(W / 2 + 5 * math.sin(t * 5 + i), H - 4 - t * (.09 if kind == "brush" else .145) * px) for t in np.linspace(0, 1, 12)]
            d.line([(x * q, y * q) for x, y in wood], fill=90, width=int((.0035 if kind == "brush" else .0016) * px * q))
            e.line([(x * q, y * q) for x, y in wood], fill=120, width=int((.0035 if kind == "brush" else .0016) * px * q))
            for j, (x, y, a, ln, c, w) in enumerate(items):
                P = []
                for t in np.linspace(0, 1, 7):
                    P.append((x * q, y * q))
                    x, y = x + math.sin(a) * ln / 6, y - math.cos(a) * ln / 6
                    a += c / 6
                lum = int(rng.uniform(100, 215) * (.62 + .38 * j / len(items)))
                d.line(P, fill=lum, width=max(2, int(w * q)), joint="curve")
                e.line(P, fill=int(60 + 190 * j / len(items)), width=max(2, int(w * q)))
            g, h_ = (np.asarray(v.resize((W, H), PI.LANCZOS)).astype(float) / 255 for v in (im, dp))
            cov = np.asarray(im.point(lambda v: 255 if v else 0).resize((W, H), PI.LANCZOS)).astype(float) / 255
            out.append((cov, g / np.maximum(cov, .15) * .45, h_ * 14))
    res = []
    for a, g, h in out:
        gy, gx = np.gradient(gaussian_filter(h, .8))
        n = unit(np.dstack([-gx, gy, np.ones(a.shape)])) * .5 + .5
        ys, xs = np.nonzero(a > .4)
        sl = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        res.append(dict(rgb=np.repeat(g[sl][..., None], 3, 2), a=a[sl], n=n[sl], r=np.full(a.shape, .5)[sl]))
    _maps[kind] = res
    return res


def cut(src, i, size=None):
    """one part of a scan as arrays: rgb (linear), a, n, r; and its width over its height"""
    import PIL.Image as PI
    from scipy.ndimage import binary_opening, label
    if "scan" not in src:
        return _finish(dict(parts(src)[i]), size)
    key = src["scan"] + src["prefix"]
    if key not in _maps:
        _maps[key] = {"rgb": _read(_file(src["scan"], src["prefix"], "diff"), True), "a": _read(_file(src["scan"], src["prefix"], "alpha"))[..., 0],
                      "n": _read(_file(src["scan"], src["prefix"], "nor_gl")), "r": _read(_file(src["scan"], src["prefix"], "rough"))[..., 0]}
    m = _maps[key]
    x, y, w, h = src["boxes"][i]
    out = {k: v[y:y + h, x:x + w].copy() for k, v in m.items()}
    ok = out["a"] > .5
    if src.get("clean", True):                                     # keep the biggest piece only: stray slivers of the unwrap go
        lb, n = label(binary_opening(ok, iterations=3))
        if n:
            big = lb == 1 + np.bincount(lb.ravel())[1:].argmax()
            from scipy.ndimage import binary_dilation
            out["a"] = out["a"] * binary_dilation(big, iterations=4)
    return _finish(out, size)


def _finish(out, size):
    import PIL.Image as PI
    asp = out["a"].shape[1] / out["a"].shape[0]
    out["rgb"] = L.dilate(out["rgb"], out["a"], .6, 400)
    out["n"] = L.dilate(out["n"], out["a"], .6, 400)
    if size:
        for k, v in out.items():
            v = np.clip(v, 0, 1)
            ch = [v] if v.ndim == 2 else [v[..., j] for j in range(3)]
            ch = [np.asarray(PI.fromarray(c.astype(np.float32)).resize(size, PI.LANCZOS)) for c in ch]
            out[k] = np.clip(ch[0] if v.ndim == 2 else np.dstack(ch), 0, 1)
    out["asp"] = asp
    return out


_maps = {}


def leaf_atlas(name, sp):
    """the leaves of one species side by side, recoloured: row 0 the upper sides, row 1 the lower sides. Keeps the scan's veins, blotches and bites."""
    from scipy.ndimage import minimum_filter
    src = LEAVES[sp["source"]]
    pick = sp.get("pick", list(range(len(parts(src)))))
    w, h = 256, 768
    n = len(pick)
    A = {"rgb": np.zeros((2 * h, n * w, 3)), "a": np.zeros((2 * h, n * w)), "n": np.zeros((2 * h, n * w, 3)) + [.5, .5, 1], "r": np.zeros((2 * h, n * w)) + .5}
    asp = []
    for j, i in enumerate(pick):
        c = cut(src, i, (w - 12, h - 12))
        if not (src.get("spray") or "drawn" in src):
            c["a"] = minimum_filter(c["a"], 5)                         # the cut-outs have a pale rim
        c["rgb"] = L.dilate(c["rgb"], c["a"], .9, 400)
        asp.append(c["asp"])
        ok = c["a"] > .5
        g = c["rgb"] @ [.2126, .7152, .0722]
        gm = float(np.median(g[ok]))
        det = np.clip(g / gm, .25, 4)[..., None]
        own = c["rgb"] / np.maximum(c["rgb"][ok].mean(0), 1e-4)       # the blotches' own hue
        for row, side in enumerate(("front", "back")):
            t = L.srgb2lin(L.hexc(sp[side]))
            vein = L.srgb2lin(L.hexc(sp.get("vein", sp[side])))
            k = np.clip((det - 1.45) / 1.1, 0, 1)                       # the pale midrib and veins
            col = (t * (1 - k) + vein * k) * det ** sp.get("contrast", .5) * np.clip(own, .5, 2) ** sp.get("blotch", .2)
            if row:
                col = t * det ** .45 * np.clip(own, .5, 2) ** .15
            x0, y0 = j * w + 6, row * h + 6
            sl = np.s_[y0:y0 + h - 12, x0:x0 + w - 12]
            A["rgb"][sl], A["a"][sl], A["r"][sl] = col, c["a"], np.clip(c["r"] * sp.get("rough", 1.0) + (.22 if row else 0), .2, .95)
            nn = c["n"] * 2 - 1
            nn[..., :2] *= sp.get("nstr", 1.2) * (.7 if row else 1)
            A["n"][sl] = unit(nn) * .5 + .5
    import PIL.Image as PI
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    PI.fromarray(to8(np.dstack([L.lin2srgb(A["rgb"]), A["a"]])), "RGBA").save(DIR / f"_{name}_leaf_c.png")
    PI.fromarray(to8(A["n"])).save(DIR / f"_{name}_leaf_n.png")
    PI.fromarray(to8(A["r"])).save(DIR / f"_{name}_leaf_r.png")
    return n, asp


# ------------------------------------------------------------------ leaf geometry

class Shoot(L.Twig):
    """leaves and stems of one cell. var = (hue jitter, young 0..1, old 0..1)"""

    def __init__(self, sp, rng, n, asp):
        super().__init__(sp, rng)
        self.nleaf, self.asp = n, asp

    def blade(self, p, d, up, size, young=0.0, old=0.0, curl=None, pick=None):
        """a scanned leaf: base p, direction d, upper side `up`"""
        rng, sp = self.rng, self.sp
        nu, nv = 5, 11
        i = int(rng.choice(self.nleaf, p=sp.get("odds"))) if pick is None else pick
        d = unit(d)
        n = unit(np.asarray(up, float) - d * np.dot(up, d))
        x = np.cross(d, n)
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        wd = self.asp[i] * sp.get("wide", 1.0) * (1 - .15 * young) * rng.uniform(.85, 1.12)
        s = (u - .5) * 2
        fold = math.radians(sp.get("fold", 12) * rng.uniform(.5, 1.5) + 14 * young)
        wv = sp.get("wave", .0) * rng.uniform(.6, 1.4)
        f = rng.uniform(2.0, 3.4)
        ph = rng.uniform(0, 6.28, 2)
        lx = s * wd * .5 * math.cos(fold)
        lz = np.abs(s) * wd * .5 * math.sin(fold) + wv * np.abs(s) ** 1.6 * np.sin(v * f * 6.283 + np.where(s > 0, ph[0], ph[1])) * np.sin(np.pi * np.clip(v, 0, 1)) ** .6
        c = curl if curl is not None else sp.get("curl", .5) * rng.uniform(.3, 1.6)
        a = c * v                                                      # the blade bends down towards the tip
        by, bz = np.cumsum(np.cos(a), 0) / nv - 1 / nv, -(np.cumsum(np.sin(a), 0) / nv)
        ty, tz = -np.sin(a), np.cos(a)
        P = p + (lx[..., None] * x + (by - lz * ty)[..., None] * d + (bz + lz * tz)[..., None] * n) * size
        tw = rng.normal(0, .12)
        P = P + (np.sin(tw * v) * s * wd * .5 * size)[..., None] * n
        U = np.stack([(i + (6 + u * (256 - 12)) / 256) / self.nleaf, v], -1)
        U[..., 1] = .5 + (6 + v * (768 - 12)) / 768 / 2                  # row 0 is the top half of the picture; the lower sides are 0.5 below
        k = np.arange(nu * nv).reshape(nv, nu)
        F = [(k[b, q], k[b, q + 1], k[b + 1, q + 1], k[b + 1, q]) for b in range(nv - 1) for q in range(nu - 1)]
        self.add(P.reshape(-1, 3), F, U.reshape(-1, 2), (float(np.clip(rng.normal(), -1.5, 1.4)), young, old), 1)

    def whorl(self, p, axis, sp, young=0.0, old=0.0, n=None, size=None, spread=None, flat=0.0):
        """the crowded leaves at the end of a shoot"""
        rng = self.rng
        a = unit(axis)
        x = unit(np.cross(a, [.31, .95, .1]))
        y = np.cross(a, x)
        n = n or int(rng.integers(*sp.get("whorl", (9, 14))))
        ln = size or sp["len"] * rng.uniform(.88, 1.12)
        az = rng.uniform(0, 6.28)
        for i in range(n):
            t = i / max(n - 1, 1)                                      # 0 = outermost and oldest, 1 = the bud
            az += 2.39996 + rng.normal(0, .42)
            tilt = math.radians(np.interp(t, [0, .5, 1], sp.get("tilt", (-22, 8, 55))) + rng.normal(0, 16))
            r = x * math.cos(az) + y * math.sin(az)
            d = r * math.cos(tilt) + a * math.sin(tilt)
            up = a * math.cos(tilt) - r * math.sin(tilt)
            s = ln * np.interp(t, [0, .25, 1], (1.0, 1.0, .45)) * rng.uniform(.62, 1.15)
            q = np.asarray(p) - a * (1 - t) * ln * .22 + r * .002
            yg = float(np.clip(young * (.55 + .6 * t) + (.35 * t ** 3 if young < .1 else 0), 0, 1))
            od = old * rng.random() ** 1.5 * (1 if t < .6 else 0)
            self.blade(q, d, up, s, yg, float(od), curl=rng.uniform(.25, .95) * sp.get("curl", .5) * 1.6 * (1 - .5 * t))
        self.stem([np.asarray(p) - a * ln * .5, np.asarray(p) - a * ln * .2, p], [.0021, .0019, .0014], .75 * young)

    def berries(self, p, axis, n, r, at=None):
        """small round seed capsules (material 2); `at`: exactly there"""
        rng = self.rng
        a = unit(axis)
        for _ in range(n):
            d = unit(a + rng.normal(0, .75, 3))
            c = np.asarray(p) + d * r * rng.uniform(2.0, 3.6) if at is None else np.asarray(at, float)
            rr = r * rng.uniform(.8, 1.15)
            if self.sp.get("tuft"):                                 # a flower that is all stamens
                e = unit(rng.normal(size=(self.sp["tuft"], 3)) + [0, .5, .8])
                q = np.cross(e, unit(rng.normal(size=e.shape))) * .0009
                V = np.stack([c - q, c + q, c + e * rr * rng.uniform(.75, 1.1, (len(e), 1))], 1).reshape(-1, 3)
                self.add(V, [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(len(e))], np.zeros((len(V), 2)), (rng.normal(), 0, 0), 2)
                continue
            m, k = 10, 7
            th, fi = np.meshgrid(np.arange(m) / m * 6.283, np.linspace(0, np.pi, k))
            V = c + rr * np.stack([np.sin(fi) * np.cos(th), np.sin(fi) * np.sin(th), np.cos(fi) * 1.08], -1)
            i = np.arange(m * k).reshape(k, m)
            F = [(i[b, q], i[b + 1, q], i[b + 1, (q + 1) % m], i[b, (q + 1) % m]) for b in range(k - 1) for q in range(m)]
            self.add(V.reshape(-1, 3), F, np.zeros((m * k, 2)), (rng.normal(), 0, 0), 2)
            self.stem([p, (np.asarray(p) + c) / 2, c], [.0011, .0009, .0009], .6)


# ------------------------------------------------------------------ one picture per cell

def top_cell(tw, c, sp, rng):
    tw.whorl((0, 0, 0), (rng.normal(0, .07), rng.normal(0, .07), 1), sp, c.get("young", 0), c.get("old", 0), n=c.get("n"))
    if c.get("fruit"):
        tw.berries((0, 0, .004), (0, 0, 1), c["fruit"], .0062)


def sprig(tw, c, sp, rng, p, d0, n, lg, size=1.0, buds=True):
    """a shoot of `lg` metres with leaves on stalks in turn left and right; the tip leaves are smaller. Returns its points"""
    yg, od, lo = c.get("young", 0), c.get("old", 0), sp.get("loosen", 1.0)      # loosen: above 1 the leaves don't lie in two neat rows
    P, T = tw.shoot(p, d0, lg, bend=.3, seg=4, r0=.0024, r1=.0014, wig=.1)
    sd = rng.choice([-1, 1])
    for i in range(n):
        t = i / max(n - 1, 1)                                       # 0 = the lowest leaf, wide open; 1 = the tip
        sd = -sd
        k = min(int(t * (len(P) - 1) + .5), len(P) - 1)
        a = math.radians(np.interp(t, [0, .8, 1], sp.get("open", (80, 34, 6))) + rng.normal(0, 11 * lo))
        q, f = P[k], unit(T[k])
        st = sp["len"] * sp.get("stalk", .13) * rng.uniform(.6, 1.3) * size
        d = unit(f * math.cos(a) + L.side_of(f, sd) * math.sin(a) + np.array([0, 0, rng.normal(.05, .26 * lo)]))
        ln = sp["len"] * rng.uniform(1 - .3 * lo, 1.12) * (1 - .22 * t) * size
        up = (rng.normal(0, .46 * lo), rng.normal(0, .22 * lo), 1)
        droop = np.array([0, 0, -sp.get("droop", 0) * st])
        tw.stem([q, q + d * st * .6 + droop * .3, q + d * st * 1.15 + droop], [.0011, .0009, .0008], .4)
        tw.blade(q + d * st * .9 + droop + [0, 0, .004 * rng.normal()], unit(d + droop / max(st, 1e-4) * .5), up, ln, float(np.clip(yg + rng.normal(0, .15) * (yg > 0), 0, 1)), float(od * rng.random() ** 1.3), curl=rng.uniform(.1, 1.1) * sp.get("curl", .5) * 1.5)
    if buds:
        for i in range(int(rng.integers(1, 4))):                      # the bud's small leaves
            t = math.radians(rng.uniform(-38, 38))
            f = unit(T[-1])
            tw.blade(P[-1], unit(f * math.cos(t) + L.side_of(f, 1) * math.sin(t) + np.array([0, 0, .35])), (0, 0, 1), sp["len"] * rng.uniform(.30, .5) * size, min(1, yg + .35), 0)
    return P


def fan_cell(tw, c, sp, rng):
    """a third of a whorl: the end of a shoot with leaves on one side of it. Three of them in different planes make a whorl with depth.
    The leaves sit along `crowd` metres of stem on stalks: from one single point they would read as one lobed leaf"""
    n = c.get("n") or int(rng.integers(*sp.get("fan", (4, 7))))
    P = sprig(tw, c, sp, rng, (0, -.004, 0), (rng.normal(0, .12), 1, 0), n, sp.get("crowd", .055))
    if c.get("fruit") and sp.get("ball"):                             # seed balls on long threads
        for k in range(int(rng.integers(1, 3))):
            d = unit(np.array([rng.normal(0, .8), .7, .3]))
            q = P[-2] + d * rng.uniform(.05, .09)
            tw.stem([P[-2], (P[-2] + q) / 2 + [.004, 0, .004], q], [.0012, .0009, .0009], .2)
            tw.berries(q, (0, 0, 1), 1, sp["ball"], at=q)
    elif c.get("fruit"):
        tw.berries(P[len(P) // 2] + [0, 0, .006], (0, .3, 1), c["fruit"], .0062)


def side_cell(tw, c, sp, rng):
    ln = sp["twig"] * rng.uniform(.9, 1.05)
    lf = sp["len"]
    P, T = tw.shoot((0, 0, 0), (rng.normal(0, .06), 1, .05), ln, bend=.45, seg=9, r0=.0036, r1=.0018, wig=.16)
    if sp.get("alternate"):
        alternate_side(tw, c, sp, rng, P, T, ln)
        return
    tw.whorl(P[-1], unit(T[-1] + [0, 0, .35]), sp, c.get("young", 0), 0, n=c.get("n"))
    m = int(rng.integers(*sp.get("shoots", (4, 6))))
    sd = rng.choice([-1, 1])
    for i in range(m):
        t = np.interp(i / max(m - 1, 1), [0, 1], [.18, .84]) + rng.normal(0, .03)
        p, d = L.at(P, T, t)
        a = math.radians(rng.uniform(32, 62))
        sd = -sd
        dd = unit(d * math.cos(a) + L.side_of(d, sd) * math.sin(a) + np.array([0, 0, rng.normal(.15, .3)]))
        q, tq = tw.shoot(p, dd, ln * rng.uniform(.18, .36) * (1.15 - .5 * t), bend=.4, seg=5, r0=.0022, r1=.0014, wig=.15)
        tw.whorl(q[-1], unit(tq[-1] + [0, 0, .45]), sp, c.get("young", 0) * rng.uniform(.4, 1), c.get("old", 0), n=int((c.get("n") or 9) * rng.uniform(.6, 1)), size=lf * rng.uniform(.72, .98))
    for i in range(sp.get("loose", 5)):                               # single leaves along the stem
        p, d = L.at(P, T, rng.uniform(.15, .9))
        dd = unit(d * .5 + L.side_of(d, rng.choice([-1, 1])) + np.array([0, 0, rng.normal(.2, .3)]))
        tw.blade(p, dd, (0, rng.normal(0, .2), 1), lf * rng.uniform(.6, .95), 0, c.get("old", 0) * rng.random())


def alternate_side(tw, c, sp, rng, P, T, ln):
    """side shoots left and right in turn, each with its own leaves, and leaves along the main one"""
    cr = sp.get("crowd", .055)
    k = sp.get("fan", (4, 7))
    sprig(tw, c, sp, rng, P[-1], T[-1], int(rng.integers(*k)), cr)
    m = int(rng.integers(*sp.get("shoots", (4, 6))))
    sd = rng.choice([-1, 1])
    for i in range(m):
        t = np.interp(i / max(m - 1, 1), [0, 1], [.16, .80]) + rng.normal(0, .03)
        p, d = L.at(P, T, t)
        a = math.radians(rng.uniform(34, 60))
        sd = -sd
        dd = unit(d * math.cos(a) + L.side_of(d, sd) * math.sin(a) + np.array([0, 0, rng.normal(.1, .3)]))
        q, tq = tw.shoot(p, dd, ln * rng.uniform(.12, .26) * (1.15 - .5 * t), bend=.3, seg=4, r0=.0024, r1=.0016, wig=.15)
        sprig(tw, dict(c, young=c.get("young", 0) * rng.uniform(.4, 1)), sp, rng, q[-1], tq[-1], int(rng.integers(*k)), cr * rng.uniform(.7, 1), size=rng.uniform(.8, 1))
    for i in range(sp.get("loose", 4)):
        p, d = L.at(P, T, rng.uniform(.15, .9))
        dd = unit(d * .5 + L.side_of(d, rng.choice([-1, 1])) + np.array([0, 0, rng.normal(.2, .3)]))
        st = sp["len"] * sp.get("stalk", .13)
        tw.stem([p, p + dd * st], [.0011, .0009], .4)
        tw.blade(p + dd * st, dd, (0, rng.normal(0, .2), 1), sp["len"] * rng.uniform(.6, .95), 0, c.get("old", 0) * rng.random())


def mass_cell(tw, c, sp, rng):
    """a clump about 0.9 m across, seen from the side: whorls over a cushion, a few forked branches inside"""
    R = sp.get("mass", .45)
    n = c.get("whorls", sp.get("clump", 60))
    ends = []
    for i in range(6):
        a = (i + rng.random()) / 6 * 2.6 - 1.3
        P, T = tw.shoot((rng.normal(0, .02), 0, -.1), (math.sin(a), math.cos(a) + .3, rng.normal(0, .3)), R * rng.uniform(.7, 1.0), bend=.5, seg=7, r0=.006, r1=.003, wig=.3)
        ends += [P[k] for k in (3, 5, 7)]
    ends = np.array(ends)
    for i in range(n):
        z = 1 - 1.35 * (i + .5) / n
        a = i * 2.39996 + rng.normal(0, .3)
        r = math.sqrt(max(1 - z * z, 0))
        d = np.array([r * math.cos(a), z, abs(r * math.sin(a)) if rng.random() < .75 else r * math.sin(a)])
        p = np.array([0, R * .72, 0]) + d * [R, R * .66, R * .6] * rng.uniform(.55, 1.0) * (1 + .15 * math.sin(a * 3 + n))
        yg = c.get("young", 0) * rng.random() * (1 if d[1] > .1 else .2)
        if sp.get("alternate"):
            sprig(tw, dict(young=yg, old=.3 * rng.random()), sp, rng, p, unit(d + [0, .3, .25]), int(rng.integers(*sp.get("fan", (4, 7)))), sp.get("crowd", .055) * .8, size=.92, buds=False)
        else:
            tw.whorl(p, unit(d + [0, .45, .25]), sp, yg, .3 * rng.random(), n=int(rng.integers(8, 13)))
        q = ends[np.linalg.norm(ends - p, axis=1).argmin()]
        tw.stem([q, (q + p) / 2 + rng.normal(0, .012, 3), p - unit(d) * .03], [.0026, .0022, .0018], 0)


CELLS = {"top": top_cell, "fan": fan_cell, "side": side_cell, "mass": mass_cell}


def leaf_mats(name, sp):
    out = []
    for part in ("stem", "leaf", "fruit"):
        pm = kit.PM(f"_{part}")
        nt = pm.nt
        o = next(k for k in nt.nodes if k.type == "OUTPUT_MATERIAL")
        var = pm.node("ShaderNodeAttribute", attribute_name="var")
        sep = pm.node("ShaderNodeSeparateXYZ")
        pm.link(var.outputs["Vector"], sep.inputs[0])
        geo = pm.node("ShaderNodeNewGeometry")
        alpha, nout = None, geo.outputs["Normal"]
        if part == "stem":
            c = pm.mix(sep.outputs[1], (*L.srgb2lin(L.hexc(sp.get("bark", "#6b5a45"))), 1), (*L.srgb2lin(L.hexc(sp.get("green", "#7d8a45"))), 1))
            c = pm.mix(pm.noise(260, 3), c, pm.mix(1.0, c, (.5, .5, .5, 1), "MULTIPLY"))
            rough = .8
        elif part == "fruit":
            c = pm.mix(pm.noise(120, 3), (*L.srgb2lin(L.hexc(sp.get("fruit", "#c07a24"))), 1), (*L.srgb2lin(L.hexc("#8a5a20")), 1))
            rough = .5
        else:
            uv = pm.node("ShaderNodeUVMap")
            mp = pm.node("ShaderNodeVectorMath", operation="SUBTRACT")
            pm.link(uv.outputs[0], mp.inputs[0])
            cb = pm.node("ShaderNodeCombineXYZ")
            pm.link(pm.mul(geo.outputs["Backfacing"], .5), cb.inputs[1])
            pm.link(cb.outputs[0], mp.inputs[1])

            def img(m, cs):
                t = pm.node("ShaderNodeTexImage")
                t.image = bpy.data.images.load(str(DIR / f"_{name}_leaf_{m}.png"), check_existing=False)
                t.image.colorspace_settings.name = cs
                t.image.alpha_mode = "CHANNEL_PACKED"
                t.interpolation = "Cubic"
                pm.link(mp.outputs[0], t.inputs[0])
                return t
            t = img("c", "sRGB")
            alpha = t.outputs[1]
            c = t.outputs[0]
            # new leaves are light yellow green, old ones turn yellow from the edge
            yc, oc = L.srgb2lin(L.hexc(sp["young"])) / L.srgb2lin(L.hexc(sp["front"])), L.srgb2lin(L.hexc(sp.get("old", "#a08a35"))) / L.srgb2lin(L.hexc(sp["front"]))
            c = pm.mix(sep.outputs[1], c, pm.mix(1.0, c, (*yc, 1), "MULTIPLY"))
            blot = pm.math("MULTIPLY", sep.outputs[2], pm.ramp(pm.noise(38, 3), .30, .62))
            c = pm.mix(blot, c, pm.mix(1.0, c, (*oc, 1), "MULTIPLY"))
            hs = pm.node("ShaderNodeHueSaturation")
            j = sp.get("jitter", (.012, .10, .16))
            pm.link(pm.math("MULTIPLY_ADD", sep.outputs[0], j[0], .5), hs.inputs["Hue"])
            pm.link(pm.math("MULTIPLY_ADD", sep.outputs[0], j[1], 1.0), hs.inputs["Saturation"])
            pm.link(pm.math("MULTIPLY_ADD", sep.outputs[0], j[2], 1.0), hs.inputs["Value"])
            pm.link(c, hs.inputs["Color"])
            c = hs.outputs[0]
            rough = img("r", "Non-Color").outputs[0]
            nm = pm.node("ShaderNodeNormalMap")
            pm.link(img("n", "Non-Color").outputs[0], nm.inputs["Color"])
            nout = nm.outputs[0]
        ao = pm.node("ShaderNodeAmbientOcclusion", samples=8)
        ao.inputs["Distance"].default_value = sp.get("shade_dist", .07)
        aof = pm.math("MULTIPLY_ADD", ao.outputs["AO"], sp.get("shade", .5), 1 - sp.get("shade", .5))
        em = pm.node("ShaderNodeEmission")
        pm.link(pm.mix(1.0, c, aof, "MULTIPLY"), em.inputs[0])
        en = pm.node("ShaderNodeEmission")
        x = pm.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        pm.link(nout, x.inputs[0])
        x.inputs[1].default_value = x.inputs[2].default_value = (.5, .5, .5)
        pm.link(x.outputs[0], en.inputs[0])
        eo = pm.node("ShaderNodeEmission")
        cc = pm.node("ShaderNodeCombineXYZ")
        pm.link(ao.outputs["AO"], cc.inputs[0])
        if isinstance(rough, float):
            cc.inputs[1].default_value = rough
        else:
            pm.link(rough, cc.inputs[1])
        pm.link(cc.outputs[0], eo.inputs[0])
        for w, e in (("em", em), ("en", en), ("eo", eo)):
            if alpha is not None:
                tr = pm.node("ShaderNodeBsdfTransparent")
                mx = pm.node("ShaderNodeMixShader")
                pm.link(pm.math("GREATER_THAN", alpha, .5), mx.inputs[0])
                pm.link(tr.outputs[0], mx.inputs[1])
                pm.link(e.outputs[0], mx.inputs[2])
                e = mx
            pm.mat[w] = e.name
        pm.mat["out"] = o.name
        out.append(pm.mat)
    return out


def sheet(name, sp, force=False):
    """sp: source, colours, cells = [{type, box: (x, y, w, h) px, ...}]. Returns files and, per cell, uv box and metres; cached"""
    key = hashlib.sha1((json.dumps(sp, sort_keys=True) + Path(__file__).read_text()).encode()).hexdigest()[:16]
    meta = DIR / f"{name}_sheet.json"
    if meta.exists() and not force:
        d = json.loads(meta.read_text())
        if d.get("key") == key or kit.flag("keep-leaves"):
            return d
    S = sp.get("size", 2048)
    ss = 2
    rgb, al, nr, om = np.zeros((S, S, 3)), np.zeros((S, S)), np.zeros((S, S, 3)) + [.5, .5, 1], np.zeros((S, S, 3)) + [1, .6, 0]
    n, asp = leaf_atlas(name, sp)
    mats = leaf_mats(name, sp)
    cells = []
    for i, c in enumerate(sp["cells"]):
        rng = np.random.default_rng(sp.get("seed", 1) * 1000 + i)
        x0, y0, cw, ch = c["box"]
        if c["type"] == "wood":                                     # young bark for twigs thinner than a finger
            import PIL.Image as PI
            src = _read(kit.polyhaven_tex("chinese_hackberry_bark", maps=("diff",), res="2k")["diff"], True)[:, 300:900]
            src = np.dstack([np.asarray(PI.fromarray(src[..., j].astype(np.float32)).resize((cw, ch), PI.LANCZOS)) for j in range(3)])
            t = L.srgb2lin(L.hexc(sp.get("bark", "#6b5a45")))
            sl = np.s_[y0:y0 + ch, x0:x0 + cw]
            rgb[sl], al[sl], om[sl] = np.clip(src / src.mean((0, 1)), .5, 1.6) * t, 1, [1, .85, 0]
            cells.append({"type": "wood", "tag": "", "uv": [(x0 + 5) / S, 1 - (y0 + ch - 5) / S, (x0 + cw - 5) / S, 1 - (y0 + 5) / S], "x0": 0, "x1": 0, "y0": 0, "y1": 0, "area": 0.0})
            continue
        if c["type"] == "dead":
            q = cut(TWIGS, c["part"])
            if c.get("upside"):                                         # the thick end has to be at the bottom
                q = {k: v if k == "asp" else v[::-1, ::-1] for k, v in q.items()}
            import PIL.Image as PI
            hh, ww = q["a"].shape
            f = min((cw - 8) / ww, (ch - 6) / hh)
            sz = (int(ww * f), int(hh * f))
            rs = lambda v: np.asarray(PI.fromarray(v.astype(np.float32)).resize(sz, PI.LANCZOS))
            a = np.zeros((ch, cw, 4))
            nn = np.zeros((ch, cw, 3)) + [.5, .5, 1]
            oo = np.zeros((ch, cw, 3)) + [1, .85, 0]
            X, Y = (cw - sz[0]) // 2, ch - sz[1]
            col = np.dstack([rs(q["rgb"][..., j]) for j in range(3)])
            g = col @ [.2126, .7152, .0722]
            a[Y:, X:X + sz[0], :3] = (col * .5 + g[..., None] * .5) * c.get("gain", 1.0)
            a[Y:, X:X + sz[0], 3] = np.clip(rs(q["a"]) * 1.6, 0, 1)        # thin twigs: keep them above the cutoff
            nn[Y:, X:X + sz[0]] = np.dstack([rs(q["n"][..., j]) for j in range(3)])
            ppm = sz[1] / c["high"]
            cx, base = 0.0, 0.0
            # the foot of the twig is the lowest painted texel, that is where the card is attached
            low = np.nonzero(a[-14:-2, :, 3].max(0) > .4)[0]
            if len(low):
                cx = -(low.mean() - cw / 2) / ppm
        else:
            tw = Shoot(sp, rng, n, asp)
            CELLS[c["type"]](tw, c, sp, rng)
            ob = L.twig_object(tw, mats)
            s, cam = L.raw_scene((cw * ss, ch * ss), 16)
            V = np.concatenate(tw.V)
            if c["type"] == "top":
                h = np.abs(V[:, :2]).max() * 1.02
                ppm = (min(cw, ch) - 6) / (2 * h)
                cx, base = 0.0, -ch / ppm / 2
            else:
                xm, xM, ym, yM = V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()
                base = max(ym, -.05) - .004 if c["type"] == "side" else max(ym, -.5 * sp["len"] if sp.get("alternate") else -.02) - .003 if c["type"] == "fan" else ym - .004
                cx = (xm + xM) / 2
                ppm = min((cw - 8) / (xM - xm), (ch - 8) / (yM - base + .004))
            cam.location = (cx, base + ch / ppm / 2, 5)
            cam.rotation_euler = (0, 0, 0)
            cam.data.ortho_scale = max(cw, ch) / ppm
            L.set_pass(mats, "em")
            a = L.down(L.render_float(DIR / f"_{name}_c.exr"), ss)
            L.set_pass(mats, "en")
            nn = L.down(L.render_float(DIR / f"_{name}_n.exr"), ss)[..., :3] * 2 - 1
            nn[..., 2] = np.abs(nn[..., 2]) + .1
            nn = unit(nn) * .5 + .5
            L.set_pass(mats, "eo")
            oo = L.down(L.render_float(DIR / f"_{name}_o.exr"), ss)[..., :3]
            bpy.data.objects.remove(ob)
        a[:2, :, 3] = a[:, :2, 3] = a[:, -2:, 3] = 0
        a[-2:, :, 3] = 0 if c["type"] == "top" else a[-2:, :, 3]
        sl = np.s_[y0:y0 + ch, x0:x0 + cw]
        rgb[sl], nr[sl], om[sl] = L.dilate(a[..., :3], a[..., 3]), L.dilate(nn, a[..., 3]), L.dilate(oo, a[..., 3])
        al[sl] = a[..., 3]
        ys, xs = np.nonzero(a[..., 3] > .3)
        m = 3
        if c["type"] == "top":
            px0, px1, py0, py1 = 0, cw - 1, 0, ch - 1
        else:
            px0, px1, py0, py1 = max(xs.min() - m, 0), min(xs.max() + m, cw - 1), max(ys.min() - m, 0), ch - 1
        cells.append({"type": c["type"], "tag": c.get("tag", ""), "uv": [(x0 + px0) / S, 1 - (y0 + py1 + 1) / S, (x0 + px1 + 1) / S, 1 - (y0 + py0) / S],
                      "x0": (px0 - cw / 2) / ppm + cx, "x1": (px1 + 1 - cw / 2) / ppm + cx, "y0": base + (ch - 1 - py1) / ppm, "y1": base + (ch - py0) / ppm,
                      "area": float(a[..., 3].sum() / ppm ** 2)})
    cut_ = sp.get("cutoff", .42)
    al = L.balance_alpha(al, cut_, 6, log=name)
    L.save(name, rgb, al, nr)
    import PIL.Image as PI
    om[..., 2] = 0
    PI.fromarray((np.clip(om, 0, 1) * 255 + .5).astype(np.uint8)).save(DIR / f"{name}_orm.png")
    d = {"key": key, "cutoff": cut_, "cells": cells, "files": {"c": str(DIR / f"{name}_albedo.png"), "n": str(DIR / f"{name}_normal.png"), "orm": str(DIR / f"{name}_orm.png")},
         "mean": [float(x) for x in L.lin2srgb(rgb[al > .5].mean(0))]}
    meta.write_text(json.dumps(d))
    kit.log(f"leaf sheet {name}: mean colour", [round(x * 255) for x in d["mean"]], "leaf m2 per cell", [round(c["area"], 3) for c in cells])
    return d


# ------------------------------------------------------------------ bark

def seamless(a, axis, share=.12):
    """cross-fade the ends of an array along one axis"""
    n = a.shape[axis]
    o = int(n * share)
    a = np.moveaxis(a, axis, 0)
    t = np.linspace(0, 1, o)
    t = (t * t * (3 - 2 * t)).reshape(-1, *[1] * (a.ndim - 1))
    b = a[:n - o].copy()
    b[:o] = a[:o] * t + a[n - o:] * (1 - t)
    return np.moveaxis(b, 0, axis)


def bark(name, sp):
    """a seamless tile of wide x high metres (round the trunk x along it) from a Poly Haven bark scan: colour, normal, occlusion/roughness"""
    import PIL.Image as PI
    if sp["src"] == "gum":
        import trees_gum
        return trees_gum.bark(name, sp, DIR, kit.polyhaven_tex("metasequoia_bark", maps=("diff",), res="2k")["diff"])
    if sp["src"] == "sycamore":
        import trees_sycamore
        return trees_sycamore.bark(name, sp, DIR)
    W, H = sp.get("size", (1024, 2048))
    src = kit.polyhaven_tex(sp["src"], maps=("diff", "nor_gl", "rough"), res="2k")
    out = {}
    lum = None
    for m, p in src.items():
        a = _read(p, m == "diff")
        if sp.get("turn"):
            a = np.rot90(a)
            if m == "nor_gl":
                a = np.stack([1 - a[..., 1], a[..., 0], a[..., 2]], -1)
        h, w = a.shape[:2]
        cw, ch = min(w, int(w * sp["wide"] / sp["real"][0] * 1.13)), min(h, int(h * sp["high"] / sp["real"][1] * 1.13))
        x0, y0 = int(sp.get("x0", .1) * (w - cw)), int(sp.get("y0", 0) * (h - ch))
        a = a[y0:y0 + ch, x0:x0 + cw]
        a = seamless(a, 1) if cw < w else a
        a = seamless(a, 0) if ch < h else a
        ch_ = [np.asarray(PI.fromarray(a[..., j].astype(np.float32)).resize((W, H), PI.LANCZOS)) for j in range(3)]
        a = np.clip(np.dstack(ch_), 0, 1).astype(float)
        if m == "diff":
            g = a @ [.2126, .7152, .0722]
            a = g[..., None] * (1 - sp.get("sat", 1.0)) + a * sp.get("sat", 1.0)
            mean = a.mean((0, 1))
            if sp.get("color"):
                a = a * (L.srgb2lin(L.hexc(sp["color"])) / mean) ** sp.get("tint", 1.0)
            mean = a.mean((0, 1))
            a = mean * (np.maximum(a, 1e-4) / mean) ** sp.get("contrast", 1.0)
            g = (a @ [.2126, .7152, .0722])[..., None]                  # lichen crusts: keep them, but not as white dots
            lim = g.mean() * sp.get("bright", 1.7)
            a = a * np.where(g > lim, (lim + (g - lim) * .25) / np.maximum(g, 1e-4), 1)
            lum = (a @ [.2126, .7152, .0722])
            if sp.get("lichen"):                                      # grey-green crusts, as on the shady side of every old trunk by the bay
                rng = np.random.default_rng(3)
                f = tile_noise((H, W), rng, (5, 9), 5)
                k = np.clip((f - sp["lichen"][1]) / .25, 0, 1)[..., None] * sp["lichen"][0]
                a = a * (1 - k) + L.srgb2lin(L.hexc(sp["lichen"][2])) * (.6 + .4 * np.clip(a / mean, 0, 2)) * k
            PI.fromarray((np.clip(L.lin2srgb(a), 0, 1) * 255 + .5).astype(np.uint8)).save(DIR / f"{name}_albedo.png")
            out["c"] = str(DIR / f"{name}_albedo.png")
        elif m == "nor_gl":
            nn = a * 2 - 1
            if sp.get("level"):                                       # the scanned trunk's own lumps: they look like warts on another one
                from scipy.ndimage import gaussian_filter
                for j in (0, 1):
                    nn[..., j] -= sp["level"] * gaussian_filter(nn[..., j], sp.get("lump", .03) * H / sp["high"], mode="wrap")
            nn[..., :2] *= sp.get("bump", 1.0)
            PI.fromarray(((unit(nn) * .5 + .5) * 255 + .5).astype(np.uint8)).save(DIR / f"{name}_normal.png")
            out["n"] = str(DIR / f"{name}_normal.png")
        else:
            from scipy.ndimage import gaussian_filter
            r = np.clip(a[..., 0] * sp.get("rough", 1.0), .3, 1)
            cav = np.clip(lum / np.maximum(gaussian_filter(lum, 24, mode="wrap"), 1e-4), 0, 1.2)   # dark cracks are deep
            ao = np.clip(.35 + .65 * cav, 0, 1)
            PI.fromarray((np.dstack([ao, r, 0 * r]) * 255 + .5).astype(np.uint8)).save(DIR / f"{name}_orm.png")
            out["orm"] = str(DIR / f"{name}_orm.png")
    return out


def stake(name="tree_stake"):
    """peeled round wood, grey from sun and rain (left 7/8); black rubber strap (right 1/8). Repeats upwards every 1.4 m"""
    import PIL.Image as PI
    f = bark(name, dict(src="moss_wood", real=(1.0, 1.0), wide=.30, high=.9, size=(448, 1024), color="#8d7a60", tint=1.0, sat=.22, contrast=1.25, bump=1.3, bright=1.6))
    for m, p in f.items():
        a = np.asarray(PI.open(p).convert("RGB")).copy()
        if a.shape[1] == 512:
            continue
        g = np.random.default_rng(2).normal(0, 1, (1024, 64, 1))
        s = {"c": np.array([34, 33, 32]) + g * 3, "n": np.array([128, 128, 255]) + g * [4, 4, 0], "orm": np.array([255, 190, 0]) + g * [0, 9, 0]}[m]
        PI.fromarray(np.concatenate([a, np.clip(s, 0, 255).astype(np.uint8)], 1)).save(p)
    return f


def tile_noise(shape, rng, base=(4, 4), octaves=4):
    """fractal noise that repeats in both directions, about -1..1"""
    from scipy.ndimage import map_coordinates
    H, W = shape
    y, x = np.mgrid[0:H, 0:W]
    out, amp, tot = np.zeros(shape), 1.0, 0
    for o in range(octaves):
        ny, nx = base[0] * 2 ** o, base[1] * 2 ** o
        g = rng.uniform(-1, 1, (ny, nx))
        out += amp * map_coordinates(g, [(y / H * ny).ravel(), (x / W * nx).ravel()], order=3, mode="grid-wrap").reshape(shape)
        tot += amp
        amp *= .55
    return out / tot * 1.8


def bits(name="tree_bits", size=1024):
    """shared by all trees. Upper half (v .5-1): splashed soil and moss for the foot of the trunk, repeats round it, thins out upwards.
    Lower half: four sawn faces (old and new cuts), 512 px high and 256 wide each"""
    import PIL.Image as PI
    fs = {m: DIR / f"{name}_{m}.png" for m in ("albedo", "normal", "orm")}
    rng = np.random.default_rng(8)
    S = size
    rgb, al, r = np.zeros((S, S, 3)), np.zeros((S, S)), np.zeros((S, S)) + .95
    hgt = np.zeros((S, S))
    h = S // 2
    soil = _read(kit.polyhaven_tex("brown_mud_03", maps=("diff",), res="2k")["diff"], True)[:1400, :1400]
    soil = np.dstack([np.asarray(PI.fromarray(soil[..., j].astype(np.float32)).resize((S, h), PI.LANCZOS)) for j in range(3)])
    soil = soil * (L.srgb2lin(L.hexc("#5a4e40")) / soil.mean((0, 1))) ** .9
    f1, f2, f3 = tile_noise((h, S), rng, (3, 7), 6), tile_noise((h, S), rng, (20, 40), 3), tile_noise((h, S), rng, (3, 6), 4)
    v = 1 - (np.arange(h) + .5) / h                                     # 0 at the soil, 1 at the upper edge
    d = f1 * .60 + f2 * .60 + .62 - 2.6 * v[:, None] ** .75
    al[:h] = np.clip(.42 + d * 2.2, 0, 1) * (v[:, None] < .97)
    moss = np.clip(f3 * 2.2 + .1, 0, 1)[..., None] * .55
    g = soil.mean(-1, keepdims=True) / soil.mean()
    rgb[:h] = soil * (1 - moss) + L.srgb2lin(L.hexc("#5a6135")) * g * moss
    hgt[:h] = f2 * .5 + f1 * .3
    for k in range(4):
        cw = S // 4
        y, x = np.mgrid[0:h, 0:cw]
        u, w = (x + .5) / cw * 2 - 1, (y + .5) / h * 2 - 1
        a = np.arctan2(w, u)
        rr = np.hypot(u + .08 * rng.normal(), w + .08 * rng.normal())
        wob = 1 + .05 * np.sin(a * 2 + rng.uniform(0, 6)) + .035 * np.sin(a * 5 + rng.uniform(0, 6))
        rr = rr / wob
        rings = np.sin(rr * rng.uniform(55, 80) + 2.2 * tile_noise((h, cw), rng, (6, 6), 3))
        new = k < 1
        base = L.srgb2lin(L.hexc("#b8925f" if new else ("#83786a", "#6d6458", "#90826c")[k - 1]))
        c = base * (1 + .13 * rings[..., None]) * (1 + .22 * tile_noise((h, cw), rng, (8, 8), 4)[..., None])
        ck = np.min([np.abs(np.sin((a - q) / 2)) * rr * 40 + (rr > rng.uniform(.6, .9)) * 9 for q in rng.uniform(0, 6.28, 3)], 0)   # drying cracks
        c = c * np.clip(.25 + ck, 0, 1)[..., None]
        c = np.where((rr > .86)[..., None], L.srgb2lin(L.hexc("#5b5146")) * (1 + .3 * tile_noise((h, cw), rng, (20, 20), 3)[..., None]), c)     # bark lip healing over the edge
        rgb[h:, k * cw:(k + 1) * cw] = c
        al[h:, k * cw:(k + 1) * cw] = 1
        hgt[h:, k * cw:(k + 1) * cw] = rings * .12 + np.clip(ck, 0, 1) * .6
    rgb[:h] = L.dilate(rgb[:h], al[:h], .5, 40)
    gy, gx = np.gradient(hgt)
    nr = unit(np.dstack([-gx * 14, gy * 14, np.ones((S, S))])) * .5 + .5
    al[:h] = L.balance_alpha(al[:h], .42, 4)
    L.save(name, rgb, al, nr)
    PI.fromarray((np.dstack([np.ones((S, S)), r, 0 * r]) * 255 + .5).astype(np.uint8)).save(fs["orm"])
    return {"c": str(fs["albedo"]), "n": str(fs["normal"]), "orm": str(fs["orm"])}

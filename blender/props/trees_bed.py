"""The bed of a tree that stands in paving: soil with leaves or bark, broken concrete round it, slabs that the roots have lifted.

  blender -b -P blender/props/trees_bed.py -- [--sheets]      into the staging folder; then trees_publish.py treebed

Kind `treebed`, 10 looks, one file and one material, made without a graphics card (but for --sheets). Origin on the paving at the middle of the stem, front (+z in
the game) towards the kerb. `bed` in the manifest: half length and half width of the open soil, then how far the lifted slabs reach along, to the front and
to the back, all in metres at scale 1. The outer edge lies EDGE above the paving, so nothing has to be cut out of the ground, and has a skirt that goes SKIRT down where the paving
falls away; pipeline/feet/lay.py finds the plane for each. The soil is higher than the beds of pipeline/roadwear.py and buries them.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kit
import trees_foot as FO
import trees_kit as K
import trees_leaves as L
import trees_looks as T
import trees_scan as S

SLOT = "treebed"
EDGE, SKIRT = .010, .10                                              # as in pipeline/feet/lay.py
N, PX, METRES = 2048, 1024, 2.6                                      # the picture, one of its quarters and how wide that is on the ground
# open soil (half, along and across the sidewalk), slabs round it (along, front, back), how high the roots lift them, soil, what lies on it
LOOKS = [dict(half=(.50, .50), slab=(.16, .13, .18), lift=.030, soil=.020, on=0, about="small, leaves"),
         dict(half=(.56, .50), slab=(.18, .13, .22), lift=.036, soil=.022, on=1, about="small, bark"),
         dict(half=(.74, .70), slab=(.44, .24, .46), lift=.085, soil=.052, on=0, about="middle, two slabs lifted"),
         dict(half=(.78, .72), slab=(.50, .24, .40), lift=.075, soil=.050, on=1, about="middle, bark"),
         dict(half=(.86, .70), slab=(.40, .22, .52), lift=.095, soil=.055, on=0, about="middle, longer"),
         dict(half=(1.02, .94), slab=(.52, .26, .54), lift=.105, soil=.060, on=0, about="large, broken slabs"),
         dict(half=(1.10, .96), slab=(.56, .26, .50), lift=.115, soil=.060, on=1, about="large, bark"),
         dict(half=(1.18, .92), slab=(.46, .24, .60), lift=.095, soil=.058, on=0, about="large, longer"),
         dict(half=(1.50, 1.36), slab=(.62, .34, .62), lift=.130, soil=.066, on=1, about="very large, bark"),
         dict(half=(1.44, 1.40), slab=(.58, .34, .66), lift=.120, soil=.064, on=0, about="very large, leaves")]


def textures():
    import PIL.Image as PI
    from scipy.ndimage import gaussian_filter
    rgb, al, hgt, rough = np.zeros((N, N, 3)), np.ones((N, N)), np.zeros((N, N)), np.full((N, N), .95)
    rs = lambda a, w: np.dstack([np.asarray(PI.fromarray(a[..., j].astype(np.float32)).resize((w, w), PI.LANCZOS)) for j in range(3)])
    soil = S._read(kit.polyhaven_tex("brown_mud_03", maps=("diff",), res="2k")["diff"], True)
    small = [(L.dilate(d["rgb"], d["a"], .6, 200), d["a"]) for d in S.leafset("LeafSet011")]
    ppm = PX / METRES
    for i, k in enumerate((dict(leaves=520, twigs=40, chips=260, tone="#4d4034"), dict(leaves=90, twigs=120, chips=900, tone="#52453a"))):
        rng = np.random.default_rng(700 + i)
        im = rs(np.roll(soil, (500 * i, 300 * i), (0, 1)), 1500)[100:100 + PX, 200:200 + PX]
        im = im * (L.srgb2lin(L.hexc(k["tone"])) / im.mean((0, 1))) ** .95
        n1, n2 = S.tile_noise((PX, PX), rng, (4, 4), 6), S.tile_noise((PX, PX), rng, (13, 13), 4)
        h = gaussian_filter(im.mean(-1), 1.2) / im.mean() * .5 + n2 * .6
        im = im * (1 + .30 * n1[..., None])
        for n, ln, w, cols in ((k["chips"], .05, 4, [(150, 118, 84), (116, 88, 62), (176, 148, 112)]), (k["twigs"], .20, 2.2, [(98, 82, 66), (74, 60, 48), (124, 108, 90)])):
            c, a = FO.strokes((PX, PX), rng, n, ln * ppm, w, cols, 0, 1.42, .1)
            im, h = im * (1 - a[..., None]) + c * a[..., None], h + a * 1.4
        if i:                                                        # long strips of bark, cream inside, brown outside
            c, a = FO.strokes((PX, PX), rng, 150, .42 * ppm, 7, [(168, 140, 108), (124, 92, 66), (146, 122, 98), (98, 74, 56)], 0, 1.42, .12)
            im, h = im * (1 - a[..., None]) + c * a[..., None], h + a * 1.8
        for _ in range(k["leaves"]):
            c, a = small[int(rng.integers(len(small)))]
            dry = rng.random()
            tint = np.array([1, 1, 1]) * rng.uniform(.5, 1.05) * (np.array([1, .92, .8]) if dry < .6 else np.array([.72, .95, .55]) if dry > .9 else 1)
            FO.paste(im, h, c, a, rng.uniform(0, PX), rng.uniform(0, PX), rng.uniform(0, 360), rng.uniform(.045, .085) * ppm, tint, .8, .55)
        s = np.s_[:PX, i * PX:(i + 1) * PX]
        rgb[s], hgt[s] = im, h
    # concrete, as old as the slabs beside it: exposed grains, dark spots of gum, moss towards the joints
    rng = np.random.default_rng(77)
    con, grit = (S._read(kit.RAW.parent / f"ph/{t}/{t}_diff_4k.jpg", True) for t in ("granular_concrete", "gravel_concrete"))
    d = S._read(kit.RAW.parent / "ph/granular_concrete/granular_concrete_disp_4k.png")
    d = d[..., 0] if d.ndim == 3 else d
    q = int(PX * 1.02)
    im = rs(con[:3600, :3600], q)[:PX, :PX]
    n1, n2 = S.tile_noise((PX, PX), rng, (3, 3), 6), S.tile_noise((PX, PX), rng, (9, 9), 5)
    im = im / im.mean((0, 1)) * np.array([.262, .254, .230]) * (1 + .16 * n1 + .10 * n2)[..., None]
    im *= (1 - .30 * np.clip(n2 - .9, 0, 1))[..., None]
    h = np.asarray(PI.fromarray(d[:3600, :3600].astype(np.float32)).resize((q, q), PI.LANCZOS))[:PX, :PX]
    h = (h - h.mean()) / h.std() * .25
    yy, xx = np.mgrid[0:PX, 0:PX]
    for _ in range(26):                                              # chewing gum
        x, y, r = *rng.uniform(20, PX - 20, 2), rng.uniform(4, 9)
        m = np.clip(1.4 - np.hypot(xx - x, (yy - y) * rng.uniform(.8, 1.2)) / r, 0, 1)[..., None]
        im = im * (1 - m * .72)
    crack, _a = FO.strokes((PX, PX), rng, 9, .5 * ppm, 1.6, [(30, 28, 24)], 0, 1.3, .35)
    im, h = im * (1 - _a[..., None] * .8), h - _a * 1.5
    s = np.s_[PX:, :PX]
    rgb[s], hgt[s], rough[s] = im, h, .86
    # broken edge: pebbles in cement, soil towards the bottom
    e = rs(grit[:2600, :2600], PX)[:PX // 2]
    e = e / e.mean((0, 1)) * np.array([.215, .200, .172])
    v = (np.arange(PX // 2) / (PX // 2))[:, None, None]
    e = e * (1.05 - .55 * v) * (1 + .15 * n1[:PX // 2, :, None])
    s = np.s_[PX:PX + PX // 2, PX:]
    rgb[s], hgt[s] = e, gaussian_filter(e.mean(-1), 1) / e.mean() * 1.6
    lw, lh = 160, PX // 2
    cells = []
    for j, (c, a) in enumerate(small[:6]):
        im = np.asarray(PI.fromarray((np.clip(np.dstack([L.lin2srgb(np.clip(c, 0, 1)), a]), 0, 1) * 255).astype(np.uint8), "RGBA").resize((lw - 8, lh - 8), PI.LANCZOS)).astype(float) / 255
        x, y = PX + j * lw + 4, PX + PX // 2 + 4
        al[y - 4:y + lh - 4, x - 4:x + lw - 4] = 0
        rgb[y:y + lh - 8, x:x + lw - 8], al[y:y + lh - 8, x:x + lw - 8] = L.srgb2lin(im[..., :3]) * .85, im[..., 3]
        cells.append([x / N, 1 - (y + lh - 8) / N, (x + lw - 8) / N, 1 - y / N, a.shape[1] / a.shape[0]])
    al[PX + PX // 2:, PX + 6 * lw:] = 0
    rgb = L.dilate(rgb, al, .4, 60)
    gy, gx = np.gradient(hgt)
    L.save(SLOT, rgb, al, K.unit(np.dstack([-gx * 1.1, gy * 1.1, np.ones((N, N))])) * .5 + .5)
    cav = np.clip(.75 + .25 * (hgt - gaussian_filter(hgt, 6)), .35, 1)
    PI.fromarray((np.dstack([cav, rough, 0 * rough]) * 255 + .5).astype(np.uint8)).save(L.DIR / f"{SLOT}_orm.png")
    return cells


def area(q, x, y, px=PX, frame=6):
    """picture coordinates in a quarter for metres on the ground, turned back at its edges"""
    f = lambda v: np.abs((v / METRES + .5) % 2 - 1)                   # 0..1..0
    lo = frame / PX
    return np.stack([(q[0] + lo + (1 - 2 * lo) * f(x)) / 2, 1 - (q[1] + lo + (1 - 2 * lo) * f(y)) / 2], 1)


def bed(d, rng, cells, fine):
    s = K.Soup()
    (hx, hy), (sx, sf, sb) = d["half"], d["slab"]
    box = np.array([-hx - sx, -hy - sf, hx + sx, hy + sb])             # -y is the front
    # where the roots push: a few directions, most of them away from the kerb
    ro = [(rng.uniform(0, 6.283), rng.uniform(.45, 1), rng.uniform(.35, .6)) for _ in range(3)] + [(rng.uniform(.3, 2.8), 1, .55)]
    push = lambda x, y: .42 + .58 * np.clip(sum(k * np.exp(-((np.arctan2(np.sin(np.arctan2(y, x) - a), np.cos(np.arctan2(y, x) - a))) / w) ** 2) for a, k, w in ro), 0, 1)
    ph = rng.uniform(0, 6.283, 4)
    bump = lambda x, y: .007 * np.sin(x * 7 + ph[0]) * np.sin(y * 6 + ph[1]) + .004 * np.sin(x * 17 + y * 9 + ph[2]) + .003 * np.sin(y * 23 - x * 11 + ph[3])
    out = lambda x, y: np.maximum(np.where(x > 0, x - hx, -x - hx) / sx, np.where(y > 0, (y - hy) / sb, (-y - hy) / sf)).clip(0, 1)     # 0 at the soil's edge, 1 at the outer edge

    def ground(x, y):
        r = np.hypot(x / hx, y / hy)
        return d["soil"] * (.8 + .2 * push(x, y)) + .035 * np.clip(1 - r, 0, 1) + bump(x, y) * (1 - .6 * out(x, y))

    # soil, also under the slabs, where it shows in the cracks
    def grid(xs, ys, z, q, tone=1.0):
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        x, y = X.ravel(), Y.ravel()
        P = np.stack([x, y, z(x, y)], 1)
        m = len(ys)
        a = (np.arange(len(xs) - 1)[:, None] * m + np.arange(m - 1)).ravel()
        F = np.concatenate([np.stack([a, a + m, a + m + 1], 1), np.stack([a, a + m + 1, a + 1], 1)])
        n = np.zeros_like(P)
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        for k in range(3):
            np.add.at(n, F[:, k], fn)
        edge = np.exp(-np.minimum(hx - np.abs(x), hy - np.abs(y)).clip(0) / .05)
        c = np.ones((len(P), 4))
        c[:, :3] = (tone * (1 - .5 * edge) * (.55 + .45 * np.clip(np.hypot(x, y) / (.55 * hx), 0, 1)))[:, None]
        s.add(P, K.unit(n), area(q, x, y), c, F)
    under = lambda x, y: np.where(out(x, y) > 0, np.minimum(ground(x, y), .55 * d["lift"] * push(x, y) * (1 - out(x, y)) + EDGE - .003), ground(x, y))
    k = 9 if fine else 3
    lin = lambda a, b, n: np.linspace(a, b, n + 1)
    xs, ys = np.concatenate([[box[0] + .02], lin(-hx, hx, k), [box[2] - .02]]), np.concatenate([[box[1] + .02], lin(-hy, hy, k), [box[3] - .02]])
    fold = METRES / 2                                                 # the picture turns back there: a row of corners on the line, or it would smear
    xs, ys = (np.unique(np.round(np.concatenate([v, [q for q in (-fold, fold) if v[0] < q < v[-1]]]), 5)) for v in (xs, ys))
    grid(xs, ys, under, (d["on"], 0))
    # slabs: rows along the four sides, corners of their own; each a rigid piece, tilted up towards the tree
    rough = lambda n, a: (rng.normal(0, 1, n) + np.repeat(rng.normal(0, 1.2, n // 3 + 1), 3)[:n]) * a * .6

    def skirt(e, tone=1.0):
        """the outer edge's face, along the corners `e` from left to right as one looks at it"""
        for a, b in zip(e[:-1], e[1:]):
            l, u0 = np.linalg.norm(b - a) / 2.4, .2 * abs(math.sin(a[0] * 9 + a[1] * 7))
            t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            V = np.array([[*a, EDGE], [*b, EDGE], [*b, EDGE - SKIRT], [*a, EDGE - SKIRT]])
            nn = np.array([t[1], -t[0], 0.0])
            nn = nn if nn[:2] @ (a + b) > 0 else -nn
            c = np.ones((4, 4))
            c[:, :3] = np.array([.92, .92, .5, .5])[:, None] * tone
            f = [(0, 1, 2), (0, 2, 3)] if np.cross(V[1] - V[0], V[2] - V[0]) @ nn > 0 else [(0, 2, 1), (0, 3, 2)]
            s.add(V, np.tile(nn, (4, 1)), np.array([[.505 + u0, .40], [.505 + u0 + l * .98, .40], [.505 + u0 + l * .98, .30], [.505 + u0, .30]]), c, f)

    def piece(inner, outer, gone=False):
        """inner, outer: rows of points, in the same direction, the soil on the left of `inner` ... both (n, 2)"""
        if gone:
            return
        mid = inner[len(inner) // 2]
        h = d["lift"] * float(push(*mid)) * rng.uniform(.75, 1.15) + rng.uniform(-.004, .004)
        tw = rng.normal(0, .006, 2)
        tone = rng.uniform(.74, 1.0) * np.array([1, rng.uniform(.98, 1.0), rng.uniform(.94, 1.0)])
        c0 = (inner.mean(0) + outer.mean(0)) / 2                       # any part of the picture, but never across its fold
        half = np.abs(np.concatenate([inner, outer]) - c0).max(0)
        sh = rng.uniform(-1, 1, 2) * np.maximum(METRES / 2 - .02 - half, 0) - c0
        o = lambda p: np.clip(out(p[:, 0], p[:, 1]), 0, 1)
        z = lambda p: EDGE + h * (1 - o(p)) ** 1.0 + ((p - mid) @ tw).clip(-.008, .008) * (1 - o(p))
        dirs = K.unit(np.append(outer - inner, np.zeros((len(inner), 1)), 1))[:, :2]
        rows = [inner, inner + dirs * .014, outer] if fine else [inner, outer]
        low = [.007, 0, 0] if fine else [0, 0]
        P = np.concatenate([np.column_stack([p, z(p) - l]) for p, l in zip(rows, low)])
        n = len(inner)
        a = np.arange(n - 1)
        F = np.concatenate([np.concatenate([np.stack([a + r * n, a + 1 + r * n, a + 1 + (r + 1) * n], 1), np.stack([a + r * n, a + 1 + (r + 1) * n, a + (r + 1) * n], 1)]) for r in range(len(rows) - 1)])
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        if fn[:, 2].sum() < 0:
            F = F[:, ::-1]
            fn = -fn
        nr = np.tile(K.unit(fn[-(n - 1):].sum(0)), (len(P), 1))
        if fine:                                                     # a worn arris
            nr[:n] = K.unit(nr[:n] - np.column_stack([dirs, np.zeros(n)]) * .8)
        c = np.ones((len(P), 4))
        c[:, :3] = tone
        c[:n, :3] *= .86
        s.add(P, nr, area((0, 1), P[:, 0] + sh[0], P[:, 1] + sh[1]), c, F)
        if fine:
            bend = len(outer) // 2 if np.linalg.norm(np.cross(np.append(outer[-1] - outer[0], 0), np.append(outer[len(outer) // 2] - outer[0], 0))) > 1e-6 else None
            skirt(outer[[0, bend, -1]] if bend else outer[[0, -1]], tone.mean())
        # broken faces: towards the tree, and between the pieces
        ring = [inner[::-1], np.stack([inner[0], outer[0]]), np.stack([outer[-1], inner[-1]])] if fine else [inner[::-1]]
        for e in ring:
            top = np.column_stack([e, z(e) - (.007 if e is ring[0] and fine else 0)])
            bot = top * [1, 1, 0] - [0, 0, .02]
            m = len(e)
            l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]) + rng.uniform(0, .5)
            u = .5 + .5 * np.abs((l / 1.2) % 2 - 1) * .98 + .005
            uv = np.concatenate([np.stack([u, np.full(m, .495)], 1), np.stack([u, .495 - .235 * np.clip((top[:, 2] + .02) / .15, .1, 1)], 1)])
            t = np.append(np.diff(e, axis=0), np.diff(e, axis=0)[-1:], 0)
            nn = K.unit(np.stack([t[:, 1], -t[:, 0], np.zeros(m) + .001], 1))
            if (nn[:, :2] @ (e.mean(0) - np.concatenate([inner, outer]).mean(0))).sum() < 0:
                nn = -nn
            q = np.arange(m - 1)
            f = np.concatenate([np.stack([q, q + m, q + m + 1], 1), np.stack([q, q + m + 1, q + 1], 1)])
            V = np.concatenate([top, bot])
            g = np.cross(V[f[0, 1]] - V[f[0, 0]], V[f[0, 2]] - V[f[0, 0]])
            if g @ nn[0] < 0:
                f = f[:, ::-1]
            c = np.ones((2 * m, 4))
            c[:, :3] = np.repeat([[.8], [.34]], m, 0)
            s.add(V, np.concatenate([nn, nn]), uv, c, f)

    gap = .006
    lost = set(rng.choice(14, 2, replace=False).tolist()) if d["lift"] > .05 else set()
    no = 0
    for side in range(4):                                            # front, right, back, left
        ax = side % 2                                                # the side runs along x (0) or y (1)
        L0 = (hx, hy)[ax]
        cuts = [-L0]
        while cuts[-1] < L0 - .25:
            cuts.append(min(cuts[-1] + rng.uniform(.32, .74), L0) if L0 - cuts[-1] > .8 else L0)
        cuts[-1] = L0
        sl = rng.normal(0, .05, len(cuts))
        sl[0] = sl[-1] = 0
        at = {0: -hy, 1: hx, 2: hy, 3: -hx}[side]
        far = {0: box[1], 1: box[2], 2: box[3], 3: box[0]}[side]
        sg = np.sign(far - at)
        for a, b, sa, sb_ in zip(cuts[:-1], cuts[1:], sl[:-1], sl[1:]):
            n = max(3, int((b - a) / .045)) if fine else 2
            t = np.linspace(a + gap, b - gap, n)
            jag = -sg * np.abs(rough(n, .012)) if fine else np.zeros(n)
            i = np.stack([t, np.full(n, at) + jag], 1)
            o = np.stack([np.linspace(a + sa + gap, b + sb_ - gap, n), np.full(n, far)], 1)
            if ax:
                i, o = i[:, ::-1], o[:, ::-1]
            piece(i, o, no in lost)
            no += 1
    for cx, cy, fx, fy in ((-hx, -hy, box[0], box[1]), (hx, -hy, box[2], box[1]), (hx, hy, box[2], box[3]), (-hx, hy, box[0], box[3])):
        m = 5 if fine else 3                                         # corner: an L of two edges seen from the bed's corner
        o = np.concatenate([np.stack([np.full(m, fx), np.linspace(cy, fy, m)], 1), np.stack([np.linspace(fx, cx, m), np.full(m, fy)], 1)[1:]])
        c0 = np.array([cx, cy])
        w = np.linspace(0, 1, len(o))[:, None]
        r = .05 + (np.abs(rough(len(o), .010))[:, None] if fine else 0)
        i = c0 + (np.array([[fx, cy]]) * (1 - w) + np.array([[cx, fy]]) * w - c0) * np.minimum(r / max(abs(fx - cx), abs(fy - cy)), .4)
        piece(i, o * [1, 1] + np.sign(c0 - o) * 0, False)
    if not fine:
        skirt(np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]], [box[0], box[1]]]), .86)
    if fine:                                                         # rubble at the broken edge, and leaves on everything
        for _ in range(int(26 * hx / .8)):
            a = rng.uniform(0, 6.283)
            p = np.array([np.clip(1.5 * math.cos(a), -1, 1) * hx, np.clip(1.5 * math.sin(a), -1, 1) * hy]) * rng.uniform(.84, .99)
            r = rng.uniform(.010, .034)
            V = K.unit(np.array([[1, 0, .0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [.1, .1, .9]]) + rng.normal(0, .25, (5, 3))) * r * [1, 1, .7]
            V = V + [*p, float(ground(*p)) + r * .1]
            F = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
            for f in F:
                nn = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
                u = np.array([.55, .30]) + rng.uniform(0, .3) * np.array([1, 0]) + np.array([[0, 0], [.02, 0], [.01, .02]])
                s.add(V[f], np.tile(K.unit(nn), (3, 1)), u, np.concatenate([np.full((3, 3), rng.uniform(.6, 1)), np.ones((3, 1))], 1), [(0, 1, 2)])
        top = lambda x, y: float(ground(x, y)) if float(out(x, y)) <= 0 else EDGE + .006 + d["lift"] * float(push(x, y)) * (1 - float(out(x, y)))
        for _ in range(int((150 if d["on"] == 0 else 70) * hx * hy + 30)):
            r, b = rng.uniform(.25, 1.0) ** .6, rng.uniform(0, 6.283)
            x, y = np.clip(r * math.cos(b) * 1.35, -1, 1) * (hx + sx + .18), np.clip(r * math.sin(b) * 1.35, -1, 1) * (hy + (sf if math.sin(b) < 0 else sb) + .03)
            u0, v0, u1, v1, asp = cells[int(rng.integers(len(cells)))]
            ln = rng.uniform(.045, .085)
            w = ln * asp * .5
            e = np.array([math.cos(q := rng.uniform(0, 6.283)), math.sin(q), rng.normal(0, .18)])
            e /= np.linalg.norm(e)
            xx = K.unit(np.cross(e, [0, 0, 1]) + np.array([0, 0, rng.normal(0, .22)]))
            n = np.cross(xx, e)
            fold, curl = rng.uniform(.1, .5) * rng.choice([-1, 1]), rng.uniform(-.5, .9)
            p = np.array([x, y, top(x, y) + rng.uniform(.006, .014)])
            P, U = [], []
            for t in (-.5, 0, .5):
                for g in (-1, 0, 1):
                    P.append(p + e * t * ln + xx * g * w * (1 - .25 * abs(t)) + n * (abs(g) * w * math.sin(fold) + curl * t * t * ln))
                    U.append([u0 + (u1 - u0) * (g + 1) / 2, v0 + (v1 - v0) * (t + .5)])
            F = [(j * 3 + k, j * 3 + k + 1, j * 3 + k + 4) for j in range(2) for k in range(2)] + [(j * 3 + k, j * 3 + k + 4, j * 3 + k + 3) for j in range(2) for k in range(2)]
            s.add(P, np.tile(K.unit(n * np.sign(n[2] + 1e-9) + [0, 0, .6]), (9, 1)), U, np.ones((9, 4)), F)
    return {SLOT: s.mesh()}


def build():
    import trees as TT
    if kit.flag("sheets"):
        kit.reset()
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    cells = textures()
    nodes, ent, look0 = [], {}, []
    for n, d in enumerate(LOOKS):
        l0, l1 = bed(d, np.random.default_rng(300 + n), cells, True), bed(d, np.random.default_rng(300 + n), cells, False)
        key = f"{SLOT}.v{n}"
        nodes += [(f"{key}.l0", l0), (f"{key}.l1", l1)]
        look0.append(l0)
        ent[key] = dict(glb=f"{SLOT}.glb", lods=[dict(node=f"{key}.l{q}", tris=K.tri_count(l), slots=[SLOT], to=t) for q, (l, t) in enumerate(((l0, 18), (l1, 170)))], **T.bounds(l0),
                        bed=[*d["half"], d["half"][0] + d["slab"][0], d["half"][1] + d["slab"][1], d["half"][1] + d["slab"][2]], bark=d["on"], about=d["about"])
        kit.log(key, d["about"], "tris", K.tri_count(l0), K.tri_count(l1), "high", round(float(l0[SLOT]["pos"][:, 2].max()), 3))
    out = TT.TMP / "stage"
    (out / "tex").mkdir(parents=True, exist_ok=True)
    size = K.write_glb(out / f"{SLOT}.glb", nodes, {SLOT: {"pbrMetallicRoughness": {}}}, {})
    J, tot = {}, 0
    for m, k, q in (("albedo", "color", 88), ("normal", "normal", 84), ("orm", "orm", 78)):
        b = TT.webp(L.DIR / f"{SLOT}_{m}.png", q, (1024, 1024) if m == "orm" else None)
        f = f"tex/{SLOT}_{'c' if m == 'albedo' else 'n' if m == 'normal' else 'orm'}.webp"
        (out / f).write_bytes(b)
        J[k], tot = f, tot + len(b)
    T.fragment(out, SLOT, ent, len(LOOKS), {SLOT: dict(**J, cutoff=.42, twoSided=True)})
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
            o = T.to_object(f"bed{n}", l, mats)
            tmp.append(kit.shoot(kit.WORK / "tmp" / f"bed_{n}.png", (0, 0, .05), 200, 32, 4.4, 45, (700, 500), 48))
            o.hide_render = True
        kit.montage(tmp, kit.SHEETS / f"{SLOT}.png", 4, [f"{SLOT}.v{n}" for n in range(len(LOOKS))])


if __name__ == "__main__":
    build()

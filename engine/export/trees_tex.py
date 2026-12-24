"""Pictures of part `trees`: a sheet of leaves per species (4 x 4 cells of 256 pixels: 12 sound leaves, 2 eaten, 1 yellowing, 1 dry) and a height
picture for each bark (from its colour, as the bark sets come without one).

  leaf colour  linear rgb about 0.5 over the leaf (the tint comes from the corner colour; the surface program takes 2 x picture x tint); alpha = the
               outline with the petiole; cells 14 and 15 carry their own colour (their corners are grey 0.5)
  leaf detail  r, g = normal (green up), b = roughness around 0.5, a = 0
A cell's u runs across the leaf, v from the petiole's start (bottom of the cell) to the tip (top); the leaf lies inside its mesh (trees_grow.TEMPLATES).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trees_grow import SPECIES, TEMPLATES, leaf_top, lin, template, vnoise  # noqa: E402

CELL, SS = 256, 2
RAW = Path.home() / "scratch-ref/sf-drive/raw/props/tex"


def lin2s(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def poly_inside(x, y, P):
    """points inside polygon P (k, 2)"""
    ins = np.zeros(x.shape, bool)
    j = len(P) - 1
    for i in range(len(P)):
        xi, yi = P[i]
        xj, yj = P[j]
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        ins ^= c
        j = i
    return ins


def profile(name, t):
    """half width of the blade (max about 1) at t from its foot (0) to its tip (1)"""
    t = np.clip(t, 0, 1)
    f = {
        "ficus": lambda t: (t ** .55 * (1 - t) ** .5) / .5 * np.where(t > .9, 1 - (t - .9) * 4, 1),
        "pittosporum": lambda t: (t ** .75 * (1 - t) ** .95) / .46,
        "olive": lambda t: (t ** .8 * (1 - t) ** .85) / .45,
        "cherry": lambda t: (t ** .5 * (1 - t) ** 1.05) / .41,
        "elm": lambda t: (t ** .55 * (1 - t) ** .8) / .45,
        "brisbane": lambda t: (t ** .7 * (1 - t) ** .85) / .46,
        "magnolia": lambda t: (t ** .6 * (1 - t) ** .6) / .5,
        "plum": lambda t: (t ** .55 * (1 - t) ** .75) / .45,
        "metrosideros": lambda t: (t ** .45 * (1 - t) ** .5) / .51,
        "redwood": lambda t: np.clip(t / .08, 0, 1) ** .5 * np.clip((1 - t) / .25, 0, 1) ** .6,          # a flat needle, its tip pointed
        "pine": lambda t: np.clip(t / .03, 0, 1) * np.clip((1 - t) / .12, 0, 1) ** .7,
        "cypress": lambda t: np.clip(t / .05, 0, 1) ** .5 * np.clip((1 - t) / .1, 0, 1) ** .4,            # a cord of scales
        "eucalyptus": lambda t: (t ** .45 * (1 - t) ** 1.2) / .36,
        "poplar": lambda t: (t ** .25 * (1 - t) ** .9) / .547,
        "palmlet": lambda t: (t ** .25 * (1 - t) ** .7) / .52,
    }.get(name, lambda t: (t * (1 - t)) ** .6 / .44)
    return np.clip(f(t), 0, 1.2)


def teeth(name):
    return {"cherry": (34, .05), "elm": (22, .07), "plum": (26, .04), "pittosporum": (9, .06), "cypress": (20, .35), "poplar": (30, .05)}.get(name, (0, 0))


def _window(x, y, pts, pad):
    """rows and columns of the grid (x across, y along; row 0 at the top) that hold the points, with pad metres round"""
    N = x.shape[0]
    wc, x0 = x[0, 1] - x[0, 0], x[0, 0]
    hc, y0 = y[0, 0] - y[1, 0], y[0, 0]
    c0 = int(max(0, math.floor((pts[:, 0].min() - pad - x0) / wc)))
    c1 = int(min(N, math.ceil((pts[:, 0].max() + pad - x0) / wc) + 1))
    r0 = int(max(0, math.floor((y0 - pts[:, 1].max() - pad) / hc)))
    r1 = int(min(N, math.ceil((y0 - pts[:, 1].min() + pad) / hc) + 1))
    return slice(r0, r1), slice(c0, c1)


def spray_masks(sp, k, rng, x, y, poly):
    """a twiglet with its leaves lying in the card (sp.compound: side branchlets, each with its needles or scales): per pixel the coordinates of
    the leaf on top (across, along from its blade's foot), its length and width, which leaf it is, the twig, and a little shade where one leaf
    lies over another"""
    n = sp.spray
    lc = sp.petiole + sp.leaf_len
    sl, sw = sp.sleaf
    opp = sp.arrange == "opp"
    tl = sp.spray_twig * lc - sp.petiole
    cv = rng.normal(0, .035) * lc
    tx = lambda yy: cv * np.sin(math.pi * np.clip(yy / tl, 0, 1))
    twig = (np.abs(x - tx(y)) < .0011 * (1 - .45 * np.clip(y / tl, 0, 1))) & (y > -sp.petiole) & (y < tl)
    XS, YL = np.full(x.shape, 1e3), np.full(x.shape, -1e3)
    LL, WW = np.full(x.shape, sl), np.full(x.shape, sw)
    own = np.full(x.shape, -1)
    blade = np.zeros(x.shape, bool)
    stalk = twig.copy()
    shade = np.ones(x.shape)
    dome = np.zeros(x.shape)
    pet = max(sp.petiole * .6, .002)
    fits = lambda P: poly_inside(P[:, 0], P[:, 1], poly).all()
    proto = None
    if sp.compound:                                          # branchlets off the twiglet, needles (or scales) along both
        nb, ab, gap = sp.compound
        a0, a1 = sp.spray_ang or (70, 55)
        proto = []
        fb = np.linspace(.08, .9, 2 * nb)
        for q, f in enumerate(fb):
            sd = 1 if q % 2 else -1
            yb = f * tl
            b0 = np.array([tx(yb), yb])
            ang = math.radians(ab * (1 - .35 * f) + rng.normal(0, 5))
            d = np.array([sd * math.sin(ang), math.cos(ang)])
            lb = .5 * sp.leaf_wid / max(math.sin(ang), .3) * (1 - .45 * f) * rng.uniform(.85, 1.05)
            for _ in range(10):
                if fits(np.array([b0 + d * lb])):
                    break
                lb *= .9
            seg = np.linspace(0, 1, 6)[:, None] * lb
            bend = np.array([-d[1], d[0]]) * sd * .06 * lb * np.sin(math.pi * seg / lb)
            P = b0 + d * seg + bend
            rr = .0008 * (1 - .5 * seg[:, 0] / lb)
            twig |= _segments(x, y, P, rr)
            m = max(2, int(lb / gap))
            for i in range(m):
                u = (i + .5) / m
                p = b0 + d * (u * lb) + np.array([-d[1], d[0]]) * sd * .06 * lb * math.sin(math.pi * u)
                s2 = 1 if i % 2 else -1
                an = math.radians(a0 + (a1 - a0) * u + rng.normal(0, 6))
                dl = np.array([d[0] * math.cos(an) - s2 * d[1] * math.sin(an), d[1] * math.cos(an) + s2 * d[0] * math.sin(an)])
                proto.append((p, dl, sl * (1 - .4 * u) * rng.uniform(.85, 1.1), sw * rng.uniform(.9, 1.1), s2))
        for i in range(int(tl / gap / 2)):                   # and some along the twiglet itself
            u = (i + .5) / int(tl / gap / 2)
            p = np.array([tx(u * tl), u * tl])
            s2 = 1 if i % 2 else -1
            an = math.radians(a0 * .8 + rng.normal(0, 6))
            proto.append((p, np.array([s2 * math.sin(an), math.cos(an)]), sl * rng.uniform(.8, 1.05), sw, s2))
        order = rng.permutation(len(proto))
        f = side = None
    else:
        if opp:
            m = n // 2
            f = np.repeat(np.linspace(sp.spray_from or .2, .97, m), 2)
            side = np.tile([-1, 1], m)
            a0, a1 = sp.spray_ang or (42, 20)
        else:
            f = np.linspace(sp.spray_from or .12, .97 if sp.leaf != "pine" else 1.0, n)
            side = np.where(np.arange(n) % 2 == 0, -1, 1) * rng.choice([-1, 1])
            a0, a1 = sp.spray_ang or (58, 30)
        order = rng.permutation(len(f))
    for j in order:
        if proto is not None:
            b, d, Lj, Wj, sj = proto[j]
            for _ in range(8):
                if fits(np.array([b + d * (pet + Lj)])):
                    break
                Lj *= .88
        else:
            yb = f[j] * tl
            xb = tx(yb)
            sj = side[j]
            ang = math.radians(a0 + (a1 - a0) * f[j] + rng.normal(0, 6) + (10 if opp and (j // 2) % 2 else 0))
            sz = (1 - .38 * max(0, (f[j] - .72) / .28)) * (.85 + .15 * min(1, f[j] / .3))
            Lj = sl * rng.uniform(.86, 1.08) * sz
            Wj = sw * rng.uniform(.88, 1.08) * sz ** .5
            d = np.array([sj * math.sin(ang), math.cos(ang)])
            b = np.array([xb, yb])
            q = np.array([-d[1], d[0]])
            for _ in range(12):                              # smaller until it fits in the card
                pts = np.array([b + d * (pet + Lj), b + d * (pet + .5 * Lj) + q * Wj * .5, b + d * (pet + .5 * Lj) - q * Wj * .5, b + d * (pet + .8 * Lj) + q * Wj * .35,
                                b + d * (pet + .8 * Lj) - q * Wj * .35])
                if poly_inside(pts[:, 0], pts[:, 1], poly).all():
                    break
                Lj *= .92
                Wj *= .95
        q = np.array([-d[1], d[0]])
        R, Cc = _window(x, y, np.array([b - d * pet, b + d * (pet + Lj) + q * Wj, b + d * (pet + Lj) - q * Wj, b + q * Wj, b - q * Wj]), Wj + .002 + 3.5 * SS * (x[0, 1] - x[0, 0]))
        xw, yw = x[R, Cc], y[R, Cc]
        dx, dy = xw - b[0], yw - b[1]
        yl = dx * d[0] + dy * d[1] - pet
        xl = dx * q[0] + dy * q[1]
        tt = yl / Lj
        xl2 = xl - .07 * Wj * rng.normal() * np.sin(math.pi * np.clip(tt, 0, 1))
        hw = Wj / 2 * profile(sp.leaf, tt)
        nt, amp = teeth(sp.leaf)
        if nt:
            nt = max(8, int(nt * .6))
            hw = hw * (1 - amp * (np.mod(tt * nt + .3 * np.sign(xl2), 1)) ** 1.5)
        if sp.leaf == "elm":
            hw = np.where(xl2 * sj < 0, hw * np.where(tt < .2, .8, 1), hw)
        bl = (np.abs(xl2) < hw) & (tt > 0) & (tt < 1)
        st = (np.abs(xl) < .0007) & (yl > -pet) & (yl < .02 * Lj)
        mk = bl | st
        bw, sw_, shw = blade[R, Cc], stalk[R, Cc], shade[R, Cc]
        # the leaf throws a little shade on what lies under it, to one side
        sh = np.roll(np.roll(mk, 3 * SS, 0), 2 * SS, 1) & ~mk & (bw | sw_)
        shw[sh] *= .78
        shw[mk] = 1
        for A_, v_ in ((XS, xl2), (YL, yl)):
            A_[R, Cc][mk] = v_[mk]
        LL[R, Cc][mk], WW[R, Cc][mk], own[R, Cc][mk] = Lj, Wj, j
        dome[R, Cc][mk] = np.clip(1 - (xl2[mk] / np.maximum(hw[mk], 1e-4)) ** 2, 0, 1)
        blade[R, Cc] = bw | bl
        stalk[R, Cc] = (sw_ & ~bl) | (st & ~(bw | bl))
    return XS, YL, LL, WW, own, blade, stalk, shade, dome, twig & ~blade


def _segments(x, y, P, rr):
    """a line of segments P (k, 2) with half widths rr (k,) as a mask"""
    out = np.zeros(x.shape, bool)
    R, C = _window(x, y, P, rr.max() + .001)
    xw, yw = x[R, C], y[R, C]
    m = np.zeros(xw.shape, bool)
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        ab = b - a
        t = np.clip(((xw - a[0]) * ab[0] + (yw - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0, 1)
        dd = np.hypot(xw - a[0] - t * ab[0], yw - a[1] - t * ab[1])
        m |= dd < rr[i] + (rr[i + 1] - rr[i]) * t
    out[R, C] = m
    return out


def leaf_cell(sp, k, rng, kind="sound"):
    """one cell: rgb (linear), alpha, height; k varies the shape"""
    tpl = template(sp)
    N = CELL * SS
    v, u = np.mgrid[N - 1:-1:-1, 0:N] + .5
    u, v = u / N, v / N                                      # v = 0 at the bottom of the cell
    lcell = sp.petiole + sp.leaf_len
    wcell = sp.leaf_wid * tpl["w"]
    pf = sp.petiole / lcell
    # leaf space in metres: x across, y along the blade from its foot
    x = (u - .5) * wcell
    y = (v - pf) * lcell
    poly = np.array(tpl["uv"])[tpl["outline"]]
    shade, dome, twig, own = 1.0, 0.0, None, None
    if sp.spray:
        xs, y, L, W, own, blade, stalk, shade, dome, twig = spray_masks(sp, k, rng, x, y, np.column_stack([(poly[:, 0] - .5) * wcell, poly[:, 1] * lcell - sp.petiole]))
        t = y / L
    else:
        L, W = sp.leaf_len * rng.uniform(.94, 1.0), sp.leaf_wid * rng.uniform(.9, 1.05)
        t = y / L
        bend = (.06 * rng.normal() if sp.leaf != "eucalyptus" else .4 * rng.choice([-1, 1]) * rng.uniform(.6, 1)) * W * np.sin(math.pi * np.clip(t, 0, 1))  # curved; a gum's sickle
        xs = x - bend
    if sp.spray:
        pass
    elif sp.leaf == "plane":                                    # five pointed lobes round the petiole's end, sinuses a third deep, a few coarse teeth
        yc = .28 * L
        r = np.hypot(xs, y - yc)
        a = np.arctan2(xs, y - yc)
        j = rng.uniform(.9, 1.1, 5)
        rr = np.where(np.abs(a) < 2.25, .45 * L, 0)
        for (ak, lk, wk), jk in zip(((0, .72, .62), (-.95, .64, .6), (.95, .64, .6), (-1.85, .4, .5), (1.85, .4, .5)), j):
            d = np.abs(a - ak * jk ** .3)
            rr = np.maximum(rr, lk * jk * L * np.clip(1 - d / wk, 0, 1) ** .75)
        rr *= 1 + .05 * np.maximum(0, np.sin(a * 22 + k)) ** 3
        blade = (r < rr) | ((y > 0) & (np.abs(xs) < y / yc * .45 * L) & (y < yc + .05 * L))
    elif sp.leaf == "ginkgo":
        r = np.hypot(xs, y)
        a = np.arctan2(xs, y)
        rr = L * (.95 + .025 * np.sin(a * 41 + k) + .02 * np.sin(a * 9 + 2 * k)) * (1 - .3 * np.exp(-(a / .07) ** 2) * (k % 3 != 0))
        blade = (r < rr) & (np.abs(a) < .95 - .4 * (r < .25 * L)) & (y > 0)
    else:
        hw = W / 2 * profile(sp.leaf, t)
        n, amp = teeth(sp.leaf)
        if n:
            hw = hw * (1 - amp * (np.mod(t * n + .3 * np.sign(xs), 1)) ** 1.5) if sp.leaf != "pittosporum" else hw * (1 + amp * np.sin(t * n * math.pi * 2))
        if sp.leaf == "elm":
            hw = np.where(xs < 0, hw * np.where(t < .2, .8, 1), hw)
        blade = (np.abs(xs) < hw) & (t > 0) & (t < 1)
    if not sp.spray:
        stalk = (np.abs(x) < .0011 + .0004 * (y < 0)) & (y > -sp.petiole) & (y < .02 * L)
    alpha = blade | stalk
    # veins
    mid = np.exp(-(xs / ((.0004 if not sp.spray else .00022) + .03 * W * (1.2 - np.clip(t, 0, 1)))) ** 2)
    if sp.leaf in ("plane",):
        a = np.arctan2(xs, y - L * .05)
        vein = np.max([np.exp(-((a - q) * np.hypot(xs, y) / .0012) ** 2) for q in (-1.2, -.6, 0, .6, 1.2)], 0)
        side = vein * .8
    elif sp.leaf == "ginkgo":
        a = np.arctan2(xs, y)
        side = .35 * (np.cos(a * 60) * .5 + .5) ** 8
        mid = mid * 0
    else:
        nv = {"olive": 0, "pittosporum": 9, "magnolia": 14, "elm": 10, "cherry": 9, "redwood": 0, "pine": 0, "cypress": 0, "palmlet": 0, "poplar": 7}.get(sp.leaf, 11)
        ang = {"magnolia": .9, "elm": .75, "cherry": .8}.get(sp.leaf, .95)
        sv = np.mod(t * nv - np.abs(xs) / np.maximum(W, 1e-3) * nv * ang * 1.6, 1)
        side = np.exp(-((sv - .5) / .06) ** 2) * (np.abs(xs) > .002) * (nv > 0)
        side *= np.clip(1 - np.abs(xs) / (W / 2 + 1e-4), 0, 1) ** .4
    P3 = np.column_stack([u.ravel() * 30, v.ravel() * 30, np.full(u.size, k * 3.1)])
    blot = vnoise(P3, 3, k, 3).reshape(u.shape)
    fine = vnoise(P3, .6, k + 9, 2).reshape(u.shape)
    lum = .5 * (1 + .14 * (blot - .5) + .06 * (fine - .5))
    edge = np.clip(1 - _dist_inside(alpha) / (3 * SS), 0, 1)
    lum = lum * (1 - .22 * edge) * (1 + .22 * mid + .1 * side) * shade
    rgb = np.repeat(lum[..., None], 3, -1) * np.where((mid + side)[..., None] > .2, np.array([1.05, 1.06, .85]), 1)
    rgb = np.where(stalk[..., None] & ~blade[..., None], rgb * np.array([1.1, .95, .7]), rgb)
    h = -.6 * mid - .3 * side + .25 * (blot - .5)
    if sp.spray:                                              # each leaf of the spray a little its own: lighter or darker, yellower or bluer
        nl = max(sp.spray, int(own.max()) + 1)
        lk = np.exp(rng.normal(0, .09, nl))[:, None] * np.exp(rng.normal(0, .035, (nl, 3)))
        lk = np.vstack([lk, np.ones((1, 3))])
        rgb = rgb * lk[own]
        rgb = np.where(twig[..., None], .28 * np.array([1.15, .9, .75]), rgb)
        h = h + .35 * dome + .8 * twig
    if kind == "eaten" and sp.spray:
        wob = vnoise(P3, 1.5, k + 7, 2).reshape(u.shape)
        sl, sw = sp.sleaf
        for j in rng.choice(nl, max(1, min(nl, sp.spray) // 3), replace=False):
            for _ in range(rng.integers(1, 4)):
                cx, cy, r = rng.uniform(-.3, .3) * sw, rng.uniform(.15, .9) * sl, rng.uniform(.04, .12) * sw
                alpha &= ~((own == j) & (np.hypot(xs - cx, y - cy) < r * (.6 + .8 * wob)))
            if rng.random() < .5:
                s = rng.choice([-1, 1])
                cx, cy, r = s * sw * .55, rng.uniform(.3, .8) * sl, rng.uniform(.15, .3) * sw
                alpha &= ~((own == j) & (np.hypot(xs - cx, y - cy) < r))
        rim = (_dist_inside(alpha) < 2 * SS) & alpha & (own >= 0)
        rgb = np.where(rim[..., None], rgb * np.array([1.2, .95, .6]), rgb)
    elif kind == "yellow" and sp.spray:                       # a spray going over: some leaves yellow, the rest the species' green
        g = leaf_top(sp)
        yel = np.array([.42, .36, .07])
        ys = rng.random(nl + 1) < .55
        ys[-1] = False
        q = np.clip((vnoise(P3, 6, k + 2, 2).reshape(u.shape) - .3) * 2 + .3 * edge, 0, 1)[..., None] * ys[own][..., None]
        rgb = (g * (1 - q) + yel * q) * (rgb / .5)
        rgb = np.where(twig[..., None], lin(sp.twig_tint) * 1.0, rgb)
    elif kind == "dry" and sp.spray:
        rgb = np.array([.2, .12, .055]) * (rgb / .5) * (1 - .3 * (mid + side)[..., None])
        rgb = np.where((edge > .3)[..., None], rgb * .7, rgb)
        rgb = np.where(twig[..., None], lin(sp.twig_tint) * .8, rgb)
    elif kind == "eaten":
        wob = vnoise(P3, 1.5, k + 7, 2).reshape(u.shape)
        for _ in range(rng.integers(2, 7)):
            cx, cy, r = rng.uniform(-.3, .3) * W, rng.uniform(.15, .9) * L, rng.uniform(.03, .1) * W
            alpha &= np.hypot(xs - cx, (y - cy) * rng.uniform(.6, 1.4)) > r * (.6 + .8 * wob)
        for _ in range(rng.integers(1, 3)):                    # a bite out of the edge
            s = rng.choice([-1, 1])
            cx, cy, r = s * W * .55, rng.uniform(.3, .8) * L, rng.uniform(.12, .25) * W
            alpha &= np.hypot(xs - cx, y - cy) > r
        rim = (_dist_inside(alpha) < 2 * SS) & alpha
        rgb = np.where(rim[..., None], rgb * np.array([1.2, .95, .6]), rgb)
    elif kind == "yellow":
        g = np.array([.06, .13, .03])
        yel = np.array([.42, .36, .07])
        q = np.clip((vnoise(P3, 6, k + 2, 2).reshape(u.shape) - .35) * 2.5 + .3 * edge, 0, 1)[..., None]
        rgb = (g * (1 - q) + yel * q) * (rgb / .5)
        spots = (vnoise(P3, 1.2, k + 4, 1).reshape(u.shape) > .78)[..., None]
        rgb = np.where(spots, rgb * np.array([.55, .4, .3]), rgb)
    elif kind == "dry":
        rgb = np.array([.2, .12, .055]) * (rgb / .5) * (1 - .3 * (mid + side)[..., None])
        rgb = np.where((edge > .3)[..., None], rgb * .7, rgb)
    alpha &= poly_inside(u, v, poly)
    return rgb, alpha, h


def _dist_inside(mask):
    """a rough distance in pixels from the edge, inside the mask"""
    d = np.zeros(mask.shape)
    m = mask.copy()
    for i in range(1, 8 * SS):
        if not m.any():
            break
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
        d += m
    return d


def leaf_sheet(name, out: Path, seed=1):
    sp = SPECIES[name]
    rng = np.random.default_rng(seed + len(name))
    S = CELL * SS
    col = np.zeros((4 * S, 4 * S, 4))
    hgt = np.zeros((4 * S, 4 * S))
    for c in range(16):
        kind = "sound" if c < 12 else "eaten" if c < 14 else "yellow" if c == 14 else "dry"
        rgb, a, h = leaf_cell(sp, c, rng, kind)
        cu, cv = c % 4, c // 4
        ys, xs = slice(cv * S, (cv + 1) * S), slice(cu * S, (cu + 1) * S)
        col[ys, xs, :3] = rgb
        col[ys, xs, 3] = a
        hgt[ys, xs] = h * a
    # the colour under the outline bleeds out a little, so that the edge never shows black
    rgbm = col[..., :3] * col[..., 3:]
    w = col[..., 3:].copy()
    for _ in range(6):
        rgbm = rgbm + np.roll(rgbm, 1, 0) + np.roll(rgbm, -1, 0) + np.roll(rgbm, 1, 1) + np.roll(rgbm, -1, 1)
        w = w + np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1)
    fill = rgbm / np.maximum(w, 1e-6)
    col[..., :3] = np.where(col[..., 3:] > 0, col[..., :3], fill)
    img = np.concatenate([lin2s(col[..., :3]), col[..., 3:]], -1)
    im = resized(Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA"), (4 * CELL, 4 * CELL), Image.LANCZOS)
    out.mkdir(parents=True, exist_ok=True)
    im.save(out / f"leaf_{name}_c.png")
    # detail: normal from the height (green up), roughness 0.5, metal 0
    hs = Image.fromarray(hgt.astype(np.float32)).resize((4 * CELL, 4 * CELL), Image.BILINEAR)
    H = np.asarray(hs, np.float32) * 6
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * .5
    gy = (np.roll(H, 1, 0) - np.roll(H, -1, 0)) * .5
    n = np.stack([-gx, -gy, np.ones_like(H)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    det = np.stack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, np.full(H.shape, .5), np.zeros(H.shape)], -1)
    Image.fromarray(np.round(det * 255).astype(np.uint8), "RGBA").save(out / f"leaf_{name}_d.png")
    return out / f"leaf_{name}_c.png", out / f"leaf_{name}_d.png"


def bark_height(name, out: Path):
    """a height picture from a bark's colour: dark is deep"""
    src = RAW / name / f"{name}_diff_2k.jpg"
    im = Image.open(src).convert("L")
    a = np.asarray(im, np.float32) / 255
    lo = np.asarray(im.filter(ImageFilter.GaussianBlur(40)), np.float32) / 255
    h = np.clip((a - lo) * 2.2 + .5, 0, 1)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(h * 255).astype(np.uint8)).save(out / f"{name}_h.png")
    return out / f"{name}_h.png"


def bark_means(out: Path):
    """the mean colour (linear) of each bark picture, for the material's base: base = species colour / this"""
    import json
    from trees_grow import lin
    res = {}
    for sp in SPECIES.values():
        a = np.asarray(Image.open(RAW / sp.bark / f"{sp.bark}_diff_2k.jpg").convert("RGB").resize((256, 256)), np.float32) / 255
        a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
        res[sp.bark] = a.reshape(-1, 3).mean(0).round(5).tolist()
    for sp in SPECIES.values():
        res[f"base {sp.name}"] = np.clip(lin(sp.bark_tint) / np.array(res[sp.bark]), .2, 6).round(4).tolist()
    out.mkdir(parents=True, exist_ok=True)
    (out / "bark.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    o = Path(sys.argv[1])
    print(bark_means(o))
    for n in (sys.argv[2:] or SPECIES):
        print(leaf_sheet(n, o))


def _meet(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-12:
        return None
    return p1 + d1 * np.linalg.solve(A, p2 - p1)[0]


def outline(a, k=5, thr=.5):
    """the smallest polygon of k corners round the blade drawn in a cell (alpha a, rows from the top; the stalk left out) that stays in the
    cell: its convex hull, then again and again the side whose neighbours, drawn on until they meet, add the least. Corners in the cell's u
    (across, 0..1) and v (from the bottom, 0..1), the lowest first, then round; None if there is none"""
    from scipy.spatial import ConvexHull
    N = a.shape[0]
    a = a.copy()
    w = (a > thr).sum(1)
    r = int(np.nonzero(w)[0].max())
    while w[r] < .2 * w.max():                             # the stalk: narrower than a fifth of the blade
        r -= 1
    a[r + 1:] = 0
    ys, xs = np.nonzero(a > thr)
    P = np.vstack([np.column_stack([xs + dx, ys + dy]) for dx in (0, 1) for dy in (0, 1)]).astype(float)
    H = [P[i] for i in ConvexHull(P).vertices]
    while len(H) > k:
        best = None
        for i in range(len(H)):
            q0, q1, q2, q3 = H[i - 1], H[i], H[(i + 1) % len(H)], H[(i + 2) % len(H)]
            x = _meet(q1, q1 - q0, q2, q2 - q3)
            if x is None or np.dot(x - q1, q1 - q0) < -1e-9 or np.dot(x - q2, q2 - q3) < -1e-9 or x.min() < 0 or x.max() > N:
                continue
            u, v = q1 - x, q2 - x
            add = abs(u[0] * v[1] - u[1] * v[0]) / 2
            if best is None or add < best[0]:
                best = (add, i, x)
        if best is None:
            return None
        _, i, x = best
        j = (i + 1) % len(H)
        H[i] = x
        del H[j]
    U = np.clip(np.array([[q[0] / N, 1 - q[1] / N] for q in H]), 0, 1)
    return np.roll(U, -int(np.argmin(U[:, 1])), 0)


def leaf_outlines(name, out: Path, k=5):
    """the outline of each of the 16 leaves of a species' sheet (outline()), kept beside it as leaf_<name>_cells<k>.json"""
    import json
    f = out / f"leaf_{name}_cells{k}.json"
    if f.exists():
        return [None if c is None else np.array(c) for c in json.loads(f.read_text())]
    a = np.asarray(Image.open(out / f"leaf_{name}_c.png").convert("RGBA"))[..., 3] / 255
    N = a.shape[0] // 4
    cells = [outline(a[(c // 4) * N:(c // 4 + 1) * N, (c % 4) * N:(c % 4 + 1) * N], k) for c in range(16)]
    f.write_text(json.dumps([None if c is None else np.round(c, 5).tolist() for c in cells]))
    return cells


def _side(Y, xm, sign, N):
    """the line through rows Y (bent only there) that keeps to one side of the drawn pixels, xm the first (sign 1) or past the last (-1)
    in each row, with the least area between it and the middle; its x at each Y, and that area as a sum"""
    from scipy.optimize import linprog
    K = len(Y)
    A, b = [], []
    for k in range(K - 1):
        h = Y[k + 1] - Y[k]
        for y in range(Y[k], Y[k + 1]):
            if np.isfinite(xm[y]):
                for yy in (y, y + 1):
                    t = (yy - Y[k]) / h
                    row = np.zeros(K)
                    row[k], row[k + 1] = 1 - t, t
                    A.append(sign * row)
                    b.append(sign * xm[y])
    c = np.zeros(K)
    for k in range(K - 1):
        c[k] += (Y[k + 1] - Y[k]) / 2
        c[k + 1] += (Y[k + 1] - Y[k]) / 2
    r = linprog(-sign * c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, N)] * K, method="highs")
    return r.x, float(c @ r.x)


def strip(a, P=3, thr=.5, step=8):
    """a spray of leaves on its twiglet drawn in a cell (alpha a, rows from the top) cut across into P pieces of 4 corners that follow it
    from the foot up: P + 1 lines across, each with a corner on the left and one on the right shared with the next piece, the lines'
    rows and the corners' places those that cover the least (a linear program for the places, a search for the rows). Corners in u
    (across, 0..1) and v (from the bottom, 0..1): left and right of the lowest line first, then upwards"""
    import itertools
    N = a.shape[0]
    on = a > thr
    rows = np.nonzero(on.any(1))[0]
    xmin, xmax = np.full(N, np.inf), np.full(N, -np.inf)
    for y in rows:
        xs = np.nonzero(on[y])[0]
        xmin[y], xmax[y] = xs[0], xs[-1] + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1

    def cover(Y):
        L, al = _side(Y, xmin, 1, N)
        R, ar = _side(Y, xmax, -1, N)
        return ar - al, Y, L, R
    best = min((cover([y0, *c, y1]) for c in itertools.combinations(range(y0 + step, y1 - step + 1, step), P - 1)), key=lambda q: q[0])
    for _ in range(2):                                    # each row to the pixel
        for k in range(1, P):
            for d in range(1 - step, step):
                Y = list(best[1])
                Y[k] += d
                if Y[k - 1] < Y[k] < Y[k + 1]:
                    q = cover(Y)
                    if q[0] < best[0]:
                        best = q
    _, Y, L, R = best
    U = []
    for k in range(P, -1, -1):                            # from the foot up
        l, r = L[k], R[k]
        if r - l < 2:                                     # no line of no width: a triangle of no area
            l, r = max(0, (l + r) / 2 - 1), min(N, (l + r) / 2 + 1)
        U += [(l / N, 1 - Y[k] / N), (r / N, 1 - Y[k] / N)]
    return np.array(U)


def leaf_strips(name, out: Path, P=3):
    """the strip (strip()) of each of the 16 sprays of a species' sheet, kept beside it as leaf_<name>_strip<P>.json"""
    import json
    f = out / f"leaf_{name}_strip{P}.json"
    if f.exists():
        return np.array(json.loads(f.read_text()))
    a = np.asarray(Image.open(out / f"leaf_{name}_c.png").convert("RGBA"))[..., 3] / 255
    N = a.shape[0] // 4
    cells = np.array([strip(a[(c // 4) * N:(c // 4 + 1) * N, (c % 4) * N:(c % 4 + 1) * N], P) for c in range(16)])
    f.write_text(json.dumps(np.round(cells, 5).tolist()))
    return cells


def resized(im, size, filt):
    """a picture at another size, each channel on its own: Pillow resizes RGBA with the alpha multiplied in, which leaves nothing of the
    colour bled out under the cut (dark edges) and turns a detail picture whose fourth channel is 0 (metal) into zeros"""
    if im.mode not in ("RGBA", "LA"):
        return im.resize(size, filt)
    return Image.merge(im.mode, [c.resize(size, filt) for c in im.split()])


def smaller(src: Path, out: Path, size=512, again=False):
    """a copy of a picture with sides of size px (alpha averaged as it is, so that the cut keeps its place): out/<stem>_<size>.png. Written
    over the file itself (the parts' pictures are links to it)"""
    f = out / f"{src.stem}_{size}.png"
    if again or not f.exists() or f.stat().st_mtime < src.stat().st_mtime:
        im = Image.open(src)
        resized(im, (size, size * im.size[1] // im.size[0]), Image.BOX).save(f)
    return f


# ------------------------------------------------------------------ plain: little branches of the fine sheet's leaves
def s2lin(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


SHADE = .1                                                         # how much a leaf darkens those under it on a plain card


def cluster_sheet(name, out: Path, card, size=512, seed=3, tag="plain"):
    """The plain finish's sheet of species `name`: 16 cells, each a little branch carrying the fine sheet's own leaves (or sprays, for a
    species whose fine card is a spray), so that a plain tree's leaves are the fine tree's. card = (length, width, branchlets a side, their
    angle from the twig in degrees, leaves' spacing along a branch as a share of a fine leaf's length) in metres; the card's outline is the
    spray template's (trees_grow.TEMPLATES). Cells 0-11 sound (a few leaves eaten, as the species has them), 12-13 more eaten, 14 some
    yellowing, 15 dry: as the fine sheet's cells, so that trees_grow.Mesher.leaf_mesh picks them alike (14 and 15 carry their own colour).
    Writes leaf_<name>_plain_c.png and _d.png (size px) and leaf_<name>_plain.json: cover (the card's share covered by leaves), leaf_area
    (of one fine leaf, m²), per_card (leaves on a card) -> (c, d, info)"""
    import json
    from scipy.ndimage import map_coordinates
    sp = SPECIES[name]
    fc, fd = out / f"leaf_{name}_c.png", out / f"leaf_{name}_d.png"
    if not fc.exists():
        leaf_sheet(name, out)
    C = np.asarray(Image.open(fc).convert("RGBA"), np.float32) / 255
    Dn = np.asarray(Image.open(fd).convert("RGBA"), np.float32) / 255
    S = C.shape[0] // 4
    src = np.concatenate([s2lin(C[..., :3]), C[..., 3:], Dn[..., :2] * 2 - 1], -1)           # rgb linear, alpha, normal x y
    tpl = template(sp)
    lcell, wcell = sp.petiole + sp.leaf_len, sp.leaf_wid * tpl["w"]
    sound_alpha = float(np.mean([C[(k // 4) * S:(k // 4 + 1) * S, (k % 4) * S:(k % 4 + 1) * S, 3].mean() for k in range(12)]))
    Lc, Wc, nb, ab, gap = card
    pet = .01
    Lcell = Lc + pet
    poly_uv = np.array(TEMPLATES["spray"]["uv"])[TEMPLATES["spray"]["outline"]]
    poly = np.column_stack([(poly_uv[:, 0] - .5) * Wc, poly_uv[:, 1] * Lcell - pet])
    N = size // 4 * 2
    rng = np.random.default_rng(seed + len(name))
    top = leaf_top(sp)
    twig_s = .28 * np.array([1.15, .9, .75])                       # in sound cells the corners' green tints it, as on the fine sprays
    twig_o = lin(sp.twig_tint)
    sheet = np.zeros((4 * N, 4 * N, 6), np.float32)
    covers, counts = [], []
    yy, xx = np.mgrid[0:N, 0:N] + .5
    X = (xx / N - .5) * Wc                                          # card metres of each pixel
    Y = (1 - yy / N) * Lcell - pet
    inside = poly_inside(X, Y, poly)
    px = max(Wc, Lcell) / N
    for c in range(16):
        kind = "sound" if c < 12 else "eaten" if c < 14 else "yellow" if c == 14 else "dry"
        cell = np.zeros((N, N, 6), np.float32)
        cell[..., 4:] = 0
        # the branch: a twig up the card, branchlets off it to both sides in turn, each as long as fits
        cv = rng.normal(0, .04) * Lc
        tip = np.array([cv, .86 * Lc])
        branches = [np.array([[0, -pet], [cv * .6, .45 * Lc], tip])]
        for q, f in enumerate(np.linspace(.14, .72, 2 * nb)):
            sd = 1 if (q + c) % 2 else -1
            b0 = np.array([cv * .6 * f / .45 if f < .45 else cv * .6 + (cv * .4) * (f - .45) / .41, f * .86 * Lc])
            ang = math.radians(ab * (1 - .25 * f) + rng.normal(0, 7))
            d = np.array([sd * math.sin(ang), math.cos(ang)])
            lb = Lc * (.62 - .45 * f) * rng.uniform(.85, 1.1)
            for _ in range(12):
                if poly_inside(np.array([b0[0] + d[0] * lb]), np.array([b0[1] + d[1] * lb]), poly)[0]:
                    break
                lb *= .9
            mid = b0 + d * lb * .5 + np.array([-d[1], d[0]]) * sd * .05 * lb
            branches.append(np.array([b0, mid, b0 + d * lb]))
        # the leaves along them: (foot, direction, size), alternate sides, the last one at each end
        leaves = []
        step = gap * lcell
        for bi, B in enumerate(branches):
            seg = np.diff(B, axis=0)
            sl = np.linalg.norm(seg, axis=1)
            tot = sl.sum()
            s0 = (.3 if bi == 0 else .12) * tot
            n = max(1, int((tot - s0) / step))
            for i in range(n + 1):
                s = min(tot, s0 + i * step + rng.uniform(-.15, .15) * step)
                j = min(int(np.searchsorted(np.cumsum(sl), s)), len(seg) - 1)
                u = (s - (np.cumsum(sl)[j] - sl[j])) / max(sl[j], 1e-9)
                p = B[j] + seg[j] * u
                bd = seg[j] / max(sl[j], 1e-9)
                t = s / tot
                if i == n:
                    a = rng.normal(0, 8)
                else:
                    a = (1 if (i + bi) % 2 else -1) * (55 - 25 * t + rng.normal(0, 9))
                ar = math.radians(a)
                d = np.array([bd[0] * math.cos(ar) - bd[1] * math.sin(ar), bd[0] * math.sin(ar) + bd[1] * math.cos(ar)])
                sz = rng.uniform(.82, 1.08) * (1 - .25 * max(0, t - .7) / .3)
                leaves.append((p, d, sz))
        order = rng.permutation(len(leaves))
        n_on = 0
        for rank, li in enumerate(order):
            p, d, sz = leaves[li]
            # a card of the fine finish stands for a whole sprig, and one looks right at it: what lies underneath is in the shade of the rest. All needles as bright as each other were one solid leaf half a metre wide
            deep = (.5 + .6 * (rank / max(1, len(leaves) - 1)) ** 1.1) * np.exp(rng.normal(0, .08)) if tag == "cluster" else 1.0
            if tag == "fill":                                      # broad leaves close by: without light and dark between them the card was one great leaf
                deep = (.36 + .8 * (rank / max(1, len(leaves) - 1)) ** 1.2) * np.exp(rng.normal(0, .17))
            r = np.array([d[1], -d[0]])
            for _ in range(8):                                     # smaller until it lies inside the card
                L_, W_ = lcell * sz, wcell * sz
                pts = np.array([p + d * L_, p + d * .55 * L_ + r * .38 * W_, p + d * .55 * L_ - r * .38 * W_])
                if poly_inside(pts[:, 0], pts[:, 1], poly).all():
                    break
                sz *= .9
            else:
                continue
            if sz < .45:
                continue
            L_, W_ = lcell * sz, wcell * sz
            corners = np.array([p - r * W_ / 2, p + r * W_ / 2, p + d * L_ - r * W_ / 2, p + d * L_ + r * W_ / 2])
            c0 = int(max(0, np.floor((corners[:, 0].min() / Wc + .5) * N) - 1))
            c1 = int(min(N, np.ceil((corners[:, 0].max() / Wc + .5) * N) + 1))
            r0 = int(max(0, np.floor((1 - (corners[:, 1].max() + pet) / Lcell) * N) - 1))
            r1 = int(min(N, np.ceil((1 - (corners[:, 1].min() + pet) / Lcell) * N) + 1))
            if c1 <= c0 or r1 <= r0:
                continue
            xw, yw = X[r0:r1, c0:c1] - p[0], Y[r0:r1, c0:c1] - p[1]
            flip = rng.random() < .5
            uu = (xw * r[0] + yw * r[1]) / W_ * (-1 if flip else 1) + .5
            vv = (xw * d[0] + yw * d[1]) / L_
            pick = rng.random()
            if kind == "dry":
                k = 15 if pick < .7 else 14
            elif kind == "yellow":
                k = 14 if pick < .4 else int(rng.integers(0, 12))
            elif kind == "eaten":
                k = int(rng.integers(12, 14)) if pick < .45 else int(rng.integers(0, 12))
            else:
                k = int(rng.integers(12, 14)) if pick < sp.eaten * 1.5 else int(rng.integers(0, 12))
            rows = (k // 4) * S + (1 - vv) * S - .5
            cols = (k % 4) * S + uu * S - .5
            ok = (uu >= 0) & (uu <= 1) & (vv >= 0) & (vv <= 1)
            smp = np.stack([map_coordinates(src[..., ch], [rows, cols], order=1, mode="nearest") for ch in range(6)], -1)
            a = np.where(ok & inside[r0:r1, c0:c1], np.clip(smp[..., 3], 0, 1), 0)
            if a.max() < .05:
                continue
            n_on += 1
            rgb = smp[..., :3]
            if k < 14:
                rgb = rgb * np.exp(rng.normal(0, .09)) * np.exp(rng.normal(0, .035, 3)) * deep
                if kind in ("yellow", "dry"):                       # a sound leaf in a cell that carries its own colour: its green in it
                    rgb = rgb * top * 2
            nx = smp[..., 4] * (-1 if flip else 1)
            ny = smp[..., 5]
            ncard = nx[..., None] * r + ny[..., None] * d
            if tag == "fill":                                      # each leaf held its own way: the sun picks out some
                ncard = np.clip(ncard + rng.normal(0, .42, 2), -.9, .9)
            # a little shade from this leaf on those under it, to one side
            sh = np.zeros_like(a)
            o = max(1, int(round(.004 / px)))
            sh[o:, :-o] = a[:-o, o:]
            tgt = cell[r0:r1, c0:c1]
            tgt[..., :3] *= (1 - SHADE * (sh * (tgt[..., 3] > .5) * (1 - a)))[..., None]
            for ch, v in ((slice(0, 3), rgb), (slice(4, 6), ncard)):
                tgt[..., ch] = v * a[..., None] + tgt[..., ch] * (1 - a[..., None])
            tgt[..., 3] = a + tgt[..., 3] * (1 - a)
        # the twig and branchlets under the leaves
        tw = np.zeros((N, N), bool)
        for bi, B in enumerate(branches):
            rr = np.array([.0022, .0016, .001]) if bi == 0 else np.array([.0013, .001, .0008])
            tw |= _segments(X, Y, B, np.maximum(rr, .6 * px))
        tw &= inside
        under = tw & (cell[..., 3] < .5)
        tcol = twig_s if kind in ("sound", "eaten") else twig_o
        cell[..., :3] = np.where(under[..., None], tcol, cell[..., :3])
        cell[..., 4:] = np.where(under[..., None], 0, cell[..., 4:])
        cell[..., 3] = np.maximum(cell[..., 3], under.astype(np.float32))
        covers.append(float(cell[..., 3].mean()))
        counts.append(n_on)
        sheet[(c // 4) * N:(c // 4 + 1) * N, (c % 4) * N:(c % 4 + 1) * N] = cell
    # as bright as the fine leaves: the sound cells' mean colour (linear, by alpha) that of the fine sheet's sound cells, so that a crown
    # doesn't darken when its tile turns plain (the shade between the leaves and the twigs took some 10 to 20 %)
    def mean_of(img, M):
        cells = [img[(k // 4) * M:(k // 4 + 1) * M, (k % 4) * M:(k % 4 + 1) * M].reshape(-1, img.shape[-1]) for k in range(12)]
        q = np.concatenate(cells)
        return (q[:, :3] * q[:, 3:4]).sum(0) / max(q[:, 3].sum(), 1e-6)
    gain = np.clip(mean_of(src[..., :4], S) / np.maximum(mean_of(sheet[..., :4] / np.maximum(sheet[..., 3:4], 1e-4) * (sheet[..., 3:4] > 0) *
                                                                   np.array([1, 1, 1, 0]) + np.concatenate([np.zeros_like(sheet[..., :3]), sheet[..., 3:4]], -1), N), 1e-4),
                   1.0, 1.9 if tag == "cluster" else 1.4)
    sheet[..., :3] *= gain
    # the colour bleeds out under the outline, so that the edge never shows black
    a = sheet[..., 3:4]
    rgbm, w = sheet[..., :3].copy(), a.copy()                         # (the sheet's colour has its alpha multiplied in already)
    for _ in range(6):
        rgbm = rgbm + np.roll(rgbm, 1, 0) + np.roll(rgbm, -1, 0) + np.roll(rgbm, 1, 1) + np.roll(rgbm, -1, 1)
        w = w + np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1)
    rgb = np.where(a > 1e-4, sheet[..., :3] / np.maximum(a, 1e-4), rgbm / np.maximum(w, 1e-6))        # stored with alpha multiplied in
    img = np.concatenate([lin2s(rgb), np.clip(a, 0, 1)], -1)
    pc, pd = out / f"leaf_{name}_{tag}_c.png", out / f"leaf_{name}_{tag}_d.png"
    small = np.asarray(resized(Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA"), (size, size), Image.LANCZOS), np.float32) / 255
    # and once more as stored (thin needles lose some to the smaller picture's edges): its sound cells' mean that of the fine sheet's
    lin_small = np.concatenate([s2lin(small[..., :3]), small[..., 3:]], -1)
    more = np.clip(mean_of(src[..., :4], S) / np.maximum(mean_of(lin_small, size // 4), 1e-4), 1.0, 1.25)
    gain = gain * more
    small[..., :3] = lin2s(np.clip(lin_small[..., :3] * more, 0, 1))
    Image.fromarray(np.round(np.clip(small, 0, 1) * 255).astype(np.uint8), "RGBA").save(pc)
    n = sheet[..., 4:6] / np.maximum(a, 1e-4)
    nz = np.sqrt(np.clip(1 - (n ** 2).sum(-1), 0, 1))
    det = np.stack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, np.full(nz.shape, .5), np.zeros(nz.shape)], -1)
    resized(Image.fromarray(np.round(np.clip(det, 0, 1) * 255).astype(np.uint8), "RGBA"), (size, size), Image.LANCZOS).save(pd)
    info = dict(cover=round(float(np.mean(covers[:12])), 4), leaf_area=round(sound_alpha * lcell * wcell, 7), per_card=round(float(np.mean(counts[:12])), 1),
                card=list(card), gain=np.round(gain, 3).tolist())
    (out / f"leaf_{name}_{tag}.json").write_text(json.dumps(info))
    return pc, pd, info

STAKE_BASE = [1.0, 1.0, 1.0]


def stake_pictures(tex):
    """weathered pine for the stakes of young trees: moss_wood's grain and cracks (Poly Haven, CC0) without its moss, grey-tan, and a height
    picture from it; written once (whole, then renamed: ten processes may ask at once) -> (colour, height)"""
    import os
    c, h = Path(tex) / "stake_c.png", Path(tex) / "stake_h.png"
    if c.exists() and h.exists():
        return c, h
    a = np.asarray(Image.open(RAW / "moss_wood" / "moss_wood_diff_2k.jpg").convert("RGB").resize((1024, 1024), Image.LANCZOS), np.float32) / 255
    L = a @ np.array([.2126, .7152, .0722], np.float32)
    z = (L - L.mean()) / max(L.std(), 1e-4)
    tint = np.array([0.60, 0.55, 0.48], np.float32)                     # sRGB of sun-bleached pine
    col = np.clip(tint[None, None] * (1 + .22 * np.clip(z, -3, 2))[..., None], 0, 1)
    hh = np.clip(.5 + .18 * z, 0, 1)
    for f, arr, mode in ((c, (col * 255).astype(np.uint8), "RGB"), (h, (hh * 255).astype(np.uint8), "L")):
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.png")
        Image.fromarray(arr, mode).save(tmp)
        os.replace(tmp, f)
    return c, h

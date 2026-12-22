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
from trees_grow import SPECIES, leaf_top, lin, template, vnoise  # noqa: E402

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
    }.get(name, lambda t: (t * (1 - t)) ** .6 / .44)
    return np.clip(f(t), 0, 1.2)


def teeth(name):
    return {"cherry": (34, .05), "elm": (22, .07), "plum": (26, .04), "pittosporum": (9, .06)}.get(name, (0, 0))


def spray_masks(sp, k, rng, x, y, poly):
    """a twiglet with sp.spray leaves lying in the card: per pixel the coordinates of the leaf on top (across, along from its blade's foot),
    its length and width, which leaf it is, the twig, and a little shade where one leaf lies over another"""
    n = sp.spray
    lc = sp.petiole + sp.leaf_len
    sl, sw = sp.sleaf
    opp = sp.arrange == "opp"
    tl = .8 * lc - sp.petiole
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
    if opp:
        m = n // 2
        f = np.repeat(np.linspace(.2, .97, m), 2)
        side = np.tile([-1, 1], m)
        a0, a1 = 42, 20
    else:
        f = np.linspace(.12, .97, n)
        side = np.where(np.arange(n) % 2 == 0, -1, 1) * rng.choice([-1, 1])
        a0, a1 = 58, 30
    pet = max(sp.petiole * .6, .002)
    order = rng.permutation(len(f))
    for j in order:
        yb = f[j] * tl
        xb = tx(yb)
        ang = math.radians(a0 + (a1 - a0) * f[j] + rng.normal(0, 6) + (10 if opp and (j // 2) % 2 else 0))
        sz = (1 - .38 * max(0, (f[j] - .72) / .28)) * (.85 + .15 * min(1, f[j] / .3))
        Lj = sl * rng.uniform(.86, 1.08) * sz
        Wj = sw * rng.uniform(.88, 1.08) * sz ** .5
        d = np.array([side[j] * math.sin(ang), math.cos(ang)])
        q = np.array([-d[1], d[0]])
        b = np.array([xb, yb])
        for _ in range(12):                                  # smaller until it fits in the card
            pts = np.array([b + d * (pet + Lj), b + d * (pet + .5 * Lj) + q * Wj * .5, b + d * (pet + .5 * Lj) - q * Wj * .5, b + d * (pet + .8 * Lj) + q * Wj * .35,
                            b + d * (pet + .8 * Lj) - q * Wj * .35])
            if poly_inside(pts[:, 0], pts[:, 1], poly).all():
                break
            Lj *= .92
            Wj *= .95
        dx, dy = x - b[0], y - b[1]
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
            hw = np.where(xl2 * side[j] < 0, hw * np.where(tt < .2, .8, 1), hw)
        bl = (np.abs(xl2) < hw) & (tt > 0) & (tt < 1)
        st = (np.abs(xl) < .0007) & (yl > -pet) & (yl < .02 * Lj)
        mk = bl | st
        # the leaf throws a little shade on what lies under it, to one side
        sh = np.roll(np.roll(mk, 3 * SS, 0), 2 * SS, 1) & ~mk & (blade | stalk)
        shade[sh] *= .78
        shade[mk] = 1
        XS[mk], YL[mk], LL[mk], WW[mk], own[mk] = xl2[mk], yl[mk], Lj, Wj, j
        dome[mk] = np.clip(1 - (xl2[mk] / np.maximum(hw[mk], 1e-4)) ** 2, 0, 1)
        blade |= bl
        stalk = (stalk & ~bl) | (st & ~blade)
    return XS, YL, LL, WW, own, blade, stalk, shade, dome, twig & ~blade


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
        bend = .06 * W * rng.normal() * np.sin(math.pi * np.clip(t, 0, 1))          # a little curved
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
        nv = {"olive": 0, "pittosporum": 9, "magnolia": 14, "elm": 10, "cherry": 9}.get(sp.leaf, 11)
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
        nl = sp.spray
        lk = np.exp(rng.normal(0, .09, nl))[:, None] * np.exp(rng.normal(0, .035, (nl, 3)))
        lk = np.vstack([lk, np.ones((1, 3))])
        rgb = rgb * lk[own]
        rgb = np.where(twig[..., None], .28 * np.array([1.15, .9, .75]), rgb)
        h = h + .35 * dome + .8 * twig
    if kind == "eaten" and sp.spray:
        wob = vnoise(P3, 1.5, k + 7, 2).reshape(u.shape)
        sl, sw = sp.sleaf
        for j in rng.choice(sp.spray, max(1, sp.spray // 3), replace=False):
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
        ys = rng.random(sp.spray + 1) < .55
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
    im = Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA").resize((4 * CELL, 4 * CELL), Image.LANCZOS)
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

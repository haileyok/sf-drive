"""Three layers of the ground's texture arrays that no scan has: fallen leaves, what years leave on a pavement, and ivy.

  python ground_marks.py [litter|marks|ivy|ivyleaves]     -> public/assets/ground/{18,19,20}_{c,d,h}.webp      ($SF_GROUND_TEX: another folder)

Everything in the first two has a rank: a number that is the same all over one leaf or one spot. The shader draws what ranks above a limit, so a
single picture gives a few leaves here and a drift there, and every leaf is either there or not.

litter  2.4 m, leaves and twigs cut from ambientCG's LeafSets, crumbs, cigarette ends.  c: colour (gamma 2.2), filled up between the things;
        h: rank;  d: normal x, y, rank with a soft rim (for the shadow round a leaf)
marks   3.656 m = 4 x 4 slabs of 3 ft, each its own picture.  c: R rank of trodden gum and tar, G cracks and chips, B stains (0.5: none, less:
        darker), h: rank of light specks (droppings, paint);  d: normal x, y, how open the pores are
ivy     1.8 m, some thousand leaves of ambientCG's LeafSet017 and 029, one over the other.  c: colour (gamma 2.2) with the shade between the leaves;
        h: height;  d: normal x, y, roughness
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates

from common import RAW, REPO

S = 2048
OUT = Path(os.environ.get("SF_GROUND_TEX") or REPO / "public/assets/ground")
LITTER, MARKS, IVY = 18, 19, 20


def save(n, c, d, h):
    q = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    q(c).save(OUT / f"{n}_c.webp", quality=95, method=6)
    q(d).save(OUT / f"{n}_d.webp", quality=90, method=6)
    q(h).save(OUT / f"{n}_h.webp", lossless=True, method=6)


def cloud(rng, n, scale, octaves=5):
    """Noise that repeats at the edges, 0..1; the coarsest bumps are `scale` pixels wide."""
    out, amp, tot = np.zeros((n, n), np.float32), 1.0, 0.0
    for o in range(octaves):
        s = scale / 2 ** o
        if s < 1.5:
            break
        a = gaussian_filter(rng.standard_normal((n, n)).astype(np.float32), s / 2.5, mode="wrap")
        out += amp * a / a.std()
        tot += amp * amp
        amp *= 0.55
    return np.clip(0.5 + out / np.sqrt(tot) * 0.2, 0, 1)


# ---- litter --------------------------------------------------------------------------------------------------------

def sprites():
    """Leaves of the scans: [(rgba in 0..1 with grey detail, kind)]."""
    out = []
    for name, kind in (("LeafSet001", "oval"), ("LeafSet010", "plane"), ("LeafSet011", "oval"), ("LeafSet013", "long"), ("LeafSet014", "oval"), ("LeafSet022", "oval"), ("LeafSet024", "oval")):
        d = RAW / "acg_leaf" / "x" / name
        rgb = np.asarray(Image.open(next(d.glob("*Color.jpg"))).convert("RGB"), np.float32) / 255
        op = np.asarray(Image.open(next(d.glob("*Opacity.jpg"))).convert("L"), np.float32) / 255
        lab, n = label(op > 0.5)
        for k in range(1, n + 1):
            at = lab == k
            if at.sum() < 8000:
                continue
            z, x = np.nonzero(at)
            s = np.s_[max(z.min() - 4, 0):z.max() + 5, max(x.min() - 4, 0):x.max() + 5]
            a = np.where(lab[s] == k, op[s], 0)
            g = rgb[s].mean(-1)
            m = g[a > 0.9]
            g = np.clip(g / m.mean(), 0.25, 1.9)
            out.append((np.dstack([g, rgb[s], a]), kind))
    return out


FALLEN = np.array([[92, 62, 38], [118, 84, 50], [140, 104, 62], [74, 50, 32], [158, 128, 78], [104, 74, 56], [128, 92, 40], [54, 40, 30], [150, 122, 58], [96, 98, 48], [84, 96, 44], [166, 146, 104]], float)


def litter(seed=11):
    rng = np.random.default_rng(seed)
    leaves, N = sprites(), S * 2                                      # drawn at twice the size
    m = N / 2.4                                                      # pixels per metre
    col = np.zeros((N, N, 3), np.float32)
    rank, high = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)

    def put(rgb, a, up, r, x, y):
        h, w = a.shape
        zi, xi = (np.arange(h) + int(y)) % N, (np.arange(w) + int(x)) % N
        ix = np.ix_(zi, xi)
        k = a[..., None]
        col[ix] = np.where(a[..., None] > 0.5, rgb, col[ix])
        rank[ix] = np.where(a > 0.5, r, rank[ix])
        high[ix] = np.where(a > 0.5, up, high[ix])

    things = [("leaf", i) for i in range(2300)] + [("bit", i) for i in range(6500)] + [("twig", i) for i in range(210)] + [("butt", i) for i in range(16)] + [("paper", i) for i in range(12)]
    ranks, spots = {}, np.kron(cloud(rng, S, 26, 4), np.ones((2, 2), np.float32))
    for kind, i in things:
        r = rng.random()
        # what is there almost everywhere: crumbs; whole leaves come next, drifts last
        ranks[kind, i] = {"leaf": 0.12 + 0.76 * r ** 1.5, "bit": 0.30 + 0.70 * r, "twig": 0.25 + 0.65 * r, "butt": 0.55 + 0.42 * r, "paper": 0.35 + 0.6 * r}[kind]
    for kind, i in sorted(things, key=lambda t: ranks[t]):
        x, y, r = rng.uniform(0, N), rng.uniform(0, N), ranks[kind, i]
        if kind in ("leaf", "bit"):
            q, form = leaves[int(rng.integers(len(leaves)))]
            if form == "plane" and (kind == "bit" or rng.random() < 0.55):
                q, form = leaves[int(rng.integers(len(leaves)))]
            L = (rng.uniform(0.07, 0.13) if form == "plane" else rng.uniform(0.05, 0.10) if form == "long" else rng.uniform(0.028, 0.075)) * m
            if kind == "bit":                                        # a piece torn off
                L = rng.uniform(0.02, 0.05) * m
            f = L / max(q.shape[:2])
            im = Image.merge("RGBA", [Image.fromarray((np.clip(q[..., c] * (0.5 if c == 0 else 1), 0, 1) * 255).astype(np.uint8)) for c in (0, 1, 2, 4)])
            im = im.resize((max(int(q.shape[1] * f), 2), max(int(q.shape[0] * f), 2)), Image.LANCZOS)
            im = im.rotate(rng.uniform(0, 360), Image.BICUBIC, expand=True)
            a = np.asarray(im, np.float32) / 255
            if kind == "bit":
                h = max(int(rng.uniform(0.003, 0.013) * m), 3)
                z0, x0 = (int(rng.integers(0, max(s - h, 1))) for s in a.shape[:2])
                a = a[z0:z0 + h, x0:x0 + int(h * rng.uniform(0.7, 1.6)) + 1].copy()
                zz, xx = np.mgrid[-1:1:a.shape[0] * 1j, -1:1:a.shape[1] * 1j]
                a[..., 3] *= (zz ** 2 + xx ** 2 + 0.7 * np.sin(5 * xx + r * 60) * np.sin(4 * zz + r * 90) < 0.9)
            g = a[..., 0] * 2
            t = FALLEN[int(rng.integers(len(FALLEN)))] / 255 * rng.uniform(0.75, 1.25)
            own = np.clip(a[..., 1:3], 0, 1).mean(-1, keepdims=True)
            zz, xx = np.mgrid[-1:1:a.shape[0] * 1j, -1:1:a.shape[1] * 1j]
            w = rng.uniform(0, 6.28)
            bow = np.cos(w) * xx + np.sin(w) * zz                    # it lies curled: one side up, darker on the other
            rgb = np.clip(t * (0.30 + 0.70 * g[..., None]) * (1 + 0.22 * bow[..., None]), 0, 1)
            zi, xi = int(rng.integers(0, N - a.shape[0])), int(rng.integers(0, N - a.shape[1]))
            blot = 0.55 + 0.9 * spots[zi:zi + a.shape[0], xi:xi + a.shape[1]]
            put(rgb * blot[..., None], a[..., 3], 0.5 + 0.35 * bow + 0.18 * (g - 1), r, x, y)
        elif kind == "twig":
            L, w = rng.uniform(0.02, 0.11) * m, rng.uniform(0.0015, 0.0035) * m
            im = Image.new("L", (int(L * 1.1) + 8,) * 2)
            d = ImageDraw.Draw(im)
            an, c = rng.uniform(0, np.pi), im.size[0] / 2
            pts = [(c + np.cos(an) * L * s + rng.normal(0, L * 0.02), c + np.sin(an) * L * s + rng.normal(0, L * 0.02)) for s in np.linspace(-0.5, 0.5, 6)]
            d.line(pts, fill=255, width=max(int(w), 2), joint="curve")
            a = np.asarray(im, np.float32) / 255
            t = np.array([[86, 66, 50], [60, 46, 38], [120, 98, 74]][int(rng.integers(3))]) / 255
            put(np.broadcast_to(t * rng.uniform(0.8, 1.2), a.shape + (3,)), a, 0.7, r, x, y)
        else:
            w, L = (0.0078 * m, rng.uniform(0.02, 0.034) * m) if kind == "butt" else (rng.uniform(0.012, 0.05) * m, rng.uniform(0.02, 0.07) * m)
            k = int(np.hypot(w, L)) + 6
            zz, xx = np.mgrid[-k / 2:k / 2:k * 1j, -k / 2:k / 2:k * 1j]
            an = rng.uniform(0, 6.28)
            u, v = np.cos(an) * xx + np.sin(an) * zz, -np.sin(an) * xx + np.cos(an) * zz
            if kind == "paper":
                v = v + 0.12 * w * np.sin(u / L * 9 + r * 30)
            a = ((np.abs(u) < L / 2) & (np.abs(v) < w / 2)).astype(np.float32)
            t = np.where((u > L * 0.12)[..., None], [0.72, 0.52, 0.28], [0.80, 0.78, 0.74]) if kind == "butt" else np.broadcast_to(np.array([[0.74, 0.73, 0.70], [0.70, 0.66, 0.56], [0.55, 0.60, 0.66]][int(rng.integers(3))]), a.shape + (3,))
            put(t * (1 - 0.5 * (2 * v / w)[..., None] ** 2 * (kind == "butt")) * rng.uniform(0.7, 1.0), a, 0.6 + 0.3 * (1 - (2 * v / w) ** 2), r, x, y)
    # colour runs on between the things, or their rims would turn dark further away
    i = distance_transform_edt(rank == 0, return_distances=False, return_indices=True)
    fill = col[tuple(i)]
    gz, gx = np.gradient(gaussian_filter(high + 0.9 * (rank > 0), 1.2, mode="wrap"))
    half = lambda a: a.reshape(S, 2, S, 2, -1).mean((1, 3)).squeeze()
    soft_ = gaussian_filter(np.maximum(rank, 0), 5, mode="wrap")
    c, r = half(fill), half(rank)
    d = np.dstack([0.5 - 0.5 * np.clip(half(gx) * 2.2, -0.85, 0.85), 0.5 - 0.5 * np.clip(half(gz) * 2.2, -0.85, 0.85), np.maximum(half(soft_), 0)])
    save(LITTER, c, d, r)
    print("litter:", len(things), "things; share covered at rank > 0.9, 0.7, 0.5, 0.3, 0.1:", [round(float((r > t).mean()), 3) for t in (0.9, 0.7, 0.5, 0.3, 0.1)])


# ---- marks ---------------------------------------------------------------------------------------------------------

def blob(rng, r, rough=0.35):
    """An uneven round spot in a small square: -1..1 like a distance, positive inside."""
    k = int(r * 3.2) + 5
    z, x = np.mgrid[0:k, 0:k] - (k - 1) / 2
    an, d = np.arctan2(z, x), np.hypot(z, x * rng.uniform(0.75, 1.3))
    f = sum(rng.normal(0, rough / n) * np.cos(n * an + rng.uniform(0, 6.28)) for n in range(2, 8))
    return np.clip((r * (1 + f) - d) / 1.2, -1, 1)


def marks(seed=5):
    rng = np.random.default_rng(seed)
    q = S // 4
    gum, crack, stain, light = (np.zeros((S, S), np.float32) for _ in range(4))
    fine, mid = cloud(rng, S, 24), cloud(rng, S, 90)
    leaves = [s for s, k in sprites() if k != "plane"]

    def add(img, b, x, y, v, cell=None):
        k = len(b)
        z, u = np.arange(k) + int(y) - k // 2, np.arange(k) + int(x) - k // 2
        if cell is not None:                                         # stays on its slab
            ok = np.ix_((z // q == cell[1]) & (z >= 0), (u // q == cell[0]) & (u >= 0))
            b = b[ok]
            z, u = z[(z // q == cell[1]) & (z >= 0)], u[(u // q == cell[0]) & (u >= 0)]
        ix = np.ix_(z % S, u % S)
        img[ix] = np.maximum(img[ix], np.clip(b * 0.5 + 0.5, 0, 1) * v) if v > 0 else img[ix] + b * v
        return ix

    for cy in range(4):
        for cx in range(4):
            n, x0, y0 = cy * 4 + cx, cx * q, cy * q
            # gum: a few big ones, more small ones
            for _ in range(int(rng.integers(14, 46))):
                r = rng.uniform(3.2, 6.5) if rng.random() < 0.7 else rng.uniform(6.5, 11)
                add(gum, blob(rng, r, 0.30), x0 + rng.uniform(8, q - 8), y0 + rng.uniform(8, q - 8), rng.uniform(0.25, 1.0))
            # cracks: none on the first six slabs, then more and more
            for _ in range(0 if n < 6 else 1 if n < 11 else 2 if n < 14 else 4):
                side = int(rng.integers(4))
                p = np.array([[rng.uniform(0.1, 0.9), 0.0], [1.0, rng.uniform(0.1, 0.9)], [rng.uniform(0.1, 0.9), 1.0], [0.0, rng.uniform(0.1, 0.9)]][side])
                an = [np.pi / 2, np.pi, -np.pi / 2, 0][side] + rng.normal(0, 0.55)
                todo = [(p * q, an, rng.uniform(0.35, 1.5) * q, rng.uniform(0.9, 1.9))]
                while todo:
                    p, an, L, w = todo.pop()
                    s, base = 0.0, an
                    while s < L and 0 <= p[0] <= q and 0 <= p[1] <= q:
                        step = rng.uniform(2, 6)
                        an = base + 0.75 * (an - base) + rng.normal(0, 0.42)
                        o, p, s = p, p + step * np.array([np.cos(an), np.sin(an)]), s + step
                        for t in np.linspace(0, 1, 5):
                            z, u = p * t + o * (1 - t)
                            ww = w * (0.55 + 0.9 * fine[int(y0 + u) % S, int(x0 + z) % S]) * min(1, (L - s) / (0.25 * L) + 0.25)
                            k = int(ww + 2)
                            a, b = int(x0 + z), int(y0 + u)
                            zz, xx = np.mgrid[b - k:b + k + 1, a - k:a + k + 1]
                            v = np.clip(ww + 0.5 - np.hypot(xx - (x0 + z), zz - (y0 + u)), 0, 1)
                            ok = (zz >= y0) & (zz < y0 + q) & (xx >= x0) & (xx < x0 + q)
                            crack[zz[ok], xx[ok]] = np.maximum(crack[zz[ok], xx[ok]], v[ok])
                        if rng.random() < 0.010 * step / 4 and w > 0.8:
                            todo.append((p.copy(), an + rng.choice([-1, 1]) * rng.uniform(0.6, 1.3), L * rng.uniform(0.2, 0.5), w * 0.7))
                        if rng.random() < 0.02:                       # a chip broken off its edge
                            add(crack, blob(rng, rng.uniform(2, 5), 0.5), x0 + p[0], y0 + p[1], 0.75, (cx, cy))
            if n in (5, 9, 13, 15):                                  # corner gone
                b = blob(rng, rng.uniform(14, 34), 0.35)
                add(crack, b, x0 + q * rng.integers(2), y0 + q * rng.integers(2), 0.55, (cx, cy))
            for _ in range(int(rng.integers(3, 14))):                # pits
                add(crack, blob(rng, rng.uniform(1.2, 3.2), 0.4), x0 + rng.uniform(4, q - 4), y0 + rng.uniform(4, q - 4), rng.uniform(0.4, 0.8), (cx, cy))
            # stains: spills with a tide mark, drips in a line, prints of wet leaves
            for _ in range(int(rng.integers(1, 5))):
                r = rng.uniform(18, 110)
                k = int(r * 3) + 8
                zz, xx = np.mgrid[0:k, 0:k] - (k - 1) / 2
                an = np.arctan2(zz, xx)
                f = sum(rng.normal(0, 0.22 / m) * np.cos(m * an + rng.uniform(0, 6.28)) for m in range(1, 9))
                d = np.hypot(zz, xx) / (r * (1 + f))
                px, py = int(x0 + rng.uniform(0, q)), int(y0 + rng.uniform(0, q))
                ix = np.ix_((np.arange(k) + py - k // 2) % S, (np.arange(k) + px - k // 2) % S)
                e = d + (mid[ix] - 0.5) * 0.9 + (fine[ix] - 0.5) * 0.35
                wide = rng.uniform(0.12, 0.9)                        # some have an edge, most fade out
                body = np.clip((1.0 - e) / wide, 0, 1)
                body = body * body * (3 - 2 * body) * (0.25 + 0.75 * np.clip(fine[ix] * 1.6 - 0.2, 0, 1))
                rim = np.exp(-((e - 0.95) / 0.06) ** 2) * (wide < 0.3) * np.clip(mid[ix] * 2.5 - 0.8, 0, 1)
                stain[ix] -= rng.uniform(0.04, 0.17) * body + rng.uniform(0.0, 0.13) * rim
            if rng.random() < 0.6:
                p, an = np.array([x0 + rng.uniform(0, q), y0 + rng.uniform(0, q)]), rng.uniform(0, 6.28)
                for _ in range(int(rng.integers(5, 22))):
                    p = p + rng.uniform(6, 40) * np.array([np.cos(an), np.sin(an)]) + rng.normal(0, 5, 2)
                    add(stain, np.clip(blob(rng, rng.uniform(1.5, 7), 0.25), 0, 1), p[0], p[1], -rng.uniform(0.12, 0.35))
            for _ in range(int(rng.integers(0, 9))):
                s = leaves[int(rng.integers(len(leaves)))]
                L = rng.uniform(16, 42)
                im = Image.fromarray((s[..., 4] * 255).astype(np.uint8)).resize((max(int(s.shape[1] / max(s.shape) * L), 2), max(int(s.shape[0] / max(s.shape[:2]) * L), 2)), Image.LANCZOS).rotate(rng.uniform(0, 360), Image.BICUBIC, expand=True).filter(ImageFilter.GaussianBlur(0.9))
                a = np.asarray(im, np.float32) / 255
                k = max(a.shape)
                b = np.zeros((k, k), np.float32)
                b[:a.shape[0], :a.shape[1]] = a
                add(stain, b, x0 + rng.uniform(0, q), y0 + rng.uniform(0, q), -rng.uniform(0.05, 0.20))
            for _ in range(int(rng.integers(2, 9))):
                r = rng.uniform(1.2, 3) if rng.random() < 0.6 else rng.uniform(3, 9)
                x, y, v = x0 + rng.uniform(8, q - 8), y0 + rng.uniform(8, q - 8), rng.uniform(0.3, 1)
                add(light, blob(rng, r, 0.55), x, y, v)
                for _ in range(int(rng.integers(0, 7)) if r > 3 else 0):      # it splashed
                    add(light, blob(rng, rng.uniform(1, 2), 0.3), x + rng.normal(0, r * 1.7), y + rng.normal(0, r * 1.7), v)
    crack = np.clip(crack, 0, 1)
    b = np.clip(0.5 + stain + 0.10 * (mid - 0.5) + 0.06 * (fine - 0.5), 0, 1)
    gz, gx = np.gradient(gaussian_filter(-crack + 0.25 * gum, 0.9, mode="wrap"))
    d = np.dstack([0.5 - 0.5 * np.clip(gx * 2.4, -0.9, 0.9), 0.5 - 0.5 * np.clip(gz * 2.4, -0.9, 0.9), fine])
    save(MARKS, np.dstack([gum, crack, b]), d, light)
    print("marks: gum above 0.6", round(float((gum > 0.6).mean()), 4), "cracks", round(float((crack > 0.5).mean()), 4), "stained", round(float((b < 0.42).mean()), 3), "light", round(float((light > 0.5).mean()), 4))


# ---- ivy -----------------------------------------------------------------------------------------------------------

def ivy(seed=3):
    rng = np.random.default_rng(seed)
    N = S * 2
    m = N / 1.8
    leaves = []
    for name in ("LeafSet017", "LeafSet029"):
        d = RAW / "acg_leaf" / "x" / name
        rgb, nor = (np.asarray(Image.open(next(d.glob(f"*{k}.jpg"))).convert("RGB"), np.float32) / 255 for k in ("Color", "NormalGL"))
        op = np.asarray(Image.open(next(d.glob("*Opacity.jpg"))).convert("L"), np.float32) / 255
        lab, n = label(op > 0.5)
        for k in range(1, n + 1):
            at = lab == k
            if at.sum() > 8000:
                z, x = np.nonzero(at)
                s = np.s_[max(z.min() - 4, 0):z.max() + 5, max(x.min() - 4, 0):x.max() + 5]
                c = rgb[s] ** 2.2
                c = c / (c[at[s]] @ [0.3, 0.6, 0.1]).mean()
                leaves.append((np.clip(c * 0.25, 0, 1) ** (1 / 2.2), np.where(at[s], op[s], 0), nor[s]))
    col, nrm, high = np.full((N, N, 3), 0.012, np.float32), np.zeros((N, N, 2), np.float32), np.zeros((N, N), np.float32)
    big = cloud(rng, N // 8, 60, 3)
    todo = 5200
    for i in range(todo):
        up = i / todo                                                # from the ground to the top
        c, a, q = leaves[int(rng.integers(len(leaves)))]
        x, y = rng.uniform(0, N), rng.uniform(0, N)
        lush = big[int(y) // 8, int(x) // 8]
        young = up > 0.80 and rng.random() < 0.35
        L = rng.uniform(0.032, 0.072) * m * (0.62 if young else 1) * (0.8 + 0.5 * lush)
        turn, f = rng.uniform(0, 360), L / max(a.shape)
        size = (max(int(a.shape[1] * f), 3), max(int(a.shape[0] * f), 3))
        im = lambda v: np.asarray(Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize(size, Image.LANCZOS).rotate(turn, Image.BICUBIC, expand=True), np.float32) / 255
        c, a, q = im(c), im(a), im(q)
        w = np.radians(turn)                                         # the scan's normals turn with the leaf
        qx, qy = q[..., 0] * 2 - 1, q[..., 1] * 2 - 1
        det = np.stack([np.cos(w) * qx - np.sin(w) * qy, np.sin(w) * qx + np.cos(w) * qy], -1)
        tilt = rng.normal(0, 0.28, 2)
        zz, xx = np.mgrid[-1:1:a.shape[0] * 1j, -1:1:a.shape[1] * 1j]
        ix = np.ix_((np.arange(a.shape[0]) + int(y)) % N, (np.arange(a.shape[1]) + int(x)) % N)
        # its shadow first, a little to one side
        k = int(0.012 * m)
        shade = gaussian_filter(np.pad(a, 2 * k), k * 0.8)
        jx = np.ix_((np.arange(shade.shape[0]) + int(y) - 2 * k + k // 2) % N, (np.arange(shade.shape[1]) + int(x) - 2 * k + k // 3) % N)
        col[jx] *= 1 - 0.50 * shade[..., None]
        t = np.array([0.080, 0.128, 0.040]) if young else np.array([0.040, 0.072, 0.028]) * rng.uniform(0.7, 1.3)
        if rng.random() < 0.035:
            t = np.array([0.150, 0.105, 0.040])                      # a dying one
        lin = (c ** 2.2) / 0.25
        lin = lin * t / np.maximum(np.array([0.72, 1.12, 0.60]), 0.1)
        on = a[..., None] > 0.5
        col[ix] = np.where(on, lin * (0.55 + 0.45 * up), col[ix])
        nrm[ix] = np.where(on, tilt + det * 0.8, nrm[ix])
        high[ix] = np.where(on[..., 0], 0.15 + 0.7 * up + 0.12 * (tilt[0] * xx + tilt[1] * zz), high[ix])
    half = lambda v: v.reshape(S, 2, S, 2, -1).mean((1, 3)).squeeze()
    c, n, h = half(col), half(nrm), half(high)
    print("ivy: mean colour", c.reshape(-1, 3).mean(0).round(4), "bare", round(float((high == 0).mean()), 4))
    save(IVY, np.clip(c, 0, 1) ** (1 / 2.2), np.dstack([0.5 + 0.5 * np.clip(n, -0.95, 0.95), np.full(h.shape, 0.55) + 0.25 * (1 - h)]), h)


def ivyleaves(px=256):
    """ivy_leaves.webp: 4 x 2 single leaves with their outline in alpha, the stalk at the bottom, for the leaves that stand on the beds (src/world/ivy.ts)."""
    from scipy.ndimage import distance_transform_edt

    sheet = np.zeros((2 * px, 4 * px, 4), np.float32)
    dark, young, old = (0.042, 0.070, 0.026), (0.062, 0.112, 0.030), (0.170, 0.125, 0.030)
    # scan, position of the leaf in it (row, column), quarter turns, mean colour
    pick = [("LeafSet017", (350, 440), 0, dark), ("LeafSet017", (1070, 480), 0, dark), ("LeafSet017", (1700, 1520), 0, dark), ("LeafSet017", (1050, 1570), 0, young),
            ("LeafSet029", (345, 350), 1, young), ("LeafSet029", (1020, 1710), 1, dark), ("LeafSet029", (1020, 1030), 1, dark), ("LeafSet029", (1700, 1070), 1, old)]
    for i, (name, at, turn, tone) in enumerate(pick):
        d = RAW / "acg_leaf" / "x" / name
        rgb = np.asarray(Image.open(next(d.glob("*Color.jpg"))).convert("RGB"), np.float32) / 255
        op = np.asarray(Image.open(next(d.glob("*Opacity.jpg"))).convert("L"), np.float32) / 255
        lab, _ = label(op > 0.5)
        on = lab == lab[at]
        assert lab[at] > 0, (name, at)
        z, x = np.nonzero(on)
        s = np.s_[z.min():z.max() + 1, x.min():x.max() + 1]
        a, c = np.where(on[s], op[s], 0), rgb[s] ** 2.2
        inside = a > 0.95
        c = c * np.array(tone) / c[inside].mean(0) * 0.65 + c / (c[inside] @ [0.3, 0.6, 0.1]).mean() * np.dot(tone, [0.3, 0.6, 0.1]) * 0.35
        c[..., 2] = np.minimum(c[..., 2], 0.7 * c[..., 1])                       # the gain for blue turned dead spots violet
        j = distance_transform_edt(~inside, return_distances=False, return_indices=True)          # the leaf's colour goes on past its rim
        im = np.rot90(np.dstack([c[j[0], j[1]], a]), turn)
        f = (px - 12) / max(im.shape[:2])
        size = (int(im.shape[1] * f), int(im.shape[0] * f))
        im = np.dstack([np.asarray(Image.fromarray(im[..., k]).resize(size, Image.BOX if f < 0.5 else Image.LANCZOS)) for k in range(4)])
        cell = np.empty((px, px, 4), np.float32)
        cell[:] = [*tone, 0]
        o = ((px - size[0]) // 2, px - 6 - size[1])
        cell[o[1]:o[1] + size[1], o[0]:o[0] + size[0]] = im
        r, q = divmod(i, 4)
        sheet[r * px:(r + 1) * px, q * px:(q + 1) * px] = cell
    sheet[..., :3] = np.clip(sheet[..., :3], 0, 1) ** (1 / 2.2)
    Image.fromarray((np.clip(sheet, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(OUT / "ivy_leaves.webp", quality=92, method=6, exact=True)
    print("ivy_leaves.webp", sheet.shape)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (litter, marks, ivy, ivyleaves):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

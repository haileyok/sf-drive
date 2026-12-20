"""Strands drawn into one texture for all hair of all people: hair_atlas.py [size] -> WORK/hair_atlas.png
   Eight columns, root at the top. red: shade of the strand, green: how far on top it lies, blue: slope across (0.5 = straight down), alpha: covered.
   A column is about 20 mm wide, so a hair is one texel: no strand is thicker than a real one."""
import sys, os
import numpy as np
from numba import njit
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import WORK

COLS = 8


@njit(cache=True)
def draw(A, X, W, shade, top, S0):
    """X (strands, steps): place across in fine texels, per row; W: width per row. Back to front."""
    n, H = X.shape
    for i in range(n):
        for y in range(H):
            w = W[i, y]
            if w <= 0.02: continue
            x = X[i, y]; sl = X[i, min(y + 2, H - 1)] - X[i, max(y - 2, 0)]; sl = sl / 4; half = w * .5
            a = int(np.floor(x - half - .5)); b = int(np.ceil(x + half + .5))
            for c in range(max(a, 0), min(b, S0 - 1) + 1):
                k = min(1., max(0., half + .5 - abs(c + .5 - x))) * min(1., w)
                if k <= 0: continue
                r = 1 - k; e = abs(c + .5 - x) / max(half, .5); s = shade[i] * (1 - .25 * e * e)
                A[y, c, 0] = A[y, c, 0] * r + s * k; A[y, c, 1] = A[y, c, 1] * r + top[i] * k; A[y, c, 2] = A[y, c, 2] * r + min(1., max(0., .5 + sl * .5)) * k; A[y, c, 3] = A[y, c, 3] * r + k


def noise(rg, n, H, knots):
    k = rg.normal(0, 1, (n, knots + 3)); t = np.linspace(0, knots - 1e-6, H); i = t.astype(int); f = t - i; f = f * f * (3 - 2 * f)
    return k[:, i] * (1 - f) + k[:, i + 1] * f


def strip(rg, H, S0, n, spread=.46, clumps=9, frizz=.02, sway=.05, length=(.80, 1.0), width=(1.7, 2.8), taper=.25, tight=.55, edge=0, start=0.):
    """n strands gathered into locks. Lengths of one column = 1 across; frizz, sway likewise"""
    t = np.linspace(0, 1, H); c0 = rg.uniform(-spread, spread, clumps); which = rg.integers(clumps, size=n); x0 = rg.uniform(-spread, spread, n)
    g = tight * np.clip(t * 1.6, 0, 1)[None] * rg.uniform(.4, 1, n)[:, None]; cx = c0[:, None] + noise(rg, clumps, H, 4) * sway
    x = x0[:, None] * (1 - g) + (cx[which] + rg.normal(0, .035, n)[:, None]) * g + noise(rg, n, H, 7) * frizz + noise(rg, n, H, 22) * frizz * .22
    L = rg.uniform(*length, n)[:, None]; b = rg.uniform(0, start, n)[:, None] if start else 0
    w = rg.uniform(*width, n)[:, None] * np.clip((L - t) / taper, 0, 1) ** .55 * np.clip((t - b) / .02 + (0 if start else 1), 0, 1)
    if edge: w = w * np.clip((.5 - np.abs(x)) / edge, 0, 1)
    A = np.zeros((H, S0, 4), np.float32); top = np.sort(rg.random(n)); q = np.clip(.5 + rg.normal(0, .19, n), .05, 1); draw(A, ((x + .5) * S0).astype(np.float64), w.astype(np.float64), q, top, S0); return A


if __name__ == "__main__":
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 2048; K = 2; H = S * K; S0 = H // COLS; rg = np.random.default_rng(4); u = S / 2048
    w = lambda a, b: (a * u, b * u); o = []
    o.append(strip(rg, H, S0, 520, .50, 16, .012, .02, (1.2, 1.3), w(1.9, 3.0), tight=.35))                                    # 0 closed: the layer on the scalp
    o.append(strip(rg, H, S0, 300, .44, 11, .018, .04, (.86, 1.02), w(1.8, 2.9), tight=.6, edge=.04))                           # 1 full lock
    o.append(strip(rg, H, S0, 210, .42, 8, .022, .05, (.74, 1.0), w(1.8, 2.8), tight=.7, edge=.05))                             # 2 lock with gaps
    o.append(strip(rg, H, S0, 110, .42, 6, .03, .07, (.62, 1.0), w(1.7, 2.6), tight=.75, edge=.05))                             # 3 loose
    o.append(strip(rg, H, S0, 46, .43, 5, .04, .10, (.5, 1.0), w(1.6, 2.4), tight=.6, edge=.06))                                # 4 thin
    o.append(strip(rg, H, S0, 11, .40, 11, .06, .12, (.4, 1.0), w(1.5, 2.2), tight=.2, edge=.08))                               # 5 single hairs
    o.append(strip(rg, H, S0, 90, .47, 40, .02, .05, (.25, .95), w(1.6, 2.6), taper=.5, tight=.2, edge=.05, start=.35))         # 6 short hairs along the hairline, brows
    # 7 lashes: single tapered hairs in small groups, thick at the root
    n = 26; t = np.linspace(0, 1, H)[None]; x0 = (np.arange(n) + .5 + rg.uniform(-.32, .32, n)) / n - .5; b = rg.uniform(-.05, .05, n)[:, None]; L = rg.uniform(.62, 1.0, n)[:, None]
    A = np.zeros((H, S0, 4), np.float32); draw(A, ((x0[:, None] + b * t ** 1.5 + .5) * S0).astype(np.float64), (9.5 * u * np.clip((L - t) / L, 0, 1) ** .8), np.full(n, .5), np.full(n, .5), S0); o.append(A)
    A = np.concatenate(o, 1); P = A.reshape(S, K, S, K, 4).mean((1, 3)); a = P[..., 3:4]; C = P[..., :3] / np.maximum(a, 1e-4)
    # colour below the holes: from the neighbours, or the borders of strands go dark in the smaller maps
    from scipy.ndimage import gaussian_filter
    f = np.zeros_like(C); m = np.zeros_like(a)
    for s in (1.5, 5, 20):
        g = np.stack([gaussian_filter(P[..., k], (s * 2, s)) for k in range(3)], -1); q = gaussian_filter(a[..., 0], (s * 2, s))[..., None]; f += (1 - m) * g / np.maximum(q, 1e-5) * (q > 1e-3); m = np.maximum(m, (q > 1e-3))
    C = np.where(a > .02, C, f); Image.fromarray(np.round(np.clip(np.concatenate([C, a], -1), 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/hair_atlas.png")
    print("covered", [round(float(P[:, i * S // COLS:(i + 1) * S // COLS, 3].mean()), 3) for i in range(COLS)])

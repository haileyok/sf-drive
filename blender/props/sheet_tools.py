"""Small helpers for texture sheets painted in numpy."""
import numpy as np
from scipy.ndimage import gaussian_filter


def lin(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def noise(rng, h, w, s, mode=("nearest", "wrap")):
    p = int(3 * (s[0] if isinstance(s, tuple) else s)) + 1  # wider than needed: the border of a blurred field is livelier than its middle
    q = 0 if mode == "wrap" or mode[1] == "wrap" else int(3 * (s[1] if isinstance(s, tuple) else s)) + 1
    p = 0 if mode == "wrap" else p
    a = gaussian_filter(rng.standard_normal((h + 2 * p, w + 2 * q)), s, mode=("wrap", "wrap"))
    a = a[p:p + h, q:q + w]
    return a / a.std()


def mix(a, b, k):
    k = np.clip(k, 0, 1)
    return a * (1 - k[..., None]) + np.asarray(b) * k[..., None]


def polys(d, g, ox, oy, sc, fill, bg):
    for p in getattr(g, "geoms", [g]):
        if p.is_empty:
            continue
        d.polygon([(ox + a * sc, oy - b * sc) for a, b in p.exterior.coords], fill=fill)
        for q in p.interiors:
            d.polygon([(ox + a * sc, oy - b * sc) for a, b in q.coords], fill=bg)


def normals(h, k):
    """height in pixels -> tangent-space normal, +y up the picture"""
    gy, gx = np.gradient(h)
    n = np.stack([-gx * k, gy * k, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)

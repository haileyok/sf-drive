"""Closed outlines drawn in a flat view of the car, and their signed distance (negative inside)."""
import numba as nb
import numpy as np
from surf import crv

VIEWS = {"side": 90, "front": 0, "top": None}


def flat(view, P):
    """(u, v) of points in a view: "side" = (Y, Z), "front" = (X, Z), "top" = (X, Y), a number = azimuth from the front, u to the car's left/back"""
    a = VIEWS.get(view, view) if isinstance(view, str) else view
    if a is None:
        return np.stack([P[..., 0], P[..., 1]], -1)
    a = np.radians(a)
    return np.stack([P[..., 0] * np.cos(a) + P[..., 1] * np.sin(a), P[..., 2]], -1)


def rnd(pts, n=7):
    """corner points (u, v[, r]) -> outline with corners rounded to about r"""
    q = [tuple(p) + (0,) * (3 - len(p)) for p in pts]
    out = []
    for i, (x, y, r) in enumerate(q):
        p, a, b = np.array([x, y]), np.array(q[i - 1][:2]), np.array(q[(i + 1) % len(q)][:2])
        if r <= 0:
            out.append(p)
            continue
        da, db = a - p, b - p
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        half = np.arccos(np.clip(da @ db / la / lb, -1, 1)) / 2
        t = min(r / max(np.tan(half), 1e-3), .49 * la, .49 * lb)
        A, B = p + da / la * t, p + db / lb * t
        w = np.sin(half)  # exact arc as a rational quadratic
        for s in np.linspace(0, 1, n):
            k = np.array([(1 - s) ** 2, 2 * s * (1 - s) * w, s * s])
            out.append((k[0] * A + k[1] * p + k[2] * B) / k.sum())
    return np.array(out)


def curve(pts, n=24):
    """smooth open curve through control polygon pts (ends are hit)"""
    from scipy.interpolate import BSpline
    p = np.asarray(pts, float)
    m, k = len(p), min(3, len(p) - 1)
    t = np.concatenate([np.zeros(k), np.linspace(0, 1, m - k + 1), np.ones(k)])
    return BSpline(t, p, k)(np.linspace(0, 1, n))


def join(*parts):
    return np.concatenate([np.atleast_2d(np.asarray(p, float))[:, :2] for p in parts])


@nb.njit(cache=True, parallel=True, fastmath=True)
def _sd(q, p):
    out = np.empty(len(q))
    m = len(p)
    for i in nb.prange(len(q)):
        x, y = q[i, 0], q[i, 1]
        best, inside = 1e18, False
        for j in range(m):
            ax, ay = p[j, 0], p[j, 1]
            bx, by = p[(j + 1) % m, 0], p[(j + 1) % m, 1]
            ex, ey = bx - ax, by - ay
            L = ex * ex + ey * ey
            t = 0.0 if L == 0 else min(1.0, max(0.0, ((x - ax) * ex + (y - ay) * ey) / L))
            dx, dy = x - ax - t * ex, y - ay - t * ey
            best = min(best, dx * dx + dy * dy)
            if (ay > y) != (by > y) and x < ex * (y - ay) / (by - ay) + ax:
                inside = not inside
        d = np.sqrt(best)
        out[i] = -d if inside else d
    return out


def sd(q, p):
    q = np.asarray(q, float)
    return _sd(q.reshape(-1, 2).copy(), np.asarray(p, float).copy()).reshape(q.shape[:-1])


class Field:
    """signed distance on a fine grid, for use inside the surface function"""

    def __init__(self, p, pad=.12, h=.004):
        self.lo = p.min(0) - pad
        n = np.ceil((p.max(0) + pad - self.lo) / h).astype(int) + 1
        u, v = np.meshgrid(self.lo[0] + h * np.arange(n[0]), self.lo[1] + h * np.arange(n[1]), indexing="ij")
        from scipy.ndimage import spline_filter
        self.g, self.h, self.pad = spline_filter(sd(np.stack([u, v], -1), p), 3), h, pad

    def __call__(self, uv):
        from scipy.ndimage import map_coordinates
        c = (uv - self.lo) / self.h
        n = np.array(self.g.shape) - 1
        ok = np.all((c >= 0) & (c <= n), -1)
        out = np.full(uv.shape[:-1], self.pad)
        out[ok] = map_coordinates(self.g, c[ok].T, order=3, prefilter=False)
        return out

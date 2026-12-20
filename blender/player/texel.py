"""Tools in numba for maps: triangles into texture space, noise and cells in space (so that no seam shows), small spots scattered over a skin."""
import numpy as np
from numba import njit, prange

M32 = np.uint64(0xffffffff)


@njit(cache=True)
def hash3(i, j, k, s):
    """unsigned all the way: numba turns signed with unsigned into a float and the low bits are lost"""
    h = (np.uint64(np.int64(i)) * np.uint64(374761393) + np.uint64(np.int64(j)) * np.uint64(668265263) + np.uint64(np.int64(k)) * np.uint64(1440670441) + np.uint64(np.int64(s)) * np.uint64(1274126177)) & M32
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & M32; h = ((h ^ (h >> np.uint64(16))) * np.uint64(2246822519)) & M32
    return np.int64(h ^ (h >> np.uint64(15)))


@njit(cache=True)
def rnd(h, n):
    q = ((np.uint64(h) + np.uint64(n) * np.uint64(2654435769)) * np.uint64(2246822519)) & M32
    q = ((q ^ (q >> np.uint64(14))) * np.uint64(3266489917)) & M32
    return np.float64((q ^ (q >> np.uint64(16))) & np.uint64(0xffffff)) / 16777216.0


@njit(cache=True)
def value3(x, y, z, s):
    i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z)); fx = x - i; fy = y - j; fz = z - k
    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10); uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10); uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10); r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                h = hash3(i + a, j + b, k + c, s); gx = rnd(h, 1) * 2 - 1; gy = rnd(h, 2) * 2 - 1; gz = rnd(h, 3) * 2 - 1
                w = (ux if a else 1 - ux) * (uy if b else 1 - uy) * (uz if c else 1 - uz)
                r += w * (gx * (fx - a) + gy * (fy - b) + gz * (fz - c))
    return r * 1.3


@njit(parallel=True, cache=True)
def fbm(P, mask, size, octaves, seed, gain=.5):
    """P (n,m,3) in mm; roughly -1..1"""
    n, m = mask.shape; out = np.zeros((n, m), np.float32)
    for a in prange(n):
        for b in range(m):
            if not mask[a, b]: continue
            f = 1 / size; g = 1.0; r = 0.0
            for o in range(octaves): r += g * value3(P[a, b, 0] * f, P[a, b, 1] * f, P[a, b, 2] * f, seed + o); f *= 2.03; g *= gain
            out[a, b] = r
    return out


@njit(parallel=True, cache=True)
def cells(P, mask, size, seed):
    """F1, F2 in mm and a random number of the nearest cell; size: mean distance of the points, one number per texel or one for all"""
    n, m = mask.shape; F1 = np.zeros((n, m), np.float32); F2 = np.zeros((n, m), np.float32); R = np.zeros((n, m), np.float32)
    for a in prange(n):
        for b in range(m):
            if not mask[a, b]: continue
            x = P[a, b, 0] / size; y = P[a, b, 1] / size; z = P[a, b, 2] / size
            i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z)); d1 = 9.0; d2 = 9.0; q = 0.0
            for da in range(-1, 2):
                for db in range(-1, 2):
                    for dc in range(-1, 2):
                        h = hash3(i + da, j + db, k + dc, seed)
                        ex = i + da + rnd(h, 1) - x; ey = j + db + rnd(h, 2) - y; ez = k + dc + rnd(h, 3) - z; d = ex * ex + ey * ey + ez * ez
                        if d < d1: d2 = d1; d1 = d; q = rnd(h, 4)
                        elif d < d2: d2 = d
            F1[a, b] = np.sqrt(d1) * size; F2[a, b] = np.sqrt(d2) * size; R[a, b] = q
    return F1, F2, R


@njit(cache=True)
def raster(uv, val, n, m, out, mask):
    """uv (t,3,2) in 0..1 with v up; val (t,3,k); row 0 of the picture is the top. Later triangles win."""
    k = val.shape[2]
    for t in range(uv.shape[0]):
        x0 = uv[t, 0, 0] * m - .5; y0 = (1 - uv[t, 0, 1]) * n - .5; x1 = uv[t, 1, 0] * m - .5; y1 = (1 - uv[t, 1, 1]) * n - .5; x2 = uv[t, 2, 0] * m - .5; y2 = (1 - uv[t, 2, 1]) * n - .5
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-12: continue
        for b in range(max(0, int(np.ceil(min(y0, y1, y2) - .02))), min(n - 1, int(np.floor(max(y0, y1, y2) + .02))) + 1):
            for a in range(max(0, int(np.ceil(min(x0, x1, x2) - .02))), min(m - 1, int(np.floor(max(x0, x1, x2) + .02))) + 1):
                w1 = ((a - x0) * (y2 - y0) - (x2 - x0) * (b - y0)) / d; w2 = ((x1 - x0) * (b - y0) - (a - x0) * (y1 - y0)) / d; w0 = 1 - w1 - w2
                if w0 < -.01 or w1 < -.01 or w2 < -.01: continue
                mask[b, a] = True
                for c in range(k): out[b, a, c] = w0 * val[t, 0, c] + w1 * val[t, 1, c] + w2 * val[t, 2, c]


def tri(f):
    """quads and triangles (-1 at the end) to triangles; also which corner of which face each comes from"""
    q = np.flatnonzero(f[:, 3] >= 0); a = np.arange(len(f))
    c = np.concatenate([np.stack([a, a, a], 1), np.stack([q, q, q], 1)]); k = np.concatenate([np.tile([0, 1, 2], (len(f), 1)), np.tile([0, 2, 3], (len(q), 1))])
    return f[c, k], c, k


@njit(parallel=True, cache=True)
def grow(img, mask, steps):
    """fills the gutters between the islands from their edges"""
    n, m, k = img.shape
    for s in range(steps):
        old = mask.copy()
        for a in prange(n):
            for b in range(m):
                if old[a, b]: continue
                w = 0; acc = np.zeros(k, np.float32)
                for da in range(-1, 2):
                    for db in range(-1, 2):
                        y = a + da; x = b + db
                        if 0 <= y < n and 0 <= x < m and old[y, x]:
                            w += 1
                            for c in range(k): acc[c] += img[y, x, c]
                if w:
                    mask[a, b] = True
                    for c in range(k): img[a, b, c] = acc[c] / w
    return img


@njit(parallel=True, cache=True)
def spots(P, mask, cell, start, order, C, R, A, wob, soft):
    """strength of small spots with uneven edges: centre C (mm), radius R, strength A; cell list over C with edge `cell`. Returns the strongest."""
    n, m = mask.shape; out = np.zeros((n, m), np.float32); H = len(start) - 1
    for a in prange(n):
        for b in range(m):
            if not mask[a, b]: continue
            x, y, z = P[a, b, 0], P[a, b, 1], P[a, b, 2]; i = int(np.floor(x / cell)); j = int(np.floor(y / cell)); k = int(np.floor(z / cell)); q = 0.0
            for da in range(-1, 2):
                for db in range(-1, 2):
                    for dc in range(-1, 2):
                        h = hash3(i + da, j + db, k + dc, 5) % H
                        for t in range(start[h], start[h + 1]):
                            o = order[t]; ex = x - C[o, 0]; ey = y - C[o, 1]; ez = z - C[o, 2]; d = np.sqrt(ex * ex + ey * ey + ez * ez)
                            if d > R[o] * 2.2: continue
                            r = R[o] * (1 + wob[a, b]); e = (d / r - 1) / soft; e = 0 if e > 1 else (1 if e < -1 else .5 - .5 * e); e = e * e * (3 - 2 * e)
                            v = e * A[o]; q = q + v - q * v
            out[a, b] = q
    return out


def spot_list(C, cell, H=1 << 15):
    k = np.floor(C / cell).astype(np.int64); h = np.array([hash3(int(a), int(b), int(c), 5) % H for a, b, c in k])
    order = np.argsort(h, kind="stable"); start = np.searchsorted(h[order], np.arange(H + 1)); return start, order


def normals(v, f):
    t = tri(f)[0]; c = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v)
    # weighted by angle: small and large neighbours count for their corner, not for their size
    for j in range(3):
        a = v[t[:, (j + 1) % 3]] - v[t[:, j]]; b = v[t[:, (j + 2) % 3]] - v[t[:, j]]
        g = np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-20), -1, 1))
        np.add.at(n, t[:, j], c / np.maximum(np.linalg.norm(c, axis=1), 1e-20)[:, None] * g[:, None])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

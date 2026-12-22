"""The round7 near tiles as world meshes, and heights read off them anywhere."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE / "pipeline"))
import sfm  # noqa: E402

R7 = Path(os.environ.get("SF_ROUND", Path.home() / "scratch-ref/sf-drive/round7"))
TILE = 256
BLOCK = (700.0, 2010.0, 960.0, 2260.0)
RING_A = (BLOCK[0] - 25, BLOCK[1] - 25, BLOCK[2] + 25, BLOCK[3] + 25)


class Mesh:
    """One material's triangles in world metres: V (n, 3), N (n, 3), F (m, 3), name, material, uv (n, 2) and color (n, 4) or None."""

    def __init__(self, name, material, V, N, F, uv=None, color=None):
        self.name, self.material, self.V, self.N, self.F, self.uv = name, material, np.asarray(V, float), np.asarray(N, float), np.asarray(F, np.int64), uv
        self.color = color

    def __repr__(self):
        return f"Mesh({self.name}/{self.material}, {len(self.V)} v, {len(self.F)} t)"


def load(i, j, what="ground"):
    """[Mesh] of data/<what>/i_j.sfm, in world coordinates."""
    f = R7 / "data" / what / f"{i}_{j}.sfm"
    if not f.exists():
        return []
    out = []
    for m in sfm.read(f):
        V = np.array(m["position"], float) + [i * TILE, 0, j * TILE]
        N = np.array(m["normal"][:, :3], float) / 127.0 if m["normal"].dtype.kind == "i" else np.array(m["normal"][:, :3], float)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        out.append(Mesh(m["name"], m["material"], V, N, np.array(m["index"], np.int64), m.get("uv"), m.get("color")))
    return out


class Heights:
    """y(x, z) off a set of triangles seen from above (the upward-facing ones), by a grid of buckets."""

    def __init__(self, meshes, cell=1.0, up=0.2):
        P, T = [], []
        n = 0
        for m in meshes:
            A, B, C = m.V[m.F[:, 0]], m.V[m.F[:, 1]], m.V[m.F[:, 2]]
            ny = np.cross(B - A, C - A)
            ny = np.abs(ny[:, 1]) / np.maximum(np.linalg.norm(ny, axis=1), 1e-12)
            k = ny > up
            P.append(m.V)
            T.append(m.F[k] + n)
            n += len(m.V)
        self.V = np.concatenate(P) if P else np.zeros((0, 3))
        self.T = np.concatenate(T) if T else np.zeros((0, 3), np.int64)
        self.cell = cell
        A, B, C = (self.V[self.T[:, q]] for q in range(3))
        lo = np.floor(np.minimum(np.minimum(A, B), C)[:, [0, 2]] / cell).astype(int)
        hi = np.floor(np.maximum(np.maximum(A, B), C)[:, [0, 2]] / cell).astype(int)
        self.buckets = {}
        for t in range(len(self.T)):
            for gx in range(lo[t, 0], hi[t, 0] + 1):
                for gz in range(lo[t, 1], hi[t, 1] + 1):
                    self.buckets.setdefault((gx, gz), []).append(t)
        self.buckets = {k: np.array(v) for k, v in self.buckets.items()}

    def __call__(self, x, z, eps=1e-7):
        """heights (nan where no triangle) and the triangle's number (-1)."""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        y, which = np.full(len(x), np.nan), np.full(len(x), -1)
        g = np.floor(np.column_stack([x, z]) / self.cell).astype(int)
        order = np.lexsort((g[:, 1], g[:, 0]))
        gs = g[order]
        cut = np.flatnonzero(np.r_[True, (np.diff(gs, axis=0) != 0).any(1), True])
        for a, b in zip(cut[:-1], cut[1:]):
            idx = order[a:b]
            ts = self.buckets.get(tuple(gs[a]))
            if ts is None:
                continue
            A, B, C = (self.V[self.T[ts, q]] for q in range(3))
            px, pz = x[idx][:, None], z[idx][:, None]
            d = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
            d = np.where(np.abs(d) < 1e-14, 1e-14, d)
            l1 = ((B[:, 2] - C[:, 2]) * (px - C[:, 0]) + (C[:, 0] - B[:, 0]) * (pz - C[:, 2])) / d
            l2 = ((C[:, 2] - A[:, 2]) * (px - C[:, 0]) + (A[:, 0] - C[:, 0]) * (pz - C[:, 2])) / d
            l3 = 1 - l1 - l2
            inside = (l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)
            hy = l1 * A[:, 1] + l2 * B[:, 1] + l3 * C[:, 1]
            hy = np.where(inside, hy, -np.inf)
            k = hy.argmax(1)
            ok = np.isfinite(hy[np.arange(len(idx)), k])
            y[idx[ok]] = hy[np.arange(len(idx)), k][ok]
            which[idx[ok]] = ts[k[ok]]
        return y, which

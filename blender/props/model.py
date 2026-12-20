"""A model made of triangles in the pipeline's Python: parts are added one by one, checked, and saved as one mesh per material.
`tex` is the module of the texture sheet: AREA, uv(area, u, v) and swatch(name, n). kit.from_npz turns the file into a Blender mesh."""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parent / "cars"))
import panels
from panels import compact
from parts import soft, weld
from surf import split

PARTS = "parts"


class Model:
    tex = None

    def __init__(self):
        self.out = []

    # ---- adding things ------------------------------------------------------------------------------------------
    def add(self, tag, mat, v, f, n, uv, col=None):
        if len(f) == 0:
            return
        c = np.ones((len(v), 3)) if col is None else np.asarray(col, float)
        c = np.array(np.broadcast_to(c, (len(v), 3)))
        v, f, n, uv, c = panels.flat_odd(np.asarray(v, float), np.asarray(f, np.int64), np.asarray(n, float), more=(np.asarray(uv, float), c))
        self.out.append((tag, mat, v, f, n, uv, c))

    def sw(self, tag, sw, v, f, n=None, mat=PARTS, mirror=False, col=None, deg=35):
        """plain swatch"""
        if n is None:
            v, f, n = weld(*soft(v, f, deg))
        self.add(tag, mat, v, f, n, self.tex.swatch(sw, len(v)), col)
        if mirror:
            m = np.array([-1, 1, 1])
            self.add(tag, mat, v * m, f[:, ::-1], n * m, self.tex.swatch(sw, len(v)), col)

    def tiled(self, tag, area, size, v, f, n, mat=PARTS, mirror=False, col=None):
        """texture that repeats every `size` metres, projected along the main direction of each triangle"""
        g = np.abs(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).argmax(1)
        for ax, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
            F = f[g == ax]
            if len(F) == 0:
                continue
            V, F, N = compact(v, F, n)
            V, Fs, A = V, F, [N]
            a, b = np.broadcast_to(size, 2)  # one number, or across and up
            for k, sz in ((i, a), (j, b)):
                lo, hi = np.floor(V[:, k].min() / sz) + 1, np.floor(V[:, k].max() / sz)
                for t in np.arange(lo, hi + 1) * sz:
                    V, Fs, _, A, _ = split(V, Fs, V[:, k] - t, A)
            c = V[Fs].mean(1)
            P, N = V[Fs].reshape(-1, 3), A[0][Fs].reshape(-1, 3)
            cell = np.repeat(np.stack([np.floor(c[:, i] / a), np.floor(c[:, j] / b)], 1), 3, 0)
            q = self.tex.uv(area, P[:, i] / a - cell[:, 0], P[:, j] / b - cell[:, 1])
            P, Fw, N, q = weld(P, np.arange(len(P)).reshape(-1, 3), N, q)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            cc = col(P) if callable(col) else col  # a function of the points, or one colour
            self.add(tag, mat, P, Fw, N, q, cc)
            if mirror:
                m = np.array([-1, 1, 1])
                self.add(tag, mat, P * m, Fw[:, ::-1], N * m, q, cc)

    def turned(self, v, f, c, axis, tag, sw, area, uvw, mat, both=False, col=None):
        ax = np.asarray(axis, float)
        ax /= np.linalg.norm(ax)
        up = np.array([0, 0, 1.])
        e2 = np.cross(up, ax)
        e2 /= np.linalg.norm(e2)
        e3 = np.cross(ax, e2)
        M = np.stack([ax, e2, e3])
        V = v @ M + np.asarray(c, float)
        P = V[f]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        if (fn @ ax).sum() < 0:
            f = f[:, ::-1]
        if area is None:
            self.sw(tag, sw, V, f, mat=mat, mirror=True, col=col)
            if both:
                self.sw(tag, sw, V, f[:, ::-1], mat=mat, mirror=True, col=col)
            return
        Vs, Fs, Ns = soft(V, f)
        q = self.tex.uv(area, *(uvw[f].reshape(-1, 2) % 1.0001).T)
        Vs, Fs, Ns, q = weld(Vs, Fs, Ns, q)
        self.add(tag, mat, Vs, Fs, Ns, q, col)
        m = np.array([-1, 1, 1])
        self.add(tag, mat, Vs * m, Fs[:, ::-1], Ns * m, q, col)

    def save(self, path):
        """one mesh per material"""
        d, info = {}, {}
        for mat in dict.fromkeys(o[1] for o in self.out):
            k, V, F, N, Q, C, T = 0, [], [], [], [], [], []
            for tag, m, v, f, n, uv, c in self.out:
                if m != mat:
                    continue
                V.append(v); F.append(f + k); N.append(n); Q.append(uv); C.append(c)
                k += len(v)
                info.setdefault(tag.split(".")[0], [0, mat])[0] += len(f)
            for nm, a in zip("vfnqc", (V, F, N, Q, C)):
                a = np.concatenate(a)
                d[f"{mat}|{nm}"] = a.astype(np.int32 if nm == "f" else np.float32)
        np.savez(path, **d)
        return info

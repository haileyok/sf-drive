"""Finds triangles that disagree with their normals, slivers that stick out, and see-through surfaces. python check.py <npz> [...]"""
import sys
import numpy as np


def bad(v, f, n, deg=50):
    P = v[f]
    g = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(g, axis=1)
    m = n[f].mean(1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    c = (g / np.maximum(a, 1e-12)[:, None] * m).sum(1)
    return a / 2, c


if __name__ == "__main__":
    for path in sys.argv[1:]:
        d = np.load(path)
        for mat in sorted({k.split("|")[0] for k in d.files}):
            v, f, n = d[f"{mat}|v"], d[f"{mat}|f"], d[f"{mat}|n"]
            a, c = bad(v, f, n)
            flip, spike = (c < 0) & (a > 1e-8), (c >= 0) & (c < .7) & (a > 2e-6)
            print(f"{path.split('/')[-1]:18s}{mat:12s} tris {len(f):6d}  against their normals {flip.sum():4d}  more than 45 deg off {spike.sum():4d}  bad numbers {int((~np.isfinite(v)).sum() + (~np.isfinite(n)).sum())}")
            for i in np.argsort(-a * (flip | spike))[:6]:
                if flip[i] or spike[i]:
                    print("      ", "flip " if flip[i] else "spike", v[f[i]].mean(0).round(3), f"{a[i] * 1e4:.2f} cm2, cos {c[i]:.2f}")

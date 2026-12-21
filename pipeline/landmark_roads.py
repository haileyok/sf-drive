"""No foot, post, step or low canopy of a landmark may stand in a road.

  SF_OUT=<public/data> python landmark_roads.py <public/assets/landmarks> [name ...]

Every triangle of the near forms in points no farther apart than 0.15 m; of those between 3 cm and 4.4 m above the ground (height.bin) the ones that lie on a square metre of road
(surface.png, class 1; its rim of one pixel doesn't count, the kerb runs through it). Prints them by building in heaps, in the world and in the frame of the model, and ends with 1 if
there are any.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parents[1] / "blender/props"))
from common import CORE  # noqa
from landmark_mask import _points, _split, _triangles  # noqa

Image.MAX_IMAGE_PIXELS = None
OUT = Path(os.environ["SF_OUT"])
H = json.loads((OUT / "height.json").read_text())
G = np.fromfile(OUT / "height.bin", "<u2").reshape(H["nz"], H["nx"]) * H["scale"] + H["base"]


def ground(x, z):
    u, v = np.clip((x - H["x0"]) / H["step"], 0, H["nx"] - 1.001), np.clip((z - H["z0"]) / H["step"], 0, H["nz"] - 1.001)
    return ndimage.map_coordinates(G, [v, u], order=1)


def main(folder, names):
    S = np.asarray(Image.open(OUT / "surface.png")) == 1
    n, x0, z1 = len(S), CORE[0], CORE[3]
    deep, near = ndimage.binary_erosion(S), ndimage.binary_dilation(S, iterations=2)
    bad = 0
    kinds = json.loads((folder / "manifest.json").read_text())["kinds"]
    for name in names or kinds:
        e = kinds[name]
        T = _triangles(folder / e["forms"][0]["glb"], e)
        T = T[T[:, :, 1].min(1) < ground(T[:, :, 0].mean(1), T[:, :, 2].mean(1)) + 8]
        T = _split(T, 1.0) if len(T) else T
        m = T.mean(1)       # only what is near a road
        c, r = (np.clip(np.floor(v).astype(int), 0, n - 1) for v in (m[:, 0] - x0, z1 - m[:, 2]))
        T = T[near[r, c]]
        P = np.concatenate([np.zeros((0, 3)), *(p for p, _ in _points(T, .15))])
        c, r = np.floor(P[:, 0] - x0).astype(int), np.floor(z1 - P[:, 2]).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < S.shape[1]) & (r < n)
        P, c, r = P[ok], c[ok], r[ok]
        P = P[deep[r, c]]
        up = P[:, 1] - ground(P[:, 0], P[:, 2])
        P, up = P[(up > .03) & (up < 4.4)], up[(up > .03) & (up < 4.4)]
        if not len(P):
            print(f"{name:26s} clear")
            continue
        bad += 1
        lo = P[:, [0, 2]].min(0) - 1
        k = np.floor(P[:, [0, 2]] - lo).astype(int)
        M = np.zeros(k.max(0) + 2, bool)
        M[k[:, 0], k[:, 1]] = True
        L, m = ndimage.label(M, np.ones((3, 3)))
        for q in range(1, m + 1):
            w = L[k[:, 0], k[:, 1]] == q
            a, b = P[w].min(0), P[w].max(0)
            co, si = np.cos(e["heading"]), np.sin(e["heading"])
            dx, dz = P[w][:, 0] - e["x"], P[w][:, 2] - e["z"]
            X, Y = -(dx * co - dz * si), -(dx * si + dz * co)
            print(f"{name:26s} x {a[0]:.1f}..{b[0]:.1f}  z {a[2]:.1f}..{b[2]:.1f}  {up[w].min():.2f}..{up[w].max():.2f} m up   model X {X.min():.1f}..{X.max():.1f} Y {Y.min():.1f}..{Y.max():.1f}  {int(M[L == q].sum())} m2")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(Path(sys.argv[1]), sys.argv[2:])))

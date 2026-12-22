"""The ground under ring C's northern rows (houses_ringc.py) for engine/export/houses.ts, which reads round7's data/height.json: that one stops at z = 2624.
Same format, cut from the same surface (round7/work/ground_h_final.npy, 1 m, which reaches z = 2860), 2 m apart, x 136 to 1064, z 2500 to 2860.

  ~/scratch-ref/sf-drive/venv/bin/python engine/export/houses_ringc_height.py
"""
import json
from pathlib import Path

import numpy as np

HOME = Path.home()
SRC = HOME / "scratch-ref/sf-drive/round7/work/ground_h_final.npy"
REF = json.loads((HOME / "scratch-ref/sf-drive/round7/data/height.json").read_text())
OUT = HOME / "scratch-ref/sf-drive/work/houses/ringc/out"
X0G, Z0G = -3584 - 300, -3328 - 300  # pipeline/heightfield.py: CORE minus MARGIN; row k is z = Z0G + k
x0, z0, step, nx, nz = 136, 2500, 2, 465, 181
g = np.load(SRC, mmap_mode="r")
xs, zs = x0 + step * np.arange(nx) - X0G, z0 + step * np.arange(nz) - Z0G
assert zs[-1] < g.shape[0] and xs[-1] < g.shape[1]
h = np.asarray(g[np.ix_(zs, xs)], np.float64)
q = np.clip(np.round((h - REF["base"]) / REF["scale"]), 0, 65535).astype("<u2")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "height.bin").write_bytes(q.tobytes())
(OUT / "height.json").write_text(json.dumps({"x0": x0, "z0": z0, "step": step, "nx": nx, "nz": nz, "base": REF["base"], "scale": REF["scale"], "curb": REF["curb"],
                                              "note": "as round7/data/height.json, for ring C's northern rows: row k is z = z0 + k*step; y = base + q*scale; road level"}))
# where both have the ground, they must agree
ref = np.frombuffer((HOME / "scratch-ref/sf-drive/round7/data/height.bin").read_bytes(), "<u2").reshape(REF["nz"], REF["nx"])
k0, i0 = int((z0 - REF["z0"]) // REF["step"]), int((x0 - REF["x0"]) // REF["step"])
k1 = REF["nz"]
a = ref[k0:k1, i0:i0 + nx].astype(float) * REF["scale"] + REF["base"]
b = q[: k1 - k0].astype(float) * REF["scale"] + REF["base"]
print("ground", h.min().round(2), h.max().round(2), "m; against round7's height where both are:", np.percentile(np.abs(a - b), [50, 99, 100]).round(3))

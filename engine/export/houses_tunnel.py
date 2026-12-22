"""Where houses@far must leave room for the Broadway tunnel's bores (engine/export/houses.ts, FAR): for each bore its band in plan (LANDMARKS' wall lines of the
tile lining, as GROUND's tunnel.py finds them, 0.3 m wider to both sides) and, every 0.5 m along the axis, the top of LANDMARKS' tunnel mesh over the band: the
vaults' crown (tunnel.py crown) or, where the mesh has corners over the band (the portal block), the highest of them. House
triangles in a band below that top go; east of x 400 all of a house in a band goes.
Writes ~/scratch-ref/sf-drive/work/houses/tunnel_cut.json. Run with the pipeline's Python (numpy): python houses_tunnel.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "worktrees/sf-drive/engine/engine/export"))
from tunnel import landmarks, frame, bores, crown  # noqa: E402  (GROUND's, in the engine checkout)

E = Path.home() / "scratch-ref/sf-drive/engine"
P, I, names = landmarks(E / "parts/landmarks")
p0, d, n = frame()
W = bores(P, I, names)
T = P[I]
q = T[:, :, [0, 2]] - p0
ts, to_ = q @ d, q @ n                      # per corner
ty = T[:, :, 1]
S = np.arange(-2.0, 140.0, 0.5)
# the vaults' top all along (rings and lamps, straight between them), and where the mesh has corners over the band (the portal block) the highest of them
vault = crown(P, I, names, S, W)
out = {"about": __doc__.split("\n")[0], "coords": "world, metres; s along the axis from p0 by d, o across by n", "p0": p0.tolist(), "d": d.tolist(), "n": n.tolist(),
       "s0": float(S[0]), "ds": 0.5, "east": 400.0, "bores": []}
for (a0, a1), (b0, b1) in W:
    top = []
    for s in S:
        lo = min(a0 + a1 * s, b0 + b1 * s) - 0.3
        hi = max(a0 + a1 * s, b0 + b1 * s) + 0.3
        m = (np.abs(ts - s - 0.25) <= 0.5) & (to_ >= lo) & (to_ <= hi)
        top.append(round(max(float(vault[len(top)]), float(ty[m].max()) if m.any() else -1e9), 3))
    out["bores"].append({"walls": [[float(a0), float(a1)], [float(b0), float(b1)]], "widen": 0.3, "top": top})
f = Path.home() / "scratch-ref/sf-drive/work/houses/tunnel_cut.json"
f.write_text(json.dumps(out))
print("bores", len(W), "tops", [sum(t is not None for t in b["top"]) for b in out["bores"]], "max top", [max(t for t in b["top"] if t is not None) for b in out["bores"]], f)

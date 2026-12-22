"""Blender, CPU only: builds one landmark of blender/landmarks (hailey/landmarks) at its finest and writes what landmarks.mjs needs.

  blender -b --factory-startup -P landmarks_dump.py -- <script module> <out folder> [--mid]

The near form straight from the script's builder, before anything is baked into it (no vertex occlusion, no weather sheets, no light):
<out>/<name>.json  site, materials (name, the script's own colour, roughness, metal, light, two-sided), counts
<out>/<name>.bin   per corner of every triangle, in the model's frame (metres, Z up, front -Y): position f32 x3, uv f32 x2, tint f32 x3 (linear);
                   then per triangle the material u16
"""
import json
import sys
from pathlib import Path

import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
mod, out, mid = a[0], Path(a[1]), "--mid" in a
LM = Path.home() / "worktrees/sf-drive/landmarks/blender/landmarks"
sys.path.insert(0, str(LM))
sys.argv = [sys.argv[0]]
import runpy

import classic
import lkit
from classic import CM


def dump(S, build):
    """the near form (or the middle one) from the script's builder"""
    b = CM(f"{S.name}.l0")
    b.fine = not mid
    build(b)
    write(S, b)
    raise SystemExit(0)


def write(S, b):
    P, UV, C, M = [], [], [], []
    for f, uv, cs, mi in zip(b.f, b.uv, b.cols, b.mi):
        for j in range(1, len(f) - 1):
            for k in (0, j, j + 1):
                P.append(b.v[f[k]])
                UV.append(uv[k])
                C.append(cs[k])
            M.append(mi)
    P, UV, C = (np.asarray(x, np.float32) for x in (P, UV, C))
    M = np.asarray(M, np.uint16)
    mats = []
    for m in b.mats:
        d = lkit.MATS.get(m.name, {})
        mats.append(dict(name=m.name, color=list(d.get("color", (1, 1, 1))), rough=d.get("rough", .5), metal=d.get("metal", 0.0), emit=d.get("emit"), double=bool(d.get("double")),
                         tile=float(m.get("tile", 1.0)) if hasattr(m, "get") else 1.0))
    out.mkdir(parents=True, exist_ok=True)
    name = S.name + ("_mid" if mid else "")
    with open(out / f"{name}.bin", "wb") as fh:
        for x in (P, UV, C, M):
            fh.write(x.tobytes())
            fh.write(b"\0" * ((16 - x.nbytes % 16) % 16))
    json.dump(dict(name=S.name, script=mod, site=[S.x, S.z, S.h, S.y], tris=len(M), corners=len(P), mats=mats, mid=mid), open(out / f"{name}.json", "w"))
    print(f"> {name}: {len(M)} triangles, {len(mats)} materials")


import importlib

if mod.startswith("embarcadero_"):
    import embarcadero as E

    def run(S, D, eyes, views, footprint, to=800):
        """stands in for embarcadero.run: what it sets up before it publishes, then the builder"""
        classic.reset()
        lkit.LM = CM
        D["name"], D["foot"] = S.name, footprint
        dump(S, lambda B: E.block(B, D))
    E.run = run
    runpy.run_path(str(LM / f"{mod}.py"), run_name="__main__")
else:
    L = importlib.import_module(mod)
    L.reset()
    lkit.LM = CM
    L.B_ = CM("night")
    dump(L.S, getattr(L, "build", None) or L.hotel)

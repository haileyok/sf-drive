"""Blender, CPU only: builds one landmark of blender/landmarks (hailey/landmarks) at its finest and writes what landmarks.mjs needs.

  blender -b --factory-startup -P landmarks_dump.py -- <script module> <out folder> [--mid]

The near form straight from the script's builder, before anything is baked into it (no vertex occlusion, no weather sheets, no light):
<out>/<name>.json  site, materials (name, the script's own colour, roughness, metal, light, two-sided), counts
<out>/<name>.bin   per corner of every triangle, in the model's frame (metres, Z up, front -Y): position f32 x3, uv f32 x2, tint f32 x3 (linear);
                   then per triangle the material u16, then per triangle the family's word u32, then per triangle the normal it keeps f32 x3
                   (carved relief keeps the wall's; 0 0 0 = none, smooth by the angle as the game's builder does)
The heroes (HEROES) are built by a module of their own here, with real glass, rooms and lights (landmarks_engine.py); their json has `engine` for each
material that the engine sees otherwise than the game, and `lights`; the others' `lights` are the lamps of their night() (OWN_NIGHT).
"""
import json
import sys
from pathlib import Path

import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
mod, out, mid = a[0], Path(a[1]), "--mid" in a
LM = Path.home() / "worktrees/sf-drive/landmarks/blender/landmarks"
sys.path.insert(0, str(LM))
sys.path.insert(1, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0]]
import runpy

import classic
import lkit
from classic import CM

import landmarks_engine as LE

# the lamps of a script's night() go with it: its beams (cd) always, its other lamps only where no material of it glows (a glowing material
# gets its light from landmarks_glow.py); not for these, whose light at night is set elsewhere (landmarks_glow.py's floods, the glow rules alone)
OWN_NIGHT = {"city_hall", "ferry_building", "castro_theatre"}
HEROES = {"sentinel_building": "hero_sentinel", "transamerica": "hero_transamerica", "california_555": "hero_555", "california_101": "hero_101", "ss_peter_paul": "hero_sspp", "coit_tower": "hero_coit", "russian_hill": "hero_russian_hill", "broadway_tunnel": "hero_broadway_tunnel"}


def dump(S, build):
    """the near form (or the middle one) from the script's builder"""
    b = CM(f"{S.name}.l0")
    b.fine = not mid
    build(b)
    write(S, b)
    raise SystemExit(0)


def write(S, b):
    P, UV, C, M, X, F = [], [], [], [], [], []
    xw = b.__dict__.get("xw", [])
    xw = xw + [0] * (len(b.f) - len(xw))
    nn = b.__dict__.get("nn", [])
    nn = nn + [None] * (len(b.f) - len(nn))
    for f, uv, cs, mi, x, n in zip(b.f, b.uv, b.cols, b.mi, xw, nn):
        for j in range(1, len(f) - 1):
            for k in (0, j, j + 1):
                P.append(b.v[f[k]])
                UV.append(uv[k])
                C.append(cs[k])
            M.append(mi)
            X.append(x)
            F.append(n or (0.0, 0.0, 0.0))
    P, UV, C, F = (np.asarray(x, np.float32).reshape(-1, k) for x, k in ((P, 3), (UV, 2), (C, 3), (F, 3)))
    M, X = np.asarray(M, np.uint16), np.asarray(X, np.uint32)
    mats = []
    for m in b.mats:
        d = lkit.MATS.get(m.name, {})
        mats.append(dict(name=m.name, color=list(d.get("color", (1, 1, 1))), rough=d.get("rough", .5), metal=d.get("metal", 0.0), emit=d.get("emit"), double=bool(d.get("double")),
                         tile=float(m.get("tile", 1.0)) if hasattr(m, "get") else 1.0, engine=LE.ENGINE.get(m.name), sheet=d.get("base")))
    out.mkdir(parents=True, exist_ok=True)
    name = S.name + ("_mid" if mid else "")
    with open(out / f"{name}.bin", "wb") as fh:
        for x in (P, UV, C, M, X, F):
            fh.write(x.tobytes())
            fh.write(b"\0" * ((16 - x.nbytes % 16) % 16))
    json.dump(dict(name=S.name, script=mod, site=[S.x, S.z, S.h, S.y], tris=len(M), corners=len(P), mats=mats, mid=mid, words=True, fixed=True, lights=LE.LIGHTS),
              open(out / f"{name}.json", "w"))
    print(f"> {name}: {len(M)} triangles, {len(mats)} materials, {len(LE.LIGHTS)} lights")


import importlib

if mod.startswith("embarcadero_"):
    import embarcadero as E

    def run(S, D, eyes, views, footprint, to=800):
        """stands in for embarcadero.run: what it sets up before it publishes, then the builder"""
        classic.reset()
        lkit.LM = CM
        D["name"], D["foot"] = S.name, footprint
        import hero_embarcadero
        dump(S, lambda B: hero_embarcadero.block(B, D))
    E.run = run
    runpy.run_path(str(LM / f"{mod}.py"), run_name="__main__")
else:
    L = importlib.import_module(mod)
    L.reset()
    lkit.LM = CM
    L.B_ = CM("night")
    night = getattr(L, "night", None)
    if mod not in HEROES and mod not in OWN_NIGHT and callable(night):
        glows = "_glow" in (LM / f"{mod}.py").read_text()
        try:
            lamps = [q for q in night()["lamps"] if "cd" in q or not glows]
        except Exception as e:                      # a night() that needs what only the game's builder sets up
            print(f"> {mod}: night() not used ({type(e).__name__}: {e})")
            lamps = []
        LE.night_lamps(lamps, f"lamp of {mod}")
    dump(L.S, importlib.import_module(HEROES[mod]).build if mod in HEROES else getattr(L, "build", None) or L.hotel)

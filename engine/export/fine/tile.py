"""The fine ground of any city tile, alone: build.py over the tile and 40 m round it, split.py (which also lays the decks' slabs and cuts the
landmarks' sites, decks.py), the Broadway portal opened in tile -2, 0 (tunnel.py), the Pyramid's lot in 1, -1 (cutout.py before, floor.py
after), map.py's picture and heights, the decks' heights. Every build draws each thing from where it lies (geo.rng_at, corners), so two
tiles built apart meet at their border as if built together.

  python tile.py <out dir> "i,j i,j ..."        -> <out>/tile/<i>_<j>.sfm, <out>/map/<i>_<j>.{png,bin,pak,deck.pak,deck2.pak}, <out>/places/<i>_<j>.json,
                                                  <out>/kerb_letters.png; then SF_GROUND_REGION=<out> node engine/export/ground.mjs
Its work goes to <out>/build/<i>_<j>, removed when the tile is done. SF_FINE_PX: metres a pixel of the map (default 0.0625, 4096 a tile).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
PX = float(os.environ.get("SF_FINE_PX", 0.0625))
MARGIN = 40.0
PARTS = Path(os.environ.get("SF_LANDMARK_PARTS", Path.home() / "scratch-ref/sf-drive/engine/parts"))
TUNNEL = (-2, 0)
PYRAMID = (1, -1)


def run(*args):
    subprocess.run([PY, *map(str, args)], cwd=HERE, check=True)


def tile(out, i, j):
    import decks
    import map as gm
    t = {"start": time.time()}
    x0, z0 = 702.0 + 256 * i, 2007.0 + 256 * j
    box = (x0 - MARGIN, z0 - MARGIN, x0 + 256 + MARGIN, z0 + 256 + MARGIN)
    work = out / "build" / f"{i}_{j}"
    if work.exists() and not work.is_symlink():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    run("build.py", work, "--box", ",".join(f"{v:g}" for v in box))
    t["build"] = time.time()
    if (i, j) == PYRAMID and (PARTS / "landmarks@1_-1/part.json").exists():
        run("cutout.py", work, HERE / "cutout_pyramid.json")
    run("split.py", work, f"{i},{i},{j},{j}")
    t["split"] = time.time()
    f = work / "tile" / f"{i}_{j}.sfm"
    if (i, j) == TUNNEL:
        part = next((d for d in (PARTS / "landmarks@-3_0", PARTS / "landmarks@-2_0", PARTS / "landmarks")
                     if (d / "part.json").exists() and '"broadway_tunnel"' in (d / "part.json").read_text()), None)
        if part is not None:
            subprocess.run([PY, str(HERE.parent / "tunnel.py"), str(HERE.parents[2] / "pipeline"), str(f), str(part), str(f), "830,2135"], check=True)
        else:
            print(f"tile {i},{j}: no part of LANDMARKS' with the Broadway tunnel: the portal stays closed", flush=True)
    # the pipeline's stubs behind the fronts of the Stockton tunnel, Geary's underpass and Broadway's west end: the tunnels go through (tunnels.py)
    subprocess.run([PY, str(HERE.parent / "tunnels.py"), "--stubs", f"{i},{j}", str(f)], check=True)
    (work / "map").mkdir(exist_ok=True)
    m = work / "map" / f"{i}_{j}"
    env = dict(os.environ, SF_MAP_PX=str(PX))
    subprocess.run([PY, "map.py", f"{m}.png", str(work), "--tile", f"{i},{j}", "--bin", f"{m}.bin", "--pak", f"{m}.pak"], cwd=HERE, check=True, env=env)
    if (i, j) == PYRAMID and (PARTS / "landmarks@1_-1/part.json").exists():
        run("floor.py", work, PARTS / "landmarks@1_-1", HERE / "cutout_pyramid.json")
        gm.pak_from_bin(f"{m}.bin", f"{m}.pak", i, j)
    t["map"] = time.time()
    _, tops = decks.slabs((x0, z0, x0 + 256, z0 + 256), paint=False)
    if tops:
        gm.use_tile(i, j, px=0.25)
        gm.deck_pak(f"{m}.deck.pak", [(T, 1.0 if fw else 3.0) for _, T, fw in tops], i, j, f"{m}.deck2.pak")
    for d in ("tile", "map", "places"):
        (out / d).mkdir(parents=True, exist_ok=True)
    shutil.move(str(f), out / "tile" / f.name)
    for g in ("deck.pak", "deck2.pak"):                                   # (one from an earlier run, should the decks have changed)
        (out / "map" / f"{i}_{j}.{g}").unlink(missing_ok=True)
    for g in (work / "map").glob(f"{i}_{j}.*"):
        shutil.move(str(g), out / "map" / g.name)
    shutil.move(str(work / "places.json"), out / "places" / f"{i}_{j}.json")
    if not (out / "kerb_letters.png").exists():
        shutil.copy(work / "kerb_letters.png", out / "kerb_letters.png")
    shutil.rmtree(work)
    sec = {k: round(t[k] - t[p], 1) for p, k in (("start", "build"), ("build", "split"), ("split", "map"))}
    sec["all"] = round(time.time() - t["start"], 1)
    (out / "map" / f"{i}_{j}.json").write_text(json.dumps(dict(tile=[i, j], seconds=sec, px=PX, decks=sorted({k for k, _, _ in tops}))))
    print(f"tile {i},{j}: fine in {sec['all']} s ({sec})", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2].replace(";", " ").split():
        tile(out, *map(int, c.split(",")))

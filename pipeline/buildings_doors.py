"""Where stairs, doors and garages meet the street, from the same code that draws them.

  python buildings_doors.py          # last step of buildings.py; needs node, node_modules and the ground tiles. Fits the steps to the ground first
  python buildings_doors.py --plan   # leaves the tiles alone

GROUND builds the yards from lotline.json, so `out` and `foot` in it are for a yard that is level at the height at the facade. The steps that are
drawn are fitted to the ground tiles and stand in the building tiles as `steps`; on finished yards the two agree.

WORK/lotline.json    [{id, kind: stairs|path|garage, x, z, nx, nz, w, out, y, foot, d}]  world metres. x, z: middle of the opening on the facade;
                     nx, nz: towards the street; w: clear width; out: how far the steps reach out of the facade; y: door sill or garage floor;
                     foot: level at the foot of the steps; d: distance from the facade to the sidewalk, 0 when it stands at the sidewalk
WORK/driveways.json  [[x, z, width, heading], ...] one per garage door at the street; heading as everywhere: 0 = +z, clockwise, out of the garage
WORK/doors.json      rows of COLS: every opening as it is drawn, with the fitted steps, those behind another wing, too
WORK/shops.json      {tile: [[id, kind, x0, z0, x1, z1, floor, glass from, glass to, glass behind the wall, depth, door, sign, ceiling, light byte, number of the name], ...]}  src/buildings/dev/shops.ts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from common import OUT, REPO, TILE, WORK
from buildings_ground import KERB, PORCH, RUN, solve_steps, write_steps
from ground_height import ground_y, walk_y

COLS = ("id", "kind", "x", "z", "nx", "nz", "w", "y", "out", "foot", "bottom", "kerb", "steps", "porch", "tile")


def bundle(script, root):
    """Builds src/buildings/dev/<script>.ts for node; returns the file."""
    b = root / "node_modules" / f".sf-{script}"   # in node_modules, so that the bundle finds its packages
    subprocess.run(["npx", "vite", "build", "--configLoader", "native", "--ssr", f"src/buildings/dev/{script}.ts", "--outDir", str(b), "--emptyOutDir", "--logLevel", "error"],
                   cwd=root, check=True, env=dict(os.environ, NODE_ENV="production"))
    return b / f"{script}.js"


def openings(raw, tiles=OUT / "buildings", name="doors", root=REPO):
    """Rows of src/buildings/dev/doors.ts as a dict of arrays. raw: "steps": before the steps are fitted to the ground; "all": before garages are left out, too."""
    out = WORK / f"{name}.json"
    subprocess.run(["node", str(bundle("doors", root)), str(tiles), str(out), *([raw] if raw else [])], cwd=root, check=True)
    rows = json.loads(out.read_text())
    return {c: np.array(v) for c, v in zip(COLS, zip(*rows))}


def to_walk(o, far=16.0, step=0.1):
    """Distance from the facade to the sidewalk in front of each opening (nan: none), and the height of the sidewalk there."""
    w = np.arange(0.05, far, step)
    y = walk_y(o["x"][:, None] + o["nx"][:, None] * w, o["z"][:, None] + o["nz"][:, None] * w)
    ok = np.isfinite(y)
    k = ok.argmax(1)
    r = np.arange(len(k))
    return np.where(ok.any(1), np.where(k == 0, 0.0, w[k]), np.nan), y[r, k]


def walled_in(o):
    """Openings with no ground in front of them: another wing or the house next door stands there."""
    return np.all([np.isnan(ground_y(o["x"] + o["nx"] * w, o["z"] + o["nz"] * w)) for w in (0.15, 0.4, 0.8)], 0)


def out_of_reach(o, slope=1 / 3, bump=0.2):
    """Garages whose floor lies too far above or below the sidewalk for a drive of that length, or away from the ground at the door, or that nobody sees, or on a houseboat."""
    d, ws = to_walk(o)
    y0 = ground_y(o["x"] + o["nx"] * 0.1, o["z"] + o["nz"] * 0.1)
    return np.flatnonzero((o["kind"] == "garage") & ((np.abs(o["y"] - ws) > bump + d * slope) | (np.abs(o["y"] - y0) > bump) | walled_in(o) | (np.isnan(d) & (o["y"] < 1.0))))


def write_shut(o, rows, tiles):
    """`shut` in the building tiles: [x, z] on the wall, tile-local, of garages that facade.ts leaves out."""
    off = {}
    for k in rows:
        off.setdefault((str(o["tile"][k]), str(o["id"][k])), []).append(k)
    for f in sorted(tiles.glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        d = json.loads(f.read_text())
        for b in d["buildings"]:
            b.pop("shut", None)
            if (f.stem, b["id"]) in off:
                b["shut"] = [[round(float(o["x"][k] - i * TILE), 2), round(float(o["z"][k] - j * TILE), 2)] for k in off[f.stem, b["id"]]]
        t = f.with_suffix(".json.tmp")
        t.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        t.rename(f)


def write_signs(names, tiles):
    """`signs` in the building tiles: names of shops that would have had the trade of a neighbour (src/buildings/dev/shops.ts)."""
    for f in sorted(tiles.glob("*.json")):
        d, mine = json.loads(f.read_text()), names.get(f.stem, {})
        for b in d["buildings"]:
            b.pop("signs", None)
            if b.get("id") in mine:
                b["signs"] = mine[b["id"]]
        t = f.with_suffix(".json.tmp")
        t.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        t.rename(f)


def level_yards(o):
    """The reach of the steps if the yard is made level at today's height at the facade: down to the yard, or on to the sidewalk when that is nearer."""
    d, ws = to_walk(o)
    y0 = ground_y(o["x"] + o["nx"] * 0.08, o["z"] + o["nz"] * 0.08)
    foot = np.where(np.isfinite(y0), y0, o["foot"])
    out = np.maximum(0, o["y"] - foot) * RUN
    st = o["kind"] == "stairs"
    porch = np.where(o["porch"] == 1, PORCH, 0.0)
    out += porch
    past = st & np.isfinite(d) & (out > d - 0.25)
    foot = np.where(past, np.minimum(foot, np.where(np.isfinite(ws), ws, foot)), foot)
    out = np.where(past, np.minimum(np.maximum(0, o["y"] - foot) * RUN + porch, np.maximum(o["kerb"] - KERB, 0)), out)     # the rest of the flight goes into the house
    return np.where(st, out, 0.0), foot


def main(tiles=OUT / "buildings", root=REPO, work=WORK):
    if "--plan" not in sys.argv:
        o = openings("all", tiles, root=root)
        shut = out_of_reach(o)
        write_shut(o, shut, tiles)
        print("garages left out, no drive could reach them:", len(shut))
    # a house without its garage may have its door elsewhere
    o = openings("steps", tiles, root=root)
    if "--plan" not in sys.argv:
        write_steps(o, *solve_steps(o), tiles=tiles)
        openings(None, tiles, root=root)     # doors.json as drawn, for items_place.py
    seen = ~walled_in(o)
    o = {c: v[seen] for c, v in o.items()}
    out, foot = level_yards(o)
    d, _ = to_walk(o)
    r = lambda v, n=2: None if not np.isfinite(v) else round(float(v), n) + 0.0  # noqa: E731
    rec = [{"id": str(o["id"][k]), "kind": str(o["kind"][k]), "x": r(o["x"][k]), "z": r(o["z"][k]), "nx": r(o["nx"][k], 4), "nz": r(o["nz"][k], 4),
            "w": r(o["w"][k]), "out": r(out[k]), "y": r(o["y"][k]), "foot": r(foot[k]), "d": r(d[k])} for k in range(len(o["x"]))]
    drive = [[q["x"], q["z"], q["w"], r(np.arctan2(q["nx"], q["nz"]) % (2 * np.pi), 3)] for q in rec if q["kind"] == "garage"]
    for name, v in (("lotline", rec), ("driveways", drive)):
        t = work / f"{name}.json.tmp"
        t.write_text(json.dumps(v, separators=(",", ":"), allow_nan=False))
        t.rename(work / f"{name}.json")
    # names last: which shop is next to which is known only now
    plan = "--plan" in sys.argv
    subprocess.run(["node", str(bundle("shops", root)), str(tiles), str(work / "shops.json"), *([] if plan else [str(work / "signs.json")])], cwd=root, check=True)
    if not plan:
        write_signs(json.loads((work / "signs.json").read_text()), tiles)
    k = o["kind"]
    for q in ("stairs", "path", "garage"):
        m = k == q
        print(f"{q}: {m.sum()}, set back over 0.3 m: {(m & (d > 0.3)).sum()}, no sidewalk within 16 m: {(m & ~np.isfinite(d)).sum()}")
    m = k == "stairs"
    print("reach of the steps, m, percentiles 10 50 90 99:", np.percentile(out[m], [10, 50, 90, 99]).round(2), " driveways:", len(drive))


if __name__ == "__main__":
    main()

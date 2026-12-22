"""Fire escapes whose lowest deck hangs over a public flight of steps, or less than CLEAR over the ground under it.

  python buildings_escapes.py [out.json]      # counts; with out.json also every such deck: id, x, z of its middle, clearance, over steps
  python buildings_escapes.py --write ...     # and `escape: 0` in those houses of the building tiles: they get none (facade.ts)

The decks come from src/buildings/dev/escapes.ts on the building tiles of OUT, the ground from ground_height.ground_y, the steps from the map's
highway=steps (as ground_extras.py takes them), as wide as tagged or 2 m.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import shapely

from buildings_doors import bundle
from common import OUT, REPO, WORK
from ground_height import ground_y
from ground_osm import load

CLEAR = 2.4


def decks(tiles=OUT / "buildings", root=REPO):
    out = WORK / "escapes.json"
    subprocess.run(["node", str(bundle("escapes", root)), str(tiles), str(out)], cwd=root, check=True)
    return json.loads(out.read_text())


def steps():
    """the public flights of the map as areas, those that ground_extras.py gives treads"""
    areas = []
    for g, t in load()[0]:
        if t.get("highway") != "steps" or t.get("closed") or t.get("indoor") or t.get("layer", "0") != "0" or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" \
                or t.get("covered", "no") != "no" or g.length < 1.2:
            continue
        try:
            wd = float(str(t.get("width", "2")).split()[0])
        except ValueError:
            wd = 2.0
        areas.append(g.buffer(max(1.0, wd) / 2, cap_style="flat"))
    return areas


def main():
    rows = decks()
    S = steps()
    tree = shapely.STRtree(S)
    found, low, over = [], 0, 0
    for r in rows:
        q = np.array(r[1:9], float).reshape(4, 2)
        poly = shapely.Polygon(q)
        a, b = np.meshgrid(np.linspace(0.05, 0.95, 7), np.linspace(0.05, 0.95, 3))
        # points over the deck: bilinear between its corners
        p = (q[0] * (1 - a.ravel())[:, None] * (1 - b.ravel())[:, None] + q[1] * a.ravel()[:, None] * (1 - b.ravel())[:, None]
             + q[2] * a.ravel()[:, None] * b.ravel()[:, None] + q[3] * (1 - a.ravel())[:, None] * b.ravel()[:, None])
        g = ground_y(p[:, 0], p[:, 1])
        g = g[np.isfinite(g)]
        clear = float(r[9] - g.max()) if len(g) else np.nan
        on = bool(len(tree.query(poly, predicate="intersects")))
        if on or clear < CLEAR:
            found.append({"id": r[0], "x": round(float(q.mean(0)[0]), 1), "z": round(float(q.mean(0)[1]), 1), "clear": round(clear, 2), "steps": on, "tile": r[10]})
        low += clear < CLEAR
        over += on
    print(f"{len(rows)} fire escapes; lowest deck less than {CLEAR} m over the ground under it: {low}; over a public flight: {over}; either: {len(found)}")
    c = np.array([f["clear"] for f in found if np.isfinite(f["clear"])])
    if len(c):
        print("their clearance, m, percentiles 0 10 50 90:", np.percentile(c, [0, 10, 50, 90]).round(2))
    args = [a for a in sys.argv[1:] if a != "--write"]
    if args:
        open(args[0], "w").write(json.dumps(found, indent=0))
    if "--write" in sys.argv:
        write(found)


def write(found, tiles=OUT / "buildings"):
    """`escape: 0` in the houses of `found`, gone from all others"""
    off = {(f["tile"], f["id"]) for f in found}
    for t in sorted(tiles.glob("*_*.json")):
        d = json.loads(t.read_text())
        for b in d["buildings"]:
            b.pop("escape", None)
            if (t.stem, b.get("id")) in off:
                b["escape"] = 0
        tmp = t.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        tmp.rename(t)
    print("houses without a fire escape now:", len(off))


if __name__ == "__main__":
    main()

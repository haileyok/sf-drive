"""What is fixed to walls and stands on roofs: runs src/buildings/dev/fixtures.ts over all building tiles.

  python items_fixtures.py [tile ...]      -> $FIXTURES or WORK/fixtures.json {tile: [[kind, look, x, y, z, heading, scale], ...]}

Run after the buildings and whenever the item catalogue has grown, then items_place.py, which adds the rows to public/data/items.
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely

import items_lots
from common import OUT, REPO, TILE, WORK, ll_to_xz

SHARDS = 14
# how much is painted on walls: lon, lat, metres, 0..1; elsewhere BASE
GRIT = ((-122.4185, 37.7525, 750, 1), (-122.4205, 37.7640, 700, 1), (-122.4140, 37.7835, 520, 1), (-122.4060, 37.7760, 850, .8), (-122.4470, 37.7697, 420, .8), (-122.4310, 37.7720, 380, .8),
        (-122.4068, 37.7945, 280, .5), (-122.4080, 37.7995, 350, .4), (-122.3905, 37.7600, 700, .6), (-122.4120, 37.7690, 500, .7), (-122.4000, 37.7890, 350, .1), (-122.4350, 37.7935, 800, .05),
        (-122.4211, 37.7630, 95, 3), (-122.4124, 37.7523, 95, 3))         # Clarion Alley, Balmy Street
BASE = .16


def open_walls(only=()):
    """Side and rear walls that one sees from an alley, a parking lot or over a corner of the street: {tile: [[x0, z0, x1, z1, ground, ground], ...]} in tile coordinates."""
    from ground_height import ground_y
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    seen = [g.buffer(3.2) for g, t in ways if t.get("service") == "alley" and not t.get("tunnel")]
    seen += [g for g, t in areas if t.get("amenity") == "parking" and t.get("parking") not in ("underground", "multi-storey", "rooftop") and not t.get("building")]
    seen += [f[2] for f in pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"] if f[3] in ("sidewalk", "road")]
    seen, rings, todo = shapely.STRtree(seen), [], []
    for f in sorted((OUT / "buildings").glob("*.json")):
        i, j = (int(v) * TILE for v in f.stem.split("_"))
        for b in items_lots.mark(json.loads(f.read_text())["buildings"]):
            for p in b["parts"]:
                R = np.array(p["ring"]).reshape(-1, 2) + (i, j)
                rings.append(shapely.Polygon(R).buffer(0))
                if (only and f.stem not in only) or b.get("landmark"):
                    continue
                for e, a, c in zip(p["edges"], R, np.roll(R, -1, 0)):
                    L = np.hypot(*(c - a))
                    if e["k"] in ("side", "rear") and "lo" not in e and L > 3.6 and p["y1"] - (e.get("w") or b["base"]) > 2.8:
                        todo.append((f.stem, a, c, L, (i, j)))
    houses = shapely.STRtree(rings)
    A, C, L = np.array([t[1] for t in todo]), np.array([t[2] for t in todo]), np.array([t[3] for t in todo])
    out = np.column_stack([A[:, 1] - C[:, 1], C[:, 0] - A[:, 0]]) / L[:, None]
    ok = np.ones(len(todo), bool)
    ring = lambda d, s: shapely.points(A + (C - A) * s + out * d)  # noqa: E731
    # which side is out: the one that isn't in the house itself
    inside = np.zeros(len(todo), bool)
    inside[houses.query(ring(.3, .5), predicate="intersects")[0]] = True
    out[inside] *= -1
    for d in (.35, 1.4, 2.6, 3.8):                      # room to stand before it
        for s in (.2, .5, .8):
            ok[houses.query(ring(d, s), predicate="intersects")[0]] = False
    near = np.zeros(len(todo), bool)
    for d in (1.5, 3, 5, 8, 11):                        # and somebody passes there, with nothing between
        clear = np.ones(len(todo), bool)
        clear[houses.query(shapely.linestrings(np.stack([A + (C - A) * .5 + out * .3, A + (C - A) * .5 + out * d], 1)), predicate="intersects")[0]] = False
        hit = np.zeros(len(todo), bool)
        hit[seen.query(ring(d, .5), predicate="intersects")[0]] = True
        near |= hit & clear
    ok &= near
    y = [ground_y(*(A + (C - A) * s + out * .3).T) for s in (0.05, .95)]
    ok &= np.isfinite(y[0]) & np.isfinite(y[1])
    res = {}
    for q in np.flatnonzero(ok):
        t, a, c, _, o = todo[q]
        res.setdefault(t, []).append([round(float(v), 3) for v in (*(a - o), *(c - o), y[0][q], y[1][q])])
    print("walls one sees from an alley, a lot or the street:", int(ok.sum()), "of", len(todo))
    return res


def run(only=()):
    assert not only or os.environ.get("FIXTURES"), "a few tiles only: name a file of your own in FIXTURES"
    b = REPO / f"node_modules/.sf-fixtures-{os.getpid()}"          # in node_modules, so that the bundle finds its packages; several worktrees share those, so each run has its own
    subprocess.run(["npx", "vite", "build", "--configLoader", "native", "--ssr", "src/buildings/dev/fixtures.ts", "--outDir", str(b), "--emptyOutDir", "--logLevel", "error"],
                   cwd=REPO, check=True, env=dict(os.environ, NODE_ENV="production"))
    cat = Path(os.environ.get("ITEMS_OUT") or OUT.parent / "assets/items") / "catalogue.json"
    with tempfile.TemporaryDirectory(dir=Path(os.environ.get("FIXTURES") or WORK / "fixtures.json").parent) as t:
        src = OUT / "buildings"
        if only:
            src = Path(t) / "in"
            src.mkdir()
            for k in only:
                (src / f"{k}.json").symlink_to(OUT / f"buildings/{k}.json")
        n = min(SHARDS, len(only) or SHARDS)
        paint = Path(t) / "paint.json"
        paint.write_text(json.dumps({"base": BASE, "grit": [[*map(float, ll_to_xz(a, b)), r, g] for a, b, r, g in GRIT], "walls": open_walls(only)}))
        jobs = [subprocess.Popen(["node", str(b / "fixtures.js"), str(src), str(cat), f"{t}/{i}.json", str(i), str(n), str(paint)]) for i in range(n)]
        bad = any([j.wait() for j in jobs])
        shutil.rmtree(b)
        assert not bad, "a shard failed"
        rows = {}
        for i in range(n):
            rows.update(json.loads(Path(f"{t}/{i}.json").read_text()))
    f = Path(os.environ.get("FIXTURES") or WORK / "fixtures.json")
    if only and f.exists():
        rows = json.loads(f.read_text()) | rows
    f.write_text(json.dumps(rows, separators=(",", ":")))
    print("fixtures", sum(map(len, rows.values())), "in", len(rows), "tiles")


if __name__ == "__main__":
    run(sys.argv[1:])

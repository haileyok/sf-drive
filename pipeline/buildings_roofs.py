"""Roofs that hang in the air: nothing may hang lower than 2.4 m over ground one can walk on, and the roofs of filling stations get to know whose they are.

  python buildings_roofs.py [--write]

Reads the building tiles of OUT, the ground tiles (ground_height.py) and the filling stations of OSM (WORK/ground_osm.pkl). Prints every change; with --write
it puts them into the tiles, where nothing else changes, and into WORK/roofs.json. Run it after the ground tiles are made and before items_courts.py, which hangs the lamps of the
filling stations under their roofs.

- A part hangs when it begins more than 0.5 m above the base of its house (building.ts `raised`). Its clearance is its `y0` over the highest ground under it.
- A roof on posts (all parts hang, building=roof) with less than 2.4 m clear goes up to 2.6 m, as a whole, or to its height in HAND where a photo shows it.
- Any other part that hangs too low keeps its top and begins 2.6 m over the ground, if 0.6 m of it remain. Otherwise it is only named: standing it on the ground
  would give it walls down there, and the doors of the house would move to them (dev/doors.ts).
- `fuel` on a roof on posts over a filling station (amenity=fuel, as items_courts.py `stations` finds them: 30 m2 under one part): which of the three
  companies it is, the same draw as the pumps and the price board there, so that the band round its edge has their colour.
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import shapely

from common import OUT, TILE, WORK
from ground_height import ground_y
from items_rnd import rnd

LOW, UP, KEEP = 2.4, 2.6, 0.6
# clear height in metres where a photo shows it: the stage on Union Square (w616479965; work/items/ref_usq, ITEMS)
HAND = {"150242": 5.0}


def raised(b, p):
    return p["y0"] > b["base"] + 0.5


def highest(ring):
    """The highest drawn ground under a ring (world metres), on a grid of 0.5 m a little inside its edge; None where there is no ground."""
    g = shapely.Polygon(ring).buffer(0)
    if g.is_empty:
        return None
    x0, z0, x1, z1 = g.bounds
    x, z = np.meshgrid(np.arange(x0, x1 + 0.5, 0.5), np.arange(z0, z1 + 0.5, 0.5))
    m = shapely.contains_xy(g.buffer(-0.2), x, z)
    if m.sum() < 3:
        m = shapely.contains_xy(g, x, z)
    if not m.any():
        c = g.representative_point()
        x, z, m = np.array([[c.x]]), np.array([[c.y]]), np.ones((1, 1), bool)
    y = ground_y(x[m], z[m])
    y = y[np.isfinite(y)]
    return float(y.max()) if len(y) else None


def stations():
    """Filling stations of OSM: (outline, osm id)"""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    return [(g, t["osm"]) for g, t in areas if t.get("amenity") == "fuel"]


def plan(tiles=OUT / "buildings"):
    """{tile: {house id: {"parts": [[k, y0, y1, ridge or None], ...], "fuel": n or None}}} and the lines that say why"""
    fuel = stations()
    tree = shapely.STRtree([g for g, _ in fuel])
    out, say = {}, []
    for t in sorted(tiles.glob("*_*.json")):
        i, j = map(int, t.stem.split("_"))
        for b in json.loads(t.read_text())["buildings"]:
            up = [k for k, p in enumerate(b["parts"]) if raised(b, p)]
            if not up:
                continue
            rings = {k: np.array(b["parts"][k]["ring"]).reshape(-1, 2) + [i * TILE, j * TILE] for k in up}
            canopy = len(up) == len(b["parts"])
            new, firm = {}, None
            if canopy:
                G = {k: highest(rings[k]) for k in up}
                hand = HAND.get(str(b["id"]))
                if hand is not None:
                    top = max(v for v in G.values() if v is not None)
                    for k in up:
                        new[k] = round(top + hand, 2)
                    say.append(f"{t.stem} {b['id']}: roof on posts to {hand} m clear, as the photo shows (was {min(b['parts'][k]['y0'] - top for k in up):.2f})")
                else:
                    clear = {k: b["parts"][k]["y0"] - G[k] for k in up if G[k] is not None}
                    if clear and min(clear.values()) < LOW:
                        d = UP - min(clear.values())
                        for k in up:
                            new[k] = round(b["parts"][k]["y0"] + d, 2)
                        say.append(f"{t.stem} {b['id']}: roof on posts up by {d:.2f} m, to {UP} m clear (was {min(clear.values()):.2f})")
                if b["use"] == "shed":
                    best = (30.0, None)
                    for k in up:
                        roof = shapely.Polygon(rings[k]).buffer(0)
                        for q in tree.query(roof, predicate="intersects"):
                            a = roof.intersection(fuel[q][0]).area
                            if a >= best[0]:
                                best = (a, fuel[q][1])
                    if best[1] is not None:
                        firm = int(3 * rnd("firm", best[1]))
            else:
                for k in up:
                    p, G = b["parts"][k], highest(rings[k])
                    if G is None or p["y0"] - G >= LOW:
                        continue
                    if p["y1"] - (G + UP) >= KEEP:
                        new[k] = round(G + UP, 2)
                        say.append(f"{t.stem} {b['id']} part {k}: begins {UP} m over the ground, top kept (was {p['y0'] - G:.2f} clear)")
                    else:
                        say.append(f"{t.stem} {b['id']} part {k}: LEFT, {p['y0'] - G:.2f} clear and {p['y1'] - p['y0']:.2f} high: standing it on the ground would move the doors of the house")
            if new or firm is not None:
                rows = []
                for k, y0 in new.items():
                    p = b["parts"][k]
                    d = y0 - p["y0"]
                    if canopy:      # the whole roof moves
                        rows.append([k, y0, round(p["y1"] + d, 2), round(p["roof"]["ridge"] + d, 2) if "ridge" in p.get("roof", {}) else None])
                    else:           # the top stays
                        rows.append([k, y0, p["y1"], None])
                out.setdefault(t.stem, {})[str(b["id"])] = {"parts": rows, "fuel": firm}
    return out, say


def check(found, tiles=OUT / "buildings"):
    """What would stand in a roof that went up: parts of other houses under it that reach above its new underside."""
    boxes = []
    for t in sorted(tiles.glob("*_*.json")):
        i, j = map(int, t.stem.split("_"))
        for b in json.loads(t.read_text())["buildings"]:
            for p in b["parts"]:
                boxes.append((shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + [i * TILE, j * TILE]).buffer(0), p["y0"], p["y1"], str(b["id"])))
    tree, bad = shapely.STRtree([q[0] for q in boxes]), []
    for t, hs in found.items():
        i, j = map(int, t.split("_"))
        for h, v in hs.items():
            for k, y0, y1, _ in v["parts"]:
                mine = [q for q in boxes if q[3] == h]
                g = mine[k][0] if k < len(mine) else None
                if g is None:
                    continue
                for n in tree.query(g, predicate="intersects"):
                    o = boxes[n]
                    if o[3] != h and o[2] > y0 and o[1] < y0 and g.intersection(o[0]).area > 1:
                        bad.append(f"{t} {h} part {k} at {y0}: {o[3]} reaches {o[2]} under it")
    return bad


def write(found, tiles=OUT / "buildings"):
    """y0, y1 and the ridge of the parts in `found`, `fuel` on the roofs in it and off all others; only tiles that change are written"""
    n = 0
    for t in sorted(tiles.glob("*_*.json")):
        d = json.loads(t.read_text())
        mine, change = found.get(t.stem, {}), False
        for b in d["buildings"]:
            v = mine.get(str(b.get("id")))
            was = b.pop("fuel", None)
            now = v["fuel"] if v else None
            if now is not None:
                b["fuel"] = now
            change |= was != now
            for k, y0, y1, ridge in (v["parts"] if v else []):
                p = b["parts"][k]
                p["y0"], p["y1"] = y0, y1
                if ridge is not None:
                    p["roof"]["ridge"] = ridge
                change, n = True, n + 1
        if change:
            tmp = t.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
            tmp.rename(t)
    print("parts moved:", n)


def main():
    found, say = plan()
    for s in say:
        print(s)
    fuel = [(t, h, v["fuel"]) for t, hs in found.items() for h, v in hs.items() if v["fuel"] is not None]
    left = sum("LEFT" in s for s in say)
    print(f"{len(say) - left} roofs and parts move, {left} left; {len(fuel)} roofs over filling stations:", ", ".join(f"{h} ({f})" for _, h, f in fuel))
    for s in check(found):
        print("in the way:", s)
    if "--write" in sys.argv[1:]:
        (WORK / "roofs.json").write_text(json.dumps(found, separators=(",", ":"), sort_keys=True))
        write(found)


if __name__ == "__main__":
    main()

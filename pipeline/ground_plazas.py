"""Squares and forecourts with their own paving, where the map says that people walk on an area (highway=pedestrian, place=square), and the concrete lids
of the covered reservoirs.

  from ground_plazas import load, split, sign
  load()       # [(polygon, sign, number)], none over another

What a path's two numbers mean (groundMaterial.ts, plazaSurf): sign 6 slabs in panels, 7 brick, 8 stripes of light and dark setts, 9 a reservoir's lid;
number = direction in radians, 0 .. pi, + 4 * variant: how bright the slabs and lids are (0 .. 7), bands across the brick (1), dark brick at the foot of a wall (2), wide stripes (1).
"""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import Polygon

from common import CORE, WORK

SLABS, BRICK, STRIPES, LID = 6, 7, 8, 9
CHIPS, RUBBER, SAND = 2, 10, 11            # under play equipment (playSurf; chips are the bark of the beds, yardSurf)
EDGE = 0.12                                # m, how high the border round it stands
# seen in the picture from the air; these come first
HAND = [
    (Polygon([(1893.6, 1854.7), (1904.7, 1845.7), (1874.5, 1813.0), (1863.4, 1822.4)]), STRIPES, 0.82, 0),      # the way to the Ferry Building
    (196662099, BRICK, 0.82, 0), ("Harry Bridges Plaza", STRIPES, 2.20, 1),
    ("United Nations Plaza", BRICK, 0.16, 1), ("Hallidie Plaza", BRICK, 0.785, 0), ("One Post Plaza", BRICK, 0.17, 0),
]
OTHER = {"asphalt", "dirt", "wood", "glass", "rock", "grass", "compacted", "gravel", "fine_gravel", "ground", "rubber", "tartan", "artificial_turf"}


def _turn(g):
    c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
    d = np.diff(c, axis=0)
    d = d[np.argmax(np.hypot(*d.T))]
    return float(np.arctan2(d[1], d[0]) % np.pi)


HARD = ("concrete", "asphalt", "paved", "paving_stones", "brick", "bricks", "sett", "cobblestone", "unhewn_cobblestone", "stone", "tiles")


def paved_park(g, t, areas):
    """What is paved of a park that the map calls paved as a whole, or None: all but the beds that are drawn in it. Planters are things, not ground."""
    if t.get("leisure") not in ("park", "garden", "common") or t.get("surface") not in HARD:
        return None
    beds = [q for q, u in areas if u.get("leisure") == "garden" and u.get("surface") not in HARD and q.area > 6 and q.area < 0.5 * g.area and q.intersects(g)]
    return g.difference(shapely.union_all(beds)) if beds else g


@lru_cache
def load():
    _, areas = pickle.load(open(WORK / "ground_osm.pkl", "rb"))
    core, air = shapely.box(*CORE), np.load(WORK / "aerial_core.npy", mmap_mode="r")
    px = (CORE[2] - CORE[0]) / air.shape[1]
    rows = []
    for g, t in areas:
        if lid(g, t) and core.contains(g):
            x, z = (v.ravel() for v in np.meshgrid(np.arange(g.bounds[0], g.bounds[2], 1.5), np.arange(g.bounds[1], g.bounds[3], 1.5)))
            m = shapely.contains_xy(g, x, z)
            c = air[((z[m] - CORE[1]) / px).astype(int), ((x[m] - CORE[0]) / px).astype(int)].astype(float).mean(1)
            rows.append((len(HAND), g.area, g, LID, _turn(g), int(np.clip(round((np.median(c) - 125) / 10), 0, 7))))
            continue
        park = paved_park(g, t, areas)
        if park is not None and core.contains(g):
            x, z = (v.ravel() for v in np.meshgrid(np.arange(g.bounds[0], g.bounds[2], 0.7), np.arange(g.bounds[1], g.bounds[3], 0.7)))
            m = shapely.contains_xy(park, x, z)
            c = air[((z[m] - CORE[1]) / px).astype(int), ((x[m] - CORE[0]) / px).astype(int)].astype(float).mean()
            rows.append((len(HAND), g.area, park, BRICK if t["surface"].startswith("brick") else SLABS, _turn(g), int(np.clip(round((c - 125) / 10), 0, 7))))
            continue
        if not (t.get("highway") == "pedestrian" or t.get("place") == "square" or t.get("highway") == "footway" and t.get("area") == "yes"):
            continue
        by = next((h for h in HAND if h[0] in (t.get("osm"), t.get("name"))), None)
        if by is None and (t.get("surface") in OTHER or t.get("layer", "0") != "0" or t.get("level", "0") != "0" or t.get("bridge", "no") != "no" or t.get("building")
                           or t.get("covered", "no") != "no" or t.get("indoor", "no") != "no") or g.area < 60 or not core.contains(g):
            continue
        if by:
            rows.append((HAND.index(by), 0, g, *by[1:]))
            continue
        # as red and as bright as the brighter half of what the picture shows: the rest are trees and shadows
        x0, z0, x1, z1 = g.bounds
        x, z = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, 0.7), np.arange(z0, z1, 0.7)))
        m = shapely.contains_xy(g, x, z)
        c = air[((z[m] - CORE[1]) / px).astype(int), ((x[m] - CORE[0]) / px).astype(int)].astype(float)
        c = c[c.sum(1) >= np.median(c.sum(1))].mean(0)
        red = c[0] / c[2] > 1.015 and c[0] / c[1] > 1.02
        if t.get("surface", "").startswith("brick") or red and t.get("surface") != "concrete":
            rows.append((len(HAND), g.area, g, BRICK, _turn(g), t["osm"] % 2))
        else:
            rows.append((len(HAND), g.area, g, SLABS, _turn(g), int(np.clip(round((c.mean() - 125) / 10), 0, 7))))
    rows += [(k, 0, *h) for k, h in enumerate(HAND) if hasattr(h[0], "area")]
    out, taken = [], Polygon()
    for _, _, g, s, a, v in sorted(rows, key=lambda r: r[:2]):               # the small ones before those around them
        for p in shapely.get_parts(shapely.get_parts(g.difference(taken))):
            if p.geom_type == "Polygon" and p.area > 3:
                out.append((p, s, float(np.round(a % np.pi, 3)) + 4 * v))
        taken = taken.union(g)
    return out


def lid(g, t):
    """Is the area a covered reservoir with its lid in the open?"""
    return t.get("man_made") == "reservoir_covered" and t.get("location") != "underground" and "building" not in t and g.area > 300


def rims(level):
    """A low upstand of concrete round each lid, in the form of ground_walls.py. level(p) -> height of the ground at points."""
    import ground_walls as gw

    out = []
    for g, s, _ in load():
        if s != LID:
            continue
        c = np.asarray(shapely.geometry.polygon.orient(g.simplify(0.1)).exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            L = float(np.hypot(*(b - a)))
            if L < 0.3:
                continue
            k = max(int(round(L / 6)), 1) + 1
            p = a + (b - a) * np.linspace(0, 1, k)[:, None]
            n = np.tile([-(b - a)[1] / L, (b - a)[0] / L], (k, 1))
            y = level(p)
            out.append(dict(p=p, off=n, foot=y, back=y - 0.02, top=np.full(k, y.max() + 0.34), s=np.linspace(0, L, k), up=True, cap=0.08, over=0.0, thick=0.35, wild=False,
                            look=(gw.POURED, 2), fp=p, fn=n, fy=y))
    return out


@lru_cache
def play():
    """[(polygon, sign, number)]: the ground under play equipment, from the list of the track that places it (WORK/play_ground.json)."""
    import json

    f = WORK / "play_ground.json"
    out = []
    for q in json.loads(f.read_text()) if f.exists() else ():
        g = shapely.make_valid(Polygon(q["ring"], q["holes"]))
        s = {"rubber": RUBBER, "sand": SAND}.get(q["surface"], CHIPS)
        out += [(shapely.geometry.polygon.orient(p.simplify(0.06)), s, float(q["osm"] % 4) if s == RUBBER else 0.0) for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 3]
    return out


def edges(level, walks, log=print):
    """A border of boards round the play equipment, open for a metre and a half where a path is nearest, in the form of ground_walls.py. -> runs, openings"""
    import ground_walls as gw

    out, gaps = [], []
    tree = shapely.STRtree(walks)
    for g, s, _ in play():
        r = g.exterior
        at = r.project(shapely.ops.nearest_points(r, walks[tree.nearest(g)])[0]) if len(walks) else 0.0
        m = np.asarray(r.interpolate(at).coords)[0]
        gaps.append(dict(x=round(float(m[0]), 2), z=round(float(m[1]), 2), w=1.5, surface={RUBBER: "rubber", SAND: "sand"}.get(s, "wood chips")))
        open_ = shapely.Point(m).buffer(0.75)
        for h in (r, *g.interiors):
            for l in shapely.get_parts(shapely.line_merge(h.difference(open_))):
                c = np.asarray(l.coords)
                for a, b in zip(c[:-1], c[1:]):
                    L = float(np.hypot(*(b - a)))
                    if L < 0.12:
                        continue
                    k = max(int(round(L / 3)), 1) + 1
                    p = a + (b - a) * np.linspace(0, 1, k)[:, None]
                    n = np.tile([-(b - a)[1] / L, (b - a)[0] / L], (k, 1))
                    y = level(p)
                    out.append(dict(p=p, off=n, foot=y - 0.05, back=y - 0.05, top=y + EDGE, s=np.linspace(0, L, k), up=True, cap=0.0, over=0.0, thick=0.10, wild=False,
                                    look=(gw.BOARDS, 1), fp=p, fn=n, fy=y - 0.05))
    log(len(play()), "places under play equipment,", len(out), "pieces of border")
    return out, gaps


def beside(P, houses, gap=3.2):
    """What is left between a square and the houses along it, no wider than a gap: paved like the square."""
    H = shapely.STRtree(houses)
    out = []
    for p, s, v in P:
        if p.area < 150:
            continue
        near = [houses[k] for k in H.query(p.buffer(gap), predicate="intersects")]
        if near:
            g = shapely.union_all([p, *near], grid_size=0.01).buffer(gap / 2, join_style="mitre").buffer(-gap / 2 - 0.02, join_style="mitre").intersection(p.buffer(gap)).difference(p)
            out += [(q, s, v) for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 1]
    return out


def split(tiles, houses=None):
    """Cuts the paths of {tile: [(polygon, class, ...)]} along the squares' borders; with the houses' outlines what lies between them and a square belongs
    to it too. -> (tree over the parts inside, their (sign, number))"""
    P = load()
    by, parts, look = {"path": P}, [], []
    if houses:
        by["lot"] = by["dirt"] = beside(P, houses)
    # what lies under play equipment comes before everything else, whatever the map says is there
    for c in ("path", "lot", "dirt", "grass", "meadow", "pitch", "parking"):
        by[c] = play() + list(by.get(c, []))
    trees = {c: shapely.STRtree([p for p, *_ in q]) for c, q in by.items()}
    for ij, F in tiles.items():
        new = []
        for f in F:
            todo = [f[0]]
            for k in sorted(trees[f[1]].query(f[0], predicate="intersects")) if f[1] in by else ():
                p, s, v = by[f[1]][k]
                rest = []
                for q in todo:
                    a = q.intersection(p).area
                    if a < max(0.03 * q.area, 0.3) if f[1] == "path" and s in (SLABS, BRICK, STRIPES, LID) else a < 0.3:
                        rest.append(q)
                        continue
                    whole = a > 0.97 * q.area or q.area - a < 0.3
                    for g, into in ((q, True),) if whole else ((q.intersection(p), True), (q.difference(p), False)):
                        for g in shapely.get_parts(shapely.get_parts(g)):
                            if g.geom_type != "Polygon" or g.area < 1e-4:
                                continue
                            if into:
                                new.append((g, "path", *f[2:]))
                                parts.append(g)
                                look.append((s, v))
                            else:
                                rest.append(g)
                todo = rest
            new += [(q, *f[1:]) for q in todo]
        tiles[ij] = new
    return shapely.STRtree(parts), np.array(look).reshape(-1, 2)


if __name__ == "__main__":
    from collections import Counter

    L = load()
    print(len(L), "pieces,", round(sum(p.area for p, *_ in L)), "m2", Counter((s, int(v // 4)) for _, s, v in L))

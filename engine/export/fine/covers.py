"""What the ground of ring A does round the lids, boxes and grates that ITEMS sets into it (their part draws them, lowered so that each top
stands 1 mm proud): the slabs are cut round a box in the walk, with a joint about it and a floor under it; a manhole or cistern lid in the
road often sits in a collar of newer asphalt or of concrete, 4 mm proud of the road, so that the lid lies a little below it; and the road
has settled round each lid and box in it, a few mm, where water then stands (map.py).

Rows as ITEMS' parts read them: round7/data/items, and over the city's nine tiles their dressed placement (work/items/tl2, SF_LIDS_DRESSED;
without it, within 225 m of the origin the one parts/items/part.json names).

  rows(box) -> [Cover]
"""
from __future__ import annotations

import json
import os
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from geo import rng_at

HOME = Path.home()
SF = HOME / "scratch-ref/sf-drive"
ORIGIN = (830.0, 2135.0)
KINDS = {"manhole_lid", "water_box", "pull_box", "cleanout", "trench_drain", "tree_grate", "cistern_ring", "cistern_lid", "vault_lights", "steel_plate"}
BUILT = SF / "work/items/built"
# ITEMS' dressed placement of the city's nine tiles (x 446..1214, z 1751..2519): inside those its rows stand for the placed ones
DRESSED = Path(os.environ.get("SF_LIDS_DRESSED", SF / "work/items/tl2"))
CITY = (446.0, 1751.0, 1214.0, 2519.0)
LIDS = {"manhole_lid", "cistern_lid"}                       # what may sit in a collar
BOXES = {"water_box", "pull_box", "cleanout", "vault_lights", "trench_drain"}


@dataclass
class Cover:
    kind: str
    look: int
    plan: shapely.Polygon        # its outline in the world's plan
    y: float                     # height of its foot at its middle


def sources():
    """(placed dir, dressed dir or None, where the dressed rows stand for the placed ones: (x, z) -> bool): the city's nine tiles from
    DRESSED where that is, else as ITEMS' one part was made (dressed within 225 m of the origin)."""
    placed, dressed = SF / "round7/data/items", None
    f = SF / "engine/parts/items/part.json"
    if f.exists():
        info = json.loads(f.read_text()).get("info", {})
        placed = Path(info.get("placed", placed))
        if info.get("dressed"):
            dressed = Path(info["dressed"].split(":")[0])
    if DRESSED.is_dir():
        return placed, DRESSED, lambda x, z: CITY[0] <= x < CITY[2] and CITY[1] <= z < CITY[3]
    return placed, dressed, lambda x, z: math.hypot(x - ORIGIN[0], z - ORIGIN[1]) < 225.0


_outline = {}


def outline(kind, look):
    """Convex outline of a look's finest form in its own plan (x, z)."""
    if (kind, look) not in _outline:
        z = np.load(BUILT / f"{kind}.npz")
        P = np.concatenate([z[f"{look}.0.{p}.position"] for p in ("item", "item_cut", "glow") if f"{look}.0.{p}.position" in z.files])
        _outline[(kind, look)] = np.asarray(shapely.convex_hull(shapely.multipoints(P[:, [0, 2]])).exterior.coords)
    return _outline[(kind, look)]


def rows(box):
    placed, dressed, inside = sources()
    x0, z0, x1, z1 = box
    out = []
    for i in range(int(x0 // 256), int(x1 // 256) + 1):
        for j in range(int(z0 // 256), int(z1 // 256) + 1):
            f = placed / f"{i}_{j}.json"
            if not f.exists():
                continue
            D = json.loads(f.read_text())
            mine = [(D["kinds"][r[0]], r, i, j) for r in D["rows"]]
            if dressed is not None and (dressed / f.name).exists():
                E = json.loads((dressed / f.name).read_text())
                near = lambda r, i=i, j=j: inside(i * 256 + r[2], j * 256 + r[4])  # noqa: E731
                mine = [q for q in mine if not near(q[1])] + [(E["kinds"][r[0]], r, i, j) for r in E["rows"] if near(r)]
            for kind, r, ii, jj in mine:
                if kind not in KINDS:
                    continue
                X, Y, Z = ii * 256 + r[2], r[3], jj * 256 + r[4]
                if not (x0 <= X <= x1 and z0 <= Z <= z1):
                    continue
                h, k = r[5], (r[6] if len(r) > 6 else 1.0)
                s, c = math.sin(h), math.cos(h)
                o = outline(kind, int(r[1]))
                P = np.column_stack([X + (c * o[:, 0] + s * o[:, 1]) * k, Z + (-s * o[:, 0] + c * o[:, 1]) * k])  # as itemBuild.ts
                out.append(Cover(kind, int(r[1]), shapely.Polygon(P), float(Y)))
    return out


def collars(covers, road, rng):
    """[(polygon with the lid's hole, kind 'asphalt' or 'concrete')] round some of the lids that lie in the road."""
    out = []
    for c in covers:
        if c.kind not in LIDS or not road.contains(c.plan.centroid):
            continue
        rng = rng_at(31, c.plan.centroid.coords[0])           # each lid its own (rng is not used: the same collar in every build)
        if rng.random() > 0.9:                           # (few lids lie in the road: nearly all of them have one)
            continue
        ctr = np.asarray(c.plan.centroid.coords[0])
        rad = math.sqrt(c.plan.area / math.pi)
        m = rng.uniform(0.15, 0.4)
        if rng.random() < 0.3:
            outer = shapely.Point(ctr).buffer(rad + m, quad_segs=16)
        else:                                            # square, turned as the frame or as the street
            a = rng.uniform(0, math.pi / 2)
            e = rad + m
            q = np.array([[-e, -e], [e, -e], [e, e], [-e, e]])
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            outer = shapely.Polygon(ctr + q @ R.T)
        g = outer.difference(c.plan.buffer(0.004)).intersection(road)
        if not g.is_empty and g.area > 0.05:
            out.append((g, "concrete" if rng.random() < 0.35 else "asphalt"))
    return out


def dips(covers, road, rng):
    """[(outline coords, depth in metres)] of the road's settling round each lid, box and drain in it."""
    out = []
    for c in covers:
        if c.kind == "steel_plate" or not road.contains(c.plan.centroid):
            continue
        out.append((np.round(np.asarray(c.plan.exterior.coords), 4).tolist(), round(float(rng_at(33, c.plan.centroid.coords[0]).uniform(0.002, 0.007)), 4)))
    return out


def walk_boxes(covers, walk):
    """Outlines of the boxes, lids and drains that lie in the walk: the slabs are cut round them."""
    return [c.plan for c in covers if c.kind in BOXES | LIDS and walk.contains(c.plan.centroid)]

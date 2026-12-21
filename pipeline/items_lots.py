"""Houses that have a model of their own (blender/landmarks): nothing of the items hangs on their walls, stands on their steps, under their porches or in their front yards. What
stands on the pavement before them stays.

  gone()          {id of the house: name of the model}: `replaces` in public/data/landmarks.json and in the manifest of the models (LANDMARKS: another folder than public/assets/landmarks)
  mark(houses)    writes the name into each house of a tile (`landmark`), as the page does (src/world/tile.worker.ts)
  Lots            the ground of these houses from the wall to the pavement
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

import items_ground
import landmark_mask
from common import OUT

DEEP = 9.0          # metres from the wall to the kerb: more is a square, and that is not a front yard
STREET = {"sidewalk", "road", "path"}


@lru_cache(maxsize=1)
def gone():
    out = {}
    f = OUT / "landmarks.json"
    if f.exists():
        out |= {str(i): r["name"] for r in json.loads(f.read_text())["landmarks"] for i in r["replaces"]}
    for d in (os.environ.get("LANDMARKS"), OUT.parent / "assets/landmarks", Path(__file__).parents[1] / "public/assets/landmarks"):
        f = Path(d or "-") / "manifest.json"
        if f.exists():
            out |= {str(i): n for i, n in json.loads(f.read_text()).get("replaces", {}).items()}
            break
    return out


def mark(houses):
    for b in houses:
        if str(b["id"]) in gone():
            b["landmark"] = gone()[str(b["id"])]
    return houses


class Lots:
    def __init__(self, houses):
        """houses: [(house, origin of its tile, [its street fronts as items_place.fronts gives them])]"""
        walls, plots = [], []
        for b, o, fronts in houses:
            walls.append(shapely.union_all([shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + o).buffer(0) for p in b["parts"]]))
            if b["use"] in ("flats", "apartments", "house"):                       # its steps and beds, as far as the kerb: where the pavement begins says items_ground
                walls[-1] = shapely.union_all([walls[-1], *(shapely.Polygon([a - n * .3, c - n * .3, c + n, a + n]) for a, c, u, n, L, ya, yb, d in fronts)])
                plots += [shapely.Polygon([a - n * .3, c - n * .3, c + n * d, a + n * d]).buffer(.05) for a, c, u, n, L, ya, yb, d in fronts if d < DEEP]
        self.walls, self.plots = shapely.STRtree(walls), shapely.STRtree(plots)
        self.box = [g.bounds for g in walls + plots]

    def at(self, p):
        """In such a house or between its wall and the pavement."""
        if not any(a < p[0] < c and b < p[1] < d for a, b, c, d in self.box):
            return False
        q = shapely.Point(*p)
        return len(self.walls.query(q, predicate="intersects")) > 0 or len(self.plots.query(q, predicate="intersects")) > 0 and items_ground.name(p) not in STREET


def porch(p):
    """On paving that belongs to a model, and that is a step or has a roof."""
    if landmark_mask.floor(*p) is None:
        return False
    y = [landmark_mask.floor(p[0] + a, p[1] + b) for a in (-.6, 0, .6) for b in (-.6, 0, .6)]
    y = [v for v in y if v]
    return landmark_mask.over(*p) is not None or max(y) - min(y) > .07

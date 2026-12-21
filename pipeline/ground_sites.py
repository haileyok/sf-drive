"""Single places that no map draws as they are, by hand: after photographs and the lidar, or because a landmark's model (docs/LANDMARKS.md) needs it so.

AREAS   [(polygon, class of the ground)], for ground_classes.py
COURTS  [(polygon, sign, number)], paving with its own pattern (ground_plazas.py), over whatever lies there
CUTS    [(x, z, width, heading)], kerbs lowered for drives that end at no garage, for ground_ramps.py: like WORK/driveways.json
BARE    [polygon], no front yards, no walls and nothing planted: a model's own steps lie there. The ground runs flush with the pavement (ground_sunk.py)
JOINS   footbridges that run up to an opening in a landmark's parapet, for ground_decks.py: a point on the deck, the opening's two ends on the wall's outer
        face, the floor's and the parapet's height there, and how far from the wall the deck leaves its measured course
PAVED   [polygon], the sidewalk goes on up to a model's wall, whatever the map has there (ground_classes.py): no lot, no yard
TERRACES level ground behind a wall at the street that the map's terrain of 1 m shows as a slope down to the pavement (ground_sunk.py)
keep()  where the ground has to go in under a model because its walls stand elsewhere than those of the map's house (ground_mesh.py)
STRAIGHT [(from, to)], stretches of a wall at the street that has a kink on the map and none in truth: drawn straight, on the pavement's side of the line (ground_sunk.py)
FLOORS  {landmark: outline}, floors of models that lie lower than the ground around them: no ground at all inside
"""
from __future__ import annotations

import json

import numpy as np
import shapely
from shapely.geometry import Polygon

# ---- the Fairmont's forecourt on Mason Street: a drive of light stone with a darker course round it, a lawn at the north, a walk between that and the house
DRIVE = Polygon([(447.45, 1588.48), (452.83, 1590.22), (460.71, 1575.03), (461.62, 1571.53), (466.15, 1572.31), (468.86, 1556.54), (463.63, 1555.64), (463.44, 1554.39), (460.54, 1544.66),
                 (455.11, 1543.83)])
LAWN = Polygon([(443.63, 1610.76), (447.01, 1591.04), (451.94, 1592.50), (454.90, 1590.57), (460.29, 1577.49), (459.63, 1591.38), (455.95, 1612.87)])
# up to the drive
LAWN = shapely.union_all([LAWN, Polygon([(447.45, 1588.48), (447.01, 1591.04), (451.94, 1592.50), (454.90, 1590.57), (460.29, 1577.49), (460.71, 1575.03), (452.83, 1590.22)])], grid_size=0.001)
# the walk ends at the wall over Sacramento Street, and goes in under the house in front of its north wing
WALK = Polygon([(457.10, 1606.05), (460.62, 1606.10), (461.60, 1606.27), (462.60, 1606.44), (464.20, 1590.90), (462.65, 1589.20), (464.95, 1575.76), (460.71, 1575.03), (459.63, 1591.38)])
# the other lawn runs up to the wall over California Street and to the house
LAWN_S = Polygon([(461.42, 1521.36), (464.86, 1521.93), (471.24, 1522.98), (474.20, 1523.47), (474.50, 1524.95), (475.30, 1525.20), (474.70, 1528.80), (470.27, 1528.91), (468.52, 1530.10), (461.60, 1525.45)])
ALONG = float(np.arctan2(1588.48 - 1543.83, 447.45 - 455.11)) - np.pi / 2          # across the street, so that the long joints run along it
STONE, BORDER, COURSE = 2, 3, 0.30


def _border(p, sign):
    """A course of darker stones along the inside of the outline, mitred: one piece to each side."""
    inner = p.buffer(-COURSE, join_style="mitre", mitre_limit=8)
    a, b = np.asarray(shapely.geometry.polygon.orient(p).exterior.coords), inner.exterior
    out = []
    for u, v in zip(a[:-1], a[1:]):
        d = (v - u) / np.hypot(*(v - u))
        strip = Polygon([u - d * 0.01, v + d * 0.01, v + d + np.array([-d[1], d[0]]) * COURSE, u - d + np.array([-d[1], d[0]]) * COURSE]).intersection(p.difference(inner))
        for q in out:
            strip = strip.difference(q[0])
        t = float((np.arctan2(d[1], d[0]) - np.pi / 2) % np.pi)
        out += [(q, sign, t + 4.0 * BORDER) for q in shapely.get_parts(strip) if q.geom_type == "Polygon" and q.area > 0.05]
    return out


def courts():
    from ground_plazas import STRIPES

    t = ALONG % np.pi
    return _border(DRIVE, STRIPES) + [(DRIVE, STRIPES, t + 4.0 * STONE), (WALK, STRIPES, t + 4.0 * STONE)]


# ---- the Peace Plaza: concrete from the sidewalk of Geary Boulevard to the wall and the foot of the stair, all along
FOOT = Polygon([(-1240.0, 724.0), (-1240.0, 733.5), (-1224.0, 735.0), (-1212.0, 738.0), (-1202.0, 740.0), (-1180.0, 740.0), (-1180.0, 726.0)])
AREAS = [(DRIVE, "path"), (WALK, "path"), (LAWN, "grass"), (LAWN_S, "grass"), (FOOT, "path")]
_W = float(np.arctan2(-np.cos(ALONG), -np.sin(ALONG)) % (2 * np.pi))                # out into the street
CUTS = [(448.35, 1583.3, 5.0, _W), (454.3, 1548.9, 5.0, _W)]

# ---- Mission Dolores: the steps of the basilica and of the old mission beside it
BARE = [Polygon([(-943.0, -1533.0), (-919.4, -1531.4), (-913.6, -1561.3), (-920.9, -1561.8), (-942.6, -1542.5)])]
# along the nave the ground goes on to its wall and in under it
FLOORS = {"mission_dolores": [(-914.9, -1561.1), (-917.0, -1535.3), (-922.2, -1535.7), (-922.2, -1536.0), (-928.4, -1536.0), (-928.7, -1538.0), (-941.95, -1538.9), (-941.7, -1542.2), (-921.1, -1561.6)]}


# ---- over Clay Street to the promenade of Embarcadero One; at the south side it ends at one of the map's houses and stays closed
JOINS = [dict(at=(1427.2, 1875.0), ends=((1426.76, 1863.11), (1429.82, 1863.62)), floor=11.10, top=12.10, run=8.6)]


# ---- the Fairmont's lawn at the corner of Mason and Sacramento Street
STRAIGHT = [((448.2, 1604.61), (445.9, 1603.71))]


# ---- the Fairmont stands on a terrace, level at 88.2 m up to the walls over both side streets, as the lidar has it; hedges grow along them. Each wall runs up to the corner of
# the house. walls: line (the terrace on its left), level of the ground behind it; `after`: from this point on the old wall's own line. old: a point on the wall that goes.
# core: where the ground is set to between low and high, plus `soft` metres round it
CORNER_N, CORNER_S = [(462.60, 1606.44), (461.60, 1606.27), (460.62, 1606.10), (453.13, 1605.78)], [(464.86, 1521.93), (471.24, 1522.98), (474.20, 1523.47), (474.50, 1524.95)]
TERRACES = [
    dict(name="Fairmont, Sacramento Street", old=(453.13, 1605.78), walls=[dict(line=CORNER_N, after=(453.13, 1605.78), level=88.15)], low=88.15, high=88.30, soft=3.5,
         core=[(460.62, 1606.10), (453.13, 1605.78), (449.45, 1605.02), (445.90, 1603.71), (445.60, 1601.50), (459.00, 1601.50), (460.80, 1589.40), (466.30, 1590.30), (463.50, 1606.60)]),
    dict(name="Fairmont, California Street", old=(468.29, 1522.50), walls=[dict(line=[(461.42, 1521.36), (464.86, 1521.93)], level=87.60), dict(line=CORNER_S, level=88.15)], low=88.15, high=88.30, soft=3.0,
         core=[(465.30, 1522.00), (471.24, 1522.98), (474.20, 1523.47), (474.50, 1524.95), (477.40, 1525.40), (474.70, 1541.70), (468.90, 1540.50), (470.40, 1531.00), (465.30, 1526.50)]),
]
PAVED = [Polygon([(453.13, 1605.78), (460.62, 1606.10), (461.60, 1606.27), (461.60, 1609.85), (453.13, 1608.50)]),
         Polygon([(474.20, 1523.47), (474.50, 1524.95), (474.70, 1526.05), (537.80, 1536.50), (538.20, 1534.03)]),
         Polygon([(-942.6, -1533.5), (-917.9, -1531.4), (-917.6, -1537.9), (-922.1, -1538.3), (-928.6, -1538.8), (-942.4, -1539.8)])]


def keep(name):
    """The strips along a model's walls where the ground goes in under it (ground_keep.json, LANDMARKS' tool gap.py against the finished tiles), as one area."""
    from pathlib import Path

    f = json.loads(Path(__file__).with_name("ground_keep.json").read_text())
    return shapely.union_all([Polygon(r) for r in f.get(name, ())])


def straighten(runs):
    """Draws the walls of ground_walls.pkl straight between two of their points, as STRAIGHT has them. -> how far a point moved at most"""
    far = 0.0
    for a, b in STRAIGHT:
        for r in runs:
            p = np.asarray(r["p"])
            i, j = (int(np.hypot(*(p - q).T).argmin()) for q in (a, b))
            if max(np.hypot(*(p[i] - a)), np.hypot(*(p[j] - b))) > 0.1 or j - i < 2:
                continue
            far = max(far, float(np.abs((p[i:j + 1] - p[i]) @ np.array([-(p[j] - p[i])[1], (p[j] - p[i])[0]]) / np.hypot(*(p[j] - p[i]))).max()))
            q = np.r_[np.arange(i + 1), np.arange(j, len(p))]                    # nothing between the two
            for k in ("foot", "back", "top"):
                r[k] = np.asarray(r[k])[q]
            p = p[q]
            d = np.diff(p, axis=0)
            n = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(*d.T)[:, None]
            m = np.vstack([n[:1], n[1:] + n[:-1], n[-1:]])
            m /= np.hypot(*m.T)[:, None]
            m[1:-1] /= np.maximum((m[1:-1] * n[1:]).sum(1), 0.5)[:, None]
            sign = np.sign((m * np.asarray(r["off"])[q]).sum())
            off = np.asarray(r["off"])[q].copy()
            off[i:i + 2] = sign * m[i:i + 2]
            r["p"], r["off"], r["s"] = p, off, np.r_[0, np.cumsum(np.hypot(*d.T))]
    return far


def replaced():
    """{number of a building: landmark that stands in its place}, from the models' manifest beside the data folder."""
    from common import OUT

    f = OUT.parent / "assets/landmarks/manifest.json"
    return json.loads(f.read_text())["replaces"] if f.exists() else {}


def covered(names):
    """Where those models have walls or floors of their own (landmark_mask.py), as one area."""
    import landmark_mask as lm
    from rasterio.features import shapes
    from rasterio.transform import Affine

    out = []
    for m in lm._load():
        if m[0] in names:
            a = (m[4] | (m[5] > 0)).astype(np.uint8)
            out += [shapely.geometry.shape(g) for g, _ in shapes(a, mask=a > 0, transform=Affine(lm.CELL, 0, m[1], 0, lm.CELL, m[2]))]
    return shapely.union_all(out)

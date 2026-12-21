"""Single places that no map draws as they are, by hand: after photographs and the lidar, or because a landmark's model (docs/LANDMARKS.md) needs it so.

AREAS   [(polygon, class of the ground)], for ground_classes.py
COURTS  [(polygon, sign, number)], paving with its own pattern (ground_plazas.py), over whatever lies there
CUTS    [(x, z, width, heading)], kerbs lowered for drives that end at no garage, for ground_ramps.py: like WORK/driveways.json
BARE    [polygon], no front yards, no walls and nothing planted: a model's own steps lie there. The ground runs flush with the pavement (ground_sunk.py)
JOINS   footbridges that run up to an opening in a landmark's parapet, for ground_decks.py: a point on the deck, the opening's two ends on the wall's outer
        face, the floor's and the parapet's height there, and how far from the wall the deck leaves its measured course
FLOORS  [outline], floors of models that lie lower than the ground around them: no ground at all inside
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

# ---- the Fairmont's forecourt on Mason Street: a drive of light stone with a darker course round it, a lawn at the north, a walk between that and the house
DRIVE = Polygon([(447.45, 1588.48), (452.83, 1590.22), (460.71, 1575.03), (461.62, 1571.53), (466.15, 1572.31), (468.86, 1556.54), (463.63, 1555.64), (463.44, 1554.39), (460.54, 1544.66),
                 (455.11, 1543.83)])
LAWN = Polygon([(443.63, 1610.76), (447.01, 1591.04), (451.94, 1592.50), (454.90, 1590.57), (460.29, 1577.49), (459.63, 1591.38), (455.95, 1612.87)])
# up to the drive
LAWN = shapely.union_all([LAWN, Polygon([(447.45, 1588.48), (447.01, 1591.04), (451.94, 1592.50), (454.90, 1590.57), (460.29, 1577.49), (460.71, 1575.03), (452.83, 1590.22)])], grid_size=0.001)
WALK = Polygon([(458.51, 1613.31), (462.20, 1591.82), (464.95, 1575.76), (460.71, 1575.03), (459.63, 1591.38), (455.95, 1612.87)])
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


# ---- the Peace Plaza: paving from the sidewalk of Geary Boulevard to the foot of the stair
FOOT = Polygon([(-1201.3, 728.5), (-1201.3, 736.05), (-1192.6, 737.6), (-1190.4, 737.5), (-1190.4, 729.0)])
AREAS = [(DRIVE, "path"), (WALK, "path"), (LAWN, "grass"), (FOOT, "path")]
_W = float(np.arctan2(-np.cos(ALONG), -np.sin(ALONG)) % (2 * np.pi))                # out into the street
CUTS = [(448.35, 1583.3, 5.0, _W), (454.3, 1548.9, 5.0, _W)]

# ---- Mission Dolores: the steps of the basilica and of the old mission beside it
BARE = [Polygon([(-943.0, -1533.0), (-919.4, -1531.4), (-913.6, -1561.3), (-920.9, -1561.8), (-942.6, -1542.5)])]
FLOORS = [[(-914.9, -1561.1), (-917.0, -1535.3), (-922.2, -1535.7), (-942.3, -1534.6), (-941.7, -1542.2), (-921.1, -1561.6)]]


# ---- over Clay Street to the promenade of Embarcadero One; at the south side it ends at one of the map's houses and stays closed
JOINS = [dict(at=(1427.2, 1875.0), ends=((1426.76, 1863.11), (1429.82, 1863.62)), floor=11.10, top=12.10, run=8.6)]


def replaced():
    """{number of a building: landmark that stands in its place}, from the models' manifest beside the data folder."""
    import json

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

"""Places with two street levels: underpasses, tunnel mouths and street bridges.

The ground is one height field nearly everywhere. Where a street dives under another one it is not, and a
smoothing filter would turn the retaining walls into ramps. A ZONE is the lower level's footprint: a ring,
counter-clockwise, where every point says what the edge that starts there is:
  w  a wall: lower level on the left, upper level on the right
  p  the same, with a tunnel mouth in it
  o  open: both levels are the same surface there
The surface is then fitted twice, once without the cells just above the walls and once without those just
below. A DECK is a street bridge over a zone: a strip between two lines, cut off by the zone.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

REACH = 14.0        # how far a wall keeps the other level's cells out of a fit
PORTAL = dict(broadway=11.0)   # and above a tunnel mouth
SMEAR = 6.0         # how far the survey's interpolation under a bridge reaches from its ends


def _sd(s, d):
    """Points given as x + z, x - z."""
    return ((s + d) / 2, (s - d) / 2)


ZONES = {
    # Geary's express lanes under Fillmore
    "geary": [(-1625.7, 630.9, "w"), (-1354.2, 675.2, "o"), (-1359.8, 699.4, "w"), (-1629.3, 654.4, "o")],
    # Broadway in front of its tunnel, under Hyde
    "broadway": [(-360, 1969.5, "w"), (-276, 1979.5, "w"), (-236, 1985, "w"), (-214, 1989.8, "w"), (-164, 1998, "p"),
                 (-167, 2015.5, "w"), (-219, 2008.5, "w"), (-236, 2004, "w"), (-363, 1984, "o")],
    # and under Presidio Avenue and Masonic: the ramps down to the tunnel from the west and from the east
    "geary_w": [(-2892.0, 417.2, "w"), (-2850.0, 423.3, "w"), (-2808.0, 430.0, "w"), (-2775.5, 433.6, "p"), (-2775.5, 451.6, "w"),
                (-2808.0, 448.1, "w"), (-2850.0, 442.3, "w"), (-2892.0, 435.5, "o")],
    "geary_e": [(-2616.5, 445.6, "w"), (-2588.0, 450.1, "w"), (-2552.0, 455.2, "w"), (-2530.0, 458.3, "o"), (-2530.0, 478.6, "w"),
                (-2576.0, 470.9, "w"), (-2600.0, 466.7, "w"), (-2616.5, 463.8, "p")],
    # the James Lick Freeway under 23rd Street
    "t23": [(1136.0, -2643.0, "o"), (1190.0, -2643.0, "w"), (1190.0, -2621.0, "o"), (1136.0, -2621.0, "w")],
    "stockton_s": [(779.5, 1259, "o"), (799.5, 1262, "w"), (786.5, 1337.6, "p"), (766.5, 1333.8, "w")],
    "stockton_n": [(720.8, 1608.4, "p"), (739.2, 1611.6, "w"), (732.6, 1649.5, "o"), (714.2, 1646.4, "w")],
    # Beale under Harrison
    "beale": [(*_sd(3194, 1060), "w"), (*_sd(3194, 1240), "o"), (*_sd(3234, 1240), "w"), (*_sd(3234, 1060), "o")],
    # Main and Beale's end under Bryant, and the lane below Bryant's retaining wall
    "bryant": [(2176, 712, "o"), (2203, 757, "o"), (2228, 790, "o"), (2303, 864, "o"), (2296, 872, "w"), (2222.2, 798, "w"),
               (2210.5, 806.1, "o"), (2183.9, 770.4, "w"), (2192.6, 761.6, "w"), (2184.6, 749.6, "w"), (2176.6, 735.2, "w"),
               (2170, 730, "w"), (2168, 718, "o")],
    # Hallidie Plaza under Cyril Magnin
    # Mission Creek under 4th and 3rd Street
    "fourth": [(*_sd(1720, 2476), "w"), (*_sd(1758, 2476), "o"), (*_sd(1758, 2391), "w"), (*_sd(1720, 2391), "o")],
    "third": [(2275.0, -183.5, "w"), (2300.0, -167.1, "o"), (2274.6, -129.6, "w"), (2251.0, -145.2, "o")],
    # the streetcars' way down to their tunnel in the middle of Duboce Avenue
    "duboce": [(-1099.7, -986.9, "w"), (-1064.0, -985.1, "w"), (-1040.0, -982.9, "w"), (-1016.0, -980.9, "w"), (-995.0, -979.6, "w"), (-981.5, -978.8, "p"),
               (-982.0, -969.1, "w"), (-1052.5, -975.0, "w"), (-1052.2, -978.4, "w"), (-1100.0, -982.4, "o")],
    # the T line's way down to its tunnel in the middle of 4th Street
    "t_line": [(*_sd(1728.4, 1297.0), "w"), (*_sd(1728.4, 1384.0), "o"), (*_sd(1739.2, 1384.0), "w"), (*_sd(1739.2, 1297.0), "p")],
    # the streets under 20th Street's viaduct
    "t20": [(2058.2, -1998.5, "o"), (2320.0, -1981.4, "o"), (2319.0, -1964.6, "o"), (2057.0, -1981.7, "w")],
}

# left side, right side (looking along the street), kerb: width of the sidewalk, or the kerb line itself
DECKS = {
    "fillmore": dict(zone="geary", left=[(-1496.0, 645.0), (-1502.0, 681.2)], right=[(-1479.4, 647.7), (-1485.4, 684.0)], wl=2.4, wr=2.4),
    "hyde": dict(zone="broadway", left=[(-234.4, 1980.0), (-237.9, 2010.0)], right=[(-215.2, 1981.8), (-219.6, 2012.6)], wl=3.8, wr=1.6),
    "harrison": dict(zone="beale", left=[_sd(3185, 1131.2), _sd(3245, 1131.2)], right=[_sd(3185, 1168.9), _sd(3245, 1168.9)], wl=3.4, wr=2.0),
    "bryant": dict(zone="bryant", left=[(2183.4, 769.6), (2210.9, 806.6)], right=[(2193.6, 759.6), (2223.0, 798.6)],
                   wl=[(2182.0, 767.7), (2224.7, 811.3)], wr=0.5),
    "fourth": dict(zone="fourth", left=[_sd(1755, 2380), _sd(1755, 2485)], right=[_sd(1724.5, 2380), _sd(1724.5, 2485)], wl=4.9, wr=2.8),
    "third": dict(zone="third", left=[(2266.8, -125.2), (2301.0, -177.6)], right=[(2248.8, -137.0), (2283.0, -189.2)], wl=1.5, wr=4.5),
    "t23": dict(zone="t23", left=[(1130.0, -2624.6), (1196.0, -2621.4)], right=[(1130.0, -2641.2), (1196.0, -2638.4)], wl=2.2, wr=2.2),
    "t20": dict(zone="t20", left=[(2050.0, -1984.0), (2325.0, -1966.0)], right=[(2050.8, -1996.9), (2325.0, -1978.9)], wl=1.8, wr=1.8),
}

# What lies in a zone at the lower level where the map only shows what is above: class by polygon, first wins.
_BEALE = [Polygon([_sd(3198, 1118), _sd(3198, 1182), _sd(3227.2, 1182), _sd(3227.2, 1118)])]
# Where the survey shows neither of the two levels: Duboce's second track lies on a shelf half way down; it goes on the floor of the first.
VOID = {"duboce": Polygon([(-1056.1, -979.1), (-966.5, -971.6), (-967.1, -964.3), (-1056.8, -971.7)])}
# Where it sinks over a tunnel's mouth as if the street above were a slope: says nothing about the upper level.
BLUR = {"t_line": Polygon([_sd(1725.0, 1270.0), _sd(1725.0, 1297.0), _sd(1742.0, 1297.0), _sd(1742.0, 1270.0)]),
        "duboce": Polygon([(-985.0, -988.0), (-970.5, -988.0), (-970.5, -964.0), (-985.0, -964.0)])}
UNDER = {
    "geary": [("road", None)], "duboce": [("road", None)], "t_line": [("road", None)], "geary_w": [("road", None)], "geary_e": [("road", None)],
    "t23": [("road", Polygon([(1141.5, -2643), (1180.5, -2643), (1180.5, -2621), (1141.5, -2621)])), ("path", None)],
    "broadway": [("road", None)], "bryant": [("road", "deck")],
    "fourth": [("water", None)], "third": [("water", None)],
    "beale": [("road", _BEALE[0]), ("sidewalk", Polygon([_sd(3194, 1118), _sd(3194, 1182), _sd(3234, 1182), _sd(3234, 1118)]))],
}


def zone_poly(name):
    return Polygon([p[:2] for p in ZONES[name]])


@lru_cache
def zones_union():
    u = shapely.unary_union([zone_poly(n) for n in ZONES])
    shapely.prepare(u)
    return u


def walls(name, kinds="wp"):
    """Runs of wall edges as polylines, lower level on their left."""
    r = ZONES[name]
    n = len(r)
    is_w = [p[2] in kinds for p in r]
    if not any(is_w):
        return []
    start = next(i for i in range(n) if is_w[i] and not is_w[i - 1]) if not all(is_w) else 0
    out, cur = [], None
    for q in range(n):
        i = (start + q) % n
        if is_w[i]:
            cur = cur or [r[i][:2]]
            cur.append(r[(i + 1) % n][:2])
        elif cur:
            out.append(LineString(cur))
            cur = None
    if cur:
        out.append(LineString(cur))
    return out


def deck_strip(name):
    d = DECKS[name]
    return Polygon(list(d["left"]) + list(d["right"])[::-1]).buffer(0)


def deck_poly(name):
    return deck_strip(name).intersection(zone_poly(DECKS[name]["zone"]))


def deck_faces(name):
    """[(polygon, class, side)] of a bridge's top, and the two kerb frames (ox, oz, dx, dz): sidewalk on the left of d."""
    d, P = DECKS[name], deck_poly(name)
    out, sides = [], []
    rest = P
    for k, (key, w) in enumerate((("left", d["wl"]), ("right", d["wr"]))):
        e = np.array(d[key], float)
        if key == "right":
            e = e[::-1]                          # both sides now run with the bridge on their right... of the left side
        # e runs so that the outside is on its left
        dr = (e[-1] - e[0]) / np.linalg.norm(e[-1] - e[0])
        nl = np.array([-dr[1], dr[0]])
        if isinstance(w, list):
            kerb = np.array(w, float)
        else:
            kerb = e - nl * w
        kd = (kerb[-1] - kerb[0]) / np.linalg.norm(kerb[-1] - kerb[0])
        kn = np.array([-kd[1], kd[0]])
        far = kerb + kn * 40
        walk = Polygon(np.vstack([kerb, far[::-1]])).intersection(P)
        top = Polygon(np.vstack([kerb, (kerb + kn * 0.15)[::-1]])).intersection(P)
        sides.append((*kerb[0], *kd))
        out.append((top, "curbtop", k))
        out.append((walk.difference(top), "sidewalk", k))
        rest = rest.difference(walk)
    out.append((rest, "road", -1))
    return [(q, c, k) for p, c, k in out for q in shapely.get_parts(p) if q.geom_type == "Polygon" and q.area > 0.01], sides


def one_side(line, dist, left):
    """The band along one side of a polyline."""
    return line.buffer(dist if left else -dist, single_sided=True, join_style="mitre")


def windows():
    """Zones that belong together, as (bounds, names)."""
    out = []
    for n in ZONES:
        b = zone_poly(n).buffer(REACH + 30).bounds
        for w in out:
            if box(*w[0]).intersects(box(*b)):
                w[0] = (min(b[0], w[0][0]), min(b[1], w[0][1]), max(b[2], w[0][2]), max(b[3], w[0][3]))
                w[1].append(n)
                break
        else:
            out.append([b, [n]])
    return out

"""Road graph: edges between junctions, the cross-section of each (lanes, parking, bikes), and the approaches.

OSM gives the network (it knows dual carriageways, lanes and turn lanes), the city's curbs give the width, the city's
signs and meters say where one may park. `build()` returns a Graph that the other streets_* modules use.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely

from common import CORE
from streets_data import (ROAD_SRC, Line, cached, heading, layer, log, masks, norm_name, osm, right_of, tree_of, unit, xz)

MAJOR = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4, "unclassified": 5, "residential": 6,
         "busway": 3, "living_street": 7, "service": 8}


@dataclass
class Lane:
    dir: int          # 1 along the edge's points, -1 against them
    offset: float     # metres to the right of the line
    width: float
    kind: str         # drive, bus, bike, parking, both (centre turn lane)
    turn: str = ""    # left, through, right, "left;through", ...


@dataclass
class Edge:
    id: int
    a: int
    b: int
    way: int
    name: str
    cls: str
    t: dict
    p: np.ndarray
    line: Line = None
    oneway: bool = False
    speed: int = 25
    shift: float = 0.0     # centre of the asphalt, metres right of the line
    width: float = 8.0     # curb to curb
    lanes: list = field(default_factory=list)
    trim: list = field(default_factory=lambda: [0.0, 0.0])   # stop-line position from each end
    level: int = 0         # 0 ground, 1 bridge, -1 tunnel
    parking: dict = field(default_factory=dict)              # side -> {'type': 'parallel|perp|diag', 'depth': m}
    bike: dict = field(default_factory=dict)                 # side -> 'lane' | 'track' (behind the parked cars)
    marked: bool = False   # has painted lane lines
    cnn: str = ""

    @property
    def rank(self):
        return MAJOR.get(self.cls.replace("_link", ""), 6)

    def at(self, s, off=0.0):
        """Points at arc length s, `off` metres to the right."""
        s = np.asarray(s, float)
        return self.line.at(s) + right_of(self.line.tan(s)) * np.asarray(off)[..., None]


@dataclass
class Approach:
    id: int
    edge: Edge
    end: int               # 0: arrives at edge.a, 1: at edge.b
    cluster: int
    stop: float            # arc length of the stop line on the edge
    heading: float         # direction of travel at the stop line
    inbound: bool          # traffic may arrive here
    outbound: bool
    lanes: list
    cross: object = None   # crosswalk dict in front of the stop line, if any
    control: str = "none"

    def pos(self, back=0.0, off=0.0):
        """Point `back` metres before the stop line and `off` metres right of the edge line, in travel terms."""
        e = self.edge
        s = self.stop - back if self.end == 1 else self.stop + back
        return e.at(np.clip(s, 0, e.line.len), off if self.end == 1 else -off)

    @property
    def dir(self):
        return np.array([np.sin(self.heading), np.cos(self.heading)])

    @property
    def right(self):
        return right_of(self.dir)

    @property
    def half(self):
        """(left, right) distance from the edge line to the curbs, in travel terms."""
        e = self.edge
        r, l = e.width / 2 + e.shift, e.width / 2 - e.shift
        return (l, r) if self.end == 1 else (r, l)


@dataclass
class Graph:
    node: dict             # id -> (x, z)
    edges: list
    inc: dict              # node id -> [(edge, end)]
    cluster: dict          # node id -> cluster id
    clusters: dict         # cluster id -> {'nodes', 'x', 'z', 'r'}
    approaches: list
    crosswalks: list


def _int(v, d=None):
    m = re.match(r"\s*(\d+)", str(v or ""))
    return int(m.group(1)) if m else d


def _split() -> tuple[dict, list]:
    ways = [w for w in osm()["drive"] if w["t"].get("area") != "yes" and w["t"].get("access") not in ("private",)
            or w["t"].get("highway") != "service"]
    use = defaultdict(int)
    for w in ways:
        for k, n in enumerate(w["n"]):
            use[n] += 2 if k in (0, len(w["n"]) - 1) else 1
    node, edges = {}, []
    for w in ways:
        cut = [0] + [k for k in range(1, len(w["n"]) - 1) if use[w["n"][k]] > 1] + [len(w["n"]) - 1]
        for a, b in zip(cut, cut[1:]):
            p = w["p"][a:b + 1]
            na, nb = w["n"][a], w["n"][b]
            ln = Line(p)
            if ln.len < 0.5:
                continue
            node[na], node[nb] = tuple(p[0]), tuple(p[-1])
            t = w["t"]
            lv = -1 if t.get("tunnel") in ("yes", "building_passage") else 1 if t.get("bridge") not in (None, "no") else 0
            ow = t.get("oneway") in ("yes", "1", "-1", "true") or t["highway"] in ("motorway", "motorway_link") or t.get("junction") == "roundabout"
            if t.get("oneway") == "-1":
                p, na, nb = p[::-1], nb, na
                ln = Line(p)
            edges.append(Edge(len(edges), na, nb, w["id"], t.get("name", ""), t["highway"], t, p, ln, ow, _int(t.get("maxspeed"), 25), level=lv))
    # join pieces of one way that were only split because another way ends there with the same tags
    return node, edges


def _merge_plain(node, edges):
    """Join two edges that meet at a node nobody else uses, when they say the same thing."""
    same = ("name", "highway", "lanes", "lanes:forward", "lanes:backward", "turn:lanes", "turn:lanes:forward", "turn:lanes:backward", "oneway",
            "bridge", "tunnel", "bus:lanes", "lanes:bus", "cycleway:right", "cycleway:left", "cycleway:both", "cycleway")
    inc = defaultdict(list)
    for e in edges:
        inc[e.a].append(e)
        inc[e.b].append(e)
    alive = {e.id: e for e in edges}
    for n in list(inc):
        es = inc[n]                  # as it is now: earlier joins replace edges in these lists
        if len(es) != 2 or es[0] is es[1]:
            continue
        e, f = es
        if any(e.t.get(k) != f.t.get(k) for k in same):
            continue
        if e.b == n and f.a == n:
            p, a, b = np.vstack([e.p, f.p[1:]]), e.a, f.b
        elif f.b == n and e.a == n:
            p, a, b = np.vstack([f.p, e.p[1:]]), f.a, e.b
        else:
            continue
        if a == b:
            continue
        e.p, e.a, e.b, e.line = p, a, b, Line(p)
        del alive[f.id]
        inc[n] = []
        for k in (a, b):
            inc[k] = [e if x is f else x for x in inc[k]]
    out = list(alive.values())
    for i, e in enumerate(out):
        e.id = i
    return out


def _lane_count(e: Edge):
    return _int(e.t.get("lanes"), 1 if e.oneway and e.rank >= 5 else 2)


def _neighbours(edges):
    """For each edge: samples of the parallel carriageways next to it, as (s, signed offset right, their lanes)."""
    es = [e for e in edges if e.level == 0 and e.cls != "service"]
    pts, tan, own = [], [], []
    for i, e in enumerate(es):
        s = np.arange(1.0, max(e.line.len - 1.0, 1.1), 3.0)
        pts.append(e.line.at(s))
        tan.append(e.line.tan(s, 4))
        own.append(np.full(len(s), i))
    pts, tan, own = np.concatenate(pts), np.concatenate(tan), np.concatenate(own)
    pairs = tree_of(pts).query_pairs(24, output_type="ndarray")
    a, b = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    # the two halves of a divided street also belong together where they run apart or close up at an angle
    half = np.array([hash(e.t.get("name")) if e.oneway and e.t.get("name") else -1 - i for i, e in enumerate(es)])
    cos = (tan[a] * tan[b]).sum(1)
    twin = (half[own[a]] == half[own[b]]) & (cos < -0.75)
    ok = (own[a] != own[b]) & ((np.abs(cos) > 0.97) | twin)
    a, b, twin = a[ok], b[ok], twin[ok]
    d = pts[b] - pts[a]
    along, off = (d * tan[a]).sum(1), (d * right_of(tan[a])).sum(1)
    ok = (np.abs(along) < 2.2) & ((np.abs(off) > 2.5) | twin)
    out = {e.id: [] for e in es}
    for i, j, o in zip(own[a[ok]], a[ok], np.c_[off[ok], own[b[ok]]]):
        out[es[i].id].append((float(es[i].line.project(pts[j])[0][0]), float(o[0]), _lane_count(es[int(o[1])])))
    return out


def _measure(e: Edge, m, near=()):
    """Curb distances along the edge: arrays s, left, right (NaN off the road). Where two carriageways share the
    asphalt, the border between them stands in for the curb."""
    L = e.line.len
    s = np.arange(1.0, max(L - 1.0, 1.1), 2.0)
    q, t = e.line.at(s), e.line.tan(s)
    r = right_of(t)
    wr = m.ray(q[:, 0], q[:, 1], r[:, 0], r[:, 1])
    wl = m.ray(q[:, 0], q[:, 1], -r[:, 0], -r[:, 1])
    bad = m.curb(q[:, 0], q[:, 1]) <= 0
    e.shared = [False, False]
    n = _lane_count(e)
    for sn, off, k in near:
        i = np.abs(s - sn) < 2.2
        if abs(off) <= 2.5:                 # the halves have met: no width of its own here
            bad |= i
            continue
        w = wr if off > 0 else wl
        lim = abs(off) * n / (n + k)
        hit = i & (w > abs(off) - 1.0)
        if hit.any():
            e.shared[1 if off > 0 else 0] = True
            w[hit] = np.minimum(w[hit], lim)
    wr[bad] = wl[bad] = np.nan
    return s, wl, wr


def _width(e: Edge, m, near=()):
    s, wl, wr = _measure(e, m, near)
    e._prof = (s, wl, wr)
    ok = np.isfinite(wl) & (wl + wr < 40)
    if ok.sum() == 0:
        n = _int(e.t.get("lanes"), 1 if e.oneway else 2)
        e.width, e.shift = max(3.2 * n + (0.6 if e.level else 0), 4.0), 0.0
        e.onroad = False
        return
    e.onroad = True
    w = (wl + wr)[ok]
    # the narrow half of the samples is the block; the wide half can be junction mouths
    lim = np.percentile(w, 40) * 1.12
    use = ok & (wl + wr <= lim)
    e.width = float(np.median((wl + wr)[use]))
    e.shift = float(np.median(((wr - wl) / 2)[use]))
    n = _lane_count(e)
    if e.line.len < 45 and abs(e.shift) > 3.5 and e.width > 3.4 * n + 6:     # a stub inside a big junction: the rays ran across it
        e.width, e.shift = 3.4 * n + 1.0, 0.0


# ------------------------------------------------------------------ what the city says about each side of a street

def _evidence(edges):
    """(edge id, side) -> counts of signs and meters that say 'park' or 'no parking'. Side 1 is right of the line."""
    cand = [e for e in edges if e.level == 0 and e.cls != "service"]
    pts, own = [], []
    for e in cand:
        s = np.arange(2, max(e.line.len - 1, 2.1), 4.0)
        pts.append(e.line.at(s))
        own += [e] * len(s)
    tree = tree_of(np.concatenate(pts))
    ev = defaultdict(lambda: defaultdict(float))

    def put(rows, what, maxd=22):
        if not rows:
            return
        q = xz(rows)
        d, k = tree.query(q, k=6)
        for i, r in enumerate(rows):
            want = norm_name(r.get("streetname") or r.get("street_name"))
            best = None
            for dd, kk in zip(d[i], k[i]):
                if dd < maxd and (not want or norm_name(own[kk].name) == want):
                    best = own[kk]
                    break
            if best is None:
                continue
            s, off, _ = best.line.project(q[i])
            ev[(best.id, 1 if off[0] > best.shift else -1)][what] += 1

    live = {"IS", "PI", "In Service", "Pending Installation"}
    signs = [r for r in layer("street_signs") if r["g"] is not None and r.get("status_code") in live and r.get("legend")]
    # the inventory's `streetname` is often the cross street, so signs are matched by position only
    def noname(rows):
        return [{"g": r["g"]} for r in rows]
    put(noname([r for r in signs if re.search(r"NPRK ANY TIME(?! VEH)|TANSAT|TANP ANY TIME", r["legend"])]), "no", 14)
    put(noname([r for r in signs if "STCL" in r["legend"] or re.search(r"HR PRK|PARK PARALLEL|PARK ONLY/MIN", r["legend"])]), "park", 14)
    put(noname([r for r in signs if "PARK AT 90" in r["legend"]]), "perp", 14)
    put(noname([r for r in signs if "PARK AT 45" in r["legend"] or "DIAGONAL" in r["legend"]]), "diag", 14)
    put(noname([r for r in layer("meters") if r["on_offstreet_type"] == "ON" and r["active_meter_flag"] in ("M", "P", "T")]), "meter", 14)
    return ev


def _bike_side(e: Edge, side: str) -> str:
    t = e.t
    v = t.get(f"cycleway:{side}") or t.get("cycleway:both")
    if v is None and "cycleway" in t:
        v = t["cycleway"]
        if e.oneway and side == "left":
            v = None
    if v in ("track", "separate", "sidepath"):
        return "track"
    if v in ("lane", "opposite_lane"):
        return "lane"
    return ""


def _turns(e, key, n):
    v = e.t.get(key)
    if not v:
        return [""] * n
    p = [x.strip().replace("none", "") for x in v.split("|")]
    return p if len(p) == n else [""] * n


def _section(e: Edge, ev):
    """Fill lanes, parking and bikes from the tags, the curb-to-curb width and the parking evidence."""
    t, W = e.t, e.width
    n = _int(t.get("lanes"))
    both = _int(t.get("lanes:both_ways"), 0)
    if e.oneway:
        nf, nb = n or (1 if e.cls in ("residential", "service", "living_street", "busway") or e.cls.endswith("_link") else 2), 0
    else:
        nf, nb = _int(t.get("lanes:forward")), _int(t.get("lanes:backward"))
        n = n or 2
        if nf is None and nb is None:
            nf = nb = (n - both) // 2
            if (n - both) % 2:
                both = both or 1 if n >= 3 else 0
        elif nf is None:
            nf = max(n - both - nb, 1)
        elif nb is None:
            nb = max(n - both - nf, 1)
        nf, nb = max(nf, 1), max(nb, 1)
    single = not e.oneway and (_int(t.get("lanes")) == 1 or W < 5.0)      # two-way traffic that shares one lane
    ntot = nf + nb + both if not single else 1

    bikes = {}
    for side, k in (("right", 1), ("left", -1)):
        b = _bike_side(e, side)
        if b and e.onroad:
            bikes[k] = b
    parks = {}
    for k in (1, -1):
        v = ev.get((e.id, k), {})
        yes, no = v.get("park", 0) + 2 * v.get("meter", 0), v.get("no", 0)
        tag = t.get(f"parking:{'right' if k == 1 else 'left'}") or t.get("parking:both")
        if e.shared[1 if k == 1 else 0]:
            continue
        if v.get("perp", 0) >= 1 and v["perp"] >= 0.4 * v.get("park", 0):
            parks[k] = ("perp", 5.0, 3 + yes)
        elif v.get("diag", 0) >= 1 or t.get(f"parking:{'right' if k == 1 else 'left'}:orientation") == "diagonal":
            parks[k] = ("diag", 4.8, 3 + yes)
        elif tag in ("no", "separate") and yes == 0:
            continue
        elif yes > 0 or tag in ("lane", "yes", "parallel"):
            parks[k] = ("parallel", 2.25, 1 + yes)
        elif no == 0 and e.cls not in ("service", "busway", "motorway", "motorway_link", "trunk_link", "primary_link"):
            parks[k] = ("parallel", 2.25, 0.5)
        elif no > 0 and e.rank >= 5:
            parks[k] = ("parallel", 2.25, 0.2)
    if e.cls in ("service", "busway", "motorway", "motorway_link") or not e.onroad or e.level:
        parks = {}

    def bw(b, k):
        return 0.0 if not b else (1.6 if b == "lane" else (2.4 if k in parks else 1.9))
    min_l = 2.75 if ntot > 1 else 3.0
    while parks:                       # drop the least certain parking until the lanes fit
        free = W - sum(p[1] for p in parks.values()) - sum(bw(b, k) for k, b in bikes.items())
        if free >= ntot * min_l - 0.15:
            break
        k = min(parks, key=lambda k: (parks[k][2], k))
        if parks[k][0] != "parallel":
            parks[k] = ("parallel", 2.25, parks[k][2])
        else:
            del parks[k]
    free = W - sum(p[1] for p in parks.values()) - sum(bw(b, k) for k, b in bikes.items())
    while ntot > 1 and free / ntot < 2.45 and nf + nb + both > 1:     # a tag that cannot be true in this width
        if both:
            both -= 1
        elif nf >= nb and nf > 1:
            nf -= 1
        elif nb > 1:
            nb -= 1
        else:
            break
        ntot = nf + nb + both
    lw = free / ntot
    if single:
        lw = min(free, 5.5)
    extra = 0.0
    if lw > 3.7 and not single:        # spare width goes to the parking lanes, then to the gutters
        extra = (lw - 3.6) * ntot
        lw = 3.6
        if parks:
            add = min(extra / len(parks), 0.45)
            parks = {k: (p[0], p[1] + add, p[2]) for k, p in parks.items()}
            extra -= add * len(parks)
    e.parking = {k: {"type": p[0], "depth": p[1]} for k, p in parks.items()}
    e.bike = bikes

    # lay it out from the left curb to the right curb
    lanes = []
    x = e.shift - W / 2 + extra / 2
    def side_strip(k, inner_first):
        nonlocal x
        d = 1 if (k == 1 or e.oneway) else -1
        items = []
        if k in parks and bikes.get(k) == "track":
            items = [("parking", parks[k][1]), ("bike", bw("track", k))]
        else:
            if bikes.get(k):
                items.append(("bike", bw(bikes[k], k)))
            if k in parks:
                items.append(("parking", parks[k][1]))
        for kind, w in (items if inner_first else items[::-1]):
            lanes.append(Lane(d, x + w / 2, w, kind))
            x += w
    side_strip(-1, False)
    drv = []
    if single:
        drv = [(1, ""), ]
    else:
        tb = _turns(e, "turn:lanes:backward", nb)
        tf = _turns(e, "turn:lanes" if e.oneway else "turn:lanes:forward", nf)
        drv = [(-1, v) for v in tb[::-1]] + [(0, "left")] * both + [(1, v) for v in tf]
    bus = _bus_lanes(e, nf, nb)
    kf = kb = 0
    for d, turn in drv:
        kind = "drive" if d else "both"
        if d == 1:
            if ("f", kf) in bus:
                kind = "bus"
            kf += 1
        elif d == -1:
            if ("b", nb - 1 - kb) in bus:
                kind = "bus"
            kb += 1
        lanes.append(Lane(d, x + lw / 2, lw, kind, turn))
        x += lw
    side_strip(1, True)
    e.lanes = lanes
    e.single = single
    e.nf, e.nb, e.both = nf, nb, both


def _bus_lanes(e: Edge, nf, nb):
    """Set of ('f'|'b', index from the left of that direction) that are transit lanes."""
    t, out = e.t, set()
    if e.cls == "busway":
        return {("f", i) for i in range(nf)} | {("b", i) for i in range(nb)}
    for key, d, n in (("bus:lanes", "f", nf), ("bus:lanes:forward", "f", nf), ("bus:lanes:backward", "b", nb),
                      ("psv:lanes", "f", nf), ("vehicle:lanes", "f", nf), ("access:lanes", "f", nf)):
        v = t.get(key)
        if v:
            p = v.split("|")
            if len(p) == n:
                for i, x in enumerate(p):
                    if (key.startswith(("bus", "psv")) and x == "designated") or (not key.startswith(("bus", "psv")) and x in ("no", "private")):
                        out.add((d, i))
    if not out:
        if _int(t.get("lanes:bus"), 0) or _int(t.get("lanes:psv"), 0):
            out.add(("f", nf - 1))
        if _int(t.get("lanes:bus:forward"), 0):
            out.add(("f", nf - 1))
        if _int(t.get("lanes:bus:backward"), 0):
            out.add(("b", nb - 1))
    return out


# ------------------------------------------------------------------ clusters, crosswalks, approaches

def _clusters(node, edges, inc, m):
    par = {n: n for n in node}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    deg = {n: sum(1 for e, _ in es if e.cls != "service") for n, es in inc.items()}
    for e in edges:
        if e.level or e.a == e.b or e.line.len > 42 or e.cls == "service":
            continue
        if deg[e.a] < 3 or deg[e.b] < 3:
            continue
        q, t = e.line.at(e.line.len / 2), e.line.tan(e.line.len / 2)
        r = right_of(t)
        a = m.ray(q[:1], q[1:], r[:1], r[1:])[0]
        b = m.ray(q[:1], q[1:], -r[:1], -r[1:])[0]
        names = [{norm_name(f.name) for f, _ in inc[n] if f is not e and f.name} for n in (e.a, e.b)]
        dual = bool(names[0] & names[1] - {norm_name(e.name)})
        if (dual and (min(a, b) > 6 or e.line.len < 14)) or min(a, b) > 14 or e.line.len < 9:
            par[find(e.a)] = find(e.b)
            e.internal = True
    return {n: find(n) for n in node}


def _crosswalks(edges, m):
    """OSM crossing ways that cross a street on the ground: centre line, style, and the edges they cross."""
    lines = [(e, shapely.LineString(e.p)) for e in edges if e.level == 0 and e.cls != "service"]
    st = shapely.STRtree([g for _, g in lines])
    nodes = {n["id"]: n for n in osm()["node"]}
    ways = osm()["cross"]
    out = []
    for w in ways:
        t = w["t"]
        g = shapely.LineString(w["p"])
        if g.length < 3 or t.get("bridge") == "yes" or t.get("tunnel") == "yes":
            continue
        hits = []
        for k in st.query(g, predicate="intersects"):
            e, le = lines[k]
            x = g.intersection(le)
            for q in shapely.get_parts(x):
                c = q.centroid
                s, _, _ = e.line.project([c.x, c.y])
                hits.append((e, float(s[0]), (c.x, c.y)))
        if not hits:
            continue
        mk = t.get("crossing:markings")
        ct = t.get("crossing")
        col = t.get("crossing:markings:colour") or t.get("crossing:markings:color") or ""
        for n in w["n"]:
            nt = nodes.get(n, {}).get("t", {})
            if nt.get("highway") == "crossing":
                mk = mk or nt.get("crossing:markings")
                ct = ct or nt.get("crossing")
                col = col or nt.get("crossing:markings:colour", "")
        out.append({"id": w["id"], "p": w["p"], "mark": mk, "type": ct, "colour": col, "hits": hits, "t": t})
    return out


def _approaches(g: Graph, m):
    by_edge = defaultdict(list)
    for c in g.crosswalks:
        for e, s, q in c["hits"]:
            by_edge[e.id].append((s, c))
    out = []
    for e in g.edges:
        L = e.line.len
        for end in (0, 1):
            n = e.b if end else e.a
            cl = g.cluster[n]
            others = [f for f, _ in g.inc[n] if f is not e]
            if not others:
                continue
            internal = g.cluster[e.a] == g.cluster[e.b] and getattr(e, "internal", False)
            if internal:
                continue
            streets = len([1 for f, _ in g.inc[n] if f.cls != "service"])
            real = streets >= 3 or len(g.clusters[cl]["nodes"]) > 1 or e.cls == "service" and bool(e.name) and streets >= 2
            if not real:
                continue
            xs = sorted((((s if end == 0 else L - s), c) for s, c in by_edge[e.id]), key=lambda v: v[0])
            xs = [(d, c) for d, c in xs if d < min(38, L * 0.75 + 4)]
            cross = None
            # where the curb returns of this end finish
            s, wl, wr = e._prof
            d = s if end == 0 else L - s
            o = np.argsort(d)
            wide = (wl + wr)[o]
            d = d[o]
            mouth = 0.0
            for dd, ww in zip(d, wide):
                if dd > min(35, L * 0.6):
                    break
                if not (ww < e.width * 1.12 + 0.8):
                    mouth = dd + 1
                elif dd > mouth + 4:
                    break
            if xs:
                dc, cross = xs[0]
                # a crossing far beyond the mouth belongs to the middle of the block
                if dc > mouth + 14 and dc > 22:
                    cross = None
            if cross is not None:
                hw = cross_width(cross, e) / 2
                stop = dc + hw + 1.2
            else:
                stop = max(mouth + 0.6, 3.0)
            stop = min(stop, L * 0.8)
            sl = stop if end == 0 else L - stop
            t = e.line.tan(sl, 2.5)
            if end == 0:
                t = -t
            want = 1 if end == 1 else -1
            lanes = [ln for ln in e.lanes if ln.kind in ("drive", "bus") and (ln.dir == want or getattr(e, "single", False) and not e.oneway)]
            inb = bool(lanes)
            outb = any(ln.dir == -want for ln in e.lanes if ln.kind in ("drive", "bus")) or (getattr(e, "single", False) and not e.oneway)
            ap = Approach(len(out), e, end, cl, float(sl), float(heading(t[0], t[1])), inb, outb, lanes, cross)
            ap.cross_d = dc if cross is not None else None
            ap.mouth = mouth
            e.trim[end] = float(stop)
            out.append(ap)
    return out


def cross_width(c, e) -> float:
    """Length of the bars of a crosswalk (its size along the traffic)."""
    return 4.6 if e.rank <= 3 else 4.0 if e.rank == 4 else 3.4


def build() -> Graph:
    def make():
        m = masks()
        node, edges = _split()
        edges = _merge_plain(node, edges)
        log("edges", len(edges))
        near = _neighbours(edges)
        for e in edges:
            _width(e, m, near.get(e.id, ()))
        ev = _evidence(edges)
        log("parking evidence on", len(ev), "sides")
        for e in edges:
            _section(e, ev)
        _match_cnn(edges)
        for e in edges:
            c = int(e.city.get("classcode") or 5) if e.city else 5
            two = e.nf + e.nb + e.both > 2 or (e.oneway and e.nf > 1)
            e.marked = e.onroad and e.t.get("lane_markings") != "no" and (e.rank <= 4 or two or (c <= 4 and e.rank < 6))
        inc = defaultdict(list)
        for e in edges:
            inc[e.a].append((e, 0))
            inc[e.b].append((e, 1))
        cl = _clusters(node, edges, inc, m)
        groups = defaultdict(list)
        for n, c in cl.items():
            if n in inc:
                groups[c].append(n)
        clusters = {}
        for c, ns in groups.items():
            q = np.array([node[n] for n in ns])
            clusters[c] = {"nodes": ns, "x": float(q[:, 0].mean()), "z": float(q[:, 1].mean()),
                           "r": float(np.hypot(*(q - q.mean(0)).T).max())}
        g = Graph(node, edges, inc, cl, clusters, [], [])
        g.crosswalks = _crosswalks(edges, m)
        g.approaches = _approaches(g, m)
        log("clusters", len(clusters), "crosswalks", len(g.crosswalks), "approaches", len(g.approaches))
        return g
    import sys
    sys.setrecursionlimit(100000)
    from pathlib import Path
    return cached("graph", make, [Path(__file__), *ROAD_SRC])


def _match_cnn(edges):
    """City centreline (cnn, class, speed) nearest to the middle of each edge with a similar direction."""
    rows = [r for r in layer("centerlines") if r["g"] is not None and r["layer"] in ("STREETS", "FREEWAYS", "PRIVATE", "UPROW")]
    pts, own, ang = [], [], []
    for r in rows:
        ln = Line(shapely.get_coordinates(r["g"]))
        if ln.len < 1:
            continue
        s = np.arange(min(3, ln.len / 2), ln.len, 5.0)
        pts.append(ln.at(s))
        ang.append(ln.tan(s))
        own += [r] * len(s)
    pts, ang = np.concatenate(pts), np.concatenate(ang)
    tree = tree_of(pts)
    speeds = {r["cnn"]: _int(r["speedlimit"], 0) for r in layer("speed_limits") if r.get("cnn")}
    hit = 0
    for e in edges:
        L = e.line.len
        votes = defaultdict(float)
        for s in np.linspace(L * 0.2, L * 0.8, 5):
            q, t = e.line.at(s), e.line.tan(s)
            d, k = tree.query(q, k=8, distance_upper_bound=25)
            for dd, kk in zip(d, k):
                if np.isfinite(dd) and abs(ang[kk] @ t) > 0.9:
                    r = own[kk]
                    nm = norm_name(r["streetname"]) == norm_name(e.name)
                    votes[r["cnn"]] += (3 if nm else 0.3) / (3 + dd)
                    e.__dict__.setdefault("_c", {})[r["cnn"]] = r
        e.city = {}
        if votes:
            c = max(votes, key=votes.get)
            e.cnn, e.city = c, {k: v for k, v in e._c[c].items() if k != "g"}
            e._c = None
            sp = speeds.get(c, 0)
            if sp in (15, 20, 25, 30, 35) and "maxspeed" not in e.t:
                e.speed = sp
            hit += 1
    log(f"edges with a city centreline: {hit}/{len(edges)}")


if __name__ == "__main__":
    import collections

    import streets_graph      # so that the cache pickles the module's classes, not __main__'s
    g = streets_graph.build()
    ins = [e for e in g.edges if CORE[0] < e.p[0][0] < CORE[2] and CORE[1] < e.p[0][1] < CORE[3]]
    log(len(ins), "edges in the core;", sum(not e.onroad for e in ins), "off the road polygon")
    log("width", np.percentile([e.width for e in ins if e.onroad], [2, 10, 50, 90, 98]).round(1), "shift", np.percentile([e.shift for e in ins], [2, 10, 50, 90, 98]).round(1))
    log("lane width", np.percentile([ln.width for e in ins for ln in e.lanes if ln.kind == "drive"], [1, 5, 25, 50, 75, 95, 99]).round(2))
    log(collections.Counter((e.cls, e.marked) for e in ins))

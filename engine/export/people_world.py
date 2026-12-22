"""What the people of the block stand on and must keep out of, from round7: the ground's own triangles, the houses' outlines at the height of a
walker, props (poles, trees, parked cars), items (café furniture and the like) and the walk net. Used by people.py."""
import json, math, struct, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Outline

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "blender/items"))
import sfm  # noqa: E402
import itemlib  # noqa: E402

ROUND = Path.home() / "scratch-ref/sf-drive/round7"
AREA = (680.0, 980.0, 1990.0, 2280.0)                     # x0 x1 z0 z1: the block and 20 m around it
TILES = [(i, j) for i in (2, 3) for j in (7, 8)]

# radius of what stands on the pavement, metres (props/<tile>.json); trees by their trunk and guard
POLE = {"signal_pole": .18, "signal_post": .12, "signal_cabinet": .45, "signal_mast": .25, "sign_post": .06, "street_blade": 0, "sign": 0, "lamp_cobra": .16,
        "lamp_acorn": .18, "lamp_dragon": .2, "hydrant": .22, "hydrant_awss": .25, "meter": .1, "paystation": .3, "bus_stop_pole": .08, "mailbox": .32, "bin": .32,
        "bike_rack": .45, "news_rack": .4}


PARTS = Path.home() / "scratch-ref/sf-drive/engine/parts"
ORIGIN = np.array([830.0, 0.0, 2135.0])
# meshes of the parts that nobody stands in anyway, or that are not on the pavement
SKIP_PARTS = ("road_", "marking", "manhole")

# round7's parked cars that the props part leaves out: the player's coupe stands in that stall (people_coupe.py)
GONE = [(863.57, 2194.25)]


def inside(x, z):
    return (AREA[0] <= x) & (x <= AREA[1]) & (AREA[2] <= z) & (z <= AREA[3])


class Ground:
    """height of the walkable ground (round7 data/ground tiles, without walls), the highest surface under a point"""

    def __init__(self):
        T = []
        for i, j in TILES:
            for m in sfm.read(ROUND / f"data/ground/{i}_{j}.sfm"):
                if m["name"] == "retaining" or m.get("material") == "structure":
                    continue
                p = np.asarray(m["position"], float).reshape(-1, 3) + [i * 256, 0, j * 256]
                f = np.asarray(m["index"]).reshape(-1, 3)
                t = p[f]
                c = t.mean(1)
                T.append(t[inside(c[:, 0], c[:, 2])])
        T = np.concatenate(T)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        T = T[np.abs(n[:, 1]) > .2 * np.linalg.norm(n, axis=1)]
        self.T = T
        lo, hi = np.floor(T[:, :, [0, 2]].min(1)).astype(int), np.floor(T[:, :, [0, 2]].max(1)).astype(int)
        self.cells = defaultdict(list)
        for k, (a, b, c, d) in enumerate(np.c_[lo, hi].tolist()):
            for u in range(a, c + 1):
                for v in range(b, d + 1):
                    self.cells[u, v].append(k)
        self.cells = {k: np.array(v) for k, v in self.cells.items()}

    def at(self, x, z):
        """heights for arrays of points; nan where there is none"""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        out = np.full(len(x), np.nan)
        keys = np.floor(np.c_[x, z]).astype(int)
        for key in {tuple(k) for k in keys.tolist()}:
            sel = np.flatnonzero((keys[:, 0] == key[0]) & (keys[:, 1] == key[1]))
            c = self.cells.get(key)
            if c is None:
                continue
            t = self.T[c]
            a, b, cc = t[:, 0], t[:, 1], t[:, 2]
            v0, v1 = (b - a)[:, [0, 2]], (cc - a)[:, [0, 2]]
            d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
            for s in sel:
                p = np.array([x[s], z[s]]) - a[:, [0, 2]]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = (p[:, 0] * v1[:, 1] - p[:, 1] * v1[:, 0]) / d
                    w = (v0[:, 0] * p[:, 1] - v0[:, 1] * p[:, 0]) / d
                ok = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
                if ok.any():
                    y = a[ok, 1] + u[ok] * (b[ok, 1] - a[ok, 1]) + w[ok] * (cc[ok, 1] - a[ok, 1])
                    out[s] = y.max()
        return out


def item_meshes(kind, variant):
    f = ROUND / f"assets/items/lib/{kind}.v{variant}.l0.sfm"
    ms = itemlib.read(f)
    p = np.concatenate([m["position"] for m in ms]).astype(float)
    o, idx = 0, []
    for m in ms:
        idx.append(np.asarray(m["index"]).reshape(-1, 3) + o)
        o += len(m["position"])
    return p, np.concatenate(idx)


def drop(p, f, x, z):
    """heights where a vertical line at (x, z) meets the triangles, highest first"""
    t = p[f]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    v0, v1, q = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]], np.array([x, z]) - a[:, [0, 2]]
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (q[:, 0] * v1[:, 1] - q[:, 1] * v1[:, 0]) / d
        w = (v0[:, 0] * q[:, 1] - v0[:, 1] * q[:, 0]) / d
    ok = (u >= 0) & (w >= 0) & (u + w <= 1) & (np.abs(d) > 1e-12)
    return np.sort(a[ok, 1] + u[ok] * (b[ok, 1] - a[ok, 1]) + w[ok] * (c[ok, 1] - a[ok, 1]))[::-1]


def seat_height(kind, variant, hi=.7):
    """the seat of a chair (the top of a table with hi=1): the highest surface below `hi` over the middle, looked for at a few points round it"""
    p, f = item_meshes(kind, variant)
    best = []
    for dx, dz in ((0, 0), (.06, 0), (-.06, 0), (0, .06), (0, -.06), (.04, .04), (-.04, -.04)):
        h = drop(p, f, dx, dz)
        h = h[(h > .25) & (h < hi)]
        if len(h):
            best.append(h[0])
    return float(np.median(best)) if best else .45


class Things:
    """everything a person must not stand in: outlines (x, z polygons) with the height range they fill"""

    def __init__(self, ground):
        self.shapes = []                                       # (Outline, y0, y1, what)
        self.ground = ground
        for i, j in TILES:
            ox, oz = i * 256, j * 256
            for b in json.load(open(ROUND / f"data/buildings/{i}_{j}.json"))["buildings"]:
                for p in b["parts"]:
                    r = np.array(p["ring"]).reshape(-1, 2) + [ox, oz]
                    if not inside(*r.mean(0)) and not inside(*r.min(0)) and not inside(*r.max(0)):
                        continue
                    low = p["y0"] < float(b["base"]) + 1.9            # down to the pavement; else a bay or a canopy above the heads
                    self.shapes.append((Outline(r), p["y0"] - 5 if low else p["y0"], p["y1"], f"house {b['id']}"))
            pr = json.load(open(ROUND / f"data/props/{i}_{j}.json"))
            for c in pr.get("parked_car", []):
                x, y, z, h = c[0] + ox, c[1], c[2] + oz, c[3]
                if any(math.hypot(x - a, z - b) < .5 for a, b in GONE):
                    continue
                if inside(x, z):
                    self.box(x, z, h, 2.45, 1.0, y - 1, y + 1.6, "parked car")
            for kind, rows in pr.items():
                if kind == "parked_car":
                    continue
                r = .33 if kind.startswith("tree") else POLE.get(kind, .15)
                for c in rows:
                    x, y, z = c[0] + ox, c[1], c[2] + oz
                    if r and inside(x, z):
                        self.disc(x, z, r, y - 1, y + 3, kind)
            it = json.load(open(ROUND / f"data/items/{i}_{j}.json"))
            K = it["kinds"]
            cat = json.load(open(ROUND / "assets/items/catalogue.json"))
            self.items = getattr(self, "items", [])
            for row in it["rows"]:
                kind = K[row[0]]
                x, y, z = row[2] + ox, row[3], row[4] + oz
                if not inside(x, z) or kind not in cat:
                    continue
                s = cat[kind]["size"]
                sc = row[6] if len(row) > 6 else 1
                if s[1] * sc < .12:                            # what lies flat on the ground: litter, lids, markings
                    continue
                self.items.append(dict(kind=kind, variant=row[1], x=x, y=y, z=z, heading=row[5], scale=sc))
                self.box(x, z, row[5], s[2] / 2 * sc, s[0] / 2 * sc, y - .3, y + s[1] * sc, kind, ref=len(self.items) - 1)

        self.from_parts()

    def from_parts(self, parts=("items", "props"), head=2.1):
        """what the engine's own parts set on the street (they may hold more than round7, or move it): for each instance, the outline of what its
        mesh has below `head` metres over its lowest point (so a tree is its trunk, not its crown), from its lowest point up; things that lie flat, and
        things that hang higher than a head (window boxes, awnings), are left out"""
        from scipy.spatial import ConvexHull
        for part in parts:
            folder = PARTS / part
            if not (folder / "part.json").exists():
                continue
            j = json.loads((folder / "part.json").read_text())
            raw = (folder / j["bin"]).read_bytes()
            local = {}
            for n, inst in enumerate(j["instances"]):
                M = np.array(inst["m"], float).reshape(3, 4)
                x, z = M[0, 3] + ORIGIN[0], M[2, 3] + ORIGIN[2]
                if not inside(x, z):
                    continue
                me = j["meshes"][inst["mesh"]]
                if me["name"].startswith(SKIP_PARTS):
                    continue
                if inst["mesh"] not in local:
                    local[inst["mesh"]] = np.frombuffer(raw, "<f4", me["verts"] * 3, me["pos"]).reshape(-1, 3).astype(float)
                v = local[inst["mesh"]] @ M[:, :3].T + M[:, 3] + ORIGIN
                y0 = v[:, 1].min()
                if v[:, 1].max() - y0 < .12 or y0 > self.ground.at(np.array([x]), np.array([z]))[0] + head:
                    continue
                q = v[v[:, 1] < y0 + head][:, [0, 2]]
                if len(q) < 3 or np.ptp(q[:, 0]) < .01 or np.ptp(q[:, 1]) < .01:
                    continue
                try:
                    h = ConvexHull(q)
                except Exception:
                    continue
                self.shapes.append((Outline(q[h.vertices]), y0 - .02, min(v[:, 1].max(), y0 + head), f"{part}: {me['name']} #{n}"))

    def box(self, x, z, h, half_len, half_wid, y0, y1, what, ref=None):
        f, s = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
        q = [np.array([x, z]) + f * a * half_len + s * b * half_wid for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        self.shapes.append((Outline(np.array(q)), y0, y1, what if ref is None else (what, ref)))

    def disc(self, x, z, r, y0, y1, what):
        a = np.arange(12) * np.pi / 6
        self.shapes.append((Outline(np.c_[x + r * np.cos(a), z + r * np.sin(a)]), y0, y1, what))

    def hits(self, pts, skip=()):
        """what the points (n, 3, world) are inside of"""
        out = []
        lo, hi = pts[:, [0, 2]].min(0) - 1, pts[:, [0, 2]].max(0) + 1
        for o, y0, y1, what in self.shapes:
            e = o.get_extents()
            if e.x1 < lo[0] or e.x0 > hi[0] or e.y1 < lo[1] or e.y0 > hi[1] or what in skip:
                continue
            k = (pts[:, 1] > y0) & (pts[:, 1] < y1)
            if k.any() and o.contains_points(pts[k][:, [0, 2]]).any():
                out.append(what)
        return out


def walks():
    """the walk net (data/walks.bin, see src/world/people/net.ts): edges with their points, kind 0 pavement, 1 crossing, 2 unpainted crossing"""
    b = (ROUND / "data/walks.bin").read_bytes()
    n = struct.unpack_from("<I", b)[0]
    h = json.loads(b[4:4 + n])
    E, P, S = h["edges"], h["points"], h["stops"]
    e0 = 4 + n
    p0 = e0 + E * 32 + S * 20
    ed = np.frombuffer(b, np.dtype([("a", "<u4"), ("b", "<u4"), ("first", "<u4"), ("n", "<u2"), ("kind", "u1"), ("shops", "u1"), ("light", "<i2"),
                                    ("desks", "u1"), ("pad", "u1"), ("x", "<f4"), ("z", "<f4"), ("y", "<f4")]), E, e0)
    pt = np.frombuffer(b, np.dtype([("dx", "<i2"), ("dz", "<i2"), ("dy", "<i2"), ("lo", "i1"), ("hi", "i1"), ("tilt", "i1"), ("pad", "u1")]), P, p0)
    out = []
    for e in ed:
        p = pt[e["first"]:e["first"] + e["n"]]
        x, z = e["x"] + p["dx"] / 100, e["z"] + p["dz"] / 100
        if inside(x, z).any():
            out.append(dict(kind=int(e["kind"]), shops=int(e["shops"]), x=x.astype(float), z=z.astype(float), lo=p["lo"] / 10, hi=p["hi"] / 10))
    return out


def shop_windows(things):
    """shop windows (work/shops.json) in the area: middle, the way out of the house, width"""
    out = []
    for rows in json.load(open(ROUND / "work/shops.json")).values():
        for s in rows:
            a, b = np.array(s[2:4]), np.array(s[4:6])
            m = (a + b) / 2
            if not inside(*m):
                continue
            t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            n = np.array([t[1], -t[0]])
            probe = np.array([[m[0] + n[0] * .3, 0, m[1] + n[1] * .3], [m[0] - n[0] * .3, 0, m[1] - n[1] * .3]])
            hit = [any(o.contains_points(probe[k:k + 1][:, [0, 2]]).any() for o, _, _, w in things.shapes if isinstance(w, str) and w.startswith("house")) for k in (0, 1)]
            if hit[0] == hit[1]:
                continue
            out.append(dict(mid=m, out=n if hit[1] else -n, width=float(np.linalg.norm(b - a))))
    return out


class Built:
    """the triangles of other engine parts near the pavement (the houses as the engine draws them, and whatever else is given), cut in slices at
    the heights of a body, so that nobody stands in what is drawn even where it differs from the outlines in data/buildings"""

    def __init__(self, parts=("houses",), root=Path.home() / "scratch-ref/sf-drive/engine/parts", origin=(830.0, 0.0, 2135.0)):
        from shapely import STRtree
        self.tris = []
        for part in parts:
            pj = root / part / "part.json"
            if not pj.exists():
                continue
            j = json.loads(pj.read_text())
            raw = (root / part / j["bin"]).read_bytes()
            for inst in j["instances"]:
                me = j["meshes"][inst["mesh"]]
                M = np.array(inst["m"], float).reshape(3, 4)
                p = np.frombuffer(raw, "<f4", me["verts"] * 3, me["pos"]).reshape(-1, 3).astype(float) @ M[:, :3].T + M[:, 3] + origin
                if not inside(p[:, 0], p[:, 2]).any():
                    continue
                f = np.frombuffer(raw, "<u4", me["tris"] * 3, me["idx"]).reshape(-1, 3)
                t = p[f]
                c = t.mean(1)
                self.tris.append(t[inside(c[:, 0], c[:, 2])])
        self.tris = np.concatenate(self.tris) if self.tris else np.zeros((0, 3, 3))
        lo, hi = self.tris[:, :, [0, 2]].min(1), self.tris[:, :, [0, 2]].max(1)
        from shapely import box
        self.boxes = [box(a, b, c, d) for (a, b), (c, d) in zip(lo, hi)]
        self.tree = STRtree(self.boxes)

    def hits(self, pts, feet, heights=(.15, .45, .8, 1.15, 1.5)):
        """how many triangles pass through the body, slice by slice: pts (n, 3) world, feet the height of the soles"""
        from shapely import MultiPoint, LineString, Point
        n = 0
        for h in heights:
            y = feet + h
            s = pts[np.abs(pts[:, 1] - y) < .12]
            if len(s) < 4:
                continue
            hull = MultiPoint(s[:, [0, 2]]).convex_hull.buffer(-.01)
            if hull.is_empty:
                continue
            for k in self.tree.query(hull):
                t = self.tris[k]
                if t[:, 1].min() > y or t[:, 1].max() < y:
                    continue
                q = []
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    ya, yb = t[a, 1] - y, t[b, 1] - y
                    if ya * yb < 0:
                        u = ya / (ya - yb)
                        q.append(t[a, [0, 2]] + u * (t[b, [0, 2]] - t[a, [0, 2]]))
                    elif ya == 0:
                        q.append(t[a, [0, 2]])
                if len(q) >= 2 and LineString(q[:2]).intersects(hull):
                    n += 1
                elif len(q) == 1 and hull.contains(Point(q[0])):
                    n += 1
        return n

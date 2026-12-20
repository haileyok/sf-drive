"""Lettering and bands of vans and cabs, cut from vinyl: outlines of the letters laid on the skin of the car, so that they stay sharp at any distance.
All companies are made up; the numbers are from the range kept free for films. SCHEMES[name] = paint + pieces for the side, the front door and the tail."""
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

RAW = Path.home() / "scratch-ref/sf-drive/raw"
FONTS = (RAW / "facades/fonts", RAW / "items/fonts")
VINYL = .905  # what the swatch gives back


def lin(h):
    c = np.array([int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


@lru_cache(None)
def font(name):
    from fontTools.ttLib import TTFont
    f = TTFont(str(next(d / f"{name}{e}.ttf" for d in FONTS for e in ("", "-Regular") if (d / f"{name}{e}.ttf").exists())))
    gs, cm = f.getGlyphSet(), f.getBestCmap()
    return f, gs, cm


def glyph(name, ch):
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    f, gs, cm = font(name)
    pen = DecomposingRecordingPen(gs)
    g = gs[cm[ord(ch)]]
    g.draw(pen)
    rings, p = [], []
    for op, a in pen.value:
        if op == "moveTo":
            p = [a[0]]
        elif op == "lineTo":
            p.append(a[0])
        elif op == "qCurveTo":  # a run of control points with the middles between them on the curve
            pts = list(a)
            if pts[-1] is None:  # an outline without a single point on the curve
                pts[-1] = ((pts[0][0] + pts[-2][0]) / 2, (pts[0][1] + pts[-2][1]) / 2)
                p = [pts[-1]]
            for i in range(len(pts) - 1):
                c = pts[i]
                e = pts[i + 1] if i == len(pts) - 2 else ((c[0] + pts[i + 1][0]) / 2, (c[1] + pts[i + 1][1]) / 2)
                s = p[-1]
                p += [((1 - t) ** 2 * s[0] + 2 * t * (1 - t) * c[0] + t * t * e[0], (1 - t) ** 2 * s[1] + 2 * t * (1 - t) * c[1] + t * t * e[1]) for t in (.25, .5, .75, 1)]
        elif op == "curveTo":
            s, (c, d, e) = p[-1], a
            p += [tuple((1 - t) ** 3 * s[k] + 3 * t * (1 - t) ** 2 * c[k] + 3 * t * t * (1 - t) * d[k] + t ** 3 * e[k] for k in (0, 1)) for t in (.2, .4, .6, .8, 1)]
        elif op in ("closePath", "endPath") and len(p) > 2:
            rings.append(p)
            p = []
    out = Polygon()
    for r in sorted((Polygon(r).buffer(0) for r in rings), key=lambda q: -q.area):  # what lies inside another ring is a hole in it
        out = out.symmetric_difference(r) if out.contains(r.representative_point()) else out.union(r)
    return out, g.width


@lru_cache(None)
def cap(name):
    return glyph(name, "H")[0].bounds[3]


def text(name, s, h, track=0., slant=0., stretch=1.):
    """one line, h = height of the capitals; starts at 0 on the base line. Returns shape and width"""
    k, x, out = h / cap(name), 0., []
    f = font(name)[0]
    space = f["hmtx"][font(name)[2][32]][0]
    for ch in s:
        if ch == " ":
            x += space * k * stretch + track * h
            continue
        g, w = glyph(name, ch)
        out.append(affinity.affine_transform(g, [k * stretch, slant * k, 0, k, x, 0]))
        x += w * k * stretch + track * h
    g = unary_union(out).simplify(h * .004)
    return g, x - track * h


def line(name, s, h, u, v, col, at="c", width=None, **kw):
    """(shape, colour) with its base line at v; `at` c, l or r says what u is; no wider than width"""
    g, w = text(name, s, h, **kw)
    if width and w > width:
        g, w, h = affinity.scale(g, width / w, width / w, origin=(0, 0)), width, h * width / w
    return affinity.translate(g, u - {"c": w / 2, "l": 0, "r": w}[at], v), col


def band(u0, v0, u1, v1, col, slant=0):
    return Polygon([(u0, v0), (u1, v0), (u1 + slant, v1), (u0 + slant, v1)]), col


def wave(u0, u1, v, t, a, l, col, ph=0):
    u = np.linspace(u0, u1, 60)
    y = v + a * np.sin(u / l * 2 * np.pi + ph)
    return Polygon(np.concatenate([np.stack([u, y + t / 2], 1), np.stack([u, y - t / 2], 1)[::-1]])), col


def star(u, v, r, col, n=5, q=.45, rot=90):
    a = np.radians(rot + np.arange(2 * n) * 180 / n)
    k = np.where(np.arange(2 * n) % 2, q, 1) * r
    return Polygon(np.stack([u + k * np.cos(a), v + k * np.sin(a)], 1)), col


def drop(u, v, r, col):
    a = np.radians(np.linspace(-215, 35, 24))
    return Polygon([*np.stack([u + r * np.cos(a), v + r * np.sin(a)], 1), (u, v + 2.15 * r)]), col


def flower(u, v, r, col, mid):
    return [(unary_union([Point(u + .62 * r * math.cos(a), v + .62 * r * math.sin(a)).buffer(.42 * r) for a in np.arange(5) * 2 * math.pi / 5 + .3]), col), (Point(u, v).buffer(.30 * r), mid)]


def bolt(u, v, r, col):
    return Polygon([(u + .10 * r, v + r), (u - .55 * r, v - .12 * r), (u - .06 * r, v - .12 * r), (u - .18 * r, v - r), (u + .55 * r, v + .18 * r), (u + .06 * r, v + .18 * r), (u + .34 * r, v + r)]), col


def checks(u0, u1, v, c, col, rows=2):
    n = int((u1 - u0) / c)
    return unary_union([box(u0 + i * c, v + j * c, u0 + (i + 1) * c, v + (j + 1) * c).buffer(-.0004) for i in range(n) for j in range(rows) if (i + j) % 2 == 0]), col


def flat_(L):
    out = []
    for q in L:
        out += flat_(q) if isinstance(q, list) else [q]
    return out


def side_parcel(L):
    return [band(-9, -.62, 9, -.40, "#e8892b"), wave(-9, 9, -.36, .05, .0, 1, "#f2ead6"), line("ArchivoBlack", "BAYLINE", .46, 0, .02, "#f2ead6", width=2.5, slant=.16), line("Oswald", "PARCEL  ·  SAME DAY, BOTH SIDES OF THE BAY", .085, 0, -.17, "#e8892b", width=2.45, track=.10),
            line("Oswald", "BAYLINEPARCEL.EXAMPLE", .085, 1.24, -.555, "#1c2b44", "r")]


def side_flowers(L):
    out = [line("Pacifico", "Hilltop Flowers", .27, 0, .10, "#b3245e", width=2.45), line("Poppins-SemiBold", "weddings · window boxes · wednesday bunches", .068, 0, -.10, "#3c6b45", width=2.3), line("Poppins-SemiBold", "415 555 0118", .11, 0, -.45, "#b3245e")]
    for i, (u, v, r) in enumerate([(-1.25, -.42, .17), (-.95, -.52, .11), (1.22, .58, .15), (1.02, .70, .10), (1.24, -.42, .12), (-1.22, .62, .11)]):
        out.append(flower(u, v, r, ("#e58aa8", "#e8b23c", "#c4527d")[i % 3], ("#f5e6b8", "#8a3b1f", "#f5e6b8")[i % 3]))
    return out


def side_plumbing(L):
    return [band(-9, -.60, 9, -.33, "#1d4f8c"), band(-9, -.30, 9, -.265, "#d2342b"), drop(-1.08, .12, .17, "#2f7fc4"), line("BebasNeue", "FOGHORN", .36, -.80, .22, "#1d4f8c", "l", width=1.95), line("BebasNeue", "PLUMBING & DRAIN", .20, -.80, -.06, "#d2342b", "l", width=1.95),
            line("BebasNeue", "ALL HOURS  415 555 0142", .15, 0, -.545, "#f1f1ee", width=2.4)]


def side_bakery(L):
    return [line("Shrikhand", "Morning Shift", .30, 0, .16, "#7a2f1c", width=2.4), line("Shrikhand", "Bakery", .24, 0, -.18, "#7a2f1c"), wave(-1.25, -.55, -.08, .022, .025, .24, "#c9772f"), wave(.55, 1.25, -.08, .022, .025, .24, "#c9772f"),
            line("Oswald", "BREAD BEFORE SUNRISE  ·  SAN FRANCISCO", .07, 0, -.42, "#7a2f1c", width=2.3, track=.12)]


def side_linen(L):
    return [line("AbrilFatface", "Tidewater", .34, 0, .10, "#efe7d0", width=2.4), line("Oswald", "LINEN SERVICE FOR RESTAURANTS", .085, 0, -.10, "#d9b25f", width=2.3, track=.16), wave(-1.3, 1.3, -.28, .02, .030, .42, "#efe7d0"), wave(-1.3, 1.3, -.36, .02, .030, .42, "#d9b25f"), wave(-1.3, 1.3, -.44, .02, .030, .42, "#efe7d0")]


def side_electric(L):
    return [bolt(-1.12, .15, .28, "#141414"), line("Bungee", "SEVEN HILLS", .24, -.80, .17, "#141414", "l", width=2.0), line("Bungee", "ELECTRIC", .24, -.80, -.13, "#b3261e", "l", width=2.0), band(-9, -.56, 9, -.40, "#141414", 0), line("BarlowCondensed-Bold", "PANELS · CHARGERS · KNOB AND TUBE   415 555 0177", .085, 0, -.525, "#e0b02c", width=2.5, track=.05)]


def door_no(n, col, name="Oswald"):
    return [line(name, n, .075, 0, .02, col), line(name, "SAN FRANCISCO, CALIF.", .026, 0, -.04, col, track=.08)]


SCHEMES = {
    "parcel": dict(paint="1c2b44", door_z=.72, side=side_parcel, door=door_no("No. 214", "#f2ead6"), tail=[line("ArchivoBlack", "BAYLINE", .085, .42, 0, "#f2ead6", slant=.16)]),
    "flowers": dict(paint="e9e6dd", side=side_flowers, door=[line("Pacifico", "Hilltop", .07, 0, 0, "#b3245e")], tail=[line("Pacifico", "Hilltop Flowers", .075, .42, 0, "#b3245e")]),
    "plumbing": dict(paint="ebebe8", door_z=.72, side=side_plumbing, door=[line("BebasNeue", "FOGHORN", .085, 0, .02, "#1d4f8c"), line("BebasNeue", "LICENSED · BONDED · AWAKE", .030, 0, -.04, "#d2342b")], tail=[line("BebasNeue", "415 555 0142", .11, .42, 0, "#1d4f8c")]),
    "bakery": dict(paint="d8c59b", side=side_bakery, door=door_no("VAN 3", "#7a2f1c"), tail=[line("Shrikhand", "Morning Shift", .075, .42, 0, "#7a2f1c")]),
    "linen": dict(paint="27463a", side=side_linen, door=door_no("17", "#efe7d0"), tail=[line("AbrilFatface", "Tidewater", .085, .42, 0, "#efe7d0")]),
    "electric": dict(paint="d9a520", door_z=.72, side=side_electric, door=[bolt(-.15, .03, .06, "#141414"), line("Bungee", "7 HILLS", .06, .06, 0, "#141414")], tail=[line("Bungee", "ELECTRIC", .07, .42, 0, "#b3261e")]),
    "cab_yellow": dict(paint="dc9a12", cab="#dc9a12", side=[checks(-1.32, 1.36, -.045, .045, "#141414"), line("BebasNeue", "BAY & HILL CAB CO.", .125, -.02, -.205, "#141414", track=.04), line("BebasNeue", "415 555 0160", .070, -.02, -.31, "#141414", track=.05), line("BebasNeue", "1078", .075, -.98, .065, "#141414")],
                       tail=[line("BebasNeue", "1078", .075, .50, 0, "#141414")]),
    "cab_lantern": dict(paint="e4ddc8", cab="#b5301c", side=[wave(-1.4, 1.5, -.01, .075, .0, 1, "#b5301c"), wave(-1.4, 1.5, -.08, .018, .0, 1, "#b5301c"), line("Righteous", "Lantern Cab", .130, -.02, -.265, "#b5301c"), line("Oswald", "415 555 0133", .050, -.02, -.35, "#b5301c", track=.08), line("Oswald", "Nº 322", .055, -.98, .045, "#b5301c")],
                        tail=[line("Oswald", "Nº 322", .06, .50, 0, "#b5301c")]),
}


def lay(car, items, view, centre, right=False, off=.0022, cell=.13, plain=False):
    """view side: centre = (y, z), u grows to the reader's right on either side of the car (plain: always to the back); view tail and nose: centre = (x, z)"""
    import bodies
    regs = {k: r for k, r in bodies.outlines(car.s).items() if r.get("side", "R" if right else "L") == ("R" if right else "L")}
    seen = "side" if view == "side" else "front"
    keep = []
    for k, r in regs.items():
        if r["view"] != seen or view != "side" and (r.get("y", (0, 9))[1] < 5) == (view == "tail"):
            continue
        p = Polygon(r["poly"]).buffer(0)
        keep.append(p.buffer(.004) if r.get("hole") or r.get("fin", "paint") != "paint" else p.boundary.buffer(.0035))
    if view == "side":
        keep += [box(y0 - .02, z0 - .035, y1 + .02, z1 + .03) for y0, y1, z0, z1 in car.s["handles"]]
    elif car.name == "van":
        keep.append(box(-.005, -9, .005, 9))
    keep = unary_union(keep)
    q = -1 if (right and not plain) or view == "tail" else 1
    done = Polygon()
    for g, col in reversed(flat_(items)):  # what is listed later lies on top; one layer everywhere
        g = affinity.affine_transform(g, [q, 0, 0, 1, *centre])
        if view == "side" and car.name == "van" and g.bounds[2] - g.bounds[0] > 4:  # bands run the length of the body
            g = g.intersection(box(1.0, -9, car.s["l"] - .10, 9))
        g = g.difference(done).difference(keep)
        if g.is_empty:
            continue
        done = done.union(g)
        # letters too fine to be seen from 100 m are left out there
        car.vinyl.append((g, col, view, right, 2 * g.area / g.length <= .024))


OFF = {0: .0018, 1: .006, "mid": .011, 2: .016}
NOT = ("handle", "mirror", "mirrorfoot", "aerial", "rails", "bars", "box", "sticker", "rivet", "rail", "roofvent")


def stick(car, level):
    """The vinyl follows the paint of this level triangle by triangle, at the same small distance everywhere: it never sinks in, however coarse the paint is."""
    for view, right in dict.fromkeys((q[2], q[3]) for q in car.vinyl):
        ax, sg, uv = (0, -1 if right else 1, (1, 2)) if view == "side" else (1, 1 if view == "tail" else -1, (0, 2))
        P, N = [], []
        for t in car.out:
            if not t[1].startswith("paint") or t[0].split(".")[0] in NOT:
                continue
            v, f, n = t[2], t[3], t[4]
            a = v[f]
            fn = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            ok = (fn[:, ax] * sg > .30) & (a.mean(1)[:, ax] * (sg if view == "side" else 1) > (0 if view != "nose" else -9))
            P.append(a[ok]); N.append(n[f][ok])
        P, N = np.concatenate(P), np.concatenate(N)
        Q = P[:, :, uv]
        tri = shapely.polygons(np.concatenate([Q, Q[:, :1]], 1))
        ok = shapely.is_valid(tri) & (shapely.area(tri) > 1e-9)
        P, N, Q, tri = P[ok], N[ok], Q[ok], tri[ok]
        tree = shapely.STRtree(tri)
        for g, col, vw, rt, fine in car.vinyl:
            if (vw, rt) != (view, right) or level in ("mid", 2) and fine:
                continue
            V, W = [], []
            g = g.simplify(.014 if level == "mid" else .008).buffer(0) if level in ("mid", 2) else g
            shapely.prepare(g)
            for i in tree.query(g, predicate="intersects"):
                if g.contains_properly(tri[i]):
                    pieces = [Q[i]]
                else:
                    c = g.intersection(tri[i])
                    pieces = [np.array(t.exterior.coords)[:3] for q in getattr(c, "geoms", [c]) if q.geom_type == "Polygon" and q.area > 2e-7 for t in shapely.constrained_delaunay_triangles(q).geoms]
                if not pieces:
                    continue
                q = np.array(pieces).reshape(-1, 2)
                M = np.linalg.inv(np.concatenate([Q[i].T, np.ones((1, 3))]))
                b = np.concatenate([q, np.ones((len(q), 1))], 1) @ M.T
                n = b @ N[i]
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                V.append(b @ P[i] + n * OFF[level]); W.append(n)
            if not V:
                continue
            V, W = np.concatenate(V), np.concatenate(W)
            F = np.arange(len(V)).reshape(-1, 3)
            a = V[F]
            bad = (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * W[F].mean(1)).sum(1) < 0
            F[bad] = F[bad][:, ::-1]
            car.sw("livery_fine" if fine else "livery", "vinyl", V, F, W, col=lin(col) / VINYL)


def put(car, name):
    s, k = car.s, SCHEMES[name]
    car.fixed_paint = k["paint"]
    van = car.name == "van"
    at = (4.27, 1.55) if van else ((s["lay"]["split"][1][0] + .05), s["handles"][0][2] - .14)
    items = k["side"](s["l"]) if callable(k["side"]) else k["side"]
    for right in (False, True):
        lay(car, items, "side", at, right)
        if k.get("door"):
            lay(car, k["door"], "side", (2.12, k.get("door_z", .86)), right)
    if k.get("tail"):
        lay(car, k["tail"], "tail", (.0, 1.10) if van else (0, next(p[1] for p in s["plates"] if p[3] > 0) + .02))
    if k.get("cab"):
        roof_light(car, k["cab"], name)


def roof_light(car, col, name):
    """the box on a cab's roof: a lit body with the word on both sides"""
    from parts import iso, rbox
    from surf import smax
    s = car.s
    y = s["header"] + .42
    P, _ = car.on([0], [y], [s["h"]], (1, 1, 0))
    c = P[0] + [0, 0, .088]
    def lit(q):
        X, Y, Z = np.abs(q[..., 0]), np.abs(q[..., 1] - c[1]), q[..., 2] - c[2]
        return smax(smax(X - .27 + .12 * np.clip(Z / .07, 0, 1) ** 2, Y - .060 + .030 * np.clip((Z + .06) / .13, 0, 1), .03), np.abs(Z) - .066, .025)
    v, f, n = iso(lit, c - [.30, .09, .09], c + [.30, .09, .09], .012, .0008, nw=.04)
    car.sw("roof_light", "bulb", v, f, n, mat="cab_light" if car.drive else "parts", col=(.95, .93, .86))
    v, f, n = iso(lambda q: rbox(q, c - [0, 0, .074], (.285, .075, .012), .008), c - [.31, .10, .10], c + [.31, .10, -.05], .012, .0008, nw=.04)
    car.sw("roof_light", "black", v, f, n)
    g, w = text("BebasNeue", "TAXI", .062, track=.10)
    for sg in (-1, 1):
        for p in getattr(g, "geoms", [g]):
            for t in shapely.constrained_delaunay_triangles(p).geoms:
                a = np.array(t.exterior.coords)[:3]
                x, z = (a[:, 0] - w / 2) * -sg, a[:, 1] - .036
                yy = .060 - .030 * np.clip((z + .06) / .13, 0, 1)
                V = np.stack([x, sg * (yy + .0012), z], 1) + c
                F = np.array([[0, 1, 2]])
                if np.cross(V[1] - V[0], V[2] - V[0])[1] * sg < 0:
                    F = F[:, ::-1]
                car.sw("roof_light", "black", V, F, np.tile([0, sg * .97, .22], (3, 1)))

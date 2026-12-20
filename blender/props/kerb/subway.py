"""Ways down to the trains: a parapet round a flight of stairs and an escalator, a lit passage at the foot, a sign on a pole. Loaded by kerb.py.
The street level is z = 0; people come in from -y (game +z) and walk down towards +y. The ground needs a hole of HOLE[0] x HOLE[1] metres round the origin."""
import sys
from pathlib import Path
import numpy as np
import shapely
sys.path.append(str(Path(__file__).resolve().parents[1] / "cars"))
from parts import rot

HOLE = (2.72, 8.72)
IN, END = 1.30, 4.30        # inner half width, inner half length
RISE, RUN, N = .172, .300, 27
TOP = -END + .35            # the first step down
FOOT, DEEP = TOP + RUN * N, -RISE * N
HEAD = -2.25                # underside of the lintel over the passage
STEEL = (.62, .63, .64)


def dim(z):
    """less sky the deeper one stands"""
    return np.clip(1 + .20 * np.asarray(z, float), .20, 1)


def slope(y):
    return np.clip((y - TOP) / (FOOT - TOP), 0, 1) * DEEP


def lettering(m, name, s, h, at, face, col, width=None):
    """cut letters on a flat face: at = middle of the base line, face "-y" or "+y" """
    import livery
    g, w = livery.text(name, s, h)
    k = min(1, width / w) if width else 1
    V, F = [], []
    for p in getattr(g, "geoms", [g]):
        for t in shapely.constrained_delaunay_triangles(p if m.lod == 0 else p.simplify(h * .03)).geoms:
            a = np.array(t.exterior.coords)[:3]
            F.append(np.arange(3) + len(V) * 3)
            V.append(np.stack([(a[:, 0] - w / 2) * k * (1 if face == "-y" else -1), 0 * a[:, 0], a[:, 1] * k], 1) + at)
    V, F = np.concatenate(V), np.array(F)
    n = np.array([0, -1. if face == "-y" else 1., 0])
    bad = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) @ n < 0
    F[bad] = F[bad][:, ::-1]
    m.mesh("letters", None, V, F, np.tile(n, (len(V), 1)), sw="white", col=col)


def quad(m, tag, pts, n, area, col, size=.4, sw=None):
    V, F = np.asarray(pts, float), np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(V[1] - V[0], V[2] - V[0]) @ np.asarray(n, float) < 0:
        F = F[:, ::-1]
    m.mesh(tag, area, V, F, np.tile(np.asarray(n, float), (4, 1)), size, col, sw)


def subway_entrance(m, v):
    m.lean, m.bow = np.zeros(2), np.zeros(2)
    k = m.k
    stone = np.array(k.get("stone", (.40, .385, .37)))
    H = 1.02 if not k.get("rails") else .34
    # ---- parapet: slabs of granite with open joints, a steel handrail along the top
    for sx in (-1, 1):
        ys = np.linspace(-4.5, 4.5, m.seg(8, 8, 2))
        for a, b in zip(ys[:-1], ys[1:]):
            m.box("wall", "white", (sx * (IN + .10), (a + b) / 2, H / 2 - .20), (.10, (b - a) / 2 - .003, H / 2 + .20), .004, stone * m.rng.uniform(.90, 1.06), "coat")
    for a, b in zip(np.linspace(-IN, IN, m.seg(3, 3, 2))[:-1], np.linspace(-IN, IN, m.seg(3, 3, 2))[1:]):
        m.box("wall", "white", ((a + b) / 2, END + .10, H / 2 - .20), ((b - a) / 2 - .003, .10, H / 2 + .20), .004, stone * m.rng.uniform(.90, 1.06), "coat")
    if not k.get("rails"):
        for sx in (-1, 1):
            m.box("coping", "steel", (sx * (IN + .10), 0, H + .012), (.115, 4.515, .012), .003, STEEL)
            m.tube("coping", [(sx * (IN + .10), -4.42, H + .10), (sx * (IN + .10), 4.40, H + .10)], .021, (12, 7, 4), sw="steel", col=(.9, .9, .92))
            for y in np.linspace(-4.3, 4.3, m.seg(7, 5, 0) or 2)[: m.seg(7, 5, 0)]:
                m.box("coping", "steel", (sx * (IN + .10), y, H + .055), (.006, .018, .042), .001, STEEL)
        m.box("coping", "steel", (0, END + .10, H + .012), (IN - .012, .115, .012), .003, STEEL)
        m.tube("coping", [(-IN - .10, END + .10, H + .10), (IN + .10, END + .10, H + .10)], .021, (12, 7, 4), sw="steel", col=(.9, .9, .92))
    else:  # bars on a low kerb of stone
        dark = (.050, .055, .055)
        for p, q in (((-IN - .10, -4.45), (-IN - .10, END + .10)), ((IN + .10, -4.45), (IN + .10, END + .10)), ((-IN - .10, END + .10), (IN + .10, END + .10))):
            p, q = np.array(p), np.array(q)
            L = np.linalg.norm(q - p)
            for z, r in ((1.08, .024), (H + .09, .014)):
                m.tube("rail", [(*p, z), (*q, z)], r, (10, 6, 4), "coat", dark)
            n = int(L / m.seg(.115, .23, 1.2))
            for i in range(n + 1):
                c = p + (q - p) * i / n
                if m.lod == 0:
                    m.box("rail", "white", (*c, (H + 1.10) / 2), (.007, .007, (1.08 - H) / 2), .001, dark, "coat")
                else:
                    m.box("rail", "black", (*c, (H + 1.10) / 2), (.010 * m.seg(1, 1.4, 2.5), .010, (1.08 - H) / 2), 0)
            for i in range(int(L / 1.4) + 2):
                c = p + (q - p) * i / (int(L / 1.4) + 1)
                m.box("rail", "white", (*c, (H + 1.12) / 2), (.022, .022, (1.12 - H) / 2), .003, dark, "coat")
    # ---- the pit: panels along the sides, stairs on the left, an escalator on the right
    tile = np.array(k.get("tile", (.62, .61, .56)))
    for sx in (-1, 1):
        x = sx * (IN - .001)
        for i, (y0, y1) in enumerate(zip(np.linspace(-END, END, 9)[:-1], np.linspace(-END, END, 9)[1:])):
            for j, (z1, z0) in enumerate(((-.42, -1.26), (-1.27, -2.11), (-2.12, -3.40), (-3.41, DEEP))):
                if z1 < slope(y0) - .2 and z1 < slope(y1) - .2:
                    continue
                c = tile * m.rng.uniform(.94, 1.04) * (1 if j != 1 or not k.get("stripe") else np.array(k["stripe"]) / tile)
                g = .004 if m.lod == 0 else 0
                quad(m, "tiles", [(x, y0 + g, z0), (x, y1 - g, z0), (x, y1 - g, z1), (x, y0 + g, z1)], (-sx, 0, 0), "coat", c * dim((z0 + z1) / 2), .9)
        quad(m, "tiles", [(sx * (IN + .004), -END, DEEP), (sx * (IN + .004), END, DEEP), (sx * (IN + .004), END, -.2), (sx * (IN + .004), -END, -.2)], (-sx, 0, 0), None, (.10, .10, .10), sw="dark")
    split = .16  # between the stairs and the escalator
    quad(m, "floor", [(-IN, -4.5, .004), (IN, -4.5, .004), (IN, TOP, .004), (-IN, TOP, .004)], (0, 0, 1), "coat", (.33, .32, .31), .6)
    if m.lod < 2:
        for i in range(N):
            y, z = TOP + RUN * i, -RISE * i
            d = float(dim(z - .1))
            g = np.array((.30, .29, .28)) * d
            quad(m, "stairs", [(-IN, y, z - RISE), (split, y, z - RISE), (split, y, z), (-IN, y, z)], (0, 1, 0), "coat", g * .8, .5)
            quad(m, "stairs", [(-IN, y, z - RISE), (split, y, z - RISE), (split, y + RUN, z - RISE), (-IN, y + RUN, z - RISE)], (0, 0, 1), "coat", g, .5)
            if m.lod == 0:  # yellow edge of every step
                quad(m, "stairs", [(-IN + .02, y + .004, z - RISE + .0015 + RISE), (split - .02, y + .004, z + .0015), (split - .02, y - .045, z + .0015), (-IN + .02, y - .045, z + .0015)], (0, 0, 1), None, np.array((.62, .42, .05)) * d, sw="white")
    else:
        quad(m, "stairs", [(-IN, TOP, 0), (IN, TOP, 0), (IN, FOOT, DEEP), (-IN, FOOT, DEEP)], (0, .5, .87), "coat", (.12, .115, .11), .9)
    # plate with teeth before the first moving step
    quad(m, "escalator", [(split + .16, TOP - .02, .0052), (IN - .16, TOP - .02, .0052), (IN - .16, TOP + .262, .0052), (split + .16, TOP + .262, .0052)], (0, 0, 1), None, (.52, .52, .53), sw="steel")
    if m.lod == 0:
        for x in np.linspace(split + .19, IN - .19, 27):
            quad(m, "escalator", [(x - .008, TOP + .05, .0062), (x + .008, TOP + .05, .0062), (x + .008, TOP + .24, .0062), (x - .008, TOP + .24, .0062)], (0, 0, 1), None, (.10, .10, .10), sw="steel")
    # escalator: steps with their grooves, steel sides, a black handrail that runs round at the top
    a, b = split + .16, IN - .16
    ang = np.degrees(np.arctan2(DEEP, FOOT - TOP))
    if m.lod < 2:
        for i in range(N):
            y, z = TOP + .25 + RUN * i, -RISE * i
            if y > FOOT:
                break
            d = float(dim(z))
            quad(m, "escalator", [(a, y, z - RISE), (b, y, z - RISE), (b, y, z), (a, y, z)], (0, 1, 0), None, np.array((.30, .30, .31)) * d, sw="steel")
            quad(m, "escalator", [(a, y, z - RISE), (b, y, z - RISE), (b, y + RUN, z - RISE), (a, y + RUN, z - RISE)], (0, 0, 1), None, np.array((.46, .46, .47)) * d, sw="steel")
            if m.lod == 0:
                for x in np.linspace(a + .03, b - .03, 14):
                    quad(m, "escalator", [(x - .006, y, z - RISE + .001), (x + .006, y, z - RISE + .001), (x + .006, y + RUN, z - RISE + .001), (x - .006, y + RUN, z - RISE + .001)], (0, 0, 1), None, np.array((.05, .05, .05)) * d, sw="black")
                quad(m, "escalator", [(a, y - .035, z + .0012), (b, y - .035, z + .0012), (b, y, z + .0012), (a, y, z + .0012)], (0, 0, 1), None, np.array((.75, .55, .06)) * d, sw="white")
        for x0, x1 in ((split, a), (b, IN)):
            L = np.hypot(FOOT - TOP, DEEP) / 2 + .1
            c = np.array([(x0 + x1) / 2, (TOP + FOOT) / 2 + .12, DEEP / 2])
            for tag, sw, o, s, col in (("escalator", "steel", (0, 0, .22), ((x1 - x0) / 2, L, .34), (.50, .51, .52)), ("escalator", "black", (0, 0, .92), (.040, L, .020), (.6, .6, .6)), ("escalator", "steel", (0, 0, .74), (.012, L, .17), (.42, .43, .44))):
                n0 = len(m.out)
                pieces = 6 if m.lod == 0 else 3
                for j in range(pieces):  # each darker than the one above
                    y = -s[1] + 2 * s[1] * (j + .5) / pieces
                    m.box(tag, sw, (0, y, o[2]), (s[0], s[1] / pieces, s[2]), 0, np.array(col) * float(dim(DEEP * (j + .5) / pieces)))
                m.out[n0:] = [(q[0], q[1], rot(q[2], "x", ang) + c, q[3], rot(q[4], "x", ang), *q[5:]) for q in m.out[n0:]]
            x = (x0 + x1) / 2
            m.box("escalator", "steel", (x, TOP - .18, .28), (.055, .28, .28), .004, (.50, .51, .52))
            t = np.linspace(np.pi / 2, 1.5 * np.pi, m.seg(9, 5, 3))
            m.tube("escalator", np.concatenate([[(x, TOP + .20, .86)], np.stack([np.full(len(t), x), TOP - .22 + .19 * np.cos(t), .67 + .19 * np.sin(t)], 1), [(x, TOP + .10, .46)]]), .032, (8, 5, 4), sw="black")
            m.box("escalator", "steel", (x, TOP - .10, .62), (.012, .24, .20), .002, (.45, .46, .47))
        # handrails of the stairs
        for x in (-IN + .075, split - .06):
            m.tube("rail", [(x, TOP - .30, .92), (x, TOP, .92), (x, FOOT, DEEP + .92), (x, FOOT + .3, DEEP + .92)], .020, (10, 6, 4), sw="steel", col=(.7, .7, .72))
            for i in range(m.seg(7, 4)):
                y = TOP + (FOOT - TOP) * i / (m.seg(7, 4) - 1)
                if x > -1:
                    m.tube("rail", [(x, y, slope(y) - .1), (x, y, slope(y) + .91)], .014, (8, 5, 4), sw="steel", col=np.array((.6, .6, .62)) * float(dim(slope(y))))
    # ---- the foot: lintel, passage with lights
    quad(m, "tiles", [(-IN, END, HEAD), (IN, END, HEAD), (IN, END, -.2), (-IN, END, -.2)], (0, -1, 0), "coat", tile * float(dim(-1.2)), .9)
    deep = END + 3.4
    quad(m, "floor", [(-IN, FOOT, DEEP), (IN, FOOT, DEEP), (IN, deep, DEEP), (-IN, deep, DEEP)], (0, 0, 1), "coat", (.09, .088, .085), .6)
    quad(m, "tiles", [(-IN, END, HEAD), (IN, END, HEAD), (IN, deep, HEAD), (-IN, deep, HEAD)], (0, 0, -1), None, (.22, .22, .21), sw="white")
    quad(m, "tiles", [(-IN, deep, DEEP), (IN, deep, DEEP), (IN, deep, HEAD), (-IN, deep, HEAD)], (0, -1, 0), "coat", tile * .26, .9)
    for sx in (-1, 1):
        quad(m, "tiles", [(sx * IN, FOOT, DEEP), (sx * IN, deep, DEEP), (sx * IN, deep, HEAD), (sx * IN, END, HEAD)], (-sx, 0, 0), "coat", tile * .30, .9)
    for y in (END + .7, END + 2.2):
        V = np.array([(-.75, y - .09, HEAD - .02), (.75, y - .09, HEAD - .02), (.75, y + .09, HEAD - .02), (-.75, y + .09, HEAD - .02)])
        m.add("lit", "kerb_lit", V, np.array([[0, 2, 1], [0, 3, 2]]), np.tile([0, 0, -1.], (4, 1)), m.tex.swatch("white", 4), (1, 1, 1))
    m.box("sign", "white", (0, END - .02, HEAD + .30), (IN - .06, .015, .16), .002, (.020, .050, .16))
    lettering(m, "Oswald", k.get("way", "TRAINS   ·   ALL LINES"), .13, (0, END - .037, HEAD + .235), "-y", (.93, .93, .9), 2.2)
    # ---- the sign on its pole, seen from both ends of the block
    px, py = IN + .42, -4.15
    m.turned_("pole", "coat", [(0, 3.62), (.030, 3.61), (.044, 3.58), (.045, .10), (.075, .06), (.115, .035), (.118, 0)], (px, py, 0), (18, 9, 5), .5, (.060, .066, .070))
    m.box("sign", "white", (px, py, 3.02), (.36, .055, .40), .012, (.020, .050, .16))
    m.box("sign", "white", (px, py, 2.45), (.36, .052, .13), .004, (.055, .060, .065))
    for f, s in (("-y", -1), ("+y", 1)):
        lettering(m, "ArchivoBlack", "M", .36, (px, py + s * .0570, 2.94), f, (.95, .95, .92))
        lettering(m, "Righteous", "Fogline Metro", .070, (px, py + s * .0570, 2.74), f, (.86, .60, .17), .60)
        lettering(m, "Oswald", k.get("name", "HAYES & MARKET"), .075, (px, py + s * .0540, 2.415), f, (.93, .93, .9), .62)
    glow(m)


def glow(m, z=-2.1):
    """What stands deeper than z has a faint light of its own (material kerb_deep): the lamps of the passage, seen only at night."""
    if m.lod > 1:
        return
    out = []
    for tag, mat, v, f, n, uv, c in m.out:
        low = v[f][:, :, 2].mean(1) < z if mat == "kerb" and tag in ("tiles", "stairs", "escalator", "floor") else np.zeros(len(f), bool)
        for on, name in ((~low, mat), (low, "kerb_deep")):
            if on.any():
                i, g = np.unique(f[on], return_inverse=True)
                out.append((tag, name, v[i], g.reshape(-1, 3), n[i], uv[i], c[i]))
    m.out[:] = out


MAKE4 = {"subway_entrance": subway_entrance}
LOOKS4 = {("subway_entrance", 0): [dict(name="CITY CENTER STATION"), dict(name="MARKET STREET LINE", rails=1, stripe=(.10, .22, .24), stone=(.20, .20, .205)), dict(name="DOWNTOWN LINE", stone=(.42, .33, .29), stripe=(.42, .17, .05))]}

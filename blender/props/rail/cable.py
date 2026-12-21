"""Cable cars: python cable.py <folder> [variant ...]   writes cable_car.v<variant>.l<k>.npz
v0 to v2: single-ended, open in front with benches that look outwards, a closed salon, a platform behind. v3: open at both ends. Paint and boards: cable_sheet.py.
Front = -Y, x = the car's left, origin on the street between the trucks. Slots: `kerb` (all paint, wood and iron), `cable` (painted panels), `kerb_glass`, `head`, `tail`."""
import sys
from pathlib import Path
import numpy as np
import shapely
P_ = Path(__file__).resolve().parents[1]
sys.path += [str(P_), str(P_ / "cars"), str(P_ / "poles"), str(P_ / "kerb")]
import cable_sheet as cs
import kerb_sheet
import tex                                                                # the lamps wear the plain fields of the cars' sheet
from kerb import KERB, Kerb, cyl
import steel_sheet
from parts import lathe, sweep, weld
from pole import up

cr2 = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
lin = lambda h: np.array([(int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)])
FLOOR, SILL, BELT, HEAD, EAVE = .70, .60, 1.42, 2.30, 2.47                # heights: floor, underside of the walls, below the windows, above them, edge of the roof
HW = 1.03                                                                 # half width of the walls
OAK, ASH, DUSK = np.array([.64, .385, .215]), np.array([.80, .65, .48]), np.array([.27, .185, .125])
BRASS, ENAMEL = (1.15, 1.0, .75), "mirror"


class Car(Kerb):
    def art(self, tag, name, V, F, N, u, v):
        self.add(tag, "cable", V, F, N, cs.field(self.k["paint"], name, u, v), None)

    def plank(self, tag, c, s, ax, col, z=None):
        """a board with its grain along axis `ax`"""
        c, s = np.asarray(c, float), np.asarray(s, float)
        k, r = len(self.out), self.rng.uniform(0, .7)
        self.box(tag, "white", c, s, .004, col)
        for i in range(k, len(self.out)):
            t, m, v, f, n, q, cc, *rest = self.out[i]
            o = [j for j in range(3) if j != ax]
            across = np.where(np.abs(n[:, o[0]]) > np.abs(n[:, o[1]]), v[:, o[1]] - c[o[1]], v[:, o[0]] - c[o[0]])
            self.out[i] = (t, m, v, f, n, kerb_sheet.uv("wood", (v[:, ax] - c[ax]) / max(2 * s[ax], .9) + .5, r + across / .6 % .3), cc, *rest)

    def plate(self, tag, poly, o, u, w, t, col, sw=None, area="coat", size=.6, art=None, back=None):
        """flat shape (shapely, holes allowed) in the plane o + a u + b w, t thick; its face looks along u x w. art = (name, box): a painted panel on the face"""
        o, u, w = (np.asarray(q, float) for q in (o, u, w))
        n = np.cross(u, w)
        for p in getattr(poly, "geoms", [poly]):
            tri = [np.array(q.exterior.coords)[:3] for q in shapely.constrained_delaunay_triangles(p).geoms]
            A = np.concatenate(tri)
            F = np.arange(len(A)).reshape(-1, 3)
            a, b, c = A[F[:, 0]], A[F[:, 1]], A[F[:, 2]]
            f = np.where((cr2(b - a, c - a) > 0)[:, None], F, F[:, ::-1])
            P = o + A[:, :1] * u + A[:, 1:] * w
            for sg, turn in ((1, f), (-1, f[:, ::-1])):
                V, T, N, q = weld(P + n * sg * t / 2, turn, np.tile(n * sg, (len(P), 1)), A)
                if art and sg > 0:
                    x0, y0, x1, y1 = art[1]
                    self.art(tag, art[0], V, T, N, (q[:, 0] - x0) / (x1 - x0), (q[:, 1] - y0) / (y1 - y0))
                else:
                    self.mesh(tag, area, V, T, N, size, col if sg > 0 or back is None else back, sw)
            if self.lod == 2 and t < .06:
                continue
            for ring_ in [p.exterior, *p.interiors]:
                R = np.array(ring_.coords)
                if (ring_.is_ccw) != (ring_ is p.exterior or ring_.equals(p.exterior)):
                    R = R[::-1]
                e = R[1:] - R[:-1]
                L = np.linalg.norm(e, axis=1)
                for i in np.where(L > 1e-6)[0]:
                    d = np.array([e[i, 1], -e[i, 0]]) / L[i]
                    N = d[0] * u + d[1] * w
                    q = [o + R[j][0] * u + R[j][1] * w + n * s * t / 2 for j, s in ((i, 1), (i, -1), (i + 1, -1), (i + 1, 1))]
                    self.mesh(tag, None, np.array(q), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(N, (4, 1)), size, col, sw or "white")

    def pane(self, poly, o, u, w):
        """glass, seen from both sides"""
        if self.lod == 2 and self.k.get("open"):
            return
        o, u, w = (np.asarray(q, float) for q in (o, u, w))
        n = np.cross(u, w)
        for q in shapely.constrained_delaunay_triangles(poly).geoms:
            A = np.array(q.exterior.coords)[:3]
            if cr2(A[1] - A[0], A[2] - A[0]) < 0:
                A = A[::-1]
            P = o + A[:, :1] * u + A[:, 1:] * w
            for sg in (1, -1):
                self.add("glass", "kerb_glass", P + n * sg * .002, np.array([[0, 1, 2]])[:, ::sg], np.tile(n * sg, (3, 1)), np.zeros((3, 2)), None)

    def sheetgrid(self, tag, P, col, both=True, size=.6, area="coat", art=None, sw=None):
        """a curved sheet from a grid of points (a, b, 3), front = da x db"""
        a, b = P.shape[:2]
        da, db = np.gradient(P, axis=0), np.gradient(P, axis=1)
        n = np.cross(da, db)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
        A = (i * b + j).ravel()
        F = np.concatenate([np.stack([A, A + b, A + b + 1], 1), np.stack([A, A + b + 1, A + 1], 1)])
        V, N = P.reshape(-1, 3), n.reshape(-1, 3)
        if art:
            u, v = np.meshgrid(np.linspace(0, 1, a), np.linspace(0, 1, b), indexing="ij")
            self.art(tag, art, V, F, N, u.ravel(), v.ravel())
        else:
            self.mesh(tag, area, V, F, N, size, col, sw)
        if both:
            self.mesh(tag, area, V - N * .022, F[:, ::-1], -N, size, col, sw or ENAMEL)


def arch(w, h, rise, n):
    """window opening from its lower middle: flat arch on top"""
    a = np.linspace(-w / 2, w / 2, n)
    r = (w * w / 4 + rise * rise) / (2 * rise)
    return shapely.Polygon([(-w / 2, 0), (w / 2, 0)] + [(x, h - rise + np.sqrt(r * r - x * x) - (r - rise)) for x in a[::-1]])


def move(p, x, y):
    return shapely.affinity.translate(p, x, y)


def bow(x, y, s, w=HW):
    """the ends are rounded: y of the dash at x"""
    return y + s * .20 * (x / w) ** 2


def sashes(m, holes, o, u, w, col, depth=.02):
    """frames and glass into openings"""
    for h in holes:
        inner = h.buffer(-.038, join_style="mitre")
        x0, y0, x1, y1 = h.bounds
        frame_ = h.difference(inner)
        if m.lod < 2 and y1 - y0 > .6:                                        # the upper part opens
            frame_ = frame_.union(shapely.box(x0 + .01, y0 + (y1 - y0) * .69 - .014, x1 - .01, y0 + (y1 - y0) * .69 + .014))
        n = np.cross(u, w)
        if m.lod < 2:
            m.plate("sash", frame_, np.asarray(o, float) - n * depth, u, w, .022, col, ENAMEL)
        m.pane(inner if m.lod < 2 else h, np.asarray(o, float) - n * depth, u, w)


def dash(m, y, s, name="dash", lamp=True, glass=True):
    """rounded end: panel, rail, three windows, lamp. s = 1: looks to the front (-y), -1: to the rear"""
    L, n = m.k["L"], m.seg(17, 9, 5)
    xs = np.linspace(-HW, HW, n) * s         # as the reader sees it, from left to right
    z0, z1 = SILL - .06, BELT - .03
    g = lambda z, dy=0.: np.stack([np.stack([xs, bow(xs, y, s) + dy, np.full(n, q)], 1) for q in z], 1)
    m.sheetgrid("dash", g((z0, z1)), L["body"], art=name)
    if m.lod < 2:
        for z, h, c in ((z1 + .015, .026, L["trim"]), (z0 + .01, .03, L["body"] * .7)):
            sec = np.array([(-.022, -h), (.022, -h), (.022, h), (-.022, h)])
            v, f = sweep(np.stack([xs, bow(xs, y, s), np.full(n, z)], 1), sec)
            V, F, N = m.fin(v, f, 30)
            m.mesh("rail", None, V, F, N, .6, c, ENAMEL)
    posts = (-1, -.34, .34, 1)
    for q in posts:
        x = q * (HW - .02)
        m.box("post", ENAMEL, (x, bow(x, y, s) + s * .01, (BELT + EAVE) / 2), (.034, .034, (EAVE - BELT) / 2), .006, L["trim"] if abs(q) < 1 else L["body"], None)
    v = np.stack([xs, bow(xs, y, s), np.full(n, 0.)], 1)
    m.sheetgrid("header", np.stack([v + [0, 0, HEAD], v + [0, 0, EAVE]], 1), L["trim"], sw=ENAMEL)
    if glass:
        for a, b in zip(posts[:-1], posts[1:]):
            p, q = (np.array([t * (HW - .02), bow(t * (HW - .02), y, s)]) for t in ((a, b) if s > 0 else (b, a)))
            w = np.linalg.norm(q - p)
            u = np.r_[(q - p) / w, 0]
            hole = shapely.box(.034, 0, w - .034, HEAD - BELT)
            sashes(m, [hole], (*p, BELT), u, (0, 0, 1), L["sash"], 0.)
    yf = y - s * .012
    if lamp:
        lamp_y = yf - s * .165
        m.turned_("lamp", None, [(r_, s * z_) for r_, z_ in ((.0, .16), (.050, .155), (.092, .12), (.118, .05), (.122, .0), (.112, .0))], (0, lamp_y, 1.06), n=(28, 14, 8), axis="y", sw="brass", col=BRASS)
        disc(m, "head_light", (0, lamp_y - s * .004, 1.06), .110, s)
        m.turned_("lamprim", None, [(r_, s * z_) for r_, z_ in ((.108, -.014), (.120, -.014), (.126, -.004), (.126, .012), (.108, .012))], (0, lamp_y, 1.06), n=(28, 14, 0), axis="y", sw="brass", col=BRASS) if m.lod < 2 else None
        m.box("lampfoot", "black", (0, yf - .06 * s, .93), (.03, .05, .03), .004, (1, 1, 1)) if m.lod == 0 else None
    else:
        for x in (-.78, .78):
            yy = bow(x, y, s) - s * .03
            m.turned_("tailcup", None, [(0, s * .03), (.052, s * .03), (.056, 0), (.056, -s * .03)], (x, yy, 1.18), n=(18, 9, 0), axis="y", sw="chrome") if m.lod < 2 else None
            disc(m, "tail_light", (x, yy - s * .036, 1.18), .046, s)
    # sign on the edge of the roof
    w, h = 1.16, .186
    if m.lod < 2:
        m.box("signbox", "black", (0, y - s * .10, EAVE + .15), (w / 2, .022, h / 2), .004, (1, 1, 1))
        for x in (-.42, .42):
            m.box("signfoot", "black", (x, y - s * .07, EAVE + .04), (.012, .03, .05), .002)
    q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
    V = np.stack([s * q[:, 0] * w / 2, np.full(4, y - s * .1235), EAVE + .15 + q[:, 1] * h / 2], 1)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    N = np.tile([0, -s, 0.], (4, 1))
    if np.cross(V[1] - V[0], V[2] - V[0]) @ N[0] < 0:
        F = F[:, ::-1]
    m.art("sign", "sign", V, F, N, q[:, 0] / 2 + .5, q[:, 1] / 2 + .5)


def disc(m, slot, c, r, s):
    """lens that looks along -s y"""
    n = m.seg(24, 12, 8)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.concatenate([[[0, -s * .018, 0]], np.stack([np.cos(a) * r, 0 * a, np.sin(a) * r], 1)]) + c
    i = np.arange(1, n + 1)
    F = np.stack([np.zeros(n, int), i, np.roll(i, -1)], 1)
    N = np.concatenate([[[0, -s, 0.]], np.stack([np.cos(a) * .3, np.full(n, -s * .95), np.sin(a) * .3], 1)])
    if np.cross(V[1] - V[0], V[2] - V[0])[1] * -s < 0:
        F = F[:, ::-1]
    m.add("lens", slot, V, F, N, tex.swatch("bulb" if slot == "head_light" else "redlens", len(V)), (.62, .62, .62) if slot == "head_light" else None)


def benches(m, y0, y1, s, fore=True):
    """open part from y0 to y1: two benches back to back that look outwards, the gripman between them; s = 1: the dash is at y0"""
    L = m.k["L"]
    a, b = y0 + (.55 if s > 0 else .06), y1 - (.06 if s > 0 else .55)
    mid, half = (a + b) / 2, (b - a) / 2
    for x in (-1, 1):
        m.box("riser", ENAMEL, (x * .60, mid, (FLOOR + 1.10) / 2), (.018, half, (1.10 - FLOOR) / 2), .004, L["body"] * .8)
        slats = m.seg(6, 3, 1)
        for i in range(slats):
            w = .44 / slats
            m.plank("seat", (x * (.53 + (i + .5) * w), mid, 1.12 + .004 * abs(i - slats / 2)), (w / 2 - (.006 if m.lod == 0 else 0), half, .012), 1, ASH if i % 2 else ASH * .9)
        t = np.radians(12)
        for i in range(m.seg(5, 3, 1)):
            k = m.seg(5, 3, 1)
            h = .47 / k
            z = (i + .5) * h
            m.plank("back", (x * (.50 - np.sin(t) * z), mid, 1.17 + np.cos(t) * z), (.011, half, h / 2 - (.006 if m.lod == 0 else 0)), 1, OAK * (.96 if i % 2 else 1.04))
        m.plank("back", (x * .40, mid, 1.665), (.026, half, .020), 1, OAK * .8)
        for y in ([a, b] if m.lod else [a, mid, b]):                          # cheeks of the benches
            q = shapely.Polygon([(.50, FLOOR), (.96, FLOOR + .30), (.98, 1.15), (.955, 1.30), (.90, 1.33), (.86, 1.20), (.62, 1.20), (.47, 1.72), (.36, 1.72), (.44, 1.1)])
            m.plate("cheek", q, (0, y, 0), (x, 0, 0), (0, 0, 1), .028, L["body"], ENAMEL)
        # poles to hold on to
        ys = np.linspace(a - .02, b + .02, m.seg(4, 4, 3))
        for y in ys:
            m.tube("pole", [(x * .985, y, FLOOR - .02), (x * .985, y, EAVE - .04)], .0185, (12, 7, 4), None, np.array(BRASS) if y not in (ys[0], ys[-1]) else L["trim"], "brass" if y not in (ys[0], ys[-1]) else "white")
            if m.lod == 0:
                for z in (FLOOR + .01, EAVE - .055):
                    m.turned_("collar", None, [(.021, .022), (.030, .016), (.030, -.012), (.021, -.016)], (x * .985, y, z), n=(14, 8, 0), sw="brass", col=BRASS)
        m.tube("hand", [(x * .985, a - .02, HEAD - .10), (x * .985, b + .02, HEAD - .10)], .013, (10, 6, 3), None, BRASS, "brass") if m.lod < 2 else None
        # step along the whole open part
        m.plank("step", (x * 1.135, (y0 + y1) / 2 + s * .10, .385), (.125, (y1 - y0) / 2 - .12, .016), 1, DUSK * 1.25)
        m.box("stepedge", "steel", (x * 1.258, (y0 + y1) / 2 + s * .10, .385), (.006, (y1 - y0) / 2 - .12, .020), .001, (.8, .8, .8))
        for y in np.linspace(y0 + .4, y1 - .3, m.seg(5, 4, 0)):
            m.box("bracket", "black", (x * 1.05, y, .47), (.012, .02, .10), .002)
            m.box("bracket", "black", (x * 1.12, y, .36), (.11, .02, .009), .002)
    if m.lod == 2:
        return
    # what the gripman pulls: grip, track brake, a treadle for the wheels
    y = mid + s * .12
    for x, y_, h, lean, wood in ((0, y, 1.86, 7 * s, 1), (.17, y + s * .42, 1.62, -9 * s, 0)):
        t = np.radians(lean)
        top = np.array([x, y_ + np.sin(t) * (h - FLOOR), h])
        m.tube("lever", [(x, y_, FLOOR - .1), top], .017, (12, 7, 0), None, (.8, .8, .82), "steel")
        d = np.array([0, np.sin(t), np.cos(t)])
        m.tube("grip", [top - d * .02, top + d * .24], .021, (12, 7, 0), None, OAK * .7 if wood else (.9, .75, .5), "white" if wood else "brass")
        if m.lod == 0:
            m.tube("release", [top - d * .55 + [.035, 0, 0], top - d * .06 + [.045, 0, 0], top + d * .12 + [.040, 0, 0]], .006, (8, 5, 0), None, (.7, .7, .7), "steel")
            r, n = .42, 14
            q = np.radians(np.linspace(-32, 32, n))
            for sx in (-.028, .028):                                          # quadrants the levers catch in
                ring_ = shapely.Polygon([(np.sin(e) * (r + .035), np.cos(e) * (r + .035)) for e in q] + [(np.sin(e) * r, np.cos(e) * r) for e in q[::-1]])
                m.plate("quadrant", ring_, (x + sx, y_, FLOOR), (0, 1, 0), (0, 0, 1), .008, (.35, .35, .36), "steel")
    m.box("pit", "white", (0, y + s * .2, FLOOR + .006), (.34, .62, .006), .001, (.05, .05, .05))
    m.box("treadle", "steel", (-.2, y - s * .25, FLOOR + .05), (.05, .11, .008), .002, (.7, .7, .7))


def salon(m, y0, y1, bays):
    """the closed part"""
    L, w = m.k["L"], (y1 - y0) / bays
    for x in (-1, 1):
        # from outside, left to right: u runs so that u x z looks out
        u = np.array([0, x, 0.])
        o = np.array([x * HW, (y0 + y1) / 2, 0])
        Lh = (y1 - y0) / 2
        panel = shapely.box(-Lh, SILL, Lh, BELT - .03)
        m.plate("wall", panel, o, u, (0, 0, 1), .05, L["body"], ENAMEL, art=("side", (-Lh, SILL + .06, Lh, BELT - .06)), back=OAK * .38)
        m.box("belt", ENAMEL, (x * (HW + .008), (y0 + y1) / 2, BELT - .012), (.042, Lh + .01, .022), .006, L["trim"])
        holes = [move(arch(w - .10, HEAD - BELT - .03, .07, m.seg(9, 5, 2)), -Lh + (i + .5) * w, BELT + .012) for i in range(bays)]
        wall = shapely.box(-Lh, BELT, Lh, HEAD + .02).difference(shapely.unary_union(holes))
        m.plate("wall", wall, o, u, (0, 0, 1), .05, L["body"], ENAMEL, back=OAK * .42)
        sashes(m, holes, o, u, (0, 0, 1), L["sash"])
        m.plate("rubrail", shapely.box(-Lh, SILL - .02, Lh, SILL + .05), o + [x * .012, 0, 0], u, (0, 0, 1), .06, L["body"] * .7, ENAMEL) if m.lod < 2 else None
    for y, s in ((y0, 1), (y1, -1)):                                          # bulkheads, with a door in the middle that stands open
        u = np.array([1., 0, 0]) * s
        door = shapely.box(-.33, FLOOR, .33, HEAD - .06)
        win = [move(arch(.46, HEAD - BELT - .10, .06, m.seg(9, 5, 2)), q, BELT + .03) for q in (-.66, .66)]
        p = shapely.box(-HW + .02, FLOOR, HW - .02, EAVE).difference(shapely.unary_union([door, *win]))
        m.plate("bulkhead", p, (0, y, 0), u, (0, 0, 1), .045, OAK * .72, area="wood", size=.5, back=OAK * .42)
        sashes(m, win, (0, y, 0), u, (0, 0, 1), OAK * .6)
        if m.lod < 2:
            q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
            V = np.stack([s * (.66 + q[:, 0] * .13), np.full(4, y - s * .026), 1.13 + q[:, 1] * .13], 1)
            F = np.array([[0, 1, 2], [0, 2, 3]])
            if np.cross(V[1] - V[0], V[2] - V[0])[1] * -s < 0:
                F = F[:, ::-1]
            m.art("notice", "small", V, F, np.tile([0, -s, 0.], (4, 1)), q[:, 0] / 2 + .5, q[:, 1] / 2 + .5)
    if m.lod == 2:
        m.box("inside", "white", (0, (y0 + y1) / 2, 1.0), (HW - .06, (y1 - y0) / 2 - .06, .30), 0, DUSK * .5)
        return
    for x in (-1, 1):                                                         # benches along the walls
        ym, h = (y0 + y1) / 2, (y1 - y0) / 2 - .06
        k = m.seg(5, 2, 1)
        for i in range(k):
            m.plank("inseat", (x * (.50 + (i + .5) * .42 / k), ym, 1.14), (.21 / k - .004, h, .012), 1, OAK * .62)
        m.box("inbox", "white", (x * .72, ym, (FLOOR + 1.12) / 2), (.22, h, (1.12 - FLOOR) / 2), .003, OAK * .35)
        m.plank("inback", (x * .955, ym, 1.32), (.014, h, .11), 1, OAK * .6)
        m.tube("inrail", [(x * .52, y0 + .05, HEAD - .10), (x * .52, y1 - .05, HEAD - .10)], .012, (8, 5, 0), None, BRASS, "brass")


def roof(m, y0, y1, c0, c1):
    """main roof y0 to y1 with a raised middle from c0 to c1"""
    L = m.k["L"]
    X, felt = 1.21, np.array([.27, .255, .235])

    def field(xs, ys, fn, col, area="coat", down=False):
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([gx, gy, fn(gx, gy)], -1)
        m.sheetgrid("roof", P if not down else P[::-1], col, both=False, size=.8, area=area)
    e0, e1 = lambda x: y0 + .17 * (x / X) ** 2, lambda x: y1 - .17 * (x / X) ** 2
    nx = {0: np.r_[0, .004, .02, .06, .14, .26, .40, .55, .75, 1], 1: np.r_[0, .02, .14, .40, 1], 2: np.r_[0, .2, 1]}[m.lod]
    xs = np.unique(np.r_[-X + .5 * nx, X - .5 * nx])
    t = {0: np.r_[0, .0012, .005, .014, .03, .055, .08, .11], 1: np.r_[0, .005, .03, .1], 2: np.r_[0, .05]}[m.lod]
    ts = np.unique(np.r_[t, np.linspace(.11, .89, m.seg(12, 6, 3)), 1 - t])
    gx = xs[:, None] * np.ones(len(ts))
    gy = e0(gx) + ts * (e1(gx) - e0(gx))
    d = np.minimum(X - np.abs(gx), np.minimum(gy - e0(gx), e1(gx) - gy))
    gz = EAVE + .03 * np.sqrt(np.clip(d / .012, 0, 1)) + .21 * np.sin(np.clip(d / .62, 0, 1) * np.pi / 2)
    m.sheetgrid("roof", np.stack([gx, gy, gz], -1), felt, both=False, size=.8)
    m.sheetgrid("ceiling", np.stack([gx, gy, np.full(gx.shape, EAVE - .002)], -1)[::-1], np.array([.80, .74, .60]) * .55, both=False, size=.8)
    # letter boards under the edge, both sides
    for x in (-1, 1):
        a, b = y0 + .24, y1 - .24
        V = np.array([(x * 1.17, q, z) for q in (a, b) for z in (HEAD + .01, EAVE - .002)])
        n = np.tile([x, 0, 0.], (4, 1))
        F = np.array([[0, 2, 3], [0, 3, 1]])
        if np.cross(V[2] - V[0], V[3] - V[0])[0] * x < 0:
            F = F[:, ::-1]
        # the board holds its text in the middle: 3.5 m of it are written on, the rest is its plain edge
        for lo, hi, u0, u1 in ((a, (a + b) / 2 - 1.75, .004, .006), ((a + b) / 2 - 1.75, (a + b) / 2 + 1.75, 0, 1), ((a + b) / 2 + 1.75, b, .994, .996)):
            V[:, 1] = (lo, lo, hi, hi)
            u = np.array([u0, u0, u1, u1]) if x > 0 else 1 - np.array([u0, u0, u1, u1])
            m.art("board", "board", V.copy(), F, n, u, np.array([0, 1, 0, 1.]))
        m.box("boardback", ENAMEL, (x * 1.158, (a + b) / 2, (HEAD + .01 + EAVE) / 2), (.010, (b - a) / 2, (EAVE - HEAD - .01) / 2), .002, L["trim"])
        m.box("cornice", ENAMEL, (x * 1.178, (a + b) / 2, EAVE - .008), (.016, (b - a) / 2 + .02, .012), .003, L["body"]) if m.lod < 2 else None
        m.box("soffit", "white", (x * 1.09, (a + b) / 2, HEAD + .02), (.075, (b - a) / 2, .008), .002, L["trim"] * .8)
    # the raised middle: a band of small windows and a roof of its own
    R, z0, z1 = .70, EAVE + .20, EAVE + .385
    for x in (-1, 1):
        u, o = np.array([0, x, 0.]), np.array([x * R, (c0 + c1) / 2, z0])
        h, n = (c1 - c0) / 2, int((c1 - c0) / .62)
        w = 2 * h / n
        holes = [shapely.box(-h + i * w + .05, .055, -h + (i + 1) * w - .05, z1 - z0 - .035) for i in range(n)]
        band = shapely.box(-h, -.06, h, z1 - z0)
        m.plate("deck", band.difference(shapely.unary_union(holes)) if m.lod < 2 else band, o, u, (0, 0, 1), .03, L["trim"], ENAMEL)
        for q in holes if m.lod < 2 else []:
            m.plate("light", q, o - np.array([x * .008, 0, 0]), u, (0, 0, 1), .004, (.10, .13, .14), "lens")
    for y, s in ((c0, 1), (c1, -1)):
        q = shapely.box(-R, -.06, R, z1 - z0)
        hole = shapely.box(-.5, .05, .5, z1 - z0 - .04)
        m.plate("deck", q.difference(hole) if m.lod < 2 else q, (0, y, z0), (s, 0, 0), (0, 0, 1), .03, L["trim"], ENAMEL)
        if m.lod < 2:
            m.plate("light", hole, (0, y + s * .008, z0), (s, 0, 0), (0, 0, 1), .004, (.10, .13, .14), "lens")
    X2 = R + .085
    f0, f1 = lambda x: c0 - .17 + .10 * (x / X2) ** 2, lambda x: c1 + .17 - .10 * (x / X2) ** 2
    xs = np.unique(np.r_[-X2 + X2 * nx, X2 - X2 * nx])
    gx = xs[:, None] * np.ones(len(ts))
    gy = f0(gx) + ts * (f1(gx) - f0(gx))
    d = np.minimum(X2 - np.abs(gx), np.minimum(gy - f0(gx), f1(gx) - gy))
    gz = z1 + .024 * np.sqrt(np.clip(d / .010, 0, 1)) + .115 * np.sin(np.clip(d / .60, 0, 1) * np.pi / 2)
    m.sheetgrid("top", np.stack([gx, gy, gz], -1), felt * 1.06, both=False, size=.8)
    m.sheetgrid("top", np.stack([gx, gy, np.full(gx.shape, z1 - .001)], -1)[::-1], L["trim"] * .8, both=False, size=.8)
    if m.lod < 2:                                                             # the bell, with the rope to ring it
        y, z = c0 + .28, z1 + .145
        m.turned_("bell", None, [(0, .145), (.020, .142), (.045, .125), (.062, .085), (.075, .045), (.100, .008), (.104, 0), (.096, .0)], (0, y, z + .02), n=(24, 12, 0), sw="brass", col=BRASS)
        for x in (-.12, .12):
            m.box("bellframe", "black", (x, y, z + .06), (.008, .014, .10), .002)
        m.box("bellframe", "black", (0, y, z + .175), (.128, .014, .010), .002)
        m.tube("rope", [(.0, y + .02, z + .18), (.0, y + .9, z1 + .16)], .004, (5, 4, 0), None, (.5, .4, .28), "cloth")
        if m.lod == 0:
            for q in np.linspace(c0 + .8, c1 - .6, 4):                         # vents
                m.turned_("vent", None, [(0, .065), (.05, .058), (.075, .04), (.075, .032), (.045, .03), (.045, -.03)], (0, q, z1 + .13), n=(16, 8, 0), sw="black", col=(2, 1.9, 1.8))


def lamps(m, y0, y1):
    """opal globes under the ceiling, lit at night; far away two lit strips"""
    if m.lod == 2:
        q = np.array([y0 + .8, y1 - .6])
        V = np.array([[x, y, EAVE - .03] for y in q for x in (-.03, .03)])
        m.add("bulb", "lamp_glow", V, np.array([[0, 2, 1], [1, 2, 3]]), np.tile([0, 0, -1.], (4, 1)), steel_sheet.swatch("white", 4), (.9, .87, .78))
        return
    for q in np.linspace(y0 + .8, y1 - .6, 7):
        v, f = lathe([(.030, .0), (.034, -.012), (.052, -.030), (.056, -.052), (.045, -.080), (.0, -.096)], m.seg(16, 8, 0))
        V, F, N = m.fin(up(v), f, 80)
        m.add("bulb", "lamp_glow", V + [0, q, EAVE - .004], F, N, steel_sheet.swatch("white", len(V)), (1, .97, .88))


def under(m, y0, y1, trucks):
    """frame, wheels, brakes of pine that press on the rails"""
    xs = np.linspace(-HW + .02, HW - .02, m.seg(13, 7, 3))
    m.plate("floor", shapely.Polygon([(x, bow(x, y0, 1) + .015) for x in xs] + [(x, bow(x, y1, -1) - .015) for x in xs[::-1]]), (0, 0, FLOOR - .02), (1, 0, 0), (0, 1, 0), .04, DUSK * .55, "white")
    for x in (-.93, -.42, .42, .93):
        m.box("beam", "black", (x, (y0 + y1) / 2, FLOOR - .10), (.035, (y1 - y0) / 2 - .16, .065), .004, (.8, .8, .8))
    G, R = .5335, .279
    for t in trucks:
        for x in (-1, 1):
            if m.lod < 2:
                for y in (t - .66, t + .66):
                    wheel(m, x, y, G, R)
                m.box("truck", "black", (x * (G + .12), t, .34), (.022, .92, .050), .004, (.9, .9, .9))
                for y in (t - .66, t + .66):
                    m.box("axlebox", "black", (x * (G + .145), y, R), (.035, .075, .075), .010, (1.1, 1.1, 1.1))
                m.plank("trackbrake", (x * G, t, .075), (.04, .30, .055), 1, (.34, .26, .18))
                for y in (t - .22, t + .22):
                    m.box("brakearm", "black", (x * G, y, .23), (.012, .025, .11), .003)
            else:
                m.box("truck", "black", (x * G, t, R * .9), (.06, .92, R * .85), 0, (.7, .7, .7))
        for y in (t - .66, t + .66) if m.lod < 2 else ():
            m.tube("axle", [(-G - .1, y, R), (G + .1, y, R)], .035, (8, 6, 0), None, (.35, .33, .32), "rusty")
    if m.lod < 2:
        m.box("gripframe", "black", (0, trucks[0], .30), (.09, .42, .035), .004)
        m.plate("gripblade", shapely.box(-.14, .015, .14, .32), (0, trucks[0], 0), (0, 1, 0), (0, 0, 1), .014, (.45, .44, .42), "steel")


def wheel(m, x, y, G, R):
    pr = [(.03, .060), (.06, .055), (.07, .02), (R - .055, .016), (R - .035, .045), (R, .045), (R + .002, -.030), (R + .026, -.036), (R + .026, -.055), (R - .04, -.055), (R - .055, -.02), (.05, -.02)]
    v, f = lathe(pr, m.seg(28, 14, 0))                                         # turned about y; tread outside, flange inside
    v = np.stack([x * v[:, 1], v[:, 0], v[:, 2]], 1)
    V, F, N = m.fin(v, f, 35)
    m.mesh("wheel", None, V + [x * G, y, R], F, N, .5, (.40, .35, .33), "rusty")


def ends(m, y, s):
    """coupling iron and a fender in front of the wheels"""
    m.box("bumper", "black", (0, y + s * .02, .52), (.42, .05, .05), .010, (1.2, 1.2, 1.2))
    m.box("drawbar", "black", (0, y - s * .06, .47), (.05, .10, .03), .008, (1, 1, 1)) if m.lod < 2 else None
    m.plank("fender", (0, y + s * .42, .20), (.72, .018, .085), 0, DUSK * 1.25)
    for x in (-.5, .5):
        m.box("fenderarm", "black", (x, y + s * .42, .40), (.018, .014, .14), .002) if m.lod < 2 else None


def platform(m, y0, y1):
    """behind the salon: open at the sides, a rounded dash, the conductor's brake"""
    L = m.k["L"]
    for x in (-1, 1):
        for y in (y1 - .30,):
            m.tube("pole", [(x * .985, y, FLOOR - .02), (x * .985, y, EAVE - .04)], .0185, (12, 7, 4), None, BRASS, "brass")
        for z, w in ((.385, .125),):
            m.plank("step", (x * 1.10, (y0 + y1) / 2 - .06, z), (w, (y1 - y0) / 2 - .20, .016), 1, DUSK * 1.25)
            m.box("bracket", "black", (x * 1.02, (y0 + y1) / 2, .47), (.012, .20, .10), .002)
    if m.lod < 2:
        m.tube("staff", [(.55, y1 - .22, FLOOR), (.55, y1 - .22, 1.72)], .019, (10, 6, 0), None, (.6, .6, .62), "steel")
        m.tube("crank", [(.55, y1 - .22, 1.72), (.55, y1 - .22, 1.75), (.39, y1 - .25, 1.76), (.36, y1 - .25, 1.76), (.355, y1 - .25, 1.86)], .013, (8, 5, 0), None, BRASS, "brass")


def cable_car(m, v):
    k = cs.LIVERY[m.k["paint"]]
    tone = 1.12                                                               # the neutral coat of the sheet is a little darker than white
    m.k["L"] = {q: lin(k[q]) * tone for q in ("body", "trim", "sash")}
    if m.k["both"]:                                                           # open, closed, open: 9.2 m
        y0, y1, a, b = -4.52, 4.52, -1.62, 1.62
        under(m, y0, y1, (-2.75, 2.75))
        lamps(m, y0, y1)
        roof(m, y0 - .10, y1 + .10, y0 + .75, y1 - .75)
        salon(m, a, b, 5)
        for s, p, q in ((1, y0, a), (-1, b, y1)):
            benches(m, p, q, s)
        dash(m, y0, 1)
        dash(m, y1, -1)
        ends(m, y0, 1), ends(m, y1, -1)
    else:                                                                     # 8.4 m
        y0, y1, a, b = -4.10, 4.10, -.42, 2.98
        under(m, y0, y1, (-1.95, 1.95))                                         # both trucks stand on a turntable
        lamps(m, y0, y1)
        roof(m, y0 - .10, y1 + .06, y0 + .72, y1 - .70)
        salon(m, a, b, 5)
        benches(m, y0, a, 1)
        platform(m, b, y1)
        dash(m, y0, 1)
        dash(m, y1, -1, "rear", lamp=False, glass=False)
        ends(m, y0, 1), ends(m, y1, -1)


def cable_table(m, v):
    """turntable: planks in an iron ring, rails and the slot of the cable across; lies a finger high on the street"""
    R, z, n = 3.15, .006, m.seg(72, 36, 20)
    c = shapely.Point(0, 0).buffer(R - .07, quad_segs=n // 4)
    w = m.seg(.19, .38, 6.)
    for i, y in enumerate(np.arange(-R, R, w)):
        q = shapely.box(-R, y + (.004 if m.lod == 0 else 0), R, y + w - (.004 if m.lod == 0 else 0)).intersection(c)
        if not q.is_empty:
            m.plate("deck", q, (0, 0, z), (1, 0, 0), (0, 1, 0), .012, np.array([.52, .50, .47]) * m.rng.uniform(.8, 1.12), None, "wood", .9)
    m.plate("under", c, (0, 0, .002), (1, 0, 0), (0, 1, 0), .004, (.03, .03, .03), "white")
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring_ = shapely.Polygon(np.stack([np.cos(a), np.sin(a)], 1) * R, [np.stack([np.cos(a), np.sin(a)], 1) * (R - .07)])
    m.plate("rim", ring_, (0, 0, z + .001), (1, 0, 0), (0, 1, 0), .016, (.30, .27, .25), "rusty")
    for x, h, col, sw in ((-.533, .035, (.95, .95, .95), "steel"), (.533, .035, (.95, .95, .95), "steel"), (-.05, .032, (.5, .48, .46), "steel"), (.05, .032, (.5, .48, .46), "steel"), (0, .012, (.02, .02, .02), "white")):
        m.box("rail", sw, (x, 0, z + .004), (h, R - .08, .006), .001, col)


LOOKS = [dict(paint=0, both=0), dict(paint=1, both=0), dict(paint=2, both=0), dict(paint=3, both=1)]


def build(v, lod):
    m = Car({"seed": 900 + v, "h": 3., "lean": 0., **LOOKS[v]}, lod)
    m.lean, m.bow = np.zeros(2), np.zeros(2)
    cable_car(m, v)
    return m


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for v in [int(q) for q in sys.argv[2:]] or range(len(LOOKS)):
        r = []
        for l in (0, 1, 2):
            info = build(v, l).save(out / f"cable_car.v{v}.l{l}.npz")
            r.append(sum(n for n, _ in info.values()))
            if l == 0:
                top = {k: n for k, (n, _) in sorted(info.items(), key=lambda t: -t[1][0])[:12]}
        print("cable_car", v, r, top, flush=True)
    for l in (0, 1, 2):
        m = Car({"seed": 950, "h": 3., "lean": 0., "paint": 0}, l)
        m.lean, m.bow = np.zeros(2), np.zeros(2)
        cable_table(m, 0)
        print("cable_table", l, m.save(out / f"cable_table.v0.l{l}.npz"))

"""Parts of classical buildings one can walk up to: rusticated walls, fluted columns, windows with frames, balustrades, carved and gilt ornament.

Works like lkit.LM. A front is drawn as if it looked to -Y (u = x to the right, d = out of the wall) and put in its place with `with B.put(x, y, angle, flip)`.
Carving comes from reliefs.py (`carve`): its faces keep the normal of the wall, the normal map holds the whole shape, the mesh gives outline and parallax.
"""
from contextlib import contextmanager
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa
import lkit
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

Lib.T |= dict(ashlar=3.2, rain=3.2, relief=1.0, gilt=1.0, stucco=1.6, stucco_rain=3.2, tiles=1.0, castro=1.0)
_REL = SCRATCH / "work/landmarks/reliefs.npz"
_rel = {}


def rel(name):
    if not _rel:
        z = np.load(_REL)
        for k in z.files:
            _rel[k] = z[k]
    return tuple(_rel[f"{name}_{k}"] for k in "vfus")


def rooms_mat():
    m = sheet_mat("lm_rooms_windows", 1.0, emissive=True, base="rooms")
    bsdf(m).inputs["IOR"].default_value = 2.0  # two panes and the curtain of the sky in them, as src/world/landmarks.ts sets it
    return m


class Rooms:
    """cells of the sheet `rooms`: 12 x 6, rows 0 to 2 lit. blinds: the share with a pale blind; -1 for shops, -2 for a foyer"""

    PALE = ((0, 1), (1, 1), (0, 2), (6, 2), (7, 2), (7, 0), (0, 1), (1, 1), (4, 1), (11, 1), (8, 2), (2, 1))  # with a light blind or curtain

    OPEN = tuple((c, 0) for c in (0, 1, 3, 6, 8, 9, 10)) + tuple((c, 1) for c in (3, 5, 6, 8, 9)) + tuple((c, 2) for c in (1, 3, 9, 10))  # nothing hangs before them: shops

    FOYER = ((6, 0), (8, 0), (5, 1), (8, 1), (3, 2))  # one tone, for a hall behind many panes

    def __init__(self, seed, lit=.4, blinds=0.0):
        self.r, self.lit, self.blinds = random.Random(seed), lit, blinds

    def __call__(self, lit=None, col=None, w=1.0, top=0.0, bottom=1.0):
        c = self.r.randrange(12) if col is None else col
        row = self.r.randrange(3)
        if col is None and self.blinds < 0:
            c, row = self.r.choice(self.OPEN if self.blinds > -2 else self.FOYER)
        elif col is None and self.blinds and self.r.random() < self.blinds:
            c, row = self.r.choice(self.PALE)
        row += 0 if self.r.random() < (self.lit if lit is None else lit) else 3
        k = 170 / 2048
        kh = 341 / 2048
        a, b = c * k + .0012, (c + 1) * k - .0012
        m = (a + b) / 2
        a, b = m + (a - m) * w, m + (b - m) * w
        t, u = 1 - (row + top) * kh - .0012, 1 - (row + bottom) * kh + .0012
        return [(a, u), (b, u), (b, t), (a, t)]


class Hall:
    """rooms with depth behind the glass (lkit.room_mat). One room lies behind several panes: `uv` gives the corners of a pane between u0 and u1, z0 and z1 for the room whose
    middle is at `u` along the wall and whose floor is at `z`; `key`: panes with the same key look into the same room."""

    def __init__(self, name, size, layers, power=1.5, lit=1.0, seed=1, warm=(0, 1, 2)):
        self.name, self.size, self.layers, self.power, self.lit, self.warm = name, size, layers, power, lit, warm
        self.r, self.of = random.Random(seed), {}

    def mat(self):
        return room_mat(self.name, self.size, self.layers, self.power)

    def uv(self, key, u0, u1, z0, z1, u, z, lit=None, look=None):
        if key not in self.of:
            r = self.r
            self.of[key] = (r.randrange(len(self.layers)) if look is None else look) + 4 * (r.random() < (self.lit if lit is None else lit)) + 8 * r.randrange(2) + 16 * r.choice(self.warm)
        W, H, _ = self.size
        k = self.of[key]
        a, b = (k + min(.998, max(.002, (q - u) / W + .5)) for q in (u0, u1))
        c, d = ((q - z) / H for q in (z0, z1))
        return [(a, c), (b, c), (b, d), (a, d)]

    def pane(self, B, w, u0, u1, z0, z1, d, key, u, z, **k):
        w.rect(u0, u1, z0, z1, self.mat(), d, self.uv(key, u0, u1, z0, z1, u, z, **k))


class Lobby(Hall):
    """One of the halls of halls.py (`names`: up to four) behind a whole front: wide fronts show it again and again, every other time turned round. `day`: how much of its light burns by
    day. Rooms are as high as `size` says, glass above that looks at the storey over it."""
    NAMES = ("oak", "granite", "white", "club", "foyer", "nave", "hotel", "museum")

    def __init__(self, slot, size, names, power=1.6, day=.3, warm=(0,), seed=1, lit=1.0):
        super().__init__(slot, size, [2 * self.NAMES.index(n) for n in names], power, lit, seed, warm)
        self.day = day

    def mat(self):
        return room_mat(self.name, self.size, self.layers, self.power, halls="tex/halls.bin", day=self.day)

    def front(self, u, z, key=0, z0=0.0, L=None, look=None):
        """uv of a pane (a, b, c, d) in a front whose room 0 begins at u = 0: `L` its length, the rooms are spread evenly over it"""
        W, H, _ = self.size
        a, b, c, d = *u, *z
        W1 = L / max(1, math.ceil(L / W - .1)) if L else W
        i = int(((a + b) / 2) // W1)
        k = max(0, int(((c + d) / 2 - z0) // H))
        return self.uv((key, i, k), a, b, c, d, (i + .5) * W1, z0 + k * H, look=look)


class Store:
    """the room behind one shop front: `u` its middle along the wall, `z` its floor. By its name, or one of the eight by the key."""
    HALLS = (Hall("lm_shops_rooms_windows", (6.4, 4.0, 7.5), (92, 96, 98, 106), 1.7, 1.0, 7, (0, 1, 2)), Hall("lm_shops2_rooms_windows", (6.4, 4.0, 7.5), (100, 110, 72, 86), 1.7, 1.0, 8, (0, 1, 2)))
    # 0: books, flowers, pots and lamps, shelves; 1: optician, wine, coffee, pictures
    OF = {"OPTICIAN": 4, "WATCHES": 4, "CAMERAS": 4, "FLORIST": 1, "COURT FLORIST": 1, "TEA ROOM": 6, "THE SMALL TEA ROOM": 6, "STATIONERS": 0, "UNION PENS": 0, "RECORDS": 0, "TOY TRAINS": 0, "LUGGAGE": 3, "SHOEMAKER": 3,
          "LEATHER GOODS": 3, "HATTER": 2, "UMBRELLAS": 2, "PERFUMES": 5, "CABLE CAR CANDIES": 5}

    def __init__(self, key, u, z, name=None, lit=None, hall=None):
        """`hall`: another set of rooms than the shops, its first picture"""
        k = self.OF.get(name)
        k = random.Random(repr(key)).randrange(8) if k is None else k
        self.hall, self.look, self.key, self.u, self.z, self.lit = hall or self.HALLS[k // 4], 0 if hall else k % 4, key, u, z, lit

    def mat(self):
        return self.hall.mat()

    def uv(self, a, b, z0, z1, storey=0):
        W, H, _ = self.hall.size
        n = round(((a + b) / 2 - self.u) / W)       # a wide shop goes on in the next room
        return self.hall.uv((self.key, storey, n), a, b, z0, z1, self.u + n * W, max(self.z, z1 - H), self.lit, self.look)

    def panes(self, B, w, a, b, z0, z1, d):
        """glass alone; higher than a room is, it has two storeys behind it"""
        H = self.hall.size[1]
        if z1 - z0 > H + .5:
            m = z0 + H - .2
            with B.paint(raw("#2a2826"), 0):
                w.rect(a, b, m, m + .26, plain("lm_dark", "#ffffff", .8, 0), d)
            w.rect(a, b, m + .26, z1, self.mat(), d, self.uv(a, b, m + .26, z1, 1))
            z1 = m
        w.rect(a, b, z0, z1, self.mat(), d, self.uv(a, b, z0, z1))


def polished(name, rough=.12, base="granite"):
    """stone ground and polished until it mirrors: the picture of a sheet, but no hammered surface"""
    n = f"lm_polished_{name}"
    if n in MATS and SLOTS.get(n) and SLOTS[n].name in bpy.data.materials:
        return SLOTS[n]
    from lkit import _tinted
    m = slot(n, image=TEX / f"{base}_c.webp", rough=rough)
    m["tile"] = Lib.T[base]
    MATS[n] = dict(base=base, polished=rough)
    return _tinted(m)


def slabs(B, w, u0, u1, z0, z1, du, dz, mat, d=0.0, gap=.008, joint="#1a1613", start=0):
    """a wall of slabs about `du` by `dz`, each with a shade of its own, open joints between them"""
    nu, nz = max(1, round((u1 - u0) / du)), max(1, round((z1 - z0) / dz))
    v, B.vary = B.vary, 0
    t, B.tint = B.tint, col(joint)
    w.rect(u0, u1, z0, z1, plain("lm_dark", "#ffffff", .8, 0), d - .02)
    B.tint, B.vary = t, v or .05
    for i in range(nu):
        for j in range(nz):
            a, b = u0 + (u1 - u0) * i / nu, u0 + (u1 - u0) * (i + 1) / nu
            c, e = z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz
            w.rect(a + (gap / 2 if i else 0), b - (gap / 2 if i < nu - 1 else 0), c + gap / 2, e - (gap / 2 if j < nz - 1 else 0), mat, d)
    B.vary = v


def glass_wall(B, w, hall, u0, u1, z0, z1, n, metal, tint, doors=(), rails=(), key=0, d=0.0, bar=.06, deep=.14, L=None, dh=2.7, fine=True, look=None, off=0.0):
    """Tall glass before a hall: `n` panes from u0 to u1, posts between them, rails at the heights `rails`; `doors`: panes that are a pair of leaves with a light over them.
    The hall runs through behind all of it: `L`, its length along the wall, `off`: where u = 0 of this piece lies in it."""
    zs = [z0, *sorted(r for r in rails if z0 < r < z1), z1]
    F = lambda a, b, c, e: hall.front((a + off, b + off), (c, e), key, z0, L or (u1 - u0), look=look)
    t, v, B.vary = B.tint, B.vary, 0
    p = (u1 - u0) / n
    for j in range(n):
        a, b = u0 + p * j, u0 + p * (j + 1)
        B.tint = (1, 1, 1)
        cut = sorted({*zs, z0 + dh}) if j in doors else zs
        for c, e in zip(cut, cut[1:]):
            w.rect(a, b, c, e, hall.mat(), d, F(a, b, c, e))
        B.tint = tint
        if j in doors:
            m = (a + b) / 2
            w.slab(a, b, z0 + dh, z0 + dh + .09, d, d + deep, metal, "FTB")
            w.slab(a, b, z0, z0 + .02, d, d + .2, metal, "FT")
            for q0, q1, s in ((a + bar / 2, m - .004, 1), (m + .004, b - bar / 2, -1)):
                for g in ((q0, q0 + .07, z0 + .02, z0 + dh), (q1 - .07, q1, z0 + .02, z0 + dh), (q0 + .07, q1 - .07, z0 + dh - .09, z0 + dh), (q0 + .07, q1 - .07, z0 + .02, z0 + .24)):
                    w.slab(*g, d, d + .05, metal, "FLRTB")
                h = q1 - .16 if s > 0 else q0 + .16
                B.cyl(w.P(h, z0 + .75, d + .13), w.P(h, z0 + 1.75, d + .13), .017, .017, metal, 8, True, True)
                for z in (.85, 1.65):
                    B.cyl(w.P(h, z0 + z, d + .05), w.P(h, z0 + z, d + .13), .011, .011, metal, 6)
    B.tint = tint
    for j in range(n + 1):
        u = u0 + p * j
        w.slab(max(u0, u - bar / 2), min(u1, u + bar / 2), z0, z1, d, d + deep, metal, "FLR")
    for z in zs[1:-1]:
        w.slab(u0, u1, z - bar / 2, z + bar / 2, d, d + deep * .8, metal, "FTB")
    w.slab(u0, u1, z0, z0 + .08, d, d + deep * .8, metal, "FT")
    B.tint, B.vary = t, v


class CM(LM):
    still = False  # True: clocks show a time, for pictures from Blender

    def __init__(self, name):
        super().__init__(name)
        self.nn = []  # per face: a fixed normal, or None
        self.fine = True  # False: the middle form, for 110 m and more: no carving, no flutes, no joints

    def thin(self, p, eps=.055):
        """the points of a profile that matter from 95 m on"""
        if self.fine or len(p) < 3:
            return p
        (ax, ay), (bx, by) = p[0][:2], p[-1][:2]
        L = math.hypot(bx - ax, by - ay)
        D = [abs((q[0] - ax) * (by - ay) - (q[1] - ay) * (bx - ax)) / L if L > 1e-6 else math.hypot(q[0] - ax, q[1] - ay) for q in p]
        i = max(range(1, len(p) - 1), key=D.__getitem__)
        return [p[0], p[-1]] if D[i] < eps else self.thin(p[:i + 1], eps)[:-1] + self.thin(p[i:], eps)

    def band(self, path, prof, *a, **k):
        return super().band(path, self.thin(list(prof)), *a, **k)

    # the middle form takes rounder things with fewer sides
    def lathe(self, prof, mat, seg=16, *a, **k):
        if not self.fine:
            seg = max(4, round(seg * .6))
            prof = self.thin(list(prof))
        return super().lathe(prof, mat, seg, *a, **k)

    def tube(self, path, radius, mat, seg=8, *a, **k):
        if not self.fine:
            seg = max(3, seg // 2)
            if len(path) > 4 and not isinstance(radius, (list, tuple, np.ndarray)):
                path = list(path[:-1:2]) + [path[-1]]
        return super().tube(path, radius, mat, seg, *a, **k)

    def raw(self, verts, faces, uvs, mat, islands=None, normal=None):
        n = len(self.f)
        r = super().raw(verts, faces, uvs, mat, islands)
        if normal is not None:
            normal = tuple((self.at.to_3x3().inverted().transposed() @ Vector(normal)).normalized())
        self.nn += [normal] * (len(self.f) - n)
        return r

    @contextmanager
    def put(self, x=0.0, y=0.0, angle=0.0, z=0.0, flip=False):
        """angle in degrees, counter-clockwise from above; flip mirrors x first"""
        was = self.at
        self.at = was @ Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(angle), 4, "Z") @ (Matrix.Diagonal((-1, 1, 1, 1)) if flip else Matrix.Identity(4))
        yield
        self.at = was

    @contextmanager
    def paint(self, tint, vary=None):
        a, b = self.tint, self.vary
        self.tint = tint
        if vary is not None:
            self.vary = vary
        yield
        self.tint, self.vary = a, b

    # ---------------- carving
    def carve(self, w, cell, u, z, width=None, d=0.0, depth=1.0, height=None, flip=False, mat=None):
        """a carved cell on the wall w, middle of its foot at (u, z)"""
        if not self.fine:
            rel(cell)
            if cell not in ("rail", "crest", "bull", "tympanum", "giant") and f"{cell}_lo_v" not in _rel:
                return self.lozenge(w, cell, u, z, width, d, height) if rel(cell)[3][2] else self.plate(w, cell, u, z, width, d, height, flip, mat)
            cell += "_lo" if f"{cell}_lo_v" in _rel else ""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        kz = height / s[1] if height else k
        g = -1 if flip else 1
        V = [w.P(u + g * (p[0] - s[0] / 2) * k, z + p[1] * kz, d + .002 + p[2] * k * depth) for p in v.tolist()]
        t = t.tolist()
        F = [(q if not flip else q[::-1]) for q in f.tolist()]
        self.raw(V, F, [[t[i] for i in q] for q in F], mat or (M.gilt if s[2] else M.relief), normal=(w.n.x, w.n.y, 0) if hasattr(w, "n") else None)

    def lozenge(self, w, cell, u, z, width=None, d=0.0, height=None):
        """a gilt flower far away: four corners round its middle"""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        a, b = s[0] * k * .40, (height or s[1] * k) * (.44 if s[1] > 1.6 * s[0] else .40)
        zc = z + (height or s[1] * k) / 2
        c = t.mean(0)
        q = [(c[0], c[1] - .004), (c[0] + .004, c[1]), (c[0], c[1] + .004), (c[0] - .004, c[1])]
        self.raw([w.P(u, zc - b, d + .02), w.P(u + a, zc, d + .02), w.P(u, zc + b, d + .02), w.P(u - a, zc, d + .02)], [[0, 1, 2, 3]], [q], M.gilt)

    def plate(self, w, cell, u, z, width=None, d=0.0, height=None, flip=False, mat=None):
        """the same as a flat plate, for what is high up"""
        v, f, t, s = rel(cell)
        k = (width or s[0]) / s[0]
        kz = height / s[1] if height else k
        i, j = int(np.argmin(v[:, 0])), int(np.argmax(v[:, 0]))
        a, b = int(np.argmin(v[:, 1])), int(np.argmax(v[:, 1]))
        ux = (t[j, 0] - t[i, 0]) / (v[j, 0] - v[i, 0])
        uy = (t[b, 1] - t[a, 1]) / (v[b, 1] - v[a, 1])
        U0, V0 = t[i, 0] - v[i, 0] * ux, t[a, 1] - v[a, 1] * uy
        q = [(U0, V0), (U0 + s[0] * ux, V0), (U0 + s[0] * ux, V0 + s[1] * uy), (U0, V0 + s[1] * uy)]
        if flip:
            q = [q[1], q[0], q[3], q[2]]
        w.rect(u - s[0] * k / 2, u + s[0] * k / 2, z, z + s[1] * kz, mat or (M.gilt if s[2] else M.relief), d + .004, q)

    # ---------------- columns, in local coordinates
    def shaft(self, x, y, z0, z1, r0, r1, mat, fl=20, a0=0.0, a1=360.0, rings=3, fine=False, deep=.17):
        """fluted, with entasis; angles counter-clockwise from +x (270 = to the front)"""
        if not self.fine:
            return self.lathe([(r0, z0), (r0 * .985 + r1 * .015, z0 + (z1 - z0) * .3), (r1, z1)], mat, max(5, round(16 * (a1 - a0) / 360)), (x, y, 0), a0, a1)
        n = max(1, round(fl * (a1 - a0) / 360))
        st = [(0, 0), (.3, 1), (.7, 1)] if fine else [(0, 0), (.5, 1)]
        ang = [(a0 + (i + s) * (a1 - a0) / n, k) for i in range(n) for s, k in st] + [(a1, 0)]
        w = math.pi * 2 * r0 / fl * deep
        T = [0, .02, *[.02 + .96 * (i + 1) / rings for i in range(rings)], 1] if fine else [i / rings for i in range(rings + 1)]
        V, F, U = [], [], []
        for j, t in enumerate(T):
            r = r0 - (r0 - r1) * t ** 1.7
            g = w * r / r0 * (0 if fine and j in (0, len(T) - 1) else 1)
            for a, k in ang:
                q = math.radians(a)
                V.append((x + (r - g * k) * math.cos(q), y + (r - g * k) * math.sin(q), z0 + (z1 - z0) * t))
        m = len(ang)
        for j in range(len(T) - 1):
            for i in range(m - 1):
                F.append([j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i])
                za, zb = z0 + (z1 - z0) * T[j], z0 + (z1 - z0) * T[j + 1]
                ua, ub = math.radians(ang[i][0]) * r0, math.radians(ang[i + 1][0]) * r0
                U.append([(ua, za), (ub, za), (ub, zb), (ua, zb)])
        self.raw(V, F, U, mat)

    def doric(self, x, y, z0, h, r, mat, half=False, fl=20, seg=20, fine=False, k=.84, arc=None, base=True, plinth=True):
        """column on an attic base with an echinus and abacus; half: only its front half is there"""
        a0, a1 = (180.0, 360.0) if half else (0.0, 360.0)
        a0, a1 = arc or (a0, a1)
        if not self.fine:
            rt = r * k
            self.box((x, y + (r * .35 if half else 0), z0 + r * .13), (r * 2.76, r * (2.76 if not half else 2.06), r * .26), mat, faces="xXyZ") if base and plinth else None
            p = ([(r * 1.33, r * .26), (r, r * .82)] if base else [(r, 0)]) + [(rt, h - r * .6), (rt * 1.42, h - r * .24)]
            super().lathe(p, mat, max(5, round(12 * (a1 - a0) / 360)), (x, y, z0), a0, a1)
            o = rt * 1.55
            self.box((x, y if not half else y + (r * .35 - o) / 2, z0 + h - r * .12), (o * 2, o * 2 if not half else o + r * .35, r * .24), mat, faces="xXyYz" if not half else "xXyz")
            return
        s = max(6, round(seg * (a1 - a0) / 360))
        L = lambda p, q=s: self.lathe(p, mat, q, (x, y, z0), a0, a1)
        b = r * .72 if base else 0
        if base:
            if plinth:
                self.box((x, y + (r * .35 if half else 0), z0 + r * .13), (r * 2.76, r * (2.76 if not half else 2.06), r * .26), mat, faces="xXyYZ" if not half else "xXyZ")
            L([(r * 1.30, r * .26), (r * 1.38, r * .34), (r * 1.36, r * .44), (r * 1.26, r * .50), (r * 1.17, r * .53), (r * 1.14, r * .60), (r * 1.21, r * .64), (r * 1.20, r * .70), (r * 1.08, r * .74), (r * 1.0, r * .86)] if fine else
              [(r * 1.33, r * .26), (r * 1.36, r * .44), (r * 1.15, r * .54), (r * 1.21, r * .67), (r * 1.0, r * .86)])
            b = r * .86
        t = h - r * .92
        rt = r * k
        self.shaft(x, y, z0 + b, z0 + t, r, rt, mat, fl, a0, a1, 2, fine)
        L([(rt, t), (rt * 1.09, t + r * .04), (rt * 1.09, t + r * .09), (rt, t + r * .12), (rt, t + r * .34), (rt * 1.10, t + r * .37), (rt * 1.10, t + r * .42), (rt * 1.20, t + r * .48), (rt * 1.40, t + r * .62), (rt * 1.44, t + r * .68)] if fine else [(rt * 1.08, t), (rt * 1.02, t + r * .12), (rt, t + r * .34), (rt * 1.12, t + r * .40), (rt * 1.42, t + r * .68)])
        o = rt * 1.5
        yb = y + (r * .35 if half else 0)
        dy = o * 2 if not half else o + r * .35
        ym = y if not half else y + (r * .35 - o) / 2
        self.box((x, ym, z0 + t + r * .75), (o * 2, dy, r * .15), mat, faces="xXyYz" if not half else "xXyz")
        self.box((x, ym - (.0 if not half else r * .03), z0 + t + r * .87), (o * 2 + r * .12, dy + r * .06, r * .10), mat, faces="xXyYz" if not half else "xXyz")

    def baluster(self, x, y, z0, h, r, mat, seg=6):
        if not self.fine:
            return super().lathe([(.78 * r, 0), (.62 * r, h)], mat, 3, (x, y, z0), phase=90)
        p = [(.62, 0), (.62, .07), (.50, .10), (.92, .27), (1.0, .36), (.48, .66), (.40, .80), (.62, .86), (.62, 1.0)] if seg > 5 else [(.60, 0), (1.0, .33), (.42, .74), (.62, 1.0)]
        self.lathe([(a * r, b * h) for a, b in p], mat, seg, (x, y, z0), phase=45)

    def balustrade(self, w, u0, u1, z0, h, mat, n=None, r=.10, d=0.0, posts=(.28, .28), seg=6, t=.34, rail=.17):
        """plinth, balusters and a rail along the wall line; t = thickness, the middle at d"""
        w.slab(u0, u1, z0, z0 + rail, d - t / 2, d + t / 2, mat, "FLRT")
        w.rect(u0, u1, z0 + h - rail, z0 + h, mat, d + t / 2 + .04)
        w.slab(u0, u1, z0 + h - rail, z0 + h, d - t / 2 - .04, d + t / 2 + .04, mat, "LRTB")
        a, b = u0 + posts[0], u1 - posts[1]
        for p, q in ((u0, a), (b, u1)):
            if q - p > .01:
                w.slab(p, q, z0 + rail, z0 + h - rail, d - t / 2 + .02, d + t / 2 - .02, mat, "FLR")
        n = n or max(1, int((b - a) / (r * 2.6)))
        for i in range(n):
            q = w.P(a + (b - a) * (i + .5) / n, 0, d)
            self.baluster(q[0], q[1], z0 + rail, h - 2 * rail, r, mat, seg)

    # ---------------- walls
    def rustic(self, w, u0, u1, z0, z1, mat, holes=(), n=9, gap=.05, deep=.05, d=0.0, top=False, vert=0.0, fill=False):
        """blocks in n courses with sunk joints; holes = (ua, ub, za, zb); top: rain marks on the uppermost course
        vert: length of a block, joints between them; fill: a hole that ends within a course leaves the rest of that course standing"""
        H = (z1 - z0) / n
        for q in holes if fill and self.fine else ():
            for a, b in ((q[2] - (q[2] - z0) % H, q[2]), (q[3], q[3] + (z0 - q[3]) % H)):
                if z0 - 1e-3 < a and b < z1 + 1e-3 and .02 < b - a < H - .02:
                    w.rect(q[0], q[1], a, b, mat, d)
        for i in range(n):
            a, b = z0 + H * i, z0 + H * (i + 1)
            cut = sorted((q[0], q[1]) for q in holes if q[2] < b - .02 and q[3] > a + .02)
            runs, x = [], u0
            for p, q in cut:
                if p > x + 1e-3:
                    runs.append((x, p))
                x = max(x, q)
            if u1 > x + 1e-3:
                runs.append((x, u1))
            for p, q in runs:
                c = gap * .5
                bl = [(p, q)]
                if vert and self.fine and q - p > vert * 1.2:
                    k = max(1, round((q - p) / vert))
                    s = (q - p) / k
                    o = s / 2 if i % 2 else 0
                    e = [p] + [p + o + s * j for j in range(0 if o else 1, k)] + [q]
                    e = [v for j, v in enumerate(e) if j == 0 or v - e[j - 1] > .05]
                    bl = list(zip(e, e[1:]))
                tone = self.tint
                for j, (s, t) in enumerate(bl):
                    kk = 1 + self.rng.uniform(-.09, .06)
                    self.tint = tuple(v * kk for v in tone)
                    l, r = (0 if j == 0 else c), (0 if j == len(bl) - 1 else c)
                    e = b - c if self.fine else b
                    if top and i == n - 1:
                        rain_band(self, w, s + l, t - r, e, H - 2 * c, d)
                    else:
                        w.rect(s + l, t - r, a + c, e, mat, d)
                    P = w.P
                    lo, hi = a + c, b - c
                    uv = [(s, 0), (t, 0), (t, .06), (s, .06)]
                    self.raw([P(s, a, d - deep), P(t, a, d - deep), P(t - r, lo, d), P(s + l, lo, d)], [[0, 1, 2, 3]], [uv], mat)
                    if not self.fine:
                        continue
                    self.raw([P(s + l, hi, d), P(t - r, hi, d), P(t, b, d - deep), P(s, b, d - deep)], [[0, 1, 2, 3]], [uv], mat)
                    if r:
                        self.raw([P(t - r, lo, d), P(t, a, d - deep), P(t, b, d - deep), P(t - r, hi, d)], [[0, 1, 2, 3]], [[(0, a), (.06, a), (.06, b), (0, b)]], mat)
                    if l:
                        self.raw([P(s, a, d - deep), P(s + l, lo, d), P(s + l, hi, d), P(s, b, d - deep)], [[0, 1, 2, 3]], [[(0, a), (.06, a), (.06, b), (0, b)]], mat)
                self.tint = tone

    def plinth(self, w, u0, u1, z0, zs, d, mat, L=2.0, back=0.0, ends=""):
        """plain base of big blocks in rows zs (from z0 up), each block its own tone; more rows near the ground take the dirt of the street
        back: depth of its top, ends: "L", "R" for an end that is seen; without them a base that stands out of its wall is open behind"""
        z = z0
        if back and self.fine:
            w.slab(u0, u1, z0, zs[-1], d - back, d, mat, "T" + ends)
        for r, zt in enumerate(zs if self.fine else zs[-1:]):
            k = max(1, round((u1 - u0) / L)) if self.fine else 1
            s = (u1 - u0) / k
            t = self.tint
            for i in range(k):
                self.tint = tuple(v * (1 + self.rng.uniform(-.07, .05)) for v in t)
                w.rect(u0 + s * i, u0 + s * (i + 1), z, zt, mat, d)
            self.tint = t
            z = zt

    def voussoirs(self, w, c, half, z0, z1, mat, n=7, d=0.0, out=.05, key=.09, splay=.34, gap=.045):
        """flat arch over an opening of 2 x half: wedge blocks standing out of the wall, the keystone further"""
        if not self.fine:
            n = 3
            key = .16
        W = lambda i, t: c + (i / n - .5) * 2 * (half + .06 + splay * t * half * 1.15)
        for i in range(n):
            k = i == n // 2
            e = d + (key if k else out)
            hi = z1 + (.0 if not k else .06)
            lo = z0 - (0 if not k else .10)
            a, b = W(i, 0) + gap / 2, W(i + 1, 0) - gap / 2
            p, q = W(i, 1) + gap / 2, W(i + 1, 1) - gap / 2
            P = w.P
            self.raw([P(a, lo, e), P(b, lo, e), P(q, hi, e), P(p, hi, e)], [[0, 1, 2, 3]], [[(a, lo), (b, lo), (q, hi), (p, hi)]], mat)
            if not self.fine and not k:
                continue
            bk = d - .03
            for (x0, y0), (x1, y1) in (((b, lo), (q, hi)), ((p, hi), (a, lo)), ((a, lo), (b, lo)), ((q, hi), (p, hi))):
                self.raw([P(x0, y0, e), P(x0, y0, bk), P(x1, y1, bk), P(x1, y1, e)], [[0, 1, 2, 3]], [[(0, y0 + x0), (.1, y0 + x0), (.1, y1 + x1), (0, y1 + x1)]], mat)

    def surround(self, w, u0, u1, z0, z1, mat, b=.22, out=.07, sill=.14, d=0.0, ears=0.0, head=0.0, foot=True, two=True):
        """moulded frame round an opening: two steps; a sill on it; head = height of a small cornice above"""
        if not self.fine:
            two = False
            for a in ((u0 - b, u0, z0, z1 + b), (u1, u1 + b, z0, z1 + b), (u0, u1, z1, z1 + b)):
                w.rect(*a, mat, d + out)
            if sill:
                w.slab(u0 - b - .06, u1 + b + .06, z0 - sill, z0, d, d + out + .13, mat, "FTB")
            if head:
                w.slab(u0 - b - .15, u1 + b + .15, z1 + b, z1 + b + head, d, d + .2, mat, "FTBLR")
            return
        for q, e0, e1 in ((b, 0, out * .62), (b * .45, out * .62, out)) if two else ((b, 0, out),):
            o = b if q == b else b
            a = o - q if q != b else 0
            w.slab(u0 - o + a * 0, u0 - (0 if q == b else o - q), z0, z1 + (o if q == b else q), d + e0, d + e1, mat, "FLR") if q == b else w.slab(u0 - o, u0 - o + q, z0, z1 + o, d + e0, d + e1, mat, "FLRT")
            if q == b:
                w.slab(u1, u1 + o, z0, z1 + o, d + e0, d + e1, mat, "FLR")
                w.slab(u0, u1, z1, z1 + o, d + e0, d + e1, mat, "FTB")
            else:
                w.slab(u1 + o - q, u1 + o, z0, z1 + o, d + e0, d + e1, mat, "FLRT")
                w.slab(u0 - o + q, u1 + o - q, z1 + o - q, z1 + o, d + e0, d + e1, mat, "FTB")
        if sill:
            w.slab(u0 - b - .06, u1 + b + .06, z0 - sill, z0, d, d + out + .13, mat)
            w.slab(u0 - b, u1 + b, z0 - sill * 1.7, z0 - sill, d, d + out + .03, mat, "FLRB")
        if head:
            z = z1 + b
            self.ledge(w, u0 - b - .05, u1 + b + .05, z, [(0, 0), (.03, 0), (.03, head * .45), (.07, head * .5), (.09, head * .62), (.20, head * .66), (.20, head * .86), (.25, head * .92), (.25, head), (0, head * 1.12)], mat, d)

    def ledge(self, w, u0, u1, z, prof, mat, d=0.0):
        """a moulding with returned ends"""
        a, b = w.P(u0, 0, d), w.P(u1, 0, d)
        bk = [w.P(u1, 0, d - .02), w.P(u0, 0, d - .02)]
        path = [bk[1][:2], a[:2], b[:2], bk[0][:2]]
        self.band(path, [(q, z + h) for q, h in prof], mat, closed=False)

    def window(self, w, u0, u1, z0, z1, d, uv, frame, tint, bars=(), rails=(), fw=.07, deep=.07, glass=None, bar=.045):
        """frame, muntins at u fractions, rails at z fractions, and the pane behind them, d = plane of the pane"""
        if isinstance(uv, Store):
            uv.panes(self, w, u0, u1, z0, z1, d)
        else:
            w.rect(u0, u1, z0, z1, glass or rooms_mat(), d, uv)
        t, vr = self.tint, self.vary
        self.tint, self.vary = tint, 0
        e = d + deep
        if not self.fine:  # fronts of the bars only
            e = d + .03
            for a in ((u0, u0 + fw, z0, z1), (u1 - fw, u1, z0, z1), (u0 + fw, u1 - fw, z1 - fw, z1), (u0 + fw, u1 - fw, z0, z0 + fw * 1.3)):
                w.rect(*a, frame, e)
            for f in rails:
                z = z0 + (z1 - z0) * f
                w.rect(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, frame, e)
            for q in bars:
                f, a, b = q if isinstance(q, tuple) else (q, 0, 1)
                u = u0 + (u1 - u0) * f
                w.rect(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b, frame, e)
            self.tint, self.vary = t, vr
            return
        w.slab(u0, u0 + fw, z0, z1, d, e, frame, "FR")
        w.slab(u1 - fw, u1, z0, z1, d, e, frame, "FL")
        w.slab(u0 + fw, u1 - fw, z1 - fw, z1, d, e, frame, "FB")
        w.slab(u0 + fw, u1 - fw, z0, z0 + fw * 1.3, d, e, frame, "FT")
        for f in rails:
            z = z0 + (z1 - z0) * f
            w.slab(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, d, e - .015, frame, "FTB")
        for q in bars:
            f, a, b = q if isinstance(q, tuple) else (q, 0, 1)
            u = u0 + (u1 - u0) * f
            w.slab(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a + (fw if a == 0 else 0), z0 + (z1 - z0) * b - (fw if b == 1 else 0), d, e - .02, frame, "FLR")
        self.tint, self.vary = t, vr

    def opening(self, w, U, Z, holes, mat, d=0.0, depth=.45, sides=None):
        """flat wall U = (u0, u1), Z = (z0, z1) with rectangular holes (ua, ub, za, zb): the wall between them, and their reveals"""
        us = sorted({U[0], U[1], *[h[0] for h in holes], *[h[1] for h in holes]})
        for a, b in zip(us, us[1:]):
            if b - a < 1e-4:
                continue
            z = Z[0]
            for h in sorted((h for h in holes if h[0] < b - 1e-5 and h[1] > a + 1e-5), key=lambda h: h[2]):
                w.rect(a, b, z, h[2], mat, d)
                z = h[3]
            w.rect(a, b, z, Z[1], mat, d)
        for h in holes:
            w.reveal(h[0], h[1], h[2], h[3], d, d - depth, sides or mat)

    def steps(self, w, u0, u1, z0, z1, d0, run, n, mat, nose=.03, side=True):
        """n steps from z1 (at d0) down to z0, each `run` deep"""
        h = (z1 - z0) / n
        for i in range(n):
            z = z1 - h * i
            a = d0 + run * i
            w.rect(u0, u1, z - h, z - .045, mat, a + run - nose)
            w.slab(u0, u1, z - .045, z, a + run - nose, a + run, mat, "FB")
            P = w.P
            self.raw([P(u0, z, a + run), P(u1, z, a + run), P(u1, z, a - .02), P(u0, z, a - .02)], [[0, 1, 2, 3]], [[(u0, a + run), (u1, a + run), (u1, a), (u0, a)]], mat)
            if side:
                for u, k in ((u0, 0), (u1, 1)):
                    q = [P(u, z0 - .5, a), P(u, z0 - .5, a + run), P(u, z, a + run), P(u, z, a)]
                    self.raw(q if k == 0 else q[::-1], [[0, 1, 2, 3]], [[(a, 0), (a + run, 0), (a + run, z), (a, z)] if k == 0 else [(a, z), (a + run, z), (a + run, 0), (a, 0)]], mat)

    def wedges(self, w, c, r, zs, t, n, mat, d=0.0, out=.018, key=.10, long=1.35, sunk=.05):
        """round arch of n wedge stones with sunk joints between them, on the wall plane d"""
        P = w.P
        if not self.fine:
            q = arc(c, zs, r, 0, 180, 9)
            rim(self, w, q, [(0, d - .02), (0, d + out), (-t, d + out), (-t, d)], mat)
            return
        g = .016
        for i in range(n):
            a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
            k = key and i == n // 2
            ro = r + t * (long if k else 1.0)
            e = d + (key if k else out)
            q = [(r, a0 + g / r + (a1 - a0 - 2 * g / r) * j / 2) for j in range(3)]
            o = [(ro, a0 + g / ro + (a1 - a0 - 2 * g / ro) * j / 2) for j in range(3)]
            poly = [(c - p[0] * math.cos(p[1]), zs + p[0] * math.sin(p[1])) for p in q + o[::-1]]
            self.raw([P(x, z, e) for x, z in poly], [list(range(6))], [poly], mat)
            for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
                self.raw([P(x0, y0, e), P(x0, y0, d - sunk), P(x1, y1, d - sunk), P(x1, y1, e)], [[0, 1, 2, 3]], [[(0, x0 + y0), (.05, x0 + y0), (.05, x1 + y1), (0, x1 + y1)]], mat)

    def corinthian(self, x, y, z0, h, r, mat, a0=0.0, a1=360.0, n=8, face=270.0):
        """capital of height h on a shaft of radius r: two rows of leaves, corner scrolls, hollow abacus; n leaves round the full circle, only those within a0..a1"""
        full = a1 - a0 > 359
        if not self.fine:
            self.lathe([(r * 1.02, 0), (r * 1.22, h * .30), (r * 1.10, h * .34), (r * 1.38, h * .62), (r * 1.2, h * .68), (r * 1.62, h * .88)], mat, 9, (x, y, z0), a0, a1)
            self.box((x, y, z0 + h * .94), (r * 2.7, r * 2.7, h * .12), mat, faces="xXyYzZ")
            return
        self.lathe([(r * 1.08, 0), (r * 1.10, h * .03), (r * 1.0, h * .06), (r * 1.0, h * .5), (r * 1.18, h * .80), (r * 1.34, h * .88)], mat, 16 if full else 10, (x, y, z0), a0, a1)

        def leaf(a, zb, ht, wd, k):
            t = math.radians(a)
            e, s = (math.cos(t), math.sin(t)), (-math.sin(t), math.cos(t))
            V = []
            pr = [(1.04, 0, .8), (1.10, .45, 1.0), (1.20, .80, .86), (1.42, 1.0, .55), (1.50, .90, .30)]
            for q, v, b in pr:
                for u, o in ((-1, -.03), (0, .06), (1, -.03)):
                    d = r * (q * k + o)
                    V.append((x + e[0] * d + s[0] * u * wd * b / 2, y + e[1] * d + s[1] * u * wd * b / 2, z0 + zb + v * ht))
            F = [[j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3] for j in range(len(pr) - 1) for i in range(2)]
            self.raw(V, F, [[(0, 0), (.1, 0), (.1, .1), (0, .1)]] * len(F), mat)
        w = 2 * math.pi * r / n
        for i in range(n):
            for zb, ht, o, k in ((h * .05, h * .34, 0, 1.0), (h * .24, h * .42, .5, 1.02)):
                a = face + 360 * (i + o) / n
                if full or a0 - 8 <= (a - a0) % 360 + a0 <= a1 + 8:
                    leaf(a, zb, ht, w * .92, k)
        for i in range(4):  # scrolls at the corners of the abacus
            a = face + 45 + 90 * i
            if full or a0 - 1 <= (a - a0) % 360 + a0 <= a1 + 1:
                t = math.radians(a)
                p = [(x + math.cos(t) * r * q, y + math.sin(t) * r * q, z0 + h * v) for q, v in ((1.12, .56), (1.34, .76), (1.66, .87), (1.80, .80), (1.70, .72), (1.60, .77))]
                self.tube(p, r * .11, mat, 5, True, True)
        # abacus: a square with hollow sides
        R, o = r * 1.36, []
        for i in range(4):
            t = math.radians(face - 45 + 90 * i)
            c, s = math.cos(t), math.sin(t)
            o += [(c * R * 1.36 + s * R * .10, s * R * 1.36 - c * R * .10), (c * R * 1.36 - s * R * .10, s * R * 1.36 + c * R * .10)]
            m = math.radians(face + 90 * i)
            o.append((math.cos(m) * R * .86, math.sin(m) * R * .86))
        for za, zb, k in ((.87, .93, .94), (.93, 1.0, 1.0)):
            self.prism([(x + a * k, y + b * k) for a, b in o], z0 + h * za, z0 + h * zb, mat, smooth=False)

    # ---------------- end
    def finish(self, sharp=32.0, merge=2e-4, collection=None):
        """as in lkit, and faces with a normal of their own keep it"""
        nn = self.nn + [None] * (len(self.f) - len(self.nn))
        ob = super().finish(sharp, merge, collection)
        if any(n is not None for n in nn):
            me = ob.data
            at = np.empty(len(me.polygons), np.int32)
            me.attributes["fid"].data.foreach_get("value", at)
            nn = [nn[i] for i in at]
            tot = np.array([p.loop_total for p in me.polygons])
            c = np.empty(len(me.loops) * 3, np.float32)
            me.corner_normals.foreach_get("vector", c)
            c = c.reshape(-1, 3)
            has = np.repeat(np.array([n is not None for n in nn]), tot)
            fix = np.repeat(np.array([n or (0, 0, 0) for n in nn], np.float32), tot, 0)
            c[has] = fix[has]
            me.normals_split_custom_set(c.tolist())
        return ob


class Round(Wall):
    """a wall on a circle: u = length along the arc at radius r, from the angle a0 (degrees, counter-clockwise from +x), outside"""

    def __init__(self, B, cx, cy, r, a0, a1, step=1.0, inside=False):
        self.B, self.c, self.r, self.a0, self.a1, self.step, self.uo, self.s = B, (cx, cy), r, math.radians(a0), math.radians(a1), step, 0.0, -1 if inside else 1
        self.L = abs(self.a1 - self.a0) * r

    def P(self, u, z, d=0.0):
        t = self.a0 + (self.a1 - self.a0) * u / self.L
        k = self.r + d * self.s
        return (self.c[0] + k * math.cos(t), self.c[1] + k * math.sin(t), z)

    def _cut(self, u0, u1):
        n = max(1, math.ceil((u1 - u0) / self.step - 1e-6))
        return [u0 + (u1 - u0) * i / n for i in range(n + 1)]

    def rect(self, u0, u1, z0, z1, mat, d=0.0, uv=None):
        if u1 - u0 < 1e-4 or z1 - z0 < 1e-4:
            return
        q = self._cut(u0, u1)
        for a, b in zip(q, q[1:]):
            f, g = (a - u0) / (u1 - u0), (b - u0) / (u1 - u0)
            t = [(a, z0), (b, z0), (b, z1), (a, z1)] if not uv else [(uv[0][0] + (uv[1][0] - uv[0][0]) * k, uv[0][1] if j < 2 else uv[2][1]) for j, k in enumerate((f, g, g, f))]
            self.B.raw([self.P(a, z0, d), self.P(b, z0, d), self.P(b, z1, d), self.P(a, z1, d)], [[0, 1, 2, 3]], [t], mat)

    def slab(self, u0, u1, z0, z1, d0, d1, mat, faces="FLRTB"):
        if "F" in faces:
            self.rect(u0, u1, z0, z1, mat, d1)
        lr = "".join(k for k in faces if k in "LR")
        if lr:
            Wall.slab(self, u0, u1, z0, z1, d0, d1, mat, lr)
        tb = "".join(k for k in faces if k in "TB")
        if tb:
            q = self._cut(u0, u1)
            for a, b in zip(q, q[1:]):
                Wall.slab(self, a, b, z0, z1, d0, d1, mat, tb)

    def reveal(self, u0, u1, z0, z1, d0, d1, mat, faces="LRTB"):
        lr = "".join(k for k in faces if k in "LR")
        if lr:
            Wall.reveal(self, u0, u1, z0, z1, d0, d1, mat, lr)
        q = self._cut(u0, u1)
        for a, b in zip(q, q[1:]):
            Wall.reveal(self, a, b, z0, z1, d0, d1, mat, "".join(k for k in faces if k in "TB"))


class Tilt(Wall):
    """a wall turned in its own plane: u runs from (u, z) at `deg` above the horizontal"""

    def __init__(self, w, u, z, deg):
        self.B, self.w, self.o, self.c, self.s, self.uo, self.n = w.B, w, (u, z), math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0, w.n

    def P(self, a, b, d=0.0):
        return self.w.P(self.o[0] + a * self.c - b * self.s, self.o[1] + a * self.s + b * self.c, d)


class Tilt2(Wall):
    """the back of a wall: u from its right end, looking the other way"""

    def __init__(self, w):
        self.B, self.w, self.L, self.uo, self.n, self.t = w.B, w, w.L, 0.0, -w.n, -w.t

    def P(self, u, z, d=0.0):
        return self.w.P(self.L - u, z, -d)


def shape(B, w, rings, mat, d=0.0, uv=None, step=None):
    """polygon with holes on the wall; uv = function of (u, z). step: extra corners that many metres apart, so that shade at the edge does not
    run over the whole of a large wall"""
    if not isinstance(rings[0][0], (tuple, list)):
        rings = [rings]
    if step and B.fine:
        return _grid(B, w, rings, mat, d, uv or (lambda x, z: (x, z)), step)
    R = [[Vector((p[0], p[1], 0)) for p in r] for r in rings]
    P = [p for r in R for p in r]
    F = []
    for t in tessellate_polygon(R):
        a, b, c = (P[i] for i in t)
        s = (b - a).cross(c - a).z
        if abs(s) > 1e-9:
            F.append(list(t) if s > 0 else list(t)[::-1])
    uv = uv or (lambda x, z: (x, z))
    B.raw([w.P(p.x, p.y, d) for p in P], F, [[uv(P[i].x, P[i].y) for i in f] for f in F], mat)


def _grid(B, w, rings, mat, d, uv, step):
    from mathutils.geometry import delaunay_2d_cdt
    from shapely.geometry import Point, Polygon
    from shapely.prepared import prep
    P, E = [], []
    for r in rings:
        n0 = len(P)
        for a, b in zip(r, list(r[1:]) + [r[0]]):
            k = max(1, round(math.dist(a[:2], b[:2]) / step))
            P += [Vector((a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k)) for i in range(k)]
        E += [(i, i + 1 if i + 1 < len(P) else n0) for i in range(n0, len(P))]
    g = Polygon(rings[0], rings[1:]).buffer(0)
    in_, big = prep(g.buffer(-step * .45)), prep(g)
    x0, z0, x1, z1 = g.bounds
    for j in range(1, int((z1 - z0) / (step * .87)) + 1):
        for i in range(int((x1 - x0) / step) + 1):
            q = (x0 + step * (i + (.5 if j % 2 else 0)), z0 + step * .87 * j)
            if in_.contains(Point(q)):
                P.append(Vector(q))
    V, _, F, *_ = delaunay_2d_cdt(P, E, [], 0, 1e-5)
    F = [list(f) for f in F if big.contains(Point(sum(V[i].x for i in f) / 3, sum(V[i].y for i in f) / 3))]
    F = [f if (V[f[1]] - V[f[0]]).cross(V[f[2]] - V[f[0]]) > 0 else f[::-1] for f in F]
    B.raw([w.P(p.x, p.y, d) for p in V], F, [[uv(V[i].x, V[i].y) for i in f] for f in F], mat)


def rim(B, w, path, prof, mat, closed=False):
    """moulding along a line (u, z) of the wall, mitred. prof = [(n, d)]: n to the left of the way, d out of the wall"""
    if not B.fine:
        prof = B.thin(list(prof))
    Q = [Vector((p[0], p[1])) for p in path]
    n = len(Q)
    m = n if closed else n - 1
    N = []
    for i in range(m):
        t = (Q[(i + 1) % n] - Q[i]).normalized()
        N.append(Vector((-t.y, t.x)))
    X = []
    for i in range(n):
        if not closed and i in (0, n - 1):
            t = N[0 if i == 0 else -1]
            X.append(Vector((0, 1 / t.y)) if abs(Q[i].x) < 1e-6 and abs(t.y) > .7 else t)  # on the axis the two halves meet
        else:
            a, b = N[i - 1], N[i % m]
            X.append((a + b) / max(.45, 1 + a.dot(b)))
    L = [0.0]
    for a, b in zip(prof, prof[1:]):
        L.append(L[-1] + math.hypot(a[0] - b[0], a[1] - b[1]))
    k = len(prof)
    V = [w.P(q.x + x.x * a, q.y + x.y * a, d) for q, x in zip(Q, X) for a, d in prof]
    F, U, run = [], [], 0.0
    for i in range(m):
        j = (i + 1) % n
        ln = (Q[j] - Q[i]).length
        for h in range(k - 1):
            F.append([i * k + h, j * k + h, j * k + h + 1, i * k + h + 1])
            U.append([(run, L[h]), (run + ln, L[h]), (run + ln, L[h + 1]), (run, L[h + 1])])
        run += ln
    # a moulding is seen from the front, whichever way its line and its profile run: what it covers of the wall, with the sign of its faces
    p = np.array([(q.x + x.x * a, q.y + x.y * a) for q, x in zip(Q, X) for a, d in prof])[np.array(F)]
    a, b = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    turn = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    if turn < -1e-6:
        F, U = [f[::-1] for f in F], [u[::-1] for u in U]
    B.raw(V, F, U, mat)


def solid(B, w, g, d0, d1, face, side, back=False):
    """a flat shapely shape as a plate from d0 to d1"""
    for p in getattr(g, "geoms", [g]):
        if p.is_empty:
            continue
        p = p.simplify(.004)
        rings = [list(r.coords)[:-1] for r in (p.exterior, *p.interiors)]
        shape(B, w, rings, face, d1)
        for q, r in enumerate(rings):
            ar = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1]))
            if (ar < 0) != (q > 0):
                r = r[::-1]
            for (a, za), (b, zb) in zip(r, r[1:] + r[:1]):
                B.quad(w.P(a, za, d1), w.P(a, za, d0), w.P(b, zb, d0), w.P(b, zb, d1), side)


def bracket(B, w, c, z0, z1, W, mat, out=1.0):
    """scrolled bracket under a balcony, a leaf bent over its front"""
    H = z1 - z0
    pr = [(.06, 0), (.20, .10), (.18, .32), (.30, .55), (.70, .70), (.96, .84), (.92, 1.0)] if B.fine else [(.06, 0), (.2, .4), (.95, .85), (.92, 1)]
    pr = [(d * out, z0 + t * H) for d, t in pr]
    a, b = c - W / 2, c + W / 2
    P = w.P
    for (d0, y0), (d1, y1) in zip(pr, pr[1:]):
        B.raw([P(a, y0, d0), P(b, y0, d0), P(b, y1, d1), P(a, y1, d1)], [[0, 1, 2, 3]], [[(a, y0), (b, y0), (b, y1), (a, y1)]], mat)
        for u, s in ((a, 0), (b, 1)):
            q = [P(u, y0, 0), P(u, y0, d0), P(u, y1, d1), P(u, y1, 0)]
            B.raw(q if not s else q[::-1], [[0, 1, 2, 3]], [[(0, y0), (d0, y0), (d1, y1), (0, y1)][:: 1 if not s else -1]], mat)
    if B.fine:
        for s in (a, b):  # the two scrolls, seen from the side
            e = -.03 if s == a else .03
            for d, y, r in ((.72 * out, z0 + .84 * H, .13 * H), (.13 * out, z0 + .13 * H, .07 * H)):
                B.cyl(w.P(s, y, d), w.P(s + e, y, d), r, r * .8, mat, 8)
        V, n = [], 5
        for k in range(n + 1):  # leaf
            t = k / n
            z = z0 + H * (.10 + .56 * t)
            d = np.interp(z, [q[1] for q in pr], [q[0] for q in pr])
            h = W * (.12 + .30 * math.sin(math.pi * min(1, t * .85 + .1)))
            V += [P(c - h, z, d + .015), P(c, z, d + .07), P(c + h, z, d + .015)]
        F = [[j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3] for j in range(n) for i in range(2)]
        B.raw(V, F, [[(0, 0), (.1, 0), (.1, .1), (0, .1)]] * len(F), mat)


def corner(path, r, n=3):
    """a line with rounded corners"""
    out = [path[0]]
    for a, b, c in zip(path, path[1:], path[2:]):
        a, b, c = map(Vector, (a, b, c))
        u, v = (a - b), (c - b)
        t = min(r, u.length * .5, v.length * .5)
        p, q = b + u.normalized() * t, b + v.normalized() * t
        out += [tuple((p * (1 - k) ** 2 + b * 2 * k * (1 - k) + q * k * k)) for k in (i / n for i in range(n + 1))]
    return out + [path[-1]]


def arc(cx, cy, r, a0, a1, n, sy=1.0):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + sy * r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def ring_path(B, cx, cy, r, prof, mat, seg=64, z=0.0):
    """moulding round a circle, u in metres"""
    B.lathe([(r + d, z + h) for d, h in prof], mat, seg, (cx, cy, 0))


def arcpts(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def tube_path(B, pts, r, mat, seg=6):
    B.tube(pts, r, mat, seg)


def rain_band(B, w, u0, u1, z1, h, d=0.0, start=0.0):
    """the wall below a ledge: h metres (at most 1.6) down from z1, with soot and water marks"""
    o = B.rng.uniform(0, 3.2)
    lo, hi = (1.6 - start - h) * 2, (1.6 - start) * 2  # the sheet is half as high as wide
    w.rect(u0, u1, z1 - h, z1, M.rain, d, [(u0 + o, lo), (u1 + o, lo), (u1 + o, hi), (u0 + o, hi)])


def raw(h, k=1.0):
    """tint for a material without a sheet: the colour itself"""
    return tuple(min(1.0, c * k) for c in srgb(h)[:3])


GOLD = col("#e9b44c", 1.25)


def counted(names, space):
    """for looking where the triangles go: counts what the named functions draw"""
    seen = {}

    def wrap(n, f):
        def g(B, *a, **k):
            t = len(B.f)
            r = f(B, *a, **k)
            q = seen.setdefault(n + " " + a[1] if n in ("carve", "plate") else n, [0, 0])
            q[0] += 1
            q[1] += sum(len(x) - 2 for x in B.f[t:])
            return r
        return g
    for n in names:
        if n in space:
            space[n] = wrap(n, space[n])
        elif hasattr(CM, n):
            setattr(CM, n, wrap(n, getattr(CM, n)))
    return seen


# ------------------------------------------------------------------ pictures where it stands

def ground_tree(name):
    from mathutils.bvhtree import BVHTree
    z = np.load(SCRATCH / f"work/landmarks/ctx/{name}.npz")
    V = np.concatenate([z[k].reshape(-1, 3) for k in z.files])
    return BVHTree.FromPolygons(V.tolist(), np.arange(len(V)).reshape(-1, 3).tolist())


def ground_gaps(name, near, lap=.3):
    """where a person beside the house `near` (shapely) would see no ground: neither the game's (work/landmarks/ctx) nor another house (work/landmarks/nb);
    it reaches `lap` under the ground at its edge, but never under a roadway"""
    import json
    from shapely import make_valid
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union
    z = np.load(SCRATCH / f"work/landmarks/ctx/{name}.npz")
    x0, y0, x1, y1 = near.bounds

    def flat(k):
        q = z[k].reshape(-1, 3, 3)[:, :, :2]
        q = q[(q[:, :, 0].max(1) > x0 - 1) & (q[:, :, 0].min(1) < x1 + 1) & (q[:, :, 1].max(1) > y0 - 1) & (q[:, :, 1].min(1) < y1 + 1)]
        d, e = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        return unary_union([Polygon(t).buffer(.002) for t in q[abs(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]) > 1e-3]])
    g = unary_union([flat(k) for k in z.files])
    h = [make_valid(Polygon(r)) for r in json.load(open(SCRATCH / f"work/landmarks/nb/{name}.json")) if len(r) > 3]
    A = near.intersection(sbox(x0, y0, x1, y1)).difference(g.buffer(.03).buffer(-.03 - lap)).difference(unary_union(h))
    if "road" in z.files:
        A = A.difference(flat("road"))
    return A.buffer(-.05, join_style=2).buffer(.05, join_style=2)


def open_ground(B, name, area, top=4.0, tint=None, step=4.0, mat=None):
    """the ground under a replaced house is open: a floor over `area` (shapely) that has the height of the game's ground at its edge"""
    from mathutils.geometry import tessellate_polygon
    from shapely.geometry import box as sbox
    from shapely.geometry.polygon import orient
    t = ground_tree(name)
    Q = []
    for e in [g.exterior for g in getattr(area, "geoms", [area])]:
        for i in range(int(e.length / 1.5)):
            q = e.interpolate(i * 1.5)
            h = t.ray_cast(Vector((q.x, q.y, top)), Vector((0, 0, -1)))[0]
            if h:
                Q.append((q.x, q.y, h.z))
    Q = np.array(Q)
    if not len(Q):
        return None
    log(f"open ground: {len(Q)} heights at the edge, {Q[:, 2].min():.2f} to {Q[:, 2].max():.2f}")

    def z(x, y):
        k = 1 / ((Q[:, 0] - x) ** 2 + (Q[:, 1] - y) ** 2 + .05) ** 1.5
        return float((k * Q[:, 2]).sum() / k.sum()) - .03
    x0, y0, x1, y1 = area.bounds
    with B.paint(tint or col("#8a8378"), .02):
        for i in range(int((x1 - x0) / step) + 1):
            for j in range(int((y1 - y0) / step) + 1):
                q = area.intersection(sbox(x0 + i * step, y0 + j * step, x0 + (i + 1) * step, y0 + (j + 1) * step))
                for g in getattr(q, "geoms", [q]):
                    if g.geom_type != "Polygon" or g.area < .01:
                        continue
                    r = list(orient(g).exterior.coords)[:-1]
                    for k in tessellate_polygon([[Vector((x, y, 0)) for x, y in r]]):
                        v = [r[m] for m in k]
                        if (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[2][0] - v[0][0]) * (v[1][1] - v[0][1]) < 0:
                            v = v[::-1]
                        B.raw([(x, y, z(x, y)) for x, y in v], [[0, 1, 2]], [[(x, y) for x, y in v]], mat or M.stone)
    return z


def off_feet(S, lap=.3):
    """where the ground's own feet of the landmark S do not reach (work/landmarks/ground_feet.json, a copy of the ground's pipeline/ground_feet.json,
    from round7 on), in the model frame: a paving of the gaps keeps to that. None where the ground has no feet for it"""
    import json
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union
    f = SCRATCH / "work/landmarks/ground_feet.json"
    P = json.load(open(f)).get(S.name, []) if f.exists() else []
    if not P:
        return None
    feet = unary_union([Polygon([S.world(x, z) for x, z in r]).buffer(0) for r in P if len(r) > 2])
    log(f"the ground's feet: {len(P)} pieces, {feet.area:.0f} m2")
    return sbox(-1e4, -1e4, 1e4, 1e4).difference(feet.buffer(lap, join_style=2))


def pave_foot(B, name, foot, out=4.0, inner=.3, keep=None, tint=None):
    """paving where the ground doesn't reach the walls of a footprint (model frame): ground_gaps from `inner` inside it to `out` outside, within `keep`"""
    from shapely.geometry import Polygon
    p = Polygon(foot).buffer(0)
    a = p.buffer(out, join_style=2).difference(p.buffer(-inner, join_style=2))
    g = ground_gaps(name, a if keep is None else a.intersection(keep))
    if g.is_empty or g.area < .05:
        return
    log(f"paving round the foot: {g.area:.1f} m2")
    open_ground(B, name, g, step=6.0, tint=tint)


def grime(ob, name, k=.42, high=.16, low=.10):
    """splashes and dust at the foot of the walls: darker towards the ground of the game, by corners"""
    me = ob.data
    tree = ground_tree(name)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    f = np.ones(len(co))
    for i in np.nonzero(co[:, 2] < 9)[0]:
        x, y, z = co[i].tolist()
        h = tree.ray_cast(Vector((x, y, 90)), Vector((0, 0, -1)))[0]
        if h:
            t = max(0.0, z - h.z)
            f[i] = 1 - k * math.exp(-t / low) - high * math.exp(-t / .7)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    c = np.empty(len(me.loops) * 4, np.float32)
    ca = me.color_attributes["Col"].data
    ca.foreach_get("color", c)
    c = c.reshape(-1, 4)
    c[:, :3] *= f[lv][:, None] ** np.array([.92, 1, 1.12])
    ca.foreach_set("color", c.ravel())


def built(site, build, ao=5.0, k=.55, fine=True, wear=None):
    """the near form alone, for looking at. wear: as for publish"""
    B = CM(f"{site.name}.l0")
    B.fine = fine
    build(B)
    ob = B.finish()
    log(ob.name, tris(ob))
    if ao and wear and not flag("plain"):
        import weather as WE
        near = ob
        if not fine:                    # the middle form takes its light from the near one's sheet, as when it is published
            F = CM(f"{site.name}.near")
            build(F)
            near = F.finish()
        P = WE.Patches(near, wear.get("N", 1024), weight=wear.get("weight"))
        ob.hide_render = not fine
        light = WE.weather(near, P, site.name, True, wear.get("dirt", {}), wear.get("floods"))
        if not fine:
            ob.hide_render = False
            bpy.data.objects.remove(near)
            WE.weather(ob, P, site.name, False, wear.get("dirt", {}), wear.get("floods"), light)
        WE.dress(ob, site.name, light)
        return ob
    if ao:
        vertex_ao(ob, 5.0, k)
        grime(ob, site.name)
    return ob


def cull(ob):
    """faces seen from behind are not there, as in the game"""
    for m in ob.data.materials:
        if m.get("culled") or (MATS.get(m.name.split(".")[0]) or {}).get("double"):
            continue
        m["culled"] = True
        nt = m.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        g, t, x = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeBsdfTransparent"), nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(g.outputs["Backfacing"], x.inputs[0])
        nt.links.new(out.inputs["Surface"].links[0].from_socket, x.inputs[1])
        nt.links.new(t.outputs[0], x.inputs[2])
        nt.links.new(x.outputs[0], out.inputs["Surface"])


GROUND = dict(road="#4a4a4c", sidewalk="#9a978f", curb="#a5a29a", grass="#4d5a2c", lot="#8f8c84", path="#98958c", yard="#77705f", dirt="#6d5d48", stairs="#a8a59c")


def look(ob, name, eyes, size=tuple(int(v) for v in str(flag('size') or '1100x720').split('x')), samples=40, sun=(-35, 34), only=None, cols=2):
    """ob on the game's own ground ($SF_SCRATCH/work/landmarks/ctx/<name>.npz). eyes: (eye x, y, z above the ground there or None, target, fov, night)
    sun = (azimuth seen from the front, height); writes sheets/<name>_<n>.png and one sheet of all"""
    if flag("at"):                                     # --at "x,y,above:tx,ty,tz:fov ...": other places than those of the script
        eyes, only = [(*(tuple(float(k) for k in q.split(",")) for q in v.split(":")[:2]), float(v.split(":")[2]), int(bool(flag("night")))) for v in str(flag("at")).split()], None
    s = bpy.context.scene
    cull(ob)
    W = SCRATCH / "work/landmarks"
    (W / "sheets").mkdir(exist_ok=True)
    z = np.load(W / f"ctx/{name}.npz")
    objs = []
    from mathutils.bvhtree import BVHTree
    Vs, Fs = [], []
    for k in z.files:
        t = z[k]
        m = bpy.data.materials.new("_g_" + k)
        b = bsdf(m) or _nt(m)
        b = bsdf(m)
        b.inputs["Base Color"].default_value = srgb(GROUND.get(k, "#8a877f"))
        b.inputs["Roughness"].default_value = .9
        me = bpy.data.meshes.new("_g_" + k)
        me.from_pydata(t.reshape(-1, 3).tolist(), [], np.arange(len(t) * 3).reshape(-1, 3).tolist())
        me.materials.append(m)
        o = bpy.data.objects.new("_g_" + k, me)
        s.collection.objects.link(o)
        objs.append(o)
        Fs.append(np.arange(len(t) * 3).reshape(-1, 3) + sum(len(v) for v in Vs))
        Vs.append(t.reshape(-1, 3))
    tree = BVHTree.FromPolygons(np.concatenate(Vs).tolist(), np.concatenate(Fs).tolist())
    s.view_settings.view_transform = "AgX"
    lt = bpy.data.lights.new("_sun", "SUN")
    lo = bpy.data.objects.new("_sun", lt)
    s.collection.objects.link(lo)
    lt.angle = math.radians(.6)
    lo.rotation_euler = (math.radians(90 - sun[1]), 0, math.radians(sun[0]))
    tmp, lab = [], []
    for i, (eye, tgt, fov, night) in enumerate(eyes):
        if only is not None and i not in only:
            continue
        world(polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), .8 if not night else .012, 60)
        lt.energy = 0 if night else 3.2
        glow(night)
        x, y, h = eye
        hit = tree.ray_cast(Vector((x, y, 200)), Vector((0, 0, -1)))[0]
        e = Vector((x, y, (hit.z if hit else 0) + h))
        d = Vector(tgt) - e
        p = W / f"sheets/{name}_{i}.png"
        dist = d.length
        az, el = math.degrees(math.atan2(e.x - tgt[0], tgt[1] - e.y)), math.degrees(math.asin((e.z - tgt[2]) / dist))
        shoot(p, tgt, az, el, dist, fov, size, samples, exposure=0.0 if not night else 1.0)
        tmp.append(p)
        lab.append(f"{name} {tris(ob)} tris  view {i}")
    glow(True)
    for o in objs + [lo]:
        bpy.data.objects.remove(o)
    if len(tmp) > 1:
        montage(tmp, W / f"sheets/{name}.png", cols, lab)

"""Blender, CPU: what the engine wants beyond what the game's landmark scripts draw (blender/landmarks on hailey/landmarks). Used by landmarks_dump.py.

The scripts draw glass with pictures of rooms in it and glows that stand for lamps. The engine wants real glass with real rooms behind it, and lamps that are
light sources (engine/CONTRACT.md). While one landmark is dumped, this module patches the builder and collects:
  ENGINE   material name -> what part.json says of it beyond the script's colour: flags, base, rough, metal, emit (cd/m²), family, p
  LIGHTS   light sources in the model's frame (metres, Z up, front -Y), otherwise as part.json has them
  WINDOWS  every window drawn with B.window: (wall, u0, u1, z0, z1, plane of the pane, shop)
  B.word   the word that every face drawn from then on carries (for materials with the flag timed: the hours its lamp burns)
"""
import math
import random

from mathutils import Vector

import classic
from classic import CM, Store
from lkit import plain, sheet_mat

ENGINE, LIGHTS, WINDOWS = {}, [], []


def emat(name, color="#ffffff", rough=.5, metal=0.0, **eng):
    """an untextured material of the engine's own; the builder sees it as lkit.plain, part.json gets `eng` on top"""
    m = plain(name, color, rough, metal)
    ENGINE[name] = eng
    return m


def pane():
    """old float glass, one sheet: what passes takes a faint green"""
    return emat("lme_glass", "#ffffff", .03, 0, flags=["glass"], base=[.86, .88, .85])


def paint():
    return emat("lme_paint", "#ffffff", .62, 0)          # walls of rooms, the tint is the colour of the paint


def blind():
    return emat("lme_blind", "#ffffff", .85, 0, flags=["thin"], p=[.3] + [0] * 11)


def wood():
    return sheet_mat("lm_board", 2.0, base="board")


def lum(rgb):
    return .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]


WARM = (1.0, .70, .42)       # about 2850 K, linear


def lamp_mat(name, cd, rgb=WARM):
    """glass of a lamp that has a light in LIGHTS standing for it: `cd` its brightness in cd/m², on in the hours of the face's word (flag timed)"""
    k = cd / lum(rgb)
    return emat(name, "#ffffff", .2, 0, flags=["lit", "nocast", "timed"], emit=[round(c * k, 1) for c in rgb])


# ------------------------------------------------------------------ hours

def hours(r, kind="office"):
    """when the lamp of one room burns: (on, off) in hours of the day, (0, 24) always, None never"""
    x = r.random()
    if kind == "shop":
        return (0, 24) if x < .25 else (r.choice((6.5, 7, 7.5)), r.choice((21, 22, 23, 23.5)))
    if x < .14:
        return None
    if x < .19:
        return (0, 24)
    on = r.choice((7, 7.5, 8, 8, 8.5, 9, 9.5))
    off = r.choice((16.5, 17, 17.5, 17.5, 18, 18, 18.5, 19, 19.5, 20, 21, 22, 23.5))
    return (on, off)


def word(h):
    """the hours as the flag timed reads them: from | to << 16 in hundredths of an hour; never is a hundredth of an hour after midnight's end"""
    h = (24, 24.01) if h is None else h
    return int(round(h[0] * 100)) | int(round(h[1] * 100)) << 16


def when(h):
    """the light's `when`: hours over midnight are the night"""
    return "always" if h == (0, 24) else "night" if h[0] > h[1] else [h[0], h[1]]


def light(kind, pos, lumens, h, why, kelvin=2850, inside=False, **more):
    """a light source in the model's frame; h as hours() gives it (None: none at all)"""
    if h is None:
        return
    LIGHTS.append(dict(kind=kind, pos=[round(v, 4) for v in pos], lumens=round(lumens), kelvin=kelvin, when=when(h), why=why, **({"inside": True} if inside else {}), **more))


def night_lamps(lamps, why):
    """the lamps of a script's night(): spots where they have a beam (cd, cone), small round lights where they have lumens"""
    for L in lamps:
        at, to = Vector(L["at"]), Vector(L.get("to", (L["at"][0], L["at"][1], L["at"][2] - 1)))
        d = (to - at).normalized()
        c = L.get("color", "#ffffff").lstrip("#")
        rgb = [(int(c[i:i + 2], 16) / 255) for i in (0, 2, 4)]
        rgb = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
        m = max(rgb)
        rgb = [round(v / m, 4) for v in rgb]
        if "cd" in L:
            a = L.get("cone", 60) / 2
            sr = 2 * math.pi * (1 - math.cos(math.radians(a)))
            p = at + d * .25                                    # out of the housing
            LIGHTS.append(dict(kind="spot", pos=list(p), dir=list(d), radius=max(.03, L.get("size", .1) / 2), angle=[round(a * (1 - .6 * L.get("blend", .5)), 1), round(a, 1)],
                               lumens=round(L["cd"] * sr * .6), color=rgb, when="night", why=why))
        else:
            LIGHTS.append(dict(kind="point", pos=list(at), radius=max(.03, L.get("size", .1) / 2), lumens=round(L.get("lm", 800)), color=rgb, when="night", why=why))


# ------------------------------------------------------------------ the builder, patched

_raw = CM.raw


def _raw_word(self, verts, faces, uvs, mat, islands=None, normal=None):
    n = len(self.f)
    r = _raw(self, verts, faces, uvs, mat, islands, normal)
    xw = self.__dict__.setdefault("xw", [])
    xw.extend([0] * (n - len(xw)))
    xw.extend([getattr(self, "word", 0)] * (len(self.f) - n))
    return r


def window(self, w, u0, u1, z0, z1, d, uv, frame, tint, bars=(), rails=(), fw=.07, deep=.07, glass=None, bar=.045):
    """B.window with real glass: a sash window (one rail) gets its lower sash 4.5 cm further in, with a frame of its own; some rooms have a blind down"""
    shop = isinstance(uv, Store)
    WINDOWS.append((w, u0, u1, z0, z1, d, shop))
    G = glass if glass is not None and glass.name != "lm_rooms_windows" else pane()
    sash = len(rails) == 1 and not shop and self.fine
    zr = z0 + (z1 - z0) * rails[0] if rails else z1
    if sash:
        w.rect(u0, u1, zr, z1, G, d)
        w.rect(u0, u1, z0, zr, G, d - .045)
    else:
        w.rect(u0, u1, z0, z1, G, d)
    t, vr = self.tint, self.vary
    self.tint, self.vary = tint, 0
    e = d + deep
    if not self.fine:
        e = d + .03
        for a in ((u0, u0 + fw, z0, z1), (u1 - fw, u1, z0, z1), (u0 + fw, u1 - fw, z1 - fw, z1), (u0 + fw, u1 - fw, z0, z0 + fw * 1.3)):
            w.rect(*a, frame, e)
        for f in rails:
            z = z0 + (z1 - z0) * f
            w.rect(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, frame, e)
    else:
        w.slab(u0, u0 + fw, z0, z1, d, e, frame, "FR")
        w.slab(u1 - fw, u1, z0, z1, d, e, frame, "FL")
        w.slab(u0 + fw, u1 - fw, z1 - fw, z1, d, e, frame, "FB")
        w.slab(u0 + fw, u1 - fw, z0, z0 + fw * 1.3, d, e, frame, "FT")
        for f in rails:
            z = z0 + (z1 - z0) * f
            w.slab(u0 + fw, u1 - fw, z - bar * .7, z + bar * .7, d - (.05 if sash else 0), e - .015, frame, "FTB")
        if sash:                                    # the lower sash's own stiles, inside the upper one's plane
            for a, b in ((u0 + fw, u0 + fw + .035), (u1 - fw - .035, u1 - fw)):
                w.slab(a, b, z0 + fw * 1.3, zr, d - .05, d - .005, frame, "FLR")
    for q in bars:
        f, a, b = q if isinstance(q, tuple) else (q, 0, 1)
        u = u0 + (u1 - u0) * f
        if self.fine:
            w.slab(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a + (fw if a == 0 else 0), z0 + (z1 - z0) * b - (fw if b == 1 else 0), d, e - .02, frame, "FLR")
        else:
            w.rect(u - bar / 2, u + bar / 2, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b, frame, e)
    self.tint, self.vary = t, vr
    p = w.P((u0 + u1) / 2, z0, 0)
    r = random.Random(f"{p[0]:.2f},{p[1]:.2f},{z0:.2f}")
    if not shop and self.fine and r.random() < .42:      # a roller blind, some way down
        k = r.choice((.12, .2, .3, .45, .55, .7, .85))
        zb = z1 - (z1 - z0) * k
        with self.paint(r.choice(((.72, .68, .58), (.78, .76, .70), (.62, .60, .52), (.55, .62, .55))), 0):
            w.rect(u0 + fw * .6, u1 - fw * .6, zb, z1 - fw, blind(), d - .10)
        with self.paint((.25, .22, .18), 0):
            w.slab(u0 + fw * .6, u1 - fw * .6, zb - .025, zb, d - .115, d - .085, paint(), "FTB")


def engine_mode(windows=True):
    """the builder records each face's word; windows=True: classic windows get real glass (the hero builds the rooms behind them)"""
    CM.raw = _raw_word
    if windows:
        CM.window = window
        classic.rooms_mat = pane


# ------------------------------------------------------------------ insides

def quad(B, pts, mat, uv=None):
    B.raw(list(pts), [[0, 1, 2, 3]], [uv or _uv(pts)], mat)


def _uv(pts):
    """metres in the plane of the quad: u along its first edge"""
    a, b, d = (Vector(pts[i]) for i in (0, 1, 3))
    e = (b - a)
    e = e.normalized() if e.length > 1e-9 else Vector((1, 0, 0))
    n = e.cross(d - a)
    f = n.cross(e).normalized() if n.length > 1e-9 else Vector((0, 0, 1))
    return [((Vector(p) - a).dot(e), (Vector(p) - a).dot(f)) for p in pts]


def lining(B, P, U, Z, holes, mat, step=None):
    """inside face of a wall: P(u, z) a point of it, the faces turned to the room (the side to the left of growing u); holes (u0, u1, z0, z1)"""
    hs = [(max(h[0], U[0]), min(h[1], U[1]), max(h[2], Z[0]), min(h[3], Z[1])) for h in holes]
    hs = [h for h in hs if h[1] - h[0] > 1e-3 and h[3] - h[2] > 1e-3]
    us = sorted({U[0], U[1], *[h[0] for h in hs], *[h[1] for h in hs]})
    if step:
        more = []
        for a, b in zip(us, us[1:]):
            n = max(1, math.ceil((b - a) / step - 1e-6))
            more += [a + (b - a) * i / n for i in range(1, n)]
        us = sorted(set(us) | set(more))
    for a, b in zip(us, us[1:]):
        if b - a < 1e-4:
            continue
        z = Z[0]
        for h in sorted((h for h in hs if h[0] < b - 1e-5 and h[1] > a + 1e-5), key=lambda h: h[2]):
            if h[2] > z + 1e-4:
                quad(B, [P(a, z), P(a, h[2]), P(b, h[2]), P(b, z)], mat)
            z = max(z, h[3])
        if Z[1] > z + 1e-4:
            quad(B, [P(a, z), P(a, Z[1]), P(b, Z[1]), P(b, z)], mat)


def jambs(B, w, u0, u1, z0, z1, dg, dt, mat, sill=None, step=None):
    """the inner part of an opening's reveal, from the pane's plane dg to the inside face dt (dt < dg); `sill`: a board on its foot"""
    if dg - dt < .02:
        return
    P = w.P
    us = [u0, u1]
    if step:
        n = max(1, math.ceil((u1 - u0) / step))
        us = [u0 + (u1 - u0) * i / n for i in range(n + 1)]
    quad(B, [P(u0, z0, dg), P(u0, z0, dt), P(u0, z1, dt), P(u0, z1, dg)], mat)
    quad(B, [P(u1, z0, dt), P(u1, z0, dg), P(u1, z1, dg), P(u1, z1, dt)], mat)
    for a, b in zip(us, us[1:]):
        quad(B, [P(a, z1, dt), P(b, z1, dt), P(b, z1, dg), P(a, z1, dg)], mat)
        if not sill:
            quad(B, [P(a, z0, dg), P(b, z0, dg), P(b, z0, dt), P(a, z0, dt)], mat)
    if sill:
        e = dt - .035
        for a, b in zip(us, us[1:]):
            quad(B, [P(a, z0, dg), P(b, z0, dg), P(b, z0, e), P(a, z0, e)], sill)
        quad(B, [P(u0 - .03, z0 - .03, e), P(u1 + .03, z0 - .03, e), P(u1 + .03, z0, e), P(u0 - .03, z0, e)], sill)


class Frame:
    """a room's own axes on the plan: o, eu along the wall, ev into the room"""

    def __init__(self, o, eu, ev):
        self.o, self.eu, self.ev = Vector(o[:2]), Vector(eu[:2]).normalized(), Vector(ev[:2]).normalized()
        self.flip = self.eu.x * self.ev.y - self.eu.y * self.ev.x < 0

    def P(self, u, v, z):
        p = self.o + self.eu * u + self.ev * v
        return (p.x, p.y, z)

    def box(self, B, u, v, z, su, sv, sz, mat, faces="xXyYzZ"):
        """box from (u, v, z) to (u + su, v + sv, z + sz) in the room's axes"""
        P = self.P
        a, b, c, e, f, g = u, u + su, v, v + sv, z, z + sz
        F = {"x": [(a, e, f), (a, c, f), (a, c, g), (a, e, g)], "X": [(b, c, f), (b, e, f), (b, e, g), (b, c, g)],
             "y": [(a, c, f), (b, c, f), (b, c, g), (a, c, g)], "Y": [(b, e, f), (a, e, f), (a, e, g), (b, e, g)],
             "z": [(a, e, f), (b, e, f), (b, c, f), (a, c, f)], "Z": [(a, c, g), (b, c, g), (b, e, g), (a, e, g)]}
        for k in faces:
            q = [P(*p) for p in F[k]]
            quad(B, q[::-1] if self.flip else q, mat)


# ------------------------------------------------------------------ furniture

def desk(B, R, u, v, z, r, mats):
    """an oak desk of about 1910: a top with a lip, a pedestal of drawers with brass knobs on the right, two turned legs on the left; a swivel
    chair of bent wood with a round seat and a back of spindles; papers, now and then a green-shaded lamp"""
    W, D = r.choice(((1.4, .7), (1.6, .8), (1.2, .65)))
    top, leg, brass = mats["oak"], mats["dark"], mats["brass"]
    wood = r.choice(((.30, .18, .09), (.24, .14, .07), (.36, .23, .12)))
    with B.paint(wood, .04):
        R.box(B, u, v, z + .71, W, D, .035, top)
        R.box(B, u + .03, v + .03, z + .66, W - .06, D - .06, .05, top, "xXyY")         # the apron under the top
        R.box(B, u + W - .45, v + .04, z, .42, D - .08, .66, top, "xXyY")               # the pedestal
        for x in (u + .07, ):
            for y in (v + .07, v + D - .07):
                p = R.P(x, y, 0)
                B.cyl((p[0], p[1], z), (p[0], p[1], z + .66), .022, .032, top, 8)
        R.box(B, u + .05, v + D - .05, z + .3, W - .5, .02, .36, top, "yY")              # the modesty board
    with B.paint(tuple(c * .72 for c in wood), .03):                                     # drawer fronts, set in a little
        for i in range(3):
            R.box(B, u + W - .42, v + D - .045, z + .06 + i * .2, .36, .01, .17, top, "Y")
    with B.paint((.45, .33, .16), 0):
        for i in range(3):
            R.box(B, u + W - .25, v + D - .03, z + .14 + i * .2, .025, .02, .02, brass, "xXYZ")
    cu, cv = u + W * .4, v + D + .22 + r.random() * .25                                  # the chair
    c = R.P(cu, cv, 0)
    with B.paint((.08, .06, .05), .05):
        B.cyl((c[0], c[1], z + .12), (c[0], c[1], z + .40), .025, .025, leg, 6)
        for k in range(4):
            a = .6 + k * math.pi / 2
            q = (c[0] + .28 * math.cos(a), c[1] + .28 * math.sin(a))
            B.cyl((c[0], c[1], z + .12), (q[0], q[1], z + .02), .016, .012, leg, 5)
    with B.paint(tuple(x * .9 for x in wood), .04):
        B.cyl((c[0], c[1], z + .40), (c[0], c[1], z + .45), .23, .23, top, 14, True, True)
        f = -1 if R.flip else 1
        back = [(c[0] + .21 * (R.eu.x * math.cos(t) + R.ev.x * math.sin(t)), c[1] + .21 * (R.eu.y * math.cos(t) + R.ev.y * math.sin(t))) for t in [math.pi * (.15 + .7 * i / 6) for i in range(7)]]
        B.tube([(x, y, z + .80) for x, y in back], .022, top, 6)
        for x, y in back[1:-1]:
            B.cyl((x, y, z + .45), (x, y, z + .80), .008, .008, top, 4)
        for x, y in (back[0], back[-1]):
            B.cyl((x, y, z + .45), (x, y, z + .80), .016, .016, top, 5)
    if r.random() < .6:                                                                  # papers, a blotter, a lamp
        with B.paint((.75, .74, .7), .1):
            R.box(B, u + .2, v + .15, z + .745, .3, .22, .015, mats["paper"], "Z")
        with B.paint((.16, .22, .14), .05):
            R.box(B, u + W * .3, v + .18, z + .745, .5, .36, .004, mats["paper"], "Z")
        if r.random() < .5:
            g = R.P(u + W * .75, v + .15, 0)
            with B.paint((.45, .33, .16), 0):
                B.cyl((g[0], g[1], z + .745), (g[0], g[1], z + .76), .07, .07, brass, 10, False, True)
                B.cyl((g[0], g[1], z + .76), (g[0], g[1], z + .98), .01, .01, brass, 5)
            with B.paint((.05, .22, .1), .05):
                B.cyl((g[0], g[1], z + .96), (g[0], g[1], z + 1.04), .12, .05, mats["paper"], 10, True, True)


def shelf(B, R, u, v, z, r, mats, w=.9, d=.32, h=2.0):
    m = mats["oak"]
    with B.paint(r.choice(((.38, .24, .12), (.6, .58, .52), (.3, .19, .1))), .03):
        R.box(B, u, v, z, .025, d, h, m)
        R.box(B, u + w - .025, v, z, .025, d, h, m)
        R.box(B, u + .025, v, z + h - .025, w - .05, d, .025, m, "yzZ")
        R.box(B, u + .025, v + d - .01, z, w - .05, .01, h, m, "y")
        n = 5
        for i in range(n):
            R.box(B, u + .025, v, z + .06 + i * (h - .1) / n, w - .05, d, .022, m, "yzZ")
    for i in range(n - 1):                         # books, a row on each shelf
        zz = z + .082 + i * (h - .1) / n
        a = u + .03
        while a < u + w - .12:
            bw = .05 + r.random() * .25
            bh = .2 + r.random() * .12
            if r.random() < .8:
                with B.paint(r.choice(((.3, .06, .04), (.06, .12, .25), (.1, .2, .1), (.5, .4, .25), (.65, .62, .55), (.12, .1, .08))), .15):
                    R.box(B, a, v + .04, zz, min(bw, u + w - .03 - a), d - .07, bh, mats["paper"], "xXyZ")
            a += bw + .01


def cabinet(B, R, u, v, z, r, mats):
    with B.paint(r.choice(((.32, .34, .3), (.5, .5, .47), (.24, .27, .25))), .02):
        R.box(B, u, v, z, .47, .62, 1.33, mats["steel"], "xXyZ")
        for i in range(4):
            R.box(B, u + .03, v - .012, z + .05 + i * .32, .41, .012, .28, mats["steel"], "yxXzZ")


def plant(B, R, u, v, z, r, mats):
    with B.paint((.32, .16, .1), .05):
        R.box(B, u, v, z, .34, .34, .32, mats["clay"], "xXyYZ")
    with B.paint(r.choice(((.05, .1, .03), (.07, .13, .04))), .2):
        c = R.P(u + .17, v + .17, 0)
        B.sphere((c[0], c[1], z + .32 + .38), .32 + .1 * r.random(), mats["leaf"], 7, 5, sz=1.4)


def pendant(B, at, zc, drop, r, mats, h):
    """a white glass globe on a cord, its light in LIGHTS on the hours h"""
    x, y = at
    g = .15
    zc0 = zc - drop
    with B.paint((.1, .1, .1), 0):
        B.cyl((x, y, zc - .03), (x, y, zc), .06, .06, mats["dark"], 10, True, False)
        B.cyl((x, y, zc0 + g + .05), (x, y, zc - .03), .005, .005, mats["dark"], 4)
    with B.paint((.45, .33, .16), 0):             # the brass gallery that holds the globe
        B.cyl((x, y, zc0 + g * .86), (x, y, zc0 + g + .05), .062, .045, mats["brass"], 12, True, True)
    was = getattr(B, "word", 0)
    B.word = word(h)
    with B.paint((1, 1, 1), 0):
        B.sphere((x, y, zc0), g, mats["globe"], 12, 8)
    B.word = was
    light("point", (x, y, zc0), 1800, h, "globe in a room", inside=True, radius=g)


def room_mats():
    return dict(oak=plain("lme_oak", "#ffffff", .45, 0), dark=plain("lme_dark", "#ffffff", .5, 0), paper=plain("lme_paper", "#ffffff", .8, 0),
                steel=plain("lme_steel", "#ffffff", .38, .0), clay=plain("lme_clay", "#ffffff", .75, 0), leaf=plain("lme_leaf", "#ffffff", .6, 0),
                globe=lamp_mat("lme_globe", 1780), floor=wood(), wall=paint(), ceil=emat("lme_ceiling", "#ffffff", .8, 0),
                brass=plain("lme_brass", "#ffffff", .35, 1.0))

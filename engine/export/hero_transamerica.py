"""Blender, CPU: the Transamerica Pyramid for the engine. The script's own building (blender/landmarks/transamerica.py): the precast frames, the 3,300 windows
in their sloped reveals, the wings and the spire, here with tinted glass in bronze frames, some blinds down. Behind the glass of the lobby and the three
floors in the base the offices: carpet, a ceiling of tiles with rows of lit troffers (lit surfaces; one rect light per side and floor stands for them,
on the floor's hours), the core, low partitions and desks. From the fifth floor up (nobody looks into an office that high from the street) an opaque
skin 0.3 m behind the glass, its floors lit on the hours of BUILDINGS' offices (lm_skin). The crown of bare aluminium (no glow: floodlights on the top
cornice light it), the lamps under the frames of the arcade and the beacon on the tip are lights.
Round it the script's plaza and Redwood Park (transamerica.grounds): granite paving, beds with ferns, sorrel and rhododendrons, the fountain
(its water real glass over the pebbles, the jets thin), benches, lanterns (lights), fences and the annex.

Floors: sill at 2.11 + 4.13 k as the script measured; floor 0.75 m under the sill, ceiling 0.1 m over the head of the window."""
import math
import random
import zlib

from mathutils import Vector

import landmarks_engine as LE
import lm_skin as SK
import transamerica as TA
from lkit import plain

H = lambda *x: zlib.crc32(repr(x).encode())
hw = TA.hw
NIGHT = (17.5, 7.0)


def tinted():
    """grey-bronze tinted glass of 1972"""
    return LE.emat("lme_glass_tinted", "#ffffff", .02, 0, flags=["glass"], base=[.46, .44, .40])


class Proxy:
    """TA.M: the sheet of painted windows becomes tinted glass, the rest as before"""

    def __init__(self, M):
        self.M = M

    def __getattr__(self, k):
        return tinted() if k == "tower_windows" else getattr(self.M, k)


def glows(name, color="#ffffff", rough=.5, metal=0.0, emit=None, strength=1.0, double=False):
    """TA.plain: what glowed in the game is a lamp (with a light of its own, see lights()) or bare metal"""
    if name == "transamerica_lamp_glow":
        return LE.lamp_mat("lme_ta_arcade", 9000)
    if name == "transamerica_beacon_glow":
        return LE.lamp_mat("lme_ta_beacon", 25000, (1, .97, .92))
    if name == "transamerica_spire_glow":
        return plain("lme_ta_alu", "#aab4b8", .34, .85)
    if name == "aviation_glow":
        return LE.emat("lme_aviation", "#ffffff", .3, 0, flags=["timed"], emit=[3000, 120, 40])
    if name == "transamerica_parklamp_glow":
        return LE.lamp_mat("lme_ta_parklamp", 12000)
    if name == "transamerica_door_glass":
        return LE.pane()
    if name == "lm_water":                                    # the pool: clear water over its pebbles, one sheet
        return LE.emat("lme_ta_pool", "#ffffff", .02, 0, flags=["glass"], base=[.62, .72, .66])
    if name == "transamerica_fountain_jet":
        return LE.emat("lme_ta_jet", "#f4f7f7", .45, 0, flags=["thin"], p=[.55] + [0] * 11)
    return plain(name, color, rough, metal, emit, strength, double)


def mats():
    M = LE.room_mats()
    M.update(carpet=LE.emat("lme_carpet", "#ffffff", .95, 0), tiles=LE.emat("lme_ceiling_tiles", "#ffffff", .9, 0),
             troffer=LE.lamp_mat("lme_troffer", 1500, (1, .93, .82)), bronze=plain("lme_bronze_frame", "#ffffff", .4, .8),
             panel=LE.emat("lme_panel", "#ffffff", .9, 0), granite=plain("lme_lobby_floor", "#ffffff", .15, 0),
             down=LE.lamp_mat("lme_downlight", 6000, (1, .85, .65)))
    return M


def build(B):
    LE.engine_mode()
    TA.M = Proxy(TA.M)
    TA.plain = glows
    TA.HALL.mat = LE.pane
    M = mats()
    B.word = LE.word(NIGHT)
    TA.base(B)
    B.word = 0
    tower(B, M)
    for i, (z0, z1) in enumerate(((4.4, 8.4), (8.9, 12.9), (13.3, 17.35))):         # the three floors in the base
        office(B, M, 16.6, 16.6, z0 - .45, z1 - .1, random.Random(H("base", i)), ("base", i), core=7.5)
    lobby(B, M)
    TA.wings(B)
    B.word = LE.word(NIGHT)
    TA.spire(B)
    B.word = LE.word(NIGHT)
    TA.grounds(B)                                             # the plaza, Redwood Park, the annex (the lanterns' glass keeps the night's hours)
    B.word = 0
    body(B)
    lights(B)


def body(B):
    """the opaque skin 0.3 m behind the glass of the tower's floors (5 to 47), their lit hours on it (lm_skin): from the street nobody looks into
    an office that high, far off (tools/lumps.ts drops the frames and panes first) it keeps the pyramid whole"""
    def ring(z):
        h = hw(z) - .55 - SK.GAP
        return [(h, h), (-h, h), (-h, -h), (h, -h)]
    floors = []
    for f in range(5, 48):
        zs, zh = TA.S0 + f * TA.FL, TA.S0 + f * TA.FL + 2.35
        zn = TA.S0 + (f + 1) * TA.FL if f < 47 else TA.Z_SPIRE - .1
        floors.append((zs, zh, zn, ring, None))
    SK.skin(B, "transamerica", floors)
    # and a closed frustum 0.35 m behind the skin: far off the engine's shapes thin the skin's bands, this keeps the pyramid whole
    z0, z1 = floors[0][0] + .05, floors[-1][2] - .05
    a, b = hw(z0) - .55 - SK.GAP - .35, hw(z1) - .55 - SK.GAP - .35
    sq = lambda h, z: [(h, h, z), (-h, h, z), (-h, -h, z), (h, -h, z)]
    V = sq(a, z0) + sq(b, z1)
    F = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]]
    U = [[(V[i][0] + V[i][1], V[i][2]) for i in f] for f in F]
    with B.paint((.10, .13, .16), 0):
        B.raw(V, F, U, plain("lm_core", "#ffffff", .85, 0))


def tower(B, M):
    """the script's floors (transamerica.build) with glass, frames and blinds; behind them the skin (body)"""
    C, G = TA.M.smooth, tinted()
    q, FL, S0, BAY = TA.q, TA.FL, TA.S0, TA.BAY
    for f in range(5, 48):
        zs, zh, zn = S0 + f * FL, S0 + f * FL + 2.35, S0 + (f + 1) * FL
        for k in range(4):
            w = hw(zs)
            n = int((2 * w - 1.7) / BAY)
            e = n * BAY / 2
            wing = k in TA.WING and hw(zs) < TA.WING[k] + .3
            B.tint, B.vary = (1, 1, 1), 0
            q(B, k, [(-e, zs, -.55), (e, zs, -.55), (e, zh, -.55), (-e, zh, -.55)], G)
            B.tint = (.16, .12, .08)                       # bronze frame: head and sill rails, the stiles beside each pane
            for z0, z1 in ((zs, zs + .07), (zh - .06, zh)):
                q(B, k, [(-e, z0, -.51), (e, z0, -.51), (e, z1, -.51), (-e, z1, -.51)], M["bronze"])
                q(B, k, [(-e, z1, -.51), (e, z1, -.51), (e, z1, -.55), (-e, z1, -.55)] if z0 == zs else [(-e, z0, -.55), (e, z0, -.55), (e, z0, -.51), (-e, z0, -.51)], M["bronze"])
            for i in range(n):
                u = -e + i * BAY
                for a in (u + .24, u + BAY - .29):
                    q(B, k, [(a, zs + .07, -.53), (a + .05, zs + .07, -.53), (a + .05, zh - .06, -.53), (a, zh - .06, -.53)], M["bronze"])
            B.tint = TA.CONC2
            q(B, k, [(-e, zs, .04), (e, zs, .04), (e, zs, -.55), (-e, zs, -.55)], C)
            q(B, k, [(-e, zh, -.55), (e, zh, -.55), (e, zh, .04), (-e, zh, .04)], C)
            for i in range(n + 1):
                u = -e + i * BAY
                if wing and abs(u) < TA.WW - .3:
                    continue
                B.tint, B.vary = TA.CONC, .06
                a, b = .13, .24
                q(B, k, [(u - a, zs), (u + a, zs), (u + a, zh), (u - a, zh)], C)
                q(B, k, [(u - b, zs, -.55), (u - a, zs), (u - a, zh), (u - b, zh, -.55)], C)
                q(B, k, [(u + a, zs), (u + b, zs, -.55), (u + b, zh, -.55), (u + a, zh)], C)
                if i < n:
                    m0, m1 = u + .015, u + BAY - .015
                    ca, cz = .44, .72
                    zt = zn if f < 47 else TA.Z_SPIRE
                    q(B, k, [(m0 + ca, zh, .04), (m1 - ca, zh, .04), (m1, zh + cz, .04), (m1, zt, .04), (m0, zt, .04), (m0, zh + cz, .04)], C)
                    B.tint = TA.CONC2
                    q(B, k, [(m0 - .02, zh, -.16), (m0 + ca, zh, .04), (m0, zh + cz, .04)], C)
                    q(B, k, [(m1 - ca, zh, .04), (m1 + .02, zh, -.16), (m1, zh + cz, .04)], C)
            zt = zn if f < 47 else TA.Z_SPIRE
            B.tint, B.vary = TA.DARK, 0
            q(B, k, [(-e - .13, zh, -.17), (e + .13, zh, -.17), (e + .13, zt, -.03), (-e - .13, zt, -.03)], C)
            B.tint = TA.CONC
            for s in (-1, 1):
                p = [(s * (e + .13), zs, .04), (s * (hw(zs) + .04), zs, .04), (s * (hw(zt) + .04), zt, .04), (s * (e + .13), zt, .04)]
                q(B, k, p if s > 0 else p[::-1], C)
                p = [(s * (e + .13), zs, -.2), (s * (e + .13), zs, .04), (s * (e + .13), zt, .04), (s * (e + .13), zt, -.2)]
                q(B, k, p if s > 0 else p[::-1], C)
            blinds(B, k, n, e, zs, zh, M, random.Random(H("blind", f, k)))
    B.tint = TA.CONC2
    rr = hw(TA.Z_SPIRE) + .04
    B.flat([TA.rect_ring(-rr, -rr, rr, rr), TA.rect_ring(-TA.hs(TA.Z_SPIRE) + .1, -TA.hs(TA.Z_SPIRE) + .1, TA.hs(TA.Z_SPIRE) - .1, TA.hs(TA.Z_SPIRE) - .1)], TA.Z_SPIRE, C)


def blinds(B, k, n, e, zs, zh, M, r):
    """roller blinds behind some of the panes of one floor and side, each pulled down as far as someone left it"""
    for i in range(n):
        if r.random() > .38:
            continue
        u = -e + i * TA.BAY
        a, b = u + .29, u + TA.BAY - .29
        zb = zh - (zh - zs) * r.choice((.1, .2, .3, .5, .7, .9))
        with B.paint(r.choice(((.62, .6, .55), (.7, .68, .63), (.5, .48, .44))), 0):
            TA.q(B, k, [(a, zb, -.66), (b, zb, -.66), (b, zh - .02, -.66), (a, zh - .02, -.66)], LE.blind())


def office(B, M, hf, hc, zf, zc, r, key, core):
    """one open floor of offices inside a square plate: half width hf at the floor and hc at the ceiling (the walls lean in), a core of half width `core`"""
    sq = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]
    with B.paint(r.choice(((.12, .13, .16), (.16, .13, .1), (.13, .15, .14), (.2, .19, .17))), .02):
        B.flat([sq(hf), sq(core)], zf, M["carpet"])
    with B.paint((.78, .78, .76), 0):
        B.flat([sq(hc), sq(core)], zc, M["tiles"], up=False)
    with B.paint((.62, .6, .56), 0):                  # the core
        for k in range(4):
            R = side(k, core)
            R.box(B, -core, -.0, zf, 2 * core, .01, zc - zf, M["wall"], "y")
    with B.paint((.2, .17, .14), 0):
        for k in range(4):
            R = side(k, core)
            for u in (-core * .5, core * .45):
                R.box(B, u - .45, -.012, zf, .9, .012, 2.1, M["wall"], "y")
    # troffers on a grid of 2.4 m; each side in zones of about 16 m with hours of their own, one rect light standing for the troffers of a zone
    for k in range(4):
        R = side(k, hc - .4)
        cells = []
        v = .8
        while v < hc - core - .8 - .4:
            L = hc - .4 - v - .3
            m = int(2 * L / 2.4)
            cells += [(-L + (i + .5) * 2 * L / m, v) for i in range(m)]
            v += 2.4
        if not cells:
            continue
        L0 = hc - .4
        nz = max(1, round(2 * L0 / 16))
        for z in range(nz):
            a, b = -L0 + 2 * L0 * z / nz, -L0 + 2 * L0 * (z + 1) / nz
            mine = [c for c in cells if a <= c[0] < b]
            if not mine:
                continue
            h = LE.hours(r)
            B.word = LE.word(h)
            with B.paint((1, 1, 1), 0):
                for u, v in mine:
                    p = [R.P(u - .6, v - .3, zc - .01), R.P(u + .6, v - .3, zc - .01), R.P(u + .6, v + .3, zc - .01), R.P(u - .6, v + .3, zc - .01)]
                    LE.quad(B, p[::-1] if not R.flip else p, M["troffer"])
            B.word = 0
            us, vs = [c[0] for c in mine], [c[1] for c in mine]
            LE.light("rect", R.P((min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2, zc - .02), len(mine) * 3500, h, "troffers of a zone of an office floor", kelvin=3500, inside=True,
                     dir=[0, 0, -1], size=[round(max(us) - min(us) + 1.2, 2), round(max(vs) - min(vs) + .6, 2)], right=[R.eu.x, R.eu.y, 0])
        furnish(B, M, k, hf, core, zf, r)


def side(k, h):
    """the frame of one side of the plate: u along the side, v inward from its edge at half width h"""
    (ux, uy), (nx, ny) = TA.DIR[k]
    return LE.Frame((nx * h, ny * h), (ux, uy), (-nx, -ny))


def furnish(B, M, k, hf, core, zf, r):
    """desks along the windows and low partitions: one row of workplaces, a second where the plate is deep"""
    R = side(k, hf)
    D = hf - core
    rows = [1.3] if D < 8 else [1.3, 5.9] if D < 12.6 else [1.3, 5.9, 10.5]
    for v0 in rows:
        if v0 + 3.3 > D - .8:
            break
        L = hf - v0 - 3.0
        if L < 1.5:
            continue
        with B.paint(r.choice(((.42, .4, .36), (.3, .33, .36), (.45, .38, .3))), .03):
            R.box(B, -L, v0 + 1.6, zf, 2 * L, .06, 1.25, M["panel"], "yYZxX")
            n = int(2 * L / 2.4)
            for i in range(n + 1):
                u = -L + i * 2 * L / n
                R.box(B, u - .03, v0, zf, .06, 1.6, 1.25, M["panel"], "xXZy")
                if v0 + 3.4 < D - .6:
                    R.box(B, u - .03, v0 + 1.66, zf, .06, 1.6, 1.25, M["panel"], "xXZY")
        with B.paint(r.choice(((.55, .5, .42), (.62, .6, .55))), .03):
            for i in range(n):
                u = -L + (i + .5) * 2 * L / n
                R.box(B, u - .9, v0 + .95, zf + .72, 1.8, .65, .03, M["oak"], "yZ")
                if v0 + 3.4 < D - .6:
                    R.box(B, u - .9, v0 + 1.66, zf + .72, 1.8, .65, .03, M["oak"], "YZ")
        with B.paint((.05, .05, .05), .1):
            for i in range(n):
                if r.random() < .7:
                    u = -L + (i + .5) * 2 * L / n + r.uniform(-.5, .5)
                    R.box(B, u - .25, v0 + .2 + r.random() * .4, zf, .5, .5, .9, M["dark"], "xXyYZ")


def lobby(B, M):
    """the hall behind the glass of the ground floor: polished floor, a dark core, downlights"""
    r = random.Random(1972)
    R0 = 16.9
    sq = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]
    with B.paint((.18, .17, .16), 0):
        B.flat([sq(R0), sq(7.5)], -.04, M["granite"])
    with B.paint((.8, .79, .76), 0):
        B.flat([sq(R0), sq(7.5)], 3.38, M["tiles"], up=False)
    with B.paint((.16, .1, .06), .02):
        for k in range(4):
            side(k, 7.5).box(B, -7.5, 0, -.04, 15, .01, 3.42, M["oak"], "y")
    h = (0, 24)
    for k in range(4):
        R = side(k, R0)
        B.word = LE.word(h)
        pts = []
        for v in (2.0, 5.0, 8.0):
            L = R0 - v - .5
            m = max(1, int(2 * L / 3.0))
            for i in range(m):
                pts.append((-L + (i + .5) * 2 * L / m, v))
        with B.paint((1, 1, 1), 0):
            for u, v in pts:
                c = R.P(u, v, 3.37)
                B.cyl((c[0], c[1], 3.36), (c[0], c[1], 3.37), .09, .09, M["down"], 12, True, False)
        B.word = 0
        vm = 5.0
        LE.light("rect", R.P(0, vm, 3.35), len(pts) * 1200, h, "downlights of the lobby", kelvin=3000, inside=True, dir=[0, 0, -1], size=[round(2 * (R0 - vm - .5), 2), 6.2], right=[R.eu.x, R.eu.y, 0])


def lights(B):
    """lamps under the frames of the arcade (one spot for each cluster of four), floodlights for the crown, the beacon"""
    ZB = 5.35
    for x, y in TA.tetrapods():
        LE.light("spot", (x, y, ZB - .95), 4 * 2200, NIGHT, "lamps under a frame of the arcade", kelvin=3000, dir=[0, 0, -1], angle=[35, 70], radius=.3)
    for k in range(4):
        (ux, uy), (nx, ny) = TA.DIR[k]
        for s in (-1, 1):
            r = hw(TA.Z_SPIRE) - .3
            o = 4.3 if k in TA.WING else 2.4
            p = (nx * r + ux * s * o, ny * r + uy * s * o, TA.Z_SPIRE + .5)
            tgt = Vector((nx * TA.hs(226), ny * TA.hs(226), 226)) + Vector((ux, uy, 0)) * s * 1.2
            d = (tgt - Vector(p)).normalized()
            LE.light("spot", p, 24000, NIGHT, "floodlight on the crown", kelvin=4000, dir=list(d), angle=[8, 20], radius=.15)
    LE.light("point", (0, 0, TA.Z_TIP + .38), 8000, NIGHT, "beacon on the tip", kelvin=5000, radius=.3)
    for x, y, z in TA.PARK_LAMPS:
        LE.light("point", (x, y, z), 3000, NIGHT, "lantern in Redwood Park", kelvin=2700, radius=.12)

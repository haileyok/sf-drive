"""City Hall, 1915: granite, four fronts, dome of 94 m.   blender -b -P blender/landmarks/city_hall.py -- [--sheet]

Plan and heights from the lidar of 2023 (base_y = lowest ground, 17.41): the building mirrors about both axes, so one quarter is drawn and turned.
Levels: street 2.2 (Polk) / 2.7 (Van Ness), landing 3.7 / 4.4, ground floor 4.5 to 10.9, columns 10.9 to 20.2, cornice 22.1, parapet 26.1;
middle: columns 10.9 to 24.2, cornice 27.2, gable 32.4; octagon 34.6, drum columns 41.2 to 49.3, attic 56.3, dome to 70.5, lantern to 80, tip 93.4.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa

_F = 1.45  # the middle of the building lies so far in front of the middle of the outline
S = Site("city_hall", -281.67 + _F * math.sin(1.4054), 107.96 + _F * math.cos(1.4054), math.degrees(1.4054), 17.41, "lidar 2023; front = Polk Street")
ST, ST2, ST3 = col("#b7b3a8"), col("#aeaaa0"), col("#a29e95")  # granite, a little warmer than grey
BLUE, OLD = raw("#1c364c"), raw("#dcbf88")      # the iron of the doors; their gilding, which is old and pale
STAIR = Lobby("city_hall_rooms_windows", (10.4, 7.2, 13), ("museum",), 1.6, .25)
LEAD, TEAL, DK = col("#62625f"), raw("#2b4b57"), raw("#4a4a45")
A = lambda: M.ashlar
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
RM = Rooms(5, .38, .62)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)

# plan of a quarter, (x, forward), from the middle of the front to the middle of the side
GW = [(14.35, 42.75), (48.0, 42.75), (48.0, 43.65), (57.95, 43.65), (57.95, 42.75), (59.55, 42.75), (59.55, 41.75)] + arcpts(61.85, 41.75, 2.3, 180, 270, 5)[1:] + [(63.1, 39.45), (63.1, 22.5), (61.5, 22.5), (61.5, 0)]
EN = [(14.3, 42.3), (48.2, 42.3), (48.2, 43.4), (57.65, 43.4), (57.65, 42.35), (59.35, 42.35), (59.35, 41.75)] + arcpts(61.85, 41.75, 2.5, 180, 270, 5)[1:] + [(62.9, 39.25), (62.9, 22.65), (61.22, 22.65), (61.22, 0)]
AT = [(14.3, 40.95), (59.4, 40.95), (60.9, 39.5), (60.9, 0)]  # attic behind the balustrade
UP = [(14.3, 40.95), (48.9, 40.95), (48.9, 41.7), (57.3, 41.7), (57.3, 40.95), (59.1, 40.95), (59.1, 41.75)] + arcpts(61.85, 41.75, 2.75, 180, 270, 5)[1:] + [(61.3, 39.0), (61.3, 23.2), (61.0, 23.2), (61.0, 0)]


def half(q):
    """quarter -> the open run round the right half, from the front to the back"""
    a = [(x, -y) for x, y in q]
    b = [(x, y) for x, y in q[::-1]]
    return a + (b[1:] if abs(q[-1][1]) < 1e-6 else b)


def offset(p, d):
    """the open run p moved outwards by d, corners mitred"""
    out = []
    N = []
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        l = math.hypot(x1 - x0, y1 - y0)
        N.append(((y1 - y0) / l, -(x1 - x0) / l))
    for i, (x, y) in enumerate(p):
        a, b = N[max(0, i - 1)], N[min(len(N) - 1, i)]
        k = d / (1 + a[0] * b[0] + a[1] * b[1])
        out.append((x + (a[0] + b[0]) * k, y + (a[1] + b[1]) * k))
    return out


def both(B, fn):
    for f in (False, True):
        with B.put(flip=f):
            fn()


CORN = [(-1.6, 0), (0, 0), (.0, .33), (.05, .34), (.05, .66), (.12, .69), (.12, .78), (.02, .80), (.02, 1.22), (.10, 1.25), (.15, 1.34), (.15, 1.46), (.84, 1.50), (.84, 1.70), (.90, 1.72), (.95, 1.80), (1.02, 1.86), (1.02, 1.92), (.3, 1.99)]


STR = [(.0, 9.92), (.06, 9.94), (.20, 10.0), (.26, 10.08), (.26, 10.16), (.10, 10.24), (.07, 10.28), (.07, 10.72), (.14, 10.76), (.20, 10.84), (.20, 10.93), (-1.9, 10.95)]  # string above the ground floor


def wing_window(B, w, c, k):
    """one bay above the ground floor: a tall window, a panel, a second window, both in frames"""
    u0, u1 = c - .86, c + .86
    for z0, z1, top in ((11.05, 15.05, 1), (16.72, 19.45, 0)):
        B.tint = ST
        w.reveal(u0, u1, z0, z1, 0, -.42, A())
        B.window(w, u0, u1, z0, z1, -.42, RM(), IRON(), raw("#cfcabb"), bars=((.5, 0, .76),) if top else (), rails=(.76,) if top else (.52,), fw=.09)
        B.tint = ST2
        B.surround(w, u0, u1, z0, z1, A(), .26, .09, 0 if top else .16, two=bool(top))
    B.tint = ST2
    w.slab(u0 - .1, u1 + .1, 15.55, 16.3, 0, .05, A())
    if k:
        B.plate(w, "festoon", c, 19.68, 1.5, .012, .42)


def small_rail(B, w, c, z, half_, d):
    """iron balcony before a window: bars with sunflowers"""
    with B.paint(TEAL, 0):
        P = IRON()
        for q in (.05, .30, .78, .90) if B.fine else (.05, .90):
            w.slab(c - half_, c + half_, z + q, z + q + .035, d - .02, d + .02, P, "FTB" if B.fine else "F")
        n = 9
        for i in range(n + 1 if B.fine else 0):
            u = c - half_ + 2 * half_ * i / n
            w.slab(u - .014, u + .014, z + .08, z + .9, d - .012, d + .012, P, "F")
        for q in (-1, 1):
            w.slab(c + q * half_ - .03, c + q * half_ + .03, z, z + .98, d - .03, d + .03, P, "FLRT" if B.fine else "F")
    with B.paint(GOLD, 0):
        for i in range(3):
            B.carve(w, "sunflower", c + (i - 1) * half_ * .62, z + .32, .46, d + .02)


def ground_bay(B, w, c, mask, hw=.875, z0=5.4, z1=9.05):
    """ground floor window of the rusticated wall: reveal, wedge blocks, keystone with a head"""
    B.tint = ST
    w.reveal(c - hw, c + hw, z0, z1, 0, -.75, A(), "LRTB")
    B.window(w, c - hw, c + hw, z0, z1, -.75, RM(), IRON(), raw("#b9b4a4"), bars=((.5, 0, .74),), rails=(.74,), fw=.10, deep=.10, bar=.07)
    B.tint = ST2
    B.voussoirs(w, c, hw, z1, 9.92, A(), 7, 0, .055, .16, splay=.42)
    w.slab(c - hw - .10, c + hw + .10, z0 - .22, z0, 0, .13, A())
    B.tint = col("#b3afa5")
    B.carve(w, "mask_m" if mask else "mask_f", c, 9.0, .80, .155, .9)


def quarter(B, front):
    """wing, corner pavilion, corner, and half of the side, to the right of the middle"""
    B.vary = .035
    # ---- ground floor
    w = Wall(B, (14.35, -42.75), (48.0, -42.75), uo=3)
    cs = [2.95 + 4.0 * i for i in range(8)]
    B.tint = ST
    B.rustic(w, 0, w.L, 4.55, 9.92, A(), [(c - .875, c + .875, 5.4, 9.92) for c in cs], 9, vert=1.9, top=True)
    for i, c in enumerate(cs):
        ground_bay(B, w, c, i % 2)
        w.rect(c - .875, c + .875, 5.10, 5.42, A())
        w.rect(c - 1.4, c + 1.4, 9.05, 9.92, A(), -.03)
    w = Wall(B, (48.0, -43.65), (57.95, -43.65), uo=40)
    B.tint = ST
    B.rustic(w, 0, w.L, 4.55, 9.92, A(), [(4.1, 5.9, 5.4, 9.92)], 9, vert=1.9, top=True)
    ground_bay(B, w, 5.0, 0, .9)
    w.rect(4.1, 5.9, 5.10, 5.42, A())
    w.rect(3.6, 6.4, 9.05, 9.92, A(), -.03)
    q = [(x, -y) for x, y in GW]
    for i, (a, b) in enumerate(zip(q, q[1:])):
        if i in (0, 2):
            continue
        w = Wall(B, a, b, uo=i * 1.7)
        B.tint = ST
        if i == len(q) - 4:  # side pavilion
            cs = [39.45 - .0 - v for v in (34.75, 30.7, 26.6)]
            B.rustic(w, 0, w.L, 4.55, 9.92, A(), [(c - .875, c + .875, 5.4, 9.92) for c in cs], 9, vert=1.9, top=True)
            for j, c in enumerate(cs):
                ground_bay(B, w, c, j % 2)
                w.rect(c - .875, c + .875, 5.10, 5.42, A())
                w.rect(c - 1.4, c + 1.4, 9.05, 9.92, A(), -.03)
        elif i == len(q) - 2:  # half of the middle of the side: five and a half bays, the last one is shared
            cs = [22.5 - .05 - v for v in (20.1, 16.08, 12.06, 8.04, 4.02)] + [22.5]
            H = [(c - .875, min(w.L, c + .875), 5.4, 9.92) for c in cs]
            B.rustic(w, 0, w.L, 4.55, 9.92, A(), H, 9, vert=1.9, top=True)
            for j, c in enumerate(cs):
                if c < w.L or front:
                    ground_bay(B, w, c, j % 2)
                w.rect(c - .875, min(w.L, c + .875), 5.10, 5.42, A())
                w.rect(c - 1.4, min(w.L, c + 1.4), 9.05, 9.92, A(), -.03)
        else:
            B.rustic(w, 0, w.L, 4.55, 9.92, A(), (), 9, vert=0 if w.L < 1.5 else 1.9, top=w.L > 1.5)
    # ---- upper floors: wing
    w = Wall(B, (14.3, -40.95), (48.9, -40.95), uo=9)
    cs = [3.0 + 4.0 * i for i in range(8)]
    B.tint = ST
    holes = [h for c in cs for h in ((c - .86, c + .86, 11.05, 15.05), (c - .86, c + .86, 16.72, 19.45))]
    B.opening(w, (0, w.L), (10.9, 20.25), holes, A(), depth=0)
    for i, c in enumerate(cs):
        wing_window(B, w, c, 1)
        small_rail(B, w, c, 10.97, 1.35, 1.30)
        B.tint = ST2
        for q in (-1, 1):  # flat strips behind the columns
            w.slab(c + q * 1.40 - .16, c + q * 1.40 + .16, 10.9, 20.25, 0, .10, A(), "FLR" if B.fine else "F")
    for i in range(9):
        B.tint = ST2
        B.doric(14.3 + 1.0 + 4.0 * i, -41.85, 10.9, 9.33, .56, A(), half=True, fl=18, seg=12)
    # ---- pavilion of the front
    w = Wall(B, (48.9, -41.7), (57.3, -41.7), uo=20)
    c = 53.0 - 48.9
    B.tint = ST
    B.opening(w, (0, w.L), (10.9, 20.25), [(c - .9, c + .9, 11.05, 15.05), (c - .9, c + .9, 16.72, 19.45)], A(), depth=0)
    wing_window(B, w, c, 1)
    small_rail(B, w, c, 10.97, 1.5, 1.5)
    B.tint = ST2
    for x, y in ((49.15, -42.95), (50.75, -42.95), (55.3, -42.95), (56.9, -42.95), (58.85, -41.9)):
        B.doric(x, y, 10.9, 9.33, .56, A(), half=True, fl=18, seg=12)
    p = [(x, -y) for x, y in UP]
    B.tint = ST
    B.vary = .02
    B.band(p[1:3], [(0, 10.9), (0, 20.25)], A(), closed=False)
    B.band(p[3:12], [(0, 10.9), (0, 20.25)], A(), closed=False)
    B.vary = .035
    # ---- pavilion of the side, seen from outside with its left end at the front
    w = Wall(B, (61.3, -39.0), (61.3, -23.2), uo=31)
    cs = [39.0 - v for v in (34.75, 30.7, 26.6)]
    B.tint = ST
    B.opening(w, (0, w.L), (10.9, 20.25), [h for c in cs for h in ((c - .86, c + .86, 11.05, 15.05), (c - .86, c + .86, 16.72, 19.45))], A(), depth=0)
    for c in cs:
        wing_window(B, w, c, 1)
        small_rail(B, w, c, 10.97, 1.35, 1.2)
    B.tint = ST2
    for v in (38.8, 36.8, 32.72, 28.65, 24.6, 22.95):
        with B.put(62.4, -v, 90):
            B.doric(0, 0, 10.9, 9.33, .56, A(), half=True, fl=18, seg=12)
    w = Wall(B, p[-3], p[-2])
    B.tint = ST
    w.rect(0, w.L, 10.9, 20.25, A())
    # ---- middle of the side: flat strips
    w = Wall(B, (61.0, -23.2), (61.0, 0), uo=50)
    cs = [23.2 - v for v in (20.1, 16.08, 12.06, 8.04, 4.02)] + [23.2]
    H = [h for c in cs for h in ((c - .86, min(w.L, c + .86), 11.05, 15.05), (c - .86, min(w.L, c + .86), 16.72, 19.45))]
    B.opening(w, (0, w.L), (10.9, 20.25), H, A(), depth=0)
    for c in cs:
        if c < w.L or front:
            wing_window(B, w, c, 1)
            small_rail(B, w, c, 10.97, 1.0, .42)
        B.tint = ST2
        for q in (-1, 1):
            u = c + q * 1.56
            if u < w.L:
                w.slab(u - .36, u + .36, 11.5, 19.7, 0, .20, A(), "FLR")
                w.slab(u - .43, u + .43, 10.9, 11.5, 0, .28, A(), "FLRT")
                w.slab(u - .44, u + .44, 19.7, 20.25, 0, .27, A(), "FLRB")
                w.slab(u - .39, u + .39, 19.45, 19.55, 0, .24, A(), "FLRTB") if B.fine else None
    # ---- attic
    w = Wall(B, (14.3, -40.95), (59.4, -40.95), uo=2)
    cs = [3.0 + 4.0 * i for i in range(8)] + [38.7]
    attic(B, w, cs)
    w = Wall(B, (60.9, -39.5), (60.9, 0), uo=77)
    cs = [39.5 - v for v in (34.75, 30.7, 26.6, 20.1, 16.08, 12.06, 8.04, 4.02)] + [39.5]
    attic(B, w, cs, front)
    w = Wall(B, (59.4, -40.95), (60.9, -39.5))
    B.tint = ST
    w.rect(0, w.L, 21.3, 25.0, A())
    # balustrade over the cornice of the wing and the pavilions
    B.vary, B.tint = .03, ST
    for i in range(8):
        w = Wall(B, (15.3 + 4 * i, -42.1), (19.3 + 4 * i, -42.1))
        B.balustrade(w, 0, 4.0, 22.12, 1.3, A(), n=9, r=.105, posts=(.72, .72), seg=4, t=.40)
    w = Wall(B, (14.3, -42.1), (15.3, -42.1))
    w.slab(0, 1, 22.12, 23.42, -.2, .24, A(), "FT")
    for i in range(3):
        v = (36.8, 32.72, 28.65)[i]
        w = Wall(B, (62.5, -v), (62.5, -(v - 4.07)))
        B.balustrade(w, 0, 4.07, 22.12, 1.3, A(), n=9, r=.105, posts=(.72, .72), seg=4, t=.40)
    B.band([(61.0, -39.05), (62.72, -39.05), (62.72, -36.8)], [(0, 22.05), (0, 23.42), (-.4, 23.42), (-.4, 22.05)], A(), closed=False)
    B.band([(62.72, -24.58), (62.72, -22.85), (61.0, -22.85)], [(0, 22.05), (0, 23.42), (-.4, 23.42), (-.4, 22.05)], A(), closed=False)
    B.band([(57.4, -43.1), (57.4, -42.1), (59.1, -42.1), (59.1, -41.3), (60.6, -39.4)], [(0, 22.05), (0, 23.42), (-.4, 23.42), (-.4, 22.05)], A(), closed=False)
    # small gable of the front pavilion
    gable(B, 52.95, -43.4, 22.1, 5.55, 2.25, .75)


def attic(B, w, cs, last=True):
    """low storey above the cornice: small windows between plain blocks"""
    B.tint, B.vary = ST, .03
    H = [(c - .62, min(w.L, c + .62), 22.85, 24.1) for c in cs]
    B.opening(w, (0, w.L), (21.3, 25.0), H, A(), depth=.32)
    for c in cs:
        if c < w.L or last:
            B.window(w, c - .62, c + .62, 22.85, 24.1, -.32, RM(top=.1, bottom=.55), IRON(), raw("#b9b4a4"), fw=.07, bars=(.5,))
            B.tint = ST2
            B.surround(w, c - .62, c + .62, 22.85, 24.1, A(), .16, .06, .12, two=False)
            B.tint = ST


def gable(B, x, y, z, hw, h, t, relief=None):
    """pediment on the cornice: raking moulding on both sides, the field behind it; y = plane of the frieze"""
    a = math.atan2(h, hw)
    L = math.hypot(h, hw)
    B.tint = ST2
    prof = [(.02, -.42), (.10, -.40), (.14, -.30), (.80, -.28), (.80, -.12), (.88, -.10), (.98, .02), (.98, .08), (-.6, .10)]
    k = t / .75
    for s in (-1, 1):
        V, F, U = [], [], []
        for u in (0, 1):
            # both ends are cut upright: at the eaves and in the middle
            for d, q in prof:
                px, pz = x + s * (hw + .35) * (1 - u), z + h * u + q * k / math.cos(a) + (-.35 * math.tan(a) if u == 0 else 0) + .26 * k
                V.append((px, y - d * k, pz))
        n = len(prof)
        for i in range(n - 1):
            f = [i, n + i, n + i + 1, i + 1]
            F.append(f if s < 0 else f[::-1])
            uv = [(0, i * .1), (L, i * .1), (L, i * .1 + .1), (0, i * .1 + .1)]
            U.append(uv if s < 0 else uv[::-1])
        B.raw(V, F, U, A())
        e = [V[i] for i in range(n)]
        B.poly(e if s > 0 else e[::-1], A())
        m = max(3, int(L / (.92 * k * 1.25)))
        for i in range(m):  # blocks under the slope
            u = (i + .55) / m
            cx, cz = x + s * hw * (1 - u), z + h * u - .10 * k
            w2, d1 = .20 * k, .72 * k
            c, sn = math.cos(a), -s * math.sin(a)
            P = lambda q, r, e: (cx + q * c - r * sn, y - e, cz + q * sn + r * c)
            for f in ([(-w2, -.12 * k, d1), (w2, -.12 * k, d1), (w2, .05 * k, d1), (-w2, .05 * k, d1)], [(-w2, -.12 * k, .1), (w2, -.12 * k, .1), (w2, -.12 * k, d1), (-w2, -.12 * k, d1)],
                      [(-w2, -.12 * k, .1), (-w2, -.12 * k, d1), (-w2, .05 * k, d1), (-w2, .05 * k, .1)], [(w2, -.12 * k, d1), (w2, -.12 * k, .1), (w2, .05 * k, .1), (w2, .05 * k, d1)]):
                B.quad(*[P(*q) for q in f], A())
    B.tint = ST
    B.poly([(x - hw - .3, y + .02, z - .1), (x + hw + .3, y + .02, z - .1), (x, y + .02, z + h)], A())


def entablature(B):
    p = half(EN)
    B.tint, B.vary = ST2, .02
    B.band(p, [(d, 20.2 + z) for d, z in CORN], A(), closed=False)
    n = len(p)
    # blocks under the slab, roundels in the frieze
    for a, b in zip(p, p[1:]):
        w = Wall(B, a, b)
        if w.L < .9:
            continue
        m = max(1, round(w.L / 1.0))
        B.tint = ST2
        for i in range(m):
            c = w.L * (i + .5) / m
            w.slab(c - .21, c + .21, 21.60, 21.72, .15, .78, A(), "FLRB" if B.fine else "FB")
        k = max(1, round(w.L / 2.0))
        B.tint = col("#b3afa5")
        for i in range(k):
            c = w.L * (i + .5) / k
            B.plate(w, "metope_a" if i % 2 else "metope_b", c, 21.02, .62, .035, .39)
            B.tint = ST2
            for q in (-1, 1) if B.fine else ():
                w.slab(c + q * .52 - .13, c + q * .52 + .13, 21.0, 21.42, .02, .07, A(), "F")
            B.tint = col("#b3afa5")


def parapet(B):
    """top of the attic with the running dog, and the string above the ground floor"""
    B.vary = .02
    a = half(AT)
    B.tint = ST2
    B.band(a, [(0, 24.95), (.10, 24.97), (.30, 25.02), (.30, 25.10), (.06, 25.16), (.06, 25.88), (.12, 25.92), (.16, 26.08), (.16, 26.14), (-.5, 26.16)], A(), closed=False)
    for p, q in zip(a, a[1:]):
        w = Wall(B, p, q)
        k = max(1, round(w.L / .95))
        for i in range(k):
            B.plate(w, "wave", w.L * (i + .5) / k, 25.20, w.L / k, .07, .64)
    g = half(GW)
    B.tint = ST2
    B.band(g, STR, A(), closed=False)
    B.tint = ST3
    B.band(g, [(.12, 3.70), (.20, 3.78), (.42, 3.95), (.48, 4.08), (.48, 4.20), (.10, 4.48), (0, 4.56)], M.ashlar, closed=False)
    g = offset(g, .12)
    for i, (p, q) in enumerate(zip(g, g[1:])):
        w = Wall(B, p, q, uo=i * 3.1)
        w.rect(0, w.L, -3.4, .9, M.ashlar)
        B.plinth(w, 0, w.L, .9, (1.25, 1.9, 2.3, 2.6, 3.0, 3.70), 0, M.ashlar)


def middle(B, front):
    """the temple front in the middle: arched doors, balcony, giant columns, gable"""
    B.vary, land = .03, 3.7 if front else 4.4
    n = 9
    z0, zt = land + 1.75, 9.4
    w = Wall(B, (-11.6, -46.85), (11.6, -46.85), uo=0)
    Wd = 3.2 if front else 2.75
    xs = [w.L / 2 + q * 5.5 for q in (-1, 0, 1)]
    zs = 7.0  # where the arches spring
    top = zs + Wd / 2 if front else 8.15
    B.tint = ST
    for c in xs:
        a, b = c - Wd / 2, c + Wd / 2
        door(B, w, c, Wd, land, zs, front, c == xs[1])
    # the wall round them, course by course
    H = (zt - z0) / n
    edges = [0] + [v for c in xs for v in (c - Wd / 2, c + Wd / 2)] + [w.L]
    if front:
        for i in range(n):
            za, zb = z0 + H * i, z0 + H * (i + 1)
            m = max(za, min(zb, zs)) if zb > zs else za  # where the ring is widest in this course
            r = Wd / 2 + .62
            e = [0]
            for c in xs:  # the ring of wedge stones takes its share
                s = Wd / 2 if zb <= zs else math.sqrt(max(0, r * r - (m - zs) ** 2)) if m - zs < r else 0
                e += [c - s, c + s]
            e += [w.L]
            for p, q in zip(e[::2], e[1::2]):
                if q - p > .02:
                    B.rustic(w, p, q, za, zb, A(), (), 1, vert=1.7 if q - p > 2.5 else 0)
        for c in xs:
            w.arch(c - Wd / 2, c + Wd / 2, z0, zs, A(), .02, None, c - Wd / 2 - 1.0, c + Wd / 2 + 1.0, zt, d=-.05, n=18, sill=False)
            B.tint = ST2
            wedges(B, w, c, Wd / 2, zs, .62, 13)
            B.tint = ST
    else:
        B.rustic(w, 0, w.L, z0, zt, A(), [(c - Wd / 2, c + Wd / 2, 0, 8.15) for c in xs], n, vert=1.7)
    B.tint = ST2
    for p, q in zip(edges[::2], edges[1::2]):  # tall plain base
        w.slab(p, q, land - 1.2, z0 - .16, 0, .14, M.ashlar, "LR")
        w.rect(p, q, land - 1.2, land - .02, M.ashlar, .14)
        B.plinth(w, p, q, land - .02, (land + .22, land + .7, z0 - .16), .14, M.ashlar, 1.6)
        w.slab(p, q, z0 - .16, z0, 0, .10, M.ashlar, "FLR")
        P = w.P
        B.raw([P(p, z0 - .16, .14), P(q, z0 - .16, .14), P(q, z0 - .08, .10), P(p, z0 - .08, .10)], [[0, 1, 2, 3]], [[(p, 0), (q, 0), (q, .1), (p, .1)]], M.ashlar)
    for s in (-1, 1):  # returns to the wall behind
        q = Wall(B, (11.6, -46.85), (11.6, -43.65)) if s > 0 else Wall(B, (-11.6, -43.65), (-11.6, -46.85))
        B.tint = ST
        B.rustic(q, 0, q.L, z0, 10.0, A(), (), 9, top=True)
        q.slab(0, q.L, land - 5, z0, -.05, .12, M.ashlar, "FTLR")
        q = Wall(B, (11.6, -43.65), (14.35, -43.65)) if s > 0 else Wall(B, (-14.35, -43.65), (-11.6, -43.65))
        B.rustic(q, 0, q.L, 4.55, 9.92, A(), (), 9, vert=1.6, top=True)
        q.slab(0, q.L, -3, 4.55, -.05, .12, M.ashlar, "FTLR")
        q = Wall(B, (14.35, -43.65), (14.35, -42.75)) if s > 0 else Wall(B, (-14.35, -42.75), (-14.35, -43.65))
        q.slab(0, q.L, -3, 4.55, -.05, .12, M.ashlar, "FTLR")
        B.rustic(q, 0, q.L, 4.55, 9.92, A(), (), 9, top=True)
    B.tint = ST2
    B.band([(-14.35, -42.7), (-14.35, -43.65), (-11.6, -43.65), (-11.6, -46.85)], STR, A(), closed=False)
    B.band([(11.6, -46.85), (11.6, -43.65), (14.35, -43.65), (14.35, -42.7)], STR, A(), closed=False)
    # frieze with shields, consoles, slab of the balcony
    B.tint = ST
    w.rect(0, w.L, zt - (0 if front else .06), 10.35, A())  # over the last joint of the back, which nothing closes
    for c in xs:
        B.tint = col("#b3afa5")
        B.carve(w, "shield", c, (9.02 if front else 8.75), 4.3, .03, .9, height=1.36)
    for c in (0.95, xs[0] + 2.75, xs[1] + 2.75, w.L - .95):
        if front:
            console(B, w, c, 8.35, 10.32, .92)
        elif .95 < c < w.L - .95:
            giant(B, w, c, land)
        else:
            console(B, w, c, 8.7, 10.32, .92)
    B.tint = ST2
    pb = [(-11.75, -43.65), (-11.75, -48.15), (11.75, -48.15), (11.75, -43.65)]
    B.band(pb, [(-1.25, 10.33), (.0, 10.36), (.04, 10.46), (.10, 10.52), (.10, 10.74), (.17, 10.80), (.20, 10.90), (.20, 10.94), (-.3, 10.95)], A(), closed=False)
    B.flat([rect_ring(-11.5, -47.9, 11.5, -43.0)], 10.95, A())
    B.flat([rect_ring(-11.75, -48.15, 11.75, -46.8)], 10.34, A(), up=False)
    with B.paint(TEAL, 0):  # rail
        r = Wall(B, (-11.7, -48.12), (11.7, -48.12))
        P = IRON()
        for z, h, t in ((11.0, .05, .03), (11.90, .06, .045)):
            r.slab(0, r.L, z, z + h, -t, t, P)
        k = 4
        for i in range(65):
            u = r.L * (i + .5) / 65
            r.slab(u - .010, u + .010, 11.05, 11.9, -.01, .01, P, "FLR")
        for s in (-1, 1):
            q = Wall(B, (11.7, -48.12), (11.7, -46.6)) if s > 0 else Wall(B, (-11.7, -46.6), (-11.7, -48.12))
            for z, h, t in ((11.0, .05, .03), (11.90, .06, .045)):
                q.slab(0, q.L, z, z + h, -t, t, P)
            for i in range(5):
                u = q.L * (i + .5) / 5
                q.slab(u - .010, u + .010, 11.05, 11.9, -.01, .01, P, "FLR")
    with B.paint(GOLD, 0):
        pw = (r.L - 5 * .7) / 4
        for i in range(5):
            B.carve(r, "rail_post", .35 + i * (pw + .7), 10.99, .62, .035)
            if i < 4:
                B.carve(r, "rail", .7 + pw / 2 + i * (pw + .7), 10.99, pw, .03, height=.92)
    # wall behind the giant columns
    w = Wall(B, (-11.6, -43.55), (11.6, -43.55), uo=6)
    c0 = w.L / 2
    B.tint = ST
    if front:
        H = [(c0 + q * 5.5 - 1.0, c0 + q * 5.5 + 1.0, 11.0, 15.4) for q in (-1, 0, 1)]
        B.opening(w, (0, w.L), (10.9, 24.3), H, A(), depth=.55)
        for h in H:
            B.window(w, *h, -.55, RM(), IRON(), raw("#cfcabb"), bars=((.5, 0, .76),), rails=(.76, .38), fw=.10)
            B.tint = ST2
            B.surround(w, *h, A(), .32, .11, 0, head=.42)
            B.tint = ST
    else:
        xs2 = [c0 - 5.5, c0, c0 + 5.5]
        e = [0, c0 - 2.75, c0 + 2.75, w.L]
        for c, a, b in zip(xs2, e, e[1:]):
            B.tint = ST
            w.arch(c - 1.35, c + 1.35, 11.0, 15.2, A(), .55, (rooms_mat(), RM(lit=1)), a, b, 24.3, n=14, trim=.34, trim_d=.10)
            grid(B, w, c, 1.35, 11.0, 15.2, -.55)
    for c in (c0 - 5.5, c0, c0 + 5.5):
        B.tint = col("#b3afa5")
        B.carve(w, "oval", c, 18.6, 3.1, .02, 1.0)
        B.tint = ST
        w.slab(c - 1.75, c + 1.75, 17.9, 18.2, 0, .12, A())
    B.tint = ST2
    for x in (-10.4, -8.25, -2.75, 2.75, 8.25, 10.4):
        B.doric(x, -45.55, 10.95, 13.3, .84, A(), fl=20, seg=24, fine=True, arc=(162, 378))
        w.slab(x + 11.6 - .62, x + 11.6 + .62, 10.95, 24.2, 0, .55, A(), "FLR")
    for s in (-1, 1):  # piers beside them
        q = Wall(B, (11.6, -43.55), (14.3, -43.55)) if s > 0 else Wall(B, (-14.3, -43.55), (-11.6, -43.55))
        B.tint = ST
        q.rect(0, q.L, 10.9, 24.3, M.stone)
        q = Wall(B, (14.3, -43.55), (14.3, -17)) if s > 0 else Wall(B, (-14.3, -17), (-14.3, -43.55))
        q.rect(0, q.L, 10.9, 24.3, M.stone)
    # entablature of the middle, on a path round the piers
    p = [(-14.35, -19.5), (-14.35, -43.65), (-11.35, -43.65), (-11.35, -46.25), (11.35, -46.25), (11.35, -43.65), (14.35, -43.65), (14.35, -19.5)]
    B.tint = ST2
    B.vary = .02
    k = 1.5
    B.band(p, [(d * 1.12, 24.2 + z * k) for d, z in CORN], A(), closed=False)
    B.flat([rect_ring(-11.4, -46.3, 11.4, -43.4)], 24.21, A(), up=False)
    for a, b in zip(p, p[1:]):
        w = Wall(B, a, b)
        m = max(1, round(w.L / 1.25))
        for i in range(m):
            c = w.L * (i + .5) / m
            B.tint = ST2
            w.slab(c - .27, c + .27, 26.30, 26.48, .15, .86, A(), "FLRB")
        m = max(1, round(w.L / 2.05))
        for i in range(m):
            c = w.L * (i + .5) / m
            B.tint = col("#b3afa5")
            (B.carve if w.L > 20 else B.plate)(w, "metope_a" if i % 2 == 0 else "metope_b", c, 25.44, .98, .04, height=.60)
            B.tint = ST2
            for q in (-.72, .72):
                w.slab(c + q - .16, c + q + .16, 25.42, 26.02, .02, .09, A(), "FLR")
    gable(B, 0, -46.25, 27.2, 12.0, 4.95, 1.05)
    w = Wall(B, (-10, -46.23), (10, -46.23))
    B.tint = col("#b5b1a6")
    B.carve(w, "tympanum", 10.0, 27.32, 19.6, .02, 1.25, height=4.1)
    # attic blocks beside the gable, roof
    B.tint = ST
    q = [(-14.3, -19.5), (-14.3, -43.6), (-11.0, -43.6), (-11.0, -45.4), (-8.5, -45.4)]
    both(B, lambda: B.band(q[:4], [(0, 27.1), (0, 28.9), (.12, 28.95), (.12, 29.2), (-.6, 29.22), (-.6, 28.4)], A(), closed=False))
    B.tint = LEAD
    for s in (-1, 1):
        r = [(0, -45.6, 32.3), (0, -19.5, 32.3), (s * 9.2, -19.5, 28.55), (s * 9.2, -45.6, 28.55)]
        B.poly(r if s < 0 else r[::-1], M.roof)
        r = [(s * 9.2, -45.6, 28.55), (s * 9.2, -19.5, 28.55), (s * 13.8, -19.5, 28.5), (s * 13.8, -45.6, 28.5)]
        B.poly(r if s < 0 else r[::-1], M.roof)
    # flag poles
    for x in ((-10.3, 0, 10.3) if front else (-10.3, 10.3)):
        zf = 28.5 if x else 32.3
        with B.paint(col("#e4e2da"), 0):
            B.cyl((x, -44.3, zf), (x, -44.3, zf + 11.5), .075, .04, M.alu, 8)
        with B.paint(GOLD, 0):
            B.sphere((x, -44.3, zf + 11.6), .13, M.gilt, 8, 5)
    steps(B, front, land)


def grid(B, w, c, hw, z0, zs, d):
    """bronze bars of an arched window"""
    with B.paint(raw("#8d8a7c"), 0):
        P = IRON()
        for i in range(1, 5):
            x = c - hw + 2 * hw * i / 5
            top = zs + math.sqrt(max(0, hw * hw - (x - c) ** 2))
            w.slab(x - .03, x + .03, z0, top, d, d + .06, P, "FLR")
        for i in range(1, 7):
            z = z0 + (zs - z0) * i / 6
            w.slab(c - hw, c + hw, z - (.03 if i < 6 else .06), z + (.03 if i < 6 else .06), d, d + .08, P, "FTB")


def wedges(B, w, c, r, zs, t, n):
    """arch of n wedge stones with sunk joints between them"""
    g = .022
    for i in range(n):
        a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
        key = i == n // 2
        ro = r + t * (1.35 if key else 1.0)
        e = .10 if key else .018
        m = 2
        q = [(r, a0 + g / r + (a1 - a0 - 2 * g / r) * j / m) for j in range(m + 1)]
        o = [(ro, a0 + g / ro + (a1 - a0 - 2 * g / ro) * j / m) for j in range(m + 1)]
        pt = lambda p: (c - p[0] * math.cos(p[1]), zs + p[0] * math.sin(p[1]))
        poly = [pt(p) for p in q] + [pt(p) for p in o[::-1]]
        P = w.P
        B.raw([P(x, z, e) for x, z in poly], [list(range(len(poly)))], [[(x, z) for x, z in poly]], A())
        for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
            B.raw([P(x0, y0, e), P(x0, y0, -.05), P(x1, y1, -.05), P(x1, y1, e)], [[0, 1, 2, 3]], [[(0, x0 + y0), (.05, x0 + y0), (.05, x1 + y1), (0, x1 + y1)]], A())
    # behind the joints
    k = 26
    for i in range(k):
        a0, a1 = math.pi * i / k, math.pi * (i + 1) / k
        ro = r + t * 1.05
        pt = lambda R_, a: w.P(c - R_ * math.cos(a), zs + R_ * math.sin(a), -.045)
        B.raw([pt(r, a0), pt(r, a1), pt(ro, a1), pt(ro, a0)], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]], A())


def door(B, w, c, W, z0, zs, arched, title):
    """one entrance: deep reveal, bronze frame in teal and gold, crest, glass doors"""
    h, D = W / 2, 1.05
    B.tint = ST
    top = zs + h if arched else 8.15
    if arched:
        n = 18
        for i in range(n):  # soffit of the arch
            a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
            p = lambda a, d: w.P(c - h * math.cos(a), zs + h * math.sin(a), d)
            B.raw([p(a0, 0), p(a0, -D), p(a1, -D), p(a1, 0)], [[0, 1, 2, 3]], [[(0, h * a0), (D, h * a0), (D, h * a1), (0, h * a1)]], A())
        w.reveal(c - h, c + h, z0, zs, 0, -D, A(), "LR")
    else:
        w.reveal(c - h, c + h, z0, top, 0, -D, A(), "LRT")
        B.tint = ST2
        w.slab(c - h - .32, c - h, z0 + 1.7, top + .3, 0, .07, A(), "FLR")
        w.slab(c + h, c + h + .32, z0 + 1.7, top + .3, 0, .07, A(), "FLR")
        w.slab(c - h - .32, c + h + .32, top, top + .34, 0, .08, A())
    d = -D
    P, G, BZ = IRON(), sheet_mat("lm_doorgilt", 1.0, base="door"), plain("lm_door", "#ffffff", .38, .35)
    GP = plain("lm_leaf", "#ffffff", .42, .85)
    dw, dt, zb = .75, z0 + 2.20, z0 + 2.76   # half width of the pair of doors, their height, top of the sign field
    zo = zb + .30                             # top of the inner frame, where the crest stands
    glass = STAIR.mat()
    see = lambda a, b, y0, y1: STAIR.front((a, b), (y0, y1), "doors", z0)
    with B.paint(raw("#171512"), 0):  # nothing of the sky through the joints of the frame
        w.rect(c - h - .2, c + h + .2, z0 - .1, top + .2, DARK(), d - .3)
    # panes: sides, sign field, doors, lunette
    ow = dw + .30
    for q in (-1, 1):
        a, b = sorted((c + q * ow, c + q * (h - .09)))
        w.rect(a, b, z0 + .25, zo, glass, d - .02, see(a, b, z0 + .25, zo))
    w.rect(c - dw, c, z0 + .1, dt, glass, d - .10, see(c - dw, c, z0 + .1, dt))
    w.rect(c, c + dw, z0 + .1, dt, glass, d - .10, see(c, c + dw, z0 + .1, dt))
    with B.paint(raw("#1d3b56"), 0):
        w.rect(c - dw, c + dw, dt + .05, zb, plain("lm_enamel", "#ffffff", .16, 0), d - .02)
    if arched:
        n = 18
        A0 = [(c - (h - .05) * math.cos(math.pi * i / n), max(zo, zs + (h - .05) * math.sin(math.pi * i / n))) for i in range(n + 1)]
        uv = see(c - h, c + h, zo, top)
        pts = [(c + h - .05, zo)] + A0[::-1] + [(c - h + .05, zo)]
        pts = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 1e-3]
        g = lambda x, y: (uv[0][0] + (uv[1][0] - uv[0][0]) * (x - c + h) / W, uv[0][1] + (uv[2][1] - uv[0][1]) * (y - zo) / (top - zo))
        B.raw([w.P(x, y, d - .02) for x, y in pts], [list(range(len(pts)))], [[g(x, y) for x, y in pts]], glass)
    else:
        w.rect(c - h, c + h, zo, top, glass, d - .02, see(c - h, c + h, zo, top))
    bar = lambda a, b, y0, y1, e0=-.05, e1=.08, m=P, f="FLRTB": w.slab(a, b, y0, y1, d + e0, d + e1, m, f if B.fine else "F")
    with B.paint(BLUE, .10):
        for q in (-1, 1):
            x = lambda a, b: sorted((c + q * a, c + q * b))
            bar(*x(h - .10, h), z0, zs if arched else top)
            bar(*x(ow - .11, ow), z0, zo)                 # posts beside the chain
            bar(*x(dw, dw + .06), z0, zo)
            w.rect(*x(dw + .04, ow - .09), z0, zo, P, d - .035)  # bottom of the channel in which the chain lies
            bar(*x(ow, h), z0, z0 + .28, -.05, .12)       # foot
            for k in range(3):                            # bars before the side lights
                u = ow + (h - .10 - ow) * (k + 1) / 4
                bar(*x(u - .011, u + .011), z0 + .28, zo - .1, .03, .055)
        bar(c - h, c + h, zo - .02, zo + .12, -.05, .12)
        bar(c - ow, c + ow, zb, zo, -.05, .04)
        for i in range(7 if arched else 5):  # stiles of the lunette
            pass
        if arched:
            for r0 in (h - .07, h * .62):
                k = 20 if B.fine else 7
                for i in range(k):
                    a0, a1 = math.pi * i / k, math.pi * (i + 1) / k
                    if r0 < h * .7 and r0 * math.sin((a0 + a1) / 2) < zo + .1 - zs:
                        continue  # the outer ring goes on down to the posts
                    f = lambda r, a, e: w.P(c - r * math.cos(a), zs + r * math.sin(a), d + e)
                    ra, rb = r0 - .045, r0 + (.045 if r0 < h * .7 else .09)
                    B.quad(f(rb, a0, .07), f(ra, a0, .07), f(ra, a1, .07), f(rb, a1, .07), P)
                    B.quad(f(ra, a0, .07), f(ra, a0, -.03), f(ra, a1, -.03), f(ra, a1, .07), P)
                    B.quad(f(rb, a1, .07), f(rb, a1, -.03), f(rb, a0, -.03), f(rb, a0, .07), P)
            for q in (-1, 1):                          # the inner ring stands on posts, the crest between them
                bar(*sorted((c + q * (h * .62 - .045), c + q * (h * .62 + .045))), zo + .12, zs, -.03, .07)
            for a in (42, 138):
                t = math.radians(a)
                f = lambda r, s: (c - r * math.cos(t) + s * math.sin(t), zs + r * math.sin(t) + s * math.cos(t))
                q = [f(h * .62, -.025), f(h * .62, .025), f(h - .1, .025), f(h - .1, -.025)]
                B.raw([w.P(x, y, d + .05) for x, y in q[::-1]], [[0, 1, 2, 3]], [q], P)
        else:
            for u in (-.42, .42):
                bar(c + u * W - .03, c + u * W + .03, zo + .1, top)
            bar(c - h, c + h, top - .09, top)
    with B.paint(raw("#5c5a50"), 0):  # the doors themselves
        for q in (-1, 1):
            x = lambda a, b: sorted((c + q * a, c + q * b))
            e = dict(e0=-.12, e1=-.03, m=BZ)
            bar(*x(.0, .085), z0 + .02, dt, **e)
            bar(*x(dw - .09, dw), z0 + .02, dt, **e)
            bar(*x(.085, dw - .09), z0 + .02, z0 + .30, **e)
            bar(*x(.085, dw - .09), dt - .10, dt, **e)
            bar(*x(.085, dw - .09), z0 + 1.02, z0 + 1.12, **e)
            hx = c + q * .11
            B.tube([w.P(hx, z0 + .92, d - .03), w.P(hx, z0 + .94, d + .04), w.P(hx, z0 + 1.30, d + .04), w.P(hx, z0 + 1.32, d - .03)], .016, BZ, 6)
    with B.paint(OLD, .05):
        L = .225 if B.fine else 1.5
        for q in (-1, 1):
            x = lambda a, b: sorted((c + q * a, c + q * b))
            u = c + q * (dw + .125)
            k = max(1, int((zo - z0 - .30) / L))
            for i in range(k):
                B.carve(w, "door_link", u, z0 + .28 + (zo - z0 - .30) * i / k, .122, d - .02, height=(zo - z0 - .30) / k, mat=G)
            for r0, r1 in ((ow - .075, ow - .058), (h - .085, h - .066)):
                w.slab(*x(r0, r1), z0 + .28, zo, d + .07, d + .10, GP, "FLR")
            for r0, r1, e in ((dw - .005, dw + .052, .105), (dw + .052, dw + .072, .085)):       # the gilt frame round sign and doors, in two steps
                w.slab(*x(r0, r1), z0 + .02, zb + .03, d - .04, d + e, GP, "FLR")
            a, b = x(ow + .015, h - .11)
            B.carve(w, "door_side", (a + b) / 2, z0 + .28, b - a, d + .035, height=zo - .06 - z0 - .28, mat=G)
        n = max(2, round(2 * (dw + .06) / L))       # links on their side over the sign, a rose at each corner
        if B.fine:
            for i in range(n):
                B.carve(w, "door_linkh", c - dw - .06 + 2 * (dw + .06) * (i + .5) / n, zb + .090, 2 * (dw + .06) / n, d + .035, height=.145, mat=G)
        for q in (-1, 1):
            B.carve(w, "sunflower", c + q * (dw + .125), zb + .085, .16, d + .035)
        w.slab(c - ow - .05, c + ow + .05, zo + .05, zo + .125, d + .10, d + .19, GP, "FTB")
        w.slab(c - ow, c + ow, zo - .035, zo - .01, d + .05, d + .10, GP, "FTB")
        w.slab(c - dw - .07, c + dw + .07, zb - .02, zb + .045, d - .02, d + .105, GP, "FTB")
        w.slab(c - dw - .07, c + dw + .07, zb + .045, zb + .065, d - .02, d + .085, GP, "FTB")
        w.slab(c - dw, c + dw, dt, dt + .05, d - .02, d + .05, GP, "FTB")
        cw = min(2 * ow * .97, (top - zo - .30) * 2.4 / 1.46)
        B.carve(w, "door_crest", c, zo + .125, cw, d + .06, height=cw * 1.46 / 2.4, mat=G)
        if arched:
            k = 24 if B.fine else 7
            for r0 in (h - .012, h * .62 - .055):
                for i in range(k):
                    a0, a1 = math.pi * i / k, math.pi * (i + 1) / k
                    if r0 * math.sin(a0 if i < k / 2 else a1) + zs < zo + .1:
                        continue
                    f = lambda r, a: w.P(c - r * math.cos(a), zs + r * math.sin(a), d + .085)
                    B.quad(f(r0 + .012, a0), f(r0 - .018, a0), f(r0 - .018, a1), f(r0 + .012, a1), GP)
        if title and B.fine:
            letters(B, w, "CITY HALL", c - .60, dt + .185, .20, d - .02, d - .005, plain("lm_letters", "#ffffff", .4, .2), plain("lm_letters", "#ffffff", .4, .2), width=1.20, back=False, serif=True)


def console(B, w, c, z0, z1, W):
    """scrolled bracket under the balcony"""
    B.tint = ST2
    H = z1 - z0
    pr = [(.06, 0), (.16, .04), (.22, .12), (.20, .22), (.18, .36), (.26, .52), (.48, .66), (.74, .72), (.92, .78), (.98, .86), (.92, .93), (.92, 1.0)]
    pr = [(d, z0 + t * H) for d, t in pr]
    a, b = c - W / 2, c + W / 2
    P = w.P
    for (d0, y0), (d1, y1) in zip(pr, pr[1:]):
        B.raw([P(a, y0, d0), P(b, y0, d0), P(b, y1, d1), P(a, y1, d1)], [[0, 1, 2, 3]], [[(a, y0), (b, y0), (b, y1), (a, y1)]], A())
        for u, s in ((a, 0), (b, 1)):
            q = [P(u, y0, 0), P(u, y0, d0), P(u, y1, d1), P(u, y1, 0)]
            B.raw(q if not s else q[::-1], [[0, 1, 2, 3]], [[(0, y0), (d0, y0), (d1, y1), (0, y1)][:: 1 if not s else -1]], A())
    # leaf bent over the front
    B.tint = col("#b3afa5")
    v, f, t, s = rel("console")

    def dd(y):
        q = z0 + (y / s[1]) * H * .97
        for (d0, y0), (d1, y1) in zip(pr, pr[1:]):
            if y0 <= q <= y1 + 1e-6:
                return q, d0 + (d1 - d0) * (q - y0) / max(1e-6, y1 - y0)
        return q, pr[-1][0]
    V = []
    for x, y, h in v.tolist():
        q, e = dd(y)
        V.append(P(c + (x / s[0] - .5) * W * .98, q, e + .01 + h * .75))
    t = t.tolist()
    # faces keep their own direction here: the leaf bends
    B.raw(V, f.tolist(), [[t[i] for i in q] for q in f.tolist()], M.relief)


def giant(B, w, c, land):
    """half figure that carries the balcony on the Van Ness side"""
    B.tint = ST2
    w.slab(c - .62, c + .62, 9.75, 10.33, 0, 1.0, A())
    w.slab(c - .52, c + .52, 9.55, 9.75, 0, .85, A(), "FLRB")
    B.tint = col("#b3afa5")
    B.carve(w, "giant", c, 6.35, 1.75, .02, 1.9, height=3.35)
    B.tint = ST2
    w.slab(c - .34, c + .34, land + 1.6, 6.75, 0, .30, A(), "FLRT")


def steps(B, front, land):
    """flight of steps, cheeks with lamps, and the paving under them"""
    v0 = 50.0 if front else 49.75  # edge of the landing
    street = 2.25 if front else 2.7
    n = 9 if front else 11
    run = .40 if front else .36
    w = Wall(B, (-9.5, 0), (9.5, 0))
    B.tint, B.vary = col("#a9a69c"), .05
    B.flat([rect_ring(-9.6, -v0 - .03, 9.6, -45.7)], land, M.ashlar)
    # the lower three steps run on past the cheeks
    k = 3
    B.steps(w, 0, 19.0, street - .16 + (land - street + .16) / n * k, land, v0, run, n - k, M.ashlar)
    w2 = Wall(B, (-12.2, 0), (12.2, 0))
    B.steps(w2, 0, 24.4, street - .16, street - .16 + (land - street + .16) / n * k, v0 + run * (n - k), run, k, M.ashlar)
    top = 4.62 if front else 5.05
    e = v0 + run * (n - k) + .05
    zc = street - .16 + (land - street + .16) / n * k
    for s in (-1, 1):
        x0, x1 = (9.5, 11.75) if s > 0 else (-11.75, -9.5)
        r = rect_ring(x0, -e, x1, -46.8)
        B.tint = ST
        B.walls(r, zc - 2.5, top - .34, M.ashlar)
        B.tint = ST2
        B.band(r, [(0, top - .34), (.07, top - .31), (.10, top - .26), (.10, top - .03), (.07, top)], M.ashlar)
        B.flat([rect_ring(x0 - .07, -e - .07, x1 + .07, -46.8)], top, M.ashlar)
        lamp(B, (x0 + x1) / 2, -e + .95, top, s)
        with B.paint(col("#9a9a96"), 0):  # handrail along the cheek
            xr = x0 - .12 if s > 0 else x1 + .12
            B.tube([(xr, -v0 + 1.2, land + .9), (xr, -v0 - .1, land + .9), (xr, -(v0 + run * n - .3), street + .95), (xr, -(v0 + run * n + .15), street + .93), (xr, -(v0 + run * n + .15), street + .6)], .022, M.alu, 8)
            for t in (0, .5, 1):
                yy = v0 + (run * n - .4) * t
                zz = land + (street - land) * t
                B.cyl((xr, -yy, zz - .1), (xr, -yy, zz + .92), .016, mat=M.alu, seg=6)
    # paving between the flight and the walk
    B.tint = col("#a9a69e")


def lamp(B, x, y, z, s):
    """the tall wrought lamp on the cheek: scrolled foot, post, hook, six-sided lantern hung from it"""
    P, G = IRON(), M.gilt
    q = lambda pts, r, m, sg=8: B.tube(pts, r, m, sg)
    if not B.fine:  # post, hook and lantern
        lx, lz = x - s * .98, z + 2.55
        with B.paint(raw("#456f7e"), 0):
            B.cyl((x, y, z), (x, y, z + 1.5), .30, .07, P, 6)
            q([(x, y, z + 1.5), (x, y, z + 3.9), (x - s * .5, y, z + 4.42), (lx, y, z + 4.0), (lx, y, lz + 1.2)], .045, P, 6)
        with B.paint(GOLD, 0):
            B.lathe([(0, -.3), (.2, .04)], G, 8, (lx, y, lz))
        with B.paint(raw("#3d6473"), 0):
            B.lathe([(.37, .82), (.06, 1.2)], P, 8, (lx, y, lz))
        with B.paint((1, 1, 1), 0):
            B.lathe([(.20, .04), (.34, .82)], plain("city_hall_lamp_glow", "#d9d4c4", .25, 0, "#ffd9a0", 9.0), 8, (lx, y, lz))
        return
    with B.paint(raw("#456f7e"), 0):
        for a in range(4):
            t = math.radians(45 + 90 * a)
            c, sn = math.cos(t), math.sin(t)
            sp = [(.44 + .20 * math.cos(math.radians(k)) * (1 - i / 13), .22 + .20 * math.sin(math.radians(k)) * (1 - i / 13)) for i, k in enumerate(range(-330, 90, 42))][::-1]
            pts = [(x + c * .07, y + sn * .07, z + 1.55), (x + c * .10, y + sn * .10, z + 1.05), (x + c * .24, y + sn * .24, z + .62)]
            q(pts + [(x + c * u, y + sn * u, z + v) for u, v in sp], .034, P, 4)
        B.lathe([(.16, 0), (.16, .10), (.09, .16), (.075, .9), (.07, 1.5), (.10, 1.56), (.07, 1.62), (.055, 2.2), (.052, 3.4), (.05, 3.9)], P, 10, (x, y, z))
        # post bends over towards the steps and curls in on itself
        hk = [(x, y, z + 3.85)]
        for i in range(20):
            a = math.radians(i * 25)
            r = .50 * (1 if i < 7 else 1 - (i - 7) / 16)
            hk.append((x - s * (.50 - r * math.cos(a)), y, z + 3.95 + r * math.sin(a)))
        q(hk, .034, P, 5)
    lx = x - s * .98
    lz = z + 2.55
    with B.paint(GOLD, 0):
        for zz, r in ((1.60, .085), (1.72, .07), (2.55, .075), (2.62, .09), (2.70, .075)):
            B.lathe([(r * .7, -.04), (r, -.02), (r, .02), (r * .7, .04)], G, 10, (x, y, z + zz))
        for a in range(4):
            t = math.radians(45 + 90 * a)
            B.sphere((x + math.cos(t) * .50, y + math.sin(t) * .50, z + .10), .085, G, 8, 5)
        B.lathe([(.0, -.34), (.05, -.30), (.06, -.22), (.03, -.18), (.10, -.10), (.17, -.02), (.20, .0), (.20, .04)], G, 6, (lx, y, lz))
        B.lathe([(.345, .80), (.37, .82), (.37, .87), (.31, .90)], G, 6, (lx, y, lz))
        for a in range(6):
            t = math.radians(60 * a)
            q([(lx + math.cos(t) * .19, y + math.sin(t) * .19, lz + .03), (lx + math.cos(t) * .33, y + math.sin(t) * .33, lz + .82)], .016, G, 4)
            q([(lx + math.cos(t) * .35, y + math.sin(t) * .35, lz + .84), (lx + math.cos(t) * .42, y + math.sin(t) * .42, lz + .95), (lx + math.cos(t) * .36, y + math.sin(t) * .36, lz + 1.05)], .016, G, 4)
        B.lathe([(.06, 1.22), (.09, 1.25), (.05, 1.32), (.02, 1.40)], G, 8, (lx, y, lz))
    with B.paint(raw("#3d6473"), 0):
        B.lathe([(.31, .90), (.24, 1.02), (.14, 1.12), (.06, 1.18), (.05, 1.25)], P, 6, (lx, y, lz))
        q([(lx, y, lz + 1.35), (lx, y, z + 3.95), (x - s * .98, y, z + 4.0)], .014, P, 5)
    with B.paint((1, 1, 1), 0):
        B.lathe([(.185, .04), (.32, .81)], plain("city_hall_lamp_glow", "#d9d4c4", .25, 0, "#ffd9a0", 9.0), 6, (lx, y, lz))


# ------------------------------------------------------------------ above the roofs

def roofs(B, far=False):
    R_ = M.roof if not far else far_mat()
    B.tint, B.vary = col("#8f8f8a"), 0
    o = [(14.3, -40.6), (59.2, -40.6), (60.5, -39.3), (60.5, 39.3), (59.2, 40.6), (14.3, 40.6)]
    court = [(20.0, -18.5), (36.8, -18.5), (36.8, 18.5), (20.0, 18.5)]

    def side():
        B.flat([o, court[::-1]], 26.1, R_)
        B.tint = col("#a5a39b")
        B.band(court[::-1], [(0, 15.5), (0, 26.5), (-.3, 26.5), (-.3, 26.1)], M.stone if not far else R_)
        B.tint = col("#5d6a70")
        for x0, x1 in ((20, 28.4), (28.4, 36.8)):
            z0, z1 = (15.0, 16.8) if x0 == 20 else (16.8, 15.0)
            B.quad((x0, -18.5, z0), (x1, -18.5, z1), (x1, 18.5, z1), (x0, 18.5, z0), M.metal if not far else R_)
        # glazed ridges behind the parapets
        B.tint = col("#6d7a80")
        m = M.metal if not far else R_
        for (x0, y0, x1, y1, nx, ny) in ((16.0, -39.2, 51.5, -39.2, 0, 1), (57.8, -36.5, 57.8, 36.5, -1, 0), (51.5, 39.2, 16.0, 39.2, 0, -1)):
            t = Vector((x1 - x0, y1 - y0)).normalized()
            for k in range(2):
                a, b = (0, 3.6) if k == 0 else (3.6, 6.6)
                za, zb = (26.75, 28.0) if k == 0 else (28.0, 26.9)
                q = [(x0 + nx * a, y0 + ny * a, za), (x1 + nx * a, y1 + ny * a, za), (x1 + nx * b, y1 + ny * b, zb), (x0 + nx * b, y0 + ny * b, zb)]
                B.quad(*q, m)
            q = [(x0, y0, 26.1), (x1, y1, 26.1), (x1, y1, 26.75), (x0, y0, 26.75)]
            B.quad(*q, m)
            q = [(x0 + nx * 6.6, y0 + ny * 6.6, 26.1), (x1 + nx * 6.6, y1 + ny * 6.6, 26.1), (x1 + nx * 6.6, y1 + ny * 6.6, 26.9), (x0 + nx * 6.6, y0 + ny * 6.6, 26.9)]
            B.quad(*q[::-1], m)
            for (ex, ey, s) in ((x0, y0, 1), (x1, y1, -1)):
                p = [(ex, ey, 26.1), (ex, ey, 26.75), (ex + nx * 3.6, ey + ny * 3.6, 28.0), (ex + nx * 6.6, ey + ny * 6.6, 26.9), (ex + nx * 6.6, ey + ny * 6.6, 26.1)]
                B.poly(p[::s], m)
            if not far:
                n = int(math.dist((x0, y0), (x1, y1)) / (1.5 if B.fine else 9))
                B.tint = col("#9aa09f")
                for i in range(n + 1):
                    u = Vector((x0, y0)) + t * (i * math.dist((x0, y0), (x1, y1)) / n)
                    beam(B, (u.x, u.y, 26.78), (u.x + nx * 3.6, u.y + ny * 3.6, 28.03), .07, .08, M.metal, chamfer=0)
                B.tint = col("#6d7a80")
        B.tint = col("#8f8f8a")
    both(B, side)
    # block under the drum, and its octagon
    m = A() if not far else R_
    B.tint = ST
    r = rect_ring(-19.7, -19.55, 19.7, 19.55)
    if far:
        B.walls(r, 26, 31.2, m)
        B.flat([r], 31.2, m)
    else:
        B.band(r, [(0, 26.0), (0, 30.3), (.12, 30.4), (.22, 30.55), (.22, 30.7), (0, 30.72), (0, 31.1), (.06, 31.12), (.06, 31.25), (-.5, 31.25), (-.5, 30.9)], M.stone)
        B.flat([rect_ring(-19.25, -19.1, 19.25, 19.1)], 30.9, M.roof)
    oc = [(-10, -19.6), (10, -19.6), (19.9, -9.3), (19.9, 9.3), (10, 19.6), (-10, 19.6), (-19.9, 9.3), (-19.9, -9.3)]
    if far:
        B.walls(oc, 31.2, 35.9, m)
        B.flat([oc], 35.9, m)
    else:
        B.band(oc, [(0, 30.9), (0, 34.1), (.10, 34.2), (.26, 34.42), (.26, 34.6), (0, 34.64), (0, 34.95)], M.stone)
        for a, b in zip(oc, oc[1:] + oc[:1]):
            w = Wall(B, a, b)
            n = max(2, round(w.L / 4.4))
            if w.L < 18:
                w.slab(0, w.L, 34.62, 35.92, -.42, -.02, M.stone, "FT")
            for i in range(n if w.L > 18 else 0):
                B.balustrade(w, w.L * i / n, w.L * (i + 1) / n, 34.62, 1.3, A(), n=8, r=.11, posts=(.55, .55), seg=4, t=.4, d=-.22)
        B.tint = col("#9b9a94")
        B.flat([oc], 34.6, M.roof)


def drum(B, far=False):
    """16 bays: wall with windows, a column before every pier, attic with garlands, urns"""
    N = 16
    m = A() if not far else far_mat()
    if far:
        B.lathe([(17.25, 34.5), (17.25, 38.6), (17.7, 38.9), (17.0, 39.2), (17.0, 41.2), (16.0, 41.2), (16.0, 49.3), (17.5, 50.8), (17.5, 51.3), (14.3, 52.0), (14.3, 55.6), (14.9, 56.3), (13.4, 57.0), (13.35, 57.7), (12.6, 57.75)], m, 24)
        for i in range(N):
            t = math.radians(360 / N * (i + .5) - 90)
            B.cyl((16.5 * math.cos(t), 16.5 * math.sin(t), 41.2), (16.5 * math.cos(t), 16.5 * math.sin(t), 49.3), .6, mat=m, seg=4)
            for r, z0, z1, q in ((16.45, 51.3, 55.9, .5), (13.95, 56.4, 59.4, .35)):
                B.cyl((r * math.cos(t), r * math.sin(t), z0), (r * math.cos(t), r * math.sin(t), z1), q, q * .4, mat=m, seg=4)
        return
    seg = 48
    B.tint, B.vary = ST, .02
    B.lathe([(17.35, 34.55), (17.35, 35.3), (17.2, 35.4), (17.2, 36.3), (17.14, 36.34), (17.2, 36.38), (17.2, 37.3), (17.14, 37.34), (17.2, 37.38), (17.2, 38.3), (17.32, 38.42), (17.5, 38.6), (17.68, 38.7), (17.68, 38.9), (17.1, 39.05), (17.05, 39.3)], M.stone, seg)
    B.tint = ST2
    B.lathe([(17.02, 39.3), (17.02, 40.0)], A(), seg)
    B.lathe([(17.02, 40.95), (17.08, 41.0), (17.08, 41.2), (16.6, 41.22), (16.6, 40.95)], A(), seg)
    B.lathe([(16.6, 40.0), (16.6, 39.3)], A(), 32)
    B.lathe([(16.65, 41.2), (15.2, 41.2)], A(), 32)
    for i in range(N):
        a = 360 / N * i - 90
        w = Round(B, 0, 0, 15.3, a - 180 / N, a + 180 / N, 1.6)
        c = w.L / 2
        B.tint = ST
        h = 1.12
        B.opening(w, (0, w.L), (41.2, 49.35), [(c - h, c + h, 41.9, 46.9)], A(), depth=.55)
        fl = Wall(B, w.P(c - h, 0, -.55)[:2], w.P(c + h, 0, -.55)[:2])
        B.window(fl, 0, fl.L, 41.9, 46.9, 0, RM(lit=.9, top=.05, bottom=.8), IRON(), raw("#6e6a5e"), bars=(.25, .5, .75), rails=(.17, .33, .5, .67, .83), fw=.08, bar=.05)
        B.tint = ST2
        B.surround(w, c - h, c + h, 41.9, 46.9, A(), .30, .12, .18)
        # hood: small gable or a flat slab in turn
        f = Wall(B, w.P(c - 1.75, 0, .02)[:2], w.P(c + 1.75, 0, .02)[:2])
        B.ledge(f, .12, f.L - .12, 47.25, [(0, 0), (.08, .05), (.36, .16), (.36, .30), (.42, .34), (.0, .40)], A(), .1)
        mx, mz, e = f.L / 2, 47.6, .5
        P = f.P
        B.raw([P(.05, mz, e), P(f.L - .05, mz, e), P(mx, mz + .95, e)], [[0, 1, 2]], [[(0, 0), (3, 0), (1.5, 1)]], A())
        for q in (0, 1):
            t = [P(.05, mz, e), P(mx, mz + .95, e), P(mx, mz + .95, -.1), P(.05, mz, -.1)] if q == 0 else [P(mx, mz + .95, e), P(f.L - .05, mz, e), P(f.L - .05, mz, -.1), P(mx, mz + .95, -.1)]
            B.quad(*t, A())
        # balusters between the pedestals
        w2 = Round(B, 0, 0, 16.82, a - 180 / N, a + 180 / N, 1.6)
        for k in range(9):
            p = w2.P(1.15 + (w2.L - 2.3) * (k + .5) / 9, 0, 0)
            B.tint = ST2
            B.baluster(p[0], p[1], 40.0, .95, .12, A(), 4)
        # the pier with its column
        t = math.radians(a + 180 / N)
        with B.put(0, 0, a + 180 / N + 90):
            y = -16.55
            B.tint = ST2
            B.box((0, y + .05, 40.1), (1.75, 1.5, 2.25), A(), faces="xXyZ")
            B.box((0, -15.55, 45.2), (1.7, .9, 8.1), A(), faces="xXy")
            B.doric(0, y, 41.2, 8.1, .52, A(), half=True, fl=16, seg=16, base=True, plinth=False)
            # entablature steps forward over it
            pth = [(-.78, -15.2), (-.78, y - .42), (.78, y - .42), (.78, -15.2)]
            B.band(pth, [(d * .55, 49.3 + z) for d, z in CORN], A(), closed=False)
            B.box((0, y + .2, 51.62), (1.35, 1.35, .74), A(), faces="xXyYZ")
            urn(B, 0, y + .1, 51.98, 3.9)
            B.tint = ST
            B.box((0, -14.25, 53.85), (1.1, .7, 4.5), A(), faces="xXyZ")
            urn(B, 0, -13.95, 56.45, 3.0)
        w3 = Round(B, 0, 0, 14.15, a - 180 / N, a + 180 / N, 1.6)
        B.tint = ST
        w3.rect(0, w3.L, 51.4, 55.4, A())
        w3.slab(.95, w3.L - .95, 52.5, 54.9, 0, .06, A())
        B.tint = col("#b3afa5")
        f = Wall(B, w3.P(1.1, 0, .07)[:2], w3.P(w3.L - 1.1, 0, .07)[:2])
        B.carve(f, "festoon", f.L / 2, 53.1, 2.7, .06, .9)
    B.tint, B.vary = ST2, .02
    B.lathe([(15.35 + d * .55, 49.3 + z) for d, z in CORN], A(), seg)
    B.lathe([(15.6, 51.28), (14.1, 51.42)], A(), 32)
    for i in range(N * 5):
        t = 360 / (N * 5) * (i + .5)
        with B.put(0, 0, t):
            B.box((0, -15.65, 50.72), (.3, .3, .14), A(), faces="xXyz" if B.fine else "yz")
    B.lathe([(14.15, 55.3), (14.28, 55.4), (14.28, 55.55), (14.62, 55.75), (14.86, 55.95), (14.92, 56.1), (14.92, 56.28), (14.2, 56.45), (13.75, 56.55), (13.75, 57.0), (13.5, 57.1), (13.42, 57.55), (13.2, 57.62)], A(), seg)


def urn(B, x, y, z, h):
    """covered vase on the pier, seen from far below"""
    r = h * .15
    B.tint = ST2
    if not B.fine:
        B.lathe([(r * 1.1, 0), (r * .5, h * .18), (r * 1.25, h * .5), (r * .5, h * .7), (0, h)], A(), 8, (x, y, z))
        return
    B.lathe([(r * 1.15, 0), (r * 1.1, h * .10), (r * .55, h * .15), (r * .5, h * .20), (r * 1.1, h * .36), (r * 1.28, h * .50), (r * .85, h * .60), (r * .42, h * .66), (r * .62, h * .70), (r * .55, h * .76), (r * .62, h * .84), (0, h * 1.0)], A(), 7, (x, y, z))


DOME = [(13.15, 57.6), (13.15, 59.0), (13.08, 60.5), (12.85, 62.0), (12.42, 63.5), (11.80, 65.0), (10.95, 66.3), (9.9, 67.6), (8.6, 68.8), (7.2, 69.7), (5.9, 70.35)]


def dome(B, far=False):
    m = M.metal if not far else far_mat()
    if far:
        B.lathe([*DOME[:-1:2], DOME[-1], (5.0, DOME[-1][1] + .1)], m, 24)
        B.lathe([(5.9, 70.35), (5.6, 71), (4.2, 71), (4.2, 73.2), (3.1, 73.2), (3.1, 74.6), (4.1, 75.1), (2.9, 75.6), (2.9, 79.6), (3.4, 79.95), (1.9, 80.5), (1.0, 84), (.55, 89.8), (.35, 90.6), (0, 93.3)], m, 8)
        return
    N = 16
    B.vary = .05
    prof = DOME
    if not B.fine:
        B.tint = LEAD
        B.lathe(prof, m, 53)
    # skin of standing seams, in 6 strips per bay
    for i in range(N * 6 if B.fine else 0):
        a0, a1 = 360 / (N * 6) * i - 90 - 180 / N, 360 / (N * 6) * (i + 1) - 90 - 180 / N
        k = B.rng.uniform(.88, 1.08)
        B.tint = tuple(v * k for v in LEAD)
        c0, s0, c1, s1 = [f(math.radians(q)) for q in (a0, a1) for f in (math.cos, math.sin)]
        V = [(r * c0, r * s0, z) for r, z in prof] + [(r * c1, r * s1, z) for r, z in prof]
        n = len(prof)
        L = [0]
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            L.append(L[-1] + math.hypot(r1 - r0, z1 - z0))
        F = [[j, n + j, n + j + 1, j + 1] for j in range(n - 1)]
        U = [[(i * .86, L[j]), (i * .86 + .86, L[j]), (i * .86 + .86, L[j + 1]), (i * .86, L[j + 1])] for j in range(n - 1)]
        B.raw(V, F, U, m)
    # ribs over the piers, gilt lines on both sides
    for i in range(N):
        a = math.radians(360 / N * (i + .5) - 90)
        c, s = math.cos(a), math.sin(a)
        B.tint = tuple(v * .92 for v in LEAD)
        pts = [Vector((r * c, r * s, z)) for r, z in prof[1:]]
        seam(B, pts, .30, .22, m, .45)
        for q in (-1, 1):
            with B.paint(GOLD, 0):
                p2 = [Vector((r * c - s * q * (.34 * (.45 + .55 * j / (len(prof) - 2) if False else 1) * (1 - .5 * j / 9)), r * s + c * q * (.34 * (1 - .5 * j / 9)), z)) for j, (r, z) in enumerate(prof[1:])]
                seam(B, p2, .085, .13, M.gilt)
        # bull's eyes between them
        b = 360 / N * i - 90
        with B.put(0, 0, b + 90):
            f = Tilted(B, (0, -11.98, 64.55), .13)  # it stands steeper than the shell, with a small hood behind it
            B.tint = LEAD
            for q in (-1, 1):
                k = [(q * .62, -11.9, 64.7), (q * .62, -11.7, 66.15), (q * .62, -10.4, 66.4), (q * .62, -11.2, 65.2)]
                B.quad(*(k if q < 0 else k[::-1]), m)
            B.quad((-.62, -11.7, 66.15), (.62, -11.7, 66.15), (.62, -10.4, 66.4), (-.62, -10.4, 66.4), m)
            with B.paint(col("#2c2f30"), 0):
                f.rect(-.46, .46, .62, 1.55, plain("lm_dark", "#ffffff", .8, 0), .03)
            with B.paint(GOLD, 0):
                B.carve(f, "bull", 0, 0, 1.95, .02, 1.6)
    with B.paint(GOLD, 0):
        B.lathe([(13.3, 57.55), (13.36, 57.62), (13.36, 57.74), (13.22, 57.8)], M.gilt, 64)
        B.lathe([(6.05, 70.22), (6.12, 70.32), (5.98, 70.42)], M.gilt, 48)
    lantern(B)


class Tilted(Wall):
    """a wall that leans back; u = 0 in the middle"""

    def __init__(self, B, o, lean):
        self.B, self.o, self.l, self.uo, self.L = B, o, lean, 0, 1
        c, s = math.cos(lean), math.sin(lean)
        self.n3 = Vector((0, -c, s))

    def P(self, u, z, d=0.0):
        c, s = math.cos(self.l), math.sin(self.l)
        return (self.o[0] + u, self.o[1] + z * s - d * c, self.o[2] + z * c + d * s)


def seam(B, pts, w, h, mat, taper=0.0):
    """raised strip on the dome along pts, w wide, h high"""
    if not B.fine:
        pts = pts[:-1:2] + pts[-1:]
    n = len(pts)
    V, F, U = [], [], []
    L = 0
    for j, p in enumerate(pts):
        t = (pts[min(n - 1, j + 1)] - pts[max(0, j - 1)]).normalized()
        out = Vector((p.x, p.y, 0)).normalized()
        o = (out - t * out.dot(t)).normalized()
        s = t.cross(o)
        k = w / 2 * (1 - taper * j / (n - 1))
        V += [tuple(p - s * k), tuple(p - s * k * .8 + o * h), tuple(p + s * k * .8 + o * h), tuple(p + s * k)]
        if j:
            l2 = L + (p - pts[j - 1]).length
            for i in range(3):
                a, b = (j - 1) * 4 + i, j * 4 + i
                F.append([a, a + 1, b + 1, b])
                U.append([(i * .1, L), (i * .1 + .1, L), (i * .1 + .1, l2), (i * .1, l2)])
            L = l2
    B.raw(V, F, U, mat)


def lantern(B):
    G, m = M.gilt, M.metal
    LD = tuple(v * .8 for v in LEAD)
    B.tint, B.vary = LD, .04
    B.lathe([(5.9, 70.35), (5.95, 70.6), (5.72, 70.75), (5.72, 71.0), (4.3, 71.02)], m, 32)
    with B.paint(TEAL, 0):  # railed walk
        for z in (71.1, 71.6, 72.2):
            B.lathe([(5.52, z), (5.56, z + .03), (5.52, z + .06), (5.48, z + .03), (5.52, z)], IRON(), 24)
        for i in range(40):
            a = 2 * math.pi * i / 40
            B.box((5.52 * math.cos(a), 5.52 * math.sin(a), 71.62), (.035, .035, 1.2), IRON(), faces="xXyY")
    with B.paint(GOLD, 0):
        for i in range(16):
            a = 2 * math.pi * (i + .5) / 16
            B.sphere((5.52 * math.cos(a), 5.52 * math.sin(a), 72.36), .11, G, 6, 4)
    B.tint = LD
    B.lathe([(4.25, 71.0), (4.25, 71.35), (3.95, 71.45), (3.75, 72.7), (3.95, 72.85), (4.1, 73.0), (4.1, 73.12), (3.2, 73.2), (3.05, 74.35)], m, 16, phase=11.25)
    with B.paint(GOLD, 0):
        B.lathe([(3.1, 74.35), (3.35, 74.5), (3.9, 74.8), (4.15, 74.95), (4.15, 75.12)], G, 16, phase=11.25)
        B.lathe([(4.28, 71.3), (4.32, 71.36), (4.2, 71.44)], G, 16, phase=11.25)
    B.lathe([(4.15, 75.12), (2.7, 75.3), (2.7, 75.9)], m, 16, phase=11.25)
    # open storey: eight piers, arches, paired gilt columns
    for i in range(8):
        a = 45 * i
        with B.put(0, 0, a):
            for q in (-1, 1):
                B.tint = LD
                B.box((q * .84, -2.35, 77.4), (.40, .62, 3.6), m, faces="xXyY")
                with B.paint(GOLD, 0):
                    B.lathe([(.17, 75.5), (.12, 75.68), (.115, 78.55), (.17, 78.8)], G, 6, (q * .92, -2.98, 0))
                    B.lathe([(.13, 73.2), (.085, 73.4), (.08, 74.3), (.12, 74.4)], G, 5, (q * .62, -3.35, 0))
            w = Wall(B, (-.98, -2.6), (.98, -2.6))
            B.tint = LD
            w.arch(.33, 1.63, 75.4, 77.7, m, .5, None, 0, 1.96, 79.0, n=8, sill=False)
            with B.paint(GOLD, 0):
                B.plate(w, "festoon", .98, 78.35, 1.5, .02) if B.fine else None
                B.sphere((0, -3.0, 75.55), .13, G, 6, 4)
        with B.put(0, 0, a + 22.5):
            urn_g(B, 0, -3.65, 75.12, 1.9)
            urn_g(B, 0, -2.72, 80.0, 2.1)
            urn_g(B, 0, -4.05, 73.1, 1.5)
    with B.paint(col("#3a3c3b"), 0):
        B.lathe([(1.5, 75.3), (1.5, 79.6)], plain("lm_dark", "#ffffff", .8, 0), 8)
    B.tint = LD
    B.lathe([(2.6, 78.8), (2.75, 79.0), (3.05, 79.2)], m, 16, phase=11.25)
    with B.paint(GOLD, 0):
        B.lathe([(3.05, 79.2), (3.45, 79.6), (3.5, 79.75), (3.5, 79.92), (2.6, 80.0)], G, 16, phase=11.25)
    B.tint = LD
    B.lathe([(2.6, 80.0), (2.05, 80.1), (2.0, 80.9), (1.62, 81.2), (1.6, 82.0), (1.25, 82.6), (1.05, 84.0), (.95, 85.2)], m, 12)
    with B.paint(GOLD, 0):
        B.lathe([(.95, 85.2), (1.2, 85.35), (1.26, 85.5), (1.2, 85.66), (.85, 85.75)], G, 12)
        for i in range(8):
            a = math.pi / 4 * i
            B.box((1.42 * math.cos(a), 1.42 * math.sin(a), 82.1), (.18, .18, 1.5), G, taper=.4)
            B.sphere((1.2 * math.cos(a), 1.2 * math.sin(a), 85.8), .16, G, 6, 4)
    B.tint = LD
    B.lathe([(.85, 85.75), (.70, 87.6), (.52, 89.7)], m, 10)
    with B.paint(GOLD, 0):
        B.lathe([(.52, 89.7), (.66, 89.8), (.66, 89.95), (.3, 90.1), (.22, 90.5), (.42, 90.8), (.46, 91.05), (.36, 91.35), (.16, 91.55), (.14, 92.0), (.30, 92.25), (.30, 92.5), (.12, 92.75), (.05, 93.4), (0, 93.45)], G, 10)


def urn_g(B, x, y, z, h):
    r = h * .13
    if not B.fine:
        with B.paint(GOLD, 0):
            B.sphere((x, y, z + h * .45), r * 1.15, M.gilt, 7, 3, sz=2.6)
        return
    with B.paint(GOLD, 0):
        B.lathe([(r, 0), (r * .5, h * .12), (r * 1.15, h * .42), (r * .45, h * .62), (r * .8, h * .75), (0, h)], M.gilt, 5, (x, y, z))


def build(B):
    n = lambda: len(B.f)
    t = n()

    def note(k):
        nonlocal t
        log(k, sum(len(f) - 2 for f in B.f[t:]))
        t = n()
    for back in (False, True):
        with B.put(0, 0, 180 if back else 0):
            for f in (False, True):
                with B.put(flip=f):
                    quarter(B, not back)
                    note("quarter")
            middle(B, not back)
            note("middle")
    both(B, lambda: (entablature(B), parapet(B)))
    note("cornices")
    roofs(B)
    note("roofs")
    drum(B)
    note("drum")
    dome(B)
    note("dome")


def far(B):
    F = far_mat()
    for f in (False, True):
        with B.put(flip=f):
            B.band(half(GW), [(.12, -3.4), (.12, 4.4), (0, 4.5), (0, 10.2), (0, 10.9), (-.9, 10.9), (-.9, 20.2), (-.35, 20.2), (-.35, 21.6), (.55, 21.7), (.55, 22.1), (-1.3, 22.1)], F, closed=False)
            B.band(half(AT), [(.7, 22.0), (.7, 23.4), (0, 23.4), (0, 26.15)], F, closed=False)
    for back in (0, 1):
        with B.put(0, 0, 180 * back):
            land = 4.4 if back else 3.7
            for p, z0, z1 in (([(-14.35, -17), (-14.35, -43.65), (-11.6, -43.65), (-11.6, -46.85), (11.6, -46.85), (11.6, -43.65), (14.35, -43.65), (14.35, -17)], -3, 10.9),
                              ([(-14.35, -17), (-14.35, -43.65), (14.35, -43.65), (14.35, -17)], 10.9, 24.2),
                              ([(-14.35, -19), (-14.35, -43.7), (-11.4, -43.7), (-11.4, -46.3), (11.4, -46.3), (11.4, -43.7), (14.35, -43.7), (14.35, -19)], 24.2, 28.5)):
                B.band(p, [(0, z0), (0, z1)], F, closed=False)
            B.quad((-11.9, -48.3, 10.9), (11.9, -48.3, 10.9), (11.9, -43, 10.9), (-11.9, -43, 10.9), F)
            for x in (-10.4, -8.25, -2.75, 2.75, 8.25, 10.4):
                B.cyl((x, -45.55, 10.9), (x, -45.55, 24.2), .8, .7, F, 5)
            B.poly([(-12.3, -46.9, 27.2), (12.3, -46.9, 27.2), (0, -46.9, 32.4)], F)
            B.quad((0, -46.9, 32.4), (12.3, -46.9, 27.2), (12.3, -19, 27.2), (0, -19, 32.4), F)
            B.quad((-12.3, -46.9, 27.2), (0, -46.9, 32.4), (0, -19, 32.4), (-12.3, -19, 27.2), F)
            for x0, x1 in ((-14.3, -11.0), (11.0, 14.3)):
                B.walls(rect_ring(x0, -45.4, x1, -17), 27, 29.2, F)
                B.flat([rect_ring(x0, -45.4, x1, -17)], 29.2, F)
            e = 53.7
            B.quad((-9.6, -e, 2.2), (9.6, -e, 2.2), (9.6, -49.9, land), (-9.6, -49.9, land), F)
            B.quad((-9.6, -49.9, land), (9.6, -49.9, land), (9.6, -46, land), (-9.6, -46, land), F)
    roofs(B, True)
    drum(B, True)
    dome(B, True)


#    az, el, dist, target, fov
V = [(25, 3, 120, (0, 0, 32), 52), (0, 1, 75, (0, -40, 26), 62), (8, -3, 9, (1.5, -47, 5.4), 72), (-28, 4, 26, (-30, -42, 12), 62),
     (12, 6, 95, (0, 0, 66), 26), (205, 2, 100, (0, 0, 30), 55), (4, 1, 42, (0, -46, 13), 58), (25, 3, 120, (0, 0, 32), 52), (0, -4, 5.0, (0, -47.5, 5.3), 78)]
#   eye (x, y, above the ground), target, fov, night
def night():
    """white floodlights low in the lawns, 12 m before the four fronts, so that the light dies away toward the cornice; lamps behind the columns, two rings
    on the roofs at the foot of drum and dome, one for the lantern"""
    L, W = [], "#fff3e4"
    for s in (-1, 1):
        for i in range(9):
            x = -56 + 14 * i
            L.append(dict(at=(x, s * 55.5, 3.1 if s < 0 else 3.7), to=(x, s * 43, 12), cd=15000, cone=108, blend=1.0, size=.3, color=W))
        for i in range(6):
            y = -35 + 14 * i
            L.append(dict(at=(s * 74.5, y, 3.2), to=(s * 62, y, 12), cd=15000, cone=108, blend=1.0, size=.3, color=W))
        for q in (-1, 0, 1):  # on the balcony, behind the giant columns
            L.append(dict(at=(q * 5.5, s * 45.0, 11.4), to=(q * 5.5, s * 44.4, 20), area=(2.4, .3), lm=3600, color="#ffe6c4"))
        for q in (-1, 1):
            L.append(dict(at=(q * 10, s * 58, 3.2), to=(q * 4, s * 46, 17), cd=15000, cone=84, blend=1.0, size=.3, color=W))
    for i in range(12):
        a = math.radians(30 * i + 15)
        p = lambda r, z: (r * math.sin(a), -r * math.cos(a), z)
        L.append(dict(at=p(27, 33.8), to=p(15.5, 49), cd=32000, cone=80, blend=1.0, size=.3, color=W))
        L.append(dict(at=p(17.0, 51.9), to=p(9.6, 65), cd=25000, cone=66, blend=1.0, size=.2, color=W))
        if i % 2:
            L.append(dict(at=p(5.3, 71.4), to=p(2.0, 78), cd=2500, cone=96, blend=1.0, size=.15, color=W))
    return dict(lamps=L)


def heed(p):
    """weight on the sheet: the two temple fronts and the ground floor first"""
    import weather as WE
    k = WE.street(p, 12, .46)
    a, b = (p["lo"][0] * p["u"] + p["lo"][1] * p["v"] + p["d"] * p["n"]), (p["hi"][0] * p["u"] + p["hi"][1] * p["v"] + p["d"] * p["n"])
    m = [(v + w) / 2 for v, w in zip(a, b)]
    if abs(m[0]) < 14 and 43 < abs(m[1]) < 62 and m[2] < 8.5:       # doors and steps, where one stands before them: also the shadows of the lamps there need it
        return 1.7
    return k * (1.0 if abs(p["n"][1]) > .7 else .7)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.75, repairs=.8, blocks=(1.65, .722, .035, 5.45), q=62))
EYES = [((6, -68, 1.7), (0, -46, 13), 74, 0), ((3.5, -51.5, 1.7), (0, -47.8, 5.9), 74, 0), ((40, -110, 1.7), (0, -10, 34), 62, 0), ((30, -56, 1.7), (24, -42, 9), 74, 0),
        ((8, 66, 1.7), (0, 46, 13), 74, 0), ((95, -62, 1.7), (55, -20, 14), 70, 0), ((9.0, -58.5, 1.7), (10.6, -53, 6.5), 66, 0), ((2, -90, 60), (0, 0, 66), 40, 0), ((6, -68, 1.7), (0, -46, 13), 74, 1),
        ((8, 66, 1.7), (3, 46.8, 9.4), 22, 0), ((20, -150, 1.7), (0, 0, 30), 60, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM  # publish() builds with the richer builder
    if flag("count"):
        seen = counted(["carve", "plate", "doric", "balustrade", "rustic", "voussoirs", "surround", "window", "steps", "door", "small_rail", "attic", "gable", "urn", "lamp", "seam", "letters", "wedges", "lantern", "entablature", "band", "opening"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("ray"):
        ob = built(S, build, ao=False)
        for x, z in ((1.6 + .5, 7.02), (1.6 + .4, 7.1), (1.6 + .55, 6.95), (1.9, 7.9)):
            o = Vector((x, -60, z))
            for _ in range(4):
                h, p, n, i = ob.ray_cast(o, Vector((0, 1, 0)))
                if not h:
                    break
                log(x, z, "hit", round(p.y, 3), [round(v, 2) for v in n], ob.data.materials[ob.data.polygons[i].material_index].name, [round(v, 2) for v in ob.data.corner_normals[ob.data.polygons[i].loop_start].vector])
                o = p + Vector((0, .001, 0))
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"), fine=not flag("mid"), wear=dict(**WEAR, floods=dict(night(), size=2048)))
        k = flag("look")
        look(ob, "city_hall", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, night=(7,), footprint=[(x, -y) for x, y in GW[::-1]], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=95, to=420, wear=dict(**WEAR, floods=dict(night(), size=2048)))

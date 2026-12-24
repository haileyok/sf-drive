"""The towers on the crest of Russian Hill, as one sees them up Broadway and Columbus from North Beach: Bellaire Tower (1930), the Summit (1965),
Green Hill Tower, 945 and 947 Green Street, 1000 Green Street and Royal Towers above the Broadway tunnel.

  tools/b.sh russian_hill.py [--look 0,1]
Outlines and heights from the lidar of 2023 (the roofs at 0.5 m, cut at the main roof and at each step above it) and the city's footprints;
the floors by the rows of windows on photos (2020). One site for all: X along the street grid to the east (it turns 9.8 degrees from the map's
east), Y along it to the north, Z the height above the sea (base 0). Each tower stands on its own closed base, down to the lowest ground round it.
The look of each from photos: Bellaire white Art Deco with punched steel windows and a stepped crown, the Summit dark brown concrete with glass
from floor to ceiling behind balconies and a core that stands out on its narrow sides, Royal Towers cream piers with dark glass, 945 Green
cream with a cornice and a pavilion on the roof. Only the towers; the low houses round them are the generated city's.
For the engine (hero_russian_hill.py) the panes are real glass and the floors behind them get rooms and lamps; the game has no form for it yet."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("russian_hill", 50.0, 2250.0, 170.2, 0.0, "lidar 2023; X along the street grid (9.8 degrees north of the map's east), Z = height above the sea")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
WHITE_FRAME = lambda: plain("lm_frame_white", "#ffffff", .5, 0)
GLASS = {}          # tower -> glass material (the engine's hero puts tinted glass here); None: the builder's own

STUCCO, CREAM, CREAM2, DARK, GREY, WHITE = col("#e9e5dc"), col("#d9cdb3"), col("#ddd3bf"), col("#4b4038"), col("#c9c8c3"), col("#e4e2dc")
EDGE = col("#d2cec5")


def tower(key, name, ring, base, roof, fh, ground, style, **k):
    return dict(key=key, name=name, ring=ring, base=base, roof=roof, fh=fh, ground=ground, style=style, **k)


TOWERS = [
    tower("bellaire", "Bellaire Tower", [(-195.5, -17.5), (-194.0, -17.5), (-194.0, -19.0), (-178.5, -19.0), (-178.5, -17.5), (-177.0, -17.5), (-177.0, 7.9),
                                         (-178.5, 7.9), (-178.5, 9.4), (-194.0, 9.4), (-194.0, 7.9), (-195.5, 7.9)],
          86.5, 162.5, 3.25, 5.2, "punch", wall=STUCCO, bay=2.55, ww=1.15, wh=1.62, sill=.92, depth=.24, frame="iron", bars=(.5,), rails=(.62,),
          crown=[([(-190.0, -10.5), (-181.5, -10.5), (-181.5, 2.9), (-190.0, 2.9)], 166.9), ([(-189.0, -8.6), (-182.5, -8.6), (-182.5, -.6), (-189.0, -.6)], 171.4)],
          mast=((-185.8, -4.6), 171.4, 176.5), merlons=True),
    tower("summit", "The Summit", [(-9.5, -26.0), (22.5, -26.0), (22.5, 4.4), (-9.5, 4.4)],
          89.5, 180.6, 3.1, 4.6, "ribbon", wall=DARK, bay=2.1, rec=1.35, edge=EDGE, rail="glass", cores=[(-10.5, -16.6, -8.0, -4.1), (21.0, -16.6, 23.5, -4.1)],
          crown=[([(-10.0, -16.1), (22.0, -16.1), (22.0, -4.6), (-10.0, -4.6)], 184.6)], cap=.9),
    tower("green_hill", "Green Hill Tower", [(-137.0, 30.8), (-118.5, 30.8), (-118.5, 61.3), (-137.0, 61.3)],
          85.6, 162.2, 3.3, 4.8, "ribbon", wall=GREY, bay=2.3, rec=1.2, edge=WHITE, rail="bars",
          crown=[([(-132.5, 49.3), (-128.5, 49.3), (-128.5, 53.3), (-132.5, 53.3)], 165.8)], cap=.25),
    tower("royal", "Royal Towers", [(188.7, -31.6), (214.0, -31.6), (214.0, -14.6), (207.2, -14.6), (207.2, 6.9), (178.2, 6.9), (178.2, -14.6), (188.7, -14.6)],
          57.0, 162.4, 3.3, 5.0, "piers", wall=CREAM2, bay=2.9, pw=.48, pd=.38, sp=.72, rec=.22, balcony=lambda a, b: a[1] > -15 and b[1] > -15 and abs(a[1] - b[1]) > 1,
          crown=[([(186.0, -17.6), (208.7, -17.6), (208.7, -8.6), (186.0, -8.6)], 167.4)]),
    tower("green_945", "945 Green Street", [(77.1, -20.2), (94.1, -20.2), (94.1, 8.3), (70.1, 8.3), (70.1, -1.2), (77.1, -1.2)],
          80.0, 145.5, 3.05, 5.6, "punch", wall=CREAM, bay=2.35, ww=1.05, wh=1.68, sill=.85, depth=.26, frame="white", bars=(.5,), rails=(),
          crown=[([(83.6, -5.7), (93.1, -5.7), (93.1, 7.3), (83.6, 7.3)], 149.8)], cornice=1.15, pavilion=True, arched_top=True),
    tower("green_947", "947 Green Street", [(57.1, -18.7), (77.1, -18.7), (77.1, -1.2), (70.1, -1.2), (70.1, 8.3), (57.1, 8.3)],
          80.0, 131.0, 3.05, 4.6, "ribbon", wall=CREAM, bay=2.2, rec=1.25, edge=CREAM, rail="bars", cap=.2),
    tower("green_1000", "1000 Green Street", [(-52.0, 27.7), (-30.4, 27.7), (-30.4, 66.2), (-52.0, 66.2), (-52.0, 50.0), (-44.0, 50.0), (-44.0, 44.0), (-52.0, 44.0)],
          79.5, 131.0, 3.1, 4.4, "punch", wall=WHITE, bay=3.0, ww=1.9, wh=1.55, sill=.85, depth=.2, frame="white", bars=(.5,), rails=(),
          crown=[([(-43.4, 44.7), (-39.4, 44.7), (-39.4, 52.7), (-43.4, 52.7)], 135.2)]),
]


def floors(T):
    """(z of the floor, z of the next) for each storey above the ground floor"""
    z = T["base"] + T["ground"]
    n = int((T["roof"] - 1.1 - z) / T["fh"])
    fh = (T["roof"] - 1.1 - z) / n
    return [(z + i * fh, z + (i + 1) * fh) for i in range(n)]


def edges(ring):
    return list(zip(ring, ring[1:] + ring[:1]))


def corners(B, T, z0, z1, mat, s=.5):
    """a solid post at each corner of the outline, so that recessed glass and the slabs close there"""
    for x, y in T["ring"]:
        B.box((x, y, (z0 + z1) / 2), (s * 2, s * 2, z1 - z0), mat, faces="xXyY")


def glass(T):
    return GLASS.get(T["key"])


def punch(B, T):
    frame = IRON() if T["frame"] == "iron" else WHITE_FRAME()
    ft = col("#2b2d2e") if T["frame"] == "iron" else col("#e8e6e0")
    wall = M.stucco
    F = floors(T)
    for a, b in edges(T["ring"]):
        w = Wall(B, a, b)
        L = w.L
        n = max(1, int(round((L - .6) / T["bay"])))
        if L < 2.4:
            with B.paint(T["wall"], .03):
                w.rect(0, L, T["base"], T["roof"] + 1.1, wall)
            continue
        bw = (L - .6) / n
        cs = [.3 + bw * (i + .5) for i in range(n)]
        ww = min(T["ww"], bw - .5)
        with B.paint(T["wall"], .03):
            w.rect(0, L, T["base"], F[0][0], wall)                       # ground floor: plain, the doors are on the street side below sight
            for k, (z0, z1) in enumerate(F):
                top = k == len(F) - 1 and T.get("arched_top")
                holes = [(c - ww / 2, c + ww / 2, z0 + T["sill"], min(z1 - .35, z0 + T["sill"] + T["wh"])) for c in cs]
                B.opening(w, (0, L), (z0, z1), holes, wall, 0, T["depth"])
                if k % 1 == 0:                                             # a thin sill under each window
                    for u0, u1, za, zb in holes:
                        w.slab(u0 - .06, u1 + .06, za - .07, za, 0, .05, wall, "FTB")
            w.rect(0, L, F[-1][1], T["roof"] + 1.1, wall)                    # parapet
        with B.paint(ft, 0):
            for k, (z0, z1) in enumerate(F):
                for c in cs:
                    za, zb = z0 + T["sill"], min(z1 - .35, z0 + T["sill"] + T["wh"])
                    B.window(w, c - ww / 2, c + ww / 2, za, zb, -T["depth"], None, frame, ft, bars=T["bars"], rails=T["rails"], fw=.05, deep=.04, glass=glass(T))
    top_of(B, T)


def ribbon(B, T):
    """slabs that stand out as balcony fronts with a railing, glass from floor to ceiling set back behind them (on the outline moved in by `rec`);
    `cores`: plain walls of the core that stand out through the balconies, with a narrow slot of windows up them"""
    wall, F = M.smooth, floors(T)
    rec, ring = T["rec"], T["ring"]
    back, front = inset(ring, rec), inset(ring, -.12)
    top = T["roof"] + T.get("cap", .2) + .9
    for (a, b), (c, d) in zip(edges(ring), edges(back)):
        w, g = Wall(B, a, b), Wall(B, c, d)
        L = w.L
        with B.paint(T["wall"], .02):
            w.rect(0, L, T["base"], F[0][0], wall, 0)
            w.rect(0, L, F[-1][1], top, wall)                              # parapet over the last floor
        n = max(1, int(round(g.L / T["bay"])))
        bw = g.L / n
        for z0, z1 in F:
            with B.paint(T["edge"], .02):
                w.rect(0, L, z0 - .26, z0 + .14, wall, .12)                # the slab's front
            with B.paint(col("#2b2d2e"), 0):
                for i in range(n):
                    B.window(g, i * bw, (i + 1) * bw, z0 + .14, z1 - .18, 0, None, IRON(), col("#2b2d2e"), fw=.05, deep=.05, glass=glass(T))
                if T["rail"] == "bars":
                    w.slab(.1, L - .1, z0 + 1.02, z0 + 1.07, .03, .09, IRON(), "FTB")
                    k = max(1, int((L - .2) / .9))
                    for i in range(k + 1):
                        u = .1 + i * (L - .2) / k
                        w.slab(u - .02, u + .02, z0 + .14, z0 + 1.02, .04, .08, IRON(), "F")
            if T["rail"] == "glass":
                with B.paint(col("#c9d2d4"), 0):
                    w.rect(.05, L - .05, z0 + .14, z0 + 1.05, glass(T) or classic.rooms_mat(), .08)
                with B.paint(col("#2b2d2e"), 0):
                    w.slab(.05, L - .05, z0 + 1.05, z0 + 1.10, .03, .10, IRON(), "FTB")
    with B.paint(T["edge"], .02):
        for z0, z1 in F:
            B.flat([front, back], z0 + .14, wall)
            B.flat([front, back], z0 - .26, wall, up=False)
    with B.paint(T["wall"], .02):
        B.flat([front, back], F[-1][1] - .18, wall, up=False)
        for x0, y0, x1, y1 in T.get("cores", ()):
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, (T["base"] + top) / 2), (x1 - x0, y1 - y0, top - T["base"]), wall, faces="xXyYZ")
            out = x0 if x0 < ring[0][0] else x1
            for z0, z1 in F:                                                # the slot up the core
                with B.paint(col("#1d1f20"), 0):
                    w = Wall(B, (out, y0), (out, y1)) if out > x0 else Wall(B, (out, y1), (out, y0))
                    w.rect(w.L / 2 - .35, w.L / 2 + .35, z0 + .25, z1 - .25, glass(T) or classic.rooms_mat(), .02)
    top_of(B, T)


def piers(B, T):
    """precast piers on every bay, a spandrel under each row of windows, dark glass between; where `balcony` says, the glass is set back behind
    a slab front"""
    wall, F = M.smooth, floors(T)
    for a, b in edges(T["ring"]):
        w = Wall(B, a, b)
        L = w.L
        bal = T["balcony"](a, b)
        rec = 1.3 if bal else T["rec"]
        n = max(1, int(round(L / T["bay"])))
        bw = L / n
        with B.paint(T["wall"], .03):
            w.rect(0, L, T["base"], F[0][0], wall)
            w.rect(0, L, F[-1][1], T["roof"] + 1.1, wall)
            for i in range(n + 1):                                           # piers the whole height
                u = i * bw
                w.slab(max(0, u - T["pw"] / 2), min(L, u + T["pw"] / 2), F[0][0], F[-1][1], -rec, T["pd"], wall, "FLR")
            for z0, z1 in F:
                if bal:
                    w.slab(0, L, z0 - .15, z0 + .2, -rec, .1, wall, "FTB")
                else:
                    w.rect(0, L, z0, z0 + T["sp"], wall, 0)
                    w.reveal(0, L, z0 + T["sp"], z1, 0, -rec, wall, "TB")
        with B.paint(col("#25282a"), 0):
            for z0, z1 in F:
                za = z0 + (.2 if bal else T["sp"])
                for i in range(n):
                    u0, u1 = i * bw + T["pw"] / 2, (i + 1) * bw - T["pw"] / 2
                    B.window(w, u0, u1, za, z1, -rec, None, IRON(), col("#25282a"), bars=(.5,), fw=.05, deep=.04, glass=glass(T))
                if bal:
                    w.slab(.3, L - .3, z0 + 1.02, z0 + 1.07, .02, .08, IRON(), "FTB")
    top_of(B, T)


def top_of(B, T):
    """roof, parapet's inside, the steps of the crown, a cornice, the pavilion and the mast"""
    wall = M.stucco if T["style"] == "punch" else M.smooth
    ring = T["ring"]
    with B.paint(col("#77736b"), 0):
        B.flat([ring], T["roof"], M.roof)
        B.flat([ring], T["base"], M.roof, up=False)
    with B.paint(T["wall"], .02):
        top = T["roof"] + (1.1 if T["style"] != "ribbon" else T.get("cap", .2) + .9)
        B.flat([ring, inset(ring, .3)], top, wall)
        for a, b in edges(inset(ring, .3)):
            Wall(B, b, a).rect(0, math.dist(a, b), T["roof"], top, wall)
        if T.get("cornice"):                                                 # a heavy cornice: a band and a projecting cap
            for a, b in edges(ring):
                w = Wall(B, a, b)
                w.slab(-.3, w.L + .3, top - T["cornice"], top - T["cornice"] + .35, 0, .22, wall, "FTB")
                w.slab(-.75, w.L + .75, top - .32, top, 0, .62, wall, "FTB")
        if T.get("cap", 0) > .5:                                             # the Summit's flat roof slab, standing out all round
            out = inset(ring, -T["cap"])
            B.flat([out], top, wall)
            B.flat([out, ring], top - .35, wall, up=False)
            for a, b in edges(out):
                Wall(B, a, b).rect(0, math.dist(a, b), top - .35, top, wall)
        z = T["roof"]
        for k, (r, z1) in enumerate(T.get("crown", ())):
            for a, b in edges(r):
                w = Wall(B, a, b)
                w.rect(0, w.L, z, z1, wall)
                if T["style"] == "punch" and w.L > 3:                        # small windows in the steps of the crown
                    for c in [w.L * (i + .5) / max(1, int(w.L / 2.6)) for i in range(max(1, int(w.L / 2.6)))]:
                        with B.paint(col("#1d1f20"), 0):
                            w.rect(c - .4, c + .4, z + 1.2, min(z1 - .5, z + 2.6), glass(T) or classic.rooms_mat(), .02)
            B.flat([r], z1, wall)
            if T.get("merlons") and k == 0:                                  # the stepped parapet of the Art Deco tower
                for a, b in edges(T["ring"]):
                    w = Wall(B, a, b)
                    for i in range(int(w.L / 1.6)):
                        u = .8 + i * 1.6
                        if u + .5 < w.L:
                            w.slab(u - .45, u + .45, top, top + .55, -.3, 0, wall, "FLRT")
            z = z1 if T["style"] == "punch" else z
    if T.get("mast"):
        (x, y), z0, z1 = T["mast"]
        with B.paint(col("#2d2d2d"), 0):
            B.cyl((x, y, z0), (x, y, z1), .09, .05, IRON(), 6)
    if T.get("pavilion"):                                                    # 945 Green: a low hipped roof on the crown, and on its west end a round
        r, z1 = T["crown"][0]                                                # lantern of eight columns under a dome (lidar: 4.2 m across at 151.5,
        x0, y0 = r[0]                                                        # 1.7 m at 154, top 154.5)
        x1, y1 = r[2]
        with B.paint(col("#6f7a76"), 0):
            xa = x0 + 3.6                                                    # west of here a flat roof carries the lantern
            cx, cy, hx, hy, zr = (xa + x1) / 2, (y0 + y1) / 2, (x1 - xa) / 2 + .35, (y1 - y0) / 2 + .35, z1 + .05
            q = [(cx - hx, cy - hy, zr), (cx + hx, cy - hy, zr), (cx + hx, cy + hy, zr), (cx - hx, cy + hy, zr)]
            t = [(cx - hx * .3, cy, zr + 1.1), (cx + hx * .3, cy, zr + 1.1)] if hx > hy else [(cx, cy - hy * .3, zr + 1.1), (cx, cy + hy * .3, zr + 1.1)]
            F = [[0, 1, 5, 4], [1, 2, 5], [2, 3, 4, 5], [3, 0, 4]] if hx > hy else [[0, 1, 4], [1, 2, 5, 4], [2, 3, 5], [3, 0, 4, 5]]
            B.raw([*q, *t], F, [[(0, 0)] * len(f) for f in F], M.roof)
        lantern(B, (x0 + 1.75, cy + .3), z1, wall, glass(T) or plain("lm_rh_drum", "#3b3f3d", .25, 0), .85)


def lantern(B, c, z0, wall, gl, k=1.0):
    """a tempietto: a round step, eight columns before a glazed drum, a ring of entablature and a dome with a finial; k scales its plan"""
    x, y = c
    with B.paint(CREAM, .02):
        B.cyl((x, y, z0), (x, y, z0 + .45), 2.15 * k, 2.15 * k, wall, 24, cap1=True)
        for i in range(8):
            a = math.tau * (i + .5) / 8
            px, py = x + 1.85 * k * math.cos(a), y + 1.85 * k * math.sin(a)
            B.cyl((px, py, z0 + .45), (px, py, z0 + .62), .2 * k, .2 * k, wall, 8, cap1=True)          # the base
            B.cyl((px, py, z0 + .62), (px, py, z0 + 1.82), .15 * k, .13 * k, wall, 8)                  # the shaft, a little tapered
            B.cyl((px, py, z0 + 1.82), (px, py, z0 + 1.98), .14 * k, .2 * k, wall, 8)                  # the capital
        B.cyl((x, y, z0 + 1.98), (x, y, z0 + 2.38), 2.2 * k, 2.2 * k, wall, 24, cap0=True)
        B.cyl((x, y, z0 + 2.38), (x, y, z0 + 2.48), 2.32 * k, 2.32 * k, wall, 24, cap0=True, cap1=True)   # the cornice's lip
    with B.paint((1, 1, 1), 0):
        B.cyl((x, y, z0 + .45), (x, y, z0 + 1.98), 1.45 * k, 1.45 * k, gl, 16)                        # the drum, glazed
    prof = [(2.1, 0), (2.0, .45), (1.75, .95), (1.35, 1.4), (.8, 1.75), (.25, 1.92)]
    with B.paint(col("#b9b2a2"), .03):
        for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
            B.cyl((x, y, z0 + 2.48 + h0), (x, y, z0 + 2.48 + h1), r0 * k, r1 * k, wall, 24)
        B.cyl((x, y, z0 + 2.48 + 1.92), (x, y, z0 + 2.48 + 2.05), .25 * k, .12 * k, wall, 12, cap1=True)
    with B.paint(col("#2d2d2d"), 0):
        B.cyl((x, y, z0 + 4.53), (x, y, z0 + 4.75), .03 * k, .02 * k, IRON(), 6)

def inset(ring, d):
    """the outline moved in by d (out for d < 0); corners mitred, for outlines whose sides run along X and Y"""
    n = len(ring)
    out = []
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    s = 1 if area > 0 else -1
    for i in range(n):
        p0, p1, p2 = ring[i - 1], ring[i], ring[(i + 1) % n]
        e1 = (p1[0] - p0[0], p1[1] - p0[1])
        e2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1, l2 = math.hypot(*e1), math.hypot(*e2)
        n1 = (-e1[1] / l1 * s, e1[0] / l1 * s)
        n2 = (-e2[1] / l2 * s, e2[0] / l2 * s)
        m = (n1[0] + n2[0], n1[1] + n2[1])
        k = 1 + n1[0] * n2[0] + n1[1] * n2[1]
        out.append((p1[0] + m[0] * d / k, p1[1] + m[1] * d / k))
    return out


def build(B):
    fine = B.fine
    B.fine = False                       # 600 m and more away: windows with the fronts of their frames only
    for T in TOWERS:
        {"punch": punch, "ribbon": ribbon, "piers": piers}[T["style"]](B, T)
    B.fine = fine


EYES = [((260, -560, 120), (60, 0, 140), 26, 0), ((420, -180, 70), (100, 10, 140), 30, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"))
        k = flag("look")
        look(ob, "russian_hill", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))

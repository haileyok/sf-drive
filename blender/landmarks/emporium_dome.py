"""The dome of the old Emporium, 1908, now over the shopping centre at Market and Fifth: a drum with twelve lunettes, a dome of iron and glass between ribs, a lantern.
It stands in a hollow of the roof, 42 m above the sea, and shows from the hills and the towers only.

  tools/b.sh emporium_dome.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the two forms
Section, centre and lantern from the lidar of 2023; ribs, panes and lunettes counted on a photograph from inside."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("emporium_dome", 847.9, 685.8, math.degrees(5.495), 42.39, "lidar 2023; front = Market Street")
CX, CY = 1.0, -.7
R = 15.9
WALL = col("#b9b2a2")
IRON_ = raw("#8d9392")
STEEL = lambda: plain("lm_tin", "#ffffff", .42, 0)
GLASS = lambda: plain("emporium_light_glow", "#55656b", .10, 0, "#ffe2b4", .9)
#   section of the glass: radius, height
SEC = [(15.55, 7.15), (14.2, 8.35), (12.9, 9.35), (11.5, 10.45), (10.0, 11.6), (8.4, 12.75), (6.8, 13.85), (5.2, 14.9)]


def sec(t):
    """point of the section at t = 0..1"""
    f = t * (len(SEC) - 1)
    i = min(int(f), len(SEC) - 2)
    a, b = SEC[i], SEC[i + 1]
    return a[0] + (b[0] - a[0]) * (f - i), a[1] + (b[1] - a[1]) * (f - i)


def pol(r, a, z):
    return (CX + r * math.cos(math.radians(a)), CY + r * math.sin(math.radians(a)), z)


def bar(B, p, q, w, h, out):
    """flat bar on the shell; out = direction away from it"""
    p, q, n = Vector(p), Vector(q), Vector(out)
    s = (q - p).cross(n).normalized() * w / 2
    n = n.normalized() * h
    v = [p - s, q - s, q + s, p + s]
    B.raw(v + [k + n for k in v], [[7, 6, 5, 4], [0, 1, 5, 4], [2, 3, 7, 6]], [[(0, 0)] * 4] * 3, STEEL())


def build(B, F=None):
    fine = B.fine and not F
    g = F or M.stucco
    with B.paint(WALL if not F else raw("#8f897c"), .03):
        B.lathe([(R + .25, -.6), (R + .25, .9), (R, 1.0), (R, 6.0), (R + .12, 6.05), (R + .12, 6.2), (R + .45, 6.45), (R + .45, 6.75), (R + .30, 6.85), (R - .2, 7.0), (15.64, 7.0), (15.64, 7.33), (15.2, 7.4)], g, 48 if not F else 24, (CX, CY, 0))
    N = 24
    n = 24 if F else 48
    with B.paint((1, 1, 1) if not F else raw("#7d8a90"), 0):
        for (r0, z0), (r1, z1) in zip(SEC, SEC[1:]) if not F else [(SEC[0], SEC[3]), (SEC[3], SEC[-1])]:
            for i in range(n):
                a, b = 360 * i / n, 360 * (i + 1) / n
                B.raw([pol(r0, a, z0), pol(r0, b, z0), pol(r1, b, z1), pol(r1, a, z1)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F or GLASS())
        B.lathe([(4.15, 15.6), (4.15, 17.5)], F or GLASS(), 24, (CX, CY, 0))
        B.lathe([(4.2, 17.9), (2.6, 18.7), (0, 19.3)], F or GLASS(), 24, (CX, CY, 0))
    with B.paint(IRON_, .02):
        B.lathe([(5.5, 14.7), (5.6, 14.8), (5.55, 15.15), (4.6, 15.4), (4.25, 15.6)], F or STEEL(), 48 if not F else 24, (CX, CY, 0))
        B.lathe([(4.15, 17.5), (4.45, 17.6), (4.5, 17.8), (4.2, 17.95)], F or STEEL(), 48 if not F else 24, (CX, CY, 0))
        if not F:
            B.lathe([(.35, 19.1), (.25, 19.35), (.10, 19.5), (.05, 20.2), (0, 20.3)], STEEL(), 8, (CX, CY, 0))
            m = 7 if fine else 4
            for k in range(12):         # broad ribs, slim bars between them
                a = 15 + 30 * k
                P = [sec(i / m) for i in range(m + 1)]
                for (r0, z0), (r1, z1) in zip(P, P[1:]):
                    o = pol(1, a, 1.1)
                    o = (o[0] - CX, o[1] - CY, 1.1)
                    bar(B, pol(r0, a, z0), pol(r1, a, z1), .55, .16, o)
                    for j in range(1, 5):
                        if fine or j in (2, 3):
                            b = a + 6 * j
                            bar(B, pol(r0, b, z0), pol(r1, b, z1), .09, .08, (math.cos(math.radians(b)), math.sin(math.radians(b)), 1.1))
            for i in range(1, 14 if fine else 5):
                r, z = sec(i / (14 if fine else 5))
                B.lathe([(r + .05, z - .02), (r + .05, z + .05), (r - .05, z + .11)], STEEL(), 48, (CX, CY, 0))
            for k in range(24):
                a = 15 * k
                bar(B, pol(4.17, a, 15.6), pol(4.17, a, 17.5), .10, .07, (math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
                bar(B, pol(4.2, a, 17.93), pol(.3, a, 19.28), .07, .06, (0, 0, 1))
        # lunettes in the drum, their arched heads stand a little above the edge
        for k in range(12):
            a = 30 * k
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            t = Vector((-s, c))
            mid = Vector((CX + (R + .55) * c, CY + (R + .55) * s))
            w = Wall(B, mid - t * 3.0, mid + t * 3.0)
            q = [(3.0 + 2.6 * math.cos(math.radians(x)), 4.4 + 2.9 * math.sin(math.radians(x))) for x in range(0, 181, 15 if fine else 30)]
            with B.paint(WALL if not F else raw("#8f897c"), .03):
                back = [w.P(u, z, -1.6) for u, z in q]
                fr = [w.P(u, z, 0) for u, z in q]
                e = len(q)
                B.raw(fr + back, [[i + 1, i, e + i, e + i + 1] for i in range(e - 1)][::1], [[(0, 0), (0, .7), (1.6, .7), (1.6, 0)]] * (e - 1), g)
                if not F:
                    rim(B, w, q, [(0, 0), (0, .10), (.35, .10), (.35, .02)], g)
            if not F:
                with B.paint((1, 1, 1), 0):
                    shape(B, w, [[(3.0 + 2.28 * math.cos(math.radians(x)), 4.4 + 2.55 * math.sin(math.radians(x))) for x in range(0, 181, 15 if fine else 30)]], GLASS(), 0)
                with B.paint(IRON_, 0):
                    for x in ((30, 60, 90, 120, 150) if fine else (60, 120)):
                        d = (math.cos(math.radians(x)), math.sin(math.radians(x)))
                        T = Tilt(w, 3.0, 4.4, x)
                        T.slab(.5, 2.35, -.03, .03, 0, .05, STEEL(), "FTB")
                    w.slab(.7, 5.3, 4.36, 4.46, 0, .08, STEEL(), "FTB")
            else:
                B.poly([w.P(u, z, 0) for u, z in q], F)
    if not F:
        with B.paint(col("#94908a"), 0):
            B.flat([ngon(24, R + 3.4, CX, CY)], .02, M.roof)


def far(B):
    build(B, far_mat())


def night():
    return dict(lamps=[dict(at=pol(R + 2.4, 30 * k + 15, .4), to=pol(R, 30 * k + 15, 7), cd=300, cone=110, blend=1.0, size=.15, color="#ffe2b4") for k in range(12)])


def heed(p):
    return .6


WEAR = dict(N=512, weight=heed, dirt=dict(strength=.8, repairs=.3, q=60))
V = [(-40, 30, 60, (0, 0, 8), 50), (40, 20, 70, (0, 0, 8), 50)]
EYES = [((-30, -38, 52), (0, 0, 8), 50, 0), ((-12, -24, 46), (2, -3, 9), 66, 0), ((-30, -38, 52), (0, 0, 8), 50, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=512)))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[pol(R + .4, 30 * k, 0)[:2] for k in range(12)], extrude=1.0, reach=3.0, far_size=512, size=(900, 700), to=300, wear=dict(**WEAR, floods=dict(night(), size=512)))

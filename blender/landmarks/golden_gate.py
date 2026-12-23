"""The Golden Gate Bridge, as it is seen from the city's hills and its northern shore: the two towers with their stepped legs and portal struts,
the main cables and the suspenders, the stiffening truss under the roadway, the side spans to the anchorages; International Orange.

  tools/b4.sh golden_gate.py [--look 0,2] [--fast] [--count]
Place and heights from OpenStreetMap (the towers' parts: piers to 13 m, legs to 225 m, struts at 185-193 and 215-223 m, the roadway at 73-76 m by
the towers; leg centres 27.4 m apart) and the bridge's own figures: main span 1280 m, side spans 343 m, the cables 0.92 m thick, 27.4 m apart,
their lowest point by the middle of the span, suspenders every 15.24 m, a truss 7.6 m deep under the deck. Lamps along the roadway, red lights on the
towers' tops; the towers floodlit at night (landmarks_glow.floods). Model frame: X along the bridge towards Marin, Y across (east positive)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

T_SF = (-5468.5, 3932.2)                    # middle of the San Francisco tower, world x, z
T_MA = (-5595.0, 5203.0)                    # and of the Marin tower
C = ((T_SF[0] + T_MA[0]) / 2, (T_SF[1] + T_MA[1]) / 2)
AX = math.degrees(math.atan2(T_MA[1] - T_SF[1], T_MA[0] - T_SF[0]))
S = Site("golden_gate", C[0], C[1], 0.0, 0.0, "OpenStreetMap (towers' parts, roadway), the bridge's figures")
HALF = math.hypot(T_MA[0] - T_SF[0], T_MA[1] - T_SF[1]) / 2   # 638.6: middle to a tower
SIDE = 343.0
LEG = 13.7                                   # leg centres from the axis
TOP, PIER = 225.0, 13.0
SADDLE = 218.0
DECK_T, DECK_M, DECK_A = 75.0, 78.0, 68.0    # roadway top at the towers, the middle of the span, the anchorages
CABLE_LOW = DECK_M + 2.0
ORANGE = col("#a83c27")
_a = (-(T_MA[0] - T_SF[0]) / (2 * HALF), -(T_MA[1] - T_SF[1]) / (2 * HALF))    # the axis in the model's frame
_p = (-_a[1], _a[0])


def P(s, t, z=0.0):
    """model point at s along the axis (towards Marin) from the middle, t across, height z"""
    return (_a[0] * s + _p[0] * t, _a[1] * s + _p[1] * t, z)


STEEL = lambda: plain("golden_gate_steel", "#ffffff", .55, .2)
ROAD = lambda: plain("golden_gate_road", "#3a3a3a", .9, 0)
CONC = lambda: plain("golden_gate_pier", "#bdb7ab", .9, 0)
LAMP = lambda: plain("golden_gate_lamp_glow", "#ffe6b8", .3, 0, "#ffc070", 8.0)
RED = lambda: plain("golden_gate_aviation", "#ff2a10", .3, 0, "#ff2a10", 10.0)


def deck_z(s):
    a = abs(s)
    if a <= HALF:
        return DECK_T + (DECK_M - DECK_T) * (1 - (a / HALF) ** 2)
    return DECK_T + (DECK_A - DECK_T) * min(1.0, (a - HALF) / SIDE)


def cable_z(s):
    a = abs(s)
    if a <= HALF:
        return CABLE_LOW + (SADDLE - CABLE_LOW) * (a / HALF) ** 2
    u = min(1.0, (a - HALF) / SIDE)
    return SADDLE + (DECK_A + 2.0 - SADDLE) * u - 9.0 * 4 * u * (1 - u)


def obox(B, s0, s1, t0, t1, z0, z1, mat, faces="xXyYzZ"):
    """a box with its sides along the axis: s0..s1, t0..t1, z0..z1"""
    c = P((s0 + s1) / 2, (t0 + t1) / 2, (z0 + z1) / 2)
    with B.put(c[0], c[1], math.degrees(math.atan2(_a[1], _a[0])), c[2]):
        B.box((0, 0, 0), (s1 - s0, t1 - t0, z1 - z0), mat, faces=faces)


def tower(B, s):
    """legs stepping in at the struts, four portals above the roadway, the pier below"""
    steps = [(PIER, 74.0, 10.4, 16.0), (74.0, 123.0, 9.4, 14.0), (123.0, 162.0, 8.4, 12.2), (162.0, 195.0, 7.4, 10.6), (195.0, TOP, 6.4, 9.2)]
    with B.paint(ORANGE, .03):
        for t in (-LEG, LEG):
            for z0, z1, w, d in steps:
                obox(B, s - d / 2, s + d / 2, t - w / 2, t + w / 2, z0, z1 + .01, STEEL(), "xXyYZ")
                for k in (-1, 1):                    # the legs' vertical ribs, Art Deco
                    obox(B, s - d / 2 - .25, s - d / 2, t + k * w * .25 - .4, t + k * w * .25 + .4, z0, z1, STEEL(), "xyYZ")
                    obox(B, s + d / 2, s + d / 2 + .25, t + k * w * .25 - .4, t + k * w * .25 + .4, z0, z1, STEEL(), "XyYZ")
        for z0, z1 in ((DECK_T + 9.0, DECK_T + 15.0), (126.0, 132.0), (156.0, 162.0), (185.0, 193.0), (215.0, 223.0)):
            obox(B, s - 3.0, s + 3.0, -LEG + 4.0, LEG - 4.0, z0, z1, STEEL())
            obox(B, s - 3.2, s + 3.2, -LEG + 4.0, LEG - 4.0, z0 + .8, z0 + 1.4, STEEL(), "xXzZ")
            obox(B, s - 3.2, s + 3.2, -LEG + 4.0, LEG - 4.0, z1 - 1.4, z1 - .8, STEEL(), "xXzZ")
        for t in (-LEG, LEG):                        # the saddles' housings
            obox(B, s - 5.0, s + 5.0, t - 3.6, t + 3.6, TOP, TOP + 2.4, STEEL(), "xXyYZ")
        for z0, z1 in ((20.0, 26.0), (45.0, 51.0)):  # the bracing below the roadway
            obox(B, s - 3.0, s + 3.0, -LEG + 4.6, LEG - 4.6, z0, z1, STEEL())
    with B.paint(col("#c9c3b6"), .04):
        obox(B, s - 22.0, s + 22.0, -22.0, 22.0, -6.0, PIER, CONC(), "xXyYZ")
    with B.paint((1, 1, 1), 0):
        for t in (-LEG, LEG):
            obox(B, s - .18, s + .18, t - .18, t + .18, TOP + 2.4, TOP + 2.8, RED(), "xXyYZ")


def cable(B):
    with B.paint(ORANGE, .02):
        for t in (-LEG, LEG):
            ss = list(np.linspace(-HALF - SIDE, -HALF, 18)) + list(np.linspace(-HALF, HALF, 80))[1:] + list(np.linspace(HALF, HALF + SIDE, 18))[1:]
            pts = [P(s, t, cable_z(s)) for s in ss]
            B.tube(pts, .46, STEEL(), seg=8 if B.fine else 6)
            for s in np.arange(-HALF - SIDE + 15.24, HALF + SIDE - 10, 15.24):    # suspenders, a pair of ropes at each panel point
                if abs(abs(s) - HALF) < 8:
                    continue
                z0, z1 = deck_z(s) + .5, cable_z(s) - .4
                if z1 - z0 < 1.0:
                    continue
                obox(B, s - .12, s + .12, t - .3, t + .3, z0, z1, STEEL(), "xXyY")


def deck(B):
    ss = np.linspace(-HALF - SIDE, HALF + SIDE, 140)
    with B.paint(ORANGE, .02):
        for k in range(len(ss) - 1):
            s0, s1 = ss[k], ss[k + 1]
            z0, z1 = deck_z(s0), deck_z(s1)
            for t in (-13.7, 13.7):                   # the two stiffening trusses: chords and their diagonals
                q = [P(s0, t, z0 - .4), P(s1, t, z1 - .4)]
                B.tube(q, .35, STEEL(), seg=4)
                q = [P(s0, t, z0 - 7.6), P(s1, t, z1 - 7.6)]
                B.tube(q, .35, STEEL(), seg=4)
                B.tube([P(s0, t, z0 - 7.6), P((s0 + s1) / 2, t, (z0 + z1) / 2 - .4)], .2, STEEL(), seg=4)
                B.tube([P((s0 + s1) / 2, t, (z0 + z1) / 2 - .4), P(s1, t, z1 - 7.6)], .2, STEEL(), seg=4)
            B.raw([P(s0, -13.9, z0 - 7.7), P(s1, -13.9, z1 - 7.7), P(s1, 13.9, z1 - 7.7), P(s0, 13.9, z0 - 7.7)], [[0, 3, 2, 1]], [[(0, 0), (0, 1), (1, 1), (1, 0)]], STEEL())
            B.raw([P(s0, -14.6, z0 - .5), P(s1, -14.6, z1 - .5), P(s1, 14.6, z1 - .5), P(s0, 14.6, z0 - .5)], [[0, 3, 2, 1]], [[(0, 0), (0, 1), (1, 1), (1, 0)]], STEEL())
            for t, sg in ((-14.6, -1), (14.6, 1)):    # the railings
                B.raw([P(s0, t, z0 - .5), P(s1, t, z1 - .5), P(s1, t, z1 + 1.1), P(s0, t, z0 + 1.1)], [[0, 1, 2, 3] if sg < 0 else [0, 3, 2, 1]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], STEEL())
    with B.paint((1, 1, 1), 0):
        for k in range(len(ss) - 1):
            s0, s1 = ss[k], ss[k + 1]
            z0, z1 = deck_z(s0), deck_z(s1)
            B.raw([P(s0, -14.5, z0), P(s1, -14.5, z1), P(s1, 14.5, z1), P(s0, 14.5, z0)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], ROAD())
    with B.paint(ORANGE, .02):
        for s in np.arange(-HALF - SIDE + 25, HALF + SIDE - 20, 50.0):      # lamp standards on both kerbs
            for t, sg in ((-12.4, 1), (12.4, -1)):
                z = deck_z(s)
                obox(B, s - .12, s + .12, t - .12, t + .12, z, z + 8.0, STEEL(), "xXyY")
                obox(B, s - .1, s + .1, t, t + sg * 1.6, z + 7.9, z + 8.1, STEEL(), "xXzZ")
                with B.paint((1, 1, 1), 0):
                    obox(B, s - .3, s + .3, t + sg * 1.3, t + sg * 1.9, z + 7.75, z + 7.9, LAMP(), "z")


def anchorages(B):
    with B.paint(col("#cdc6b8"), .04):
        for s in (-HALF - SIDE, HALF + SIDE):
            obox(B, s - 20, s + 20, -22, 22, -4.0, DECK_A - 1.0, CONC(), "xXyYZ")


def build(B):
    for s in (-HALF, HALF):
        tower(B, s)
    cable(B)
    deck(B)
    anchorages(B)


def far(B):
    build(B)


EYES = [((-900.0, -1200.0, 60.0), (0.0, 0.0, 90.0), 45, 0), ((-HALF - 400.0, 300.0, 20.0), (-HALF, 0.0, 120.0), 40, 0), ((-900.0, -1200.0, 60.0), (0.0, 0.0, 90.0), 45, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=False, fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, [(-40, 15, 2400, (0, 0, 100), 45)], footprint=None, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=2000)

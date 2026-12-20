"""Sign plates (one atlas) and street-name blades.  blender -b -P signs.py [-- --sheet]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from kit import *  # noqa
import json
import math
import numpy as np
import glyphs as G
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from PIL import Image, ImageDraw
from scipy import ndimage

RED, WHITE, BLACK, YEL, FYG, GREEN, BLUE, ALU = "#a5141e", "#eeefec", "#141414", "#f2b40a", "#c3e619", "#0a6a45", "#0e4a94", "#a9abad"


# ---------------------------------------------------------------- little drawing vocabulary (metres, y up, centre 0,0)
def T(txt, h, x=0.0, y=0.0, w=None, col=BLACK, stroke=0.165, spacing=0.17):
    """text centred on x, y; squeezed to width w when needed"""
    g, W = G.text_shapes(txt, h, stroke, spacing)
    k = min(1.0, w / W) if w else 1.0
    return affinity.translate(affinity.scale(g, k, 1, origin=(0, 0)), x - W * k / 2, y - h / 2), col


def rr(w, h, r):
    return box(-w / 2 + r, -h / 2 + r, w / 2 - r, h / 2 - r).buffer(r, 24)


def ring(outer, t):
    return outer.difference(outer.buffer(-t, join_style="mitre"))


def at(g, x, y):
    return affinity.translate(g, x, y)


def line(pts, t, cap="flat", join="mitre"):
    return LineString(pts).buffer(t / 2, cap_style=cap, join_style=join)


def arrow(L, t, head, ang=0.0, shaft=True):
    """arrow along +x, centred"""
    tip = Polygon([(L / 2, 0), (L / 2 - head, head * .62), (L / 2 - head, -head * .62)])
    g = unary_union([box(-L / 2, -t / 2, L / 2 - head * .8, t / 2), tip]) if shaft else tip
    return affinity.rotate(g, ang, origin=(0, 0))


def octagon(w, r=0.03):
    a = w / 2
    b = a * math.tan(math.pi / 8)
    return Polygon([(a, -b), (a, b), (b, a), (-b, a), (-a, b), (-a, -b), (-b, -a), (b, -a)]).buffer(-r).buffer(r, 8)


def diamond(side, r=0.04):
    return affinity.rotate(rr(side, side, r), 45, origin=(0, 0))


def no_circle(d, t):
    c = Point(0, 0).buffer(d / 2, 64)
    return unary_union([c.difference(Point(0, 0).buffer(d / 2 - t, 64)), affinity.rotate(box(-d / 2 + t / 2, -t / 2, d / 2 - t / 2, t / 2), -45, origin=(0, 0))])


def turn_arrow(k=1.0, left=True, u=False):
    if u:
        p = [(.09, -.17), (.09, .05)] + [(.09 * math.cos(math.radians(a)), .05 + .09 * math.sin(math.radians(a))) for a in range(0, 181, 15)] + [(-.09, -.03)]
        g = unary_union([line(p, .05, join="round"), at(arrow(.12, .0, .12, -90, False), -.09, -.09)])
    else:
        p = [(.09, -.18), (.09, 0)] + [(.03 + .06 * math.cos(math.radians(a)), .06 * math.sin(math.radians(a))) for a in range(0, 91, 15)] + [(-.05, .06)]
        g = unary_union([line(p, .05, join="round"), at(arrow(.12, .0, .12, 180, False), -.115, .06)])
    g = affinity.scale(g, k, k, origin=(0, 0))
    return g if left else affinity.scale(g, -1, 1, origin=(0, 0))


def person(k):
    """walking pedestrian of height k, centred"""
    L = lambda pts, t: line([(x * k, y * k) for x, y in pts], t * k, "round", "round")
    return unary_union([Point(.02 * k, .42 * k).buffer(.075 * k), L([(.0, .30), (-.02, .02)], .15), L([(-.01, .02), (.09, -.2), (.13, -.48)], .075),
                        L([(-.02, .02), (-.07, -.22), (-.2, -.44)], .075), L([(.02, .29), (.14, .13), (.22, .06)], .055), L([(-.03, .29), (-.14, .15), (-.13, .0)], .055)])


def bike(k):
    r = .2 * k
    a, b = (-.29 * k, -.1 * k), (.29 * k, -.1 * k)
    wh = [Point(p).buffer(r, 32).difference(Point(p).buffer(r - .035 * k, 32)) for p in (a, b)]
    fr = [line([a, (-.04 * k, -.1 * k), (.2 * k, .14 * k), (-.1 * k, .14 * k), a], .035 * k), line([(-.04 * k, -.1 * k), (-.13 * k, .22 * k)], .035 * k),
          line([b, (.18 * k, .24 * k), (.27 * k, .26 * k)], .035 * k), line([(-.2 * k, .22 * k), (-.06 * k, .22 * k)], .05 * k, "round")]
    return unary_union(wh + fr)


def wheelchair(k):
    w = Point(-.02 * k, -.2 * k).buffer(.27 * k, 32).difference(Point(-.02 * k, -.2 * k).buffer(.2 * k, 32)).difference(box(-.5 * k, 0, .5 * k, .3 * k)).difference(box(0, -.05 * k, .5 * k, .3 * k))
    return unary_union([Point(-.08 * k, .4 * k).buffer(.075 * k), w, line([(-.06 * k, .15 * k), (.13 * k, .15 * k)], .06 * k, "round"),
                        line([(-.08 * k, .28 * k), (-.05 * k, -.02 * k), (.16 * k, -.02 * k), (.26 * k, -.33 * k), (.34 * k, -.3 * k)], .08 * k, "round", "round")])


def tow(k):
    P = lambda pts: Polygon([(x * k, y * k) for x, y in pts])
    return unary_union([P([(-.5, -.1), (-.5, .02), (-.36, .05), (-.28, .17), (-.12, .17), (-.12, .02), (.12, .02), (.12, -.1)]),
                        line([(-.1 * k, 0), (.2 * k, .22 * k), (.2 * k, .08 * k)], .025 * k), Point(-.37 * k, -.1 * k).buffer(.065 * k), Point(-.02 * k, -.1 * k).buffer(.065 * k),
                        affinity.rotate(P([(.12, 0), (.12, .1), (.22, .11), (.28, .18), (.4, .18), (.46, .1), (.52, .08), (.52, 0)]), -14, origin=(.5 * k, 0)),
                        Point(.42 * k, -.06 * k).buffer(.055 * k), Point(.2 * k, 0).buffer(.055 * k)])


def broom(k):
    return affinity.rotate(unary_union([box(-.02 * k, 0, .02 * k, .55 * k), Polygon([(-.09 * k, .02 * k), (.09 * k, .02 * k), (.17 * k, -.3 * k), (-.17 * k, -.3 * k)])]), 35, origin=(0, 0))


def bus(k):
    win = [at(rr(.13 * k, .12 * k, .015 * k), x * k, .07 * k) for x in (-.4, -.24, -.08, .08, .24)] + [at(rr(.1 * k, .2 * k, .015 * k), .41 * k, .03 * k)]
    wh = [Point(x * k, -.2 * k) for x in (-.28, .26)]
    return unary_union([rr(k, .4 * k, .04 * k).difference(unary_union(win + [w.buffer(.08 * k) for w in wh]))] + [w.buffer(.06 * k) for w in wh])


def reg(w, h, r=0.038):
    """white regulatory plate with black border"""
    o = rr(w, h, r)
    return o, [(o, WHITE), (ring(o.buffer(-.012), .014), BLACK)]


def park(w, h, col, lines, r=0.03):
    o = rr(w, h, r)
    L = [(o, WHITE), (ring(o.buffer(-.007), .006), col)]
    k = (h - .056 - .012 * (len(lines) - 1)) / sum(t for _, t in lines)  # fit the rows between the borders
    y = h / 2 - .028
    for it, th in lines:
        th *= min(k, 1.15)
        it = it if isinstance(it, str) else affinity.scale(it, min(k, 1.0), min(k, 1.0), origin=(0, 0))
        L.append(T(it, th, 0, y - th / 2, w - .05, col) if isinstance(it, str) else (at(it, 0, y - th / 2), col))
        y -= th + .012
    return o, L


def speed(n):
    o, L = reg(.61, .76)
    return o, L + [T("SPEED", .1, 0, .255, .5), T("LIMIT", .1, 0, .115, .5), T(str(n), .28, 0, -.145, .46, stroke=.15)]


def warn(side, col=YEL, r=0.045):
    o = diamond(side, r)
    return o, [(o, col), (ring(o.buffer(-.014), .016), BLACK)]


def one_way(right):
    o = rr(.91, .30, .035)
    return o, [(o, BLACK), (ring(o.buffer(-.01), .009), WHITE), (arrow(.86, .15, .17, 0 if right else 180), WHITE), T("ONE WAY", .085, -.05 if right else .05, 0, .56, BLACK)]


def no_turn(kind):
    o, L = reg(.61, .61)
    if kind == "LU":
        sym = unary_union([at(turn_arrow(1.0, True), -.05, .02), at(turn_arrow(.8, u=True), .06, -.03)])
    else:
        sym = turn_arrow(1.25, kind != "R", kind == "U")
    return o, L + [(sym, BLACK), (no_circle(.5, .052), RED)]


def no_turn_red(left):
    o, L = reg(.61, .76)
    return o, L + [(at(turn_arrow(1.1, left), 0, .1), BLACK), (at(no_circle(.44, .045), 0, .1), RED), T("ON RED", .115, 0, -.255, .5)]


def signs():
    S = {}
    o = octagon(.76)
    S[0] = (o, [(o, WHITE), (o.buffer(-.018), RED), T("STOP", .255, 0, 0, .62, WHITE, .16, .15)])
    o = rr(.46, .15, .02)
    S[1] = (o, [(o, RED), (ring(o.buffer(-.006), .008), WHITE), T("ALL WAY", .075, 0, 0, .4, WHITE)])
    o = Polygon([(-.38, .33), (0, -.33), (.38, .33)]).buffer(-.03).buffer(.03, 12)
    S[2] = (o, [(o, WHITE), (o.buffer(-.012), RED), (o.buffer(-.115), WHITE), T("YIELD", .07, 0, .13, .3, RED)])
    S[3], S[4] = one_way(True), one_way(False)
    o = rr(.76, .76, .045)
    S[5] = (o, [(o, WHITE), (Point(0, 0).buffer(.355, 64), RED), (box(-.27, -.055, .27, .055), WHITE), T("DO NOT", .1, 0, .17, .42, WHITE), T("ENTER", .1, 0, -.17, .4, WHITE)])
    S[6], S[7], S[8], S[9] = no_turn("L"), no_turn("R"), no_turn("LU"), no_turn("U")
    S[10], S[11] = no_turn_red(False), no_turn_red(True)
    for i, n in enumerate((15, 20, 25, 30, 35)):
        S[12 + i] = speed(n)
    dbl = unary_union([arrow(.2, .02, .05), arrow(.2, .02, .05, 180)])
    S[17] = park(.30, .46, RED, [("NO", .1), ("PARKING", .062), ("ANY", .075), ("TIME", .075), (dbl, .045)])
    S[18] = park(.30, .46, RED, [("TOW-AWAY", .042), (tow(.22), .085), ("NO", .058), ("STOPPING", .042), ("4PM TO 6PM", .034), ("MON THRU FRI", .028), (dbl, .04)])
    S[19] = park(.30, .46, RED, [("NO PARKING", .042), ("8AM TO 10AM", .04), ("TUESDAY", .052), (at(broom(.15), 0, -.02), .13), ("STREET", .034), ("CLEANING", .034)])
    S[20] = park(.30, .46, GREEN, [("2", .1), ("HOUR PARKING", .036), ("8AM TO 6PM", .038), ("MON THRU FRI", .032), ("EXCEPT VEHICLES", .024), ("WITH AREA S", .024), ("PERMITS", .024), (dbl, .035)])
    o = rr(.30, .46, .03)
    S[21] = (o, [(o, WHITE), (at(rr(.2, .2, .015), 0, .1), BLUE), (at(wheelchair(.16), 0, .1), WHITE), T("PARKING", .045, 0, -.06, .25, BLUE), T("ONLY", .045, 0, -.125, .25, BLUE), T("MINIMUM FINE 250", .018, 0, -.18, .25, BLUE)])
    S[22] = park(.36, .53, BLACK, [("PASSENGER", .05), ("LOADING", .058), ("ONLY", .058), ("5 MINUTE", .045), ("LIMIT", .045), ("AT ALL TIMES", .03), (dbl, .06)])
    S[23] = park(.30, .46, GREEN, [("PARK", .08), ("AT", .05), ("90", .12), ("DEGREES", .055), (dbl, .045)])
    o, L = warn(.76, FYG)
    S[24] = (o, L + [(person(.56), BLACK)])
    o = Polygon([(-.38, -.38), (.38, -.38), (.38, .03), (0, .38), (-.38, .03)]).buffer(-.03).buffer(.03, 8)
    S[25] = (o, [(o, FYG), (ring(o.buffer(-.012), .014), BLACK), (at(person(.42), -.12, -.1), BLACK), (at(person(.34), .13, -.14), BLACK)])
    o, L = warn(.76)
    oc = octagon(.27, .01)
    S[26] = (o, L + [(at(oc, 0, .19), RED), (at(ring(oc, .012), 0, .19), WHITE), (at(arrow(.36, .07, .16, 90), 0, -.17), BLACK)])
    o, L = reg(.61, .76)
    kr = unary_union([line([(-.13, -.28), (-.13, -.1), (.1, .12), (.1, .2)], .06), at(arrow(.14, 0, .14, 90, False), .1, .22), at(rr(.12, .22, .05), -.17, .16)])
    S[27] = (o, L + [(at(kr, .02, 0), BLACK)])
    for i, sd in ((28, "RIGHT"), (29, "LEFT")):
        o, L = reg(.76, .76)
        S[i] = (o, L + [T(sd + " LANE", .125, 0, .22, .64), T("MUST", .125, 0, .02, .5), T("TURN " + sd, .125, 0, -.19, .64)])
    o, L = reg(.76, .91)
    S[30] = (o, L + [T("BUS", .16, 0, .3, .6), T("TAXI", .16, 0, .09, .6), T("ONLY", .16, 0, -.12, .6), (at(box(-.33, -.06, .33, .06), 0, -.33), RED), T("NO CARS", .07, 0, -.33, .5, WHITE)])
    o = rr(.61, .46, .038)
    S[31] = (o, [(o, GREEN), (ring(o.buffer(-.008), .009), WHITE), (at(bike(.3), 0, .07), WHITE), T("BIKE ROUTE", .07, 0, -.13, .5, WHITE)])
    for i, a, b in ((32, "DEAD", "END"), (33, "SPEED", "HUMP")):
        o, L = warn(.76)
        S[i] = (o, L + [T(a, .15, 0, .1, .62), T(b, .15, 0, -.12, .62)])
    o = rr(.46, .61, .05)
    mb = "#1c4f8f"
    S[34] = (o, [(o, mb), (at(bus(.3), 0, .2), WHITE), T("MUNI", .085, 0, .05, .36, WHITE), (box(-.23, -.305, .23, -.02).intersection(o), WHITE), T("6 7 21", .075, 0, -.09, .36, mb), T("33 49", .075, 0, -.2, .36, mb)])
    o, L = reg(.76, .76)
    tri = Polygon([(-.17, .09), (0, -.17), (.17, .09)])
    S[35] = (o, L + [T("TURNING", .09, 0, .285, .6), T("VEHICLES", .09, 0, .165, .6), (at(tri, -.18, -.02), RED), (at(tri.buffer(-.028), -.18, -.02), WHITE), T("TO", .11, .17, -.03, .2), (at(person(.22), 0, -.225), BLACK)])
    o = rr(.61, 1.14, .038)
    top = box(-.305, .28, .305, .57).intersection(o)
    S[36] = (o, [(o, WHITE), (top, FYG), (ring(o.buffer(-.012), .012), BLACK), (box(-.29, .274, .29, .286), BLACK), T("SCHOOL", .13, 0, .42, .5), T("SPEED", .085, 0, .19, .4), T("LIMIT", .085, 0, .07, .4), T("15", .23, 0, -.14, .4, stroke=.15), T("WHEN CHILDREN", .048, 0, -.35, .5), T("ARE PRESENT", .048, 0, -.44, .5)])
    o = rr(.61, .61, .04)
    gull = unary_union([Polygon([(-.05, .0), (-.12, .15), (-.24, .19), (-.1, .19), (.0, .06), (.12, .2), (.25, .17), (.12, .13), (.06, -.02), (.0, -.13), (-.08, -.17), (-.05, -.08)]), Point(.035, .06).buffer(.045)])
    S[37] = (o, [(o, "#1a4f9c"), (ring(o.buffer(-.01), .01), WHITE), (at(gull, 0, .07), WHITE), T("49", .07, -.17, -.13, .2, WHITE), T("MILE", .05, .02, -.13, .2, WHITE), T("SCENIC DRIVE", .055, 0, -.23, .5, WHITE)])
    o, L = reg(.61, .30)
    S[38] = (o, L + [T("EXCEPT", .085, 0, .06, .5), T("BICYCLES", .085, 0, -.06, .5)])
    o = rr(.61, .30, .038)
    S[39] = (o, [(o, FYG), (ring(o.buffer(-.01), .012), BLACK), (arrow(.36, .055, .13, 214), BLACK)])
    o = rr(.46, .46, .038)
    S[40] = (o, [(o, "#1a4f9c"), (ring(o.buffer(-.01), .01), WHITE), T("P", .32, .01, 0, .3, WHITE, .2)])
    o, L = reg(.61, .61)
    S[41] = (o, L + [T("NO TRUCKS", .1, 0, .16, .5), T("OVER", .1, 0, 0, .3), T("3 TONS", .1, 0, -.16, .45)])
    o, L = reg(.46, .61)
    S[42] = (o, L + [T("NO", .075, 0, .22, .3), T("DUMPING", .06, 0, .125, .38), T("LITTERING", .05, 0, .04, .38), T("VIOLATORS WILL", .03, 0, -.05, .38), T("BE PROSECUTED", .03, 0, -.1, .38), T("SF POLICE CODE", .024, 0, -.17, .34), T("SECTION 33-35", .024, 0, -.215, .34)])
    o, L = warn(.76)
    S[43] = (o, L + [(line([(-.05, -.24), (-.05, -.06), (.07, .06), (.07, .12)], .06), BLACK), (at(arrow(.14, 0, .15, 90, False), .07, .17), BLACK)])
    return S


SIZE = 2048


def fbm(n, seed, base=6, octs=5, sx=1.0, sy=1.0):
    r = np.random.default_rng(seed)
    out = np.zeros((n, n))
    for o in range(octs):
        g = ndimage.gaussian_filter(r.standard_normal((n, n)), (n / (base * 2 ** o) * sy / 2, n / (base * 2 ** o) * sx / 2), mode="wrap")
        out += g / g.std() * .55 ** o
    return out / out.std()


def bolts(k, o):
    h = o.bounds[3] - o.bounds[1]
    if h < .2:
        return (0.0,)
    if k == 2:
        return (.4 * h, -.18 * h)
    f = .4 if h > .5 else .42
    return (f * h, -f * h)


def atlas(S):
    """pack the outlines (each as a rectangle) by shelves, draw them twice as large and shrink"""
    wid = {k: v[0].bounds[2] * 2 for k, v in S.items()}
    dens = {k: 1.55 if w < .4 else 1.15 if w < .5 else 1.0 for k, w in wid.items()}

    def pack(ppm):
        x = y = sh = 0
        pos = {}
        for k in sorted(S, key=lambda k: -(S[k][0].bounds[3] - S[k][0].bounds[1]) * dens[k]):
            b = S[k][0].bounds
            w, h = math.ceil((b[2] - b[0]) * ppm * dens[k]) + 8, math.ceil((b[3] - b[1]) * ppm * dens[k]) + 8
            if x + w > SIZE:
                x, y, sh = 0, y + sh, 0
            pos[k] = (x + 4, y + 4, ppm * dens[k])
            x += w
            sh = max(sh, h)
        return pos, y + sh
    ppm = 700
    back = 150  # rows kept for the plain aluminium back
    while pack(ppm)[1] > SIZE - back:
        ppm -= 4
    pos, used = pack(ppm)
    log("signs: px per metre", ppm, "rows", used)
    im = Image.new("RGB", (SIZE * 2, SIZE * 2), ALU)
    d = ImageDraw.Draw(im)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    uvs = {}
    for k, (o, layers) in S.items():
        x0, y0, p = pos[k]
        b = o.bounds

        def pt(q):
            return ((x0 + (q[0] - b[0]) * p) * 2, (y0 + (b[3] - q[1]) * p) * 2)
        # bleed the ground colour outside the outline so that mip-maps keep clean edges
        d.polygon([pt(q) for q in o.buffer(6 / p).exterior.coords], fill=layers[0][1])
        for g, c in layers:
            for pg in (g.geoms if hasattr(g, "geoms") else [g]):
                if pg.is_empty or pg.geom_type != "Polygon":
                    continue
                if not pg.interiors:
                    d.polygon([pt(q) for q in pg.exterior.coords], fill=c)
                else:
                    for t in shapely.constrained_delaunay_triangles(pg).geoms:
                        d.polygon([pt(q) for q in t.exterior.coords], fill=c, outline=c)
        x1, y1 = x0 + (b[2] - b[0]) * p, y0 + (b[3] - b[1]) * p
        mask[int(y0) - 3:int(y1) + 4, int(x0) - 3:int(x1) + 4] = 1
        uvs[k] = lambda q, x0=x0, y0=y0, p=p, b=b: ((x0 + (q[0] - b[0]) * p) / SIZE, 1 - (y0 + (b[3] - q[1]) * p) / SIZE)
    a = np.asarray(im.resize((SIZE, SIZE), Image.BOX), np.float64) / 255
    # wear: fading and grime, vertical streaks
    grime = np.clip(fbm(SIZE, 1, 10) * .5 + fbm(SIZE, 2, 40) * .3, -1, 2)
    streak = np.clip(fbm(SIZE, 3, 60, 4, 1, 14), 0, 3)
    k = np.clip(.035 + .035 * grime + .03 * streak, 0, .3)[..., None]
    a = (a * (1 - k) + np.array([.42, .38, .33]) * k) * .97 + .012
    Y, X = np.mgrid[0:SIZE, 0:SIZE]
    for kk, (o, _) in S.items():
        x0, y0, p = pos[kk]
        b = o.bounds
        for cy in bolts(kk, o):
            cx, cyy, r = x0 - b[0] * p, y0 + (b[3] - cy) * p, .0065 * p
            s = (slice(int(cyy - r - 3), int(cyy + r + 26)), slice(int(cx - r - 3), int(cx + r + 4)))
            f = np.clip(r - np.hypot(X[s] - cx, Y[s] - cyy) + .5, 0, 1)[..., None]
            shade = .45 + .25 * np.clip(-(Y[s] - cyy) / r, -1, 1)[..., None]
            rust = (np.exp(-np.abs(X[s] - cx) / (r * .7)) * np.clip(1 - (Y[s] - cyy) / 24, 0, 1) * (Y[s] > cyy) * .22)[..., None]
            a[s] = a[s] * (1 - rust) + np.array([.35, .2, .1]) * rust
            a[s] = a[s] * (1 - f) + shade * np.array([1, 1, 1.02]) * f
    # aluminium back: brushed, blotchy
    al = np.clip(.53 + .045 * fbm(SIZE, 5, 14) + .025 * fbm(SIZE, 6, 80, 3, 8, 1), .2, .8)[..., None] * np.array([.985, 1.0, 1.02])          # weathered: grey, not white in the sun
    a = np.where(mask[..., None] > 0, a, al)
    rough = np.where(mask > 0, np.clip(.36 + .05 * grime + .06 * streak, .2, .8), np.clip(.60 + .06 * fbm(SIZE, 7, 20), .3, .9))
    metal = np.where(mask > 0, 0.0, .35)
    d_ = WORK / "tex"
    d_.mkdir(exist_ok=True)
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(d_ / "signs_albedo.png")
    Image.fromarray((np.stack([np.ones_like(rough), rough, metal], -1) * 255 + .5).astype(np.uint8)).resize((1024, 1024), Image.BOX).save(d_ / "signs_orm.png")
    rects = {k: [round(v, 5) for v in (*uvs[k](S[k][0].bounds[:2]), *uvs[k](S[k][0].bounds[2:]))] for k in S}
    return uvs, used, rects


def plate(k, outline, uvf, mat, used, lod, t=0.003):
    b = Builder(f"sign.v{k}.l{lod}")
    o = outline.simplify(.0006 if lod == 0 else .012)
    pts = list(shapely.geometry.polygon.orient(o, 1).exterior.coords)[:-1]
    # Blender front is -Y; the reader's right is +X
    f = [(x, -t / 2, y) for x, y in pts]
    r = [(x, t / 2, y) for x, y in pts]
    top, band = 1 - (used + 8) / SIZE, (SIZE - used - 16) / SIZE  # aluminium band of the atlas
    bb = o.bounds
    sc = min(band / (bb[3] - bb[1]), .45)
    bu = lambda x, y: (.02 + (x - bb[0]) * sc, top - band + (y - bb[1]) * sc)
    n = len(pts)
    b.raw(f, [list(range(n))], [[uvf(p) for p in pts]], mat)
    b.raw(r, [list(range(n))[::-1]], [[bu(*p) for p in pts][::-1]], mat)
    b.raw(f + r, [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)],
          [[bu(*pts[i]), bu(pts[i][0], pts[i][1] + .003), bu(*pts[(i + 1) % n]), bu(*pts[(i + 1) % n])] for i in range(n)], mat)
    if lod == 0:  # strap and bolt on the back
        u = bu(0, 0)

        def bx(c, s):
            P = [(c[0] + i * s[0] / 2, c[1] + j * s[1] / 2, c[2] + m * s[2] / 2) for i, j, m in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
            F = [[1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]]
            b.raw(P, F, [[(u[0] + p, u[1] + q) for p, q in ((0, 0), (.02, 0), (.02, .01), (0, .01))]] * 5, mat)
        for z in bolts(k, outline):
            bx((0, t / 2 + .006, z), (.09, .012, .028))
            bx((0, t / 2 + .016, z), (.016, .012, .016))
    return b.finish(sharp=30, merge=0)


def main():
    reset()
    S = signs()
    uvs, used, rects = atlas(S)
    tex = WORK / "tex"
    mat = slot("signs", image=tex / "signs_albedo.png", orm=tex / "signs_orm.png")
    objs, ent, near = [], {}, []
    for k, (o, _) in S.items():
        L = [plate(k, o, uvs[k], mat, used, i) for i in (0, 1)]
        objs += L
        near.append(L[0])
        ent[f"sign.v{k}"] = entry("signs.glb", L, uv=rects[k])
    # street-name blades: face material `blade_face`, uv 0..1 on both sides, u to the reader's right, v up
    bl = slot("blade_face", "#eeefec", rough=.38)
    al = slot("blade_edge", "#9a9c9e", rough=.45, metal=.9)
    for v, h in enumerate((.20, .30)):
        L = []
        for lod in (0, 1):
            b = Builder(f"street_blade.v{v}.l{lod}")
            t, x, z = .0015, .5, h / 2
            q = [(0, 0), (1, 0), (1, 1), (0, 1)]
            b.quad((-x, -t, -z), (x, -t, -z), (x, -t, z), (-x, -t, z), bl, q)
            b.quad((x, t, -z), (-x, t, -z), (-x, t, z), (x, t, z), bl, q)
            if lod == 0:
                b.box((0, 0, 0), (1, 2 * t, h), al, faces="xXzZ")
            L.append(b.finish(merge=0))
        objs += L
        near.append(L[0])
        ent[f"street_blade.v{v}"] = entry("signs.glb", L, note="1 m long; scale local x to the wanted length")
    export(objs, OUT_PROPS / "signs.glb", quality=92)
    manifest(OUT_PROPS, "signs", ent)
    # outlines of the lettering, for the engine's street names: {char: {w, polys: [[ring, hole...], ...]}}, cap height 1, y up
    gl = {"spacing": .17, "glyphs": {}}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 &-./':":
        g, w = G.text_shapes(ch, 1.0)
        ps = [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if not p.is_empty and p.geom_type == "Polygon"]
        gl["glyphs"][ch] = {"w": round(w, 3), "polys": [[[round(c, 3) for q in r.coords[:-1] for c in q] for r in (p.exterior, *p.interiors)] for p in ps]}
    (OUT_PROPS / "glyphs.json").write_text(json.dumps(gl, separators=(",", ":")))
    if flag("sheet"):
        pick = ("sign.v0.l0", "sign.v3.l0", "sign.v19.l0", "sign.v24.l0")
        sheet([o for o in near if o.name in pick], SHEETS / "signs.png", views=((8, 3), (55, 8), (180, 5)), size=(460, 460), lift=1.5)


if __name__ == "__main__":
    main()

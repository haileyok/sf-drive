"""Twigs for the scrub of the hills, made the way TREES makes its leaf sheets (blender/props/trees_leaves.py): every leaf is modelled, put on a modelled twig, and the twig is
photographed from the front into a picture with a clean outline and the shade between its leaves. labels_twigs.py puts the pictures on the sheets of the items.

  CUDA_VISIBLE_DEVICES= blender -b --python blender/items/twigs.py -- [name ...]      -> WORK/items/twigs/<name>_<n>.png and <name>.json (metres)
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "props"))
import bpy  # noqa: E402
import kit  # noqa: E402
import numpy as np  # noqa: E402
import trees_leaves as tl  # noqa: E402
from trees_leaves import alternate, at, side_of, unit  # noqa: E402

DIR = tl.DIR = Path.home() / "scratch-ref/sf-drive/work/items/twigs"


def ball(tw, c, r, mat, var):
    n, m = 8, 5
    V = [(math.cos(a) * math.sin(b), math.sin(a) * math.sin(b), math.cos(b)) for b in np.linspace(.05, math.pi - .05, m) for a in np.arange(n) / n * math.tau]
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)]
    tw.add(np.array(V) * r + np.asarray(c), F, np.full((len(V), 2), .5), var, mat)


def shoots(tw, w, h, sp, rng, ends):
    """a leader and `shoots` side shoots; the leaves need `ends` metres beyond them"""
    P, T = tw.shoot((0, 0, 0), (rng.uniform(-.08, .08), 1, 0), h - ends, .25, 12, sp.get("r", .004), .0014, wig=.12)
    out, s = [(P, T, .08)], rng.choice([-1, 1])
    n = sp.get("shoots", 5)
    for i in range(n):
        p, d = at(P, T, min(.92, max(.03, .05 + .8 * (i + rng.uniform(-.25, .25)) / max(1, n - 1))))
        s = -s
        a = math.radians(rng.uniform(*sp.get("sang", (30, 55))))
        ln = max(.03, (w / 2 - ends * .8) / max(.4, math.sin(a)) * rng.uniform(.6, 1.05))
        out.append((*tw.shoot(p, d * math.cos(a) + side_of(d, s) * math.sin(a) + [0, 0, rng.uniform(-.25, .3)], ln, .3, 7, .0026, .0011, grav=sp.get("grav", .3)), .1))
    return out


def compound(tw, w, h, sp, rng, kind):
    """leaves of 3, 5 or 7 leaflets on stalks: poison oak, blackberry, lupine"""
    ll, m, span = sp["len"], sp["m"], math.radians(sp["span"])
    for Q, S, t0 in shoots(tw, w, h, sp, rng, ll * 1.6):
        n = max(2, int(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / sp["gap"]))
        s = rng.choice([-1, 1])
        for i in range(n + 1):
            p, d = at(Q, S, min(1, t0 + (1 - t0) * (i + rng.uniform(-.2, .2)) / n) if i else t0)
            s = -s
            a = math.radians(rng.uniform(35, 80)) * (.2 if i == n else 1)
            dd = unit(d * math.cos(a) + side_of(d, s) * math.sin(a) + [0, 0, rng.normal(.1, .35)])
            nn = unit(np.array([rng.normal(0, .4), rng.normal(.1, .4), 1.0]))
            nn = unit(nn - dd * (nn @ dd))
            x, q, k = np.cross(dd, nn), p + dd * ll * sp["stalk"] * rng.uniform(.6, 1.2), rng.uniform(.65, 1.12)
            tw.stem([p, (p + q) / 2 + nn * .004, q], [.0012, .0011, .0010], sp.get("petcol", .6))
            v = (rng.normal(), rng.uniform(), 0)
            mat = 2 if kind and rng.random() < kind else 1
            for j in range(m):
                e = (j / (m - 1) * 2 - 1) * span
                tw.leaf(q, dd * math.cos(e) + x * math.sin(e) + nn * sp.get("cup", .0), nn + x * math.sin(e) * .3, ll * k * (1 - sp.get("less", .2) * abs(e) / span) * rng.uniform(.9, 1.08), v, mat=mat)


def berries(tw, w, h, sp, rng, kind):
    """alternate leaves; kind = chance of a bunch of berries at the end of a shoot"""
    alternate(tw, w, h, sp, rng, 0)
    if kind:
        for i in range(int(9 * kind)):
            c = np.array([rng.uniform(-.36, .36) * w, h * rng.uniform(.35, .86), .03])
            for j in range(16):
                ball(tw, c + rng.normal(0, 1, 3) * [.017, .013, .012], rng.uniform(.0032, .0044), 2, (rng.normal(), rng.uniform(), 0))


def blossom(tw, w, h, sp, rng, kind):
    """alternate leaves and, near the ends, cones of tiny flowers: California lilac"""
    alternate(tw, w, h, sp, rng, 0)
    for i in range(int(8 * kind)):
        c, e = np.array([rng.uniform(-.38, .38) * w, h * rng.uniform(.50, .90), .025]), unit([rng.normal(0, .35), 1, .2])
        L = rng.uniform(.035, .055)
        for j in range(70):
            t = rng.random()
            tw.leaf(c + e * L * t + rng.normal(0, 1, 3) * .0095 * (1.15 - .8 * t), rng.normal(0, 1, 3) + [0, .3, .4], rng.normal(0, .6, 3) + [0, 0, 1], .0085, None, sp["extra"][0], 2)


def broom(tw, w, h, sp, rng, kind):
    """upright green rods with leaves of three small leaflets, kind = how much is in yellow bloom"""
    for Q, S, t0 in shoots(tw, w, h, sp, rng, .02):
        n = max(3, int(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / sp["gap"]))
        for i in range(n + 1):
            t = min(1, t0 + (1 - t0) * i / n)
            p, d = at(Q, S, t)
            az = i * 2.4 + rng.normal(0, .3)
            o = np.array([math.cos(az), 0, math.sin(az)])
            if kind and t > .30 and rng.random() < kind:
                for j in range(4):
                    e = unit(o + rng.normal(0, .6, 3) + [0, .5, .4])
                    tw.leaf(p + rng.normal(0, .003, 3), e, rng.normal(0, .5, 3) + [0, 0, 1], .0125, None, sp["extra"][0], 2)
            for j in (-.7, 0, .7):
                tw.leaf(p, o * .8 + d * .8 + np.cross(d, o) * j, rng.normal(0, .4, 3) + [0, .2, 1], sp["len"] * rng.uniform(.7, 1.15), None)


def tufts(tw, w, h, sp, rng, kind):
    """a leader and side shoots of any length, all of them full of short branchlets on every side, with the small leaves crowded at their ends: a dense old bush, no fern"""
    ends = sp["len"] * 2.2
    for Q, S, t0 in shoots(tw, w, h, sp, rng, ends):
        ln = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = max(2, int(ln / sp["every"]))
        for i in range(n + 1):
            t = min(1, .10 + .90 * (i + rng.uniform(-.4, .4)) / n) if i < n else 1
            p, d = at(Q, S, max(.04, t))
            a, b = rng.uniform(0, math.tau), math.radians(rng.uniform(24, 62)) * (i < n)
            o = np.array([math.cos(a), 0, math.sin(a)])
            o = unit(o - d * (o @ d))
            e = unit(d * math.cos(b) + o * math.sin(b) + [0, .22, .06])
            l = sp["twiglet"] * rng.uniform(.45, 1.25) * (1.0 - .35 * t)
            R, U = tw.shoot(p, e, l, .35, 5, .0014, .0007, col=.5, wig=.3)
            m = max(4, int(l / sp["gap"]))
            for j in range(m + 1):
                q, g = at(R, U, .12 + .88 * (j / m) ** .8)
                c = j * 2.39996 + a
                x = np.cross(g, [0, 0, 1.0]) + 1e-6
                x = unit(x)
                f = x * math.cos(c) + np.cross(g, x) * math.sin(c)
                k = math.radians(rng.uniform(28, 62)) * (.35 if j == m else 1)
                dd = unit(g * math.cos(k) + f * math.sin(k))
                nn = unit(np.array([0, .35, .75]) + rng.normal(0, .35, 3) - f * .3)
                tw.leaf(q, dd, nn, sp["len"] * rng.uniform(.55, 1.15) * (1.0 if j else .8), None)


def spike(tw, w, h, sp, rng, kind):
    """a candle of small flowers in whorls, the youngest on top: lupine, pride of Madeira; kind = share of the second colour, below zero: withered"""
    P, T = tw.shoot((0, 0, 0), (0, 1, 0), h * .97, .1, 10, .0026, .0010, col=.6, wig=.05)
    n, m, t0 = sp.get("whorls", 26), sp.get("per", 7), sp.get("from", .22)
    for i in range(n):
        t = t0 + (.99 - t0) * i / (n - 1)
        p, d = at(P, T, t)
        r = w * .36 * (1.1 - t) ** .5
        for j in range(m):
            a = j * math.tau / m + i * .5
            o = np.array([math.cos(a), .35, math.sin(a)])
            two = rng.random() < (kind if kind > 0 else 0 if kind < 0 else .2)
            of, mat = sp["extra"][1] if kind < 0 else sp["extra"][0] if two else None, 3 if kind < 0 else 2 if two else 1
            if "petal" not in sp:
                tw.leaf(p + o * r * .25, o, [0, 1, .3], r * rng.uniform(.8, 1.1), None, of, mat)
                continue
            a += rng.normal(0, .18)                                                            # bells of three petals one sees, and their pink stamens
            o = np.array([math.cos(a), rng.uniform(.1, .6), math.sin(a)])
            c = p + o * r * rng.uniform(.45, .95) + d * rng.normal(0, .004)
            tw.stem([p, c], [.0008, .0006], .8)
            v = (rng.normal(), rng.uniform(), 0)
            for e in (-.9, 0, .9):
                tw.leaf(c, o + np.cross(d, o) * e * .8 + rng.normal(0, .1, 3), d + o * .2, sp["petal"] * rng.uniform(.75, 1.15), v, of, mat)
            if kind >= 0:
                tw.stem([c, c + unit(o + [0, .25, 0]) * sp["petal"] * 1.35], [.0004, .0003], 1.0)


def dead(tw, w, h, sp, rng, kind):
    """bare twigs that fork and fork again; kind = curled leaves that still hang on"""
    def rec(p, d, ln, r, lvl):
        Q, S = tw.shoot(p, d, ln, .5, 6, r, r * .5, grav=.12, col=0, wig=.22)
        if lvl == 3:
            return
        s = rng.choice([-1, 1])
        for i in range((7, 5, 3)[lvl]):
            q, e = at(Q, S, min(1, .10 + .88 * (i + rng.uniform(0, .8)) / (7, 5, 3)[lvl]))
            s = -s
            a = math.radians(rng.uniform(22, 62))
            rec(q, e * math.cos(a) + side_of(e, s) * math.sin(a) + [0, 0, rng.normal(0, .4)], ln * (.46, .5, .5)[lvl] * rng.uniform(.6, 1.1), r * .55, lvl + 1)
            if kind and rng.random() < kind:
                tw.leaf(q, e + rng.normal(0, .8, 3), rng.normal(0, 1, 3), sp["len"] * rng.uniform(.6, 1.1))
    rec(np.zeros(3), np.array([rng.uniform(-.1, .1), 1, 0]), h * .9, .0052, 0)


def threads(tw, w, h, sp, rng, kind):
    """needles on thin stems"""
    shoot = tw.shoot
    tw.shoot = lambda p, d, ln, bend=.15, seg=8, r0=.004, r1=.0015, **k: shoot(p, d, ln, bend, seg, r0 * .30, r1 * .16, **k)
    tl.needles(tw, w, h, sp, rng, kind)


tl.LAYOUT |= dict(tufts=tufts, blossom=blossom, threads=threads, compound=compound, berries=berries, broom=broom, spike=spike, dead=dead)
OAK = dict(w=.62, a=.55, b=.75, fold=16, curl=.25, wave=.10, nwave=2, nveins=6, seck=.30, petiole=.05)
SPEC = {
    # coyote brush: leaves of 1 to 3 cm with a tooth or two, dull olive
    "coyote": dict(layout="tufts", w=.27, h=.30, seed=21, len=.0185, gap=.0034, every=.0115, twiglet=.050, shoots=14, sang=(12, 44), backs=.12, spread=(.014, .14, .20), shade=.62, shade_dist=.035, r=.0032, grid=(3, 1), px=(290, 372),
                   leaf=dict(w=.42, a=.9, b=.45, fold=18, curl=.2, wave=.12, nwave=2, front="#6c7650", back="#848c6c", vein="#8b9268", midk=.4, petiole=.02, petr=.0006, nveins=4), green="#7d7a4c", stem="#7a6a50"),
    "toyon": dict(layout="berries", w=.34, h=.42, seed=22, len=.072, gap=.021, shoots=6, sang=(30, 55), lang=(35, 65), zjit=.45, backs=.10, spread=(.012, .12, .20), shade=.62, shade_dist=.07, r=.0042, grid=(3, 1), px=(290, 358), kinds=[0, 0, 1],
                  leaf=dict(w=.36, a=.62, b=.62, fold=22, curl=.25, wave=.08, nwave=7, front="#4c5b36", back="#84906a", vein="#7d8a58", midk=.6, petiole=.10, petr=.0010, nveins=11),
                  extra=[dict(w=.9, front="#a83a22", back="#a83a22", vein="#a83a22", midk=0, seck=0, mottle=.12)], stem="#6a5648", green="#7a6a48"),
    "coffeeberry": dict(layout="berries", w=.30, h=.40, seed=23, len=.052, gap=.017, shoots=7, sang=(30, 55), lang=(35, 70), zjit=.45, backs=.14, spread=(.012, .12, .20), shade=.6, shade_dist=.06, r=.0036, grid=(2, 1), px=(256, 342), kinds=[0, .8],
                        leaf=dict(w=.40, a=.6, b=.62, fold=16, curl=.3, front="#5c6a40", back="#8c9870", vein="#8a9660", midk=.6, petiole=.12, petr=.0009, petcol=.0, nveins=9),
                        extra=[dict(w=.9, front="#4a2420", back="#4a2420", vein="#4a2420", midk=0, seck=0, mottle=.3)], stem="#74443a", green="#74443a"),
    "broom": dict(layout="broom", w=.19, h=.46, seed=24, len=.0135, gap=.0085, shoots=8, sang=(9, 20), grav=.5, spread=(.012, .12, .18), shade=.55, shade_dist=.03, r=.0030, grid=(3, 1), px=(196, 460), kinds=[0, .30, .62],
                  leaf=dict(w=.46, a=.7, b=.6, fold=14, curl=.15, front="#66774a", back="#8a9870", vein="#8a9860", midk=.4, petiole=.05, petr=.0005, nveins=4),
                  extra=[dict(w=.85, a=.5, b=.4, fold=30, curl=.3, front="#d9ad22", back="#c99a1c", vein="#c08a18", midk=.2, seck=.1, petiole=.04, petr=.0005)], stem="#6a7446", green="#66743c"),
    # silver bush lupine
    "lupine": dict(layout="compound", w=.25, h=.29, seed=25, len=.030, m=7, span=118, less=.25, cup=.35, stalk=1.0, gap=.022, shoots=6, sang=(25, 55), spread=(.010, .10, .16), shade=.58, shade_dist=.04, r=.0032, grid=(2, 1), px=(256, 296),
                   leaf=dict(w=.24, a=.8, b=.55, fold=26, curl=.15, front="#8d9c86", back="#a4b09c", vein="#a9b5a0", midk=.4, petiole=.0, nveins=5), petcol=.6, stem="#8a8a70", green="#8d9a7a"),
    "lupine_spike": dict(layout="spike", w=.065, h=.24, seed=26, len=.02, spread=(.02, .12, .2), shade=.5, shade_dist=.02, grid=(2, 1), px=(76, 262),
                         leaf=dict(w=.75, a=.5, b=.45, fold=24, curl=.35, front="#6a5a9c", back="#7a6aac", vein="#5a4a8c", midk=.2, seck=.1, petiole=.0),
                         extra=[dict(w=.7, a=.5, b=.45, fold=24, curl=.3, front="#c8c0d4", back="#a8a0c4", vein="#b8b0cc", midk=.2, seck=.1, petiole=.0)], stem="#8a9a78", green="#8a9a78"),
    # pride of Madeira: cones of tiny blue and violet flowers as long as an arm
    "echium": dict(layout="spike", w=.105, h=.40, seed=31, len=.02, whorls=46, per=15, petal=.0125, spread=(.008, .10, .18), shade=.6, shade_dist=.03, grid=(3, 1), px=(104, 372), kinds=[.25, .75, -1], **{"from": .06},
                   leaf=dict(w=.62, a=.45, b=.45, fold=20, curl=.4, front="#5d69ae", back="#717cba", vein="#8a6aa8", midk=.3, seck=.1, petiole=.0),
                   extra=[dict(w=.62, a=.45, b=.45, fold=20, curl=.4, front="#7c62ac", back="#8f78bc", vein="#a06a98", midk=.3, seck=.1, petiole=.0),
                          dict(w=.50, a=.45, b=.45, fold=34, curl=.6, front="#86765a", back="#948468", vein="#75664c", midk=.3, seck=.1, petiole=.0)], stem="#8a9a78", green="#8a9a78"),
    "poisonoak": dict(layout="compound", w=.34, h=.35, seed=27, len=.056, m=3, span=78, less=.1, stalk=.9, gap=.046, shoots=5, sang=(35, 65), spread=(.008, .14, .20), shade=.55, shade_dist=.06, r=.0030, grid=(3, 1), px=(262, 270), kinds=[0, .30, .80],
                      leaf=dict(OAK, front="#5f6a38", back="#8a945c", vein="#93994f"), extra=[dict(OAK, front="#7c4430", back="#8f6448", vein="#9a7050")], stem="#7a5a40", green="#84553a"),
    "blackberry": dict(layout="compound", w=.36, h=.44, seed=28, len=.058, m=3, span=70, less=.15, stalk=.8, gap=.050, shoots=5, sang=(35, 65), spread=(.014, .12, .20), shade=.6, shade_dist=.06, r=.0036, grid=(2, 1), px=(278, 340), kinds=[0, .16],
                       leaf=dict(w=.62, a=.5, b=.72, fold=20, curl=.3, wave=.10, nwave=6, front="#53633a", back="#93a07e", vein="#7f8c54", midk=.5, seck=.34, petiole=.03, nveins=8),
                       extra=[dict(w=.62, a=.5, b=.72, fold=20, curl=.35, wave=.10, nwave=6, front="#8a5a34", back="#a08a60", vein="#a0804c", midk=.5, seck=.3, petiole=.03, nveins=8)], petcol=.0, stem="#7a4a42", green="#74543c"),
    # California sagebrush: threads
    "sage": dict(layout="threads", w=.21, h=.35, seed=29, len=.030, dens=760, nw=.00085, open=42, droop=0, shoots=8, sang=(18, 40), spread=(.010, .10, .18), shade=.6, shade_dist=.03, grid=(2, 1), px=(228, 380),
                 leaf=dict(w=.3, front="#929c84", back="#a4ad96", vein="#a4ad96", midk=.2, seck=0), stem="#7a7062", green="#8a8f78"),
    "deadtwig": dict(layout="dead", w=.34, h=.50, seed=30, len=.022, spread=(.010, .08, .22), shade=.5, shade_dist=.04, grid=(3, 1), px=(272, 400), kinds=[0, 0, .30],
                     leaf=dict(w=.45, fold=40, curl=.8, front="#8a7050", back="#9a8260", vein="#a08a68", midk=.3, petiole=.05, petr=.0006), stem="#857a6c", green="#857a6c"),
    # ---- front yards (recipes_flora.py)
    "laurel": dict(layout="alternate", w=.36, h=.44, seed=41, len=.105, gap=.030, shoots=5, sang=(30, 55), lang=(35, 65), zjit=.45, backs=.05, spread=(.010, .12, .20), shade=.6, shade_dist=.08, r=.0044, grid=(3, 1), px=(280, 342),
                   leaf=dict(w=.38, a=.6, b=.66, fold=20, curl=.3, wave=.05, nwave=5, front="#3a4f2c", back="#76875a", vein="#72844e", midk=.7, petiole=.09, petr=.0013, nveins=8), stem="#6a5a48", green="#6f7a48"),
    "lemon": dict(layout="alternate", w=.32, h=.38, seed=42, len=.080, gap=.023, shoots=5, sang=(30, 60), lang=(35, 70), zjit=.5, backs=.08, spread=(.014, .14, .20), shade=.6, shade_dist=.07, r=.0036, grid=(3, 1), px=(262, 311),
                   leaf=dict(w=.46, a=.62, b=.6, fold=26, curl=.35, wave=.07, nwave=4, front="#4a6630", back="#83965c", vein="#7f9452", midk=.6, petiole=.12, petr=.0011, nveins=8), stem="#66704a", green="#66783e"),
    "fuchsia": dict(layout="alternate", w=.24, h=.36, seed=43, len=.043, gap=.019, shoots=6, sang=(25, 50), lang=(45, 80), zjit=.5, backs=.10, droop=-.25, opposite=True, spread=(.012, .13, .20), shade=.58, shade_dist=.05, r=.0026, grid=(2, 1), px=(220, 330),
                    leaf=dict(w=.46, a=.5, b=.72, fold=14, curl=.35, wave=.05, nwave=6, front="#56703c", back="#8a9a6a", vein="#8a7a58", midk=.5, petiole=.16, petr=.0007, nveins=8), stem="#84463c", green="#94483e"),
    "velvet": dict(layout="alternate", w=.32, h=.42, seed=44, len=.088, gap=.036, shoots=5, sang=(30, 55), lang=(45, 75), zjit=.45, backs=.10, opposite=True, spread=(.012, .12, .18), shade=.58, shade_dist=.07, r=.0036, grid=(2, 1), px=(250, 328),
                   leaf=dict(w=.42, a=.55, b=.68, fold=16, curl=.3, front="#5a7348", back="#94a57c", vein="#93a572", midk=.6, seck=.45, petiole=.10, petr=.0012, nveins=5), stem="#7a5a48", green="#80684c"),
    "ceanothus": dict(layout="blossom", w=.28, h=.36, seed=45, len=.026, gap=.0085, shoots=9, sang=(28, 52), lang=(35, 70), zjit=.55, backs=.08, spread=(.012, .13, .20), shade=.62, shade_dist=.04, r=.0032, grid=(3, 1), px=(280, 360), kinds=[0, .6, 1],
                      leaf=dict(w=.52, a=.6, b=.55, fold=18, curl=.3, wave=.05, nwave=4, front="#35482b", back="#7c8c66", vein="#5d7044", midk=.5, petiole=.06, petr=.0006, nveins=6),
                      extra=[dict(w=.9, a=.5, b=.4, fold=20, curl=.3, front="#4f68b4", back="#5d77c0", vein="#6f86c8", midk=.2, seck=0, petiole=.0)], stem="#6a5a48", green="#66703f"),
    "salvia": dict(layout="alternate", w=.24, h=.38, seed=46, len=.082, gap=.030, shoots=6, sang=(20, 42), lang=(35, 65), zjit=.45, backs=.18, opposite=True, spread=(.012, .10, .18), shade=.58, shade_dist=.06, r=.0030, grid=(2, 1), px=(220, 348),
                   leaf=dict(w=.17, a=.7, b=.7, fold=30, curl=.35, front="#6f7f62", back="#a9b2a0", vein="#a3ae96", midk=.6, petiole=.08, petr=.0009, nveins=8), stem="#8d9782", green="#8d9a80"),
    "dahlia": dict(layout="compound", w=.38, h=.42, seed=47, len=.072, m=5, span=105, less=.25, stalk=.9, gap=.060, shoots=5, sang=(35, 60), spread=(.012, .13, .20), shade=.58, shade_dist=.07, r=.0042, grid=(2, 1), px=(290, 320),
                   leaf=dict(w=.52, a=.5, b=.68, fold=16, curl=.3, wave=.10, nwave=5, front="#46622f", back="#84966a", vein="#7c8f58", midk=.5, petiole=.05, nveins=7), petcol=.3, stem="#5f5a3c", green="#667a44"),
    "cape": dict(layout="alternate", w=.24, h=.38, seed=48, len=.070, gap=.0135, shoots=6, sang=(15, 32), lang=(22, 48), zjit=.6, backs=.15, spread=(.012, .10, .18), shade=.6, shade_dist=.06, r=.0040, grid=(2, 1), px=(220, 348),
                 leaf=dict(w=.24, a=1.0, b=.45, fold=16, curl=-.1, front="#6d7c54", back="#87946c", vein="#94a07a", midk=.4, petiole=.02, petr=.0010, nveins=4), stem="#8a6a54", green="#93704f"),    # ---- the seventh set (recipes_coast.py): the plumes of fennel, the combs of grevillea, the threefold leaves of nandina
    "fennel": dict(layout="threads", w=.24, h=.36, seed=49, len=.034, dens=820, nw=.0007, open=52, droop=0, shoots=9, sang=(24, 52), spread=(.010, .10, .18), shade=.6, shade_dist=.03, grid=(2, 1), px=(250, 375),
                   leaf=dict(w=.3, front="#7a9a52", back="#8faa66", vein="#8faa66", midk=.2, seck=0), stem="#7f9a5c", green="#86a060"),
    "grevillea": dict(layout="threads", w=.24, h=.38, seed=50, len=.042, dens=330, nw=.0015, open=40, droop=0, shoots=7, sang=(20, 45), spread=(.010, .11, .19), shade=.6, shade_dist=.04, grid=(2, 1), px=(234, 370),
                      leaf=dict(w=.3, front="#66784a", back="#a0a98c", vein="#8b9a68", midk=.2, seck=0), stem="#7a5a48", green="#80684c"),
    "nandina": dict(layout="compound", w=.34, h=.38, seed=51, len=.046, m=5, span=88, less=.10, stalk=1.2, gap=.040, shoots=5, sang=(30, 60), spread=(.010, .13, .20), shade=.55, shade_dist=.05, r=.0030, grid=(3, 1), px=(272, 304), kinds=[0, .30, .85],
                    leaf=dict(w=.32, a=.5, b=.8, fold=16, curl=.2, front="#55703a", back="#8a9a62", vein="#84965a", midk=.5, petiole=.05, nveins=6),
                    extra=[dict(w=.32, a=.5, b=.8, fold=16, curl=.2, front="#9a3a26", back="#a8583c", vein="#b0603c", midk=.4, petiole=.05, nveins=6)], petcol=.2, stem="#7a4a3a", green="#8a5a44"),
}


def run(name):
    from PIL import Image
    sp = dict(SPEC[name])
    n, (w, h) = sp["grid"][0], sp.pop("px")
    sp["size"] = (w * 2 * n, h * 2)
    d = tl.sheet("twig_" + name, sp, force=True)
    a = Image.open(DIR / f"twig_{name}_albedo.png")
    out = []
    for i, c in enumerate(d["cells"]):
        u0, v0, u1, v1 = c["uv"]
        q = a.crop((round(u0 * a.width), round((1 - v1) * a.height), round(u1 * a.width), round((1 - v0) * a.height)))
        q.save(DIR / f"{name}_{i}.png")
        out.append(dict(w=c["x1"] - c["x0"], h=c["y1"] - c["y0"], x=(c["x1"] + c["x0"]) / 2, y=c["y0"], cover=c["cover"], px=[q.width // 2, q.height // 2]))
    (DIR / f"{name}.json").write_text(json.dumps(out))
    print("TWIG", name, d["mean"], [(round(o["w"], 3), round(o["h"], 3), round(o["cover"], 2)) for o in out], flush=True)


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    names = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    for q in names or SPEC:
        run(q)

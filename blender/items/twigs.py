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


def spike(tw, w, h, sp, rng, kind):
    """a lupine's candle: whorls of small flowers, the youngest on top"""
    P, T = tw.shoot((0, 0, 0), (0, 1, 0), h * .97, .1, 10, .0026, .0010, col=.6, wig=.05)
    for i in range(26):
        t = .22 + .77 * i / 25
        p, d = at(P, T, t)
        r = w * .36 * (1.1 - t) ** .5
        for j in range(7):
            a = j * math.tau / 7 + i * .5
            o = np.array([math.cos(a), .35, math.sin(a)])
            tw.leaf(p + o * r * .25, o, [0, 1, .3], r * rng.uniform(.8, 1.1), None, None if rng.random() < .8 else sp["extra"][0], 1 if rng.random() < .8 else 2)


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


tl.LAYOUT |= dict(threads=threads, compound=compound, berries=berries, broom=broom, spike=spike, dead=dead)
OAK = dict(w=.62, a=.55, b=.75, fold=16, curl=.25, wave=.10, nwave=2, nveins=6, seck=.30, petiole=.05)
SPEC = {
    # coyote brush: leaves of 1 to 3 cm with a tooth or two, dull olive
    "coyote": dict(layout="alternate", w=.27, h=.34, seed=21, len=.021, gap=.0062, shoots=11, sang=(25, 48), lang=(30, 65), zjit=.6, backs=.12, spread=(.014, .14, .20), shade=.62, shade_dist=.035, r=.0032, grid=(3, 1), px=(290, 372),
                   leaf=dict(w=.42, a=.9, b=.45, fold=18, curl=.2, wave=.12, nwave=2, front="#767d55", back="#8a9070", vein="#959a70", midk=.4, petiole=.02, petr=.0006, nveins=4), green="#7d7a4c", stem="#7a6a50"),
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
    "poisonoak": dict(layout="compound", w=.34, h=.35, seed=27, len=.056, m=3, span=78, less=.1, stalk=.9, gap=.046, shoots=5, sang=(35, 65), spread=(.008, .14, .20), shade=.55, shade_dist=.06, r=.0030, grid=(3, 1), px=(262, 270), kinds=[0, .45, .95],
                      leaf=dict(OAK, front="#5f6a38", back="#8a945c", vein="#93994f"), extra=[dict(OAK, front="#8a4028", back="#a06a44", vein="#b07a48")], stem="#7a5a40", green="#84553a"),
    "blackberry": dict(layout="compound", w=.36, h=.44, seed=28, len=.058, m=3, span=70, less=.15, stalk=.8, gap=.050, shoots=5, sang=(35, 65), spread=(.014, .12, .20), shade=.6, shade_dist=.06, r=.0036, grid=(2, 1), px=(278, 340), kinds=[0, .16],
                       leaf=dict(w=.62, a=.5, b=.72, fold=20, curl=.3, wave=.10, nwave=6, front="#53633a", back="#93a07e", vein="#7f8c54", midk=.5, seck=.34, petiole=.03, nveins=8),
                       extra=[dict(w=.62, a=.5, b=.72, fold=20, curl=.35, wave=.10, nwave=6, front="#8a5a34", back="#a08a60", vein="#a0804c", midk=.5, seck=.3, petiole=.03, nveins=8)], petcol=.0, stem="#7a4a42", green="#74543c"),
    # California sagebrush: threads
    "sage": dict(layout="threads", w=.21, h=.35, seed=29, len=.030, dens=760, nw=.00085, open=42, droop=0, shoots=8, sang=(18, 40), spread=(.010, .10, .18), shade=.6, shade_dist=.03, grid=(2, 1), px=(228, 380),
                 leaf=dict(w=.3, front="#929c84", back="#a4ad96", vein="#a4ad96", midk=.2, seck=0), stem="#7a7062", green="#8a8f78"),
    "deadtwig": dict(layout="dead", w=.34, h=.50, seed=30, len=.022, spread=(.010, .08, .22), shade=.5, shade_dist=.04, grid=(3, 1), px=(272, 400), kinds=[0, 0, .30],
                     leaf=dict(w=.45, fold=40, curl=.8, front="#8a7050", back="#9a8260", vein="#a08a68", midk=.3, petiole=.05, petr=.0006), stem="#857a6c", green="#857a6c"),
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

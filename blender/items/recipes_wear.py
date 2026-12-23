"""What busy pavements carry that is no thing one could pick up: chewing gum trodden flat into dark spots, and puddles where a pavement was
hosed down in the morning or the fog dripped off an awning. Flat on the pavement (z = 0); engine/export/more.py lays them by district and street."""
import math

import numpy as np
from itemkit import TAU, Mat, kind

GUM = ["#2f2e2c", "#3c3b38", "#4a4845", "#56534f", "#64615b", "#74706a", "#837f77"]
GUM_W = np.array([.12, .2, .22, .18, .13, .09, .06])


def blob(g, r, n=8, rough=.22):
    """a ragged round outline of radius about r: n corners"""
    a = np.sort(g.uniform(0, TAU, n)) if n > 6 else np.linspace(0, TAU, n, endpoint=False) + g.uniform(0, 1)
    q = r * (1 + rough * (g.random(n) - .5) * 2)
    return np.column_stack([np.cos(a) * q, np.sin(a) * q])


@kind("gum_spots", 8, {}, "litter", far=False, scale=(1, 1), budget=4200, coarse=500)
def gum_spots(k):
    """chewing gum trodden flat into the pavement over some 1.6 by 1.2 m: grey-black spots of 1 to 3 cm, older ones paler, thick where people wait
    (bunched round one or two places in looks 1, 4, 6), sparse in looks 2 and 5"""
    g = np.random.default_rng((k.seed, 3))
    n = k.each([70, 120, 30, 85, 150, 40, 100, 60])
    if k.lod:
        n = int(n * .4)
    W, D = 1.6, 1.2
    heaps = [(g.uniform(-W * .3, W * .3), g.uniform(-D * .3, D * .3)) for _ in range(k.each([0, 2, 0, 1, 2, 0, 1, 0]))]
    for i in range(n):
        if heaps and g.random() < .55:
            cx, cy = heaps[g.integers(len(heaps))]
            x, y = cx + g.normal(0, .14), cy + g.normal(0, .11)
        else:
            x, y = g.uniform(-W / 2, W / 2), g.uniform(-D / 2, D / 2)
        x, y = float(np.clip(x, -W / 2, W / 2)), float(np.clip(y, -D / 2, D / 2))
        r = g.uniform(.0055, .012) * (1 + 1.2 * g.random() ** 5)
        col = GUM[g.choice(len(GUM), p=GUM_W / GUM_W.sum())]
        pts = blob(g, r, 5 if k.lod else int(g.integers(6, 8)), .25) * [1, g.uniform(.75, 1)]
        c, s = math.cos(g.uniform(0, TAU)), math.sin(g.uniform(0, TAU))
        pts = pts @ np.array([[c, s], [-s, c]]) + [x, y]
        k.prism(pts, 0, g.uniform(.0007, .0016), Mat("rubber", col, g.uniform(.5, .7), wear=.05, dirt=.4, var=.08))      # 1 mm high: a bevel would not show


@kind("puddle", 8, {}, "litter", far=False, scale=(1, 1), budget=1800, coarse=300)
def puddle(k):
    """water left on a pavement: a smooth dark sheet with a ragged edge in a rim of wet concrete; 0-3 a hand's breadth to a stride,
    4-5 a long one where the water ran along a joint, 6-7 a few small ones together"""
    g = np.random.default_rng((k.seed, 5))
    sizes = k.each([[(.32, 1.0)], [(.55, .8)], [(.75, .7)], [(.45, .9)], [(1.1, .3)], [(.9, .38)],
                    [(.18, .9), (.12, 1), (.22, .8)], [(.3, .85), (.15, 1), (.1, 1), (.2, .7)]])
    nn = 28 if k.lod else 56
    water = Mat("plastic", "#24272a", .04, wear=0, dirt=.05, var=.02)
    wet = Mat("concrete", "#6a6863", .42, wear=0, dirt=.25, var=.06)
    x0 = 0.0
    for j, (r, asp) in enumerate(sizes):
        a = np.linspace(0, TAU, nn, endpoint=False)
        f = np.ones(nn)
        for h in range(2, 7):
            f += g.normal(0, .16 / h ** .8) * np.cos(h * a + g.uniform(0, TAU))
        f = np.clip(f, .45, 1.6)
        cx = x0 + (g.normal(0, r * .6) if j else 0)
        cy = g.normal(0, r * .5) if j else 0
        P = np.column_stack([np.cos(a) * r * f, np.sin(a) * r * asp * f])
        wide = 1 + .1 / max(r, .1)
        k.prism(P * wide + [cx, cy], 0, .0009, wet, holes=[P * .985 + [cx, cy]])
        k.prism(P + [cx, cy], 0, .0022, water, bev=.0008)
        x0 = cx + r * 1.3

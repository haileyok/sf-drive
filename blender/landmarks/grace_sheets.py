"""Sheets of the churches: concrete that shows the boards it was cast in, stained glass, the gilded doors of Grace Cathedral. All drawn here.

  tools/py.sh grace_sheets.py [board glass door]"""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import textures as T
from textures import np, nd, noise, blur, normal, save
from reliefs import Pad, body
T.R = R = np.random.default_rng(1910)


def board(n=1024):
    """2.4 m: sixteen boards, knots, sand grains where the skin has weathered off"""
    y, x = np.mgrid[0:n, 0:n] / n
    k = np.floor(y * 16).astype(int)
    f = y * 16 - k
    end = R.uniform(0, 1, 16)                 # where two boards meet
    j = np.minimum(f, 1 - f) / 16 * 2.4
    e = np.abs((x - end[k] + .5) % 1 - .5) * 2.4
    tone = np.where((x - end[k]) % 1 > .47, R.normal(0, .035, 16)[k], R.normal(0, .035, 16)[k])
    step = np.where((x - end[k]) % 1 > .47, R.normal(0, 1, 16)[k], R.normal(0, 1, 16)[k])
    grain = nd.gaussian_filter(R.standard_normal((n, n)), (.8, 9), mode="wrap")
    grain /= grain.std()
    sand = nd.gaussian_filter(R.standard_normal((n, n)), .8, mode="wrap")
    sand /= sand.std()
    pit = np.clip(nd.gaussian_filter(R.standard_normal((n, n)), 1.6, mode="wrap") * 5.6 - 2.3, 0, 1)
    slow, mid, st = noise(n, 2.3), noise(n, 1.8, 4), noise(n, 2.0, 2, 1, 6)
    seam = np.exp(-(j / .006) ** 2) * (.4 + .6 * noise(n, 1.7, 5)) + .5 * np.exp(-(e / .005) ** 2)
    c = .70 * (1 + tone + .022 * grain + .030 * sand + .15 * (slow - .5) + .08 * (mid - .5) - .16 * np.clip(st - .6, 0, 1) - .22 * seam - .35 * pit)
    c = c[..., None] * (1 + (noise(n, 2.2)[..., None] - .5) * np.array([.05, 0, -.08]))
    h = .0016 * step + .0004 * grain + .0004 * sand - .003 * blur(seam, .7) - .002 * pit + .004 * (mid - .5)
    save("board", c, 1, np.clip(.80 + .04 * sand + .08 * (slow - .5), 0, 1), 0, normal(h, n / 2.4 * 1.2), q=76, nq=76)


def glass(n=1024):
    """2 m: pieces of coloured glass in lead; dark by day, lit from inside after dark"""
    p = R.uniform(0, 1, (900, 2))
    q = np.concatenate([p + [i, k] for i in (-1, 0, 1) for k in (-1, 0, 1)])
    y, x = np.mgrid[0:n, 0:n] / n
    from scipy.spatial import cKDTree
    d, i = cKDTree(q * [1.0, .62]).query(np.stack([x, y * .62], -1).reshape(-1, 2), k=2)
    i = (i[:, 0] % 900).reshape(n, n)
    d = (d[:, 1] - d[:, 0]).reshape(n, n)
    lead = np.clip(1 - d / .0052, 0, 1) ** .5
    pal = np.array([[.03, .08, .50], [.05, .20, .62], [.02, .05, .30], [.55, .04, .04], [.62, .34, .05], [.06, .30, .20], [.55, .55, .60], [.20, .06, .34]])
    band = noise(n, 2.6, 1)[(p[:, 1] * n).astype(int), (p[:, 0] * n).astype(int)]
    w = np.where(band[:, None] > .55, [.34, .26, .16, .06, .06, .04, .05, .03], [.14, .14, .10, .24, .18, .06, .08, .06])
    pick = np.array([R.choice(8, p=v / v.sum()) for v in w])
    col = pal[pick] * R.uniform(.55, 1.25, (900, 1))
    e = col[i] * (.75 + .5 * noise(n, 1.6, 3))[..., None] * (1 - lead[..., None])
    c = .035 + .10 * col[i]
    c = c * (1 - lead[..., None]) + .05 * lead[..., None]
    h = .004 * lead + .0006 * R.standard_normal(900)[i] * 0
    nx = normal(h, n / 2 * .6)
    tilt = R.normal(0, .035, (900, 2))[i]
    nx[..., 0] += tilt[..., 0]
    nx[..., 1] += tilt[..., 1]
    save("stained", c, 1, .16 + .5 * lead, 0, nx, e=np.clip(e, 0, 1), q=72, nq=70)


def stand():
    """a standing figure, joints for reliefs.body"""
    u = lambda a, b: float(R.uniform(a, b))
    d = 1 if R.random() < .5 else -1
    t = u(-.05, .05)
    return dict(head=(t * 1.6, .90), neck=(t, .78), hip=(0.0, .48), lel=(-.21 + t, .60 + u(-.03, .05)), lha=(-.10 - u(0, .22), u(.42, .74)), rel=(.21 + t, .60 + u(-.03, .05)), rha=(.10 + u(0, .22), u(.42, .74)),
                lkn=(-.07 - u(0, .05), .26), rkn=(.07 + u(0, .05), .26), lft=(-.08 - u(0, .06), .02), rft=(.08 + u(0, .06), .02), look=d * u(.3, 1.0))


KNEEL = dict(head=(.12, .74), neck=(.07, .62), hip=(-.02, .30), lel=(.16, .50), lha=(.30, .56), rel=(.20, .46), rha=(.32, .50), lkn=(.12, .05), rkn=(.16, .05), lft=(-.14, .02), rft=(-.10, .02), look=.8)
SEAT = dict(head=(.02, .80), neck=(.0, .68), hip=(-.02, .36), lel=(-.19, .50), lha=(-.02, .46), rel=(.20, .52), rha=(.30, .66), lkn=(.08, .34), rkn=(.22, .32), lft=(.06, .02), rft=(.22, .02), look=.6)
UP = dict(head=(.02, .90), neck=(0, .78), hip=(0, .48), lel=(-.20, .86), lha=(-.14, 1.06), rel=(.20, .84), rha=(.22, 1.04), lkn=(-.09, .26), rkn=(.08, .26), lft=(-.12, .02), rft=(.10, .02), look=.4)
POINT = dict(head=(.0, .90), neck=(0, .78), hip=(0, .48), lel=(-.20, .60), lha=(-.10, .46), rel=(.24, .74), rha=(.44, .78), lkn=(-.07, .26), rkn=(.09, .26), lft=(-.10, .02), rft=(.12, .02), look=.8)
STRIKE = dict(head=(.05, .88), neck=(.03, .76), hip=(-.02, .46), lel=(-.10, .92), lha=(.10, 1.08), rel=(.22, .60), rha=(.32, .44), lkn=(-.16, .26), rkn=(.16, .28), lft=(-.26, .02), rft=(.18, .02), look=.9)
CARRY = dict(head=(.08, .88), neck=(.04, .76), hip=(0, .46), lel=(-.18, .78), lha=(-.02, .94), rel=(.20, .78), rha=(.16, .96), lkn=(-.12, .26), rkn=(.13, .28), lft=(-.20, .02), rft=(.16, .02), look=.7)


def scenes(s):
    """the ten reliefs, each a field of 1.02 x 0.80 m at s pixels a metre: from the garden and the ark to the walls, the battle and the temple. Heights in metres, the ground of each .012"""
    PW, PH = 1.02, .80
    out = []
    n = [0]

    def fig(p, x, y, h, pose=None, flip=False, lie=0, z=.012, drape=1.0, deep=.62):
        n[0] += 1
        q = dict(pose or stand())
        for k, v in q.items():
            if isinstance(v, tuple):
                a, b = (-v[0] if flip else v[0]), v[1]
                if lie:
                    t = math.radians(lie)
                    a, b = a * math.cos(t) - (b - .3) * math.sin(t), .12 + a * math.sin(t) + (b - .3) * math.cos(t) * .6
                q[k] = (a, b)
        q["look"] = q.get("look", 0) * (-1 if flip else 1)
        t = Pad(p.w, p.h, p.s)
        body(t, x, y, h, q, n[0], drape=drape if not lie else 0, z=0)
        np.maximum(p.a, np.where(t.a > .002, z + t.a * deep, 0), out=p.a)

    def crowd(p, x0, x1, y, h, k, z=.012, deep=.55, jit=.02):
        for i in R.permutation(k):
            fig(p, x0 + (x1 - x0) * (i + .5) / k + R.uniform(-jit, jit), y + R.uniform(-.012, .018), h * R.uniform(.94, 1.06), z=z, deep=deep)

    def tree(p, x, y, h, z=.012, w=.6, bare=False):
        p.stroke([(x, y), (x + R.uniform(-.01, .01), y + h * .55)], .012 * h / .3, .007 * h / .3, z=z)
        for _ in range(26 if not bare else 8):
            a, r = R.uniform(0, 6.283), R.uniform(0, 1) ** .5
            p.leaf(x + math.cos(a) * r * h * w * .32, y + h * .72 + math.sin(a) * r * h * .24, math.degrees(a) + R.uniform(-40, 40), h * .15, h * .075, lobes=3, z=z + .004)

    def hill(p, x, y, rx, ry, z, k=5):
        p.ell(x, y, rx, ry, z, p=2.4)
        for _ in range(k):
            a = R.uniform(.2, 2.9)
            p.stroke([(x + rx * .8 * math.cos(a), y + ry * .8 * math.sin(a)), (x + rx * .5 * math.cos(a) + R.uniform(-.03, .03), y + ry * .3 * math.sin(a))], .008, .004, z=z * .55)

    def angel(p, x, y, h, flip=False, z=.010):
        for q in (-1, 1):
            p.leaf(x + q * .06 * h, y + .62 * h, 90 - q * 52, h * .62, h * .26, z=z)
        fig(p, x, y, h, CARRY if flip else POINT, flip, z=z, deep=.45)

    def cloud(p, x, y, w, z=.010):
        for i in range(9):
            t = (i - 4) / 4
            p.ell(x + t * w / 2, y + .018 * math.cos(t * 5), w * .11, .020, .014, z=z)

    def arcade(p, x0, x1, y0, y1, k, z=.010, deep=.010, persp=0.0):
        """columns and round arches under an entablature with a cornice; persp: how much lower the far end is"""
        d = (x1 - x0) / k
        top = lambda x: y1 - persp * abs(x - (x0 + x1) / 2) / (x1 - x0) * 2
        for i in range(k + 1):
            x = x0 + d * i
            p.stroke([(x, y0), (x, top(x) - d * .62)], .011, .010, z=z + deep, rz=.8)
            p.rect(x - .020, top(x) - d * .64, x + .020, top(x) - d * .58, z + deep + .012, .006)
            p.rect(x - .018, y0 - .004, x + .018, y0 + .016, z + deep + .010, .006)
        for i in range(k):
            x = x0 + d * (i + .5)
            p.ring(x, top(x) - d * .56, d * .42, d * .42, .009, z=z + deep * .8, a0=0, a1=180)
            p.ring(x, top(x) - d * .56, d * .34, d * .34, .004, z=z + deep * .5, a0=0, a1=180)
        for o, r in ((0, .012), (-.026, .006)):
            p.stroke([(x0 - .02, top(x0) + o), ((x0 + x1) / 2, top((x0 + x1) / 2) + o), (x1 + .02, top(x1) + o)], r, z=z + deep, rz=1.1)

    def beast(p, x, y, h, flip=False, z=.02, horn=False):
        d = -1 if flip else 1
        p.ell(x, y + h * .62, h * .46, h * .21, h * .20, z=z)
        p.stroke([(x + d * h * .36, y + h * .70), (x + d * h * .56, y + h * 1.02)], h * .13, h * .09, z=z + .004)
        p.ell(x + d * h * .66, y + h * 1.02, h * .15, h * .075, h * .09, -d * 28, z=z + .006)
        for u, v in ((-.34, -.38), (-.24, -.18), (.26, .22), (.34, .44)):
            p.stroke([(x + d * u * h, y + h * .5), (x + d * v * h, y + h * .24), (x + d * (v - .02) * h, y)], h * .055, h * .030, z=z)
        p.stroke([(x - d * h * .44, y + h * .72), (x - d * h * .58, y + h * .38)], h * .035, h * .02, z=z)
        if horn:
            p.spiral(x + d * h * .62, y + h * 1.13, h * .09, 1.2, 90, d, h * .03, h * .012, z=z + .006)

    def begin(sky=True):
        p = Pad(PW, PH, s)
        p.a[:] = .012
        Y, X = (np.mgrid[0:p.H, 0:p.W] + .5) / s
        p.a += .0025 * np.sin(X * 23 + 3 * np.sin(Y * 11)) * np.sin(Y * 31 + 2 * np.sin(X * 17)) * (Y < .5)
        return p

    # 1 the garden: the making of the first two, the tree with the snake, the gate; angels in rings above
    p = begin()
    for k in range(5): p.ring(.50, .86, .20 + .035 * k, .13 + .03 * k, .004, z=.012, a0=190, a1=350)
    for x, y, f in ((.30, .60, 0), (.42, .56, 0), (.57, .56, 1), (.70, .60, 1), (.80, .66, 1), (.20, .67, 0)): angel(p, x, y, .15, bool(f))
    tree(p, .10, .10, .46); tree(p, .27, .34, .30); tree(p, .72, .30, .34)
    hill(p, .30, .02, .34, .10, .020); hill(p, .80, .0, .30, .08, .018)
    fig(p, .22, .05, .40, dict(SEAT), True, lie=62, drape=0, z=.016); fig(p, .42, .06, .46, POINT, True)
    fig(p, .55, .22, .30, UP, drape=0); fig(p, .73, .10, .34, stand(), drape=0); fig(p, .83, .09, .35, POINT, True, drape=0)
    p.rect(.925, .06, 1.02, .58, .030, .008); p.rect(.945, .06, .985, .44, .012, .004); fig(p, .90, .10, .34, CARRY, drape=0)
    out.append(p)
    # 2 the brothers: the hut, the plough, the two altars on the mountain, the blow
    p = begin()
    hill(p, .72, .26, .34, .40, .020, 9); hill(p, .20, .10, .34, .20, .016)
    for x in (.62, .84): p.rect(x - .045, .56, x + .045, .62, .040, .006); [p.stroke([(x + u, .62), (x + u * 1.5 + R.uniform(-.01, .01), .70)], .009, .003, z=.03) for u in (-.02, 0, .02)]
    fig(p, .54, .50, .19, KNEEL); fig(p, .75, .50, .19, KNEEL)
    for k in range(6): p.stroke([(.04 + .035 * k, .44), (.13, .66)], .006, .005, z=.014); p.stroke([(.25 - .03 * k, .44), (.13, .66)], .006, .005, z=.014)
    fig(p, .10, .40, .22, SEAT); fig(p, .19, .39, .22, KNEEL, True)
    beast(p, .30, .06, .17, True); beast(p, .46, .05, .17, True); fig(p, .16, .04, .36, STRIKE, True)
    fig(p, .74, .07, .40, STRIKE); fig(p, .92, .05, .36, KNEEL, True, lie=48); tree(p, .97, .30, .28); tree(p, .42, .26, .26)
    for k in range(3): beast(p, .56 + .06 * k, .30 + .02 * k, .07, bool(k % 2), horn=True)
    out.append(p)
    # 3 the ark, a pyramid with a door; those who leave it, birds, beasts; the vineyard, the barrel, the sacrifice under a rainbow
    p = begin()
    for k in range(14):
        t = k / 14
        p.stroke([(.22 + .29 * t, .34 + .40 * t), (.80 - .29 * t, .34 + .40 * t)], .017, z=.012 + .006 * (1 - t))
    p.stroke([(.20, .32), (.51, .77)], .010, z=.024); p.stroke([(.82, .32), (.51, .77)], .010, z=.024); p.rect(.46, .34, .56, .50, .034, .005); p.rect(.475, .34, .545, .485, .014, .004)
    crowd(p, .20, .80, .28, .20, 8, .014, .5)
    for k in range(5): beast(p, .12 + .20 * k, .215, .085, bool(k % 2), horn=k % 2 == 0)
    for k in range(8): p.ell(R.uniform(.1, .9), R.uniform(.60, .77), .020, .006, .008, R.uniform(-40, 40), z=.012)
    p.rect(.03, .05, .15, .24, .036, .02); [p.ring(.09, y, .062, .012, .005, z=.030) for y in (.09, .20)]
    fig(p, .27, .03, .34, SEAT, True, lie=70, drape=0, z=.016); fig(p, .40, .05, .36, POINT, True); fig(p, .50, .05, .35, CARRY, True)
    for k in range(4): p.ring(.78, .16, .24 + .012 * k, .22 + .012 * k, .004, z=.012, a0=20, a1=160)
    p.rect(.72, .05, .82, .15, .036, .006); [p.stroke([(.77 + u, .15), (.77 + u * 1.6, .24)], .010, .003, z=.030) for u in (-.025, 0, .025)]; fig(p, .64, .04, .32, KNEEL); fig(p, .91, .04, .33, KNEEL, True); fig(p, .985, .05, .33, stand())
    out.append(p)
    # 4 the three guests before the tent, a wood of tall trees, the mountain with the altar, servants and the ass below
    p = begin()
    hill(p, .74, .40, .27, .30, .022, 9)
    for x, y, h in ((.36, .24, .46), (.44, .20, .54), (.52, .26, .44), (.60, .10, .40), (.93, .30, .34), (.30, .34, .32)): tree(p, x, y, h, w=.42)
    for k in range(7): p.stroke([(.06 + .04 * k, .36), (.18, .62)], .008, .005, z=.014)
    fig(p, .20, .36, .20)
    fig(p, .72, .62, .16, KNEEL); p.rect(.77, .61, .83, .66, .040, .006); fig(p, .67, .60, .19, STRIKE); angel(p, .88, .66, .14, True)
    for x, f in ((.09, 0), (.18, 0), (.27, 0)): [p.leaf(x + q * .02, .24, 90 - q * 40, .16, .06, z=.012) for q in (-1, 1)]; fig(p, x, .05, .38, stand(), z=.016)
    fig(p, .42, .04, .30, KNEEL, True); fig(p, .72, .05, .34, SEAT, True); fig(p, .82, .04, .33, SEAT); beast(p, .93, .05, .20, True)
    out.append(p)
    # 5 the twins: a great open hall of arches in perspective
    p = begin()
    arcade(p, .16, .86, .26, .74, 3, .012, .016); arcade(p, .28, .74, .30, .60, 3, .010, .006)
    for k in range(7): p.stroke([(.51 + (k - 3) * .055, .26), (.51 + (k - 3) * .17, .0)], .003, .004, z=.013)
    for y in (.04, .09, .14, .18, .22): p.stroke([(.02, y), (1.0, y)], .003, z=.013)
    crowd(p, .30, .74, .27, .17, 5, .012, .45); fig(p, .92, .46, .16, KNEEL); hill(p, .95, .38, .12, .10, .02)
    for x, f in ((.07, 0), (.15, 0), (.23, 0)): fig(p, x, .05, .37, z=.016)
    fig(p, .42, .06, .39, POINT); fig(p, .53, .05, .37, stand()); [beast(p, .63 + .07 * k, .04, .08, bool(k)) for k in range(2)]
    fig(p, .72, .05, .36, SEAT); fig(p, .82, .04, .34, KNEEL, True); fig(p, .93, .05, .38, stand())
    out.append(p)
    # 6 the governor: a round market hall, sacks and people, the cup that is found, the throne
    p = begin()
    for r, y, z in ((.25, .30, .030), (.22, .60, .026)): p.ell(.50, y + .16, r, .20 if r > .24 else .10, z * .8, p=3)
    for k in range(9):
        a = math.pi * (k + .5) / 9; x = .50 - .25 * math.cos(a); p.stroke([(x, .30), (x, .56)], .011, z=.020 + .020 * math.sin(a), rz=.9)
        if k < 8: b = math.pi * (k + 1) / 9; p.ring(.50 - .25 * math.cos(b), .56, .040 * math.sin(b) + .012, .045, .007, z=.020 + .020 * math.sin(b), a0=0, a1=180)
    for y, r in ((.63, .26), (.66, .27), (.745, .20)): p.stroke([(.5 - r * math.cos(math.pi * k / 12), y - .018 * math.sin(math.pi * k / 12)) for k in range(13)], .010, z=.026)
    arcade(p, .80, 1.0, .34, .62, 2, .012, .010); fig(p, .90, .36, .20, SEAT, True)
    crowd(p, .30, .72, .27, .20, 7, .034, .5); crowd(p, .04, .26, .30, .20, 4, .012, .5); crowd(p, .06, .96, .04, .36, 8, .018, .62)
    for x in (.16, .40, .44, .66, .88): p.ell(x, .05, .035, .050, .040, z=.016)
    out.append(p)
    # 7 the mountain of the law: trees on it, the tablets out of a cloud with trumpets, the people below, tents, the sea
    p = begin()
    hill(p, .72, .30, .30, .48, .026, 12); hill(p, .52, .24, .20, .26, .020, 6)
    cloud(p, .70, .77, .40); [angel(p, x, .64, .13, x > .7) for x in (.52, .88)]; fig(p, .70, .56, .20, KNEEL, True); fig(p, .60, .34, .20, KNEEL, True, lie=20)
    for x, y, h in ((.10, .36, .34), (.22, .40, .30), (.34, .42, .28), (.95, .30, .30), (.84, .34, .24)): tree(p, x, y, h, w=.5)
    for x in (.08, .22, .36):
        for k in range(5): p.stroke([(x - .055 + .0275 * k, .28), (x, .40)], .007, .005, z=.014)
    crowd(p, .03, .98, .19, .24, 13, .014, .5); crowd(p, .04, .97, .03, .32, 9, .020, .62)
    for y in (.012, .026): p.stroke([(k / 20, y + .005 * math.sin(k * 1.9)) for k in range(21)], .005, z=.014)
    out.append(p)
    # 8 the walls that fall: a city with towers, the ark carried round it with trumpets, tents, the stones from the river
    p = begin()
    for x, w, h in ((.14, .07, .30), (.30, .06, .24), (.46, .08, .32), (.63, .06, .25), (.80, .07, .30), (.94, .06, .24)):
        p.rect(x - w / 2, .46, x + w / 2, .46 + h, .036, .005); [p.rect(x - w / 2 + q * w / 2.6, .46 + h, x - w / 2 + q * w / 2.6 + w / 5, .46 + h + .018, .036, .003) for q in range(3)]; p.rect(x - .010, .46 + h * .55, x + .010, .46 + h * .72, .016, .003); p.rect(x - w / 2 - .006, .46 + h - .03, x + w / 2 + .006, .46 + h - .015, .042, .004)
    p.rect(.04, .46, .99, .60, .026, .005); [p.stroke([(.04, y), (.99, y)], .002, z=.026) for y in (.49, .52, .55, .58)]
    for x, y, a in ((.38, .64, 60), (.55, .63, -50), (.72, .62, 40)): p.stroke([(x, y), (x + .05 * math.cos(math.radians(a)), y + .05 * math.sin(math.radians(a)))], .010, .003, z=.03)
    crowd(p, .06, .96, .33, .20, 11, .016, .5); p.rect(.44, .43, .58, .50, .050, .008); [p.stroke([(x, .44), (x + .09, .50)], .007, .012, z=.034) for x in (.16, .26, .68, .78)]
    for x in (.62, .78, .94):
        for k in range(6): p.stroke([(x - .07 + .028 * k, .18), (x, .32)], .008, .005, z=.014)
    for y in (.02, .05, .08, .11): p.stroke([(k / 24 * .55, y + .006 * math.sin(k * 1.4 + y * 90)) for k in range(25)], .005, z=.013)
    for x in (.08, .19, .30, .41, .52): fig(p, x, .05, .32, CARRY if x > .1 else POINT, z=.018); p.ell(x + .02, .375, .030, .024, .030, z=.03)
    fig(p, .68, .04, .33, POINT, True); fig(p, .80, .04, .34); fig(p, .91, .04, .33, POINT, True)
    out.append(p)
    # 9 the giant: the hosts with spears, horses, the head cut off, the walled city in the hills
    p = begin()
    hill(p, .24, .42, .30, .26, .020, 8); hill(p, .84, .42, .26, .24, .018, 7)
    for x, w, h in ((.36, .05, .16), (.44, .06, .20), (.53, .05, .15), (.62, .06, .18)): p.rect(x - w / 2, .58, x + w / 2, .58 + h, .026, .004); p.stroke([(x - w / 2, .58 + h), (x, .58 + h + .03), (x + w / 2, .58 + h)], .005, z=.024)
    p.rect(.32, .56, .68, .63, .022, .004)
    for x in np.linspace(.06, .96, 17): t = R.uniform(-.05, .05); p.stroke([(x, .30), (x + t, .62 + R.uniform(-.03, .04))], .0045, .003, z=.016)
    crowd(p, .02, 1.0, .33, .19, 14, .014, .5); crowd(p, .03, .98, .20, .24, 12, .020, .55)
    beast(p, .14, .13, .22, z=.030); fig(p, .15, .24, .22, STRIKE, z=.034); beast(p, .88, .12, .22, True, z=.030); fig(p, .87, .23, .22, STRIKE, True, z=.034)
    fig(p, .62, .02, .46, SEAT, lie=74, drape=0, z=.030); fig(p, .42, .05, .32, STRIKE, z=.036); fig(p, .24, .03, .30, POINT, z=.026); fig(p, .95, .03, .32, z=.026)
    p.ell(.66, .045, .07, .055, .05, z=.02)
    out.append(p)
    # 10 the queen comes to the king: the temple with its nave and aisles in perspective, two hosts, the two in the middle
    p = begin()
    arcade(p, .33, .69, .30, .62, 1, .012, .022); arcade(p, .04, .33, .30, .56, 3, .012, .014); arcade(p, .69, .98, .30, .56, 3, .012, .014)
    p.stroke([(.31, .635), (.51, .775), (.71, .635)], .012, z=.030); p.ring(.51, .67, .040, .040, .007, z=.022); p.rosette(.51, .67, .03, 8, z=.018)
    for x in (.10, .92): p.rect(x - .035, .57, x + .035, .74, .024, .004); p.stroke([(x - .04, .74), (x, .79), (x + .04, .74)], .006, z=.022); p.rect(x - .009, .62, x + .009, .69, .012, .003)
    for x0, x1, y0, y1 in ((.36, .45, .02, .25), (.66, .57, .02, .25)): p.stroke([(x0, y0), (x1, y1)], .012, z=.018); [p.stroke([(x0 + (x1 - x0) * t - .012, y0 + (y1 - y0) * t), (x0 + (x1 - x0) * t - .012, y0 + (y1 - y0) * t + .035)], .005, z=.018) for t in np.linspace(0, 1, 7)]
    for y in (.255, .275): p.stroke([(.33, y), (.69, y)], .008, z=.020)
    fig(p, .465, .27, .27, POINT, z=.020); fig(p, .555, .27, .27, POINT, True, z=.020)
    crowd(p, .04, .38, .25, .22, 6, .016, .5); crowd(p, .64, .98, .25, .22, 6, .016, .5); crowd(p, .02, .40, .03, .32, 5, .020, .62); crowd(p, .62, 1.0, .03, .32, 5, .020, .62); beast(p, .32, .03, .17, z=.026)
    out.append(p)
    return out


def door(w=1280, m=2048):
    """two leaves with five gilded reliefs each, 3.0 x 4.8 m, no two alike; heads and little figures in niches between them. The reliefs also as nets of triangles (reliefs.npz, grace_0 to 9)"""
    from reliefs import WORK, face, mesh
    s = w / 3.0
    A = Pad(3.0, 4.8, s)
    gold = np.zeros((A.H, A.W), bool)
    Y, X = (np.mgrid[0:A.H, 0:A.W] + .5) / s
    net = {}
    for i, p in enumerate(scenes(s)):
        x, y = .24 + 1.5 * (i % 2), .22 + (4 - i // 2) * .905
        c, r = round(x * s), round(y * s)
        p.soft(.6)
        A.a[r:r + p.H, c:c + p.W] = p.a
        gold[r - round(.052 * s):r + p.H + round(.052 * s), c - round(.052 * s):c + p.W + round(.052 * s)] = True
        for o, q in ((.030, .020), (.012, .010)):       # the moulding round it
            C = [(x - o, y - o), (x + 1.02 + o, y - o), (x + 1.02 + o, y + .80 + o), (x - o, y + .80 + o)]
            for a, b in zip(C, C[1:] + C[:1]):
                A.stroke([a, b], q, rz=1.2)
        e = Pad(p.w, p.h, p.s)
        e.a = p.a.copy()
        v, f = mesh(e, 1100)
        net |= {f"grace_{i}_v": v, f"grace_{i}_f": f, f"grace_{i}_s": np.array([p.w, p.h, 0], np.float32),
                f"grace_{i}_u": np.column_stack([(c + v[:, 0] * s) / A.W, (r + v[:, 1] * s) / A.H]).astype(np.float32)}
    for leaf in (0, 1.5):
        for u in (.105, 1.395):
            for k in range(6):          # heads that look out of round frames
                y = .17 + k * .905 if k else .115
                y = min(y, 4.70)
                A.ring(leaf + u, y, .072, .072, .011)
                face(A, leaf + u, y - .008, .115, k % 2 == 0, .8)
                gold |= np.hypot(X - leaf - u, Y - y) < .085
            for k in range(5):          # and prophets in niches
                y = .33 + k * .905
                A.ring(leaf + u, y + .46, .062, .062, .009, a0=0, a1=180)
                for q in (-1, 1):
                    A.stroke([(leaf + u + q * .062, y), (leaf + u + q * .062, y + .46)], .008)
                g = Pad(.15, .56, s)
                q, e = stand(), R.uniform(.42, .72, 2)
                q |= dict(lel=(-.13, .60), rel=(.13, .60), lha=(R.uniform(-.06, .06), e[0]), rha=(R.uniform(-.04, .08), e[1]), lft=(-.06, .02), rft=(.07, .02), lkn=(-.05, .26), rkn=(.06, .26))
                body(g, .075, .012, .45, q, int(900 + 10 * k + 100 * leaf + 7 * u))
                c, r = round((leaf + u - .075) * s), round(y * s)
                np.maximum(A.a[r:r + g.H, c:c + g.W], g.a, out=A.a[r:r + g.H, c:c + g.W])
                gold |= (np.abs(X - leaf - u) < .075) & (Y > y - .01) & (Y < y + .54)
    h = A.a
    z = lambda a: a[::-1]
    o = np.ones_like(h)
    for q in (2, 5, 12, 26):
        o -= np.clip((nd.gaussian_filter(h * s, q) - h * s) / (q * 1.5), 0, 1) * .5
    o = np.clip(o, .12, 1)
    gap = np.abs(X - 1.5) < .006
    nz = noise(m, 1.8, 3)[:m, :w]
    c = np.where(gold[..., None], np.array([.80, .56, .22]) * (np.array([.16, .12, .09]) + np.array([.84, .88, .91]) * o[..., None] ** 1.7), np.array([.080, .058, .037]) * o[..., None]) * (.88 + .24 * nz[..., None])
    c = c * (1 - .85 * gap[..., None])
    dull = np.clip(.30 + .34 * (1 - o) + .08 * nz + .12 * ~gold, 0, 1)
    save("grace_door", z(c), 1, z(dull), .9, normal(z(h), s), q=80, nq=76)
    f = WORK / "reliefs.npz"
    np.savez(f, **{**dict(np.load(f)), **net})
    print("reliefs", {k: len(v) for k, v in net.items() if k.endswith("_f")})


if __name__ == "__main__":
    for k in sys.argv[1:] or ("board", "glass", "door"):
        globals()[k]()

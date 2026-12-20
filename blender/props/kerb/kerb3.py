"""Parklets: a deck in a parking lane with seats, planters and something growing in them. Loaded by kerb.py.
The street is at -y (game +z), the sidewalk at +y; the deck lies level with the kerb."""
import numpy as np
import kerb_sheet
import steel_sheet
from parts import iso, lathe, rbox, rot
from pole import ring, up
from kerb2 import GLASS, GLOW

L, D, Z = 3.0, .90, .15  # half length, half depth, top of the deck


# ================================================================ what grows
def two(m, tag, V, F, N, col):
    """leaves: both faces, lit the same"""
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    m.mesh(tag, None, V, np.concatenate([F, F[:, ::-1]]), N, sw="white", col=col)


def grass(m, c, n, h, out, tone, w=.012, wide=(.10, .10)):
    """a tuft of long blades that hang over"""
    g, n, k = m.rng, m.seg(n, max(n // 3, 5), max(n // 9, 3)), m.seg(6, 4, 3)
    w = w * m.seg(1, 1.9, 3.6)
    a, s = g.uniform(0, 2 * np.pi, n), g.uniform(.45, 1, n)
    hh, o = h * g.uniform(.65, 1.1, n), out * g.uniform(.3, 1.15, n)
    t = np.linspace(0, 1, k)
    e = np.stack([np.cos(a), np.sin(a)], 1)
    q = np.stack([-np.sin(a), np.cos(a)], 1)
    b = np.asarray(c, float)[:2] + g.uniform(-1, 1, (n, 2)) * wide
    r = o[:, None] * t ** 1.8
    z = c[2] + hh[:, None] * (t * (1.35 - .35 * t) - (.55 * s)[:, None] * t ** 3 * (o / h)[:, None])
    wd = w * np.array([.7, 1, 1, .8, .5, .06])[np.linspace(0, 5, k).astype(int)] / 2
    P = np.concatenate([b[:, None] + e[:, None] * r[..., None], z[..., None]], -1)
    side = np.concatenate([q, np.zeros((n, 1))], 1)[:, None] * wd[None, :, None]
    V = np.stack([P - side, P + side], 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(k - 1), indexing="ij")
    A = (i * k + j).ravel() * 2
    F = np.concatenate([np.stack([A, A + 1, A + 3], 1), np.stack([A, A + 3, A + 2], 1)])
    N = np.repeat(np.concatenate([e[:, None] * .55 * np.ones((1, k, 1)), np.full((n, k, 1), .8)], -1).reshape(-1, 3), 2, 0)
    col = np.asarray(tone) * g.uniform(.65, 1.35, (n, 1, 1)) * (.35 + .65 * t[None, :, None]) * np.array([1 + .5 * 0, 1, 1])
    two(m, "leaf", V, F, N, np.repeat(col.reshape(-1, 3), 2, 0))


def agave(m, c, r, tone, n=26):
    """a rosette of thick pointed leaves"""
    g, n, k = m.rng, m.seg(n, 14, 8), m.seg(6, 4, 3)
    t = np.linspace(0, 1, k)
    V, F, C = [], [], []
    for i in range(n):
        u = i / n
        a, el = i * 2.39996 + g.uniform(-.1, .1), np.radians(12 + 72 * u ** .8)
        ln = r * (1.05 - .35 * u) * g.uniform(.9, 1.08)
        e, q = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        rr, zz = ln * t * np.cos(el * (1 - .15 * t)), ln * t * np.sin(el) + .02
        w = ln * .17 * np.interp(t, [0, .35, .75, 1], [.55, 1, .7, .03])
        for x, z, y in zip(rr, zz, w):
            for s, dz in ((-1, .30), (0, -.05), (1, .30)):  # a channel along the middle
                V.append([*(np.asarray(c)[:2] + e * x + q * s * y), c[2] + z + dz * y])
                C.append(np.asarray(tone) * (.75 + .35 * (x / r)) * (1.15 if s else .9))
        b = i * k * 3
        for j in range(k - 1):
            for s in (0, 1):
                p = b + j * 3 + s
                F += [[p, p + 1, p + 4], [p, p + 4, p + 3]]
    V, F = np.array(V), np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn[fn[:, 2] < 0] *= -1
    N = np.zeros(V.shape)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    two(m, "leaf", V, F, N, np.array(C))


def shrub(m, c, r, tone, n=520, size=.048):
    """small leaves round a dark core; r = half sizes"""
    g, c, r = m.rng, np.asarray(c, float), np.asarray(r, float)
    lump = lambda d: 1 + .10 * np.sin(d[:, 0] * 5 + 1) * np.cos(d[:, 1] * 6) + .08 * np.sin(d[:, 2] * 9 + d[:, 0] * 4)
    v, f = lathe([(np.sin(x), np.cos(x)) for x in np.linspace(.02, np.pi - .02, m.seg(9, 7, 6))], m.seg(12, 9, 8))
    v = up(v)
    V, F, N = m.fin(v, f, 80)
    K = m.seg(.66, .74, 1.0)
    m.mesh("core", None, c + V * lump(V)[:, None] * r * K, F, N, sw="white", col=np.asarray(tone) * (.22 if m.lod < 2 else .62) * (.6 + .4 * np.clip(V[:, 2:3] + .4, 0, 1.2)))
    if m.lod == 2:
        return
    n, size = m.seg(int(n * 1.5), n // 3), size * m.seg(1, 1.9)
    d = g.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    P = c + d * lump(d)[:, None] * r * g.uniform(.72, 1.06, (n, 1))
    t = np.cross(d, g.normal(size=(n, 3)))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    t = t * .8 + d * .5
    b = np.cross(t, d + g.normal(size=(n, 3)) * .5)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    s = size * g.uniform(.7, 1.3, (n, 1))
    Q = np.stack([P - t * s * .5, P + b * s * .32 + t * s * .05, P + t * s * .62, P - b * s * .32 + t * s * .05], 1).reshape(-1, 3)
    F = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * i for i in range(n)])
    col = np.asarray(tone) * g.uniform(.6, 1.45, (n, 1)) * (.62 + .38 * np.clip(d[:, 2:3] + .6, 0, 1.3))
    two(m, "leaf", Q, F, np.repeat(d + [0, 0, .25], 4, 0), np.repeat(col, 4, 0))


# ================================================================ what is built
def board(m, tag, c, s, tone, bev=.003, spread=.14):
    """the grain runs along the longest side; an upright one is made lying down and stood up"""
    tone = np.asarray(tone) * m.rng.uniform(1 - spread, 1 + spread)
    if s[2] < 1.6 * max(s[0], s[1]) or m.lod == 2:
        return m.box(tag, "white", c, s, bev, tone, "wood")
    k, o = len(m.out), np.array([m.rng.uniform(-3, 3), 0, m.rng.uniform(-3, 3)])  # every post from another place in the tree
    m.box(tag, "white", o, (s[2], s[1], s[0]), bev, tone, "wood")
    m.out[k:] = [(q[0], q[1], rot(q[2] - o, "y", 90) + np.asarray(c, float), q[3], rot(q[4], "y", 90), *q[5:]) for q in m.out[k:]]


def deck(m, tone):
    if m.lod == 2:
        m.box("deck", "white", (0, 0, Z / 2 + .02), (L, D, Z / 2 - .02), 0, np.asarray(tone) * .9, "wood")
        return
    n = m.seg(13, 6)
    w = 2 * D / n
    for i in range(n):
        y = -D + w * (i + .5)
        for x0, x1 in ((-L, -.6 + .9 * (i % 3) - .35), (-.6 + .9 * (i % 3) - .345, L)) if m.lod == 0 else ((-L, L),):
            board(m, "deck", ((x0 + x1) / 2, y, Z - .014), ((x1 - x0) / 2, w / 2 - .0035, .014), tone, .002)
    m.box("frame", "black", (0, -D + .035, .068), (L - .01, .022, .048), 0)
    for x in np.linspace(-L + .1, L - .1, m.seg(9, 4)):
        m.box("frame", "black", (x, 0, .060), (.022, D - .03, .056), 0)


def screen(m, tone, x0, x1, z0, z1, n, y=-D + .05, post=1.0, cap=True, sw=None):
    """boards one above the other between posts"""
    k = max(int(round((x1 - x0) / post)), 1)
    for x in np.linspace(x0 + .045, x1 - .045, k + 1):
        board(m, "post", (x, y + .038, (z0 + z1) / 2), (.042, .020, (z1 - z0) / 2), tone)
    if m.lod == 2:
        board(m, "wall", ((x0 + x1) / 2, y, (z0 + z1) / 2), ((x1 - x0) / 2, .012, (z1 - z0) / 2), np.asarray(tone) * .92, 0)
        return
    h = (z1 - z0) / n
    for i in range(n):
        board(m, "wall", ((x0 + x1) / 2, y, z0 + h * (i + .5)), ((x1 - x0) / 2, .011, h / 2 - .007), tone)
    if cap:
        board(m, "wall", ((x0 + x1) / 2, y + .012, z1 + .014), ((x1 - x0) / 2 + .01, .062, .014), tone)


def planter(m, c, s, tone, kind="wood", plant=None, soil=.03):
    """an open box with earth in it; c = middle of its foot, s = half length, half depth, height. Returns the height of the earth"""
    x, y, z = c
    a, b, h = s
    if kind == "wood" and m.lod < 2:
        n = m.seg(max(int(h / .105), 2), max(int(h / .22), 1))
        q = h / n
        for i in range(n):
            zz = z + q * (i + .5)
            for sg in (-1, 1):
                board(m, "box", (x, y + sg * (b - .012), zz), (a, .012, q / 2 - .004), tone)
                board(m, "box", (x + sg * (a - .012), y, zz), (.012, b - .024, q / 2 - .004), tone)
        for sx in (-1, 1):
            for sy in (-1, 1):
                board(m, "box", (x + sx * (a + .010), y + sy * (b - .040), z + h / 2), (.010, .045, h / 2), tone)
        for sg in (-1, 1):
            board(m, "box", (x, y + sg * (b - .035), z + h + .012), (a + .02, .055, .012), tone)
            board(m, "box", (x + sg * (a - .035), y, z + h + .012), (.055, b - .088, .012), tone)
    else:
        area, sw = ("wood", "white") if kind == "wood" else (("coat", "white") if kind == "paint" else ("iron", "white"))
        for sg in (-1, 1):
            m.box("box", sw, (x, y + sg * (b - .008), z + h / 2), (a, .008, h / 2), .002, tone, area)
            m.box("box", sw, (x + sg * (a - .008), y, z + h / 2), (.008, b - .016, h / 2), .002, tone, area)
        if m.lod == 0:  # folded rim
            for sg in (-1, 1):
                m.box("box", sw, (x, y + sg * (b - .020), z + h), (a, .020, .003), .001, tone, area)
                m.box("box", sw, (x + sg * (a - .020), y, z + h), (.020, b - .040, .003), .001, tone, area)
    top = z + h - soil
    V = np.array([(x - a + .01, y - b + .01, top), (x + a - .01, y - b + .01, top), (x + a - .01, y + b - .01, top), (x - a + .01, y + b - .01, top)])
    m.mesh("earth", None, V, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 0, 1.], (4, 1)), sw="rusty", col=(.45, .42, .40))
    return top


def bench(m, tone, x0, x1, y, w=.21, z=.60, n=4, legs=True):
    if m.lod == 2:
        n = 1
    q = 2 * w / n
    for i in range(n):
        board(m, "seat", ((x0 + x1) / 2, y - w + q * (i + .5), z), ((x1 - x0) / 2, q / 2 - .004, .018), tone)
    if legs:
        for x in np.linspace(x0 + .08, x1 - .08, max(2, int((x1 - x0) / 1.1) + 1)):
            board(m, "seat", (x, y, (Z + z) / 2 - .01), (.020, w - .02, (z - Z) / 2 - .012), np.asarray(tone) * .85)


def table(m, x, y, top, r=.30, h=.73, leg=(.05, .05, .055), cups=1):
    m.turned_("table", "coat", [(0, .012), (r - .006, .012), (r, .006), (r, -.004), (r - .010, -.010), (0, -.010)], (x, y, Z + h), (30, 14, 8), .5, top)
    m.turned_("table", "coat", [(.030, h - .012), (.022, h - .03), (.022, .05), (.04, .030), (.20, .012), (.205, .0)], (x, y, Z), (16, 8, 5), .5, leg)
    if m.lod == 0:
        for i in range(cups):
            a = m.rng.uniform(0, 6.28)
            c = (x + np.cos(a) * r * .55, y + np.sin(a) * r * .55, Z + h + .012)
            m.turned_("cup", None, [(0, .008), (.030, .010), (.040, .092), (.043, .094), (.043, .100), (.0415, .100), (.0415, .108), (.036, .110), (0, .110)][::-1], c, (14, 7, 5), sw="white", col=(1.1, 1.08, 1.0) if i % 2 else (.55, .33, .20))


def stool(m, x, y, col, h=.46, turn=0.):
    """pressed steel, four splayed legs"""
    c, s = np.cos(turn), np.sin(turn)
    R = lambda p: np.stack([x + p[:, 0] * c - p[:, 1] * s, y + p[:, 0] * s + p[:, 1] * c, Z + p[:, 2]], 1)
    m.turned_("stool", "coat", [(.02, .0), (.12, .004), (.150, .000), (.158, -.010), (.156, -.032), (.150, -.032)], (x, y, Z + h), (22, 10, 7), .5, col)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.tube("stool", R(np.array([(sx * .10, sy * .10, h - .02), (sx * .165, sy * .165, 0)])), .0105, (7, 4, 3), "coat", col)
    if m.lod < 2:
        q = np.array([(sx * .148, sy * .148, .13) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        for i in range(4):
            m.tube("stool", R(q[i:i + 2]), .006, (6, 3, 3), "coat", col)


def chair(m, x, y, col, slat, turn=0.):
    """folding bistro chair: round iron, a few slats"""
    c, s = np.cos(turn), np.sin(turn)
    R = lambda p: np.stack([x + p[:, 0] * c - p[:, 1] * s, y + p[:, 0] * s + p[:, 1] * c, Z + p[:, 2]], 1)
    for sx in (-1, 1):
        m.tube("chair", R(np.array([(sx * .19, .20, 0), (sx * .19, -.02, .42), (sx * .19, -.17, .86)])), .0085, (7, 4, 3), "coat", col)
        m.tube("chair", R(np.array([(sx * .175, -.22, 0), (sx * .175, .17, .44)])), .0085, (7, 4, 3), "coat", col)
    for i in range(m.seg(6, 3, 1)):
        n = m.seg(6, 3, 1)
        for (y0, z0, y1, z1) in (((-.17, .445, .18, .455)),):
            w = (y1 - y0) / n
            V = np.array([(-.20, y0 + w * i + .004, z0), (.20, y0 + w * i + .004, z0), (.20, y0 + w * (i + 1) - .004, z0), (-.20, y0 + w * (i + 1) - .004, z0)])
            F = np.array([[0, 1, 2], [0, 2, 3]])
            N = np.tile([0, 0, 1.], (4, 1))
            m.mesh("chair", "coat", R(V), F, N, .5, slat)
            m.mesh("chair", "coat", R(V - [0, 0, .010]), F[:, ::-1], -N, .5, slat)
    for z in (.70, .80):
        yy = -.02 - .15 * (z - .42) / .44
        V = R(np.array([(-.19, yy, z - .035), (.19, yy, z - .035), (.19, yy - .015, z + .035), (-.19, yy - .015, z + .035)]))
        n = np.cross(V[1] - V[0], V[2] - V[0]); n /= np.linalg.norm(n)
        F = np.array([[0, 1, 2], [0, 2, 3]])
        m.mesh("chair", "coat", V, F, np.tile(n, (4, 1)), .5, slat)
        m.mesh("chair", "coat", V, F[:, ::-1], np.tile(-n, (4, 1)), .5, slat)


def umbrella(m, x, y, col, r=1.15, z=2.18, trim=None):
    """market umbrella: eight fields hanging between the ribs, a short valance"""
    n, k, q = 8, m.seg(6, 2, 1), m.seg(6, 3, 1)
    turn = m.rng.uniform(0, .7)
    top = Z + z + .42
    V, F = [], []
    for i in range(n):
        for u in np.linspace(0, 1, k + 1):
            a = turn + (i + u) * 2 * np.pi / n
            flat = np.cos(np.pi / n) / np.cos((u - .5) * 2 * np.pi / n)
            sag = 1 - (2 * u - 1) ** 2
            for t in np.linspace(.04, 1, q + 1):
                rr = r * t * (flat - .05 * sag * t)
                V.append((x + rr * np.cos(a), y + rr * np.sin(a), top - .42 * t ** 1.12 - .035 * sag * t))
            for dz in (.13,):
                rr = r * (flat - .05 * sag) + .004
                V.append((x + rr * np.cos(a), y + rr * np.sin(a), top - .42 - .035 * sag - dz * (1 - .12 * np.cos(u * 4 * np.pi))))
    V, w = np.array(V), q + 2
    for i in range(n):
        for j in range(k):
            b = (i * (k + 1) + j) * w
            for t in range(w - 1):
                F += [[b + t, b + t + 1, b + w + t + 1], [b + t, b + w + t + 1, b + w + t]]
    F = np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    o = (fn * (V[F].mean(1) - [x, y, top - .9])).sum(1) < 0
    F[o] = F[o][:, ::-1]; fn[o] *= -1
    N = np.zeros(V.shape)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    m.mesh("cloth", "coat", V, F, N, .5, col)
    m.mesh("cloth", "coat", V - N * .003, F[:, ::-1], -N, .5, np.asarray(col) * .72)
    m.tube("pole", [(x, y, Z), (x, y, top + .05)], .020, (12, 7, 4), sw="white", col=(.42, .28, .16))
    m.turned_("pole", "coat", [(.0, .07), (.012, .065), (.022, .04), (.012, .01), (.03, 0)], (x, y, top), (12, 6, 4), .5, (.5, .36, .22))
    if m.lod < 2:
        for i in range(n):
            a = turn + i * 2 * np.pi / n
            e = np.array([np.cos(a), np.sin(a), 0])
            m.tube("pole", [np.array([x, y, top - .02]), np.array([x, y, top - .435]) + e * r * .985], .008, (5, 3, 3), sw="white", col=(.40, .27, .15))
            m.tube("pole", [np.array([x, y, top - .60]), np.array([x, y, top - .23]) + e * r * .52], .006, (5, 3, 3), sw="white", col=(.40, .27, .15))
        m.turned_("pole", "coat", [(.022, .04), (.045, .03), (.045, -.03), (.022, -.04)], (x, y, top - .60), (12, 6, 4), .5, (.5, .36, .22))
    m.turned_("base", "coat", [(.022, .10), (.05, .07), (.22, .055), (.235, .045), (.235, 0)], (x, y, Z), (24, 10, 6), .5, (.045, .047, .05))


def lights(m, p, q, n, sag=.16):
    """a string of bulbs from p to q"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    t = np.linspace(0, 1, m.seg(17, 7, 3))[:, None]
    C = lambda t: p + (q - p) * t - np.array([0, 0, 4 * sag]) * t * (1 - t)
    m.tube("wire", C(t), .0045, (5, 3, 3), sw="black")
    for i in range(n):
        c = C(np.array([[(i + .5) / n]]))[0]
        prof = [(0, .012), (.010, .010), (.012, -.018), (.021, -.038), (.023, -.052), (.016, -.068), (0, -.075)] if m.lod == 0 else [(0, .0), (.022, -.045), (0, -.075)]
        v, f = lathe(prof, m.seg(9, 5, 3))
        V, F, N = m.fin(up(v) + c, f, 80)
        m.add("bulb", GLOW, V, F, N, steel_sheet.swatch("white", len(V)), (1, .96, .86))


def corner_posts(m):
    """white posts with reflecting bands where the traffic passes"""
    for x in (-L - .12, L + .12):
        m.turned_("post", None, [(0, .92), (.030, .915), (.034, .90), (.036, .03), (.10, .018), (.105, 0)], (x, -D + .08, 0), (16, 8, 5), sw="white", col=(.95, .95, .92))
        for z in (.70, .84):
            m.turned_("post", None, [(.0365, z + .038), (.0365, z - .038)], (x, -D + .08, 0), (16, 8, 5), sw="mirror", col=(.85, .85, .9))


CEDAR, GREYED, PINE = (1.02, .74, .50), (.62, .60, .57), (1.25, 1.02, .74)
GREEN = dict(grass=(.115, .150, .045), blue=(.110, .165, .135), agave=(.13, .19, .15), box=(.055, .095, .028), rose=(.075, .115, .045), flax=(.135, .060, .050))


def cedar(m):
    """a long bench in front of a wall of boards, high planters at the ends"""
    t = np.array(m.k.get("tone", CEDAR))
    deck(m, t * .92)
    screen(m, t, -2.36, 2.36, Z, 1.17, 9)
    for sg in (-1, 1):
        top = planter(m, (sg * 2.68, 0, Z), (.31, .86, .74), t)
        kinds = m.k.get("plants", "gb")
        for i, y in enumerate((-.58, -.05, .50)):
            c = (sg * 2.68 + m.rng.uniform(-.06, .06), y, top)
            if kinds[i % len(kinds)] == "g":
                grass(m, c, 150, .74, .42, GREEN["grass"])
            elif kinds[i % len(kinds)] == "f":
                grass(m, c, 46, .86, .30, GREEN["flax"], .034)
            else:
                shrub(m, (c[0], c[1], top + .20), (.24, .27, .27), GREEN["box"], 620)
    bench(m, t, -2.34, 2.34, -.56)
    for x, n in ((-1.35, 2), (.95, 1)):
        table(m, x, .02, m.k.get("top", (.40, .41, .41)), cups=n)
        for a in (.6, 2.5):
            stool(m, x + .62 * np.cos(a), .06 + .55 * np.sin(a), m.k.get("chairs", (.42, .05, .035)), turn=a)


def roofed(m):
    """painted plywood under a roof of clear sheets, strings of bulbs, two picnic tables"""
    p, t = np.array(m.k.get("paint", (.050, .125, .125))), np.array(PINE)
    deck(m, GREYED)
    H0, H1 = 2.62, 2.38  # the roof falls to the street
    xs = (-2.9, -.97, .97, 2.9)
    for x in xs:
        board(m, "post", (x, -D + .06, (Z + H1) / 2), (.045, .045, (H1 - Z) / 2), t)
        board(m, "post", (x, D - .06, (Z + H0) / 2), (.045, .045, (H0 - Z) / 2), t)
        n0 = len(m.out)
        m.box("beam", "white", (0, 0, 0), (.020, D + .16, .045), .002, t, "wood")
        a = np.degrees(np.arctan2(H0 - H1, 2 * D - .12))
        m.out[n0:] = [(q[0], q[1], rot(q[2], "x", a) + [x + .066, 0, (H0 + H1) / 2 + .03], q[3], rot(q[4], "x", a), *q[5:]) for q in m.out[n0:]]
    for y, h in ((-D + .06, H1), (D - .06, H0)):
        board(m, "beam", (0, y, h - .045), (L, .020, .070), t)
    # walls: sheets with battens, on the street side and at the ends
    for x0, x1 in zip(xs[:-1], xs[1:]):
        m.box("wall", "white", ((x0 + x1) / 2, -D + .055, .63), ((x1 - x0) / 2 - .045, .009, .48), .001, p, "coat")
        if m.lod < 2:
            for z in (.19, 1.08):
                m.box("wall", "white", ((x0 + x1) / 2, -D + .040, z), ((x1 - x0) / 2 - .045, .012, .035), .002, p * .8, "coat")
        top = planter(m, ((x0 + x1) / 2, -D - .02 + .16, 1.125), ((x1 - x0) / 2 - .08, .12, .20), p * 1.12, "paint")
        for i, x in enumerate(np.linspace(x0 + .30, x1 - .30, 4)):
            if (i + int(x0 * 3)) % 2:
                agave(m, (x, -D + .14, top - .01), .17, GREEN["agave"], 20)
            else:
                grass(m, (x, -D + .14, top), 60, .28, .26, GREEN["blue"], .008, (.09, .05))
    for sg in (-1, 1):
        m.box("wall", "white", (sg * 2.9, 0, .63), (.009, D - .11, .48), .001, p, "coat")
        if m.lod < 2:
            for z in (.19, 1.08):
                m.box("wall", "white", (sg * 2.915, 0, z), (.012, D - .11, .035), .002, p * .8, "coat")
    # roof: corrugated clear sheets
    nx = m.seg(150, 34, 6)
    X = np.linspace(-L - .12, L + .12, nx + 1)
    w = .011 * np.sin(np.arange(nx + 1) * np.pi / 2) if m.lod < 2 else 0 * X
    y0, y1 = -D - .16, D + .16
    zz = lambda y: np.interp(y, (-D + .06, D - .06), (H1, H0)) + .095
    zl = lambda y: H1 + (H0 - H1) * (y + D - .06) / (2 * D - .12) + .095
    V = np.concatenate([np.stack([X, np.full(nx + 1, y), zl(y) + w], 1) for y in (y0, y1)])
    i = np.arange(nx)
    F = np.concatenate([np.stack([i, i + 1, i + nx + 2], 1), np.stack([i, i + nx + 2, i + nx + 1], 1)])
    s = np.gradient(w, X) if m.lod < 2 else 0 * X
    N = np.stack([-s, np.full(nx + 1, -.14), np.ones(nx + 1)], 1)
    N = np.tile(N / np.linalg.norm(N, axis=1, keepdims=True), (2, 1))
    q = kerb_sheet.swatch("white", len(V))
    m.add("roof", GLASS, V, F, N, q, (1, 1, 1))
    m.add("roof", GLASS, V - [0, 0, .003], F[:, ::-1], -N, q, (1, 1, 1))
    for a, b in ((-2.9, -.97), (-.97, .97), (.97, 2.9)):
        lights(m, (a, D - .08, H0 - .13), (b, D - .08, H0 - .13), 6)
    # picnic tables
    for x in (-1.75, .35):
        for y in (-.145, 0, .145):
            board(m, "table", (x + .5, y - .10, Z + .74), (.66, .068, .018), t)
        for y in (-.62, .42):
            for d in (-.075, .075):
                board(m, "table", (x + .5, y + d, Z + .45), (.66, .068, .018), t)
        for sx in (-1, 1):
            board(m, "table", (x + .5 + sx * .48, -.10, Z + .40), (.018, .60, .040), t * .9)
            board(m, "table", (x + .5 + sx * .48, -.10, Z + .70), (.018, .22, .035), t * .9)
            for sy in (-1, 1):
                n0 = len(m.out)
                board(m, "table", (0, 0, 0), (.018, .045, .39), t * .9)
                m.out[n0:] = [(q[0], q[1], rot(q[2], "x", sy * 24) + [x + .5 + sx * .445, -.10 + sy * .24, Z + .365], q[3], rot(q[4], "x", sy * 24), *q[5:]) for q in m.out[n0:]]


def steel(m):
    """rusty steel troughs with grasses, cables, iron chairs under two umbrellas"""
    deck(m, m.k.get("tone", GREYED))
    rust = np.array(m.k.get("rust", (.27, .125, .070)))
    for x in (-2.0, 0, 2.0):
        top = planter(m, (x, -D + .20, Z), (.94, .19, .52), rust, "iron")
        for i, dx in enumerate((-.66, -.22, .22, .66)):
            c = (x + dx, -D + .20, top)
            if (i + int(x)) % 3 == 0:
                agave(m, (c[0], c[1], top - .01), .27, GREEN["agave"], 28)
            elif (i + int(x)) % 3 == 1:
                grass(m, c, 130, .56, .34, GREEN["blue"], .009, (.14, .08))
            else:
                grass(m, c, 40, .72, .26, GREEN["flax"], .030, (.08, .06))
    for sg in (-1, 1):
        top = planter(m, (sg * 2.72, .22, Z), (.22, .52, .62), rust, "iron")
        shrub(m, (sg * 2.72, .02, top + .24), (.24, .28, .32), GREEN["rose"], 620)
        shrub(m, (sg * 2.72, .48, top + .18), (.22, .24, .25), GREEN["box"], 480)
        for z in (.45, .70, .95):
            if m.lod < 2:
                m.tube("cable", [(sg * 2.95, -D + .04, Z + z), (sg * 2.95, D - .05, Z + z)], .003, (5, 3, 3), sw="steel")
        for y in (-D + .04, D - .05):
            m.box("rail", "black", (sg * 2.95, y, Z + .52), (.020, .020, .52), .002)
    for x, tr in ((-1.25, 0), (1.25, .5)):
        umbrella(m, x, .16, m.k.get("cloth", (.62, .55, .42)))
        for dx in (-.42, .42):
            table(m, x + dx * 1.35, .16, (.09, .095, .10), .29, .72, cups=1)
            chair(m, x + dx * 1.35 - .02, .66, m.k.get("chairs", (.05, .09, .06)), m.k.get("chairs", (.05, .09, .06)), np.pi + m.rng.uniform(-.4, .4))
            chair(m, x + dx * 1.35 + .04, -.36, m.k.get("chairs", (.05, .09, .06)), m.k.get("chairs", (.05, .09, .06)), m.rng.uniform(-.4, .4))


def parklet(m, v):
    m.lean, m.bow = np.zeros(2), np.zeros(2)
    dict(cedar=cedar, roofed=roofed, steel=steel)[m.k.get("kind", "cedar")](m)
    corner_posts(m)


MAKE3 = {"parklet": parklet}
LOOKS3 = {("parklet", 0): [dict(kind="cedar"), dict(kind="roofed"), dict(kind="steel"), dict(kind="cedar", tone=GREYED, plants="fg", chairs=(.05, .09, .22), top=(.30, .22, .14)),
                           dict(kind="roofed", paint=(.36, .15, .045)), dict(kind="steel", rust=(.075, .080, .085), cloth=(.36, .055, .04), chairs=(.35, .36, .34), tone=CEDAR)]}

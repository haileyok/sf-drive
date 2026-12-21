"""Sheets of the churches: concrete that shows the boards it was cast in, stained glass, the gilded doors of Grace Cathedral. All drawn here.

  tools/py.sh grace_sheets.py [board glass door]"""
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


def door(w=640, m=1024):
    """two leaves with five gilded reliefs each, 3.0 x 4.8 m"""
    y, x = np.mgrid[0:m, 0:w]
    X, Y = x / w * 3.0, (1 - y / m) * 4.8
    L = X % 1.5
    h = np.zeros((m, w))
    gold = np.zeros((m, w))
    pw, ph = 1.02, .80
    for k in range(5):
        y0 = .22 + k * .905
        inx, iny = np.abs(L - .75), np.abs(Y - y0 - ph / 2)
        ins = (inx < pw / 2) & (iny < ph / 2)
        edge = np.maximum(inx - pw / 2, iny - ph / 2)
        h = np.where(np.abs(edge - .03) < .022, .022 * np.cos((edge - .03) / .022 * np.pi / 2), h)
        gold = np.where(ins | (np.abs(edge - .03) < .03), 1, gold)
        for leaf in (0, 1):
            ox = leaf * 1.5 + .75
            g = np.zeros_like(h)
            hor = y0 + ph * .42
            P = Pad(pw, ph, 2 * w / 3.0)
            xs = np.linspace(.12, pw - .12, 6) + R.uniform(-.04, .04, 6)
            for j, fx in enumerate(xs[R.permutation(6)][:5]):
                body(P, fx, .30 + R.uniform(0, .05), .30, stand(), 50 + 10 * k + j + 100 * leaf, z=.0)
            for j, fx in enumerate(R.permutation(np.linspace(.16, pw - .16, 4))[:3] + R.uniform(-.05, .05, 3)):
                body(P, fx, .02, .52, stand(), 500 + 10 * k + j + 100 * leaf, z=.018)
            a = nd.zoom(P.a, .5, order=1)[::-1]
            r0, c0 = round((4.8 - y0 - ph) / 4.8 * m), round((ox - pw / 2) / 3.0 * w)
            a = a[:, :w - c0]
            g[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a * .55
            for j in range(4):       # columns and arches far away
                fx = ox - .4 + j * .27 + R.uniform(-.04, .04)
                g = np.maximum(g, .005 * ((np.abs(X - fx) < .018) & (Y > hor + .1) & (Y < y0 + ph * .9)))
                g = np.maximum(g, .005 * ((np.abs(np.hypot(X - fx - .13, Y - y0 - ph * .82) - .11) < .015) & (Y > y0 + ph * .82)))
            g += .003 * noise(m, 1.8, 6)[:m, :w] * ins + .004 * np.clip((hor + .06 * np.sin(X * 9 + k) - Y) / .1, 0, 1)
            h = np.where(ins & ((X > 1.5) == bool(leaf)), g, h)
    for hx in (.12, 1.38):           # heads between the panels
        for k in range(6):
            for lf in (0, 1.5):
                q = np.hypot(X - lf - hx, (Y - .18 - k * .905) * .85) / .055
                h = np.maximum(h, .020 * np.sqrt(np.clip(1 - q * q, 0, 1)))
                gold = np.where(q < 1, 1, gold)
    gap = np.abs(X - 1.5) < .008
    dirt = np.clip((blur(h, 7) - h) * 110, 0, 1)
    c = np.where(gold[..., None] > .5, np.array([.72, .47, .16]), np.array([.075, .055, .035])) * (1 - .72 * dirt[..., None])
    c = c * (1 - .8 * gap[..., None]) * (.85 + .3 * noise(m, 1.8, 3)[:m, :w, None])
    save("grace_door", c, 1, np.clip(.34 + .3 * dirt + .1 * (gold < .5), 0, 1), .85, normal(nd.gaussian_filter(h, .7), w / 3.0 * 1.0), q=82, nq=80)


if __name__ == "__main__":
    for k in sys.argv[1:] or ("board", "glass", "door"):
        globals()[k]()

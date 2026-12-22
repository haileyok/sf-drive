"""What a face says, and how wide its jaw is; laid on the baked forms by touch.py, so that it can be changed without a new bake. The modeller's heads are as wide at the jaw as at the cheekbones and look all alike
tired: here every look gets a jaw of its own and one of a dozen expressions, never quite the same on both sides. Nothing opens the mouth: there is nothing behind the lips."""
import os, random
import numpy as np
from scipy.spatial import cKDTree
from mh import norm, target

# units of expression: how far each goes; `pull` corners of the mouth up and out, `press` lips together, `down` corners down, `open` upper lids up (below 0: down), `slit` lids together as in the sun or in a smile, `brow` up, `frown` down and in,
# `inner` and `outer` ends of the brows up, `one`: only the brow of one side
FACES = dict(
    bright=dict(open=.35, brow=.45, pull=.10), content=dict(pull=.22, slit=.15, brow=.15, cheeks=.3), smile=dict(pull=.30, slit=.35, brow=.20, cheeks=.6), amused=dict(pull=.24, slit=.15, one=.6, cheeks=.3), awake=dict(open=.45, brow=.2), plain=dict(open=.22),
    curious=dict(open=.35, inner=.3, one=.65, pull=.05), busy=dict(frown=.5, press=.3, down=.3, open=.1), wry=dict(pull=.14, side=.9, one=.35, open=.1), worried=dict(inner=.8, down=.45, open=.25), sunny=dict(slit=.5, frown=.35, pull=.14, cheeks=.3), cross=dict(frown=.8, press=.35, down=.6, open=.15),
    lost=dict(open=.25, brow=.3, inner=.25))
LIKE = dict(calm=("bright", "awake", "plain", "content", "curious", "busy", "wry", "worried", "sunny", "lost"), smile=("smile", "content", "amused", "smile", "bright"), stern=("busy", "cross", "plain", "sunny"))
OWN = dict(w21="busy", w31="content", w12="wry")                                 # with round eyes these would look far too young
UNITS = dict(press="expression/units/{}/mouth-compression", down="mouth/mouth-angles-down")


def says(look):
    """the expression of a look: its own (`says`), or one that goes with its mood, by its name"""
    if look.get("says") or look["name"] in OWN: return look.get("says") or OWN[look["name"]]
    from looks import LOOKS
    mood = look.get("mood", "calm"); same = [l["name"] for l in LOOKS if l.get("mood", "calm") == mood]; a = LIKE[mood]; return a[(same.index(look["name"]) if look["name"] in same else len(look["name"])) % len(a)]


def moved(p, look, F):
    """how far each corner of the body goes"""
    rg = random.Random(look["name"] + "face"); m = np.zeros((len(p["x"]), 3)); K = F["k"] * .1; race = look.get("as", {}).get("race") or (0, 0, 1); kind = ("african", "asian", "caucasian")[int(np.argmax(race))]; e = FACES[says(look)]; man = "man" in look["body"].split("_")
    def unit(n, a):
        t = target(n) or target(n.replace(kind, "caucasian"))
        if a and t is not None: m[t[0]] += t[1] * a * K
    side = rg.choice(("left", "right")); other = dict(left="right", right="left")[side]
    lid = (e.get("open", 0) + rg.uniform(-.03, .04)) * (.55 if look.get("age", 40) < 30 else 1)              # wide eyes make a child of whoever is young
    for s in (side, other):
        f = rg.uniform(.85, 1.15); u = f"expression/units/{kind}/"
        unit(u + f"eye-{s}-" + ("opened-up" if lid > 0 else "closure"), abs(lid) * f); unit(u + f"eye-{s}-slit", e.get("slit", 0) * f)
        b = u + f"eyebrows-{s}-"; unit(b + "up", e.get("brow", 0) * f + (e.get("one", 0) if s == side else 0)); unit(b + "down", e.get("frown", 0) * f); unit(b + "inner-up", e.get("inner", 0) * f); unit(b + "extern-up", e.get("outer", 0) * f)
    # the mouth's units take both corners at once: the share of each side by where a corner lies
    x = p["x"][:, 0]; s = (1 if side == "left" else -1) * np.sign(x) * np.minimum(1, np.abs(x) / .012); lean = e.get("side", rg.uniform(.0, .22))
    i, D = target(f"expression/units/{kind}/mouth-corner-puller") or target("expression/units/caucasian/mouth-corner-puller"); m[i] += D * (max(0, e.get("pull", 0) - (.17 if look.get("mood") == "smile" else 0)) * (1 + lean * s[i]))[:, None] * K          # who smiles has some of it from the modeller already
    for q in "lr": unit(f"cheek/{q}-cheek-trans-up", e.get("cheeks", 0) * .4); unit(f"cheek/{q}-cheek-volume-decr", look.get("lean", rg.uniform(.15, .5)))
    for q, n in UNITS.items(): unit(n.format(kind), e.get(q, 0))
    # the jaw: narrower from the cheekbones down, the chin less than its corners; the neck stays
    a = look.get("jaw", rg.uniform(.11, .19) if man else rg.uniform(.15, .23)); X = p["x"]; ey, k = F["ey"], F["k"]; c = F["chin"]; y, z = X[:, 1], X[:, 2]
    low = np.clip((ey - .028 * k - y) / (.062 * k), 0, 1); low = low * low * (3 - 2 * low); ear = c[2] - .098 * k; front = np.clip((z - ear) / (.035 * k), 0, 1); front = front * front * (3 - 2 * front); end = np.clip((y - (c[1] - .030 * k)) / (.026 * k), 0, 1); end = end * end * (3 - 2 * end)
    mid = np.clip(np.abs(x) / (.030 * k), 0, 1); g = low * front * end * (.45 + .55 * mid); m[:, 0] -= x * a * g
    m[:, 1] += np.clip(np.abs(x) - .028 * k, 0, 1) * .10 * a / .12 * low * front * end                       # its corners a little higher: a line from the ear to the chin
    return m


def lid(x, f, e, g, F, side, down_, s):
    """how high the edge of the upper lid lies over the middle of the iris, above that middle, as seen from the front: x, f the skin, e, g the eyes; None where no opening is found"""
    o = np.array([s * F["ex"], F["ey"], F["ez"]]); c = o[0] + F["er"] * np.sin(side); yc = o[1] + F["er"] * np.sin(down_); ys = yc + np.arange(-.012, .014, .0001); top = np.full(len(ys), -1e9); eye = np.full(len(ys), -1e9)
    for X, T, best in ((x, f, top), (e, g, eye)):
        q = X[T]; m = (q[..., 0].min(1) <= c) & (q[..., 0].max(1) >= c) & (q[..., 1].max(1) > ys[0]) & (q[..., 1].min(1) < ys[-1]) & (q[..., 2].mean(1) > o[2]); q = q[m]
        A, B, C = q[:, 0], q[:, 1], q[:, 2]; d = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1]); ok = np.abs(d) > 1e-14; A, B, C, d = A[ok], B[ok], C[ok], d[ok]
        l1 = ((B[:, 1] - C[:, 1])[:, None] * (c - C[:, 0])[:, None] + (C[:, 0] - B[:, 0])[:, None] * (ys[None] - C[:, 1][:, None])) / d[:, None]; l2 = ((C[:, 1] - A[:, 1])[:, None] * (c - C[:, 0])[:, None] + (A[:, 0] - C[:, 0])[:, None] * (ys[None] - C[:, 1][:, None])) / d[:, None]; l3 = 1 - l1 - l2
        z = l1 * A[:, 2:3] + l2 * B[:, 2:3] + l3 * C[:, 2:3]; z = np.where((l1 >= 0) & (l2 >= 0) & (l3 >= 0), z, -1e9); best[:] = z.max(0) if len(z) else best
    see = eye > top
    if not see.any(): return None
    k = np.flatnonzero(see); j = k[np.argmin(np.abs(ys[k] - yc))]
    while j + 1 < len(ys) and see[j + 1]: j += 1
    return ys[j] - yc


def awake(p, look, x, F, eyes):
    """the lids as moved so far hung half over the iris and every face looked sleepy: an awake grown-up shows most of it, the upper lid covers its top millimetre or two. Each side is brought there,
    a little more or less by look and by side, more where the face smiles or is old; first by taking back the closing that bake.smile gave, then by opening further"""
    import random
    from touch import irises
    rg = random.Random(look["name"] + "awake"); _, side, down_ = irises(look); race = look.get("as", {}).get("race") or (0, 0, 1); kind = ("african", "asian", "caucasian")[int(np.argmax(race))]
    a0 = (.09 if "man" in look["body"].split("_") else .14) - .05 * race[1] + random.Random(look["name"] + "lids").uniform(-.04, .05); K = F["k"] * .1; ri = F["er"] * np.sin(np.radians(22)); age = look.get("age", 40)
    want = rg.uniform(.6, 1.9) + (.5 if says(look) in ("smile", "sunny", "content") else 0) + (rg.uniform(.2, 1.1) if age > 58 else 0)
    want = max(want, 1.1) if age < 30 else want; out = np.zeros_like(x); got = []
    for nm in ("left", "right"):
        cl = target(f"expression/units/{kind}/eye-{nm}-closure") or target(f"expression/units/caucasian/eye-{nm}-closure"); op = target(f"expression/units/{kind}/eye-{nm}-opened-up") or target(f"expression/units/caucasian/eye-{nm}-opened-up")
        if cl is None or op is None: continue
        s = np.sign((x[cl[0], 0] * np.abs(cl[1][:, 1])).sum()); w = want + rg.uniform(-.2, .2)
        def extra(t):
            e = np.zeros_like(x); c = .15 * -t if t < 0 else -a0 * min(t, 1.); e[cl[0]] += cl[1] * c * K
            if t > 1: e[op[0]] += op[1] * (t - 1) * .6 * K
            return e
        def cover(t): h = lid(x + extra(t), p["f"], eyes["x"], eyes["f"], F, side, down_, s); return None if h is None else (ri - h) * 1e3
        lo, hi = -1., 2.5; c_lo, c_hi = cover(lo), cover(hi)
        if c_lo is None or c_hi is None: continue
        if c_hi >= w: t = hi
        elif c_lo <= w: t = lo
        else:
            for _ in range(9):
                t = (lo + hi) / 2; c = cover(t)
                if c is None: break
                lo, hi = (t, hi) if c > w else (lo, t)
        out += extra(t); got.append((round(cover(0.) or 0, 1), round(cover(t) or 0, 1)))
    if os.environ.get("LIDS"): print(look["name"], "upper lid over the iris, mm, before and after:", got, flush=True)
    return out


def corner_normals(x, f, n):
    g = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); o = np.zeros((n, 3))
    for j in range(3): np.add.at(o, f[:, j], g)
    return norm(o)


def faces(z, k, P, look):
    """v and n of form k, changed in place; P: the pieces as made, the body lifted (bake.lift)"""
    p = P[0]; from bake import carried, upright
    if "lifted" in p: return ""
    x = p["x"]; m = moved(p, look, p["face"]); m = m + awake(p, look, x + m, p["face"], P[1]); f = p["f"]; dn = corner_normals(x + m, f, len(x)) - corner_normals(x, f, len(x)); on = np.linalg.norm(m, axis=1) > 1e-6; near = np.flatnonzero(x[:, 1] > p["face"]["chin"][1] - .08)
    V, N, part = z[f"v{k}"], z[f"n{k}"], z[f"p{k}"]; t = cKDTree(x[near]); top = V[:, 1] > p["face"]["chin"][1] - .07
    for q in (0, 1):
        i = np.flatnonzero((part == q) & top)
        if not len(i): continue
        d, j = t.query(V[i], 4, workers=4); j = near[j]; w = 1 / np.maximum(d, 1e-5) ** 2; w /= w.sum(1, keepdims=True); fade = np.clip(1.6 - d[:, :1] / .025, 0, 1) if q else 1
        V[i] = V[i] + (m[j] * w[..., None]).sum(1) * fade
        if q == 0: N[i] = norm(N[i] + (dn[j] * w[..., None]).sum(1))
    z[f"v{k}"], z[f"n{k}"] = V, N
    return says(look)

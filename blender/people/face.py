"""What a face says, and how wide its jaw is; laid on the baked forms by touch.py, so that it can be changed without a new bake. The modeller's heads are as wide at the jaw as at the cheekbones and look all alike
tired: here every look gets a jaw of its own and one of a dozen expressions, never quite the same on both sides. Nothing opens the mouth: there is nothing behind the lips."""
import random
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


def corner_normals(x, f, n):
    g = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); o = np.zeros((n, 3))
    for j in range(3): np.add.at(o, f[:, j], g)
    return norm(o)


def faces(z, k, P, look):
    """v and n of form k, changed in place; P: the pieces as made, the body lifted (bake.lift)"""
    p = P[0]; from bake import carried, upright
    if "lifted" in p: return ""
    x = p["x"]; m = moved(p, look, p["face"]); f = p["f"]; dn = corner_normals(x + m, f, len(x)) - corner_normals(x, f, len(x)); on = np.linalg.norm(m, axis=1) > 1e-6; near = np.flatnonzero(x[:, 1] > p["face"]["chin"][1] - .08)
    V, N, part = z[f"v{k}"], z[f"n{k}"], z[f"p{k}"]; t = cKDTree(x[near]); top = V[:, 1] > p["face"]["chin"][1] - .07
    for q in (0, 1):
        i = np.flatnonzero((part == q) & top)
        if not len(i): continue
        d, j = t.query(V[i], 4, workers=4); j = near[j]; w = 1 / np.maximum(d, 1e-5) ** 2; w /= w.sum(1, keepdims=True); fade = np.clip(1.6 - d[:, :1] / .025, 0, 1) if q else 1
        V[i] = V[i] + (m[j] * w[..., None]).sum(1) * fade
        if q == 0: N[i] = norm(N[i] + (dn[j] * w[..., None]).sum(1))
    z[f"v{k}"], z[f"n{k}"] = V, N
    return says(look)

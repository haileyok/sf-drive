"""Bodies of all kinds from the CC0 base mesh and targets of MakeHuman (docs/CREDITS.md): sex, age, weight, muscles, height, features. Everything in the page's axes:
x to their right, y up, z where they look, metres, soles on y = 0."""
import glob, gzip, json, os
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree

RAW = os.path.expanduser("~/scratch-ref/sf-drive/raw/player/mpfb2/mpfb2-2.0.18/src/mpfb/data/")
WORK = os.path.expanduser("~/scratch-ref/sf-drive/work/people/")
BONES = "hips spine chest neck head clavL uarmL farmL handL clavR uarmR farmR handR thighL shinL footL toeL thighR shinR footR toeR bag tail spare".split()
BI = {n: i for i, n in enumerate(BONES)}
PARENT = dict(spine="hips", chest="spine", neck="chest", head="neck", bag="chest", tail="head", spare="hips", **{a + s: (b if b in ("chest", "hips") else b + s) for s in "LR" for a, b in (("clav", "chest"), ("uarm", "clav"), ("farm", "uarm"), ("hand", "farm"), ("thigh", "hips"), ("shin", "thigh"), ("foot", "shin"), ("toe", "foot"))})
norm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
TALL = 1.72


@lru_cache(None)
def base():
    """corners (dm, as in the file), faces as quads by group, texture places"""
    v, vt, fv, ft, grp, cur = [], [], [], [], [], None
    for l in open(RAW + "3dobjs/base.obj"):
        w = l.split()
        if not w: continue
        if w[0] == "v": v.append([float(x) for x in w[1:4]])
        elif w[0] == "vt": vt.append([float(x) for x in w[1:3]])
        elif w[0] == "g": cur = w[1]
        elif w[0] == "f": q = [x.split("/") for x in w[1:]]; q = q if len(q) == 4 else q + q[-1:]; fv.append([int(x[0]) - 1 for x in q]); ft.append([int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in q]); grp.append(cur)
    return dict(v=np.array(v), vt=np.array(vt), f=np.array(fv), ft=np.array(ft), g=np.array(grp))


@lru_cache(None)
def target(name):
    p = RAW + "targets/" + name + ".target.gz"; I, D = [], []
    if not os.path.exists(p): return None
    for l in gzip.open(p, "rt"):
        w = l.split()
        if len(w) == 4 and w[0][0] != "#": I.append(int(w[0])); D.append([float(x) for x in w[1:]])
    return np.array(I, int), np.array(D).reshape(-1, 3)


def mix(x, names):
    """0 .5 1 -> three names with their shares; beyond 1 the last one is carried on"""
    return [(names[0], 1 - 2 * x), (names[1], 2 * x)] if x < .5 else [(names[1], 2 - 2 * x), (names[2], 2 * x - 1)]


def macros(sex=.0, age=30, weight=.5, muscle=.5, height=.5, ideal=.5, race=(0, 0, 1), cup=.5, firm=.5):
    """sex 0 woman .. 1 man; age in years; race: shares of the features called african, asian, caucasian there"""
    a = min(1, max(0, (age - 25) / 65)); A = [("young", 1 - a), ("old", a)]; G = [("female", 1 - sex), ("male", sex)]; M = mix(muscle, ("minmuscle", "averagemuscle", "maxmuscle")); W = mix(weight, ("minweight", "averageweight", "maxweight")); o = []
    for g, wg in G:
        for y, wy in A:
            for r, wr in zip(("african", "asian", "caucasian"), race): o.append((f"macrodetails/{r}-{g}-{y}", wg * wy * wr))
            for m, wm in M:
                for w, ww in W:
                    k = wg * wy * wm * ww; b = f"{g}-{y}-{m}-{w}"; o.append((f"macrodetails/universal-{b}", k))
                    if height != .5: o.append((f"macrodetails/height/{b}-{'max' if height > .5 else 'min'}height", k * abs(height - .5) * 2))
                    if ideal != .5: o.append((f"macrodetails/proportions/{b}-{'ideal' if ideal > .5 else 'uncommon'}proportions", k * abs(ideal - .5) * 2))
                    if g == "female":
                        for c, wc in mix(cup, ("mincup", "averagecup", "maxcup")):
                            for f, wf in mix(firm, ("minfirmness", "averagefirmness", "maxfirmness")): o.append((f"breast/{b}-{c}-{f}", k * wc * wf))
    return [(n, w) for n, w in o if abs(w) > .004]


def shape(more=(), **k):
    """corners of the whole base mesh with its helpers, still in the file's axes and decimetres"""
    v = base()["v"].copy(); lost = []
    for n, w in macros(**k) + list(more):
        t = target(n)
        if t is None: lost.append(n); continue
        if len(t[0]): v[t[0]] += t[1] * w
    if [n for n in lost if not n.startswith("breast")]: print("no such target", lost[:6])
    return v


def page(v):
    """into the page's axes, metres"""
    return v * [-.1, .1, .1]


@lru_cache(None)
def joints_of():
    b = base(); return {g[6:]: np.unique(b["f"][b["g"] == g]) for g in set(b["g"]) if g.startswith("joint-")}


# the bones of the base mesh gathered into ours
GATHER = {"hips": "root pelvis.L pelvis.R spine05", "spine": "spine04 spine03", "chest": "spine02 spine01 breast.L breast.R", "neck": "neck01 neck02 neck03"}
for S in "LR": GATHER |= {"clav" + S: f"clavicle.{S} shoulder01.{S}", "uarm" + S: f"upperarm01.{S} upperarm02.{S}", "farm" + S: f"lowerarm01.{S} lowerarm02.{S}", "hand" + S: f"wrist.{S} metacarpal1.{S} metacarpal2.{S} metacarpal3.{S} metacarpal4.{S}", "thigh" + S: f"upperleg01.{S} upperleg02.{S}", "shin" + S: f"lowerleg01.{S} lowerleg02.{S}", "foot" + S: f"foot.{S}", "toe" + S: " ".join(f"toe{a}-{b}.{S}" for a in range(1, 6) for b in range(1, 4))}
FING = [f"finger{a}-{b}.{S}" for S in "LR" for a in range(1, 6) for b in range(1, 4)]


@lru_cache(None)
def weights():
    """(corners, 24 + 30 fingers)"""
    w = json.load(open(RAW + "rigs/standard/weights.default.json"))["weights"]; n = len(base()["v"]); W = np.zeros((n, 24 + len(FING))); to = {b: BI[k] for k, s in GATHER.items() for b in s.split()} | {b: 24 + i for i, b in enumerate(FING)}
    for b, l in w.items():
        k = to.get(b, BI["head"]); a = np.array(l).reshape(-1, 2); np.add.at(W[:, k], a[:, 0].astype(int), a[:, 1])
    s = W.sum(1); W[s > 0] /= s[s > 0][:, None]; return W


def joints(p):
    """places of our 24 bones and of the finger bones, from the corners p in the page's axes"""
    J = {k: p[i].mean(0) for k, i in joints_of().items()}; o = dict(hips=(J["pelvis"] * .4 + J["spine-4"] * .6), spine=J["spine-3"], chest=J["spine-2"] * .5 + J["spine-1"] * .5, neck=J["neck"], head=J["head"])
    o["hips"] = np.array([0, J["l-upper-leg"][1] + .06, J["pelvis"][2]])
    for S, s in (("L", "l"), ("R", "r")):
        q = lambda k: J[f"{s}-{k}"]; o |= {"clav" + S: q("clavicle"), "uarm" + S: q("shoulder"), "farm" + S: q("elbow"), "hand" + S: q("hand"), "thigh" + S: q("upper-leg"), "shin" + S: q("knee"), "foot" + S: q("ankle"), "toe" + S: q("foot-1")}
        for a in range(1, 6):
            for b in range(1, 5): o[f"finger{a}-{b}.{S}"] = q(f"finger-{a}-{b}")
    o["bag"] = o["chest"] + [0, .06, -.12]; o["tail"] = o["head"] + [0, .06, -.10]; o["spare"] = o["hips"] + [0, -.02, 0]; o["_top"] = J["head-2"]; return {k: np.asarray(x, float) for k, x in o.items()}


def turn(axis, deg):
    a = norm(np.asarray(axis, float)); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def between(a, b):
    a, b = norm(np.asarray(a, float)), norm(np.asarray(b, float)); c = np.cross(a, b); s = np.linalg.norm(c); return np.eye(3) if s < 1e-9 else turn(c, np.degrees(np.arctan2(s, a @ b)))


class Person:
    """a body in the resting pose of the crowd: arms hanging close to the body, fingers in a relaxed curve. v: all corners of the base mesh (helpers too), W: weights, J: joints"""
    def __init__(s, more=(), arm=11., fore=15., curl=1., stance=.105, **k):
        s.sex = k.get("sex", 0); v = shape(more, **k); body = np.unique(base()["f"][base()["g"] == "body"]); p = page(v); p[:, 1] -= p[body, 1].min(); high = p[body, 1].max(); s.scale = TALL / high; p *= s.scale; s.J0 = joints(p); s.v0 = p; s.W = weights(); J = s.J0; T = {}
        for S, d in (("L", -1), ("R", 1)):
            u = J["farm" + S] - J["uarm" + S]; f = J["hand" + S] - J["farm" + S]; a, e = np.radians(arm), np.radians(fore); du = np.array([d * np.sin(a), -np.cos(a), -.03]); R1 = between(u, du); df = np.array([d * np.sin(a * .55), -np.cos(e), np.sin(e)]); R2 = between(R1 @ f, df) @ R1
            c = (J["uarm" + S] - J["clav" + S]); T["clav" + S] = turn([0, 0, 1], d * 3.0)                # shoulders fall a little when the arms hang
            T["uarm" + S], T["farm" + S] = R1, R2; h = J[f"finger3-1.{S}"] - J["hand" + S]
            # the back of the hand looks outwards and a little to the front
            Rh = R2; side = norm(np.cross(J[f"finger2-1.{S}"] - J["hand" + S], J[f"finger5-1.{S}"] - J["hand" + S])); side *= np.sign((R2 @ side)[0]) * d; want = norm(np.array([d * 1., .0, .38])); ax = norm(R2 @ f); a0, a1 = R2 @ side, want; a0 = norm(a0 - ax * (a0 @ ax)); a1 = norm(a1 - ax * (a1 @ ax)); tw = np.degrees(np.arctan2(np.cross(a0, a1) @ ax, a0 @ a1)); s.twist = tw
            Rh = turn(ax, tw) @ R2; Rh = between(Rh @ h, norm(ax * 1.0 + np.array([0, -.35, .06]))) @ Rh; T["hand" + S] = Rh
            ac = -norm(np.cross(Rh @ h, Rh @ side))                                    # the axis round which the fingers close
            idx = norm(Rh @ (J[f"finger2-2.{S}"] - J[f"finger2-1.{S}"]))
            for q in range(1, 6):
                R = Rh
                if q == 1:                                                         # a hanging hand has its thumb beside the first finger, not away from it
                    th = norm(Rh @ (J[f"finger1-3.{S}"] - J[f"finger1-1.{S}"])); a = np.degrees(np.arccos(np.clip(th @ idx, -1, 1))); R = turn(np.cross(th, idx), max(a - 9, 0) * .95) @ Rh; R = turn(Rh @ side, -7 * d) @ R; T[f"finger1-1.{S}"] = R
                elif q != 3:                                                       # nor are its fingers spread
                    sn = norm(Rh @ side); flat = lambda c: norm(c - sn * (c @ sn)); d0, d3 = (flat(Rh @ (J[f"finger{x}-2.{S}"] - J[f"finger{x}-1.{S}"])) for x in (q, 3)); R = turn(sn, np.degrees(np.arctan2(np.cross(d0, d3) @ sn, d0 @ d3)) * (.80 if q < 5 else .70)) @ Rh
                for b in range(1, 4): bend = curl * ((0, 12, 14)[b - 1] if q == 1 else (9 + 4 * q, 16 + 4 * q, 12)[b - 1]); R = turn(ac if q > 1 else norm(ac * .6 + ax * .5 * d * 0), bend * 1.0) @ R; T[f"finger{q}-{b}.{S}"] = R
            s.close = ac; l = J["foot" + S] - J["thigh" + S]; goal = np.array([d * stance - J["thigh" + S][0], 0, l[2]]); goal[1] = -np.sqrt(l @ l - goal @ goal); T["thigh" + S] = T["shin" + S] = between(l, goal); out = J["toe" + S] - J["foot" + S]; yaw = np.degrees(np.arctan2(out[0] * d, out[2])); T["foot" + S] = T["toe" + S] = turn([0, 1, 0], d * (7 - yaw))
        par = dict(PARENT)
        for S in "LR":
            for q in range(1, 6):
                for b in range(1, 4): par[f"finger{q}-{b}.{S}"] = "hand" + S if b == 1 else f"finger{q}-{b - 1}.{S}"
        names = BONES + FING
        def posed(T):
            """corners and joints under the turns T"""
            done = {}; M = np.zeros((len(names), 3, 4))
            def at(n):
                if n in done: return done[n]
                if n not in par: done[n] = (T.get(n, np.eye(3)), J[n]); return done[n]
                Rp, op = at(par[n]); done[n] = (T.get(n, Rp if n[:4] != "clav" else np.eye(3)), op + Rp @ (J[n] - J[par[n]])); return done[n]
            for i, n in enumerate(names): R, o = at(n); M[i, :, :3] = R; M[i, :, 3] = o - R @ J[n]
            return np.einsum("nb,bij,nj->ni", s.W, M[:, :, :3], p) + s.W @ M[:, :, 3], done
        s.v, done = posed(T); s.J = {n: done[n][1] for n in names}; s.J["_top"] = done["head"][0] @ (J["_top"] - J["head"]) + done["head"][1]
        # the pose in which clothes are made: the legs as they rest, the arms still away from the body
        s.v0, d0 = posed({k: R for k, R in T.items() if k[:-1] in ("thigh", "shin", "foot", "toe")}); s.J0 = {n: d0[n][1] for n in names} | {"_top": s.J0["_top"]}
        for S in "LR":
            for q in range(1, 6): Rl, ol = done[f"finger{q}-3.{S}"]; s.J[f"finger{q}-4.{S}"] = ol + Rl @ (J[f"finger{q}-4.{S}"] - J[f"finger{q}-3.{S}"])
        low = s.v[body, 1].min(); s.v[:, 1] -= low; s.v0[:, 1] -= low; s.J0 = {n: q - [0, low, 0] for n, q in s.J0.items()}; k = TALL / s.v[body, 1].max(); s.v *= k; s.v0 = s.v0 * k; s.J0 = {n: q * k for n, q in s.J0.items()}; s.scale *= k; s.J = {n: (q - [0, low, 0]) * k for n, q in s.J.items()}; s.J["bag"], s.J["tail"], s.J["spare"] = s.J["chest"] + [0, .06, -.12], s.J["head"] + [0, .06, -.10], s.J["hips"] + [0, -.02, 0]
        W = s.W[:, :24].copy()
        for i, n in enumerate(FING): W[:, BI["hand" + n[-1]]] += s.W[:, 24 + i]
        s.W24 = W
        b = base(); s.f = b["f"][b["g"] == "body"]


def tris(q): return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def normals(v, f):
    n = np.zeros_like(v); c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], c)
    return norm(n)


if __name__ == "__main__":
    for n, k in dict(woman=dict(sex=0, age=33, muscle=.45), man=dict(sex=1, age=35, muscle=.55)).items():
        P = Person(**k); print(n, "scale %.3f" % P.scale); [print("  %-7s" % b, P.J[b].round(3)) for b in BONES]

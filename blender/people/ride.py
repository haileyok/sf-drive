"""People on bicycles: dressed standing (make.py), then lowered into the saddle in the simulation, so that every fold follows the bent hips, knees and elbows. Their resting pose is that of riding with both legs half way.
    py ride.py stand <name>      make them                       WORK/stand/<name>.pkl
    py ride.py sit <name>        into the saddle, fists closed    WORK/made/<name>.pkl
    py ride.py bake <name>       forms and pictures               WORK/baked/<name>/
    py ride.py look <name>       pictures of them on their bicycle"""
import copy, os, pickle, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
import gear, bake, make
from cloth3 import ZUP, Sheet, run, steady
from extras import solid
from forms import Wearer, smooth
from garments import Moving, above, evened
from mh import BI, BONES, FING, PARENT, WORK, Person, norm, normals, tris, turn
from looks import MOODS, TYPES
from riders import RIDERS
from saddle import NAMES, Rider, bike, contacts, go
from things import band, on

line = lambda n: next(l for l in RIDERS if l["name"] == n)


def person(L):
    T = next(t for t in TYPES if t["name"] == L["body"]); return Wearer(Person(more=tuple(T.get("more", ())) + MOODS[L.get("mood", "calm")] + tuple(L.get("face", ())), **(T["body"] | L.get("as", {}))))


def stand(name):
    """as for the pavement; what the simulation had is remembered, and the collars are put in order while they are upright"""
    L = line(name); plain = make.finished
    def finished(w, q, g): sim = (len(q["x"]), q["f"].copy()); q = plain(w, q, g); q["sim"], q["fit"] = sim, g["fit"]; q["free"] = g.get("free", False); return q
    make.finished = finished; old = WORK + f"made/{name}.pkl"; d = make.make(L | dict(things=tuple(t for t in L.get("things", ()) if t["what"] != "ankle"))); make.finished = plain; d["look"] = L; P = bake.unsilled([p for p in d["pieces"] if len(p["f"])]); J = d["J"]
    for i in reversed(range(len(P))):
        q = P[i]; ov = bake.worn_over(P, i)
        if ov: q["x"] = bake.tuck(q["x"], ov, .0022, free=bake.bare(q["W"]) if q["part"] == 0 else None, arm=bake.limb(q["W"])); q["n"] = normals(q["x"], q["f"]); [q.pop(k, None) for k in ("_kd", "_kt", "_out")]
    bake.rolled(P, J); bake.calm(P, J); bake.settled(P, J); bake.outside(P, J); bake.hidden(P); d["pieces"] = P; [p.pop(k, None) for p in P for k in ("_kd", "_kt", "_out", "cap")]
    os.makedirs(WORK + "stand", exist_ok=True); pickle.dump(d, open(WORK + f"stand/{name}.pkl", "wb")); os.remove(old); return d


# ------------------------------------------------------------------ into the saddle

def seat(w, L):
    """the rider and their turns and places in the resting pose of riding"""
    k = L["ride"]; C = contacts(k["bike"], k["size"]); r = Rider(w.P, C, **{a: b for a, b in k.items() if a not in ("bike", "size")}); return r, *r.at_rest


def between_(m, t):
    """matrices of the bones on the way from standing (0) to sitting (1), as Moving.at has them"""
    G = {}
    for i, b in enumerate(m.names):
        R1, _ = m.M[i]; a = np.arccos(np.clip((np.trace(R1) - 1) / 2, -1, 1)); ax = np.array([R1[2, 1] - R1[1, 2], R1[0, 2] - R1[2, 0], R1[1, 0] - R1[0, 1]]); R = np.eye(3) if a < 1e-4 else turn(ax, np.degrees(a) * t); j = m.J0[b]; o = j * (1 - t) + m.J1[b] * t if b not in PARENT else G[PARENT[b]][1] + G[PARENT[b]][0] @ (j - m.J0[PARENT[b]]); G[b] = (R, o)
    return np.stack([np.c_[G[b][0], G[b][1] - G[b][0] @ m.J0[b]] for b in m.names])


class Bound:
    """corners that belong to a cloth but were not in the simulation: they keep their place against its nearest triangle, or, farther away, against the bones, moved as much as the cloth near them"""
    def __init__(s, x, W, X0, f, WX):
        c = X0[f].mean(1); s.x, s.W, s.X0, s.f, s.WX = x, W, X0, f, WX; own = lambda p, w: np.c_[p, .15 * np.stack([w[:, [BI[b + S] for b in B if b + S in BI]].sum(1) for S in "LR" for B in (("uarm", "farm", "hand"), ("thigh", "shin", "foot"))], 1)]; d, i = cKDTree(own(c, WX[f].mean(1))).query(own(x, W), 12, workers=8);          # the lining of a sleeve that hangs beside the trunk belongs to the sleeve
        a, b, c_ = (X0[f[i, k]] for k in range(3)); n = norm(np.cross(b - a, c_ - a)); p = x[:, None] - a; h = (p * n).sum(-1); q = p - n * h[..., None]; u, v = b - a, c_ - a; uu, vv, uv, qu, qv = (u * u).sum(-1), (v * v).sum(-1), (u * v).sum(-1), (q * u).sum(-1), (q * v).sum(-1); D = np.maximum(uu * vv - uv * uv, 1e-16); s1, s2 = (vv * qu - uv * qv) / D, (uu * qv - uv * qu) / D; out = np.maximum(np.maximum(-s1, -s2), np.maximum(s1 + s2 - 1, 0)); k = np.argmin(np.abs(h) + .006 * np.maximum(out, 0) + .2 * d, 1); r = np.arange(len(x)); s.t, s.h, s.b = i[r, k], h[r, k], np.clip(np.stack([1 - s1 - s2, s1, s2], -1)[r, k], -1.5, 2.5); s.far = np.abs(s.h) + .010 * np.maximum(out[r, k], 0); e, s.near = cKDTree(own(X0, WX)).query(own(x, W), 40, workers=8); s.w = np.exp(-(e / np.maximum(e[:, 9:10] * 1.3, .012)) ** 2) + 1e-6; s.w /= s.w.sum(1, keepdims=True)

    def to(s, M, X1):
        """near the cloth: with its triangle. A collar or band farther off: turned and moved as the piece of cloth next to it as a whole, so that it stays smooth"""
        f = s.f[s.t]; N = normals(X1, s.f); a = (X1[f] * s.b[..., None]).sum(1) + norm((N[f] * np.clip(s.b, 0, 1)[..., None]).sum(1)) * s.h[:, None]; P, Q = s.X0[s.near], X1[s.near]; p0, q0 = ((V * s.w[..., None]).sum(1) for V in (P, Q)); n0 = normals(s.X0, s.f)[s.near]; n1 = N[s.near]; H = np.einsum("nk,nki,nkj->nij", s.w, Q - q0[:, None], P - p0[:, None]) + 2e-4 * np.einsum("nk,nki,nkj->nij", s.w, n1, n0); U, _, V = np.linalg.svd(H); D = np.ones((len(H), 3)); D[:, 2] = np.sign(np.linalg.det(U @ V)); R = (U * D[:, None]) @ V; b = q0 + np.einsum("nij,nj->ni", R, s.x - p0); k = smooth(.0055, .0025, s.far)[:, None]; return a * k + b * (1 - k)


ahead = lambda T, x: np.einsum("nij,nj->ni", T[:, :, :3], x) + T[:, :, 3]


def cloth(w2, q, inner, mats, J, T, steps=130):
    """one garment on its way into the saddle"""
    t0 = time.time(); n, f = q["sim"]; x0, W, A, fit = q["x"][:n], q["W"][:n], q["A"][:n], q["fit"]; low = q["part"] == 4; hands = w2.hand["L"] + w2.hand["R"] > .35; arms = w2.W[:, [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]].sum(1) > .3; sl = fit.get("sleeve", 0)
    m = Moving(w2, arms if low else hands, inner, (("farmL", "handL"), ("farmR", "handR")) if sl > 1.2 else ()); e = f[:, [0, 1]]; h = np.median(np.linalg.norm(x0[e[:, 0]] - x0[e[:, 1]], axis=1)); g = Sheet(x0, f, h); g.keep = .30
    hold = np.zeros(n); y = A[:, 5]; tight = fit.get("cling", 26 if q["paint"][0] == "lycra" and not low else 22 if q["paint"][0] == "lycra" else 0); hold[:] = tight * (1 - .85 * smooth(.15, .42, 1 - evened(W, f, n, 30).reshape(n, -1).max(1)))          # stretch cloth follows the skin, but over a joint it finds its own way
    if low: hold = np.maximum(hold, 40 * smooth(fit.get("waist", 1.02) - .05, fit.get("waist", 1.02) - .02, y))
    else: hold = np.maximum(hold, 40 * smooth(T - .05, T - .015, y) * (A[:, 2] == 0) * (np.hypot(A[:, 4], A[:, 6] - J["neck"][2]) < .13))
    if fit.get("cuffed") and sl > 1.2: hold = np.maximum(hold, 10 * (A[:, 2] > 0) * (A[:, 1] > (sl - .14) * .27))
    if fit.get("band"): hold = np.maximum(hold, 9 * (A[:, 2] == 0) * (y < fit["hem"] + .05))
    if q.get("cinch"): S, at = q["cinch"]; c = g.r[g.e].mean(1); on_ = (np.abs(A[g.e, 5].mean(1) - at) < .03) & (A[g.e[:, 0], 2] == (3 if S == "L" else 4)); g.el = np.where(on_, g.el * (.70 + .30 * np.abs(norm(g.r[g.e[:, 1]] - g.r[g.e[:, 0]])[:, 1])), g.el); hold = np.maximum(hold, 14 * (np.abs(y - at) < .03) * (A[:, 2] == (3 if S == "L" else 4)))
    act = np.flatnonzero(g.used); k2 = (hold[act] ** 2)[:, None]; kw = dict(weight=fit.get("weight", .4 if low else .2), thick=fit.get("thick", .003), mu=fit.get("mu", .35), own=True, press=1., slack=.99, give=fit.get("give", 0), rate=.3); bend = fit.get("bend", 2e-5); Wa = evened(W, f, n, 70); Wc = Wa[act]; X_ = ahead(np.tensordot(Wa, between_(m, 1.), 1), x0); k_ = np.linalg.norm(X_[g.e[:, 0]] - X_[g.e[:, 1]], axis=1) / np.maximum(np.linalg.norm(x0[g.e[:, 0]] - x0[g.e[:, 1]], axis=1), 1e-6); g.el = g.el * (1 - (.95 if tight else .60) * np.clip(1 - k_, 0, .6) + .35 * np.clip(k_ - 1, 0, .4)); now = [np.tensordot(Wc, between_(m, 0.), 1)] * 2          # over a joint the cloth bends in a wide curve, not at one line
    def way(s): now[0] = now[1]; now[1] = np.tensordot(Wc, between_(m, float(smooth(0, 1, (s + 1) / steps))), 1); return m.at(float(smooth(0, 1, (s + 1) / steps)))
    base_ = [100.]          # on the way every place is led a little, afterwards hardly: loose cloth blew up into fingers
    def pull(x, s): return np.clip((ahead(now[1], x0[act]) @ ZUP.T - x) * np.maximum(k2, base_[0]), -400, 400)
    def along(x, s): a, b = now; x = np.linalg.solve(a[:, :, :3], (x @ ZUP - a[:, :, 3])[..., None])[..., 0]; return ahead(b, x) @ ZUP.T
    run(g, way, steps, bend * 6, sub=18, wind=pull, carry=along, **(kw | dict(mu=.06, give=0))); base_[0] = 9.; run(g, m.at(1), 46, bend * 2.5, sub=20, damp=.86, wind=pull, **(kw | dict(rate=.10, mu=.12))); run(g, m.at(1), 14, bend, sub=34, damp=.8, wind=pull, **(kw | dict(rate=.05)))
    if os.environ.get("RAW"): np.savez(WORK + "sat_" + q["kind"] + ".npz", x=g.x, f=f)
    if inner:
        was = g.x.copy(); above(g, inner, kw["thick"] * .8, .034, 10); far = lambda x: np.linalg.norm(x[g.e[:, 0]] - x[g.e[:, 1]], axis=1); torn = np.zeros(n); k = far(g.x) > 1.45 * np.maximum(far(was), g.el * .8); np.maximum.at(torn, g.e[k].ravel(), 1.)
        if k.any(): torn = np.clip(evened(torn, f, n, 12) * 6, 0, 1)[:, None]; g.x = was * torn + g.x * (1 - torn); print("      %d edges would have been torn" % k.sum())          # in the fold of the lap cloth lies on cloth: what cannot be lifted without tearing stays, the bake puts the inner one below it
    if os.environ.get("RAW"): np.savez(WORK + "sat2_" + q["kind"] + ".npz", x=g.x, f=f)
    e = np.linalg.norm(g.x[g.e[:, 0]] - g.x[g.e[:, 1]], axis=1) / g.el; print("   %s: %d corners, %.0f s, edges %.2f .. %.2f, moves %.0f mm/s" % (q["kind"], n, time.time() - t0, *np.percentile(e, (1, 99)), 1e3 * np.linalg.norm(g.v, axis=1).mean()), flush=True); return g.x


def sit(name):
    t0 = time.time(); L = line(name); d = pickle.load(open(WORK + f"stand/{name}.pkl", "rb")); P = d["pieces"]; w = person(L); r, T, Q = seat(w, L); J = w.P.J; full = r.matrices(T, Q); M = full[:24]; V = go(full, w.P.W, w.P.v); Jr = {b: Q[b] for b in BONES}; print("  ", name, "saddle %+.0f mm, lean %.0f, elbows %.0f, thigh and shin from %s to %s" % (r.slide / r.C["k"] * 1e3, r.lean, r.arm, *r.range.tolist()), flush=True)
    P2 = copy.copy(w.P); P2.v0, P2.v, P2.J0, P2.J = w.P.v, V, dict(J), Jr; w2 = copy.copy(w); w2.P = P2; an = next((t for t in L.get("things", ()) if t["what"] == "ankle"), None)
    inner, done = [], []; T_ = d["wearer"]["J"]["neck"][1]
    for p in P:
        if p["part"] == 5 and p["kind"] not in ("straps", "plain"): x = go(M, p["W"], p["x"]); inner.append(dict(x=x, n=normals(x, p["f"]), x0=p["x"], n0=p["n"], x1=x, n1=normals(x, p["f"]))); p["to"] = x
        elif p["kind"] == "skin": p["to"] = V; p["lifted"] = (T["head"], Q["head"], J["head"])
        elif "sim" in p:
            if an and p["part"] == 4: p["cinch"] = (an.get("side", "R"), an.get("at", .155))
            n, f = p["sim"]; X0 = p["x"][:n].copy(); X1 = cloth(w2, p, inner, M, d["wearer"]["J"], T_); n0, n1 = normals(X0, f), normals(X1, f); inner.append(dict(x=X1, n=n1, x0=X0, n0=n0, x1=X1, n1=n1)); done.append((p, X0, X1, f)); y = np.empty_like(p["x"]); y[:n] = X1
            if len(y) > n: y[n:] = Bound(p["x"][n:], p["W"][n:], X0, f, p["W"][:n]).to(M, X1)
            p["to"] = y
            if len(y) > n:                                                       # what is turned in at the neck stays behind the collar
                o = dict(p, x=y, n=normals(y, p["f"])); i = np.flatnonzero((p["A"][:, 2] == 8) & (y[:, 1] > Jr["neck"][1] - .08) & (np.linalg.norm(y - Jr["neck"], axis=1) < .16))
                if len(i) > 20: bake.behind(o, i, .002); p["to"] = o["x"]
    pack = [p for p in P if p["part"] == 6 and p["kind"] in ("crate", "pack")]
    for p in P:
        if "to" in p: continue
        own = [q for q in done if q[0]["part"] == p["part"]]
        if own and p["kind"] in ("lining", "sill", "plain"): q, X0, X1, f = own[-1]; p["to"] = Bound(p["x"], p["W"], X0, f, q["W"][:len(X0)]).to(M, X1)
        elif p["kind"] == "straps" and p["part"] == 6: p["to"] = laid(p, done, M)
        else: p["to"] = go(M, p["W"], p["x"])
    for p in P: p["x"] = p.pop("to"); p["n"] = normals(p["x"], p["f"]); [p.pop(k, None) for k in ("x0", "n0", "x1", "n1", "_kd", "_kt", "_out")]; p.pop("sim", None); p.pop("fit", None)
    for p in P:
        if p["part"] in (2, 3, 4) and p["kind"] != "plain": under(p, [q for q in P if q["part"] == 6], M)
        if p["part"] in (0, 2, 3, 4): onto(p, r)
    if an: P.append(clip_(next(p for p in P if p["part"] == 4 and p["kind"] not in ("plain", "lining")), Jr, **{k: v for k, v in an.items() if k != "what"}))
    d["pieces"], d["J"], d["size"] = P, Jr | {"_top": Q["head"] + T["head"] @ (J["_top"] - J["head"])}, L["ride"]["size"]; d["rest"] = (T, Q); pickle.dump(d, open(WORK + f"made/{name}.pkl", "wb")); print("  ", name, "sits after %.0f s" % (time.time() - t0), flush=True)


def laid(p, done, M):
    """straps go with the cloth below them, but do not take its folds"""
    X0, X1, W = np.vstack([q[1] for q in done if q[0]["part"] != 4]), np.vstack([q[2] for q in done if q[0]["part"] != 4]), np.vstack([q[0]["W"][:len(q[1])] for q in done if q[0]["part"] != 4]); x = go(M, p["W"], p["x"]); d, i = cKDTree(X0).query(p["x"], 10, workers=8); D = (X1[i] - go(M, W[i].reshape(-1, 24), X0[i].reshape(-1, 3)).reshape(-1, 10, 3)).mean(1) * smooth(.05, .02, d[:, :1]); k = 6; m = len(x) // k * k
    if m == len(x) and p["paint"][1].get("strap"):
        s = D.reshape(-1, k, 3).mean(1); c = p["x"].reshape(-1, k, 3).mean(1); cut = np.flatnonzero(np.linalg.norm(np.diff(c, axis=0), axis=1) > .06) + 1; D = np.repeat(np.vstack([gaussian_filter1d(a, 4, axis=0, mode="nearest") for a in np.split(s, cut)]), k, 0)
    x = x + D
    if m == len(x) and p["paint"][1].get("strap"):                               # where the cloth bulges higher than the strap, the strap goes over it
        S = []
        for q in done:
            if q[0]["part"] != 4: t = (q[0]["A"][q[3], 2] == 0).all(1); S += [(bake.Scene(q[2], q[3][z]), far) for z, far in ((t, .045), (~t, .020)) if z.any()]          # a sleeve is no hill to climb, but its pleats are
        c = x.reshape(-1, k, 3).mean(1); parts = np.split(np.arange(len(c)), cut); n = normals(x, p["f"]).reshape(-1, k, 3).mean(1)
        for i in parts: n[i] = norm(gaussian_filter1d(n[i], 3, axis=0, mode="nearest"))
        N = np.repeat(n, k, 0); high = np.zeros(len(x))
        for s, far in S: r = s.hit(x + N * far, -N, far); high = np.maximum(high, np.where(r[0] >= 0, far - r[3] + .0015, 0))
        h = np.minimum(high.reshape(-1, k).max(1), .034)
        for i in parts: h[i] = gaussian_filter1d(maximum_filter1d(h[i], 7, mode="nearest"), 1.6, mode="nearest")
        x = x + N * np.repeat(h, k)[:, None]; print("      straps go up to %.0f mm over bulging cloth" % (h.max() * 1e3))
    return x


def under(p, over, M):
    """cloth gives way to a strap or a bag that presses on it: in a few steps, each of them smooth, so that it is pressed down as a whole. What bulges far over the strap stays above it"""
    x = p["x"]; e = p["f"]; out = norm(evened(p["n"], e, len(x), 30))
    for q in over:
        X = q["x"]; S = bake.Scene(X, q["f"]); k = np.flatnonzero(cKDTree(X).query(x, workers=8)[0] < .06)
        if not len(k): continue
        for i in range(7):
            m = out[k]; r = S.hit(x[k] - m * .030, m, .060); deep = np.where(r[0] >= 0, .030 - r[3] + .0025, 0); deep = np.maximum(deep, 0) * smooth(.034, .024, deep); D = np.zeros(len(x)); D[k] = deep
            if deep.max() < 5e-4: break
            x = x - out * (evened(D, e, len(x), 14 - 2 * i) * (1.5 if i < 4 else 1.))[:, None]
    p["x"], p["n"] = x, normals(x, p["f"])


def onto(p, r):
    """flesh and cloth lie on the saddle, not in it"""
    C = r.C; up = C["post"] * r.slide; a, b = C["rear"] + up, C["front"] + up; x = p["x"]; t = (x[:, 2] - a[2]) / (b[2] - a[2]); top = a[1] + (b[1] - a[1]) * np.clip(t, 0, 1); half = np.interp(t, [0, .25, .55, 1], [C["wide"] / 2, C["wide"] / 2, .036, .020]); deep = top - x[:, 1]; k = smooth(half + .012, half - .004, np.abs(x[:, 0])) * smooth(-.06, .02, t) * smooth(1.06, .98, t) * (deep > 0) * (deep < .075); x = x.copy(); x[:, 1] += np.maximum(deep, 0) * .96 * k; p["x"] = x; p["n"] = normals(x, p["f"])


def clip_(q, J, side="R", colour=(.62, .66, .10), at=.155, wide=.030, **k):
    """the band round the trousers, over the cloth"""
    A, x = q["A"], q["x"]; m = (A[:, 2] == (4 if side == "R" else 3)) & (np.abs(A[:, 5] - at) < wide * .6); y = x[m]; ax = norm(J["foot" + side] - J["shin" + side]); c = y.mean(0); u = norm(np.cross(ax, [0, 0, 1.])); v = np.cross(ax, u); h = (y - c) @ ax; p, z = (y - c) @ u, (y - c) @ v; a = np.arctan2(z, p); r = np.hypot(p, z); N = 40; t = np.arange(N) / N * 2 * np.pi; R = np.array([np.percentile(r[np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) < .25], 80) for b in t]); R = gaussian_filter1d(R, 1.5, mode="wrap") + .0012; t = np.r_[t, t[:1] + 2 * np.pi]; R = np.r_[R, R[:1]]; n = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v; W = np.tile(q["W"][m].mean(0), (N + 1, 1)); X, f, W = band(c + n * R[:, None], n, wide, .0026, W); b = solid([(X, f, W)], "straps", 6); b["paint"] = ("plain", dict(colour=colour, rough=.5)); return b


# ------------------------------------------------------------------ to the game's files

def moment(r, bind, p, **k):
    """matrices of the 24 bones for a phase of the cranks, against the resting pose of riding"""
    T, Q = r.pose(p, **k); return against(T, Q, bind)


def against(T, Q, bind): T0, Q0 = bind; return np.stack([np.c_[T[b] @ T0[b].T, Q[b] - T[b] @ T0[b].T @ Q0[b]] for b in BONES])


def baked(name):
    L = line(name); w = person(L); r, T, Q = seat(w, L); I = np.tile(np.c_[np.eye(3), np.zeros(3)], (24, 1, 1)); ms = [I] + [moment(r, (T, Q), a * np.pi) for a in (.5, 1.5, 0., 1.)]; bake.poses = lambda J: ms; nothing = lambda *a: None; bake.rolled = bake.calm = bake.settled = bake.outside = bake.hidden = nothing; bake.cage = lambda P, J: []; bake.cells = lambda C, A, pic, size: [A[0][A[1][0]], np.array([[0, 1, 2]]), A[2][A[1][0]], A[3][A[1][0]], A[4][:1]]      # nobody sees them from so far that they need the coarsest form
    bake.main(name)


def look(name):
    """on the bicycle, at one phase of the cranks"""
    import view, quick
    view.LOOKS = RIDERS; L = line(name); w = person(L); r, T, Q = seat(w, L); k = 1 / r.C["k"]; out = WORK + "look/"; V, F = bike(L["ride"]["bike"]); up = r.C["post"] * r.slide * k; s = [np.array(a) * k for a in (r.C["rear"], r.C["front"])]; on_ = (V[:, 1] > min(s[0][1], s[1][1]) - .07) & (V[:, 1] < max(s[0][1], s[1][1]) + .02) & (V[:, 2] > s[0][2] - .03) & (V[:, 2] < s[1][2] + .03) & (np.abs(V[:, 0]) < .12); V = V + up * on_[:, None]
    B = view.Baked.__new__(view.Baked); f = F; v = V[f].reshape(-1, 3); B.v, B.f, B.n = v, np.arange(len(v)).reshape(-1, 3), np.repeat(norm(np.cross(v[1::3] - v[::3], v[2::3] - v[::3])), 3, 0); B.f = B.f[:, ::-1] if False else B.f; B.u, B.p = np.full((len(v), 2), .5), np.full(len(v), 8); o = np.ones((4, 4, 3)); B.pic = dict(colour=o * [.035, .04, .05], tint=o * 0, bump=o * [.5, .5, .4], hollow=o); B.pal = np.full((9, 3), .5); B.look = L; ps = []
    def at(p, form=0): b = view.Baked(name, form); z = np.load(WORK + f"baked/{name}/baked.npz"); W = z[f"w{form}"]; M = moment(r, (T, Q), p); b.v, b.n = go(M, W, b.v, b.n); b.v = b.v * k; b.pal = np.vstack([b.pal, [[.5] * 3]]); return b
    a = at(np.pi * .55); hz = r.C["hands"][0]["at"] * k; hd = a.v[a.p == 1].mean(0)
    for i, (e, t, fv, z) in enumerate((((4.3, 1.35, 1.0), (0, .86, 0), 25, (760, 800)), ((1.5, 1.35, 4.2), (0, .86, 0), 25, (560, 800)), ((-2.9, 1.7, -3.3), (0, .86, 0), 25, (640, 800)), (tuple(hd + [.9, .15, 1.1]), tuple(hd + [0, -.10, 0]), 26, (640, 800)))): view.show(out + f"r{i}{name}.png", [(a, (0, 0), 0), (B, (0, 0), 0)], e, t, fv, z); ps.append(out + f"r{i}{name}.png")
    quick.row(ps, out + f"rider_{name}.png")


if __name__ == "__main__":
    what = dict(stand=stand, sit=sit, bake=baked, look=look)
    for n in sys.argv[2:]:
        for a in sys.argv[1].split("+"): what[a](n)

"""Cloth that hangs below the hips moves with bones, not with a simulation. Here its weights are corrected in the real moves until nothing of what is worn below comes through it."""
import json
import numpy as np
from scipy.spatial import cKDTree
from forms import smooth
from mh import BI, WORK, norm
from looks import TYPES

FOLDER = WORK + "build_3"


def matrices(L, every=2):
    M = json.load(open(FOLDER + "/moves.json")); a = np.memmap(FOLDER + "/" + M["file"], "<f2", "r").reshape(M["bodies"], M["moments"], 24, 3, 4); T = next(t for t in TYPES if t["name"] == L["body"]); b = a[[t["name"] for t in TYPES].index(L["body"])]; walk = L.get("clips", {}).get("walk") or ("walk_m" if T["body"]["sex"] > .5 else "walk_w"); o = []
    for k in dict.fromkeys([walk, "walk_w" if T["body"]["sex"] < .5 else "walk_m"]): c = M["clips"][k]; o.append(np.array(b[c["first"]:c["first"] + c["moments"]:every], float))
    return np.concatenate(o)


def go(m, x, W): T = np.tensordot(W, m, 1); return np.einsum("nij,nj->ni", T[:, :, :3], x) + T[:, :, 3]


def fitted(w, L, q, under, gap=.004, rounds=14):
    """q: a piece with x, n, f, W; under: pieces worn below (x, n, W). Moves weight from the hips to the thigh of that side, or to the bone between, where something comes through"""
    from garments import evened
    top = w.J["thighL"][1]
    if q["x"][:, 1].min() > w.crotch - .02: return q
    arm = q["W"][:, [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]].sum(1); on = np.flatnonzero((q["x"][:, 1] < top + .03) & (arm < .3)); U = [], [], []
    for u in under:
        k = np.flatnonzero((u["x"][:, 1] < top + .10) & (u["x"][:, 1] > q["x"][:, 1].min() - .12) & (u["W"][:, [BI[a + S] for a in ("uarm", "farm", "hand") for S in "LR"]].sum(1) < .3)); _, i = np.unique(np.round(u["x"][k] / .007).astype(int), axis=0, return_index=True); k = k[i]; U[0].append(u["x"][k]); U[1].append(u["n"][k]); U[2].append(u["W"][k])
    ux, un, uw = (np.vstack(a) for a in U); M = matrices(L); H, Sp = BI["hips"], BI["spare"]; own = np.where(q["x"][on, 0] < 0, BI["thighL"], BI["thighR"]); W = q["W"].copy(); x = q["x"][on]; r0 = None; log = []; keep = smooth(top + .03, top - .06, q["x"][:, 1])[:, None]
    P = [(go(m, ux, uw), norm(np.einsum("nij,nj->ni", np.tensordot(uw, m, 1)[:, :, :3], un))) for m in M]; T = [cKDTree(p) for p, _ in P]; rest = cKDTree(ux).query(x); g0 = ((x - ux[rest[1]]) * un[rest[1]]).sum(1); want = np.minimum(np.maximum(g0, .0), gap)
    best_W, best = W.copy(), np.full(len(on), 1.)
    for r in range(rounds):
        deep = np.zeros(len(on)); add = np.zeros(len(on)); to = own.copy()
        for m, (p, n), t in zip(M, P, T):
            y = go(m, x, W[on]); d, i = t.query(y, workers=8); g = ((y - p[i]) * n[i]).sum(1); beside = np.sqrt(np.maximum(d * d - g * g, 0)); e = np.where((d < .10) & (beside < .011), want - g, 0); k = np.flatnonzero(e > np.maximum(deep, 5e-4))
            if not len(k): continue
            z = lambda b: (np.einsum("nij,nj->ni", m[b][:, :, :3], x[k]) + m[b][:, :, 3] - y[k]); ni = n[i[k]]; a, b = (z(own[k]) * ni).sum(1), (z(np.full(len(k), Sp)) * ni).sum(1); most = np.maximum(a, b); s = np.where(most > 1e-3, np.clip(e[k] / np.maximum(most, 1e-3), 0, .30), 0); deep[k] = e[k]; add[k] = s; to[k] = np.where(a > b, own[k], Sp)
        ok = deep < best - 1e-4; best[ok] = deep[ok]; best_W[on[ok]] = W[on[ok]]; log.append((round(float(best.max()) * 1000), round(float((best > .003).mean()) * 100, 1)))
        if best.max() < .002 or r == rounds - 1: break
        W = best_W.copy(); V = W[on]; j = np.arange(len(on)); have = 1 - V[j, to]; s = np.where(deep > .001, np.minimum(add, have), 0) * (.6 if r % 2 else 1.); k = np.where(have > 1e-6, 1 - s / np.maximum(have, 1e-6), 1); V *= k[:, None]; V[j, to] += s; W2 = W.copy(); W2[on] = V; W2 = evened(W2, q["f"], len(W), 1 + r % 3); W = W * (1 - keep) + W2 * keep
    W = best_W * (1 - keep) + evened(best_W, q["f"], len(W), 1) * keep
    print("      in the step: %s mm, %% of its lower part: %s" % (" ".join(str(a) for a, _ in log), " ".join(str(b) for _, b in log)), flush=True); return q | dict(W=W / W.sum(1)[:, None])

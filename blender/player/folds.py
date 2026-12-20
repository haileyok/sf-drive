"""Small folds that a worn garment keeps, as height (mm) drawn into the flat pieces: crossing ones at the elbows, pull lines at the armpits, gathers over the
   waistband, heaps over cuffs and hems, whiskers at the hips, lines behind the knees. Large folds come from the hung cloth (clothes.py), these are finer than it can hold."""
import numpy as np
import texel as T
from cloth import norm

smooth = T.smooth


def ridges(psi, along, seed, sharp=4.2, gaps=.45):
    """sharp crests at whole numbers of psi, flat between; each crest comes and goes on its way (along: about 1 per piece of it)"""
    r = np.random.default_rng(seed).normal(0, 1, 8192); i = np.round(psi).astype(np.int64); x = along + i * 37.73; k = np.floor(x).astype(np.int64); f = x - k; f = f * f * (3 - 2 * f); a = r[k % 8192] * (1 - f) + r[(k + 1) % 8192] * f; own = r[(i * 131 + 7) % 8192]
    return np.exp(-(np.abs(psi - i) * sharp) ** 1.35) * np.clip(gaps + .55 * a + .25 * own, 0, 1.35)


def joint(P, M, a, b, c, seed, high, reach, lam, back=.25):
    """round an elbow or a knee b between a and c: narrow crossing folds where it closes, wide weak ones outside"""
    u1, u2 = norm(b - a), norm(c - b); f = norm(u2 - u1); q = P - b; s = np.where((q * (u1 + u2)).sum(-1) < 0, (q * u1).sum(-1), (q * u2).sum(-1)); ax = norm(u1 + u2); r = q - (q * ax).sum(-1, keepdims=True) * ax; r /= np.maximum(np.linalg.norm(r, axis=-1), 1e-6)[..., None]
    side = np.cross(ax, f); phi = np.arctan2((r * side).sum(-1), (r * f).sum(-1)); shut = (1 + np.cos(phi)) / 2; w = T.fbm(P, M, 26, 2, seed) * 7; l = lam * (1 + 1.1 * (1 - shut)); out = 0
    for k, slant in enumerate((17, -17, 4)): out = out + ridges((s + slant * phi + w * (1 if k else -1)) / l + .31 * k, phi * 1.5 + s * .01, seed + 11 * k) * (.8, .8, .6)[k]
    return high * out * (back + (1 - back) * shut ** 1.3) * np.exp(-(s / reach) ** 2)


def add(panels, J, G, seed=5):
    """J: joints by name (m)"""
    j = {k: v * 1e3 for k, v in J.items()}; Jk = G["jacket"][2]; names = [str(n) for n in Jk["names"]]; one, pan, x = Jk["one"], Jk["pan"], Jk["x"] * 1e3; pit = {}
    for s in "LR":                                                      # the lowest point of the seam between sleeve and body
        sl, bd = names.index("S" + s), [names.index(n) for n in ("B", "F" + s)]; a = np.zeros(len(x), bool); a[one[pan == sl]] = True; b = np.zeros(len(x), bool); b[one[np.isin(pan, bd)]] = True; q = x[a & b]; pit[s] = q[np.argmin(q[:, 2])]
    band = x[pan == names.index("W")][:, 2].max() - 12; print("armpits", {k: v.round(0) for k, v in pit.items()}, "band %.0f" % band)
    for (g, pn), p in panels.items():
        if g not in ("jacket", "jeans", "tee") or not hasattr(p, "P") or "flap" in pn or "pock" in pn: continue
        P, M = p.P.astype(np.float32), p.m2.astype(bool); h = np.zeros(P.shape[:2]); z = P[..., 2]
        if g == "jacket" and pn[0] == "S":
            s = pn[1]; h += joint(P, M, j["uarm" + s], j["farm" + s], j["hand" + s], seed, 3.6, 62, 15); u = norm(j["hand" + s] - j["farm" + s]); t = ((P - j["hand" + s]) * u).sum(-1); q = P - j["hand" + s] - t[..., None] * u; phi = np.arctan2(q[..., 1], q[..., 0]); w = T.fbm(P, M, 24, 2, seed + 3) * 8
            for k, sl in enumerate((13, -13)): h += 2.5 * ridges((t + sl * phi + w) / (17 + 3 * k), phi * 1.6, seed + 40 + k) * smooth(-118, -40, t) * .8
        if g == "jacket" and pn in ("SL", "SR", "FL", "FR", "B"):
            for s in "LR":
                a = pit[s]; sg = 1 if s == "L" else -1
                if pn[-1] in "LR" and pn[-1] != s: continue
                d = P - a; out = d[..., 0] * sg; r = np.hypot(np.hypot(d[..., 0], d[..., 2]), d[..., 1] * .5); th = np.arctan2(d[..., 2], np.abs(out) + .3 * np.abs(d[..., 1])) + .12 * T.fbm(P, M, 30, 2, seed + 60)
                h += 3.6 * ridges(th / .34 + .2, r / 42, seed + 61 + (pn[0] == "S") * 9, 3.6) * smooth(6, 34, r) * np.exp(-(r / 105) ** 2)
        if g == "jacket" and pn in ("FL", "FR", "B"):
            t = z - band; arc = np.arctan2(P[..., 0], -P[..., 1]) * 150; w = T.fbm(P, M, 32, 2, seed + 70)
            h += 2.4 * ridges((arc + 9 * w) / 21, t / 40, seed + 71) * np.exp(-np.maximum(t, 0) / 34) + 3.6 * ridges((t + 11 * w + 6) / 27, arc / 46, seed + 72, 3.4, .30) * smooth(4, 20, t) * np.exp(-(np.maximum(t, 0) / 84) ** 2)
            h += 1.6 * ridges((t * .5 + arc * .35 * np.sign(P[..., 0]) + 16 * w) / 38, (arc + t) / 60, seed + 73, 3.2, .05) * smooth(70, 130, t) * smooth(330, 240, t)            # a few long soft ones across the back and the front
        if g == "jeans" and pn != "band":
            s = pn[1]; h += joint(P, M, j["thigh" + s], j["shin" + s], j["foot" + s], seed + 90, 3.2, 74, 19, .30); w = T.fbm(P, M, 30, 2, seed + 91) * 9; c = j["foot" + s]; phi = np.arctan2(P[..., 0] - c[0], P[..., 1] - c[1])
            for k, sl in enumerate((15, -15, 3)): h += 3.0 * ridges((z + sl * phi + w) / (21 + 3 * k), phi * 1.3, seed + 92 + k) * smooth(205, 95, z) * .8
            d = P - np.array([0, 0, 795.]); r = np.hypot(d[..., 0], d[..., 2]); th = np.arctan2(d[..., 2], np.abs(d[..., 0])) + .10 * T.fbm(P, M, 34, 2, seed + 95); h += (2.2 if pn[0] == "F" else 1.8) * ridges(th / .27, r / 55, seed + 96, 3.6) * smooth(18, 60, r) * np.exp(-(r / 125) ** 2)
        if g == "tee": t = z - 835; arc = np.arctan2(P[..., 0], -P[..., 1]) * 150; h += 1.6 * ridges((arc + 12 * T.fbm(P, M, 36, 2, seed + 80) + t * .12) / 34, t / 70, seed + 81, 3.) * smooth(190, 60, t)
        p.fold = np.where(M, h, 0).astype(np.float32); p.h += p.fold

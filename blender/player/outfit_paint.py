"""What is drawn on the clothes in the flat pattern: seams, thread, pockets, wear, dye, dirt. Used by outfit.py."""
import numpy as np
from scipy.ndimage import gaussian_filter
from cloth import curve, within, norm
from texel import smooth, fbm, raster, grow, normals
import texel as T
import outfit as O

L_ = np.array
#            garment, panel, u, v, size
BUTTONS = [("jacket", "FR", -.004, z, 1.) for z in (1.290, 1.222, 1.154, 1.086, 1.018, .950)] + [("jacket", "W", .962, -.021, 1.), ("jacket", "flapL", .130, 1.218, .9), ("jacket", "flapR", -.130, 1.218, .9), ("jacket", "CL", -.092, -.025, .9), ("jacket", "CR", -.092, -.025, .9)]


def shoe_uv(u): return np.stack([u[:, 0] * .62 + .01, np.where(u[:, 1] >= 1., .25 + (u[:, 1] - 1) / .23 * .075, u[:, 1] * .24 + .005)], 1)


def fine(p, size, octaves, seed, stretch=(1, 1), gain=.5):
    P = np.stack([p.X * 1e3 / stretch[0], p.Y * 1e3 / stretch[1], np.full(p.X.shape, seed * 7.7)], -1).astype(np.float32); return fbm(P, np.ones(p.X.shape, bool), size, octaves, seed, gain)


def seg(p, line, side=0, **k): O.seam(p, line, side, **k)


def draw(panels, E, P_, G):
    J, Q, Te = (lambda a: panels["jacket", a]), (lambda a: panels["jeans", a]), (lambda a: panels["tee", a]); e = lambda pn, ed: E("jacket", pn, ed); q = lambda pn, ed: E("jeans", pn, ed)
    # ---- jacket
    B = J("B"); fell = dict(rows=(1.6, 7.4), width=9.2, high=.85)
    for k in "RL": seg(B, e("B", "arm" + k), seed=3, **fell); seg(B, e("B", "sh" + k), seed=5, **fell); seg(B, e("B", "side" + k), seed=7, **fell)
    yb = curve([(-.206, 1.272), (-.10, 1.279), (0, 1.281), (.10, 1.279), (.206, 1.272)]); seg(B, yb, 1, seed=11, **fell)
    for s in (1, -1): seg(B, curve([(s * .098, 1.279), (s * .088, 1.13), (s * .064, .905)]), -s, seed=13 + s, **fell)
    seg(B, np.vstack([e("B", "hemR"), e("B", "hemL")[1:]]), seed=17, rows=(None,), width=2, high=.5, wear=.35)
    for pn, s in (("FL", 1), ("FR", -1)):
        F = J(pn); seg(F, e(pn, "arm"), seed=21 + s, **fell); seg(F, e(pn, "front"), edge=True, rows=(1.8,), width=2.6, high=.5, seed=23 + s, wear=.7); seg(F, L_([(s * .026, .905), (s * .026, 1.32)]), 0, rows=(0,), width=1.0, high=.2, seed=25 + s, wear=.25)
        seg(F, curve([(s * .018, 1.262), (s * .20, 1.260)]), 1, seed=27 + s, **fell); seg(F, curve([(s * .092, 1.226), (s * .086, 1.08), (s * .062, .905)]), -s, seed=31 + s, **fell); seg(F, curve([(s * .168, 1.226), (s * .160, 1.08), (s * .128, .905)]), s, seed=33 + s, **fell)
        seg(F, e(pn, "side"), rows=(None,), width=2, high=.4, seed=35 + s, wear=.35); seg(F, e(pn, "sh"), rows=(None,), width=2, high=.4, seed=37 + s, wear=.35)
        w = L_([(s * .170, .935), (s * .190, .945), (s * .168, 1.075), (s * .148, 1.065), (s * .170, .935)]); [seg(F, w[i:i + 2], s * (1 if i < 4 else 1), rows=(2.0,), width=6, high=.7, seed=41 + i, wear=.6) for i in range(4)]; D, A, Z = O.near_line(F, w[1:3], .003); F.h -= 1.6 * np.exp(-(D / .7) ** 2); F.dirt += .9 * np.exp(-(D / .6) ** 2)
        D, A, Z = O.near_line(F, L_([(s * .078, 1.2), (s * .182, 1.2)]), .02)
        # the pocket under the flap shows as two rows of thread and a worn edge
        for x in (.082, .178): seg(F, L_([(s * x, 1.215), (s * x, 1.135)]), 0, rows=(0,), width=.8, high=.15, seed=47, wear=.2)
        seg(F, L_([(s * .082, 1.135), (s * .130, 1.120), (s * .178, 1.135)]), 0, rows=(0, 5.5), width=.8, high=.15, seed=49, wear=.2)
        for z in (1.290, 1.222, 1.154, 1.086, 1.018, .950):                    # button holes on her left, puckers round the buttons
            r = np.hypot((F.X - s * .004) * 1e3, (F.Y - z) * 1e3); F.wear += .15 * np.exp(-((r - 10) / 2.) ** 2); F.h += .35 * np.exp(-((r - 10.) / 1.6) ** 2)
            if s > 0: d = np.hypot(np.maximum(np.abs((F.X - .004) * 1e3) - 9, 0), (F.Y - z) * 1e3); F.thread = np.maximum(F.thread, np.clip(1.25 - np.abs(d - 1.15), 0, 1) * .75); F.dirt += .9 * (d < .45)
    for k, s in (("L", -1), ("R", 1)):                                          # sleeves: seam down the back of the arm, u away from the front
        S_ = J("S" + k); seg(S_, curve([(-s * .088, -.030), (-s * .098, -.16), (-s * .088, -.30), (-s * .070, -.48)]), 0, seed=51 + s, **fell); seg(S_, e("S" + k, "ur" if s > 0 else "ul"), rows=(None,), width=2, high=.5, seed=55, wear=.3); seg(S_, e("S" + k, "bot"), rows=(None,), width=2, high=.5, seed=57, wear=.4, rope=1.); [seg(S_, e("S" + k, c), rows=(None,), width=2.5, high=.4, seed=59, wear=.3, rope=.9) for c in ("capr", "capl")]
        C = J("C" + k); seg(C, e("C" + k, "top"), rows=(1.8,), width=3, high=.6, seed=61); seg(C, e("C" + k, "end"), edge=True, rows=(2.0,), width=2.8, high=.5, seed=63, wear=1.); [seg(C, e("C" + k, c), edge=True, rows=(2.0,), width=2.4, high=.4, seed=65, wear=.7) for c in "rl"]
    W = J("W"); w = G["jacket"][2]["uv"][G["jacket"][2]["pan"] == list(G["jacket"][2]["names"]).index("W")]; a, b = w[:, 0].min(), w[:, 0].max(); seg(W, L_([(a, 0), (b, 0)]), rows=(1.9,), width=3, high=.6, seed=71); seg(W, L_([(a, -.042), (b, -.042)]), edge=True, rows=(2.,), width=2.8, high=.5, seed=73, wear=1.); [seg(W, L_([(x, 0), (x, -.042)]), edge=True, rows=(2.,), width=2.4, high=.4, seed=75, wear=.7) for x in (a, b)]
    for x in (.30, .36, b - .30, b - .36): seg(W, L_([(x, 0), (x, -.042)]), 0, rows=(0,), width=.8, high=.2, seed=77, wear=.3)
    K = J("K"); [seg(K, e("K", c), edge=True, rows=(1.8, 8.), width=2.6, high=.5, seed=81 + i, wear=1.) for i, c in enumerate(("p0", "out", "p1"))]
    for pn, s in (("flapL", 1), ("flapR", -1)):
        F = J(pn); P = L_(P_["jacket", pn][1] + P_["jacket", pn][1][:1]); [seg(F, P[i:i + 2], edge=True, rows=(1.8, 7.) if i else (1.8, 7.4), width=2.6, high=.5, seed=91 + i, wear=.9) for i in range(5)]
        d = np.hypot((F.X - s * .130) * 1e3, np.maximum(np.abs((F.Y - 1.218) * 1e3) - 7, 0)); F.thread = np.maximum(F.thread, np.clip(1.25 - np.abs(d - 1.15), 0, 1) * .75)
    # ---- jeans
    fj = dict(rows=(1.6, 7.2), width=8.8, high=.8)
    for k, s in (("L", 1), ("R", -1)):
        F, Bk = Q("F" + k), Q("B" + k); sf = -s                                   # front left is mirrored: its middle front is at u < 0
        seg(F, q("F" + k, "inseam"), seed=101, **fj); seg(Bk, q("B" + k, "rise"), seed=103, **fj); seg(Bk, q("B" + k, "inseam"), rows=(None,), width=2, high=.4, seed=105, wear=.4)
        for a_, pp in ((F, "F"), (Bk, "B")):
            seg(a_, q(pp + k, "side"), rows=(None,), width=5, high=.55, seed=107, wear=.75, rope=1.0); D, A, Z = O.near_line(a_, q(pp + k, "hem"), .03); wv = O.noise1(A + D * .8, 9, 109); a_.h += .9 * smooth(15, 13.5, D) * (D < 900) * (1 + .35 * wv); O.stitch(a_, D, A, 13., 111); a_.wear += (.9 * np.exp(-(D / 2.2) ** 2) + .45 * smooth(16, 12, D) * np.clip(.5 + wv, 0, 1.3)) * (D < 900)
        seg(F, curve([(sf * .118, .968), (sf * .100, .925), (sf * .052, .900), (sf * .006, .893)]), 0, rows=(1.6, 7.2), width=8.8, high=.6, seed=113, wear=.6); D, A, Z = O.near_line(F, curve([(sf * .118, .968), (sf * .100, .925), (sf * .052, .900), (sf * .006, .893)]), .004); F.h -= 1.2 * np.exp(-(D / .7) ** 2); F.dirt += .8 * np.exp(-(D / .6) ** 2)
        if k == "L": seg(F, curve([(sf * .190, .968), (sf * .190, .86), (sf * .200, .82), (sf * .232, .800)]), 0, rows=(0, 5.6), width=1, high=.2, seed=115, wear=.35)
        seg(Bk, curve([(s * -.0, .915), (s * -.12, .896), (s * -.250, .872)]) * [-1, 1] if False else curve([(s * .0, .915), (s * .12, .898), (s * .250, .872)]), 0, seed=117, **fj)
        F = Q("pock" + k); P = L_(P_["jeans", "pock" + k][1]); P = np.vstack([P, P[:1]]); [seg(F, P[i:i + 2], edge=True, rows=(1.6, 7.) if i else (1.6, 13.), width=2.6, high=.5, seed=121 + i, wear=.85) for i in range(5)]; c = P[:-1].mean(0)
        seg(F, curve([c + [-.052, .012], c + [-.02, -.004], c + [0, .010], c + [.02, -.004], c + [.052, .012]]), 0, rows=(0, 5.), width=.8, high=.1, seed=131, wear=.12)
    b = Q("band"); w = G["jeans"][2]["uv"][G["jeans"][2]["pan"] == list(G["jeans"][2]["names"]).index("band")][:, 0]; seg(b, L_([(0, 0), (w.max(), 0)]), rows=(1.8,), width=3, seed=133); seg(b, L_([(0, .04), (w.max(), .04)]), edge=True, rows=(1.8,), width=3, seed=135)
    # ---- jersey: ribbed neck band, twin rows at the hem
    for pn in "FB":
        p = Te(pn); n = np.vstack([E("tee", pn, "neckR")[::-1], E("tee", pn, "neckL")[::-1][1:]]) if E("tee", pn, "neckR")[0, 0] == 0 else np.vstack([E("tee", pn, "neckR"), E("tee", pn, "neckL")]); D, A, Z = O.near_line(p, n, .03); on = smooth(18.5, 17., D); p.h += on * (.7 + .28 * np.sin(A * 2 * np.pi / 1.9)) - .7 * np.exp(-((D - 18) / 1.0) ** 2); p.dirt += .35 * np.exp(-((D - 18) / .8) ** 2)
        for r in (20.5, 23.): O.stitch(p, D, A, r, 141, long=2.4, gap=.5, thick=.22, high=.16, draw=.25)
        h = np.vstack([E("tee", pn, "hemR"), E("tee", pn, "hemL")]); h = h[np.argsort(h[:, 0])]; D, A, Z = O.near_line(p, h, .04); p.h += .35 * smooth(23, 22, D)
        for r in (19., 22.5): O.stitch(p, D, A, r, 143, long=2.4, gap=.5, thick=.22, high=.16, draw=.45)
        p.h += .5 * O.noise1(A, 11, 145) * smooth(26, 14, D) * (D < 900)


def ramp(t, cols):
    x = np.linspace(0, 1, len(cols)); return np.stack([np.interp(t, x, [c[k] for c in cols]) for k in range(3)], -1).astype(np.float32)


def colour(p, g, st):
    """linear colour of the dyed cloth"""
    P = p.P * 1e-3; x, y, z = P[..., 0], P[..., 1], P[..., 2]; c1, c2 = p.cv[..., 0], p.cv[..., 1]; fold = np.clip(c1 / 38, -1, 1); big = np.clip(c2 / 14, -1, 1); seed = sum(map(ord, "".join(p.key))) % 97
    slub = fine(p, 1.5, 2, seed, (1, 55)) * .5 + fine(p, 5., 2, seed + 1, (1, 40)) * .4; blot = fine(p, 38, 4, seed + 2); weft = fine(p, 1.6, 1, seed + 3, (45, 1))
    if g == "tee":
        w = 1 + .035 * blot + .05 * fine(p, 2.2, 2, seed, (1, 6)) - .10 * np.clip(-fold, 0, 1); c = L_(st["color"], np.float32)[None, None] * w[..., None] if False else np.asarray(st["color"], np.float32)[None, None] * w[..., None]; c = c * (1 - .30 * np.clip(p.dirt, 0, 1))[..., None]; return np.where(p.thread[..., None] > 0, c * (1 - .12 * p.thread[..., None]), c)
    w = st["base"] + .075 * slub + .035 * blot + .016 * weft + .24 * np.clip(fold, 0, 1) + .16 * np.clip(big, 0, 1) - .13 * np.clip(-fold, 0, 1) - .07 * np.clip(-big, 0, 1) + st.get("wear", .19) * np.clip(p.wear, 0, 1.6)
    if getattr(p, 'fold', None) is not None: w += .10 * np.clip(p.fold / 3.2, 0, 1) * (1 + .5 * slub)                 # the crests of small folds rub off first
    if g == "jeans" and "band" not in p.key: w += st.get("fade", .2) * (smooth(.50, .62, z) * smooth(.88, .76, z) * smooth(.02, -.05, y) + .9 * np.exp(-((z - .455) / .055) ** 2) * smooth(.0, -.05, y) + .55 * np.exp(-((z - .80) / .055) ** 2) * smooth(.05, .10, y)) * (1 + .22 * blot)
    if g == "jacket": w += st.get("fade", .12) * (smooth(1.27, 1.37, z) + .8 * np.exp(-((z - 1.07) / .06) ** 2) * smooth(.03, .06, y) * (p.key[1][0] == "S")) * (1 + .22 * blot)
    c = ramp(np.clip(w, 0, 1), st["dye"]) * (1 - .55 * np.clip(p.dirt, 0, 1))[..., None]; th = np.asarray(st["thread"], np.float32) * (1 + .22 * fine(p, 14, 2, seed + 5))[..., None] * (1 - .25 * np.clip(p.wear, 0, 1))[..., None]; a = p.thread[..., None]; return c * (1 - a) + th * a


def shoe_paint(p, D, su, sky):
    """white canvas trainers that have been worn: rubber sole with a groove, leather at the toe, the laces and the heel. Also how much of the woven
    tile shows (canvas and laces all, leather a quarter, the stitching, eyelets and rubber none)"""
    s, f, part = D["s"], D["f"], D["part"]; uv = shoe_uv(su); q = np.c_[s * 1e3, D["n"], sky(D["x"], D["n"].astype(float), 64, reach=.25), part, su[:, 1]]; A = np.zeros((p.h_, p.w, q.shape[1]), np.float32); M = np.zeros((p.h_, p.w), bool); raster(((uv[f] + p.off) * p.k - [p.x0, p.y0]) / [p.w, p.h_], q[f].astype(np.float32), p.h_, p.w, A, M); grow(A, M, 14); A = A[::-1]
    X, Y, Z, ao, pt, v = A[..., 0], A[..., 1], A[..., 2], A[..., 6], np.round(A[..., 7]), A[..., 8]; L = float(D["len"]) * 1e3; y = Y / L; P = A[..., :3].copy(); on = np.ones(M.shape, bool); n1, n2, n3 = fbm(P, on, 22, 4, 3), fbm(P, on, 4, 3, 5), fbm(P, on, 1.3, 2, 7); h = np.zeros(M.shape, np.float32); C = np.zeros(M.shape + (3,), np.float32)
    line = lambda d, w=.5: np.exp(-(d / w) ** 2); col = lambda *a: np.array(a, np.float32); WV = np.where(pt == 0, 0., 1.).astype(np.float32)
    # sole
    so = pt == 0; g = np.clip((14 - Z) / 14, 0, 1); C[so] = (col(.60, .57, .49) * (1 + .05 * n2 - .10 * np.clip(n1, 0, 1) - .30 * g ** 1.5 * np.clip(.7 + n1, 0, 1.3))[..., None])[so]; groove = line(v - .328, .010) * so; C *= (1 - .45 * groove)[..., None]; h -= .5 * groove; tex = ((np.abs((v * 160) % 1 - .5) < .25) & so & (v > .345) & (v < .43)); h += .10 * tex; stripe = so & (v > .375) & (v < .398); C[stripe] = col(.055, .10, .085) * (1 + .15 * n2[stripe])[:, None]; C[so & (Z < 1.5)] = col(.16, .14, .11)
    # upper
    up = pt == 1; rim = (.90 - v) * 1e3 * .24; cv = np.sin((X * .8 + Y) * 2.2) * np.sin((Y * .8 - X) * 2.2 + Z * 2.); C[up] = (col(.64, .62, .57) * (1 + .03 * n2 + .03 * n3)[..., None])[up]; h += np.where(up, .06 * cv, 0)
    toe = y - .800 + .00022 * X * X * .4 * 0 + .045 * (X / 45) ** 2; heel = np.maximum(.17 - y + .0010 * (Z - 50), -1); stay = np.where((y > .30) & (y < .735), 15 - rim, -99)
    def piece(d, c, thick, seed):                                # d in mm inside the piece
        nonlocal C, h
        m = up & (d > 0); gr = T.fbm(P, on, .9, 2, seed); C[m] = (c * (1 + .06 * n1 + .05 * gr)[..., None])[m]; h[up] += (thick * smooth(-.2, .8, d) - .5 * line(d + .5, .5))[up]; ph = ((X + Y + Z) / 3.0) % 1; st = up & (np.abs(d - 2.) < .45) & (ph > .22); C[st] = C[st] * .3 + col(.60, .57, .50) * .7; h -= .25 * line(d - 2., .9) * up; h += np.where(st, .25, 0); h += np.where(m, .05 * gr, 0)
        WV[m] = .25; WV[st] = 0
    piece(toe * L * 1.0, col(.50, .47, .41), .9, 31); piece(heel * L, col(.050, .095, .080), .9, 33); piece(stay, col(.52, .49, .43), .8, 35); piece(np.where((y < .06) & (Z > 60), (.06 - y) * L, -9), col(.44, .41, .35), .8, 37)
    cr = np.exp(-((y - .735) / .045) ** 2) * up; h += cr * 1.0 * np.sin((Y + 4 * n1) * 2 * np.pi / 7.5) * np.clip(.6 + n1, 0, 1.4); C *= (1 - .10 * cr * np.clip(-np.sin((Y + 4 * n1) * 2 * np.pi / 7.5), 0, 1))[..., None]
    ins = up & (v > .955); C[ins] = (col(.20, .20, .20) * (1 + .1 * n3)[..., None])[ins]
    for i in range(6):                                           # eyelets
        yy = (.655 - .052 * i) * L
        d = np.hypot(rim - 6.5, Y - yy); e = up & (d < 3.4); C[e] = np.where((d[e] < 1.7)[:, None], col(.03, .03, .03), col(.30, .29, .27)); h += np.where(up, .7 * line(d - 2.5, .6), 0); WV[e] = 0
    to = pt == 2; C[to] = (col(.62, .60, .55) * (1 + .04 * n2)[..., None])[to]; h += np.where(to, .07 * cv, 0); la = pt == 3; a, b = np.meshgrid(np.arange(M.shape[1]), np.arange(M.shape[0])); wv = np.sin(a * .9 + b * .9) * np.sin(a * .9 - b * .9); C[la] = (col(.70, .68, .62) * (1 + .10 * wv + .05 * n2)[..., None])[la]; h += np.where(la, .10 * wv, 0)
    dirt = np.clip(.55 * smooth(34, 20, Z) * up * np.clip(.35 + n1 * 1.3, 0, 1) + .35 * smooth(.86, 1.0, y) * np.clip(.2 + n1 + n2 * .6, 0, 1) + .12 * np.clip(n1, 0, 1) + .30 * so * np.clip(n1 + .1, 0, 1), 0, .8)[..., None]; C = C * (1 - dirt) + col(.17, .145, .11) * dirt
    k = p.k / 1e3; h = gaussian_filter(h, .5); hx, hy = np.gradient(h, axis=1) * k, np.gradient(h, axis=0) * k; l = np.sqrt(hx * hx + hy * hy + 1); cav = np.clip(1 + (h - gaussian_filter(h, 3 * k)) * .35, .5, 1.0); C *= cav[..., None] ** .6; return C, -hx / l, -hy / l, ao * cav, WV

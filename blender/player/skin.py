"""Skin of the head: maps in ICT's own texture space, drawn from what skin consists of (melanin, blood, pores, lines), nothing painted from photos.
   skin.py <person> [size]  ->  WORK/<person>_skin_{face,back}_{c,n,m}.png
   c: colour (sRGB). n: normal in the basis of the corner's tangent (x, y in red and green). m: roughness, cavity, thickness, wetness."""
import sys, os, time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
import texel as T
from texel import smooth

L68 = [1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608, 3272, 4088, 3443, 268, 493, 1914, 2044, 1401, 3615, 4240, 4114, 2734, 2509, 978, 4527, 4942, 4857, 1140, 2075, 1147, 4269, 3360, 1507, 1542, 1537, 1528, 1518, 1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695, 2081, 0, 4275, 6200, 6213, 6346, 6461, 5518, 5957, 5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966]
FACE, BACK = (0, 9230), (9230, 11144)


def tangents(v, f, u, n):
    t, c, k = T.tri(f); uv = u[c, k]; e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]; a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]; r = np.where(abs(r) < 1e-14, 1e-14, r); d = (e1 * b[:, 1:2] - e2 * a[:, 1:2]) / r[:, None]
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-20)[:, None]; g = np.zeros_like(v)
    for j in range(3): np.add.at(g, t[:, j], d)
    g -= n * (g * n).sum(1)[:, None]; s = np.zeros(len(v)); sg = np.sign(r)
    for j in range(3): np.add.at(s, t[:, j], sg)
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-20)[:, None], np.where(s < 0, -1., 1.)


def spline(p, closed=True, n=12):
    m = len(p); out = []
    for i in range(m if closed else m - 1):
        g = (lambda j: p[j % m]) if closed else (lambda j: p[min(max(j, 0), m - 1)])
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        for t in np.arange(n) / n: out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed: out.append(p[-1])
    return np.array(out)


def signed(poly, S, box):
    """distance to a closed line in texels, inside positive; only within the box (texture space), far outside elsewhere"""
    from scipy.ndimage import distance_transform_edt as edt
    from PIL import ImageDraw
    im = Image.new("L", (S, S)); ImageDraw.Draw(im).polygon([(x * S, (1 - y) * S) for x, y in poly], fill=1); a = np.asarray(im).astype(bool)
    x0, x1, y0, y1 = int(box[0] * S), int(box[1] * S), int((1 - box[3]) * S), int((1 - box[2]) * S); q = a[y0:y1, x0:x1]
    out = np.full((S, S), -1e3, np.float32); out[y0:y1, x0:x1] = edt(q) - edt(~q); return out


class Sheet:
    """one texture sheet: place, normal, tangent and any numbers of the corners in every texel"""
    def __init__(s, S, v, f, u, extra):
        n = T.normals(v, f); tg, sg = tangents(v, f, u, n); t, c, k = T.tri(f); uv = u[c, k]
        val = np.concatenate([v * 1e3, n, tg, sg[:, None]] + [e.reshape(len(v), -1) for e in extra], 1)[t].astype(np.float32)
        A = np.zeros((S, S, val.shape[2]), np.float32); M = np.zeros((S, S), bool); T.raster(uv.astype(np.float64), val, S, S, A, M)
        s.S, s.M, s.P, s.N, s.Tg, s.sg, s.X = S, M, A[..., :3], A[..., 3:6], A[..., 6:9], np.where(A[..., 9] < 0, -1., 1.).astype(np.float32), A[..., 10:]
        s.B = np.cross(s.N, s.Tg) * s.sg[..., None]
        gx, gy = np.gradient(s.P, axis=1), -np.gradient(s.P, axis=0); s.du, s.dv = gx, gy
        s.mm = float(np.median(np.linalg.norm(gx[M], axis=1)))
        s.inside = binary_erosion(M, iterations=max(3, S // 400))                       # away from the borders, where the steps between texels are nonsense

    def normal(s, h):
        """h in mm -> x, y of the bent normal in the corner's basis"""
        hx, hy = np.gradient(h, axis=1), -np.gradient(h, axis=0)
        r = np.cross(s.dv, s.N); q = np.cross(s.N, s.du); d = (s.du * r).sum(-1); d = np.where(abs(d) < 1e-9, 1e-9, d)
        g = (r * hx[..., None] + q * hy[..., None]) / d[..., None]; l = np.linalg.norm(g, axis=-1); g *= (np.minimum(l, 1.2) / np.maximum(l, 1e-9))[..., None]
        k = s.N - g; k /= np.maximum(np.linalg.norm(k, axis=-1), 1e-9)[..., None]; x, y = (k * s.Tg).sum(-1), (k * s.B).sum(-1)
        x[~s.M] = y[~s.M] = 0; return x, y


def ball(P, c, r): return np.exp(-((P - np.asarray(c, np.float32)) ** 2).sum(-1) / (r * r))


def dress(sheet, P0, l, face, u68):
    """all maps of one sheet. l: the 68 points in mm"""
    s = sheet; S, M, P, N = s.S, s.M, s.P, s.N; ao, thick = s.X[..., 0], s.X[..., 1]; seed = P0["skin"]["seed"]; z = np.zeros((S, S), np.float32); t0 = time.time()
    mid = lambda a, b, k=.5: l[a] * (1 - k) + l[b] * k
    # regions
    nose = np.maximum(ball(P, l[30], 13), np.maximum(ball(P, l[31], 8), ball(P, l[35], 8))); bridge = np.maximum(ball(P, l[28], 11), ball(P, l[27], 11))
    ckl, ckr = mid(3, 31, .55) + [0, 0, 9], mid(13, 35, .55) + [0, 0, 9]; cheek = np.maximum(ball(P, ckl, 25), ball(P, ckr, 25))
    apple = np.maximum(ball(P, mid(41, 31, .5) + [-7, 0, -6], 13), ball(P, mid(46, 35, .5) + [7, 0, -6], 13))
    brow_mid = (l[21] + l[22]) / 2; fore = ball((P - brow_mid) * [.62, .8, 1], [0, 6, 33], 26); chin = ball(P, l[8] + [0, -5, 14], 15)
    earc = [P0["ear"][0], P0["ear"][1]]; ear = np.maximum(ball(P, earc[0], 27), ball(P, earc[1], 27)) ** .5; ear = smooth(.45, .8, ear)
    neck = smooth(l[8][2] - 2, l[8][2] - 26, P[..., 2]); lidL, lidR = l[36:42].mean(0), l[42:48].mean(0)
    lid = np.maximum(ball((P - lidL) * [.8, 1, 1.15], 0, 14.5), ball((P - lidR) * [.8, 1, 1.15], 0, 14.5)); under = np.maximum(ball(P, lidL + [1, 0, -13], 10), ball(P, lidR + [-1, 0, -13], 10))
    lips = wet = z.copy(); mouth = z.copy(); lash = z.copy(); wat = z.copy()
    if face:
        px = lambda q: q * S
        box = lambda q, r: (q[:, 0].min() - r, q[:, 0].max() + r, q[:, 1].min() - r, q[:, 1].max() + r)
        out = spline(u68[48:60]); wob = T.fbm(P, M, 3.0, 3, seed + 40) * .55 / s.mm; dl = signed(out, S, box(out, .06)) + wob; lips = smooth(-.7 / s.mm, .9 / s.mm, dl).astype(np.float32)
        inn = spline(u68[60:68]); wet = smooth(-1.6 / s.mm, .6 / s.mm, signed(inn, S, box(inn, .05))).astype(np.float32); mouth = np.exp(-np.maximum(-dl * s.mm, 0) / 7) * (1 - lips)
        for e in (u68[36:42], u68[42:48]):
            q = spline(e); d = signed(q, S, box(q, .05)) * s.mm; wat = np.maximum(wat, smooth(-.9, .3, d)); lash = np.maximum(lash, np.exp(-((d + .8) / 1.1) ** 2))
    hair = P0["hairline"](P, l); top = smooth(-7, 9, hair + 5 * T.fbm(P, M, 5, 3, seed + 91))            # 1 where the scalp is
    # relief in mm
    big = T.fbm(P, M, 11, 3, seed) * .055 + T.fbm(P, M, 3.6, 3, seed + 5) * .022
    dens = T.fbm(P, M, 16, 2, seed + 9)
    pore = np.clip(.95 * nose + .55 * bridge + .72 * cheek + .55 * apple + .45 * fore + .55 * chin + .10, 0, 1) * (1 - lips) * (1 - .92 * lid) * (1 - .85 * ear) * (1 - .55 * neck) * (1 + .5 * dens)
    F1, F2, R = T.cells(P, M, 1.25, seed + 1); r = .13 + .20 * R * (.55 + .8 * pore); p1 = (1 - smooth(r * .35, r * 1.5, F1)) * (.35 + .65 * R); del F2
    f1, f2, q = T.cells(P, M, .8, seed + 2); r = .08 + .09 * q; p2 = (1 - smooth(r * .3, r * 1.5, f1)) * .55; line = np.exp(-((f2 - f1) / .11) ** 2)
    a1, a2, _ = T.cells(P, M, 2.1, seed + 3); line2 = np.exp(-((a2 - a1) / .16) ** 2)
    pits = np.maximum(p1, p2) * pore; body = 1 - np.clip(pore, 0, 1)
    h = big - .085 * pits - (.013 + .012 * body) * line * (1 - lips) - .011 * line2 * (1 - lips) * (.4 + body)
    # lines that a face of that age has: brow, below the eyes, neck
    way = (P[..., 2] - brow_mid[2]); wv = T.fbm(P * np.array([.35, .35, 1], np.float32), M, 14, 3, seed + 20) * 3.4
    for y0, a in ((19, .030), (30, .036), (41, .022)): h -= a * np.exp(-((way - y0 - wv - np.abs(P[..., 0]) * .035) / .75) ** 2) * smooth(44, 20, np.abs(P[..., 0])) * (P[..., 1] < l[27][1] + 45)
    fine = T.fbm(P * np.array([.45, .45, 2.4], np.float32), M, 2.2, 3, seed + 22); h += .020 * fine * np.clip(under + lid * .9, 0, 1) * (1 - wat)
    rw = T.fbm(P, M, 40, 2, seed + 23) * 6
    for y0, a in ((30, .10), (47, .13), (61, .06)): h -= a * np.exp(-((P[..., 2] - (l[8][2] - y0) + rw + .25 * P[..., 1] - .25 * l[8][1]) / 1.4) ** 2) * neck * (P[..., 1] < l[8][1] + 75)
    # lips: upright creases, deeper in the middle of the red
    if face:
        cr = T.fbm(P * np.array([1, .25, .22], np.float32), M, 1.15, 3, seed + 30, .6); cr2 = np.exp(-(cr / .17) ** 2); h -= lips * (.055 * cr2 + .03 * T.fbm(P, M, .9, 2, seed + 31)) * (1 - .6 * wet)
        h += .16 * np.exp(-((dl * s.mm + .3) / .75) ** 2) * (1 - wet)     # the fine rim around the red
    h = np.where(M, h, 0).astype(np.float32); cav = np.clip(1 - (gaussian_filter(h, .35 / s.mm) - h) * 9, .25, 1)
    # colour: reflectance of pale skin without pigments, weakened by melanin and blood
    top_ = np.clip(ball(P, l[27] + [0, 0, 55], 40), 0, 1); sk = P0["skin"]; mel = sk["melanin"] * (1 + .10 * T.fbm(P, M, 26, 3, seed + 50) + .10 * T.fbm(P, M, 5, 3, seed + 51) + .10 * lid - .10 * neck + .10 * fore + .12 * top_)
    blood = sk["blood"] * (.62 + .16 * T.fbm(P, M, 12, 4, seed + 60, .6) + .16 * T.fbm(P, M, 2.6, 3, seed + 61) + .60 * cheek * (.8 + .5 * dens) + .95 * nose + .85 * ear + .30 * chin + .40 * apple + .06 * lid + .10 * under - .16 * fore + .55 * mouth * (P[..., 2] < l[51][2] + 12) * .5 + .25 * neck * T.fbm(P, M, 18, 2, seed + 62))
    veins = np.exp(-(T.fbm(P, M, 9, 2, seed + 63) / .05) ** 2) * np.clip(lid * .8 + ball(P, l[0] * .4 + l[17] * .6 + [0, 8, 22], 16) * .6 + ball(P, l[16] * .4 + l[26] * .6 + [0, 8, 22], 16) * .6, 0, 1)
    blue = .045 * veins + .050 * under
    # freckles: many small, few large, thick over nose and cheeks
    rg = np.random.default_rng(seed); ok = np.argwhere(s.inside & (lips < .2) & (wat < .3)); pick = ok[rg.integers(len(ok), size=160000 if face else 60000)]
    area = np.linalg.norm(np.cross(s.du, s.dv), axis=-1)[pick[:, 0], pick[:, 1]].clip(0, 6 * s.mm ** 2); at = lambda a: a[pick[:, 0], pick[:, 1]]
    want = np.clip(.10 + 1.3 * at(bridge) + .75 * at(nose) + 1.15 * at(apple) + .55 * at(cheek) + .30 * at(fore) + .12 * at(chin) - .25 * at(under) - .5 * at(lid), .04, 1.5) * (1 - .8 * at(ear)) * (1 + .5 * at(T.fbm(P, M, 22, 3, seed + 70)))
    # forty a square centimetre where they are thickest, most of them faint
    keep = rg.random(len(pick)) < np.clip(want, 0, 2) * area * .42 * len(ok) / len(pick) * sk["freckles"]; pick = pick[keep]; C = P[pick[:, 0], pick[:, 1]].astype(np.float64)
    R_ = np.clip(rg.lognormal(np.log(.36), .38, len(C)), .2, 1.15); A = np.clip(rg.beta(1.5, 3.4, len(C)) * (.75 + .35 * R_), .05, .8); cell = 3.8
    st, order = T.spot_list(C, cell); fr = T.spots(P, M, cell, st, order, C, R_, A, T.fbm(P, M, 1.1, 2, seed + 71) * .5, .85); fr *= .86 + .3 * T.fbm(P, M, .7, 2, seed + 72)
    fr2 = T.spots(P, M, cell, st, order, C + rg.normal(0, 9, C.shape), R_ * 1.35, A * .30, T.fbm(P, M, 1.6, 2, seed + 73) * .5, .8); fr = 1 - (1 - fr) * (1 - fr2)
    print("  freckles", len(C), "%.0f s" % (time.time() - t0))
    fr = fr * (1 - lips) * (1 - wat)
    sm = np.array([.27, .60, 1.05]); sb = np.array([.12, .92, .70]); base = np.array([.785, .640, .545])
    od = mel[..., None] * sm + np.clip(blood * (1 - .5 * fr), 0, 2)[..., None] * sb + fr[..., None] * np.array([.36, .74, 1.12]);          # a freckle is pigment, not blood
    col = base * np.exp(-od)
    col = col * (1 - blue[..., None] * np.array([1.6, .75, .1]))
    red = np.array([.505, .200, .172]) * (1 + .20 * T.fbm(P, M, 4, 3, seed + 80)[..., None]) * (1 - .10 * (T.fbm(P * np.array([1, .25, .22], np.float32), M, 1.15, 3, seed + 30, .6) < -.12)[..., None])
    k = (lips * .82)[..., None]; col = col * (1 - k) + red * k; k = (wet * .55)[..., None]; col = col * (1 - k) + np.array([.42, .125, .11]) * k
    k = (wat * .85)[..., None]; col = col * (1 - k) + np.array([.56, .27, .235]) * k
    col *= (1 - .17 * lash * (1 - wat))[..., None]                        # roots of the lashes
    nos = np.zeros_like(z)
    if face: nos = np.maximum(ball(P, l[32] + [-1, 4, 2.5], 6.5), ball(P, l[34] + [1, 4, 2.5], 6.5)) * smooth(.36, .10, ao)
    hole = np.maximum(nos, .85 * ear * smooth(.20, .05, ao)); col = col * (1 - .93 * hole[..., None]) + np.array([.030, .012, .010]) * .93 * hole[..., None]
    if face:                                                             # skin seen between the hairs of the brows, and what they shade
        br = np.zeros_like(z)
        for q in (l[17:22], l[22:27]):
            for a, b in zip(q[:-1], q[1:]): e = b - a; t = np.clip(((P - a) @ e) / (e @ e), 0, 1); d = np.linalg.norm(P - a - t[..., None] * e, axis=-1); br = np.maximum(br, np.exp(-(np.abs(d) / 3.4) ** 3))
        col = col * (1 - (br * (.8 + .35 * T.fbm(P, M, 2.4, 2, seed + 93)))[..., None] * np.array([.20, .34, .42]))
    root = np.array(P0["hair"]["color"]); k = (top * .55 * (.75 + .5 * T.fbm(P, M, 2.2, 3, seed + 90)))[..., None]; col = col * (1 - k) + (col * .35 + root * .45) * k
    col *= (1 - .16 * pits * (.5 + pore))[..., None]
    rough = np.clip(.485 - .105 * nose - .06 * bridge - .055 * fore - .03 * chin - .03 * lid + .03 * neck - .15 * lips - .12 * wet + .05 * ear + .05 * T.fbm(P, M, 7, 3, seed + 95) + .03 * pits, .2, .75)
    rough = rough * (1 - wat) + .13 * wat
    x, y = s.normal(h); lin = np.clip(col, 0, 1); srgb = np.where(lin < .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055)
    C_ = np.concatenate([srgb, z[..., None]], -1).astype(np.float32); N_ = np.stack([x * .5 + .5, y * .5 + .5], -1).astype(np.float32); M_ = np.stack([rough, cav * (1 - .9 * hole), np.clip(thick / 40, 0, 1), np.maximum(wat, wet * .5)], -1).astype(np.float32)
    for a in (C_, N_, M_): T.grow(a, M.copy(), 12)
    return C_[..., :3], N_, M_, h


def smax(a, b, k): h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return b * (1 - h) + a * h + k * h * (1 - h)


def hairline(P, l):
    """mm inside the hair: over the forehead, round the temple, before the ear, down to the nape; all corners round"""
    x = np.abs(P[..., 0] - l[27][0]); y0 = l[27][2]; z = P[..., 2]; y = P[..., 1] - l[27][1]                     # y grows towards the back
    w = 2.0 * np.sin(x * .19 + .5) + 1.4 * np.sin(z * .27)
    front = z - (y0 + 55 - .0050 * x * x + 3.0 * np.exp(-((x - 27) / 10) ** 2)) + w                                                                     # over the forehead, falling to the temples
    side = -smax(-(y - 46 - .16 * np.maximum(z - y0 - 14, 0) + 1.5 * w - .22 * np.maximum(y0 + 6 - z, 0)), -(z - (y0 - 20)), 9)  # temple and the short hair before the ear
    back = -smax(-(y - 88), -(z - (y0 - 70 + .10 * np.maximum(y - 95, 0))), 10)                                    # behind the ear, nape
    side = np.where(x > 40, side, -60 + (x - 20).clip(0, 20) * 0)
    return smax(smax(front, side, 11), back, 9)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "girl"; S = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    D = np.load(f"{WORK}/{name}_head.npz"); K = np.load(f"{WORK}/{name}_thick.npz"); v, f, u = D["v"], D["f"], D["u"].copy(); l = v[L68] * 1e3
    P0 = dict(PEOPLE[name]); head = v[:11248]; hi = head[:, 2] > l[8][2] / 1e3 + .03
    P0["ear"] = [head[np.flatnonzero(hi)[np.argmax(head[hi, 0] * k)]] * 1e3 for k in (-1, 1)]; P0["hairline"] = hairline
    n = 14062; ex = [K["ao"], K["thick"]]
    u68 = np.zeros((68, 2)); ff = f[:FACE[1]]
    for i, a in enumerate(L68): w = np.argwhere(ff == a)[0]; u68[i] = u[w[0], w[1]]
    for tag, (a, b), size in (("face", FACE, S), ("back", BACK, S // 2)):
        uv = u[a:b].copy(); uv[..., 0] -= 0 if tag == "face" else 1; sh = Sheet(size, v[:n], f[a:b], uv, ex); print(tag, "%.3f mm a texel" % sh.mm)
        c, nn, m, h = dress(sh, P0, l, tag == "face", u68)
        o = lambda q, e: Image.fromarray(np.round(np.clip(q, 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/{name}_skin_{tag}_{e}.png", compress_level=1)
        o(c, "c"); o(np.concatenate([nn, np.ones_like(nn[..., :1])], -1), "n"); o(m, "m"); np.save(f"{WORK}/{name}_skin_{tag}_h.npy", h.astype(np.float16))

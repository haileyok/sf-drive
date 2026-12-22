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
    s = sheet; S, M, P, N = s.S, s.M, s.P, s.N; ao, thick = s.X[..., 0], np.maximum(s.X[..., 1], 3.5); seed = P0["skin"]["seed"]; z = np.zeros((S, S), np.float32); t0 = time.time()
    mid = lambda a, b, k=.5: l[a] * (1 - k) + l[b] * k
    # regions
    nose = np.maximum(ball(P, l[30], 13), np.maximum(ball(P, l[31], 8), ball(P, l[35], 8))); bridge = np.maximum(ball(P, l[28], 11), ball(P, l[27], 11))
    ckl, ckr = mid(3, 31, .55) + [0, 0, 9], mid(13, 35, .55) + [0, 0, 9]; cheek = np.maximum(ball(P, ckl, 25), ball(P, ckr, 25))
    apple = np.maximum(ball(P, mid(41, 31, .5) + [-7, 0, -6], 13), ball(P, mid(46, 35, .5) + [7, 0, -6], 13))
    brow_mid = (l[21] + l[22]) / 2; fore = ball((P - brow_mid) * [.62, .8, 1], [0, 6, 33], 26); chin = ball(P, l[8] + [0, -5, 14], 15)
    earc = [P0["ear"][0], P0["ear"][1]]; ear = np.maximum(ball(P, earc[0], 27), ball(P, earc[1], 27)) ** .5; ear = smooth(.45, .8, ear)
    neck = smooth(l[8][2] - 2, l[8][2] - 26, P[..., 2]); lidL, lidR = l[36:42].mean(0), l[42:48].mean(0)
    lid = np.maximum(ball((P - lidL) * [.8, 1, 1.15], 0, 14.5), ball((P - lidR) * [.8, 1, 1.15], 0, 14.5)); under = np.maximum(ball(P, lidL + [1, 0, -13], 10), ball(P, lidR + [-1, 0, -13], 10))
    thick = np.maximum(thick, 32 * smooth(.12, .45, lid))                    # behind the lids lies the eye: no light comes through
    mouth_ = l[48:68].mean(0); thick = np.maximum(thick, 26 * smooth(.25, .6, ball((P - mouth_) * [.55, 1, .9], 0, 20)))          # nor behind the lips
    lips = wet = z.copy(); mouth = z.copy(); lash = z.copy(); wat = z.copy(); cr2 = z.copy()
    if face:
        px = lambda q: q * S
        box = lambda q, r: (q[:, 0].min() - r, q[:, 0].max() + r, q[:, 1].min() - r, q[:, 1].max() + r)
        out = spline(u68[48:60]); wob = T.fbm(P, M, 3.0, 3, seed + 40) * .55 / s.mm; dl = signed(out, S, box(out, .06)) + wob; lips = smooth(-.7 / s.mm, .9 / s.mm, dl).astype(np.float32)
        inn = spline(u68[60:68]); wet = smooth(-1.6 / s.mm, .6 / s.mm, signed(inn, S, box(inn, .05))).astype(np.float32); mouth = np.exp(-np.maximum(-dl * s.mm, 0) / 7) * (1 - lips)
        for e in (u68[36:42], u68[42:48]):
            q = spline(e); d = signed(q, S, box(q, .05)) * s.mm; wat = np.maximum(wat, smooth(-.9, .3, d)); lash = np.maximum(lash, np.exp(-((d + .8) / 1.1) ** 2))
    hair = P0["hairline"](P, l); hair = hair - off_ear(P, P0["ears"])
    top = smooth(-4, 16, hair + 3 * T.fbm(P, M, 5, 3, seed + 91))            # 1 where the scalp is
    down = np.exp(-((hair + 7) / 6) ** 2) * (1 - top)                       # the fine down just outside the hairline
    # relief in mm
    big = T.fbm(P, M, 11, 3, seed) * .070 + T.fbm(P, M, 3.6, 3, seed + 5) * .034 + T.fbm(P, M, .9, 2, seed + 6) * .010     # unevenness, down to a millimetre
    dens = T.fbm(P, M, 16, 2, seed + 9)
    pore = np.clip(.95 * nose + .55 * bridge + .78 * cheek + .60 * apple + .50 * fore + .60 * chin + .22, 0, 1) * (1 - lips) * (1 - .92 * lid) * (1 - .85 * ear) * (1 - .55 * neck) * (1 + .5 * dens)
    F1, F2, R = T.cells(P, M, 1.25, seed + 1); r = .13 + .20 * R * (.55 + .8 * pore); p1 = (1 - smooth(r * .35, r * 1.5, F1)) * (.35 + .65 * R); del F2
    f1, f2, q = T.cells(P, M, .8, seed + 2); r = .08 + .09 * q; p2 = (1 - smooth(r * .3, r * 1.5, f1)) * .55; line = np.exp(-((f2 - f1) / .11) ** 2)
    a1, a2, _ = T.cells(P, M, 2.1, seed + 3); line2 = np.exp(-((a2 - a1) / .16) ** 2)
    pits = np.maximum(p1, p2) * pore; body = 1 - np.clip(pore, 0, 1)
    h = big - .105 * pits - (.013 + .012 * body) * line * (1 - lips) - .011 * line2 * (1 - lips) * (.4 + body)
    # lines that a face of that age has: brow, below the eyes, neck
    way = (P[..., 2] - brow_mid[2]); wv = T.fbm(P * np.array([.35, .35, 1], np.float32), M, 14, 3, seed + 20) * 3.4
    for y0, a in ((19, .030), (30, .036), (41, .022)): h -= a * np.exp(-((way - y0 - wv - np.abs(P[..., 0]) * .035) / .75) ** 2) * smooth(44, 20, np.abs(P[..., 0])) * (P[..., 1] < l[27][1] + 45)
    fine = T.fbm(P * np.array([.45, .45, 2.4], np.float32), M, 2.2, 3, seed + 22); h += .020 * fine * np.clip(under + lid * .9, 0, 1) * (1 - wat)
    rw = T.fbm(P, M, 40, 2, seed + 23) * 6
    for y0, a in ((30, .10), (47, .13), (61, .06)): h -= a * np.exp(-((P[..., 2] - (l[8][2] - y0) + rw + .25 * P[..., 1] - .25 * l[8][1]) / 1.4) ** 2) * neck * (P[..., 1] < l[8][1] + 75)
    # lips: upright creases, deeper in the middle of the red
    if face:
        cr = T.fbm(P * np.array([1, .25, .22], np.float32), M, 1.15, 3, seed + 30, .6); cr2 = np.exp(-(cr / .17) ** 2); h -= lips * (.085 * cr2 + .03 * T.fbm(P, M, .9, 2, seed + 31)) * (1 - .6 * wet)
        h += .16 * np.exp(-((dl * s.mm + .3) / .75) ** 2) * (1 - wet)     # the fine rim around the red
    h = np.where(M, h, 0).astype(np.float32); cav = np.clip(1 - (gaussian_filter(h, .35 / s.mm) - h) * 9, .25, 1)
    # colour: reflectance of pale skin without pigments, weakened by melanin and blood
    top_ = np.clip(ball(P, l[27] + [0, 0, 55], 40), 0, 1); sk = P0["skin"]; mel = sk["melanin"] * (1 + .10 * T.fbm(P, M, 26, 3, seed + 50) + .10 * T.fbm(P, M, 5, 3, seed + 51) - .02 * lid - .10 * neck + .10 * fore + .12 * top_)
    blood = sk["blood"] * (.62 + .16 * T.fbm(P, M, 12, 4, seed + 60, .6) + .16 * T.fbm(P, M, 2.6, 3, seed + 61) + .78 * cheek * (.8 + .5 * dens) + 1.25 * nose + 1.10 * ear + .30 * chin + .45 * apple + .38 * lid + .30 * under - .16 * fore + .55 * mouth * (P[..., 2] < l[51][2] + 12) * .5 + .25 * neck * T.fbm(P, M, 18, 2, seed + 62))
    veins = np.exp(-(T.fbm(P, M, 9, 2, seed + 63) / .05) ** 2) * np.clip(lid * .8 + ball(P, l[0] * .4 + l[17] * .6 + [0, 8, 22], 16) * .6 + ball(P, l[16] * .4 + l[26] * .6 + [0, 8, 22], 16) * .6, 0, 1)
    blue = .035 * veins + .034 * under
    # freckles: many small, few large, thick over nose and cheeks
    rg = np.random.default_rng(seed); ok = np.argwhere(s.inside & (lips < .2) & (wat < .3)); pick = ok[rg.integers(len(ok), size=160000 if face else 60000)]
    area = np.linalg.norm(np.cross(s.du, s.dv), axis=-1)[pick[:, 0], pick[:, 1]].clip(0, 6 * s.mm ** 2); at = lambda a: a[pick[:, 0], pick[:, 1]]
    want = np.clip(.10 + 1.3 * at(bridge) + .75 * at(nose) + 1.15 * at(apple) + .55 * at(cheek) + .30 * at(fore) + .12 * at(chin) - .25 * at(under) - .5 * at(lid), .04, 1.5) * (1 - .8 * at(ear)) * (1 + .5 * at(T.fbm(P, M, 22, 3, seed + 70)))
    # forty a square centimetre where they are thickest, most of them faint
    keep = rg.random(len(pick)) < np.clip(want, 0, 2) * area * .42 * len(ok) / len(pick) * sk["freckles"]; pick = pick[keep]; C = P[pick[:, 0], pick[:, 1]].astype(np.float64)
    R_ = np.clip(rg.lognormal(np.log(.31), .36, len(C)), .17, .95); A = np.clip(rg.beta(1.5, 3.4, len(C)) * (.75 + .35 * R_), .05, .8); cell = 3.8
    st, order = T.spot_list(C, cell); fr = T.spots(P, M, cell, st, order, C, R_, A, T.fbm(P, M, 1.1, 2, seed + 71) * .5, .85); fr *= .86 + .3 * T.fbm(P, M, .7, 2, seed + 72)
    fr2 = T.spots(P, M, cell, st, order, C + rg.normal(0, 9, C.shape), R_ * 1.35, A * .30, T.fbm(P, M, 1.6, 2, seed + 73) * .5, .8); fr = 1 - (1 - fr) * (1 - fr2)
    print("  freckles", len(C), "%.0f s" % (time.time() - t0))
    fr = fr * (1 - lips) * (1 - wat)
    sm = np.array([.27, .60, 1.05]); sb = np.array([.12, .92, .70]); base = np.array([.755, .612, .520])
    od = mel[..., None] * sm + np.clip(blood * (1 - .5 * fr), 0, 2)[..., None] * sb + fr[..., None] * np.array([.36, .74, 1.12]);          # a freckle is pigment, not blood
    col = base * np.exp(-od)
    col = col * (1 - blue[..., None] * np.array([1.6, .75, .1]))
    red = np.array([.490, .158, .142]) * (1 + .20 * T.fbm(P, M, 4, 3, seed + 80)[..., None]) * (1 - .10 * (T.fbm(P * np.array([1, .25, .22], np.float32), M, 1.15, 3, seed + 30, .6) < -.12)[..., None])
    k = (lips * .88)[..., None]; col = col * (1 - k) + red * k; col *= (1 - .20 * lips * cr2)[..., None]; k = (wet * .55)[..., None]; col = col * (1 - k) + np.array([.42, .125, .11]) * k
    k = (wat * .85)[..., None]; col = col * (1 - k) + np.array([.56, .27, .235]) * k
    col *= (1 - .17 * lash * (1 - wat))[..., None]                        # roots of the lashes
    nos = np.zeros_like(z)
    if face: nos = np.maximum(ball(P, l[32] + [-1, 4, 2.5], 6.5), ball(P, l[34] + [1, 4, 2.5], 6.5)) * smooth(.36, .10, ao)
    hole = np.maximum(nos, .85 * ear * smooth(.20, .05, ao)); col = col * (1 - .93 * hole[..., None]) + np.array([.030, .012, .010]) * .93 * hole[..., None]
    if face:                                                             # skin seen between the hairs of the brows, and what they shade
        br = np.zeros_like(z)
        for q in (l[17:22], l[22:27]):
            for a, b in zip(q[:-1], q[1:]): e = b - a; t = np.clip(((P - a) @ e) / (e @ e), 0, 1); d = np.linalg.norm(P - a - t[..., None] * e, axis=-1); br = np.maximum(br, np.exp(-(np.abs(d) / 3.4) ** 3))
        col = col * (1 - (br * (.95 + .35 * T.fbm(P, M, 2.4, 2, seed + 93)))[..., None] * np.array([.13, .20, .24]))
        k, c_ = brow_hairs(s, P0, l, seed + 97); col = col * (1 - k[..., None]) + c_ * k[..., None]
    root = np.array(P0["hair"]["color"]); k = (top * .50)[..., None]; col = col * (1 - k) + (col * .30 + root * .28) * k          # what is seen between them: skin in the shade of the hair
    if P0["hair"].get("combed", True): k, c_ = combed(s, P0, l, hair, seed + 98); print("  hairs in the skin %.0f s" % (time.time() - t0)); col = col * (1 - k[..., None]) + c_ * k[..., None]; h += .05 * k
    k = (.22 * down * smooth(-.2, .5, T.fbm(P * np.array([2.5, 2.5, .6], np.float32), M, .5, 2, seed + 94)))[..., None]; col = col * (1 - k) + (col * 1.10 + .015) * k     # fine down at the edge of the face
    if face and P0.get("beard", 0) > 0:                                  # stubble or a beard (the near crowd's men)
        k, c_ = beard(s, P0, l, P0["beard"], lips, seed + 99); col = col * (1 - k[..., None]) + c_ * k[..., None]; h += .04 * k
        col = col * (1 - (.9 * k)[..., None] * np.array([.12, .08, .03]))                       # the hair under the skin: a little grey-blue
    col *= (1 - .16 * pits * (.5 + pore))[..., None]
    rough = np.clip(.50 - .15 * nose - .07 * bridge - .085 * fore - .07 * chin + .04 * cheek * (1 - nose) - .03 * lid + .03 * neck - .15 * lips - .12 * wet + .05 * ear + .06 * T.fbm(P, M, 7, 3, seed + 95) + .04 * T.fbm(P, M, 1.5, 2, seed + 96) + .05 * pits + .08 * down, .2, .78)
    rough = rough * (1 - wat) + .13 * wat
    x, y = s.normal(h); lin = np.clip(col, 0, 1); srgb = np.where(lin < .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055)
    C_ = np.concatenate([srgb, z[..., None]], -1).astype(np.float32); N_ = np.stack([x * .5 + .5, y * .5 + .5], -1).astype(np.float32); M_ = np.stack([rough, cav * (1 - .9 * hole), np.clip(thick / 40, 0, 1), np.maximum(wat, wet * .5)], -1).astype(np.float32)
    for a in (C_, N_, M_): T.grow(a, M.copy(), 12)
    return C_[..., :3], N_, M_, h


def beard(s, P0, l, amount, lips, seed):
    """hair cut short in the skin, or a beard: over jaw, chin, the cheeks below the cheekbones and the upper lip, up the sideburns to the ears,
    a little down the neck. amount: .1 a shadow of stubble .. 1 a full short beard. Returns how much (0..1) and its colour (linear)"""
    P, M = s.P, s.M; x = np.abs(P[..., 0] - l[27][0]); y = P[..., 1]; z = P[..., 2]
    side, mouth = abs(l[0][0] - l[27][0]), abs(l[48][0] - l[27][0])
    top = np.interp(x, [0, mouth * .5, mouth + 7, side * .72, side * .95], [l[33][2] - 2.5, l[33][2] - 4.5, l[30][2] - 14, l[30][2] - 4, l[0][2] + 8])
    top = top + 2.5 * T.fbm(P, M, 6, 2, seed)
    area = smooth(3, -3, z - top) * smooth(l[8][2] - 48, l[8][2] - 26, z) * smooth(l[0][1] + 8, l[0][1] - 4, y) * (1 - smooth(.08, .35, lips))
    dots = smooth(-.1, .6, T.fbm(P, M, .45, 2, seed + 1)); clump = .80 + .40 * T.fbm(P, M, 4, 2, seed + 2)
    # painted, a beard is only ever stubble: dark cut ends in the skin and the shadow of the hair under it, never a closed colour (that was a
    # mask of mud); a longer beard needs hairs of its own
    a = .25 + .75 * smooth(0, .8, amount)
    k = np.clip(area * a * (.20 + .62 * dots) * clump, 0, .72)
    c = np.array(P0["hair"]["color"]) * (.55 + .25 * T.fbm(P, M, 1.5, 2, seed + 3))[..., None]
    return k, c


def combed(s, P0, l, grow, seed):
    """Fine hairs in the skin itself, each from a root of its own, combed back to the tie: few at the edge, closed 15 mm behind it.
    Seen from the tie a combed hair is a line of constant angle, so every layer is a row of cells by angle, cut into pieces by the way to the tie.
    grow: mm behind the edge of the hair at any place (mm, mm). Gives cover and colour."""
    from hair import tie_axes
    c0, tie, right, up = tie_axes(P0); P, M = s.P, s.M; rg = np.random.default_rng(seed); H, WD, C = s.S, 92., np.array(P0["hair"]["color"]); near = M & (grow > -12)
    d = P[near] / 1e3 - c0; r = np.linalg.norm(d, axis=1); d /= r[:, None]; w = np.arccos(np.clip(d @ tie, -1, 1)); a = np.arctan2(d @ up, d @ right); sw = np.maximum(np.sin(w), .05); y = w * WD; h = grow[near]; wob = T.fbm(P, M, 13, 3, seed + 1)[near] * 2.4 + T.fbm(P, M, 5, 2, seed + 2)[near] * .5
    # what lies at a root: mm behind the edge, by angle and way
    na, nw = 720, 360; from scipy.ndimage import map_coordinates; from scipy.stats import binned_statistic_2d
    ga, gw = (a + np.pi) / (2 * np.pi) * na, w / np.pi * nw; tab = np.full((na, nw), np.nan); q = binned_statistic_2d(ga, gw, h, "mean", bins=(np.arange(na + 1), np.arange(nw + 1))).statistic; tab[:] = q; miss = np.isnan(tab); from scipy.ndimage import distance_transform_edt as dt; i = dt(miss, return_distances=False, return_indices=True); tab = tab[tuple(i)]
    look = lambda a_, w_: map_coordinates(tab, [((a_ + np.pi) / (2 * np.pi) * na - .5) % na, np.clip(w_ / np.pi * nw - .5, 0, nw - 1)], order=1, mode="nearest")
    col, cov = np.zeros((len(d), 3)), np.zeros(len(d)); px = s.mm; n = 30
    thin = T.fbm(P, M, 9, 3, seed + 3)[near] + .6 * T.fbm(P, M, 3.5, 2, seed + 4)[near]; many = np.clip(1 + 1.5 * thin, .12, 1.9)          # denser here, a gap there
    for j in range(n):
        young = j < 9; baby = j < 3; slant = rg.normal(0, .95 if baby else .34 if young else .13); wc = rg.uniform(.42, .62) if young else rg.uniform(.30, .46); piece = rg.uniform(9, 14) if baby else rg.uniform(13, 24) if young else rg.uniform(26, 40)
        x = a * WD + slant * y + wob * rg.uniform(.5, 1.3) + rg.uniform(0, 1); c = np.floor(x / wc).astype(np.int64); R = lambda k, b=0: _hash(c * 7919 + b * 104729 + k * 1299709 + j * 15485863 + seed)
        yo = y + piece * R(1); g = np.floor(yo / piece).astype(np.int64)
        for back in (0, 1):                                              # the hair whose root is in this piece, and the one from the piece before it
            G = g + back; root = (G + R(2, G)) * piece - piece * R(1); hr = look(a, root / WD); start = root - y                    # mm from the root towards the tie
            have = R(3, G) < (smooth(-10, 1, hr) * .20 * many if baby else smooth(-7, 5, hr) * .60 * many if young else smooth(-3.5, 11, hr + 3 * thin) * .95); long = piece * (.45 + .55 * R(4, G)) if young else piece * 1.6
            mid = (.5 + .34 * (R(5, G) - .5)) * wc; dx = np.abs(x - c * wc - mid) * sw; wide = (.055 if young else .080) * (.7 + .6 * R(6, G)) * np.clip(start / 2.5 + .35, 0, 1) * np.clip((long - start) / (long * .5), 0, 1)
            k = np.where(have & (start > 0) & (start < long), np.clip((wide * .5 - dx) / px + .5, 0, 1) * np.minimum(1, wide / px * 1.5), 0); e = R(7, G); t = np.where(e < .5, e * 2, 1)[:, None]; u = np.where(e > .5, e * 2 - 1, 0)[:, None]
            hc = C * ((.34 + .66 * t) * (1 + u * np.array([.45, .75, 1.0]))) * np.array([.86, .80, .80]); hc = hc * (.62 + .38 * smooth(0, 9, start))[:, None]
            col = col * (1 - k[:, None]) + hc * k[:, None]; cov = cov * (1 - k) + k
    o, m = np.zeros(P.shape, np.float32), np.zeros(M.shape, np.float32); o[near] = col / np.maximum(cov, 1e-3)[:, None]; m[near] = cov; return m, o


def _hash(i):
    i = (i.astype(np.int64) * 2654435761) & 0xffffffff; i ^= i >> 16; i = (i * 73244475) & 0xffffffff; i ^= i >> 16; i = (i * 73244475) & 0xffffffff; i ^= i >> 16; return i / 4294967296.


def brow_hairs(s, P0, l, seed):
    """the brows hair by hair: upright at the nose, then lying over to the temple, the lower ones up and the upper ones down, so that they meet"""
    P, M, N = s.P, s.M, s.N; rg = np.random.default_rng(seed); m = np.zeros(M.shape, np.float32); from scipy.spatial import cKDTree; dark = np.array(P0["hair"].get("brow", np.array(P0["hair"]["color"]) * [.42, .37, .36])); o = np.zeros(P.shape, np.float32); o[:] = dark
    for ids, sg in ((range(21, 16, -1), -1), (range(22, 27), 1)):
        c = l[list(ids)]; box = M & (np.abs(P - c.mean(0)).max(-1) < 42); idx = np.argwhere(box); tr = cKDTree(P[box]); k = np.linspace(0, 1, 5); n = 860
        for i in range(n):
            a = rg.beta(1.15, 1.25); row = np.clip(rg.normal(0, .62), -1.15, 1.15); hw = np.interp(a, [0, .12, .5, .8, 1], [2.3, 3.1, 2.9, 1.8, .7]); b = np.array([np.interp(a, k, c[:, j]) for j in range(3)]) + [0, 0, .3 + row * hw]
            r = np.radians(np.interp(a, [0, .12, .35, .7, 1], [80, 62, 34, 8, -14]) - row * np.interp(a, [0, .3, 1], [6, 24, 14]) + rg.normal(0, 8)); L = np.interp(a, [0, .15, .5, 1], [4.6, 6.8, 7.2, 4.5]) * rg.uniform(.7, 1.1); t = np.arange(0, 1, .05 / L); bend = np.radians(rg.normal(-14, 10)); an = r + bend * t
            q = b + np.stack([sg * np.cumsum(np.cos(an)), 0 * t, np.cumsum(np.sin(an))], 1) * .05; w = rg.uniform(.75, 1) * np.clip(t * 8 + .4, 0, 1) * np.clip((1 - t) * 1.6, 0, 1); at, nn = P[box], N[box]
            for _ in range(3): j = tr.query(q)[1]; q = q - nn[j] * ((q - at[j]) * nn[j]).sum(1)[:, None]          # laid onto the skin
            K = 4 if s.mm > .1 else 14; D, j = tr.query(q, k=K)
            for h in range(K): v = np.clip(1.15 - D[:, h] / .125, 0, 1) * w * .95; y, x = idx[j[:, h]].T; np.maximum.at(m, (y, x), v.astype(np.float32))
    return m, o


def smax(a, b, k): h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return b * (1 - h) + a * h + k * h * (1 - h)


def ears_middle(head):
    """the middle of each ear (mm), from the point that stands off the furthest"""
    p = head * 1e3; return [p[np.argmax(p[:, 0] * k * (p[:, 2] > 1470))] + [-10 * k, -7, -10] for k in (-1, 1)]


def off_ear(P, ears):
    """mm to take from the place behind the hairline: nothing grows on the ear and close behind it"""
    o = 0
    for e in ears: o = np.maximum(o, 40 * smooth(1.35, .95, np.hypot((P[..., 1] - e[1]) / 21, (P[..., 2] - e[2]) / 25)) * (P[..., 0] * np.sign(e[0]) > 45))
    return o


def _soft(z, y, n=200):
    """a smooth line through points"""
    from scipy.interpolate import PchipInterpolator
    t = np.linspace(z[0], z[-1], n); return t, PchipInterpolator(z, y)(t)


TEMPLE = _soft([-60, -48, -38, -29, -20, -10, 0, 10, 20, 32, 45, 60, 90], [86, 83, 80, 76, 70.5, 62.5, 54.5, 48.5, 46, 47.5, 51, 56, 60])          # mm above the root of the nose, mm behind it


def hairline(P, l):
    """mm inside the hair: over the forehead, round the temple, before the ear, down to the nape; all corners round"""
    x = np.abs(P[..., 0] - l[27][0]); y0 = l[27][2]; z = P[..., 2]; y = P[..., 1] - l[27][1]                     # y grows towards the back
    w = 1.0 * np.sin(x * .19 + .5) + .7 * np.sin(z * .27)
    front = z - (y0 + 55 - .0050 * x * x - .020 * np.maximum(x - 36, 0) ** 2 + 1.5 * np.exp(-((x - 27) / 10) ** 2)) + w                                                                     # over the forehead, falling to the temples
    # the temple: a little back above, forward at its middle, then in a curve back to the ear, where the short hair before it ends
    q = z - y0 + .8 * w; e = np.interp(q, TEMPLE[0], TEMPLE[1]); g = (np.interp(q + 2, *TEMPLE) - np.interp(q - 2, *TEMPLE)) / 4; side = -smax(-(y - e + .7 * w) / np.sqrt(1 + g * g), -(q + 42), 6)
    back = -smax(-(y - 88), -(z - (y0 - 70 + .10 * np.maximum(y - 95, 0))), 10)                                    # behind the ear, nape
    side = np.where(x > 40, side, -60 + (x - 20).clip(0, 20) * 0)
    return smax(smax(front, side, 15), back, 9)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "girl"; S = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    D = np.load(f"{WORK}/{name}_head.npz"); K = np.load(f"{WORK}/{name}_thick.npz"); v, f, u = D["v"], D["f"], D["u"].copy(); l = v[L68] * 1e3
    P0 = dict(PEOPLE[name]); head = v[:11248]; hi = head[:, 2] > l[8][2] / 1e3 + .03
    P0["ear"] = [head[np.flatnonzero(hi)[np.argmax(head[hi, 0] * k)]] * 1e3 for k in (-1, 1)]; P0["hairline"] = hairline; P0["ears"] = ears_middle(head)
    n = 14062; ex = [K["ao"], K["thick"]]
    u68 = np.zeros((68, 2)); ff = f[:FACE[1]]
    for i, a in enumerate(L68): w = np.argwhere(ff == a)[0]; u68[i] = u[w[0], w[1]]
    for tag, (a, b), size in (("face", FACE, S), ("back", BACK, S // 2)):
        uv = u[a:b].copy(); uv[..., 0] -= 0 if tag == "face" else 1; sh = Sheet(size, v[:n], f[a:b], uv, ex); print(tag, "%.3f mm a texel" % sh.mm)
        c, nn, m, h = dress(sh, P0, l, tag == "face", u68)
        o = lambda q, e: Image.fromarray(np.round(np.clip(q, 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/{name}_skin_{tag}_{e}.png", compress_level=1)
        o(c, "c"); o(np.concatenate([nn, np.ones_like(nn[..., :1])], -1), "n"); o(m, "m"); np.save(f"{WORK}/{name}_skin_{tag}_h.npy", h.astype(np.float16))

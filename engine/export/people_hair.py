"""Her hair as strands, for the part `people` (people_her.py): the cards she wears in the game (blender/player/hair.py, girl_hair.npz) become about
50 000 single strands, each a thin ribbon.

Every card is a grid, rows from root to tip and two or three columns across. A strand is a line through the card at its own place across it and a
little before or behind it (the depth of a lock), wandering across slowly. Where it begins and ends comes from the card's own picture
(hair_atlas.png, alpha = how much hair there is): a strand is kept from the root for as long as the picture has hair where it runs, against a
threshold of its own, so a card painted with a few loose hairs gives a few strands and a full lock gives many. The ribbons are 0.12 mm wide at the
root and 0.04 mm at the tip, lie in the card's plane turned a little about the strand, and are skinned like the card vertex nearest to them.

Per ribbon vertex: uv.x across the ribbon (0..1), uv.y along the strand (0 at the root, 1 at the tip), the normal out of the card; the vertex word
x = strand number (bits 0..15) | lightness of its lock (bits 16..23, 128 = as the material says) for the family `hair`."""
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

WORK = Path.home() / "scratch-ref/sf-drive/work/player"
CARDS = lambda name="girl": WORK / f"{name}_hair.npz"           # the cards of a person (blender/player/hair.py)
ATLAS = WORK / "hair_atlas.png"
STRANDS = 50000
WIDTH = (1.2e-4, 0.4e-4)                                        # m, at root and tip
STEP = 0.006                                                    # m between points along a strand
ROOTS = (0.05, 0.05, 0.0035, 0.008, 0.04)
# a strand whose root lies within the first of the scalp grows out of the skin (the cards of an outer layer begin 1 to 3 cm off it, and their roots
# in the air show as a ridge), reaches its card's layer over the second (or 4 times as far as its root was off), its root moved aside about the
# third; a strand whose root lies further off than the fourth (an outer layer) begins up to the fifth further along its card
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def cards(name="girl"):
    """the cards as grids: list of dicts (rows m, columns c): p (m,c,3), n, uv, occ, fade, tint, atlas column"""
    z = np.load(CARDS(name))
    V, f = z["h_v"].astype(float), z["h_f"]
    n = len(V)
    A = coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 0]], np.r_[f[:, 1], f[:, 2]])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    fs = np.sort(f, 1)
    cols, owner = fs[:, 2] - fs[:, 0], lab[f[:, 0]]
    first = np.full(k, -1)
    first[owner[::-1]] = np.arange(len(f))[::-1]
    out = []
    for b in range(k):
        vi = np.flatnonzero(lab == b)
        c = int(cols[first[b]])
        m = len(vi) // c
        if m * c != len(vi) or vi[-1] - vi[0] + 1 != len(vi) or m < 2:
            continue
        s = slice(vi[0], vi[-1] + 1)
        g = lambda a: a[s].reshape((m, c) + a.shape[1:]).astype(float)
        out.append(dict(p=g(V), n=g(z["h_n"]), uv=g(z["h_uv"]), occ=g(z["h_occ"]), fade=g(z["h_fade"]), tint=float(z["h_tint"][vi[0]]),
                        col=int(z["h_col"][first[b]]), first=vi[0]))
    return out


def bilinear(img, uv):
    """img (H,W) sampled at uv (v = 1 at the top row, as the cards have it), clamped"""
    H, W = img.shape
    x = np.clip(uv[..., 0] * W - .5, 0, W - 1.001)
    y = np.clip((1 - uv[..., 1]) * H - .5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def catmull(P, k):
    """points P (m,3) with k-1 more between each pair, through all of them"""
    if k <= 1:
        return P
    Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]
    t = (np.arange(k) / k)[:, None]
    seg = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        seg.append(.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.r_[np.concatenate(seg), [P[-1]]]


def strands(seed=11, want=STRANDS, name="girl"):
    """the strands in the frame of the cards (hair.py: z up, metres): list of (points (k,3), normals (k,3), lightness)"""
    rg = np.random.default_rng(seed)
    C = cards(name)
    atlas = np.asarray(Image.open(ATLAS)).astype(np.float32) / 255
    cover, shade = atlas[..., 3], atlas[..., 0]
    # how many to try on each card: by its width and the hair its column of the atlas holds; the layer on the scalp twice as dense
    full = np.array([cover[:, k * cover.shape[1] // 8:(k + 1) * cover.shape[1] // 8].mean() for k in range(8)])
    weight = np.array([np.linalg.norm(c["p"][:, -1] - c["p"][:, 0], axis=1).mean() * full[c["col"]] * (2 if c["col"] == 0 else 1) for c in C])
    tries = np.maximum(1, np.round(weight / weight.sum() * want * 1.58)).astype(int)                 # about 5 in 6 tries find hair
    out = []
    for c, nt in zip(C, tries):
        P, N, UV, m, cols = c["p"], c["n"], c["uv"], c["p"].shape[0], c["p"].shape[1]
        across = unit(P[:, -1] - P[:, 0])
        thick = .0022 if c["col"] in (1, 2, 3) else .0012 if c["col"] in (0, 4) else .0004
        rows = np.arange(m)
        for _ in range(nt):
            a0, wob, ph, fr = rg.uniform(0, cols - 1), rg.uniform(.04, .18) * (cols - 1), rg.uniform(0, 2 * np.pi), rg.uniform(.4, 1.6)
            a = np.clip(a0 + wob * np.sin(2 * np.pi * fr * rows / m + ph), 0, cols - 1 - 1e-6)
            i0 = a.astype(int)
            t = (a - i0)[:, None]
            pick = lambda X: X[rows, i0] * (1 - t) + X[rows, i0 + 1] * t if X.ndim == 3 else X[rows, i0] * (1 - t[:, 0]) + X[rows, i0 + 1] * t[:, 0]
            p, n, uv, fade = pick(P), unit(pick(N)), pick(UV), pick(c["fade"])
            # where it runs: from the root while the card's picture has hair there (a threshold of its own); the root fade of the card gives a soft hairline
            cov = bilinear(cover, uv) * np.clip(fade * 1.2, 0, 1)
            th = rg.uniform(.10, .62)
            on = cov > th
            if not on[: max(2, m // 3)].any():
                continue
            s0 = int(np.argmax(on))
            off = np.flatnonzero(~on[s0:])
            s1 = s0 + (off[0] if len(off) else m - s0)
            if s1 - s0 < 2:
                continue
            # a little before or behind the card: the depth of a lock (the layer on the scalp only outwards, off the skin)
            d = rg.uniform(0, thick) if c["col"] == 0 else rg.normal(0, thick * .5)
            d = d + rg.normal(0, thick * .15) * np.sin(np.pi * rows / m * rg.uniform(.8, 2.2) + rg.uniform(0, 6))
            if c["col"] == 0:
                d = np.maximum(d, .0002)
            p = p + n * d[:, None]
            p, n = p[s0:s1], n[s0:s1]
            # it may end a little after the last row that still had hair, as hair does, or before it
            if s1 < m:
                q = rg.uniform(0, 1)
                p = np.r_[p, [p[-1] + (p[-1] - p[-2]) * q]]
                n = np.r_[n, [n[-1]]]
            L = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
            k = max(1, int(math.ceil(L / STEP)))
            p = catmull(p, k)
            n = unit(catmull(n, k))
            light = float(np.clip(.20 + 1.55 * bilinear(shade, uv[s0:s1]).mean(), .3, 1.9) / 1.1)
            out.append((p, n, light, c["first"]))
    return out


def to_her(S, her):
    """from the cards' frame to girl.bin's: girl.bin carries the same cards, a little larger and higher (export.py); found by matching them"""
    z = np.load(CARDS(her.name))
    V = z["h_v"].astype(float)
    B = her.meshes["hair"]["p"][: len(V)]
    W = np.c_[-V[:, 0], V[:, 2], -V[:, 1]]
    X = np.c_[W, np.ones(len(W))]
    A = np.zeros((3, 4))
    A[:, :3] = np.eye(3)
    A[:, 3] = B.mean(0) - W.mean(0)
    T = cKDTree(B)
    for _ in range(30):
        d, i = T.query(X @ A.T)
        k = d < np.percentile(d, 95)
        A = np.linalg.lstsq(X[k], B[i[k]], rcond=None)[0].T
    d, _ = T.query(X @ A.T)
    move = lambda P: np.c_[-P[:, 0], P[:, 2], -P[:, 1], np.ones(len(P))] @ A.T
    turn = lambda Nn: unit(np.c_[-Nn[:, 0], Nn[:, 2], -Nn[:, 1]] @ A[:, :3].T)
    return move, turn, float(np.percentile(d, 99))


def ribbons(her, M, seed=11, every=1, widen=1.0, S=None, along=1):
    """posed ribbons in her frame: positions, normals, uv, triangles, vertex words; and what was checked. every/widen: a lighter form of the same hair,
    every n-th strand, that much wider (the live picture's); along: every n-th point of a strand (and its last); S: strands made already"""
    S = strands(seed, name=her.name) if S is None else S
    move, turn, fit = to_her(S, her)
    hair = her.meshes["hair"]
    T = cKDTree(hair["p"][: len(np.load(CARDS(her.name))["h_v"])])
    V, Nn, U, X, F = [], [], [], [], []
    at = 0
    rg = np.random.default_rng(seed + 1)
    # the scalp: the skin of the head as she stands (the cards lie a few millimetres off it, so a strand would begin in the air, and the edge of
    # the hair would show as a step)
    sk = her.meshes["skin"]
    head = sk["p"][:, 1] > her.at[her.idx("neck")][1] + .03
    scalp, scalp_n = sk["p"][head], sk["n"][head]
    ST = cKDTree(scalp)
    grown = 0
    for sid, (p, n, light, _) in enumerate(S):
        if sid % every:
            continue
        p, n = move(p), turn(n)
        d0, j = ST.query(p[0])
        if d0 > ROOTS[3] and len(p) > 8:
            # a card of an outer layer: its strands all begin on the card's root line, which shows as a ridge across the head; each begins a
            # little further along instead, so the roots spread over a band
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            cut = np.searchsorted(s_, rg.uniform(0, ROOTS[4]))
            cut = min(cut, len(p) - 6)
            p, n = p[cut:], n[cut:]
            d0, j = ST.query(p[0])
        if d0 < ROOTS[0]:
            # where it leaves the skin: near its card's root but each on its own, a few millimetres aside and back, or the strands of one card
            # come out of one hole and the hairline is a row of tufts
            g0 = unit(p[min(3, len(p) - 1)] - p[0]); a_ = unit(np.cross(scalp_n[j], g0))
            q = p[0] + a_ * rg.normal(0, ROOTS[2]) - g0 * abs(rg.normal(0, ROOTS[2]))
            _, j = ST.query(q)
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            t_ = np.clip(1 - s_ / max(ROOTS[1], 4 * d0), 0, 1)          # gently: a strand that rises steeply to its layer catches the light, and
                                                                        # all of them together draw a ridge where they arrive
            p = p + (scalp[j] + scalp_n[j] * 3e-4 - p[0]) * (t_ * t_ * (3 - 2 * t_))[:, None]
            grown += 1
        if along > 1:                                   # the first three steps whole: where it leaves the skin it bends, and a long first step stands up
            keep = np.unique(np.r_[0:min(3, len(p)), np.arange(3, len(p) - 1, along), len(p) - 1])
            p, n = p[keep], n[keep]
        k = len(p)
        g = unit(np.gradient(p, axis=0))
        n = unit(n - g * (n * g).sum(1, keepdims=True))
        tw = rg.uniform(-.5, .5)
        side = unit(np.cross(g, n) * math.cos(tw) + n * math.sin(tw))
        nrm = unit(np.cross(side, g))
        s = np.linspace(0, 1, k)
        w = (WIDTH[0] + (WIDTH[1] - WIDTH[0]) * s ** 1.5)[:, None] * .5 * widen
        if along > 1:                                   # a wide ribbon comes out of the skin thin, or the hairline is a brush
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            w = w * (.25 + .75 * np.clip(arc / .012, 0, 1) ** 2)[:, None]
        V.append(np.stack([p - side * w, p + side * w], 1).reshape(-1, 3))
        Nn.append(np.repeat(nrm, 2, 0))
        U.append(np.stack(np.broadcast_arrays(np.array([0., 1.])[None, :], s[:, None]), -1).reshape(-1, 2))
        X.append(np.full(2 * k, (sid & 0xFFFF) | (int(round(np.clip(light * 128, 0, 255))) << 16), np.uint32))
        i = np.arange(k - 1) * 2 + at
        F.append(np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)]))
        at += 2 * k
    V, Nn, U, X, F = map(np.concatenate, (V, Nn, U, X, F))
    # skinned like the card vertex nearest to each, with her pose
    _, j = T.query(V)
    A = np.einsum("vk,vkij->vij", hair["w"][j], M[hair["b"][j]])
    Vp = np.einsum("vij,vj->vi", A[:, :, :3], V) + A[:, :, 3]
    Np = unit(np.einsum("vij,vj->vi", A[:, :, :3], Nn))
    return Vp, Np, U, F, X, dict(strands=len(range(0, len(S), every)), out_of_the_skin=grown, fit_mm=round(fit * 1e3, 2), triangles=len(F), along=along,
                                 width_mm=[round(w * widen * 1e3, 3) for w in WIDTH])


BROW = dict(per=300, length=(.0050, .0095), width=(.9e-4, .3e-4), band=((.13, .27), (.20, .80)))


def brows(her, M, seed=5):
    """single hairs of her brows, grown where skin.py painted them on the face sheet (dark strokes; their run is the way the hairs lie), flat on the
    skin, rising a little and falling back towards the tip; posed as the skin is: positions, normals, uv, triangles, vertex words, what was made"""
    from scipy.ndimage import gaussian_filter, label, binary_closing
    rg = np.random.default_rng(seed)
    img = np.asarray(Image.open(WORK / f"{her.name}_skin_face_c.png").convert("RGB")).astype(np.float32) / 255
    Hh, Ww = img.shape[:2]
    (v0, v1), (u0, u1) = BROW["band"]
    r0, r1, c0, c1 = int(v0 * Hh), int(v1 * Hh), int(u0 * Ww), int(u1 * Ww)
    L = img[r0:r1, c0:c1] @ np.array([.2126, .7152, .0722], np.float32)
    skin = float(np.median(L))
    dark = np.clip((skin - gaussian_filter(L, 1.5)) / max(skin, 1e-3), 0, 1)
    lab, k = label(binary_closing(dark > .18, iterations=3))
    if k == 0:
        return None
    size = np.bincount(lab.ravel())[1:]
    keep = [i + 1 for i in np.argsort(-size)[:2] if size[i] > 1500]
    Ix, Iy = np.gradient(gaussian_filter(L, 2.0), axis=1), np.gradient(gaussian_filter(L, 2.0), axis=0)
    Jxx, Jxy, Jyy = (gaussian_filter(a, 10.0) for a in (Ix * Ix, Ix * Iy, Iy * Iy))
    along = .5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2              # least change of brightness: the way the strokes run
    sk = her.meshes["skin"]
    uvb, f, P, Nn = sk["uv"], sk["f"], sk["p"], sk["n"]
    face = uvb[f].mean(1)[:, 0] < 2 / 3
    fi = np.flatnonzero(face)
    UV = np.c_[uvb[:, 0] * 1.5, 1 - uvb[:, 1]]                            # the face sheet's u, v (v down the picture)
    T = cKDTree(UV[f[fi]].mean(1))
    roots, dirs = [], []
    for b in keep:
        ys, xs = np.nonzero(lab == b)
        w = dark[ys, xs]
        pick = rg.choice(len(ys), BROW["per"], p=w / w.sum())
        u = (xs[pick] + c0 + rg.uniform(0, 1, len(pick))) / Ww
        v = (ys[pick] + r0 + rg.uniform(0, 1, len(pick))) / Hh
        a = along[ys[pick], xs[pick]]
        d = np.c_[np.cos(a), np.sin(a)]
        lateral = np.sign(u - .5)
        d *= np.sign(d[:, 0] * lateral + 1e-6)[:, None]                   # the hairs point away from the middle of the face
        lo_, hi_ = np.abs(xs + c0 - Ww / 2).min() / Ww, np.abs(xs + c0 - Ww / 2).max() / Ww
        medial = np.clip(1 - (np.abs(u - .5) - lo_) / max(hi_ - lo_, 1e-6) / .3, 0, 1)   # the inner third: the hairs stand up
        d = d * (1 - medial)[:, None] + np.c_[lateral * .25, -np.ones(len(u))] * medial[:, None]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        roots.append(np.c_[u, v]); dirs.append(d)
    roots, dirs = np.vstack(roots), np.vstack(dirs)
    _, cand = T.query(roots, 8)
    V, N_, U, X, F = [], [], [], [], []
    at = 0
    root_vert = []
    for i, (q, d) in enumerate(zip(roots, dirs)):
        for c in cand[i]:
            t = fi[c]
            a, b_, cc = UV[f[t]]
            m = np.array([b_ - a, cc - a]).T
            try:
                l1, l2 = np.linalg.solve(m, q - a)
            except np.linalg.LinAlgError:
                continue
            if l1 >= -1e-4 and l2 >= -1e-4 and l1 + l2 <= 1 + 1e-4:
                break
        else:
            continue
        p3 = P[f[t]]
        p0 = p3[0] + (p3[1] - p3[0]) * l1 + (p3[2] - p3[0]) * l2
        n0 = unit(Nn[f[t]][0] * (1 - l1 - l2) + Nn[f[t]][1] * l1 + Nn[f[t]][2] * l2)
        G = np.array([p3[1] - p3[0], p3[2] - p3[0]]).T @ np.linalg.inv(m)          # dP / d(u, v)
        g = G @ d
        g = unit(g - n0 * (g @ n0))
        Lh = rg.uniform(*BROW["length"])
        s = np.linspace(0, 1, 6)
        down = unit(np.cross(n0, g)) * np.sign(np.cross(n0, g)[1] * -1 + 1e-9)
        pts = p0[None] + g[None] * (s * Lh)[:, None] + n0[None] * (.0002 + .0011 * np.sin(np.pi * .75 * s))[:, None] + down[None] * (.0012 * s ** 2 * Lh / .008)[:, None]
        gg = unit(np.gradient(pts, axis=0))
        side = unit(np.cross(gg, n0[None]))
        wdt = (BROW["width"][0] + (BROW["width"][1] - BROW["width"][0]) * s ** 1.3)[:, None] * .5
        V.append(np.stack([pts - side * wdt, pts + side * wdt], 1).reshape(-1, 3))
        N_.append(np.repeat(np.tile(n0, (len(s), 1)), 2, 0))
        U.append(np.stack(np.broadcast_arrays(np.array([0., 1.])[None, :], s[:, None]), -1).reshape(-1, 2))
        X.append(np.full(2 * len(s), ((60000 + i) & 0xFFFF) | (int(rg.uniform(96, 120)) << 16), np.uint32))
        j = np.arange(len(s) - 1) * 2 + at
        F.append(np.concatenate([np.stack([j, j + 1, j + 2], 1), np.stack([j + 1, j + 3, j + 2], 1)]))
        root_vert.append(f[t][int(np.argmax([1 - l1 - l2, l1, l2]))])
        at += 2 * len(s)
    V, N_, U, X, F = map(np.concatenate, (V, N_, U, X, F))
    rv = np.repeat(np.array(root_vert), 12)
    A = np.einsum("vk,vkij->vij", sk["w"][rv], M[sk["b"][rv]])
    Vp = np.einsum("vij,vj->vi", A[:, :, :3], V) + A[:, :, 3]
    Np = unit(np.einsum("vij,vj->vi", A[:, :, :3], N_))
    return Vp, Np, U, F, X, dict(hairs=len(root_vert), triangles=len(F))

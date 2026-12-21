"""Animals that keep still: dogs that wait before a shop, cats, crows, squirrels, and on the water sea lions, pelicans and cormorants.
A body is a chain of tapered limbs melted into each other (`flesh`), so shoulders, hips and necks run into one another as they do under a coat."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, kind, lin, spline, vnoise, vnoise3
from recipes_deck import bird


def nets(D, lo, cell):
    """the surface D = 0 of a grid of distances, one point in each cell it passes through -> points, quads"""
    S = D < 0
    dim = np.array(D.shape) - 1
    acc, cnt, quads = np.zeros((*dim, 3)), np.zeros(dim), []
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        d0, d1 = D[tuple(a)], D[tuple(b)]
        hit = np.argwhere((d0 < 0) != (d1 < 0))
        o = [q for q in range(3) if q != ax]
        hit = hit[(hit[:, o[0]] > 0) & (hit[:, o[1]] > 0) & (hit[:, o[0]] < dim[o[0]]) & (hit[:, o[1]] < dim[o[1]])]
        e0, e1 = d0[tuple(hit.T)], d1[tuple(hit.T)]
        P = hit.astype(float)
        P[:, ax] += e0 / (e0 - e1)
        ring = []
        for i, j in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = hit.copy()
            c[:, o[0]] += i
            c[:, o[1]] += j
            np.add.at(acc, tuple(c.T), P)
            np.add.at(cnt, tuple(c.T), 1)
            ring.append(np.ravel_multi_index(tuple(c.T), dim))
        q = np.stack(ring, -1)
        turn = S[tuple(hit.T)] ^ (ax == 1)
        quads.append(np.where(turn[:, None], q, q[:, ::-1]))
    ix = np.flatnonzero(cnt.ravel())
    back = np.full(cnt.size, -1)
    back[ix] = np.arange(len(ix))
    return lo + acc.reshape(-1, 3)[ix] / cnt.ravel()[ix, None] * cell, back[np.concatenate(quads)]


def flesh(k, limbs, mat, tint, cell=.014, melt=.035, rough=0.0, grain=.05, floor=None, seed=0, under=None):
    """limbs: (a, b, radius at a, radius at b[, flat = (axis, factor)]); melt: how far they run into each other; rough: height of tufts of the coat;
    under(points): how dark the skin is below a coat that strands() lays on it, 1 where there is little of it
    -> skin(point, direction, radius) finds the place of an eye, strands(...) lays the coat on"""
    cell = cell * (1.5 if k.lod else 1)
    A = np.array([[*q[0]] for q in limbs], float)
    B = np.array([[*q[1]] for q in limbs], float)
    R = np.array([[q[2], q[3]] for q in limbs], float)
    lo, hi = np.minimum(A, B).min(0) - R.max() - 3 * cell, np.maximum(A, B).max(0) + R.max() + 3 * cell
    n = np.ceil((hi - lo) / cell).astype(int) + 1

    def dist(P):
        d = np.full(len(P), 9.0)
        for a, b, r, q in zip(A, B, R, limbs):
            w = P - a
            ab = b - a
            s = np.ones(3)
            if len(q) > 4:
                s[q[4][0]] = q[4][1]
            t = np.clip((w * s) @ (ab * s) / max((ab * s) @ (ab * s), 1e-9), 0, 1)
            e = np.linalg.norm((w - t[:, None] * ab) * s, axis=1) - (r[0] + (r[1] - r[0]) * t)
            h = np.clip(.5 + .5 * (d - e) / melt, 0, 1)
            d = d * (1 - h) + e * h - melt * h * (1 - h)
        if rough:
            d = d - rough * (vnoise(P * [1, 1, .55], grain, seed, 2) - .4)
        if floor is not None:
            d = np.maximum(d, floor - P[:, 2])
        return d
    G = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * cell for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    D = dist(G).reshape(n)
    V, F = nets(D, lo, cell)
    for _ in range(2):      # onto the surface
        g = np.stack([dist(V + e) - dist(V - e) for e in np.eye(3) * cell * .2], -1) / (cell * .4)
        V = V - g * (dist(V) / np.maximum((g * g).sum(1), .2))[:, None]
    k.add(V, F, mat, sharp=180, tint=tint if under is None or k.lod else lambda P: tint(P) * under(P)[:, None])

    def girth(P):
        """the radius of the limb that a point lies on"""
        best, out = np.full(len(P), 9.0), np.zeros(len(P))
        for a, b, r in zip(A, B, R):
            t = np.clip((P - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            q = r[0] + (r[1] - r[0]) * t
            e = np.linalg.norm(P - a - t[:, None] * (b - a), axis=1) - q
            best, out = np.where(e < best, e, best), np.where(e < best, q, out)
        return out

    def strands(many, long, bare=(), curl=0, short=None, cover=lambda P: np.full(len(P), 2.4)):
        """The coat: pieces of hair that lie on the skin like shingles, bent round it, their tips a little off it, and lit like it. long: how long, in metres, at a place; short(points): where the hair is short;
        bare: (point, radius) without any; many: how many pieces at most, cover(points): how often they cover the skin"""
        if k.lod:
            return
        rg = np.random.default_rng((seed, 91))
        T = np.concatenate([F[:, :3], F[:, [0, 2, 3]]]) if F.shape[1] == 4 else F
        area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
        mid = V[T].mean(1)
        L0 = np.minimum(long(mid), girth(mid) * 1.1)
        need = area * cover(mid) / (L0 * L0 * .84 * .6)                                      # short hair needs more pieces than long hair
        big = max(1.0, math.sqrt(need.sum() / many))
        m = min(many, int(need.sum() / big ** 2))
        w = rg.dirichlet((1, 1, 1), m)
        P = (V[T[rg.choice(len(T), m, p=need / need.sum())]] * w[:, :, None]).sum(1)
        P = P[P[:, 2] > .006]

        def out(q):
            g = np.stack([dist(q + e) - dist(q - e) for e in np.eye(3) * cell * .4], -1)
            return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        rad = girth(P)
        N, L = out(P), np.minimum(long(P) * big, rad * 1.15) * rg.uniform(.8, 1.2, len(P))
        d = np.array([0, .75, -.65]) + rg.normal(0, .16, (len(P), 3))
        d -= (d * N).sum(1, keepdims=True) * N
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        s = np.cross(d, N)
        free = np.ones(len(P), bool)
        for c, r in bare:
            for t in (0, .5, 1):
                free &= np.linalg.norm(P + d * (L * t)[:, None] - c, axis=1) > r
        P, N, L, d, s, rad = P[free], N[free], L[free], d[free], s[free], rad[free]
        m = len(P)
        half, few = rg.random(m) < .5, np.zeros(m, bool) if short is None else short(P)
        lift = L * np.where(few, .01, rg.uniform(.03, .10, m))
        Q = []
        for t in (0, .5, 1):
            for x in (-.42, .42):
                q = P + d * (L * t)[:, None] + s * (L * x)[:, None]
                for _ in range(2):
                    q = q - out(q) * np.clip(dist(q), -.02, .02)[:, None]
                Q.append((q, out(q), .0010 + (.42 * L) ** 2 / (2.2 * rad) + lift * t ** 1.5))
        n = np.stack([q[1] for q in Q], 1)
        q = np.stack([q[0] for q in Q], 1) + n * np.stack([q[2] for q in Q], 1)[:, :, None]
        q[:, :, 2] = np.maximum(q[:, :, 2], .002)
        n = n + rg.normal(0, .08, (m, 1, 3)) * ~few[:, None, None]                                            # each lies a little differently: the light breaks on them
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        c = tint(q.reshape(-1, 3)).reshape(m, 6, 3) * (np.where(few, rg.uniform(.96, 1.04, m), rg.uniform(.90, 1.10, m))[:, None] * np.where(few[:, None], 1, np.array([.86, .86, 1, 1, 1.06, 1.06])))[:, :, None]
        for name, pick, mean in ((f"pelt_{curl}", ~few, .50), ("pelt_2", few, .56)):
            for turn in (0, 1):      # the picture and its mirror image
                i = np.flatnonzero(pick & (half if turn else ~half))
                if not len(i):
                    continue
                uv = np.array([[turn, 0], [1 - turn, 0], [turn, .5], [1 - turn, .5], [turn, 1], [1 - turn, 1]], float)
                f = (np.arange(len(i))[:, None, None] * 6 + np.array([[0, 1, 3, 2], [2, 3, 5, 4]])).reshape(-1, 4)
                v = q[i].reshape(-1, 3)
                k.add(v, f, Mat("fleece", label=name, rough=.86, wear=0, dirt=.05, var=.02, dust=0), uv=np.tile(uv, (len(i), 1))[f.reshape(-1)], sharp=180, solid=False, tint=np.clip(c[i].reshape(-1, 3) / mean, 0, .97))
                k.parts[-1].update(out=k.place(v + n[i].reshape(-1, 3)) - k.place(v), amount=1.0, coat=True)

    def skin(p, d, r):
        """a ball of radius r that looks out of the body by a third: from p along d to the surface"""
        d = np.asarray(d, float) / np.linalg.norm(d)
        t = np.arange(0, .6 * float((hi - lo).max()), cell * .1)
        P = np.asarray(p, float) + t[:, None] * d
        out = dist(P) > 0
        return P[int(np.argmax(out))] - d * r * .35 if out.any() else np.asarray(p, float)
    return skin, strands


FUR = Mat("fleece", "#ffffff", .92, wear=0, dirt=.05, var=.02, scale=.5, dust=0)
EYE = Mat("ceramic", "#0d0a08", .06, wear=0, dirt=0)
NOSE = Mat("leather", "#141213", .35, wear=0, dirt=0)


def ball(k, c, r, m, n=10, sy=1.0, sz=1.0):
    k.lathe([(r * math.cos(u), r * sz * math.sin(u)) for u in np.linspace(-math.pi / 2, math.pi / 2, 7)], m, n, c=tuple(c), sharp=180, sy=sy)


def P3(f, u, s=0.0):
    """forward, up, to its left -> the frame of a recipe, where the front is -y"""
    return np.array([s, -f, u], float)


DOGS = [dict(n="retriever", H=.56, c=("#c08a4e", "#e2bd84", "#8f5f30"), pose="sit", ear="flop", snout=1.0, fat=1.05, tuft=.018, leash="#a8281e"),
        dict(n="shepherd", H=.62, c=("#8a6238", "#c49a66", "#1c1815"), pose="stand", ear="up", snout=.98, fat=1.0, tuft=.014, saddle=1, leash="#2a2c2e"),
        dict(n="frenchie", H=.31, c=("#6f6a66", "#8a8580", "#4a4643"), pose="sit", ear="bat", snout=.30, fat=1.45, tuft=0, leash="#c8842a", chest="#d9d3c8"),
        dict(n="corgi", H=.30, c=("#bd7a3a", "#d99a58", "#8f5526"), pose="stand", ear="up", snout=.85, fat=1.35, tuft=.010, long=1.35, short=.62, chest="#eee6d8", leash="#23508a"),
        dict(n="terrier", H=.38, c=("#d8cbb0", "#e9dfca", "#a08860"), pose="stand", ear="tip", snout=.95, fat=1.05, tuft=.020, beard=1, leash="#7a2a24"),
        dict(n="black dog", H=.54, c=("#1b1a1b", "#262425", "#121112"), pose="lie", ear="flop", snout=1.0, fat=1.05, tuft=.006, leash="#c8281e"),
        dict(n="husky", H=.56, c=("#4a4c50", "#8a8c90", "#26282b"), pose="sit", ear="up", snout=.95, fat=1.10, tuft=.018, chest="#ece9e2", mask=1, leash="#3f7a4a"),
        dict(n="dachshund", H=.23, c=("#5a2f1c", "#8a4a28", "#2a1810"), pose="stand", ear="flop", snout=1.35, fat=1.2, tuft=0, long=1.75, short=.60, leash="#1d1e20"),
        dict(n="poodle", H=.46, c=("#e6dac4", "#f0e8d8", "#c9b898"), pose="sit", ear="flop", snout=1.05, fat=.95, tuft=.034, leash="#7a4a90"),
        dict(n="pit", H=.48, c=("#5c6266", "#74797c", "#43484b"), pose="lie", ear="tip", snout=.80, fat=1.25, tuft=0, chest="#e2ddd4", leash="#e0a42a"),
        dict(n="spotted", H=.55, c=("#e9e6df", "#f0ede6", "#cfc8bc"), pose="stand", ear="flop", snout=1.0, fat=.92, tuft=0, spots=1, leash="#c8281e"),
        dict(n="chihuahua", H=.20, c=("#c49a62", "#dcb988", "#a07840"), pose="sit", ear="bat", snout=.55, fat=.95, tuft=0, leash="#d8649a"),
        dict(n="greyhound", H=.68, c=("#8f8a84", "#a8a29a", "#6a6662"), pose="stand", ear="tip", snout=1.3, fat=.78, tuft=0, chest="#e6e1d8", leash="#23508a"),
        dict(n="mop", H=.27, c=("#f0ece2", "#f6f3ec", "#dcd4c4"), pose="lie", ear="flop", snout=.55, fat=1.35, tuft=.030, leash="#c8842a")]


@kind("dog", len(DOGS), {}, "animals", scale=(.94, 1.06), budget=7800, coarse=760)
def dog(k):
    """dogs on a lead that ends in a loop 0.62 m to their left, 0.4 m up: the post they are tied to stands there. They sit, stand or lie; no two of a breed"""
    _dog(k, DOGS[k.n])


COYOTES = [dict(c=("#75644e", "#a39276", "#3a332c"), pose="stand"), dict(c=("#7f684c", "#ab9672", "#40362d"), pose="sit"), dict(c=("#6c6355", "#9c907a", "#332f2b"), pose="stand"), dict(c=("#856a48", "#b09a74", "#443830"), pose="lie")]


@kind("coyote", len(COYOTES), {}, "animals", scale=(.94, 1.06), budget=7800, coarse=760)
def coyote(k):
    """the wild ones of the hills and the large parks: lean, grey and sand, black along the back, brush hanging"""
    _dog(k, {**COYOTES[k.n], **dict(n="coyote", H=.55, ear="up", snout=1.05, fat=1.0, tuft=.014, saddle=1, long=1.06, eye="#9a6a24")})


def _dog(k, d):
    H, fat, L, sh, sn = d["H"], d["fat"], d.get("long", 1.0), d.get("short", 1.0), d["snout"]
    pose = d["pose"]
    base, pale, dark = [lin(c) for c in d["c"]]
    chest = lin(d["chest"]) if "chest" in d else None
    turn = k.u(-.5, .5)      # where it looks
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H) + ((flat,) if flat else ()))  # noqa: E731
    up = -(1 - sh) * .52      # short legs: everything above them comes down
    if pose == "stand":
        a, b = .30 * L, -.42 * L
        add((a, .74 + up), (0, .73 + up), .185 * fat, .165 * fat, (0, 1.12)), add((0, .73 + up), (b, .79 + up), .160 * fat, .150 * fat, (0, 1.08))
        neck, head = (a + .10, .88 + up), (a + .30, 1.13 + up)
        for s in (-1, 1):
            f = k.u(-.05, .05)
            add((a, .66 + up, s * .10), (a - .06, .45 + up * .6, s * .115), .085, .058), add((a - .06, .45 + up * .6, s * .115), (a + f, .13, s * .11), .056, .038), add((a + f, .13, s * .11), (a + .05 + f, .038, s * .11), .036, .042)
            g = k.u(-.05, .05)
            add((b, .70 + up, s * .10), (b + .10 + g, .45 + up * .7, s * .125), .125 * fat ** .5, .075), add((b + .10 + g, .45 + up * .7, s * .125), (b - .10 + g, .25 + up * .25, s * .12), .068, .038), add((b - .10 + g, .25 + up * .25, s * .12), (b - .05 + g, .055, s * .12), .036, .032), add((b - .05 + g, .05, s * .12), (b + .02 + g, .038, s * .12), .036, .042)
        tail = [(b - .13, .80), (b - .26, .58), (b - .30, .34)] if d["n"] == "coyote" else [(b - .13, .84 + up), (b - .30, .90 + up), (b - .40, 1.04 + up)] if d["ear"] != "tip" else [(b - .12, .82 + up), (b - .24, .62 + up), (b - .26, .42 + up)]
    elif pose == "sit":
        add((-.24, .21), (-.12, .42), .20 * fat, .175 * fat, (0, 1.05)), add((-.12, .42), (.10, .68), .165 * fat, .165 * fat, (0, 1.1))
        neck, head = (.17, .86), (.27, 1.12)
        for s in (-1, 1):
            add((.10, .62, s * .10), (.10, .40, s * .115), .080, .055), add((.10, .40, s * .115), (.17, .10, s * .11), .053, .036), add((.17, .10, s * .11), (.22, .036, s * .11), .036, .042)
            add((-.24, .22, s * .11), (.02, .24, s * .175), .145 * fat ** .5, .082), add((.02, .24, s * .175), (-.10, .06, s * .18), .068, .040), add((-.10, .05, s * .18), (.10, .036, s * .175), .038, .044)
        tail = [(-.42, .07), (-.62, .05), (-.74, .05 + .02 * H)]
    else:
        add((.22, .24), (-.10, .23), .180 * fat, .175 * fat, (0, 1.02)), add((-.10, .23), (-.46, .20), .170 * fat, .175 * fat, (0, 1.0))
        neck, head = (.36, .40), (.50, .60)
        for s in (-1, 1):
            add((.24, .20, s * .13), (.14, .07, s * .17), .080, .056), add((.14, .07, s * .17), (.48, .05, s * .13), .052, .040), add((.48, .05, s * .13), (.58, .04, s * .13), .040, .046)
            add((-.44, .20, s * .13), (-.20, .16, s * .24), .150 * fat ** .5, .080), add((-.20, .14, s * .24), (-.40, .05, s * .25), .062, .040), add((-.40, .05, s * .25), (-.16, .04, s * .27), .038, .044)
        tail = [(-.62, .10), (-.82, .05), (-.98, .045)]
    nk = (.115 + 1.4 * max(0, d["tuft"] - .004)) * fat ** .6
    add(neck, head, nk * 1.12, nk * .92), add((neck[0] - .12, neck[1] - .16), neck, nk * 1.35, nk * 1.12)
    for a, b, r, s in zip(tail, tail[1:], (.045, .036), (.036, .020)):
        add(a, b, r * (2.1 if d["n"] == "coyote" else 1.5 if d["tuft"] > .012 else .8), s * (2.3 if d["n"] == "coyote" else 1.5 if d["tuft"] > .012 else .7))
    # the head looks to one side
    big = 1.28 if H < .34 else 1.0
    c, sn_ = math.cos(turn), math.sin(turn)
    look = lambda f, u, s: (head[0] + big * (f * c - s * sn_), head[1] + big * u, big * (s * c + f * sn_))  # noqa: E731
    w = .119 * (1.1 if fat > 1.2 else 1.0)
    add(look(.0, .03, 0), look(.06, .035, 0), w * big, w * .92 * big)
    tip = .06 + .22 * sn
    add(look(.08, -.005, 0), look(tip, -.028, 0), .066 * big * (1.15 if sn < .6 else 1), .048 * big * (1.35 if sn < .6 else 1))
    add(look(.05, -.045, 0), look(tip - .03, -.066, 0), .050 * big, .026 * big)
    for s in (-1, 1):
        add(look(.03, -.03, s * .055), look(.07, -.03, s * .05), .046 * big, .036 * big)
        add(look(.055, .062, s * .040), look(.085, .040, s * .040), .034 * big, .022 * big)      # brow, then the flap of the lip
        add(look(tip * .62, -.050, s * .030), look(tip - .045, -.052, s * .020), .034 * big, .026 * big)
    if d.get("beard"):
        add(look(tip - .06, -.07, 0), look(tip - .03, -.13, 0), .045, .022)
    hc = P3(*head) * H
    belly = min(q[0][2] for q in J)

    def coat(V):
        f, u, s = -V[:, 1] / H, V[:, 2] / H, V[:, 0] / H
        n = vnoise(V, .05 * H / .5, 11 + k.n, 2)
        m = np.clip(.5 + (u - (.62 + up if pose == "stand" else .35)) * 1.1 + (n - .5) * .7, 0, 1)[:, None]
        q = pale * (1 - m) + base * m
        if d.get("saddle"):
            t = np.clip((u - .72 + .12 * np.abs(f) - .1 * (n - .5)) * 9, 0, 1) * np.clip((.42 - f) * 6, 0, 1)
            q = q * (1 - t[:, None]) + dark * t[:, None]
        if d.get("mask") or d.get("saddle"):
            h = np.linalg.norm((V - hc) / H, axis=1) < .34
            t = np.clip((u - head[1] - .02) * 16, 0, 1) * h
            q = q * (1 - t[:, None]) + dark * t[:, None]
        if chest is not None:      # breast, paws, muzzle
            front = np.clip((f - (neck[0] - .04)) * 9, 0, 1) * np.clip((head[1] - .04 - u) * 10, 0, 1) * np.clip((.10 - np.abs(s)) * 14 + (n - .5), 0, 1)
            t = np.maximum(front, np.clip((.13 - u) * 14 + (n - .5), 0, 1))
            muz = np.linalg.norm(V / H - P3(*look(tip - .02, -.03, 0)), axis=1)
            t = np.maximum(t, np.clip((.115 - muz) * 16, 0, 1) if d["n"] != "greyhound" else 0)[:, None]
            q = q * (1 - t) + chest * t
        if d.get("spots"):
            t = (vnoise(V, .032, 5, 1) > .71).astype(float)[:, None]
            q = q * (1 - t) + lin("#1a1817") * t
        return q * (.78 + .44 * vnoise(V * [1, 1, .5], .018, 3 + k.n, 2))[:, None]
    legs = .30 * sh if pose == "stand" else .14
    face = P3(*look(.06 + .11 * sn, -.01, 0)) * H
    fuzzy = d["tuft"] > .008

    def bald(P):
        """1 on the face and the legs, where the hair is short and thin"""
        return np.maximum(np.clip((legs + .05 - P[:, 2] / H) * 14, 0, 1), np.clip(1.7 - np.linalg.norm(P - face, axis=1) / (.13 * H * big), 0, 1))
    under = lambda P: (.62 + .33 * bald(P)) if fuzzy else np.full(len(P), .94)  # noqa: E731
    skin, strands = flesh(k, J, FUR, coat, cell=.0300 * (H / .5) ** .8 * (1.1 if d["n"] == "mop" else 1), melt=.040 * H, rough=d["tuft"], grain=.05 if d["n"] != "poodle" else .028, floor=0, seed=k.n, under=under)

    # ears
    at = lambda f, u, s: P3(*look(f, u, s)) * H  # noqa: E731
    eyes = []
    for s in (-1, 1):
        kindof = d["ear"]
        if kindof in ("up", "bat"):
            r, h = (.066, .165) if d["n"] == "coyote" else (.055, .135) if kindof == "up" else (.062, .15)
            o, t = at(-.01, .085, s * .068), at(-.02, .085 + h, s * (.085 if kindof == "up" else .13))
            side = at(0, 0, s * 1) - at(0, 0, 0)
            side /= np.linalg.norm(side)
            fr = at(1, 0, 0) - at(0, 0, 0)
            fr /= np.linalg.norm(fr)
            side, fr = side * .80 - fr * .60, fr * .80 + side * .60      # they listen half to the side

            def ear(u, v, o=o, t=t, side=side, fr=fr, r=r):
                w_ = r * big * H * np.sqrt(np.clip(1 - v ** (1.6 if kindof == "up" else 3), 0, 1)) * 1.1
                a = (u - .5) * 2
                return o + np.outer(v, t - o) + np.outer(a * w_, side) + np.outer(-(1 - a ** 2) * r * .5 * big * H * (1 - v * .5), fr)
            k.grid(ear, 6, 6, FUR, thick=.010 * H + .002, tint=lambda u, v: (base if d["n"] != "corgi" else base) * (.85 + .2 * u)[:, None])
        else:
            drop = {"flop": .17, "tip": .085}[kindof]
            o = at(.0, .070, s * .080)

            def ear(u, v, o=o, s=s):
                a = (u - .5) * 2
                wd = .055 * (1.1 - .15 * v) * np.sqrt(np.clip(1.02 - v ** 4, 0, 1))
                out = .030 * np.sin(np.clip(v * 2.4, 0, 1.57)) + (.02 * v if kindof == "tip" else 0)
                q = np.stack([look(f_, u_, s_) for f_, u_, s_ in zip(-.005 + a * wd + .02 * v, .072 - drop * np.clip(v, 0, 1) ** 1.2 + (.030 * np.sin(v * 3) if kindof == "tip" else .012 * np.sin(v * 3)), s * (.083 + out))])
                return np.column_stack([q[:, 2], -q[:, 0], q[:, 1]]) * H
            k.grid(ear, 5, 7, FUR, thick=.012 * H + .002 + d["tuft"] * .5, tint=lambda u, v: (dark if d["n"] in ("retriever", "spotted", "terrier") else base) * (.8 + .3 * v)[:, None])
        # an eye: brown and wet, black in its middle, in a dark rim that hides half of it
        r = .0150 * H * big + .001
        to = at(1, .06, s * .62) - at(0, 0, 0)
        to /= np.linalg.norm(to)
        q = skin(at(.03, .026, s * .030), to, r)
        eyes.append((q, r * 1.35))
        ball(k, q, r, EYE.but(tint=lin(d.get("eye", "#2c1609"))), 9), ball(k, q + to * r * .34, r * .74, EYE, 8)
        side = np.cross(to, [0, 0, 1])
        side /= np.linalg.norm(side)
        up_ = np.cross(side, to)
        lid = Mat("leather", "#191412", .6, wear=0, dirt=0)
        a = np.linspace(0, TAU, 12)[:-1]
        k.tube([q + to * r * .30 + r * (1.06 * math.cos(z) * side + .80 * math.sin(z) * up_) for z in a], .24 * r, lid, 5, closed=True, up=to, simplify=False)
    # nose: broad, with two holes; and the line of the mouth
    fwd, across = at(1, 0, 0) - at(0, 0, 0), at(0, 0, 1) - at(0, 0, 0)
    fwd, across = fwd / np.linalg.norm(fwd), across / np.linalg.norm(across)
    r = .021 * H * big
    q = skin(at(tip - .06, -.014, 0), at(1, .1, 0) - at(0, 0, 0), r)
    for s in (-1, 1):
        ball(k, q + across * s * r * .42, r * .86, NOSE, 9, sz=.86), ball(k, q + across * s * r * .62 + fwd * r * .62 - [0, 0, r * .12], r * .30, NOSE.but(tint=lin("#050404")), 6)
        line = [skin(at(tip - .050 - f, -.052 - .10 * f, 0), across * s + [0, 0, -.22] + fwd * max(0, .9 - 14 * f), .0016 * H) for f in np.linspace(0, .075 + .06 * sn, 6)]
        k.tube(line, .0042 * H * big, Mat("leather", "#17100e", .7, wear=0, dirt=0), 4, simplify=False)
    eyes += [(q, r * 1.5)]
    long = (.050 + 1.1 * d["tuft"]) * (H / .5) ** .6
    grown = lambda P: long * (1 - .45 * bald(P))  # noqa: E731
    strands(1150, grown, eyes, int(d["n"] in ("poodle", "mop", "terrier")), (lambda P: bald(P) > .5) if fuzzy else (lambda P: np.ones(len(P), bool)), lambda P: (2.6 if fuzzy else 1.9) - (1.3 if fuzzy else .8) * bald(P))
    if "leash" not in d:
        return
    k.centre = (0, 0)      # items_hills.py puts the dog so that the loop comes round the post
    # collar and lead
    nn, hh = P3(*neck) * H, hc
    ax = (hh - nn) / np.linalg.norm(hh - nn)
    c = nn + (hh - nn) * .38
    e1 = np.cross(ax, [1, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    r = (nk * 1.06) * H + .004 + d["tuft"] * .45
    band = Mat("canvas", d["leash"], .8, wear=.1, dirt=.2)
    a = np.linspace(0, TAU, 25)[:-1]
    k.tube([c + r * (math.cos(t) * e1 + math.sin(t) * e2) for t in a], .0085 * (H / .5) ** .5, band, 7, closed=True, up=ax, simplify=False)
    ring = c + r * (e2 if (e2 @ [0, -1, -1]) > 0 else -e2) * 1.02
    k.tube(np.array(circle(.011, 9)) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]) + ring + [0, -.006, -.012], .0018, Mat("steel", "#c9cbcc", .25, wear=.1), 5, closed=True, up=(0, 1, 0), detail=True)
    end = np.array([.62, 0, .40])
    low = np.array([.30, ring[1] * .5 - .05, .012])
    path = spline([ring + [0, 0, -.02], ring * [1, 1, .5] + [.07, -.03, 0], low + [-.12, -.05, 0], low, low + [.16, .10, 0], end * [.96, 1, .35] + [0, .03, 0], end + [-.045, 0, 0]], 5)
    path[:, 2] = np.maximum(path[:, 2], .006)
    k.tube(path, .0042, band, 5, simplify=False), k.tube([end + [.05 * math.cos(t), .05 * math.sin(t), .012 * math.cos(t)] for t in a], .0042, band, 5, closed=True, up=(0, 0, 1), simplify=False)


CATS = [("#8a7f70", "#3a332c", "#cfc6b6", "tabby"), ("#1c1b1c", "#121112", "#2a282a", "plain"), ("#c4803e", "#8f5222", "#ecd8bc", "tabby"), ("#e9e5dc", "#2f2d2c", "#f4f1ea", "cow"), ("#1b1a1b", "#141314", "#ece8df", "tuxedo"), ("#3a2c24", "#b0682c", "#e0d4c4", "cow"), ("#ddd0b8", "#3f2f26", "#eee6d6", "point"), ("#74777d", "#5c5f65", "#8f9297", "plain"), ("#a89a86", "#6a5c4a", "#e6dece", "tabby")]


@kind("cat", len(CATS), {"stoop": 2, "window_sill": 5, "front_yard": 1, "balcony": 1}, "animals", scale=(.94, 1.08), budget=6500, coarse=460)
def cat(k):
    """a cat that sits and looks: tail round its feet, beside it or hanging; tabbies, black ones, one like a cow, a siamese"""
    n = k.n
    c = [lin(x) for x in CATS[n][:3]]
    mode = CATS[n][3]
    H = .30
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H) + ((flat,) if flat else ()))  # noqa: E731
    fat = k.each([1.0, .92, 1.15, 1.05, 1.0, .95, .9, 1.2, 1.0])
    add((-.20, .24), (-.08, .48), .235 * fat, .185 * fat, (0, 1.0)), add((-.08, .48), (.06, .72), .175 * fat, .125)
    add((.06, .72), (.12, .88), .115, .098)
    for s in (-1, 1):
        add((.05, .56, s * .075), (.09, .30, s * .075), .070, .046), add((.09, .30, s * .075), (.14, .045, s * .065), .042, .036), add((.13, .038, s * .065), (.18, .034, s * .065), .040, .040)
        add((-.18, .20, s * .14), (.05, .20, s * .175), .155 * fat, .085), add((.0, .05, s * .175), (.14, .038, s * .155), .046, .044)
    t = {0: [(-.42, .08, 0), (-.40, .045, .22), (-.18, .045, .36), (.10, .045, .33), (.24, .045, .14)], 1: [(-.42, .08, 0), (-.62, .05, -.10), (-.80, .05, -.02), (-.92, .05, .12)], 2: [(-.42, .08, 0), (-.36, .045, -.24), (-.10, .045, -.36), (.16, .045, -.28), (.24, .045, -.10)]}[n % 3]
    for i, (a, b) in enumerate(zip(t, t[1:])):
        add(a, b, .046 - .004 * i, .042 - .004 * i)
    turn = k.each([.3, -.5, .1, .6, -.2, .5, -.6, 0, -.3])
    h0 = (.16, .97)
    cs, sn = math.cos(turn), math.sin(turn)
    look = lambda f, u, s: (h0[0] + f * cs - s * sn, h0[1] + u, s * cs + f * sn)  # noqa: E731
    add(look(-.02, 0, 0), look(.045, -.005, 0), .125, .112), add(look(.06, -.04, 0), look(.105, -.045, 0), .066, .050)
    for s in (-1, 1):
        add(look(.06, -.045, s * .04), look(.09, -.05, s * .03), .046, .036)
    face = P3(*look(.11, -.04, 0)) * H

    def coat(V):
        f, u, s = -V[:, 1] / H, V[:, 2] / H, V[:, 0] / H
        q = vnoise(V, .02, n + 3, 2)
        w = np.zeros(len(V))
        if mode == "tabby":
            w = np.clip(np.sin(u * 34 + 5 * np.abs(s) + 3.5 * q) * 2 - .5, 0, 1) * np.clip((np.abs(s) + .25 - f) * 5, 0, 1)
        elif mode == "cow":
            w = (vnoise(V, .055, n * 7, 1) > .52).astype(float)
        elif mode == "point":
            w = np.clip(1 - np.linalg.norm(V - face, axis=1) / (.10 * H) + .4, 0, 1) + np.clip((.13 - u) * 9, 0, 1)
        o = c[0] * (1 - w[:, None]) + c[1] * w[:, None]
        if mode in ("tabby", "tuxedo"):
            p = np.clip((f - .06) * 12, 0, 1) * np.clip((.80 - u) * 8, 0, 1) * np.clip((.075 - np.abs(s)) * 22 + q, 0, 1)
            p = np.maximum(p, np.clip((.10 - u) * 18, 0, 1) * (np.linalg.norm(V[:, :2] / H - [0, -.12], axis=1) < .20))
            p = np.maximum(p, np.clip((.085 - np.linalg.norm(V / H - face / H, axis=1)) * 22, 0, 1))[:, None]
            o = o * (1 - p) + c[2] * p
        return o * (.78 + .44 * vnoise(V * [1, 1, .5], .010, 9, 2))[:, None]
    skin, strands = flesh(k, J, FUR.but(scale=.35), coat, cell=.0140, melt=.016, rough=.004, grain=.02, floor=0, seed=n, under=lambda P: np.full(len(P), .75))
    eyes = []
    at = lambda f, u, s: P3(*look(f, u, s)) * H  # noqa: E731
    fr, side = at(1, 0, 0) - at(0, 0, 0), at(0, 0, 1) - at(0, 0, 0)
    fr, side = fr / np.linalg.norm(fr), side / np.linalg.norm(side)
    for s in (-1, 1):
        o, t_ = at(-.01, .075, s * .070), at(-.005, .195, s * .098)
        k.grid(lambda u, v, o=o, t_=t_: o + np.outer(v, t_ - o) + np.outer((u - .5) * 2 * .052 * H * (1 - v) ** .8, side) + np.outer((1 - (2 * u - 1) ** 2) * -.026 * H * (1 - v), fr), 4, 4, FUR, thick=.003, tint=lambda u, v: np.repeat((c[1] if mode in ("point",) else c[0])[None], len(u), 0))
        q = skin(at(.02, .016, s * .030), fr + side * s * .42 + [0, 0, .10], .0070)
        ball(k, q, .0070, Mat("ceramic", k.each(["#8a7a2c", "#94801f", "#8f6420", "#5c7a44", "#7c8a30", "#94801f", "#47718f", "#8f6f22", "#67804a"]), .05, wear=0, dirt=0), 9)
        eyes.append((q, .0125))
        ball(k, q + (fr + side * s * .3) * .0040, .0033, EYE, 7, sz=1.7)
        k.tube([q + fr * .0022 + side * .0074 * math.cos(z) + np.array([0, 0, .0056 * math.sin(z)]) for z in np.linspace(0, TAU, 11)[:-1]], .0016, Mat("leather", "#241c18", .6, wear=0, dirt=0), 4, closed=True, up=fr, simplify=False)
        for i in range(3):      # whiskers
            a = at(.13, -.045 + .008 * i, s * .035)
            k.tube([a, a + side * s * .035 + fr * .004 + [0, 0, .004 * (i - 1)]], .0003, Mat("plastic", "#e9e6de", .4, wear=0, dirt=0), 3, detail=True)
    ball(k, skin(at(.05, -.030, 0), fr, .0045), .0045, Mat("leather", "#8a4a46" if mode not in ("plain",) else "#1b1718", .5, wear=0, dirt=0), 7, sz=.7)
    head_ = at(.03, 0, 0)
    strands(1050, lambda P: np.where(np.linalg.norm(P - head_, axis=1) < .15 * H, .017, np.where(P[:, 2] < .10 * H, .014, .030)), [*eyes, (at(.12, -.035, 0), .011)], 0, lambda P: (np.linalg.norm(P - head_, axis=1) < .15 * H) | (P[:, 2] < .10 * H) | (n % 3 > 0),
            lambda P: np.full(len(P), 1.9))


@kind("squirrel", 4, {"park": 3, "tree_bed": 1, "yard": 1}, "animals", scale=(.92, 1.08), budget=5200, coarse=380)
def squirrel(k):
    """a grey or a fox squirrel: sitting up with something in its hands, or on all fours with its nose down"""
    n = k.n
    base, pale, dark = [lin(c) for c in k.each([("#6d665b", "#c9c2b4", "#524c43"), ("#8a5a34", "#c8925a", "#5f3c20"), ("#6f6a62", "#cfc9bc", "#4a463f"), ("#94653a", "#d0a068", "#6a4424")])]
    H = .19
    J = []
    add = lambda a, b, r, s: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H))  # noqa: E731
    if n % 2 == 0:
        add((-.10, .25), (.02, .60), .235, .17), add((.02, .60), (.10, .86), .14, .11), add((.10, .88), (.16, .90), .125, .115), add((.18, .88), (.28, .85), .075, .040)
        for s in (-1, 1):
            add((-.05, .20, s * .13), (.10, .18, s * .17), .14, .08), add((.02, .05, s * .15), (.24, .035, s * .13), .045, .035), add((.08, .62, s * .11), (.17, .48, s * .11), .055, .038), add((.17, .48, s * .11), (.25, .60, s * .035), .035, .030)
        hd, tl = (.14, .90), [(-.28, .10), (-.46, .30), (-.42, .64), (-.30, .92), (-.38, 1.16), (-.54, 1.18)]
    else:
        add((-.30, .34), (.10, .34), .20, .165), add((.10, .34), (.34, .34), .15, .105), add((.38, .33), (.44, .32), .118, .108), add((.46, .30), (.56, .24), .07, .038)
        for s in (-1, 1):
            add((-.32, .28, s * .12), (-.18, .18, s * .18), .15, .075), add((-.26, .05, s * .17), (-.04, .035, s * .16), .045, .035), add((.12, .28, s * .12), (.20, .06, s * .13), .06, .035), add((.20, .045, s * .13), (.28, .035, s * .13), .035, .032)
        hd, tl = (.42, .33), [(-.48, .34), (-.70, .46), (-.92, .62), (-1.12, .60), (-1.28, .48)]
    r = [.05, .13, .16, .16, .12, .05]
    for i, (a, b) in enumerate(zip(tl, tl[1:])):
        add(a, b, r[i] * .9, r[i + 1] * .9)

    def coat(V):
        f, u = -V[:, 1] / H, V[:, 2] / H
        q = vnoise(V, .012, n, 2)[:, None]
        w = np.clip(np.minimum((f - .10) * 7, (.70 - u) * 7) if n % 2 == 0 else (.24 - u) * 8, 0, 1)[:, None] * (.6 if n % 2 else .85)      # only the belly is pale
        o = base * (1 - w) + pale * w
        t = (np.min([np.linalg.norm(V / H - P3(*p), axis=1) for p in tl[1:]], 0) < .22)[:, None]
        e = np.min([np.linalg.norm(V / H - P3(*p), axis=1) for p in tl[1:]], 0)[:, None]
        o = np.where(t, dark * (1 - .5 * np.clip(e * 7 - .5, 0, 1)) + pale * .5 * np.clip(e * 7 - .5, 0, 1), o)
        return o * (.86 + .28 * q)
    skin, strands = flesh(k, J, FUR.but(scale=.3), coat, cell=.0084, melt=.010, rough=.007, grain=.012, floor=0, seed=n, under=lambda P: np.full(len(P), .7))
    eyes = []
    for s in (-1, 1):
        ball(k, P3(hd[0] - .02, hd[1] + .13, s * .075) * H, .0085, FUR.but(tint=base), 8, sz=1.4)
        eyes.append((skin(P3(hd[0] + .05, hd[1] + .02, s * .02) * H, (s, -.45, .15), .0052), .0105))
        ball(k, eyes[-1][0], .0056, EYE, 8)
    strands(900, lambda P: .010 + .022 * np.clip((P[:, 1] - .055) * 30, 0, 1), eyes, 0, lambda P: P[:, 1] < .06)
    if n % 2 == 0:
        ball(k, P3(.27, .62, 0) * H, .0095, Mat("wood", "#8a5a2c", .5, wear=0, dirt=.1), 9)


@kind("crows", 5, {"roof": 1, "park": 2, "parking_lot": 1, "sidewalk_home": .5}, "bird", scale=(.95, 1.06), budget=7500)
def crows(k):
    """one to three crows; they look at you"""
    for i, (x, y, rz) in enumerate(k.each([[(0, 0, 20)], [(0, 0, -60), (.45, .22, 130)], [(0, 0, 80), (-.36, .30, 10), (.30, .42, 210)], [(0, 0, 200)], [(0, 0, 0), (.6, -.1, 160)]])):
        with k.at(x, y, 0, rz=rz):
            bird(k, k.u(.43, .47), "#17171a", "#1b1c22", "#121216", "#16161a", "#0f0f10", "#121213", None, k.u(-.3, .5), k.u(-.9, .9), k.u(-.10, .04), k.u(.86, .96))


# ------------------------------------------------------------------ on the water
@kind("sea_lion", 7, {}, "harbour", scale=(.85, 1.15), budget=7000, coarse=620)
def sea_lion(k):
    """California sea lions on a float: asleep on the side or the belly, or up on their flippers with the nose in the air; some dark and wet, some dry and brown"""
    n = k.n
    L = k.each([2.1, 1.7, 1.9, 2.3, 1.6, 1.8, 2.0])
    c, wet = lin(k.each(["#4a3626", "#8a6a48", "#3a2a1e", "#5a4430", "#a0805a", "#2f241b", "#6f5338"])), n in (0, 2, 5)
    up = n in (0, 3, 5)
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * L, P3(*b) * L, r * L, s * L) + ((flat,) if flat else ()))  # noqa: E731
    if up:
        P = [(-.50, .035, 0), (-.34, .075, .01), (-.12, .13, .02), (.08, .20, .01), (.20, .33, 0), (.24, .43, 0)]
        R = [.030, .075, .118, .125, .088, .060]
        hd = [(.24, .44, 0), (.285, .485, .0), (.355, .53, 0)]
    else:
        b = .05 * (1 if n % 2 else -1)
        P = [(-.50, .035, b), (-.34, .07, .6 * b), (-.12, .108, -b), (.08, .115, -b), (.24, .085, .4 * b), (.33, .065, b)]
        R = [.030, .070, .112, .116, .078, .056]
        hd = [(.34, .062, b), (.40, .060, 1.3 * b), (.475, .042, 1.6 * b)]
    for a, b_, r, s in zip(P, P[1:], R, R[1:]):
        add(a, b_, r, s, (2, 1.12) if not up else None)
    add(hd[0], hd[1], .058, .056), add(hd[1], hd[2], .044, .028)

    def coat(V):
        q = vnoise(V, .16, n, 3)
        fold = vnoise(V * [1, 3.0, 1], .10, n + 5, 2)
        lowr = np.clip(1 - V[:, 2] / (.05 * L), 0, 1)
        return c * ((.62 + .5 * q + .28 * fold) * (1 - .4 * lowr))[:, None]
    skin = Mat("leather" if wet else "fleece", "#ffffff", .28 if wet else .8, wear=0, dirt=.05, var=.02, scale=1.2, dust=0)
    flesh(k, J, skin, coat, cell=.0316 * L / 2, melt=.035 * L, rough=.012 * L, grain=.10, floor=0, seed=n)
    dk = skin.but(tint=c * .55)

    def flip(o, d, w, ln, bow=.0):      # a flipper: blade from o along d
        o, d = P3(*o) * L, P3(*d)
        d = d / np.linalg.norm(d)
        sd = np.cross(d, [0, 0, 1.0])
        sd /= np.linalg.norm(sd)
        k.grid(lambda u, v: np.maximum(o + np.outer(v * ln * L, d) + np.outer((u - .5) * w * L * (1.05 - .55 * v ** 2) * np.sqrt(np.clip(1.04 - v ** 6, 0, 1)), sd) + np.outer(-.22 * w * L * v ** 1.5, sd) + np.outer(bow * L * np.sin(v * math.pi), [0, 0, 1]), [-9, -9, .012]), 6, 8, dk, thick=.022 * L / 2)
    for s in (-1, 1):
        if up:
            flip((.10, .15, s * .10), (.05, -.13, s * .20), .13, .26)
        else:
            flip((.06, .05, s * .09 + P[3][2]), (-.35, -.02, s * .9), .13, .24, .02)
        flip((-.47, .03, s * .03 + P[0][2]), (-.9, -.01, s * .35), .075, .15)
        e = P3(*hd[1]) * L
        f = P3(*hd[2]) * L - e
        f /= np.linalg.norm(f)
        sd = np.cross(f, [0, 0, 1.0])
        ball(k, e + f * .025 * L + sd * s * .040 * L + [0, 0, .028 * L], .0085 * L, EYE, 8)
        k.tube([e - f * .02 * L + sd * s * .050 * L + [0, 0, .012 * L], e - f * .045 * L + sd * s * .058 * L], .006 * L, dk, 5, detail=True)
        for i in range(5):
            a = P3(*hd[2]) * L - f * .012 * L + sd * s * .020 * L - [0, 0, .004 * i]
            k.tube([a, a + sd * s * .07 * L + f * .01 * (i - 2) - [0, 0, .02]], .0009, Mat("plastic", "#d8ccb4", .5, wear=0, dirt=0), 3, detail=True)
    ball(k, P3(*hd[2]) * L + (P3(*hd[2]) - P3(*hd[1])) * L * .30, .016 * L, NOSE, 9, sz=.8)


@kind("pelican", 5, {}, "harbour", scale=(.94, 1.06), budget=6000, coarse=460)
def pelican(k):
    """brown pelicans at rest: the bill laid on the breast, or held out; two grown, two young, one asleep"""
    n = k.n
    body, neck, headc, bill = k.each([("#6f6a62", "#5a2f22", "#f0e8cc", "#b08a5c"), ("#7a7268", "#efe9d8", "#efe0a8", "#a8764a"), ("#6a5a48", "#8a7660", "#8a7864", "#8a7a68"), ("#74695a", "#94836c", "#9a8a76", "#94826c"), ("#6f6a62", "#efe9d8", "#f0e4b8", "#b08a5c")])
    cb, cn, ch = lin(body), lin(neck), lin(headc)
    H = .92
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H) + ((flat,) if flat else ()))  # noqa: E731
    add((.10, .34), (-.22, .32), .150, .120), add((-.22, .32), (-.44, .24), .10, .045, (2, 1.5))
    N = spline([(.16, .38, 0), (.27, .50, 0), (.20, .68, 0), (.10, .80, 0), (.15, .92, 0)] if n != 4 else [(.12, .40, 0), (.18, .50, 0), (.10, .56, 0), (.04, .60, 0), (.08, .64, 0)], 3)
    rr = np.interp(np.linspace(0, 1, len(N)), [0, .3, .7, 1], [.085, .055, .042, .050])
    for a, b, r, s in zip(N, N[1:], rr, rr[1:]):
        add(a, b, r, s)
    hd = N[-1]
    add((hd[0], hd[1]), (hd[0] + .07, hd[1] + .005), .054, .040)

    def coat(V):
        u, f = V[:, 2] / H, -V[:, 1] / H
        t = np.clip((np.min([np.linalg.norm(V / H - P3(*p), axis=1) for p in N[4:]], 0) < .075) * 1.0, 0, 1)[:, None]
        h = np.clip((.10 - np.linalg.norm(V / H - P3(hd[0], hd[1]), axis=1)) * 14, 0, 1)[:, None]
        q = cb * (.65 + .6 * vnoise(V * [1, .3, 1], .03, n, 2))[:, None]
        q = q * (1 - t) + cn * t
        return q * (1 - h) + ch * h
    fe = Mat("fleece", "#ffffff", .8, wear=0, dirt=.05, var=.02, dust=0, scale=.6)
    flesh(k, J, fe, coat, cell=.021, melt=.035, floor=None, seed=n)
    for s in (-1, 1):      # folded wings with their long feathers
        def wing(u, v, s=s):
            return np.column_stack([s * (.105 + .055 * np.sin(np.clip(v * 1.25, 0, 1) * math.pi) - .03 * v) * H * (1 - .25 * u ** 2), -(.16 - .66 * v) * H, (.46 - .10 * v - u * .24 * (1 - .75 * v)) * H + .006 * np.sin(u * 26)])
        k.grid(wing, 9, 9, fe, thick=.012, tint=lambda u, v: cb * (.55 + .55 * (np.sin(u * 30 + 2) > -.3) * (1 - .45 * v) + .2 * (1 - v))[:, None])
        k.tube([P3(-.02, .22, s * .06) * H, P3(.0, .10, s * .065) * H, P3(.02, .012, s * .065) * H], .013, Mat("leather", "#4a4640", .6, wear=0, dirt=.2), 7)
        k.grid(lambda u, v, s=s: np.column_stack([(s * .065 + (u - .5) * .13 * v ** .7) * H, -(.0 + .13 * v) * H, .010 + 0 * u]), 3, 3, Mat("leather", "#4a4640", .6, wear=0, dirt=.2), thick=.007)
        ball(k, P3(hd[0] + .055, hd[1] + .014, s * .036) * H, .0072, Mat("ceramic", "#d8c8a0", .1, wear=0, dirt=0), 8), ball(k, P3(hd[0] + .058, hd[1] + .014, s * .0405) * H, .0042, EYE, 6)
    tip = np.array([.26, -.34]) if n in (0, 1, 3) else np.array([.36, -.10]) if n == 2 else np.array([.20, -.26])      # the bill
    o = np.array([hd[0] + .09, hd[1] - .005])
    d = tip / np.linalg.norm(tip)
    up_ = np.array([-d[1], d[0]])
    bl = lin(bill)

    def upper(u, v):
        w = .026 * (1 - .65 * v)
        q = o + np.outer(v * np.linalg.norm(tip), d) + np.outer(.012 * (1 - (2 * u - 1) ** 2) * (1 - .5 * v) - .010 * np.clip(v - .92, 0, 1) * 12, up_)
        return np.column_stack([(u - .5) * 2 * w * H, -q[:, 0] * H, q[:, 1] * H])

    def pouch(u, v):
        w = .026 * (1 - .65 * v)
        a = (u - .5) * math.pi
        dp = .055 * np.sin(np.clip(v * 1.1, 0, 1) * math.pi) ** .7 + .006
        q = o + np.outer(v * np.linalg.norm(tip) * .97, d) - np.outer(np.cos(a) * dp, up_)
        return np.column_stack([np.sin(a) * w * H, -q[:, 0] * H, q[:, 1] * H])
    k.grid(upper, 4, 10, Mat("leather", bl, .5, wear=0, dirt=.1), thick=.006), k.grid(pouch, 6, 10, Mat("leather", bl * [.62, .5, .42], .6, wear=0, dirt=.1), thick=.004)


@kind("cormorant", 5, {}, "harbour", scale=(.95, 1.05), budget=5200, coarse=420)
def cormorant(k):
    """black, upright, three of them with the wings hung out to dry"""
    n = k.n
    H = .74
    c = lin(k.each(["#17191a", "#1b1a18", "#141718", "#3a3028", "#181a1b"]))
    J = []
    add = lambda a, b, r, s: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H))  # noqa: E731
    add((-.10, .30), (.05, .52), .118, .108), add((-.10, .30), (-.24, .10), .085, .035)
    N = spline([(.07, .58, 0), (.15, .70, 0), (.10, .84, 0), (.11, .97, 0)], 4)
    rr = np.interp(np.linspace(0, 1, len(N)), [0, .4, 1], [.075, .042, .037])
    for a, b, r, s in zip(N, N[1:], rr, rr[1:]):
        add(a, b, r, s)
    hd = N[-1]
    t = k.each([.5, -.7, .2, -.3, .9])
    f2 = lambda f, u, s=0.0: (hd[0] + f * math.cos(t) - s * math.sin(t), hd[1] + u, s * math.cos(t) + f * math.sin(t))  # noqa: E731
    add(f2(0, 0), f2(.06, .012), .042, .033)
    fe = Mat("fleece", "#ffffff", .6, wear=0, dirt=.05, var=.02, dust=0, scale=.6)
    flesh(k, J, fe, lambda V: c * (.6 + .8 * vnoise(V * [1, 1, .4], .025, n, 2))[:, None] + lin("#20382f") * .10, cell=.0155, melt=.03, seed=n)
    k.tube([P3(*f2(.085, .012)) * H, P3(*f2(.20, .010)) * H, P3(*f2(.215, -.008)) * H], [.011, .006, .003], Mat("plastic", "#8a7a5a", .4, wear=0, dirt=.1), 6)
    k.grid(lambda u, v: np.stack([np.array(P3(*f2(.04 + .09 * v, -.012, 0))) for u, v in zip(u, v)]) * H + np.column_stack([(u - .5) * .040 * (1 - .6 * v), 0 * u, -.010 * np.sin(u * math.pi)]), 3, 3, Mat("leather", "#d98a2a", .5, wear=0, dirt=0), thick=.006)
    for s in (-1, 1):
        ball(k, P3(*f2(.05, .018, s * .030)) * H, .0045, Mat("ceramic", "#2f9a7a", .08, wear=0, dirt=0), 7)
        k.tube([P3(-.04, .24, s * .06) * H, P3(-.03, .012, s * .065) * H], .010, Mat("leather", "#141414", .6, wear=0, dirt=.2), 6)
        k.grid(lambda u, v, s=s: np.column_stack([(s * .065 + (u - .5) * .15 * v ** .7) * H, -(-.05 + .15 * v) * H, .008 + 0 * u]), 3, 3, Mat("leather", "#141414", .6, wear=0, dirt=.2), thick=.006)
        if n in (0, 2, 4):      # open wings, the feathers apart at the ends
            def wing(u, v, s=s):
                span = np.array([.06, .30, .52, .60])
                x = np.interp(u, [0, .4, .8, 1], span)
                top = np.interp(u, [0, .4, .8, 1], [.56, .70, .60, .50])
                deep = np.interp(u, [0, .3, .7, 1], [.26, .30, .30, .10]) * (1 + .10 * np.sign(np.sin(u * 44)) * v)
                return np.column_stack([s * x, .02 + .06 * u + .03 * v + .02 * np.sin(u * 5 + n), top - v * deep]) * H
            k.grid(wing, 22, 5, fe, thick=.008, tint=lambda u, v: np.outer(.5 + .7 * (np.sin(u * 44) > -.6) + .25 * v, c))
        else:
            k.grid(lambda u, v, s=s: np.column_stack([s * (.085 + .030 * np.sin(v * math.pi)) * (1 - .2 * u ** 2), -(.06 - .28 * v) - .02 * u, .56 - .44 * v - u * .12 * (1 - v)]) * H, 6, 8, fe, thick=.010, tint=lambda u, v: np.outer(.6 + .6 * (np.sin(u * 22) > -.3), c))

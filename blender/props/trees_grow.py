"""Grows one tree from a seed and a dict of traits: skeleton, welded trunk with roots, twigs, leaves. No two seeds give the same tree.

Order of growth: trunk, limbs towards the leaf masses of the crown, branches to the clumps of every mass, fine twigs to points on
each clump (space colonisation), whorls and leafy twigs from the scans' atlas at the ends. Pipe model for the thickness.
Trunk, limbs and roots are one closed surface (voxel union, smoothed at the forks), so there are no tubes stuck into tubes.
"""
import math

import bpy
import numpy as np

import trees_kit as K

unit = K.unit
KD = K.KD
UP = np.array([0, 0, 1.0])


# ------------------------------------------------------------------ crown

class Crown:
    """the outline: a profile over the height, lobed round the axis, leaning, cut by planes (houses, wires, trucks)"""

    def __init__(self, sp, rng):
        self.sp, self.H, self.hb, self.R = sp, sp["H"], sp["hb"], sp["R"]
        self.clear = clear(sp, np.random.default_rng(sp["seed"] + 77)) if sp.get("street") else (lambda p: np.full(np.shape(p)[:-1], float(sp["floor"]))) if sp.get("floor") else None
        self.prof = np.array(sp["prof"], float)
        self.a = [(m, a * rng.uniform(.5, 1.3), rng.uniform(0, 6.28), rng.uniform(-1.5, 1.5)) for m, a in zip((1, 2, 3, 5), sp.get("uneven", (.12, .10, .08, .05)))]
        self.lean = np.array([*sp.get("lean", (0, 0)), 0.0])
        self.cuts = [(unit(np.array(c[:3], float)), float(c[3])) for c in sp.get("cuts", [])]
        # (azimuth of the wires in degrees, height of the lowest point, half angle, side offset): the V cut out round wires
        self.notch = []
        # Hand shears don't cut a ball: places cut too deep or left standing, (number, depth as a share of the radius, half width in radians)
        n, deep, wide = sp.get("dents", (0, 0, 1))
        self.dents = [(unit(rng.normal(size=3) * [1, 1, .8] + [0, 0, .1]), deep * rng.uniform(.45, 1.3) * (1 if i % 3 else -.6), wide * rng.uniform(.6, 1.4)) for i in range(n)]
        # an underside that hangs lower on one side, in lobes (metres)
        self.under = (sp["under"], rng.uniform(0, 6.28, 3)) if sp.get("under") else (0.0, np.zeros(3))
        for az, z, half, off in sp.get("notch", []):
            t, h = math.radians(az), math.radians(half)
            x = np.array([-math.sin(t), math.cos(t), 0])                 # across the wires
            q = x * off + UP * z
            self.notch.append((q, x * math.cos(h) - UP * math.sin(h), -x * math.cos(h) - UP * math.sin(h)))

    def axis(self, z):
        k = np.clip((np.asarray(z, float) - self.sp.get("fork", 0)) / (self.H - self.sp.get("fork", 0)), 0, 1)
        return self.lean * (k ** self.sp.get("leanpow", 1.0))[..., None]

    def rho(self, az, z):
        k = np.clip((z - self.hb) / (self.H - self.hb), 0, 1)
        f = 1.0
        for m, a, p, t in self.a:
            f = f + a * np.sin(m * az + p + t * k * 3)
        if self.dents:
            e = (k - .5) * 2.8
            v = np.stack(np.broadcast_arrays(np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)), -1)
            for d, deep, wide in self.dents:
                f = f - deep * np.exp(-(np.arccos(np.clip(v @ d, -1, 1)) / wide) ** 2)
        return np.interp(k, self.prof[:, 0], self.prof[:, 1]) * self.R * f

    def low(self, az):
        """how far above hb the crown begins on this side"""
        a, p = self.under
        return a * (.5 + .34 * np.sin(az + p[0]) + .24 * np.sin(2 * az + p[1]) + .18 * np.sin(5 * az + p[2]))

    def depth(self, p):
        """distance to the outline, positive inside (rough)"""
        p = np.atleast_2d(p)
        q = p - self.axis(p[:, 2])
        az = np.arctan2(q[:, 1], q[:, 0])
        d = self.rho(az, p[:, 2]) - np.hypot(q[:, 0], q[:, 1])
        d = np.minimum(d, np.minimum(self.H - p[:, 2], p[:, 2] - self.hb - self.low(az)))
        for n, o in self.cuts:
            d = np.minimum(d, o - p @ n)
        if self.clear:
            d = np.minimum(d, p[:, 2] - self.clear(p))
        return np.minimum(d, self.open(p))

    def open(self, p):
        """how far a point is out of every notch (negative inside one)"""
        d = np.full(len(p), 9.0)
        for q, a, b in self.notch:
            d = np.minimum(d, np.maximum((p - q) @ a, (p - q) @ b))
        return d

    def masses(self, rng):
        """leaf masses: centres and half axes, spread over the outer crown"""
        sp = self.sp
        lo, hi = sp.get("mass", (.24, .40))
        flat = sp.get("flat", .72)
        n = 9000
        z = rng.uniform(self.hb, self.H, n)
        a = rng.uniform(0, 6.283, n)
        r = rng.uniform(lo, hi, n) * self.R * np.interp((z - self.hb) / (self.H - self.hb), [0, .5, 1], sp.get("massz", (1, 1, .8)))
        q = np.sqrt(rng.uniform(sp.get("hollow", .12), 1, n))
        rr = np.maximum(self.rho(a, z) - .8 * r, 0) * q
        P = np.stack([np.cos(a) * rr, np.sin(a) * rr, z], 1) + self.axis(z)
        zc = np.clip(P[:, 2], self.hb + r * flat * .75, self.H - r * flat)
        P[:, 2] = zc
        ok = self.depth(P) > r * .55
        P, r = P[ok], r[ok]
        C, A = [], []
        top = P[:, 2].argmax()
        C.append(P[top])
        A.append(r[top])
        while len(C) < sp["masses"]:
            c = np.array(C)
            d = (np.linalg.norm((P[:, None] - c[None]) / [1, 1, flat], axis=2) / (r[:, None] + np.array(A)[None])).min(1)
            i = int((d + rng.uniform(0, .15, len(P))).argmax())
            if d[i] < sp.get("mingap", .5):
                break
            C.append(P[i])
            A.append(r[i])
        C, r = np.array(C), np.array(A)
        A = np.stack([r, r, r * flat], 1) * rng.uniform(.88, 1.12, (len(r), 3))
        return C, A


def attach(P, D, L, tgt, alpha, down=1.2, clear=0.0):
    """index of the node from which a branch to `tgt` would start: short way, not too far round, not backwards, and no flat limbs
    below `clear`, where people walk (the city saws those off)"""
    v = tgt - P
    d = np.linalg.norm(v, axis=1)
    c = (v * D).sum(1) / np.maximum(d, 1e-6)
    return int((d * (1 + .55 * np.clip(.55 - c, 0, 2)) + alpha * L + down * np.maximum(P[:, 2] - tgt[2], 0)
                + (P[:, 2] < clear) * 11 * np.clip(.8 - (tgt[2] - P[:, 2]) / np.maximum(d, 1e-6), 0, 1)).argmin())


def clear(sp, rng):
    """A tree in a sidewalk is pruned from below: how high its leaves have to hang over each place, metres (the trunk stands at 0, 0; the kerb lies towards -y).
    2.6 m where people walk, more for a tall tree and further out, for streets are steep; 4.3 m over the roadway, as far as the tree has that height to give."""
    H = sp["H"]
    a = min(2.6 + .11 * max(0, H - 5), .57 * H)
    b = max(a, min(5.0, a + .47 * (H - a)))
    wob = waves(rng, 8, .9, 2.4)
    near, far = (.25, 1.0) if H > 7.5 else (.40, 1.4)

    def f(p):
        p = np.asarray(p, float)
        q = p.reshape(-1, 3)
        r = np.hypot(q[:, 0], q[:, 1])
        z = a + .09 * np.clip(r - 1, 0, 3.5) + (b - a) * K.smooth(-q[:, 1], near, far)
        return (z + .10 + .10 * wob(q * [1, 1, 0])).reshape(p.shape[:-1])
    return f


def prune(sk, f, reach, dead, clumps, keep):
    """takes out every twig and branch that ends below f, or that hangs through it on its way. Limbs may cross the air over the roadway bare.
    reach: how far leaves hang below their twig. Returns old number -> new number (-1: gone) and the wounds [(node, direction, tips lost)]"""
    P, par, lvl = np.array(sk.P), np.array(sk.par), np.array(sk.lvl)
    n = len(P)
    low = f(P) - P[:, 2]                                               # so much too low
    own = np.zeros(n)                                                  # length of the way since the limb
    for i in range(1, n):
        own[i] = 0 if lvl[i] < 2 else own[par[i]] + np.linalg.norm(P[i] - P[par[i]])
    out = (lvl >= 2) & (low > 0) & (own > .30) | (lvl == 1) & (low > .5 + .5 * K.smooth(-P[:, 1], .3, 1.2)) & (np.hypot(P[:, 0], P[:, 1]) > 1.1)
    for i in keep:
        out[i] = False
    for i in range(1, n):
        out[i] |= out[par[i]]
    lost = np.zeros(n)
    tip = np.ones(n, bool)
    tip[par[1:]] = False
    bare = low > -reach                                                # no leaves grow here
    for i in range(n - 1, 0, -1):                                      # what bears nothing any more goes too, back to the next living branch
        alive = tip[i] and not bare[i] and not out[i]
        tip[i] = alive or lost[i] < 0
        if tip[i] and not out[i]:
            lost[par[i]] = -1
    out |= ~tip
    out[0] = False
    for i in keep:
        while i > 0 and out[i]:
            out[i] = False
            i = par[i]
    for i in range(1, n):                                              # the trunk stays
        if lvl[i] == 0:
            out[i] = False
    gone = np.zeros(n)
    for i in range(n - 1, 0, -1):
        if out[i]:
            gone[i] += 1
            gone[par[i]] += gone[i]
    new = np.where(out, -1, np.cumsum(~out) - 1)
    wounds = [(int(new[par[i]]), unit(P[i] - P[par[i]]), gone[i]) for i in range(1, n) if out[i] and not out[par[i]]]
    ok = np.nonzero(~out)[0]
    for k in ("P", "par", "lvl", "limb", "D"):
        v = getattr(sk, k)
        setattr(sk, k, [v[i] for i in ok])
    sk.par = [int(new[q]) if q >= 0 else -1 for q in sk.par]
    sk.bare = bare[ok]
    dead_ = {int(new[i]) for i in dead if new[i] >= 0}
    clumps_ = [(c, a, [int(new[i]) for i in ids if new[i] >= 0]) for c, a, ids in clumps if new[ids[-1]] >= 0 or sum(new[i] >= 0 for i in ids) > .6 * len(ids)]
    return new, wounds, dead_, clumps_ or clumps


def skeleton(sp, rng):
    cr = Crown(sp, rng)
    C, A = cr.masses(rng)
    sk = K.Skel()
    path = {}                                                       # length of the way from the ground
    dead = set()

    def grow(pts, par, lvl, limb):
        ids = sk.path(pts, par, lvl, limb)
        for i in ids:
            path[i] = path[sk.par[i]] + np.linalg.norm(sk.P[i] - sk.P[sk.par[i]])
        return ids

    fork = sp["fork"]
    step = .16
    base = sk.add((0, 0, 0), -1, 0, 0, UP)
    path[base] = 0
    # trunk: leans, bends back up, never straight
    lean = np.array([*sp.get("trunk", (0, 0)), 0.0])
    top = np.array([0, 0, fork]) + lean * fork + np.append(rng.normal(0, .03 * fork, 2), 0)
    tr = [base] + grow(K.curve((0, 0, 0), unit(UP + lean * 1.4 + np.append(rng.normal(0, .06, 2), 0)), top, step, rng, sp.get("twob", .018), d1=unit(UP + lean * .6)), base, 0, 0)
    # main limbs
    n1 = min(sp["limbs"], len(C))
    az = np.arctan2(C[:, 1] - top[1], C[:, 0] - top[0])
    order = [0]
    while len(order) < n1:
        rest = [i for i in range(len(C)) if i not in order]
        gap = [min(abs((az[i] - az[j] + math.pi) % (2 * math.pi) - math.pi) for j in order[1:]) if len(order) > 1 else 1.5 for i in rest]
        sc = np.array(gap) + .3 * np.hypot(C[rest][:, 0] - top[0], C[rest][:, 1] - top[1]) / sp["R"] + .15 * (C[rest][:, 2] - sp["hb"]) / (sp["H"] - sp["hb"]) + rng.uniform(0, .3, len(rest))
        v = C[rest] - top
        sc = sc - 2.5 * np.clip(sp.get("lowest", .42) + .06 - v[:, 2] / np.linalg.norm(v, axis=1), 0, 1) * (top[2] < sp["hb"] + .25)     # no flat limb over the sidewalk
        order.append(rest[int(sc.argmax())])
    limb = 0
    mine = {}
    limbs = []
    fz = sp.get("forkzone", .25)
    for k, i in enumerate(order):
        limb += 1
        s = len(tr) - 1 - (0 if k == 0 else int(round(rng.uniform(0, 1) * fz * fork / step)))
        if k and "level" in sp:                                      # conifers: a limb leaves the trunk at about the height of its leaves, not in a fork
            want = C[i][2] - sp["level"] * np.linalg.norm((C[i] - sk.P[tr[-1]])[:2])
            if min(want, C[i][2]) < top[2]:
                s = int(np.abs(np.array([sk.P[q][2] for q in tr]) - want).argmin())
        s = max(s, 1)
        p = sk.P[tr[s]]
        a = math.radians(rng.uniform(*sp.get("fang", (22, 48))) * (.45 if k == 0 else 1))
        h = unit(np.append((C[i] - p)[:2], 0) + 1e-6)
        d0 = unit(h * math.sin(a) + UP * math.cos(a) + .4 * sk.D[tr[s]])
        d1 = unit(unit(C[i] - p) * .7 + UP * sp.get("rise", .4) + rng.normal(0, .15, 3))
        e = C[i] - UP * A[i][2] * .2
        ids = grow(K.curve(p, d0, e, step, rng, sp.get("lwob", .045), d1=d1), tr[s], 1, limb)
        limbs += ids
        mine[i] = ids[-max(3, len(ids) // 3):]
    gone = []
    rest = sorted((i for i in range(len(C)) if i not in order), key=lambda i: np.linalg.norm(C[i] - top))
    for i in rest:
        j = limbs[attach(np.array([sk.P[q] for q in limbs]), np.array([sk.D[q] for q in limbs]), np.array([path[q] for q in limbs]), C[i], sp.get("alpha", .38), clear=sp["hb"] + .4)]
        p = sk.P[j]
        v = C[i] - p
        if p[2] < sp["hb"] + .25 and v[2] / np.linalg.norm(v) < sp.get("lowest", .42):
            if len(gone) < 3 and p[2] > .8:
                gone.append((j, unit(v + UP * .3), rng.uniform(.028, .045)))
            continue
        d0 = unit(.9 * sk.D[j] + 1.0 * unit(C[i] - p) + UP * .32 + rng.normal(0, .12, 3))
        ids = grow(K.curve(p, d0, C[i] - UP * A[i][2] * .2, step, rng, sp.get("lwob", .045) * .9), j, 1, sk.limb[j])
        limbs += ids
        mine[i] = ids[-max(3, len(ids) // 2):]
    # clumps
    clumps = []
    core = np.array([*(cr.axis(sp["hb"] + .4 * (sp["H"] - sp["hb"]))[:2]), sp["hb"] + .30 * (sp["H"] - sp["hb"])])
    dm = set(rng.choice(len(C), min(len(C), int(round(sp.get("deadmass", 0) * len(C)))), replace=False).tolist())
    for i in range(len(C)):
        if i not in mine:
            continue
        out = unit(unit(C[i] - core) + UP * .45)
        n = max(3, int(round(sp.get("clumps", 7) * (A[i][0] / (.32 * sp["R"])) ** 1.4 * rng.uniform(.8, 1.2))))
        v = K.sphere_dirs(int(n * 2.2) + 2) @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
        q = C[i] + A[i] * v * rng.uniform(.62, .95, (len(v), 1))
        ok = cr.depth(q) > -.10
        v, q = v[ok], q[ok]
        o = np.argsort(-(v @ out) + rng.normal(0, .18, len(v)))[:n]
        nodes = list(mine[i])
        for c in q[o]:
            r = A[i].mean() * rng.uniform(*sp.get("clump", (.36, .56)))
            q = attach(np.array([sk.P[x] for x in nodes]), np.array([sk.D[x] for x in nodes]), np.array([path[x] - path[nodes[0]] for x in nodes]), c, .5, .3)
            j = nodes[q]
            p = sk.P[j]
            d0 = unit(.8 * sk.D[j] + unit(c - p) + rng.normal(0, .15, 3))
            ids = grow(K.curve(p, d0, c - UP * r * .25, .11, rng, .06), j, 2, sk.limb[j])
            nodes += ids[: max(1, len(ids) // 2)]
            if i in dm or rng.random() < sp.get("deadclump", 0):
                dead.update(ids)
                continue
            clumps.append((c, np.array([r, r, r * sp.get("cflat", .62)]) * rng.uniform(.85, 1.15, 3), ids))
    # fine twigs
    att, frm = [], []
    fl = sp.get("flecks", 24)
    for c, a, ids in clumps:
        n = int(fl * (a[0] / .36) ** 2 * rng.uniform(.75, 1.25)) + 4
        v = unit(rng.normal(size=(n, 3)) + [0, 0, .25]) * rng.uniform(.3, 1, (n, 1)) ** .4
        att.append(c + v * a)
        frm += ids[int(len(ids) * sp["side"]):] if "side" in sp else ids[-3:]          # from the tips alone, twigs curl back like pigtails where the crown is open
    # long shoots break the outline
    for _ in range(int(sp.get("shoots", .10) * len(clumps))):
        c, a, ids = clumps[rng.integers(len(clumps))]
        d = unit(unit(c - core) + UP * rng.uniform(.4, 1.4))
        ln = rng.uniform(.25, .6)
        t = np.linspace(.2, 1, int(ln / .08))[:, None]
        att.append(c + d * a * .8 + d * ln * t + rng.normal(0, .02, (len(t), 3)))
    att = np.concatenate(att)
    att = att[(cr.depth(att) > -.35) & (att[:, 2] > sp["hb"] - .05 + rng.uniform(-.12, .25, len(att)))]
    for n, o in cr.cuts:                                             # the saw leaves a cleaner edge than growth does
        att = att[att @ n < o + rng.uniform(-.08, .12, len(att))]
    att = att[cr.open(att) > rng.uniform(-.12, .08, len(att))]
    if sp.get("sheared"):                                            # hedge shears: nothing sticks out
        att = att[cr.depth(att) > rng.uniform(-.03, .05, len(att))]
    ng, rg = sp.get("gaps", (0, 0))                                    # holes: a branch died or was taken out, and one sees the wood behind
    for _ in range(ng):
        q = att[rng.integers(len(att))] if len(att) else np.zeros(3)
        q = q + unit(q - core) * max(float(cr.depth(q[None])[0]), 0) * .6
        att = att[np.linalg.norm((att - q) / [1, 1, .8], axis=1) > rg * rng.uniform(.7, 1.3) * rng.uniform(.85, 1.1, len(att))]
    ns, lo, hi = sp.get("regrow", (0, 0, 0))                           # what has grown since the last cut: single shoots, mostly on top, some in tufts
    if ns:
        edge = att[(cr.depth(att) < .14) & (att[:, 2] > sp["hb"] + .15 * (sp["H"] - sp["hb"]))]
        w = .25 + np.clip((edge[:, 2] - sp["hb"]) / (sp["H"] - sp["hb"]), 0, 1) ** 1.5
        w = w * np.clip(.35 + waves(rng, 6, .8, 2.0)(edge), .05, 2)
        new = []
        for q in edge[rng.choice(len(edge), min(ns, len(edge)), replace=False, p=w / w.sum())]:
            for _ in range(int(rng.integers(1, 3))):
                d = unit(unit(q - core) * .8 + UP * rng.uniform(.2, 1.1) + rng.normal(0, .25, 3))
                ln = rng.uniform(lo, hi) * rng.uniform(.6, 1.2)
                t = np.arange(.05, ln, .075)[:, None]
                new.append(q + d * t + UP * .12 * t * t + rng.normal(0, .008, (len(t), 3)))
        att = np.concatenate([att, *new])
    g = max(1, sp["R"] / 3.6) ** .7                                    # big crowns: longer steps, or most twigs would fall to the budget
    K.colonize(sk, att, sp.get("twigstep", .085) * g, .55 * g, .075 * g, rng, 3, inertia=.55, trop=(0, 0, sp.get("trop", .10)), noise=.22, frm=frm, maxit=60)
    # dead wood inside the crown
    lv = np.array(sk.lvl)
    inner = [i for i in limbs if sk.P[i][2] > sp["hb"] * .8]
    for _ in range(sp.get("deadwood", 5)):
        j = inner[rng.integers(len(inner))]
        d = unit(rng.normal(size=3) * [1, 1, .5] + sk.D[j] * .4)
        ids = grow(K.curve(sk.P[j], d, sk.P[j] + d * rng.uniform(.3, .9) + UP * .1, .1, rng, .08), j, 2, sk.limb[j])
        dead.update(ids)
    f = cr.clear
    if f:
        new, wounds, dead, clumps = prune(sk, f, sp.get("hangs", .16), dead, clumps, tr)
        tr, limbs = ([int(new[i]) for i in l if new[i] >= 0] for l in (tr, limbs))
        gone = [(int(new[j]), d, rs) for j, d, rs in gone if new[j] >= 0]
        wounds = sorted((w for w in wounds if sk.lvl[w[0]] < 2 and sk.P[w[0]][2] > 1.6 and w[2] > 12), key=lambda w: -w[2])
        gone += [(j, unit(d + UP * .2), min(.040, .012 + .0011 * n ** .55 * 2)) for j, d, n in wounds[:3]]
    # sawn limbs
    stubs = []
    for h, a, rs, ln, new in sp.get("sawn", []):
        z = np.array([sk.P[i][2] for i in tr + limbs])
        rr = np.array([np.hypot(*sk.P[i][:2]) for i in tr + limbs])
        j = (tr + limbs)[int((np.abs(z - h) + .15 * rr).argmin())]
        t = math.radians(a)
        d = unit(np.array([math.cos(t), math.sin(t), .45]))
        ids = grow([sk.P[j] + d * x for x in np.linspace(.08, 1, 4) * (ln + rs * 2.2)], j, 1, sk.limb[j])
        stubs.append((ids, rs, d, new))
    for j, d, rs in gone:
        ids = grow([sk.P[j] + d * x for x in np.linspace(.08, 1, 4) * (sk.lvl[j] * .02 + .04 + rs * 2.4)], j, 1, sk.limb[j])
        stubs.append((ids, rs, d, rng.random() < .3))
    sk.freeze()
    K.finish(sk, sp.get("rtip", .0032), sp["r0"], sp.get("expo", 2.4), 2, taper=.86)
    if sp.get("stem"):                                               # one stem to the top keeps most of its width past the first limbs
        t = np.array(tr)
        z = np.clip(sk.P[t][:, 2] / fork, 0, 1)
        sk.r[t] = np.maximum(sk.r[t], sp["r0"] * sp["stem"] * (1 - .92 * z))
    for ids, rs, d, new in stubs:
        sk.r[ids] = rs * np.linspace(1.12, 1, len(ids))
    if sp.get("soft"):                                                # a trunk gets thinner on its way to the fork, not in one step at it
        cut = {i for ids, *_ in stubs for i in ids}
        for ci, c in enumerate(sk.chains):
            c = np.array(c)[min(ci, 1):]                                  # the first place of a limb belongs to its parent
            if len(c) < 5 or sk.r[c].max() < .05 or cut & set(c.tolist()):
                continue
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sk.P[c], axis=0), axis=1))])
            q = sk.r[c]
            on = L[:, None] - L[None]                                     # it keeps its width until the limb that takes it away has come out of it: no neck under the fork
            sk.r[c] = (np.where(on >= 0, np.exp(-(np.maximum(on / q[None] - 1.3, 0) / 1.5) ** 2), 0) * q[None]).max(1)
    sk.dead = np.zeros(sk.n, bool)
    sk.dead[list(dead)] = True
    sk.core, sk.crown, sk.C, sk.A, sk.stubs = core, cr, C, A, stubs
    sk.clumps = clumps
    sk.clear = f
    return sk


def trim(m, f, up=0.0):
    """leaves whose lowest corner hangs below f are taken off; those that lie less than `up` too low are lifted instead"""
    if m is None or f is None or not len(m["idx"]):
        return m
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    P, F, n = np.asarray(m["pos"], float), np.asarray(m["idx"]), len(m["pos"])
    k, c = connected_components(coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (n, n)), False)
    low = np.full(k, -9.0)
    np.maximum.at(low, c, f(P) - P[:, 2])
    m = dict(m)
    if up:
        P = P.copy()
        P[:, 2] += np.where((low > 0) & (low < up), low, 0)[c]
        m["pos"] = P.astype(np.asarray(m["pos"]).dtype)
    on = (low <= up)[c]
    new = np.cumsum(on) - 1
    F = F[on[F[:, 0]]]
    return {**{q: (v[on] if isinstance(v, np.ndarray) and len(v) == n and q != "idx" else v) for q, v in m.items()}, "idx": new[F].astype(np.asarray(m["idx"]).dtype)}


# ------------------------------------------------------------------ wood

class Curve:
    """one branch as a line with thickness and bark coordinates"""

    def __init__(self, P, R, sway, limb, tile, u0, v0, kind="limb"):
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        n = max(3, int(L[-1] / .015) + 1)
        l = np.linspace(0, L[-1], n)
        self.P = np.stack([np.interp(l, L, P[:, k]) for k in range(3)], 1)
        if n > 6:                                                    # round the corners of the polyline
            for _ in range(3):
                self.P[1:-1] = .5 * self.P[1:-1] + .25 * (self.P[2:] + self.P[:-2])
        self.R, self.sway, self.L = np.interp(l, L, R), np.interp(l, L, sway), l
        self.T, self.N, self.B = K.frames(self.P)
        self.limb, self.kind = limb, kind
        self.rep = max(1, round(2 * np.pi * float(self.R[0]) / tile[0]))
        s = np.clip(2 * np.pi * self.R / (self.rep * tile[0]), .2, 1.6)   # bark gets finer as the branch gets thinner
        self.V = v0 + np.concatenate([[0], np.cumsum(np.diff(l) / (tile[1] * .5 * (s[1:] + s[:-1])))])
        self.u0 = u0


def root_curves(sp, rng, tile, trunk):
    """the trunk spreads into ridges that dive into the soil within a hand or two; now and then one runs on along the surface"""
    out = []
    r0 = sp["r0"] * (1 + .5 * sp.get("flare", .35))
    n = sp.get("roots", 6)
    a = rng.uniform(0, 6.28)
    for i in range(n):
        a += 6.283 / n * rng.uniform(.6, 1.4)
        d = np.array([math.cos(a), math.sin(a), 0])
        side = np.array([-d[1], d[0], 0])
        runs = rng.random() < sp.get("surface", .25)
        reach = min(r0 + r0 * rng.uniform(.5, 1.1) + (rng.uniform(.10, .25) if runs else 0), max(sp.get("rootmax", .56), 1.5 * r0))
        q = min(r0, .30 + .4 * max(0, r0 - .30))                          # an old trunk has more and longer roots, not a bulb
        w = rng.uniform(.42, .68) * q
        h = rng.uniform(1.3, 2.3) * q
        b = rng.normal(0, .06)
        dip = 0 if runs else 1
        P = np.array([d * r0 * .20 + UP * (h + .12), d * r0 * .50 + UP * h * .62, d * r0 * .86 + UP * h * .24 + side * b * .3,
                      d * (r0 + (reach - r0) * .45) - UP * (.015 + .05 * dip) * w / .08 + side * b, d * reach - UP * (.03 + .09 * dip) * max(w / .08, 1) + side * b * 1.6, d * (reach + .1) - UP * .20 + side * b * 2])
        W = np.array([w * .55, w * .85, w * .92, w * .72, w * .48, w * .3])
        z = np.maximum(P[:3, 2], 0)                                       # their upper ends stay inside the trunk, wherever it leans and however fast it gets thinner
        up = trunk.P[:, 2]
        f = np.clip(np.interp(z, up, trunk.R) / sp["r0"], .4, 1)
        P[:3, :2] = P[:3, :2] * f[:, None] + np.stack([np.interp(z, up, trunk.P[:, k]) for k in (0, 1)], 1)
        W[:3] *= f
        out.append(Curve(P, W, np.zeros(6), 0, tile, rng.random(), start(sp, rng.random(), "root"), "root"))
    return out


def waves(rng, n, lo, hi, stretch=(1, 1, 1)):
    """a smooth random field over space, about -1..1; wave lengths between lo and hi metres"""
    k = unit(rng.normal(size=(n, 3))) * (2 * np.pi / np.exp(rng.uniform(math.log(lo), math.log(hi), (n, 1)))) / np.array(stretch)
    ph = rng.uniform(0, 6.28, n)
    a = 1 / np.sqrt(n / 2)
    return lambda p: np.sin(p @ k.T + ph).sum(1) * a


def surface_normals(V, F):
    n = np.zeros_like(V)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(n, F[:, i], c)
    return unit(n)


def bmod(V, F, mods):
    """run Blender modifiers over a triangle mesh"""
    me = bpy.data.meshes.new("_w")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 3)
    me.update()
    ob = bpy.data.objects.new("_w", me)
    bpy.context.scene.collection.objects.link(ob)
    for t, kw in mods:
        m = ob.modifiers.new(t, t)
        for k, v in kw.items():
            setattr(m, k, v)
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    e = ev.to_mesh()
    e.calc_loop_triangles()
    v = np.empty(len(e.vertices) * 3, np.float32)
    e.vertices.foreach_get("co", v)
    f = np.empty(len(e.loop_triangles) * 3, np.int32)
    e.loop_triangles.foreach_get("vertices", f)
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return v.reshape(-1, 3).astype(float), f.reshape(-1, 3).astype(int)


def shuttle(v, q):
    """up and down in the part of the bark picture that goes on for ever"""
    return (q["stock"] + q["loop"] * (1 - np.abs((v * q["high"] - q["stock"]) / q["loop"] % 2 - 1))) / q["high"]


def fold(mesh, sp, thin=False):
    """a bark picture that doesn't simply repeat upwards (species key `run`): below `stock` metres it is the foot of the trunk, the `loop` metres above it go on
    for ever. Triangles are cut where a round ends, then moved into the picture; the corners along the cut are there twice.
    thin = twigs: up and down in the loop, which takes no triangles"""
    q = sp.get("run")
    if not q or mesh is None:
        return mesh
    mesh = dict(mesh)
    if thin:
        mesh["uv"] = np.stack([mesh["uv"][:, 0], shuttle(mesh["uv"][:, 1], q)], 1)
        return mesh
    for _ in range(3):                                                # a long triangle may cross more than one end
        V, F = mesh["uv"][:, 1] * q["high"], mesh["idx"]
        lo, hi = V[F].min(1), V[F].max(1)
        end = q["stock"] + q["loop"] * np.maximum(np.floor((lo + 1e-4 - q["stock"]) / q["loop"]) + 1, 1)
        x = hi > end + 1e-4
        if not x.any():
            break
        T, e = F[x], end[x]
        up = V[T] > e[:, None]
        one = np.where(up.sum(1) == 1, up.argmax(1), (~up).argmax(1))       # the corner that is alone on its side
        a, b, c = (T[np.arange(len(T)), (one + j) % 3] for j in range(3))
        n = len(V)
        new = {}
        for k, m in mesh.items():
            if k != "idx":
                w = [((e - V[a]) / (V[o] - V[a]))[:, None] for o in (b, c)]
                new[k] = np.concatenate([m] + [m[a] + (m[o] - m[a]) * t for o, t in zip((b, c), w)])
        ab, ac = n + np.arange(len(T)), n + len(T) + np.arange(len(T))
        mesh = {**new, "idx": np.concatenate([F[~x], np.stack([a, ab, ac], 1), np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])}
    mesh["nrm"] = unit(mesh["nrm"])
    m = mesh["uv"][:, 1][mesh["idx"]].mean(1) * q["high"]
    k = np.maximum(np.floor((m - q["stock"]) / q["loop"]), 0).astype(int)
    key = np.stack([mesh["idx"].ravel(), np.repeat(k, 3)], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    out = {n: a[u[:, 0]] for n, a in mesh.items() if n != "idx"}
    out["uv"] = out["uv"] - np.stack([0 * u[:, 1], u[:, 1] * q["loop"] / q["high"]], 1)
    return {**out, "idx": inv.reshape(-1, 3)}


def start(sp, x, kind):
    """where along the bark picture a branch begins; x = a random number"""
    q = sp.get("run")
    if not q:
        return x if kind != "trunk" else 0
    return {"trunk": 0, "root": .1 * x, "limb": q["stock"] + q["loop"] * x}[kind] / q["high"]


class Lines:
    """nearest place on a set of curves"""

    def __init__(self, curves):
        self.c = curves
        self.P = np.concatenate([c.P for c in curves])
        self.R = np.concatenate([c.R for c in curves])
        self.id = np.concatenate([np.full(len(c.P), i) for i, c in enumerate(curves)])
        self.at = np.concatenate([np.arange(len(c.P)) for c in curves])
        self.tree = KD(self.P)
        self.one = [KD(c.P) for c in curves]

    def owner(self, p):
        d, i = self.tree.query(p, k=min(96, len(self.P)))
        j = (d - self.R[i]).argmin(1)
        i = i[np.arange(len(p)), j]
        return self.id[i], self.at[i]


def weld(sk, sp, rng, tile, ao, target):
    """trunk, limbs and roots as one surface. Returns mesh, soil skirt, sawn faces and, per chain, how far it is covered"""
    rs = sp.get("weld", .024)
    curves, upto = [], {}
    fl, fh = sp.get("flare", .35), sp.get("flare_h", .28) * max(1, sp["r0"] / .33)
    for ci, c in enumerate(sk.chains):
        c = np.array(c)
        P, R, sw = sk.P[c].copy(), sk.r[c].copy(), sk.sway[c].copy()
        if ci == 0:
            z = np.array([-.3, -.1])
            P = np.concatenate([P[0] + np.outer(z, UP), P])
            R = np.concatenate([[R[0]] * 2, R])
            sw = np.concatenate([[0, 0], sw])
            R = R * (1 + fl * np.exp(-np.maximum(P[:, 2], 0) / fh))
            k = np.nonzero(R < rs)[0]
            m = int(k[0]) + 1 if len(k) else len(P)
            upto[ci] = m - 2
        else:
            R[0] = min(R[1], sk.r[c[0]] * .93)
            if sp.get("soft") and R[1] > .25 * sk.r[c[0]]:                # the base of a limb is wide, as if poured
                q = sk.r[c[0]]
                L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                R = R + np.maximum(np.minimum(q * .72, R * 1.7) - R, 0) * np.exp(-(L / (1.5 * q)) ** 2)
            if R[1] < rs:
                upto[ci] = 0
                continue
            k = np.nonzero(R[1:] < rs)[0]
            m = int(k[0]) + 2 if len(k) else len(P)
            upto[ci] = m
        curves.append(Curve(P[:m], R[:m], sw[:m], sk.limb[c[-1]], tile, rng.random() if ci else 0, start(sp, rng.random() if ci else 0, "limb" if ci else "trunk")))
    nl = len(curves)
    if "run" in sp:                                                   # where the rough bark of the foot ends, whatever the picture's scale on this trunk
        q, t = sp["run"], curves[0]
        up = .3 + sp.get("rough", rng.uniform(.8, 1.7)) * min(1, sp["r0"] / .33) ** .6
        t.V = t.V + q["line"] / q["high"] - np.interp(up, t.L, t.V)
    curves += root_curves(sp, rng, tile, curves[0])
    # closed tubes
    V, F, k = [], [], 0
    seg = 14
    a = np.arange(seg) / seg * 2 * np.pi
    for c in curves:
        st = max(1, int(max(.02, c.R.mean() * .5) / .015))
        i = np.unique(np.append(np.arange(0, len(c.P), st), len(c.P) - 1))
        ring = c.P[i][:, None] + (c.N[i][:, None] * np.cos(a)[None, :, None] + c.B[i][:, None] * np.sin(a)[None, :, None]) * c.R[i][:, None, None]
        n = len(i)
        V.append(np.concatenate([ring.reshape(-1, 3), c.P[i[0]][None], c.P[i[-1]][None]]))
        A0 = np.arange(seg)
        A1 = (A0 + 1) % seg
        for j in range(n - 1):
            p, q = j * seg + k, (j + 1) * seg + k
            F += [np.stack([p + A0, p + A1, q + A1], 1), np.stack([p + A0, q + A1, q + A0], 1)]
        F += [np.stack([np.full(seg, k + n * seg), k + A1, k + A0], 1), np.stack([np.full(seg, k + n * seg + 1), k + (n - 1) * seg + A0, k + (n - 1) * seg + A1], 1)]
        k += n * seg + 2
    V, F = bmod(np.concatenate(V), np.concatenate(F), [("REMESH", dict(mode="VOXEL", voxel_size=sp.get("voxel", .011)))])
    ln = Lines(curves)
    # smooth: a little everywhere, a lot in the crotches
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    M = coo_matrix((np.ones(len(e) * 2), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), (len(V), len(V))).tocsr()
    M.data[:] = 1
    M = diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
    w = np.full(len(V), .0)
    X = [(c.P[0], c.R[0] * (2.0 if c.kind == "limb" else 2.6)) for c in curves[1:]] + [(c.P[min(len(c.P) - 1, int(k * len(c.P)))], 1.3 * sp['r0']) for c in curves[nl:] for k in (.2, .45)]
    for x, r in X:
        w = np.maximum(w, np.exp(-(((V - x) ** 2).sum(1)) / (r * r)))
    stub = np.zeros(len(V))
    for ids, r, d, new in sk.stubs:                                  # sawn edges stay sharp
        stub = np.maximum(stub, np.exp(-((V - sk.P[ids[-1]]) ** 2).sum(1) / (r * r * 1.6)))
    w *= 1 - stub
    for it in range(26):
        g = .5 if it < 5 else .5 * w
        g = (np.full(len(V), g) if np.isscalar(g) else g)[:, None]
        if it < 5:
            g = g * (1 - .6 * stub[:, None])
        V = V + g * (M @ V - V)
    # shape of living wood: muscles along the grain, lumps, knots
    N = surface_normals(V, F)
    cid, at = ln.owner(V)
    R = np.concatenate([c.R for c in curves])
    off = np.cumsum([0] + [len(c.P) for c in curves])[:-1]
    r = R[off[cid] + at]
    q = V + 0
    big = max(1.0, sp["r0"] / .17)                                      # a thick trunk has broad muscles, not more of the small ones; and no lump grows with it
    small = np.minimum(r, .15)
    f1 = waves(rng, 22, .10 * big, .28 * big, (1, 1, 4.5))              # flutes that follow the stem
    f2 = waves(rng, 26, .06, .30)
    lum = sp.get("lumps", (.05, .022))
    if sp.get("soft"):                                                # smooth bark over broad swellings: the picture has the rest
        f3 = waves(rng, 16, .9 * sp["r0"], 2.6 * sp["r0"], (1, 1, 5.0))
        disp = r * lum[0] * f3(q)
        foot = np.exp(-np.maximum(V[:, 2], 0) / .5)
        disp += r * foot * .05 * f3(q * 1.3)
    else:
        disp = r * lum[0] * f1(q) / big ** .5 + small * lum[1] * f2(q)
        foot = np.exp(-np.maximum(V[:, 2], 0) / .5)
        disp += small * foot * .06 * f1(q * 1.7)
    tn = curves[0]
    for _ in range(sp.get("knots", 5)):                                 # healed over branch scars
        i = int(len(tn.P) * rng.uniform(.12, .95))
        a_ = rng.uniform(0, 6.28)
        x = tn.P[i] + (tn.N[i] * math.cos(a_) + tn.B[i] * math.sin(a_)) * tn.R[i]
        s = min(tn.R[i] * rng.uniform(.18, .34), .075)
        d2 = ((V - x) ** 2).sum(1) / (s * s)
        disp += s * ((.16 * np.exp(-d2 / 2.5)) if sp.get("soft") else (.34 * np.exp(-d2) - .50 * np.exp(-d2 * 6)))
    V = V + N * (disp * (1 - stub))[:, None]
    N = surface_normals(V, F)
    # fewer triangles, the fine mesh lends its normals
    v, f = bmod(V, F, [("DECIMATE", dict(decimate_type="COLLAPSE", ratio=min(1, target / len(F))))])
    d, i = KD(V).query(v, k=4)
    n = unit((N[i] / np.maximum(d, 1e-4)[..., None]).sum(1))
    # nothing below ground
    f = f[v[f][:, :, 2].max(1) > -.16]
    # bark coordinates per triangle, one branch each
    cen = v[f].mean(1)
    own, _ = ln.owner(cen)
    x = (own >= nl) & (cen[:, 2] > .30)                                  # roots end at the knee, or the trunk's bark would change along their upper edges
    if x.any():
        own[x] = Lines(curves[:nl]).owner(cen[x])[0]
    vid, U, W = f.ravel(), np.empty((len(f), 3)), np.empty((len(f), 3))
    wrap = np.zeros((len(f), 3), int)
    sway, limb = np.empty((len(f), 3)), np.empty(len(f), int)
    for j in np.unique(own):
        t = np.nonzero(own == j)[0]
        c = curves[j]

        def ang(p):
            _, i = ln.one[j].query(p)
            q = p - c.P[i]
            return np.arctan2((q * c.B[i]).sum(-1), (q * c.N[i]).sum(-1)), i, (q * c.T[i]).sum(-1)
        a0, _, _ = ang(cen[t])
        a1, i, along = ang(v[f[t]].reshape(-1, 3))
        a1 = a1.reshape(-1, 3)
        k = np.round((a0[:, None] - a1) / (2 * np.pi)).astype(int)
        wrap[t] = k
        U[t] = c.u0 + (a1 / (2 * np.pi) + k) * c.rep
        s = np.clip(2 * np.pi * c.R[i] / (c.rep * tile[0]), .2, 1.6)
        W[t] = (c.V[i] + along / (tile[1] * s)).reshape(-1, 3)
        if "run" in sp and (j == 0 or c.kind == "root"):             # up and down in the rough bark of the foot
            g = sp["run"]["high"]
            z = W[t] * g
            W[t] = (np.where(z > .05, z, 0) + (z <= .05) * (.05 + .75 * (1 - np.abs((.05 - z) / .75 % 2 - 1))) if j == 0 else .05 + .75 * np.abs((z / .75 + 1) % 2 - 1)) / g
        elif "run" in sp and c.R[0] < .11:
            W[t] = shuttle(W[t], sp["run"])
        sway[t] = c.sway[i].reshape(-1, 3)
        limb[t] = c.limb
    key = np.stack([vid, np.repeat(own, 3), wrap.ravel()], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    pv = vid[first]
    col = np.zeros((len(first), 4))
    col[:, 0] = sway.ravel()[first]
    col[:, 2] = sk.phase[np.repeat(limb, 3)[first]]
    op = ao(v)
    gz = np.clip(v[:, 2] / .5, 0, 1)
    op = op * (.45 + .55 * gz ** .6)                                      # the ground takes half of the sky
    col[:, 3] = op[pv]
    mesh = {"pos": v[pv], "nrm": n[pv], "uv": np.stack([U.ravel()[first], W.ravel()[first]], 1), "col": col, "idx": inv.reshape(-1, 3)}
    # splashed soil: a second skin round the foot
    z = v[f][:, :, 2]
    t = np.nonzero((z.max(1) < .33) & (z.min(1) > -.14))[0]
    tv = v[f[t]] + n[f[t]] * .0035
    a0 = np.arctan2(tv.mean(1)[:, 1], tv.mean(1)[:, 0])
    a1 = np.arctan2(tv[..., 1], tv[..., 0])
    k = np.round((a0[:, None] - a1) / (2 * np.pi))
    rep = max(1, round(2 * np.pi * sp["r0"] * 1.5 / .9))
    vv = .5 + .5 * np.clip((tv[..., 2] + .02) / .36, 0.004, .97)
    key = np.stack([f[t].ravel(), k.ravel().astype(int)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    pv = f[t].ravel()[first]
    c2 = np.zeros((len(first), 4))
    c2[:, 3] = op[pv]
    skirt = {"pos": tv.reshape(-1, 3)[first], "nrm": n[pv], "uv": np.stack([((a1 / (2 * np.pi) + k) * rep).ravel()[first], vv.ravel()[first]], 1), "col": c2, "idx": inv.reshape(-1, 3)}
    # sawn faces
    s = K.Soup()
    for ids, r, d, new in sk.stubs:
        x = unit(np.cross(d, UP))
        y = np.cross(x, d)
        m = 12
        a = np.arange(m) / m * 2 * np.pi
        cc = sk.P[ids[-1]] + d * .006
        rr = r * 1.02
        P = np.concatenate([[cc + d * .001], cc + rr * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)])
        q = 0 if new else 1 + int(rng.integers(3))
        uv = np.array([[.5, .5]] + [[.5 + .46 * math.cos(b), .5 + .46 * math.sin(b)] for b in a]) * [.25, .5] + [q * .25, 0]
        cl = np.zeros((m + 1, 4))
        cl[:, 0], cl[:, 3] = sk.sway[ids[-1]], ao(cc[None])[0]
        s.add(P, np.repeat(d[None], m + 1, 0), uv, cl, [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)])
    return mesh, skirt, s.mesh(), upto


def ribbons(sk, sp, rng, ao):
    """dead bark that came off in strips and hangs from the trunk and the forks, both sides of it"""
    q, s = sp["run"], K.Soup()
    chains = [np.array(c) for c in sk.chains]
    main = [c for c in chains if sk.r[c].max() > .07]
    bunch, street = 0, getattr(sk, "clear", None) is not None            # over a sidewalk they end above people's heads
    for _ in range(sp["ribbons"]):
        bunch -= 1
        if bunch < 0:                                                 # a few at every place: they tear off side by side
            c = main[0] if rng.random() < .55 or len(main) == 1 else main[rng.integers(1, len(main))]
            ok = np.nonzero((sk.P[c][:, 2] > (3 if street else 1.9)) & (sk.r[c] > .05))[0]
            if not len(ok):
                continue
            j = ok[0] if c is not main[0] and rng.random() < .6 else rng.choice(ok)            # many are caught in a fork
            node, a0, bunch, long = c[j], rng.uniform(0, 6.283), int(rng.integers(1, 6)), float(np.exp(rng.uniform(math.log(.6), math.log(2.4))))
        a = a0 + rng.normal(0, .05 / max(sk.r[node], .05))
        out = np.array([math.cos(a), math.sin(a), 0])
        side = np.array([-out[1], out[0], 0])
        x = sk.P[node] + out * sk.r[node] * 1.02
        n = int(rng.integers(9, 15))
        l = min(long * rng.uniform(.45, 1.1), x[2] - (2.5 if street else .7))
        w = rng.uniform(.006, .019)
        away, wave, tw, ph = rng.uniform(.01, .07), rng.uniform(-.22, .22), rng.uniform(-4.5, 4.5), rng.uniform(0, 6.28)
        trunk = sk.P[chains[0]]
        P = []
        for k in range(n + 1):
            t = k / n
            P.append(x.copy())
            x = x + (-UP + out * away * (.3 + 2.2 * t) + side * wave * math.sin(5 * t + ph) + out * .5 * wave * math.sin(8 * t + a)) * l / n
            i = np.abs(trunk[:, 2] - x[2]).argmin()                      # not through the trunk
            d = (x - trunk[i])[:2]
            h, R = np.linalg.norm(d), sk.r[chains[0][i]] * 1.03 + .006
            if h < R:
                x[:2] = trunk[i][:2] + d / max(h, 1e-6) * R
        P = np.array(P)
        t = np.linspace(0, 1, n + 1)
        ang = tw * t ** 1.3 + .5 * np.sin(7 * t + ph) * t                  # they curl as they dry
        X = side * np.cos(ang)[:, None] + out * np.sin(ang)[:, None]
        N = out * np.cos(ang)[:, None] - side * np.sin(ang)[:, None]
        ww = w * np.minimum(1, .5 + 4 * t) * (1 + .3 * np.sin(9 * t + a)) * rng.uniform(.75, 1.2, n + 1) * (1 - .6 * t ** 8)
        V = np.concatenate([P - X * ww[:, None], P + X * ww[:, None]])
        v0 = q["ribbon"] + rng.uniform(0, .20)
        U = np.concatenate([np.stack([t * l / 1.6 + a, np.full(n + 1, v / q["high"])], 1) for v in (v0, v0 + 2 * w)])
        C = np.zeros((2 * n + 2, 4))
        C[:, 0] = np.tile(np.clip(sk.sway[node] + .22 * t * t, 0, 1), 2)
        C[:, 2], C[:, 3] = sk.phase[sk.limb[node]], np.tile(ao(P), 2)
        i = np.arange(n)
        F = np.concatenate([np.stack([i, i + n + 1, i + 1], 1), np.stack([i + 1, i + n + 1, i + n + 2], 1)])
        NN = np.concatenate([N, N])
        f = V[F[0]]
        if np.dot(np.cross(f[1] - f[0], f[2] - f[0]), N[0]) < 0:
            F = F[:, ::-1]
        s.add(V, NN, U, C, F)
        s.add(V - NN * .0015, -NN, U, C, F[:, ::-1])
    return s.mesh()


def tubes(sk, sp, rng, tile, ao, upto, rmin, tol=.5, twig=None):
    """the branches that are too thin for the welded surface: (branches in the bark's material, twigs in the leaves' one).
    twig = uv box of the young bark in the leaf atlas"""
    s, tw = K.Soup(), K.Soup()
    for ci, c in enumerate(sk.chains):
        c = np.array(c)
        m = upto.get(ci, 0)
        if m >= len(c) or m >= 1 and len(c) - m < 1:
            continue
        a0 = max(m - 2, 0)
        c = c[a0:]
        if len(c) < 2:
            continue
        P, R = sk.P[c].copy(), sk.r[c].copy()
        if a0 == 0:
            R[0] = min(R[1], sk.r[c[0]] * .9)
            if R[1] < rmin:
                continue
            R[0] *= 1.25                                                # a small collar
        else:
            R[:2] *= .97                                                # starts inside the welded surface
        k = np.nonzero(R < rmin * .8)[0]
        if len(k) and k[0] >= 2:
            P, R, c = P[:k[0] + 1], R[:k[0] + 1], c[:k[0] + 1]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        use = K.simplify(P, R, np.maximum(tol * R, .003), [])
        P, R, L, c = P[use], R[use], L[use], c[use]
        r0 = R.max()
        q = 8 if r0 > .02 else 6 if r0 > .013 else 4 if r0 > .0075 else 3
        T, N, B = K.frames(P)
        circ = 2 * np.pi * r0
        a = np.arange(q + 1) / q * 2 * np.pi
        rad = N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]
        V = P[:, None] + rad * R[:, None, None]
        sc = np.clip(circ / tile[0], .2, 1)
        U = np.stack([np.repeat((rng.random() + np.arange(q + 1) / q)[None], len(P), 0), np.repeat((start(sp, rng.random(), "limb") + L / (tile[1] * sc))[:, None], q + 1, 1)], -1)
        thin = twig is not None and r0 < sp.get("young_r", .0125)
        if thin:
            v0 = rng.uniform(0, .5)
            U = np.stack([np.repeat((twig[0] + (twig[2] - twig[0]) * np.abs(np.linspace(-1, 1, q + 1)))[None], len(P), 0),
                          np.repeat((twig[1] + (twig[3] - twig[1]) * (v0 + (1 - v0) * np.minimum(L / 1.5, 1)))[:, None], q + 1, 1)], -1)
        col = np.zeros((len(P), q + 1, 4))
        col[..., 0] = sk.sway[c][:, None]
        col[..., 2] = sk.phase[sk.limb[c[-1]]]
        col[..., 3] = ao(P)[:, None]
        A0 = np.arange(q)
        F = []
        for j in range(len(P) - 1):
            x, y = j * (q + 1), (j + 1) * (q + 1)
            F += [np.stack([x + A0, x + A0 + 1, y + A0 + 1], 1), np.stack([x + A0, y + A0 + 1, y + A0], 1)]
        (tw if thin else s).add(V.reshape(-1, 3), rad.reshape(-1, 3), U.reshape(-1, 2), col.reshape(-1, 4), np.concatenate(F))
    return s.mesh(), tw.mesh()


# ------------------------------------------------------------------ leaves

def blades(P, D, N, cell, scale, cells, fold, nfun, col, soup, bend=0.0):
    """twigs: a card folded along its stem, four triangles (two if fold is None)"""
    G = lambda k: np.array([c[k] for c in cells])[cell]
    D = unit(D)
    N = unit(N - D * (N * D).sum(1)[:, None])
    X = np.cross(D, N)
    x0, x1, y0, y1 = (G(k) * scale for k in ("x0", "x1", "y0", "y1"))
    uv = G("uv")
    n = len(P)
    cols = 2 if fold is None else 3
    um = uv[:, 0] + (uv[:, 2] - uv[:, 0]) * np.clip((0 - x0) / (x1 - x0), .15, .85)
    xm = x0 + (x1 - x0) * np.clip((0 - x0) / (x1 - x0), .15, .85)
    V, U, C = np.empty((n, cols * 2, 3)), np.empty((n, cols * 2, 2)), np.repeat(col[:, None], cols * 2, 1)
    for row, (y, v) in enumerate(((y0, uv[:, 1]), (y1, uv[:, 3]))):
        b = P + D * y[:, None] - (N * (bend * np.abs(y))[:, None] if row else 0)
        for k in range(cols):
            x, u = ((x0, uv[:, 0]), (x1, uv[:, 2]))[k] if cols == 2 else ((x0, uv[:, 0]), (xm, um), (x1, uv[:, 2]))[k]
            i = row * cols + k
            V[:, i] = b + X * (x * (1 if fold is None else np.cos(fold)))[:, None] + (0 if fold is None else N * (np.abs(x) * np.sin(fold))[:, None])
            U[:, i, 0], U[:, i, 1] = u, v
            C[:, i, 1] = 1.0 if row else .2
            C[:, i, 0] = np.clip(C[:, i, 0] + .03 * row, 0, 1)
    nn = nfun(V, np.repeat(N[:, None], cols * 2, 1))
    q = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)] if cols == 3 else [(0, 1, 3), (0, 3, 2)]
    F = (np.arange(n)[:, None, None] * cols * 2 + np.array(q)[None]).reshape(-1, 3)
    soup.add(V.reshape(-1, 3), nn.reshape(-1, 3), U.reshape(-1, 2), C.reshape(-1, 4), F)


def pick(cells, kind):
    out = {}
    for i, c in enumerate(cells):
        if c["type"] == kind:
            out.setdefault(c["tag"], []).append(i)
    return out


def leaves(sk, sp, rng, sheet):
    """where the whorls and twigs go, and what each one looks like"""
    P, par = sk.P, sk.par
    tip = np.array([len(k) == 0 for k in sk.kids])
    dirs = np.array([unit(P[i] - P[par[i]]) if par[i] >= 0 else UP for i in range(sk.n)])
    live = ~sk.dead
    cc = sk.core
    # whorls at every twig end and at some of the nodes behind it
    airy = ~getattr(sk, "bare", np.zeros(sk.n, bool))                 # high enough for leaves
    airy = np.append(airy, np.ones(sk.n - len(airy), bool))
    ends = np.nonzero(tip & live & airy & (sk.lvl >= 2))[0]
    side = np.nonzero(~tip & live & airy & (sk.lvl == 3) & (rng.random(sk.n) < sp.get("side", .55)))[0]
    w = np.concatenate([ends, side])
    is_end = np.arange(len(w)) < len(ends)
    out = unit(P[w] - cc)
    cl = np.array([c for c, _, _ in sk.clumps])
    ca = np.array([a for _, a, _ in sk.clumps])
    _, near = KD(cl).query(P[w])
    lc = unit((P[w] - cl[near]) / ca[near])
    axis = unit(dirs[w] * sp.get("follow", .7) + lc * .55 + out * .30 + UP * (.35 - sp.get("hang", 0)) + rng.normal(0, .22, (len(w), 3)))
    s = ~is_end
    axis[s] = unit(axis[s] + .9 * np.cross(axis[s], unit(rng.normal(size=(s.sum(), 3)))))
    base = P[w] + axis * rng.uniform(.0, .035, len(w))[:, None]
    base[s] += axis[s] * .03
    # leafy twigs a little further in: they give the mass its depth
    t = np.nonzero(live & airy & (sk.lvl >= 2) & ~tip)[0]
    n2 = min(sp.get("twigs", 2600), len(t) * 3)
    kids3 = np.array([sk.lvl[i] == 3 for i in t])
    pw = np.where(kids3, 1.0, .35)
    t = rng.choice(t, n2, p=pw / pw.sum())
    q = rng.uniform(0, 1, n2)[:, None]
    tb = P[t] * (1 - q) + P[np.maximum(par[t], 0)] * q
    to = unit(tb - cc)
    _, near = KD(cl).query(tb)
    tl = unit((tb - cl[near]) / ca[near])
    D = unit(dirs[t] * .55 + tl * .55 + to * .3 + UP * (.10 - sp.get("hang", 0)) + rng.normal(0, .42, (n2, 3)))
    N = unit(tl * .6 + to * .5 + UP * .55 + rng.normal(0, .40, (n2, 3)))
    # dead twigs
    dn = np.nonzero(sk.dead)[0]
    dn = np.repeat(dn, 1) if len(dn) else dn
    dd = unit(dirs[dn] * .8 + rng.normal(0, .5, (len(dn), 3))) if len(dn) else np.zeros((0, 3))
    return dict(base=base, axis=axis, node=w, end=is_end), dict(base=tb, D=D, N=N, node=t), dict(base=P[dn], D=dd, N=unit(rng.normal(size=(len(dn), 3))) if len(dn) else dd, node=dn)


def stakes(sk, st, rng):
    """round wooden stakes beside a young stem and the straps that hold it, in a figure of eight. st: at = [(azimuth, distance, height, lean)], ties = heights.
    The picture: wood on the left 7/8, black rubber on the right"""
    near, far = K.Soup(), K.Soup()
    c = np.array(sk.chains[0])
    stem = lambda z: (np.array([np.interp(z, sk.P[c][:, 2], sk.P[c][:, j]) for j in (0, 1)] + [z]), float(np.interp(z, sk.P[c][:, 2], sk.r[c])))
    white = lambda n: np.tile([0, 0, 0, 1.0], (n, 1))
    for az, off, top, lean in st["at"]:
        r = rng.uniform(.026, .036)
        a = math.radians(az)
        out = np.array([math.cos(a), math.sin(a), 0])
        foot, head = out * off - UP * .3, out * (off + lean) + UP * top + np.append(rng.normal(0, .012, 2), 0)
        ax = unit(head - foot)
        x = unit(np.cross(ax, [.3, 1, 0]))
        y = np.cross(ax, x)
        u0, v0 = rng.random(), rng.random()
        for soup, m, rows in ((near, 12, 7), (far, 5, 2)):
            t = np.linspace(0, 1, rows)
            b = np.arange(m + 1) / m * 2 * np.pi
            rad = np.cos(b)[:, None] * x + np.sin(b)[:, None] * y
            wob = 1 + .05 * np.sin(b * 2 + u0 * 6) + .03 * np.sin(b * 3 + v0 * 6)
            wob[-1] = wob[0]
            V = np.concatenate([(foot + (head - foot) * k + rng.normal(0, .0025, 3) * (rows > 2)) + rad * (r * (1.04 - .08 * k) * wob)[:, None] for k in t])
            U = np.concatenate([np.stack([.02 + .83 * (b / 6.2832), np.full(m + 1, v0 + k * top / 1.4)], 1) for k in t])
            F = [(i * (m + 1) + j, i * (m + 1) + j + 1, (i + 1) * (m + 1) + j + 1) for i in range(rows - 1) for j in range(m)] + [(i * (m + 1) + j, (i + 1) * (m + 1) + j + 1, (i + 1) * (m + 1) + j) for i in range(rows - 1) for j in range(m)]
            col = white(len(V))
            col[:, 3] = np.clip(.45 + V[:, 2] * .9, .4, 1)
            soup.add(V, np.tile(rad, (rows, 1)), U, col, F)
            cap = V[-(m + 1):-1]                                        # a slanting, battered top
            cc = cap.mean(0) + ax * .004
            soup.add(np.concatenate([cc[None], cap]), np.tile(ax, (m + 1, 1)), np.concatenate([[[.4, .5]], np.stack([.4 + .12 * np.cos(b[:-1]), .5 + .06 * np.sin(b[:-1])], 1)]), white(m + 1), [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)])
        for z in st["ties"]:
            if z > top - .06:
                continue
            q, rt = stem(z)
            h = foot + (head - foot) * ((z + .3) / (top + .3)) + UP * rng.normal(0, .015)
            d = (q - h) * [1, 1, 0]
            gap = np.linalg.norm(d)
            d = d / gap
            s = np.array([-d[1], d[0], 0])
            rt = rt + .012                                             # slack round the stem
            half = lambda cen, rr, dr, n: [cen + dr * d * rr * math.cos(k) + s * rr * math.sin(k) for k in np.linspace(-1.75, 1.75, n)]
            path = half(h, r + .004, -1, 9) + half(q, rt, 1, 9)         # crosses over between stake and stem
            path = np.array(path)
            path[:, 2] += np.interp(np.arange(len(path)), [0, 8, 9, 17], [0, .012, .02, -.004])
            n = len(path)
            T = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
            o = unit(np.cross(T, UP))
            w, th = rng.uniform(.012, .02), .002
            ring = np.stack([path + UP * w + o * th, path - UP * w + o * th, path - UP * w - o * th, path + UP * w - o * th], 1)
            nr = np.stack([o, o, -o, -o], 1)
            k = np.arange(n)
            k1 = (k + 1) % n
            F = []
            for j in range(4):
                j1 = (j + 1) % 4
                F += [np.stack([k * 4 + j, k1 * 4 + j1, k1 * 4 + j], 1), np.stack([k * 4 + j, k * 4 + j1, k1 * 4 + j1], 1)]
            U = np.stack([np.tile([.93, .97, .97, .93], n), np.repeat(k / n, 4)], 1)
            near.add(ring.reshape(-1, 3), nr.reshape(-1, 3), U, white(n * 4), np.concatenate(F))
    return near.mesh(), far.mesh()


def tree(sp, seed, sheet, tile, budget=58000):
    """all of one look: LOD0 and LOD1 as {slot: mesh}. Slots: bark, leaves, bits"""
    rng = np.random.default_rng(seed)
    sk = skeleton(sp, rng)
    sk.phase = np.concatenate([[0], rng.random(sk.limb.max() + 1)])
    A, B, X = leaves(sk, sp, rng, sheet)
    cells = sheet["cells"]
    area = lambda k: np.mean([c["area"] for c in cells if c["type"] == k]) * (3 if k == "fan" else 1)
    mid = B["base"] + B["D"] * .16
    pts = np.concatenate([A["base"], mid])
    ar = np.concatenate([np.full(len(A["base"]), area("fan")), np.full(len(mid), area("side"))])
    sh = K.Shade(pts, ar, cell=.22, k=sp.get("ext", .55))
    # leaves need light: the inside of the crown is bare
    oa, ob = sh.open(A["base"]), sh.open(mid)
    lo = sp.get("starve", (.06, .20))
    ka = rng.random(len(oa)) < K.smooth(oa, *lo) + .02
    kb = rng.random(len(ob)) < K.smooth(ob, *lo) + .02
    nA, nB = sp.get("whorls", 4200), sp.get("twigs", 2600)
    ia, ib = np.nonzero(ka)[0], np.nonzero(kb)[0]
    if len(ia) > nA:
        ia = np.sort(rng.choice(ia, nA, replace=False, p=(lambda p: p / p.sum())(np.where(A["end"][ia], 1.0, .35))))
    if len(ib) > nB:
        ib = np.sort(rng.choice(ib, nB, replace=False))
    A = {k: v[ia] for k, v in A.items()}
    B = {k: v[ib] for k, v in B.items()}
    mid = mid[ib]
    pts = np.concatenate([A["base"], mid])
    sh = K.Shade(pts, np.concatenate([np.full(len(ia), area("fan")), np.full(len(ib), area("side"))]), cell=.22, k=sp.get("ext", .55))
    oa, ob = sh.open(A["base"]), sh.open(mid)
    ref = np.percentile(oa, 92)
    lit = lambda o: .16 + .84 * np.clip(o / ref, 0, 1) ** sp.get("aopow", .9)   # leaves pass light on: never black inside
    ao = lambda p: np.clip(lit(sh.open(p)) * .9 + .08, .06, 1)

    def shell(V, n):
        """blend of the leaf's own way of facing and the round of clump and crown"""
        w = sp.get("round", (.55, .27, .18))
        o = unit(V - sk.core)
        s_ = V.shape
        cl = np.array([c for c, _, _ in sk.clumps])
        _, i = KD(cl).query(V.reshape(-1, 3))
        c = unit(V.reshape(-1, 3) - cl[i]).reshape(s_)
        return unit(n * w[0] + c * w[1] + o * w[2] + UP * .08)

    def colour(cells_of, o, pos, node):
        """young leaves outside and on top, in patches; old ones inside"""
        f = patch(pos)
        y = np.clip((lit(o) - .55) * 1.6, 0, 1) * np.clip(.5 + .8 * f + sp.get("young", .0), 0, 1)
        od = np.clip(.02 + .07 * (1 - lit(o)) + sp.get("yellow", 0), 0, 1)
        r = rng.random(len(o))
        tags = np.where(r < y * .75, "young", np.where(r > 1 - od, "old", np.where(r > .97 - od - sp.get("fruit", 0), "fruit", "")))
        out = np.empty(len(o), int)
        for g in ("young", "old", "fruit", ""):
            i = np.nonzero(tags == g)[0]
            out[i] = rng.choice(cells_of.get(g, cells_of[""]), len(i))
        return out
    patch = waves(rng, 14, .7, 2.6)
    lod0, lod1 = {}, {}
    # leaves LOD0
    s = K.Soup()
    cf, cs = pick(cells, "fan"), pick(cells, "side")
    nf = sp.get("fans", 3)
    n = len(oa)
    x = unit(np.cross(A["axis"], rng.normal(size=(n, 3))))
    y = np.cross(A["axis"], x)
    tilt = np.array([rng.permutation(nf) for _ in range(n)]) / max(nf - 1, 1)     # one fan hangs, one lies, one stands up
    az0 = rng.uniform(0, 6.283, n)
    whole = rng.uniform(.84, 1.12, n) * sp.get("leaf", 1.0) * np.where(A["end"], 1.0, .86)
    c0 = colour(cf, oa, A["base"], A["node"])
    col = np.stack([sk.sway[A["node"]], 0 * oa, sk.phase[sk.limb[A["node"]]], lit(oa)], 1)
    area0 = nf * area("fan") / 3 * float((whole ** 2).sum()) * .93          # leaf surface of LOD0, square metres
    for k in range(nf):
        t = np.radians(np.interp(tilt[:, k], [0, 1], sp.get("fantilt", (-24, 46))) + rng.normal(0, 10, n))
        a = az0 + 6.283 / nf * k + rng.normal(0, .30, n)
        r = x * np.cos(a)[:, None] + y * np.sin(a)[:, None]
        D = r * np.cos(t)[:, None] + A["axis"] * np.sin(t)[:, None]
        N = unit(A["axis"] * np.cos(t)[:, None] - r * np.sin(t)[:, None] + rng.normal(0, .14, (n, 3)))
        c = np.where(rng.random(n) < .75, c0, colour(cf, oa, A["base"], A["node"]))
        blades(A["base"] - A["axis"] * (tilt[:, k] < .4)[:, None] * .012, D, N, c, whole * rng.uniform(.82, 1.1, n), cells, None, shell, col, s, bend=.18)
    c = colour(cs, ob, B["base"], B["node"])
    sc = rng.uniform(.75, 1.1, len(c)) * sp.get("leaf", 1.0)
    area0 += area("side") * float((sc ** 2).sum())
    col = np.stack([sk.sway[B["node"]], 0 * ob, sk.phase[sk.limb[B["node"]]], lit(ob)], 1)
    blades(B["base"], B["D"], B["N"], c, sc, cells, rng.uniform(.10, .55, len(c)) * rng.choice([-1, 1], len(c)), shell, col, s, bend=.12)
    nm = int(sp.get("fill", 0))
    if nm:                                                           # depth: whole clumps on cards, inside, behind the single leaves
        cm = pick(cells, "mass")
        i = np.sort(rng.choice(len(oa), min(nm, len(oa)), replace=False, p=(lambda p: p / p.sum())(np.exp(-((lit(oa) - .62) / .28) ** 2) + .04)))
        o = unit(A["base"][i] - sk.core)
        D = unit(UP * .6 + A["axis"][i] * .4 + o * .3 + rng.normal(0, .4, (len(i), 3)))
        N = unit(o * .7 + rng.normal(0, .5, (len(i), 3)))
        c = colour(cm, oa[i], A["base"][i], A["node"][i])
        ht = np.array([q["y1"] for q in cells])[c]
        sc = rng.uniform(.72, .95, len(i)) * sp.get("leaf", 1.0) * sp.get("fillsize", .8)
        area0 += area("mass") * float((sc ** 2).sum())
        col = np.stack([sk.sway[A["node"][i]], 0 * oa[i], sk.phase[sk.limb[A["node"][i]]], lit(oa[i])], 1)
        blades(A["base"][i] - o * .16 - D * (ht * sc * .8)[:, None], D, N, c, sc, cells, None, shell, col, s, bend=.12)
    if len(X["base"]):
        cd = pick(cells, "dead")["dead"]
        c = rng.choice(cd, len(X["base"]))
        col = np.stack([sk.sway[X["node"]], 0 * X["node"], sk.phase[sk.limb[X["node"]]], lit(sh.open(X["base"]))], 1)
        blades(X["base"], X["D"], X["N"], c, rng.uniform(.7, 1.25, len(c)), cells, rng.uniform(.1, .4, len(c)), lambda V, n: n, col, s)
    lod0["leaves"] = trim(s.mesh(), sk.clear)
    # wood LOD0
    left = budget - len(lod0["leaves"]["idx"])
    tgt = min(sp.get("wood", 11000), int(left * .55))
    w, skirt, sawn, upto = weld(sk, sp, rng, tile, ao, tgt)
    rmin = sp.get("rmin", .0042)
    box = sheet["young"]
    size = lambda m: 0 if m is None else len(m["idx"])
    for _ in range(14):
        tb, ty = tubes(sk, sp, np.random.default_rng(seed + 5), tile, ao, upto, rmin, twig=box)
        if size(tb) + size(ty) + len(w["idx"]) + len(skirt["idx"]) <= left:
            break
        rmin *= 1.12
    lod0["bark"] = K.merge([m for m in (fold(w, sp), fold(tb, sp, True), ribbons(sk, sp, np.random.default_rng(seed + 7), ao) if sp.get("ribbons") else None) if m is not None])
    lod0["leaves"] = K.merge([lod0["leaves"], ty])
    lod0["bits"] = K.merge([skirt, sawn])
    if sp.get("stakes"):
        lod0["stake"], st1 = stakes(sk, sp["stakes"], np.random.default_rng(seed + 9))
    # LOD1: clumps of leaves on flat cards, limbs as plain tubes
    s = K.Soup()
    cm = pick(cells, "mass")
    base, axis, node, op = np.concatenate([A["base"], mid]), np.concatenate([A["axis"], B["D"]]), np.concatenate([A["node"], B["node"]]), np.concatenate([oa, ob])
    # as much leaf as LOD0 has, or the crown thins out where the forms change: more cards first, then larger ones
    size1, most = sp.get("size1", .60), sp.get("masses1", 2700)
    need = sp.get("cover1", 1.35) * area0 / (area("mass") * (.76 * size1) ** 2)
    n1 = int(np.clip(need, 200, most))
    size1 *= float(np.clip(math.sqrt(need / n1), .8, 1.3))
    again = n1 > .8 * len(base)
    i = np.sort(rng.choice(len(base), n1, replace=again, p=(lambda p: p / p.sum())((.12 + lit(op)) * np.where(np.arange(len(op)) < len(oa), 1.0, .5))))
    c = colour(cm, op[i], base[i], node[i])
    o = unit(base[i] - sk.core)
    D = unit(UP * .55 + axis[i] * .5 + o * .35 + rng.normal(0, .38, (n1, 3)))
    N = unit(o * .5 + axis[i] * .4 + rng.normal(0, .55, (n1, 3)))
    ht = np.array([q["y1"] for q in cells])[c]
    sc = rng.uniform(.62, .9, n1) * size1
    col = np.stack([sk.sway[node[i]], 0 * op[i], sk.phase[sk.limb[node[i]]], lit(op[i])], 1)
    blades(base[i] + (rng.normal(0, .07, (n1, 3)) if again else 0) - unit(D) * (ht * sc * .72)[:, None], D, N, c, sc, cells, None, shell, col, s)
    lod1["leaves"] = trim(s.mesh(), sk.clear and (lambda p: sk.clear(p) - .08), .45)
    if sp.get("stakes"):
        g = sheet["grown"]
        st1["uv"] = np.stack([g[0] + (g[2] - g[0]) * (.2 + .6 * np.abs(st1["uv"][:, 0] * 2 - 1)), g[1] + (g[3] - g[1]) * np.clip(st1["pos"][:, 2] / 3 + .2, 0, 1)], 1)
        lod1["leaves"] = K.merge([lod1["leaves"], st1])
    rm = sp["r0"] * .09
    sides = lambda r: 8 if r > .09 else 6 if r > .05 else 4 if r > .02 else 3
    for _ in range(16):
        w1 = K.wood(sk, tile, sides, tol=.8, rmin=rm, flare=sp.get("flare", .35) + .25, flare_h=.22, phase=sk.phase, ao=ao, rng=np.random.default_rng(seed), lumps=0, collar=0, strip=(sheet["grown"], .45, 9.4, sp["run"]["stock"] if "run" in sp else 0)).mesh()
        if len(w1["idx"]) <= sp.get("wood1", 2300):
            break
        rm *= 1.15
    lod1["leaves"] = K.merge([w1, lod1["leaves"]])                       # one material: from 40 m on, the bark is a strip in the leaves' atlas
    info = dict(leaf0=round(area0, 1), cards1=n1, size1=round(size1, 2), whorls=len(ia), twigs=len(ib), dead=len(X["base"]), weld=len(w["idx"]), tubes=size(tb), young=size(ty), skirt=len(skirt["idx"]), rmin=round(rmin, 4), nodes=sk.n, masses=len(sk.C), clumps=len(sk.clumps))
    return lod0, lod1, sk, info

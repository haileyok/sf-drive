"""How somebody sits on a bicycle: turns of all bones and fingers out of the places where the bicycle holds them (contacts.json of the bicycles, docs/PEOPLE.md).
Everything in the measure of the bodies (1.72 m tall); the contacts are brought there first. Turns are against the resting pose of the crowd."""
import json, os
import numpy as np
from scipy.optimize import minimize
from mh import BI, BONES, FING, PARENT, TALL, base, between, norm, turn

FIT = os.path.expanduser("~/scratch-ref/sf-drive/work/props/ride/fit/")
X, Y, Z = np.eye(3)
NAMES = BONES + FING
# lean: least and most of the trunk; bend: of the elbow when the lean allows it; out: how far the elbows point sideways; look: how far down the eyes; hips, spine: their share of the lean
WAY = dict(road=dict(lean=(34, 58), bend=20, out=.35, look=3, hips=.55, spine=.85, reach=28, ahead=.030), city=dict(lean=(2, 32), bend=30, out=.75, look=4, hips=.25, spine=.7), share=dict(lean=(2, 30), bend=34, out=.75, look=4, hips=.25, spine=.7), mtb=dict(lean=(18, 48), bend=26, out=.9, look=4, hips=.45, spine=.8, reach=26, ahead=.025),
    cargo=dict(lean=(2, 30), bend=30, out=.7, look=4, hips=.25, spine=.7), fold=dict(lean=(6, 36), bend=24, out=.6, look=4, hips=.35, spine=.75), ebike=dict(lean=(2, 32), bend=32, out=.7, look=4, hips=.25, spine=.7))


def contacts(v, size):
    """the places of bicycle number v for a body of 1.72 m that is drawn `size` metres tall"""
    c = json.load(open(FIT + "contacts.json"))[f"cyclist.v{v}"]; k = TALL / size; a = lambda x: np.array(x, float) * k; s = c["saddle"]
    return dict(kind=c["kind"], sit=a(c["sit"]), front=a(s["front"]), rear=a(s["rear"]), wide=s["wide"] * k, post=norm(np.array(s["post"], float) - a(c["axle"]) / k), room=[r * k for r in s["room"]], hands=[dict(at=a(h["at"]), along=norm(np.array(h["along"], float)), r=h["radius"] * k) for h in c["hands"]], bar=c["bar"], axle=a(c["axle"]), crank=c["crank"] * k, side=c["pedal"]["side"] * k, sole=c["pedal"]["sole"] * k, box=c["box"], k=k)


def bike(v):
    """its mesh in the page's axes, metres"""
    V, F = [], []
    for l in open(FIT + f"bike.v{v}.obj"):
        if l[:2] == "v ": V.append([float(x) for x in l.split()[1:4]])
        elif l[:2] == "f ": q = [int(x.split("/")[0]) - 1 for x in l.split()[1:]]; F += [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]
    V = np.array(V); return np.stack([-V[:, 0], V[:, 2], -V[:, 1]], 1), np.array(F)


def frame(d, k):
    """a turn whose second column runs along d, its first one along the hinge k"""
    d = norm(d); k = norm(k - d * (d @ k)); return np.stack([k, d, np.cross(k, d)], 1)


def elbow(a, b, la, lb, pole):
    """the joint between a and b, bent towards the pole, and where the end comes to lie if it is out of reach"""
    d = b - a; r = np.linalg.norm(d); r1 = min(r, (la + lb) * .9985); u = d / r; k = (la * la - lb * lb + r1 * r1) / (2 * r1); h = np.sqrt(max(la * la - k * k, 0)); return a + u * k + norm(pole - u * (u @ pole)) * h, a + u * r1


def pedal(C, S, p):
    """middle of the pedal and how far the toes point down, at the phase p (0 right one behind, a quarter: on top)"""
    d = 1 if S == "R" else -1; q = p if S == "R" else p + np.pi; return C["axle"] + [d * C["side"], C["crank"] * np.sin(q), -C["crank"] * np.cos(q)], np.degrees(.10 + .30 * max(0, -np.sin(q)))


class Rider:
    def __init__(s, P, C, slide=None, **way):
        s.P, s.C, s.J, s.way = P, C, P.J, WAY[C["kind"]] | way; J = s.J; s.L = {a + S: np.linalg.norm(J[b + S] - J[a + S]) for S in "LR" for a, b in (("uarm", "farm"), ("farm", "hand"), ("thigh", "shin"), ("shin", "foot"))}
        body = np.unique(P.f); s.skin = {S: body[P.W[body][:, [BI["hand" + S]] + [24 + i for i, n in enumerate(FING) if n[-1] == S]].sum(1) > .9] for S in "LR"}
        s.fold = {S: s.closing(S) for S in "LR"}; s.slide = 0.; s.lean = None
        # the saddle goes up or down until the leg is almost straight at the bottom
        want = way.get("knee", 30 if C["kind"] == "road" else 36); lo, hi = C["room"]
        if slide is None:
            for _ in range(30):
                s.slide = (lo + hi) / 2; k = s.knee(np.pi * 1.5)
                if k > want: lo = s.slide
                else: hi = s.slide
        else: s.slide = slide / 1. * C["k"]
        s.at_rest = s.pose(None)

    def hips(s, tilt, roll=0., sway=0.):
        J = s.J; R = turn(Z, roll) @ turn(X, tilt); c = (J["thighL"] + J["thighR"]) / 2; sit = np.array([0, c[1] - s.way.get("deep", .094), c[2] - .022]); return R, s.C["sit"] + s.C["post"] * s.slide + [sway, 0, s.way.get("ahead", 0)] - R @ (sit - J["hips"])

    def foot(s, S, p):
        """ankle and turn of the foot on its pedal"""
        J = s.J; d = 1 if S == "R" else -1; m, down = pedal(s.C, S, p); ank, toe = J["foot" + S], J["toe" + S]; f = toe - ank; yaw = np.degrees(np.arctan2(f[0] * d, f[2])); R = turn(X, down) @ turn(Y, d * (5 - yaw)); ball = np.array([toe[0], 0, toe[2]]); return m + turn(X, down) @ [0, s.C["sole"], 0] - R @ (ball - ank), R

    def legs(s, Rh, oh, ankles, T, Q):
        J = s.J
        for S, d in (("L", -1), ("R", 1)):
            a, Rf = ankles[S]; h = oh + Rh @ (J["thigh" + S] - J["hips"]); out = s.way.get("knees", .06); k, e = elbow(h, a, s.L["thigh" + S], s.L["shin" + S], Z + X * d * out + Y * .3)
            hinge = norm(np.cross(a - h, k - h)); rest = norm(np.cross(Y * -1, Z)); hinge = hinge * np.sign(hinge @ rest); T["thigh" + S] = frame(k - h, hinge) @ frame(J["shin" + S] - J["thigh" + S], rest).T; T["shin" + S] = frame(e - k, hinge) @ frame(J["foot" + S] - J["shin" + S], rest).T; T["foot" + S] = T["toe" + S] = Rf; Q |= {"thigh" + S: h, "shin" + S: k, "foot" + S: e, "toe" + S: e + Rf @ (J["toe" + S] - J["foot" + S])}
            s.bent = getattr(s, "bent", {}) | {S: np.degrees(np.arccos(np.clip(norm(k - h) @ norm(e - k), -1, 1)))}

    def knee(s, p):
        R, o = s.hips((s.way["lean"][0] + s.way["lean"][1]) / 2 * s.way["hips"]); s.legs(R, o, {S: s.foot(S, p) for S in "LR"}, {}, {}); return s.bent["R"]

    # ---------------------------------------------------------------- the hand

    def hand(s, S):
        """a hand at rest: wrist, thumb's side, fingers, palm"""
        J, d = s.J, -1 if S == "L" else 1; o = J["hand" + S]; f = norm(J[f"finger3-1.{S}"] - o); n = norm(np.cross(J[f"finger2-1.{S}"] - o, J[f"finger5-1.{S}"] - o)); n = n * -np.sign(n[0]) * d; n = norm(n - f * (f @ n)); return o, np.cross(n, f) * d, f, n

    def closing(s, S):
        """turns of the fingers (against the hand at rest) round the grip, which lies across the hand; also where it lies: along the fingers, away from the palm"""
        P, J, C = s.P, s.J, s.C; o, u, f, n = s.hand(S); r = C["hands"][0]["r"]; drop = C["bar"] == "drop"; tilt = np.radians(12); ax = norm(u * np.cos(tilt) - f * np.sin(tilt)) if not drop else None; pts = P.v[s.skin[S]]
        if drop: r = .019; far = .070; ax = norm(f * .93 + u * .36)          # the horn of the hood points ahead between thumb and first finger
        else: far = .080
        c = o + f * far + n * .05; own = P.W[s.skin[S]][:, BI["hand" + S]] > .6; q = pts[own] - c; q -= np.outer(q @ ax, ax); gap = np.linalg.norm(q, axis=1); near = np.abs((pts[own] - c) @ ax) < .035
        for _ in range(30):                                                       # it lies against the palm
            q = pts[own][near] - c; q -= np.outer(q @ ax, ax); e = np.linalg.norm(q, axis=1).min() - (r - .0015); c = c - n * e * .8
            if abs(e) < 2e-4: break
        T = {}; cl = -norm(np.cross(n, u)) * 0; sg = 1 if np.cross(u, f) @ n > 0 else -1; hinge = u * sg                   # turning round it brings the fingers towards the palm
        dist = lambda p: np.linalg.norm((p - c) - np.outer((p - c) @ ax, ax), axis=-1); rad = dict(zip(range(1, 6), (.0095, .0083, .0083, .0078, .0068)))
        for g in range(2, 6):
            R = np.eye(3); at = J[f"finger{g}-1.{S}"]; lim = (75, 95, 60) if not drop else ((22, 38, 20), (28, 46, 24), (34, 52, 26), (40, 58, 28))[g - 2]
            for b in range(1, 4):
                a0, a1 = J[f"finger{g}-{b}.{S}"], J[f"finger{g}-{b + 1}.{S}"]; best = R
                for t in np.arange(-30, lim[b - 1], 1.5):
                    Rt = turn(hinge, t) @ R; l = at + np.outer(np.linspace(.35, 1., 6), Rt @ (a1 - a0))
                    if not drop and dist(l).min() < r + rad[g]: break
                    best = Rt
                R = best; T[f"finger{g}-{b}.{S}"] = R; at = at + R @ (a1 - a0)
        # the thumb comes round from the other side, its tip near the first fingers
        j = [J[f"finger1-{b}.{S}"] for b in range(1, 5)]; tip2 = J[f"finger2-2.{S}"]; want = c + ax * ((tip2 - c) @ ax - (.004 if not drop else 0)) + norm(n + f * (.35 if not drop else -.2)) * (r + rad[1]) if not drop else c + ax * .030 + norm(n * .5 - np.cross(ax, n) * np.sign(np.cross(ax, n) @ u) * -1.) * (r + rad[1])
        def chain(v): R1 = turn(X, v[0]) @ turn(Y, v[1]) @ turn(Z, v[2]); k = norm(np.cross(R1 @ (j[1] - j[0]), n)); k = k if norm(np.cross(k, R1 @ (j[1] - j[0]))) @ norm(c - j[1]) > 0 else -k; R2 = turn(k, abs(v[3])) @ R1; R3 = turn(k, abs(v[4])) @ R2; p1 = j[0] + R1 @ (j[1] - j[0]); p2 = p1 + R2 @ (j[2] - j[1]); p3 = p2 + R3 @ (j[3] - j[2]); return (R1, R2, R3), (p1, p2, p3)
        def cost(v): (_, (p1, p2, p3)) = chain(v); l = np.vstack([p1 + (p2 - p1) * t for t in (.3, .6, 1)] + [p2 + (p3 - p2) * t for t in (.4, .7, 1)]); g = dist(l) - (r + rad[1]); return ((p3 - want) ** 2).sum() * 3e3 + (np.minimum(g, 0) ** 2).sum() * 2e4 + (np.maximum(g[2:], 0) ** 2).sum() * 2e3 + (np.array(v[:3]) ** 2).sum() * 4e-4 + (np.maximum(np.abs(v[3:]) - 45, 0) ** 2).sum() * 1e-3
        v = min((minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=.05, fatol=1e-5)) for x0 in ([0, 0, 0, 20, 20], [20, 0, 0, 10, 10], [-20, 0, 0, 10, 10], [0, 25, 0, 10, 10], [0, -25, 0, 10, 10])), key=lambda m: m.fun).x; Rs, _ = chain(v)
        for b, R in enumerate(Rs): T[f"finger1-{b + 1}.{S}"] = R
        return dict(T=T, off=c - o, ax=ax, u=u, f=f, n=n)

    def arms(s, Rc, oc, T, Q):
        """hands on the grips, elbows where they fall"""
        J, C = s.J, s.C
        for S, d, h in (("L", -1, C["hands"][1]), ("R", 1, C["hands"][0])):
            F = s.fold[S]; Rk = turn(X, -s.way.get("forward", 8)) @ turn(Y, -d * s.way.get("reach", 16)) @ Rc; k = oc + Rc @ (J["clav" + S] - J["chest"]); T["clav" + S] = Rk; Q["clav" + S] = k; a = k + Rk @ (J["uarm" + S] - J["clav" + S]); Q["uarm" + S] = a; w = h["at"] + [0, .03, -.08]; pole = norm(np.array([d * s.way["out"], -1, -.25]))
            for _ in range(12):
                e, _w = elbow(a, w, s.L["uarm" + S], s.L["farm" + S], pole); arm = norm(w - e)
                if C["bar"] == "drop":                                             # palm on the hood, looking down and to the middle
                    ax = norm(h["along"] + np.array([-d * .05, .05, 0])); n = norm(np.array([-d * .62, -.78, 0])); n = norm(n - ax * (ax @ n)); A = np.stack([ax, n, np.cross(ax, n)], 1); a0 = F["ax"]; n0 = norm(F["n"] - a0 * (a0 @ F["n"])); B = np.stack([a0, n0, np.cross(a0, n0)], 1); R = A @ B.T; g = h["at"] - np.array([0, .019, 0])
                else:                                                              # the grip across the palm; the hand goes on where the arm points, a little up
                    ax = -h["along"]; f = arm + np.cross(X, arm) * -.0; f = norm(f - ax * (ax @ f)); up = np.cross(ax, f); up = up * np.sign(up[1]); f = norm(f + up * s.way.get("wrist", .22)); a0 = F["ax"]; f0 = norm(F["f"] - a0 * (a0 @ F["f"])); A = np.stack([ax, f, np.cross(ax, f)], 1); B = np.stack([a0, f0, np.cross(a0, f0)], 1); R = A @ B.T; g = h["at"]
                w1 = g - R @ F["off"]; w = w + (w1 - w) * .7
            e, wr = elbow(a, w, s.L["uarm" + S], s.L["farm" + S], pole); s.miss = max(getattr(s, "miss", 0), np.linalg.norm(wr - w)); s.arm = np.degrees(np.arccos(np.clip(norm(e - a) @ norm(w - e), -1, 1)))
            hinge = lambda a_, b_, c_: norm(np.cross(b_ - a_, c_ - b_)); h0, h1 = hinge(J["uarm" + S], J["farm" + S], J["hand" + S]), hinge(a, e, w); T["uarm" + S] = frame(e - a, h1) @ frame(J["farm" + S] - J["uarm" + S], h0).T; Rf = frame(w - e, h1) @ frame(J["hand" + S] - J["farm" + S], h0).T
            ax = norm(w - e); D = R @ Rf.T; q = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); tw = 2 * np.degrees(np.arctan2(q @ ax, 1 + np.trace(D))); T["farm" + S] = turn(ax, tw * .5) @ Rf; s.twist = getattr(s, "twist", {}) | {S: tw}; T["hand" + S] = R; Q["farm" + S], Q["hand" + S] = e, w
            for g_ in range(1, 6):
                o = w + R @ (J[f"finger{g_}-1.{S}"] - J["hand" + S])
                for b in range(1, 4): k_ = f"finger{g_}-{b}.{S}"; T[k_] = R @ F["T"][k_]; Q[k_] = o; o = o + T[k_] @ (J[f"finger{g_}-{b + 1}.{S}"] - J[k_])

    # ---------------------------------------------------------------- all of it

    def trunk(s, lean, roll=0., sway=0.):
        J, w = s.J, s.way; T, Q = {}, {}; Rh, oh = s.hips(lean * w["hips"], roll, sway); T["hips"], Q["hips"] = Rh, oh; at, o, R = "hips", oh, Rh
        for b, k in (("spine", w["spine"]), ("chest", 1.0), ("neck", None), ("head", None)):
            o = o + R @ (J[b] - J[at]); hd = turn(X, w["look"]); R = turn(Z, -roll * .4) @ turn(X, lean * k) if k else hd if b == "head" else turn(X, .45 * lean + .55 * w["look"] + 6); T[b], Q[b] = R, o; at = b
        for b, m in (("bag", "chest"), ("tail", "head"), ("spare", "hips")): T[b] = T[m]; Q[b] = Q[m] + T[m] @ (J[b] - J[m])
        return T, Q

    def pose(s, p, roll=0., sway=0.):
        """turns and places of all bones; p None: the pose in which they are made, both legs half way"""
        if s.lean is None:                                                        # as far forward as the arms ask for
            lo, hi = s.way["lean"]
            for _ in range(24):
                m = (lo + hi) / 2; T, Q = s.trunk(m); s.arms(T["chest"], Q["chest"], T, Q); lo, hi = (m, hi) if s.arm < s.way["bend"] else (lo, m)
            s.lean = (lo + hi) / 2; s.miss = 0
        T, Q = s.trunk(s.lean, roll, sway); s.arms(T["chest"], Q["chest"], T, Q); s.legs(T["hips"], Q["hips"], {S: s.half(S) if p is None else s.foot(S, p) for S in "LR"}, T, Q); return T, Q

    def half(s, S):
        """an ankle in the middle between top and bottom, as far as the bends of hip and knee go"""
        if not hasattr(s, "_half"):
            T0, Q0 = s.trunk(s.lean); a = []
            for p in np.arange(32) / 32 * 2 * np.pi: T, Q = {}, dict(Q0); s.legs(T0["hips"], Q0["hips"], {k: s.foot(k, p) for k in "LR"}, T, Q); h, k, e = (Q[b + "R"] for b in ("thigh", "shin", "foot")); a.append((np.arctan2(k[2] - h[2], h[1] - k[1]), np.arctan2(e[2] - k[2], k[1] - e[1])))
            a = np.array(a); m = (a.max(0) + a.min(0)) / 2; s.range = np.degrees([a.min(0), a.max(0)]).round(); s._half = m
        m = s._half; T0, Q0 = s.trunk(s.lean); h = Q0["hips"] + T0["hips"] @ (s.J["thigh" + S] - s.J["hips"]); k = h + s.L["thigh" + S] * np.array([0, -np.cos(m[0]), np.sin(m[0])]); e = k + s.L["shin" + S] * np.array([0, -np.cos(m[1]), np.sin(m[1])]); e[0] = s.foot(S, 0)[0][0]; return e, turn(X, 14) @ turn(Y, 0)

    def matrices(s, T, Q, names=NAMES): return np.stack([np.c_[T[n], Q[n] - T[n] @ s.J[n]] for n in names])


def go(M, W, x, n=None):
    T = np.tensordot(W, M, 1); y = np.einsum("nij,nj->ni", T[:, :, :3], x) + T[:, :, 3]; return y if n is None else (y, norm(np.einsum("nij,nj->ni", T[:, :, :3], n)))


if __name__ == "__main__":
    import sys, quick
    from looks import TYPES
    from mh import Person, WORK, tris
    out = WORK + "look/"; ps = []
    for a in sys.argv[1:]:
        v, t, size = a.split(":"); T = next(t_ for t_ in TYPES if t_["name"] == t); P = Person(more=T.get("more", ()), **T["body"]); C = contacts(int(v), float(size)); r = Rider(P, C); k = 1 / C["k"]
        print(a, C["kind"], "saddle %+.0f mm" % (r.slide * k * 1e3), "lean %.0f" % r.lean, "elbow %.0f" % r.arm, "twist", {q: round(x) for q, x in r.twist.items()}, "hands miss %.1f mm" % (r.miss * 1e3), "thigh, shin", r.range.tolist(), "knee %.0f" % r.knee(np.pi * 1.5)); V, F = bike(int(v)); f = tris(P.f); o = [(V * C["k"] + 0, F, (.10, .11, .13)), None]
        o[1] = (go(r.matrices(*r.pose(np.pi * .5 + .3)), P.W, P.v), f, (.55, .38, .30)); h = C["hands"][0]["at"]
        for i, (e, at, fv, z) in enumerate((((4.6, 1.1, .3), (0, .85, 0), 25, (760, 760)), ((1.6, 1.3, 4.4), (0, .85, 0), 25, (520, 760)))): quick.shot(out + f"ride{v}{i}.png", o, e, at, fv, z)
        quick.row([out + f"ride{v}{i}.png" for i in range(2)], out + f"ride_{v}.png", 620)
        for i, e in enumerate(([.40, .22, .30], [.10, .05, .55], [-.45, .10, .20], [.15, -.45, .30])): quick.shot(out + f"hand{v}{i}.png", o, tuple(h + e), tuple(h - [0, 0, .02]), 26, (560, 560), floor=False)
        quick.row([out + f"hand{v}{i}.png" for i in range(4)], out + f"hand_{v}.png", 560)

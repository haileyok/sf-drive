"""What people on bicycles do: a turn of the cranks, waiting at a light with one foot down, falling to one side and getting on again. Matrices of the 24 bones against the resting pose of riding (saddle.py), in the measure of the bodies.
ride and stop stand in the frame of the bicycle, the falls in that of the ground, origin where the bicycle's was. Falls are written for the right side; for the left everything changes sides."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline
from mh import BONES, between, norm, turn
from saddle import X, Y, Z, elbow, frame

ease = lambda a, b, t: (lambda u: u * u * (3 - 2 * u))(np.clip((np.asarray(t, float) - a) / (b - a), 0, 1))
TIP, DOWN, LIES, UP = 1.27, .55, 4.2, 1.5                                 # the bicycle: how far it tips, how long it falls, lies, gets up
LEAN = .21                                                                 # at a light, to the right


def against(T, Q, bind): T0, Q0 = bind; return np.stack([np.c_[T[b] @ T0[b].T, Q[b] - T[b] @ T0[b].T @ Q0[b]] for b in BONES])


def tipped(t):
    """how far the bicycle lies over, in radians"""
    return TIP * np.where(t < DOWN, (t / DOWN) ** 2, np.where(t < DOWN + LIES, 1, .5 + .5 * np.cos(np.pi * np.clip((t - DOWN - LIES) / UP, 0, 1))))


def ride(r, n=32):
    """one turn: the hips go down with the foot that is down, the shoulders keep still"""
    return np.stack([against(*r.pose(p, roll=1.4 * np.sin(p), sway=.004 * np.cos(p)), r.at_rest) for p in np.arange(n) / n * 2 * np.pi])


# ------------------------------------------------------------------ a body from places and directions

def limbs(r, T, Q, hands, feet):
    """arms and legs to where they are wanted. hands[S] = (wrist, turn of the hand, pole of the elbow), feet[S] = (ankle, turn of the foot, pole of the knee). Turns are against the standing pose"""
    J = r.J
    for S, d in (("L", -1), ("R", 1)):
        w, R, pole = hands[S]; k = Q["chest"] + T["chest"] @ (J["clav" + S] - J["chest"]); reach = norm(w - k); Rc = T["chest"]; q = Rc @ between(X * d, norm(X * d + .28 * (Rc.T @ reach))); T["clav" + S], Q["clav" + S] = q, k; a = k + q @ (J["uarm" + S] - J["clav" + S]); Q["uarm" + S] = a; e, w = elbow(a, w, r.L["uarm" + S], r.L["farm" + S], pole)
        h = lambda a_, b_, c_: norm(np.cross(b_ - a_, c_ - b_)); h0, h1 = h(J["uarm" + S], J["farm" + S], J["hand" + S]), h(a, e, w); T["uarm" + S] = frame(e - a, h1) @ frame(J["farm" + S] - J["uarm" + S], h0).T; Rf = frame(w - e, h1) @ frame(J["hand" + S] - J["farm" + S], h0).T; ax = norm(w - e); D = R @ Rf.T; q = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); tw = 2 * np.degrees(np.arctan2(q @ ax, 1 + np.trace(D))); tw = (tw + 180) % 360 - 180; T["farm" + S] = turn(ax, tw * .5) @ Rf; T["hand" + S] = R; Q["farm" + S], Q["hand" + S] = e, w
        a, Rf, pole = feet[S]; h_ = Q["hips"] + T["hips"] @ (J["thigh" + S] - J["hips"]); k, e = elbow(h_, a, r.L["thigh" + S], r.L["shin" + S], pole); rest = norm(np.cross(-Y, Z)); hinge = norm(np.cross(e - h_, k - h_)); hinge = hinge if np.cross(hinge, norm(k - h_)) @ pole > 0 or True else -hinge
        s = np.sign(np.cross(norm(e - k), norm(k - h_)) @ hinge) or 1; hinge = hinge * s; T["thigh" + S] = frame(k - h_, hinge) @ frame(J["shin" + S] - J["thigh" + S], rest).T; T["shin" + S] = frame(e - k, hinge) @ frame(J["foot" + S] - J["shin" + S], rest).T; T["foot" + S] = T["toe" + S] = Rf; Q |= {"thigh" + S: h_, "shin" + S: k, "foot" + S: e, "toe" + S: e + Rf @ (J["toe" + S] - J["foot" + S])}


def spine(r, Rh, oh, Rc, Rd):
    """from the hips up: chest turned as Rc, head as Rd, half of each on the way"""
    J = r.J; T, Q = {"hips": Rh}, {"hips": oh}; mid = lambda a, b, t: a @ Rotation.from_rotvec(Rotation.from_matrix(a.T @ b).as_rotvec() * t).as_matrix(); o, R, at = oh, Rh, "hips"
    for b, q in (("spine", mid(Rh, Rc, .55)), ("chest", Rc), ("neck", mid(Rc, Rd, .45)), ("head", Rd)): o = o + R @ (J[b] - J[at]); T[b], Q[b] = q, o; R, at = q, b
    for b, m in (("bag", "chest"), ("tail", "head"), ("spare", "hips")): T[b], Q[b] = T[m], Q[m] + T[m] @ (J[b] - J[m])
    return T, Q


def facing(up, fwd):
    """a turn of the trunk whose up and front look there"""
    u = norm(np.array(up, float)); f = np.array(fwd, float); f = norm(f - u * (u @ f)); return np.stack([np.cross(u, f), u, f], 1)


def sole(r, S, ball, fwd, up=Y):
    """the ankle for a foot whose ball stands at a place; the rest of the foot looks to fwd"""
    J = r.J; b = np.array([J["toe" + S][0], 0, J["toe" + S][2]]); d = -1 if S == "L" else 1; f = J["toe" + S] - J["foot" + S]; yaw = np.degrees(np.arctan2(f[0], f[2])); R = facing(up, fwd) @ turn(Y, -yaw); return np.array(ball, float) - R @ (b - J["foot" + S]), R


def palm(r, S, at, fingers, looks):
    """the wrist for a hand whose palm lies at a place, fingers pointing and palm looking so"""
    o, u, f, n = r.hand(S); A = np.stack([norm(np.array(fingers, float)), np.zeros(3), np.zeros(3)], 1); a = A[:, 0]; b = norm(np.array(looks, float) - a * (a @ np.array(looks, float))); R = np.stack([a, b, np.cross(a, b)], 1) @ np.stack([f, n, np.cross(f, n)], 1).T; return np.array(at, float) - R @ (f * .075 + n * .022), R


# ------------------------------------------------------------------ at a light

def stop(r, n=48):
    """the right foot on the ground, the left one on its pedal; the trunk stands up straighter than the bicycle; they look round while they wait"""
    G = turn(Z, np.degrees(LEAN)); J = r.J; bind = r.at_rest; out = []; zf = r.C["sit"][2] + .20 * r.C["k"]; lean0 = r.lean; best = None
    for off in np.linspace(0, 1, 21):                                          # as much off the saddle as the leg needs
        T, Q = {}, {}; Rh, oh = r.hips(lean0 * r.way["hips"] * .8, roll=5., sway=.022); oh = oh + [.014 * off, -.13 * off, .20 * off]; hip = oh + Rh @ (J["thighR"] - J["hips"])
        for pitch in (0, 10, 20, 30):
            f = norm(np.array([.16, -np.tan(np.radians(pitch)), 1])); a, R = sole(r, "R", G @ [.33 * r.C["k"], .004, zf + .09 + .1 * off], G @ f, G @ facing(Y, f)[:, 1]); d = np.linalg.norm(a - hip)
            if d < (r.L["thighR"] + r.L["shinR"]) * .994: best = (off, a, R, Rh, oh); break
        if best: break
    if best is None: best = (off, a, R, Rh, oh)
    off, aR, fR, Rh, oh = best; aL, fL = r.foot("L", np.pi / 2); up = np.degrees(LEAN)
    lo, hi = max(4, lean0 - 16), lean0 + 8
    for i in range(n):
        t = i / n * 2 * np.pi; look = 26 * np.sin(t) ** 3 + 7 * np.sin(2 * t); breath = .6 * np.sin(3 * t); h = {}
        def arms(l):
            Rc = turn(Z, up * .62) @ turn(Y, look * .12) @ turn(X, l + breath * .4); Rd = turn(Z, up * .92) @ turn(Y, look) @ turn(X, r.way["look"] + 3 * np.cos(t)); T, Q = spine(r, Rh, oh, Rc, Rd); r.arms(T["chest"], Q["chest"], T, Q); return T, Q
        a, b = lo, hi
        for _ in range(14):
            m = (a + b) / 2; arms(m); a, b = (m, b) if r.arm < max(12, r.way["bend"] * .7) else (a, m)
        T, Q = arms((a + b) / 2) if i == 0 else arms(stop.l); stop.l = (a + b) / 2 if i == 0 else stop.l; keep = dict(T), dict(Q); hands = {S: (Q["hand" + S], T["hand" + S], None) for S in "LR"}; feet = {"L": (aL, fL, Z - X * .10 + Y * .3), "R": (aR, fR, Z + X * .25)}; r_legs(r, T, Q, feet); out.append(against(T, Q, bind))
    print("      waits: %.0f %% off the saddle" % (off * 100)); return np.stack(out)


def r_legs(r, T, Q, feet):
    H = {S: (Q["hand" + S], T["hand" + S], -Y) for S in "LR"}; T2, Q2 = dict(T), dict(Q); limbs(r, T2, Q2, H, feet)
    for S in "LR":
        for b in ("thigh", "shin", "foot", "toe"): T[b + S], Q[b + S] = T2[b + S], Q2[b + S]


# ------------------------------------------------------------------ the fall

def keys(k):
    """times; hips: place, up, front; chest: up, front; head: up, front; hands: place, fingers, palm, elbow's side; feet: ball, front, up, knee's side. Metres for a body of 1.72 m; x away from the bicycle on the side it falls to"""
    H = dict(  # t: hips at, up, front | chest up, front | head up, front
        a=(.00, (.00, 1.02, -.36), (0, 1, .3), (0, -.3, 1), (0, 1, .4), (0, -.4, 1), (0, 1, 0), (0, 0, 1)),
        b=(.25, (.34, .93, -.24), (.35, 1, .3), (0, -.3, 1), (.45, 1, .5), (-.1, -.4, 1), (.25, 1, 0), (.3, -.4, 1)),
        c=(.55, (1.02, .26, -.10), (.75, .55, .35), (-.75, .2, .7), (.70, .62, .55), (-.6, -.1, .8), (.35, 1, .3), (-.1, -.5, 1)),
        d=(.80, (1.34, .165, -.04), (.45, .25, .85), (-.95, .10, .45), (.42, .62, .75), (-.85, .05, .5), (.25, 1, .35), (-.5, -.45, .8)),
        e=(1.30, (1.42, .150, .00), (.40, .16, .90), (-1, .06, .4), (.40, .52, .80), (-.9, .0, .45), (.30, 1, .45), (-.6, -.65, .6)),
        f=(2.10, (1.42, .150, .00), (.40, .18, .90), (-1, .08, .4), (.40, .60, .76), (-.9, .05, .45), (.20, 1, .30), (-.8, -.25, .6)),
        g=(2.75, (1.38, .135, -.02), (.12, 1, -.10), (-.85, .1, .5), (.02, 1, .12), (-.85, -.1, .5), (0, 1, .05), (-.8, -.35, .5)),
        h=(3.35, (1.38, .135, -.02), (.14, 1, -.12), (-.85, .1, .5), (-.05, 1, .16), (-.85, -.2, .5), (-.05, 1, .1), (-.6, -.5, .7)),
        i=(3.95, (1.24, .36, -.02), (-.35, 1, .20), (-.85, -.35, .5), (-.62, .85, .40), (-.75, -.5, .5), (-.25, 1, .15), (-.9, -.35, .4)),
        j=(4.60, (1.22, .84, -.08), (-.42, 1, .20), (-.8, -.4, .5), (-.75, .72, .40), (-.7, -.6, .45), (-.3, 1, .15), (-.85, -.5, .4)),
        k=(5.10, (1.02, .88, -.12), (-.30, 1, .22), (-.7, -.3, .65), (-.52, .85, .42), (-.6, -.5, .65), (-.2, 1, .1), (-.6, -.35, .75)),
        l=(5.60, (.58, .93, -.28), (-.10, 1, .24), (-.3, -.25, .95), (-.22, .95, .40), (-.25, -.4, .95), (-.05, 1, 0), (-.1, -.15, 1)),
        m=(5.95, (.22, 1.01, -.36), (-.12, 1, .30), (-.1, -.3, 1), (-.08, .95, .42), (-.05, -.4, 1), (0, 1, 0), (0, -.1, 1)),
        n=(6.30, (.00, 1.02, -.36), (0, 1, .3), (0, -.3, 1), (0, 1, .4), (0, -.4, 1), (0, 1, 0), (0, 0, 1)))
    # the hand on the side of the fall (N) and the other one (O): t, palm at, fingers, palm looks, elbow
    N = [(.00, (.30, .95, .35), (.2, -.2, 1), (0, -1, 0), (1, -.5, -.3)), (.25, (.80, .62, .30), (.5, -.5, .8), (.3, -1, .2), (.6, .3, -1)), (.52, (1.42, .03, .42), (.55, 0, .8), (0, -1, 0), (.6, .4, -.8)), (.80, (1.66, .025, .62), (.2, 0, 1), (0, -1, 0), (1, -.3, -.4)), (1.30, (1.70, .025, .66), (-.1, 0, 1), (0, -1, 0), (1, -.4, -.4)), (2.10, (1.70, .025, .64), (0, 0, 1), (0, -1, 0), (1, -.4, -.4)), (2.75, (1.68, .025, -.02), (.75, 0, -.5), (0, -1, 0), (.6, .3, -1)), (3.35, (1.68, .025, -.02), (.75, 0, -.5), (0, -1, 0), (.6, .3, -1)), (3.80, (1.50, .03, .22), (-.3, 0, 1), (0, -1, 0), (.8, .5, -.5)), (4.35, (1.02, .50, .26), (-.6, -.5, .5), (-.3, -1, 0), (.7, -.4, -.6)), (4.75, (.95, .40, .42), (-.7, -.4, .5), (0, -1, 0), (.8, -.3, -.5)), (6.30, (.30, .95, .35), (.2, -.2, 1), (0, -1, 0), (1, -.5, -.3))]
    O = [(.00, (-.30, .95, .35), (-.2, -.2, 1), (0, -1, 0), (-1, -.5, -.3)), (.30, (.30, .95, .42), (.3, -.3, 1), (.2, -1, .2), (-.8, -.4, -.4)), (.62, (1.10, .10, .55), (.3, -.1, 1), (0, -1, 0), (-.8, .4, -.4)), (1.00, (1.16, .025, .42), (.1, 0, 1), (0, -1, 0), (-.8, .5, -.6)), (1.60, (1.18, .025, .40), (.1, 0, 1), (0, -1, 0), (-.8, .5, -.6)), (2.30, (1.16, .10, .32), (0, -.2, 1), (0, -1, 0), (-.8, .4, -.6)), (2.85, (1.02, .36, .22), (-.6, -.4, .6), (0, -1, 0), (-.5, .0, -1)), (3.35, (1.50, .30, .12), (.9, .1, .4), (-.2, -1, 0), (-.6, -.6, .4)), (3.90, (.98, .42, .24), (-.6, -.5, .5), (0, -1, 0), (-.6, -.2, -.8)), (4.40, (.92, .36, .26), (-.7, -.5, .5), (0, -1, 0), (-.6, -.3, -.8)), (4.75, (.92, .34, .20), (-.7, -.5, .5), (0, -1, 0), (-.6, -.3, -.8)), (6.30, (-.30, .95, .35), (-.2, -.2, 1), (0, -1, 0), (-1, -.5, -.3))]
    # the foot on that side and the other one: t, ball at, front, up, knee
    A = [(.00, (.12, .40, .0), (0, 0, 1), (0, 1, 0), (.1, .3, 1)), (.28, (.62, .10, .10), (.4, -.2, 1), (0, 1, .2), (.3, .2, 1)), (.55, (.86, .035, .42), (.2, -.1, 1), (.6, .8, 0), (-.2, .5, 1)), (.85, (1.02, .040, -.28), (-.6, -.05, -.4), (-.4, .9, 0), (-1, .10, .25)), (1.30, (1.08, .040, -.34), (-.6, 0, -.45), (-.5, .85, 0), (-1, .06, .2)), (2.10, (1.06, .040, -.32), (-.6, 0, -.45), (-.5, .85, 0), (-1, .06, .2)), (2.75, (.98, .012, .34), (-.8, 0, .5), (0, 1, 0), (-.5, 1, .3)), (3.45, (1.00, .012, .30), (-.8, 0, .5), (0, 1, 0), (-.5, 1, .3)), (3.95, (1.04, .004, .26), (-.8, 0, .5), (0, 1, 0), (-.7, .8, .4)), (4.60, (1.08, .004, .16), (-.8, 0, .5), (0, 1, 0), (-.8, .5, .4)), (5.05, (1.04, .004, .10), (-.7, 0, .6), (0, 1, 0), (-.7, .3, .6)), (5.40, (.62, .06, -.06), (-.3, -.2, 1), (0, 1, 0), (-.2, .3, 1)), (5.65, (.42, .004, -.08), (.05, 0, 1), (0, 1, 0), (.1, .2, 1)), (6.10, (.34, .004, -.10), (.1, 0, 1), (0, 1, 0), (.2, .2, 1)), (6.30, (.12, .40, .0), (0, 0, 1), (0, 1, 0), (.1, .3, 1))]
    B = [(.00, (-.12, .12, .0), (0, 0, 1), (0, 1, 0), (-.1, .3, 1)), (.30, (.10, .55, -.10), (.1, -.4, 1), (0, 1, .3), (0, .4, 1)), (.60, (.74, .30, -.16), (.3, -.5, .7), (.3, .8, .4), (-.3, .8, .7)), (.90, (.92, .07, .02), (-.4, -.15, .1), (-.2, 1, 0), (-.9, .5, .4)), (1.40, (.96, .055, .00), (-.6, -.1, 0), (-.25, 1, 0), (-1, .45, .3)), (2.10, (.96, .055, .02), (-.6, -.1, 0), (-.25, 1, 0), (-1, .45, .3)), (2.75, (1.02, .012, -.14), (-1, 0, .25), (0, 1, 0), (-.7, 1, .1)), (3.45, (1.04, .012, -.18), (-1, 0, .25), (0, 1, 0), (-.7, 1, .1)), (3.95, (1.22, .004, -.36), (-.8, 0, .4), (0, 1, 0), (-.9, .35, .3)), (4.60, (1.16, .004, -.26), (-.8, 0, .5), (0, 1, 0), (-.8, .4, .4)), (5.15, (1.10, .004, -.28), (-.6, 0, .7), (0, 1, 0), (-.6, .3, .7)), (5.45, (.80, .40, -.80), (.1, -.5, .8), (0, 1, .4), (0, -.2, 1)), (5.72, (.10, 1.06, -.88), (.1, -.5, .9), (0, 1, .4), (-.5, .2, .9)), (5.98, (-.30, .62, -.30), (0, -.3, 1), (0, 1, .2), (-.5, .3, 1)), (6.30, (-.12, .12, .0), (0, 0, 1), (0, 1, 0), (-.1, .3, 1))]
    return list(H.values()), N, O, A, B


def path(rows, i): return PchipInterpolator([q[0] for q in rows], np.array([q[i] for q in rows], float), axis=0)


def turning(rows, i, make): t = [q[0] for q in rows]; return RotationSpline(t, Rotation.from_matrix(np.stack([make(q[i], q[i + 1]) for q in rows])))


def fall(r, side=1, seconds=6.3, rate=10):
    """side 1: to the right"""
    H, N, O, A, B = keys(1); n = int(round(seconds * rate)); ts = np.linspace(0, seconds, n); J = r.J; bind = r.at_rest; k_ = r.C["k"]; own, other = ("R", "L") if side > 0 else ("L", "R"); m = np.array([side, 1, 1.]); flip = np.diag(m); out = []
    bikeframe = lambda t: turn(Z, -np.degrees(tipped(t)) * side); T0, Q0 = r.pose(np.pi * .5 if side > 0 else np.pi * 1.5); mir = lambda R: flip @ R @ flip if side < 0 else R
    # places are written for the right side; turns are mirrored with them
    ph, uh, ch, he = path(H, 1), turning(H, 2, facing), turning(H, 4, facing), turning(H, 6, facing); W = {}
    for S, rows in ((own, N), (other, O)):
        wr = [palm(r, S, np.array(q[1]) * m, np.array(q[2]) * m, np.array(q[3]) * m) for q in rows]; t = [q[0] for q in rows]; W[S] = (PchipInterpolator(t, np.stack([a for a, _ in wr])), RotationSpline(t, Rotation.from_matrix(np.stack([b for _, b in wr]))), path(rows, 4))
    F = {}
    for S, rows in ((own, A), (other, B)):
        an = [sole(r, S, np.array(q[1]) * m, np.array(q[2]) * m, np.array(q[3]) * m) for q in rows]; t = [q[0] for q in rows]; F[S] = (PchipInterpolator(t, np.stack([a for a, _ in an])), RotationSpline(t, Rotation.from_matrix(np.stack([b for _, b in an]))), path(rows, 4))
    mix = lambda a, b, u: a @ Rotation.from_rotvec(Rotation.from_matrix(a.T @ b).as_rotvec() * u).as_matrix()
    for t in ts:
        G = bikeframe(t); trunk = 1 - ease(.05, .38, t) + ease(5.85, 6.25, t); hold = {own: 1 - ease(.20, .36, t) + ease(4.30, 4.75, t), other: 1 - ease(.26, .44, t) + ease(4.45, 4.90, t)}; stand_ = {own: 1 - ease(.06, .26, t) + ease(6.05, 6.28, t), other: 1 - ease(.12, .34, t) + ease(5.85, 6.20, t)}
        o = ph(t) * m * (1 - trunk) + (G @ Q0["hips"]) * trunk; Rh = mix(mir(uh(t).as_matrix()), G @ T0["hips"], trunk); Rc = mix(mir(ch(t).as_matrix()), G @ T0["chest"], trunk); Rd = mix(mir(he(t).as_matrix()), G @ T0["head"], trunk)
        T, Q = spine(r, Rh, o, Rc, Rd); hands, feet = {}, {}
        for S in "LR":
            u = hold[S]; g, R = G @ Q0["hand" + S], G @ T0["hand" + S]; hands[S] = (W[S][0](t) * (1 - u) + g * u, mix(W[S][1](t).as_matrix(), R, u), W[S][2](t) * m * (1 - u) + G @ (Q0["farm" + S] - (Q0["uarm" + S] + Q0["hand" + S]) / 2) * 8 * u)
            u = stand_[S]; g, R = G @ Q0["foot" + S], G @ T0["foot" + S]; feet[S] = (F[S][0](t) * (1 - u) + g * u, mix(F[S][1](t).as_matrix(), R, u), F[S][2](t) * m * (1 - u) + G @ (Q0["shin" + S] - (Q0["thigh" + S] + Q0["foot" + S]) / 2) * 6 * u)
        limbs(r, T, Q, hands, feet); out.append((T, Q))
    return np.stack([against(T, Q, bind) for T, Q in out]), ts


def grounded(M, x, W, low=.0, soft=4):
    """nothing goes into the ground: whole moments are lifted by what is missing, smoothly"""
    from saddle import go
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    y = np.array([go(m, W, x)[:, 1].min() for m in M]); up = np.maximum(low - y, 0); up = np.maximum(gaussian_filter1d(maximum_filter1d(up, 3), 1.0), up); M = M.copy(); M[:, :, 1, 3] += up[:, None]; return M, up


if __name__ == "__main__":                                                  # a strip of pictures: py acts.py <bicycle>:<body>:<size> [stop | left | right]
    import sys, quick
    from looks import TYPES
    from mh import Person, WORK, tris
    from saddle import Rider, bike, contacts, go
    v, t, size = sys.argv[1].split(":"); T_ = next(q for q in TYPES if q["name"] == t); P = Person(more=T_.get("more", ()), **T_["body"]); C = contacts(int(v), float(size)); r = Rider(P, C); B = r.matrices(*r.at_rest); x = go(B, P.W, P.v); f = tris(P.f); V, F_ = bike(int(v)); V = V * C["k"]; out = WORK + "look/"; what = sys.argv[2] if len(sys.argv) > 2 else "right"; ps = []; u = np.unique(P.f)
    if what == "stop": M = stop(r); ts = np.arange(len(M)); pick = [0, 12, 24, 36]
    else: M, ts = fall(r, 1 if what == "right" else -1); M, up = grounded(M, x[u], P.W24[u]); print("lifted by up to %.0f mm" % (up.max() * 1e3)); pick = [int(np.argmin(np.abs(ts - q))) for q in (.0, .2, .35, .55, .8, 1.3, 2.1, 2.45, 2.8, 3.35, 3.7, 4.0, 4.6, 5.0, 5.3, 5.5, 5.7, 5.85, 6.05, 6.3)]
    for j, i in enumerate(pick):
        y = go(M[i], P.W24, x); G = turn(Z, -np.degrees(tipped(ts[i])) * (1 if what == "right" else -1)) if what != "stop" else np.eye(3); w = turn(Z, -np.degrees(LEAN)) if what == "stop" else np.eye(3); d = -1 if what == "left" else 1; c = (.55 * d, .55, 0) if what != "stop" else (.1, .85, 0); parts = [(y @ w.T, f, (.55, .38, .30)), (V @ G.T @ w.T, F_, (.10, .11, .13))]
        for e, (eye, tag) in enumerate((((2.6 * d, 1.5, 4.6), "a"), ((4.6 * d, 1.6, -1.5), "b"))): quick.shot(out + f"act{what}{tag}{j}.png", parts, eye, c, 27 if what != "stop" else 25, (400, 400) if what != "stop" else (420, 700), ss=1, sky=6)
    n = 5 if what != "stop" else 4
    from PIL import Image
    I = [Image.open(out + f"act{what}{t}{j}.png") for t in "ab" for j in range(len(pick))]; w, h = I[0].size; o = Image.new("RGB", (w * n * 2 if what != "stop" else w * n, h * (len(pick) // n) if what != "stop" else h * 2))
    for q, i in enumerate(I): a, j = divmod(q, len(pick)); o.paste(i, ((j % n) * w + (a * n * w if what != "stop" else 0), (j // n) * h if what != "stop" else a * h))
    o.save(out + f"act_{what}.png")

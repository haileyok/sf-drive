"""The crowd at rest (src/crowd/sim.ts: benches, café chairs, lawns): clips in walkers.py's skeleton terms for one body type, made from the first
moment of a standing clip of theirs, held (with a breath and the head looking slowly about), with hips, legs and arms set for the pose:

  sit        on a seat SEAT metres high, upright, hands on the thighs
  sit_back   on a seat, leaning back a little, legs crossed at the ankles, hands in the lap
  ground     on the ground, knees up, leaning back on the hands
  lie        on the back, hands folded on the belly, one knee up

The figure stands where the seat's front middle is (a seat: SEAT_BACK metres behind its place the hips; the ground: the hips over its place) and
faces away from the seat's back. Each clip is closed (it ends as it began, as standing clips do) and turns slowly (FPS_STAND).
Body axes as walkers.py: x to the person's right, y up, z where they look; a turn about x by a positive angle brings what is below backward."""
import math

import numpy as np

from walkers import BI, FPS_STAND, NAMES, PARENT, about, chain, qconj, qmul, slerp

#: frames of each clip (at FPS_STAND: a breath); degrees the head turns either way over it
FRAMES, HEAD_TURN = 60, 5.
SEAT = .45
#: how far behind the figure's place the hip joints are on a seat; how high over what they sit on the hip joints are on a seat, on the ground and lying
#: (a seated pelvis has the joints some 9 cm over the sitting bones; the rest is how the skin of the buttocks folds, measured on the staged bodies)
SEAT_BACK, OVER_SEAT, OVER_GROUND, LYING = .1, .135, .14, .125
#: degrees from upright the shins lean forward on a seat; degrees over level the thighs rise sitting on the ground; how high over it the fingers' middle
#: joints are, the hands flat on it
SHIN_SIT, GROUND_KNEES, HAND = 8., 38., .02
#: degrees the trunk leans back sitting on the ground (the hands go as far behind as the arms reach)
GROUND_LEAN = 34.
#: how high over the ground the head's joint is lying (the back of the skull some 11 cm under it)
LYING_HEAD = .108
#: how high over the ground the ankle of the leg lying out is (the heel under it)
LYING_HEEL = .112


def rx(d): return about([1, 0, 0], d)
def ry(d): return about([0, 1, 0], d)
def rz(d): return about([0, 0, 1], d)
def q(*qs):
    """turns one after the other, the first outermost (q(a, b): b, then a)"""
    out = np.array([0, 0, 0, 1.])
    for x in qs:
        out = qmul(out, x)
    return out


def _locals(G, base_local):
    """local turns (frames, bones, 4) from world turns G where set (bones -> (frames, 4) or (4,)), the base's locals elsewhere"""
    n = len(base_local); L = base_local.copy(); W = np.zeros_like(L)
    for b, p in enumerate(PARENT):
        if b in G:
            W[:, b] = np.broadcast_to(G[b], (n, 4))
            L[:, b] = W[:, b] if p < 0 else qmul(qconj(W[:, p]), W[:, b])
        else:
            W[:, b] = L[:, b] if p < 0 else qmul(W[:, p], L[:, b])
    L /= np.linalg.norm(L, axis=-1, keepdims=True)
    return L


def _calm(base_local, k):
    """the base's turns, k of the way from rest (its sway smaller)"""
    rest = np.zeros_like(base_local); rest[..., 3] = 1
    return slerp(rest, base_local, np.full(base_local.shape[:-1] + (1,), k))


def upright(L, deg):
    """the neck and head turned forward by deg between them (a trunk leaning back looks ahead, not up)"""
    L = L.copy()
    for b in ("neck", "head"):
        L[:, BI[b]] = qmul(np.broadcast_to(rx(deg / 2), L[:, BI[b]].shape), L[:, BI[b]])
    return L


def _fit(f, lo, hi, want, steps=36):
    """x in [lo, hi] where f(x) = want, f growing with x (the nearer end if it doesn't get there)"""
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < want else (lo, mid)
    return (lo + hi) / 2


def life_clips(J, base, seat=SEAT):
    """the clips (name -> dict(local, hips, seconds, metres, loop)) for a body with joints at rest J (shod, as its clips are laid) from its standing
    clip `base` (walkers.py Source.clip, lifted as the body is)"""
    n = FRAMES; out = {}
    t = np.arange(n) / n; breathe = np.sin(2 * np.pi * t)                       # once round the clip
    # the standing clip's first moment held, the chest rising with the breath and the head looking slowly about
    bl = np.repeat(base["local"][:1], n, axis=0)
    for b, deg in (("spine2", .8), ("chest", .6)):
        bl[:, BI[b]] = qmul(np.stack([rx(-deg * breathe[f]) for f in range(n)]), bl[:, BI[b]])
    bl[:, BI["head"]] = qmul(np.stack([ry(HEAD_TURN * math.sin(2 * np.pi * t[f] + 1.)) for f in range(n)]), bl[:, BI["head"]])
    ankle = float(min(J[BI["footL"], 1], J[BI["footR"], 1]))                    # the ankle's height standing (over the floor, shod)
    shinL = float(np.linalg.norm(J[BI["footL"]] - J[BI["shinL"]]))

    def at(G, calm, hips):
        """the joints' places in the clip's first moment"""
        L = _locals({k: (v[:1] if np.ndim(v) == 2 else v) for k, v in G.items()}, calm[:1])
        return chain(L, np.asarray(hips, float)[None], J)[1][0]

    def lift(G, calm, want, z=0.):
        """the hips' place that puts the hip joints `want` over the floor"""
        return np.array([0., want - at(G, calm, [0, 0, 0])[BI["thighL"], 1], z])

    def finish(name, L, hips):
        L = L.copy(); L[:, BI["spare"]] = slerp(L[:, BI["thighL"]], L[:, BI["thighR"]], np.full((n, 1), .5))          # the cloth between the legs: half of each
        L *= np.where(L[..., 3:] < 0, -1, 1)
        out[name] = dict(local=L, hips=hips, seconds=n / FPS_STAND, metres=0., loop=True)

    def unhand(G):
        for b in ("thumb", "fingers", "tips"):
            for s in "LR":
                G.pop(BI[b + s], None)

    # ---- on a seat: the thighs forward and a little apart, the knees as high as the shins leaning SHIN_SIT degrees ask, the feet flat
    for name, lean, cross in (("sit", -6., False), ("sit_back", -16., True)):
        calm = _calm(bl, .35); G = {BI["hips"]: np.stack([qmul(rx(lean), calm[f, 0]) for f in range(n)])}
        hip0 = lift(G, calm, seat + OVER_SEAT, -SEAT_BACK + (.05 if cross else 0.))   # leaning back the pelvis rolls forward on the seat
        for s, side in (("L", -1), ("R", 1)):
            sp = 9. * side
            if not cross:
                knee = ankle + shinL * math.cos(math.radians(SHIN_SIT))
                a = _fit(lambda a: -at({**G, BI["thigh" + s]: q(ry(sp), rx(a))}, calm, hip0)[BI["shin" + s], 1], -100., -62., -knee)
                G[BI["thigh" + s]] = q(ry(sp), rx(a))
                b = _fit(lambda b: at({**G, BI["shin" + s]: q(ry(sp * .3), rx(-b))}, calm, hip0)[BI["foot" + s], 1], 0., 70., ankle + .004)
                G[BI["shin" + s]] = q(ry(sp * .3), rx(-b))
                G[BI["foot" + s]] = q(ry(sp * .4)); G[BI["toe" + s]] = G[BI["foot" + s]]
            else:                                                                # legs out, the right heel on the floor, the left ankle over it
                G[BI["shin" + s]] = q(ry(-14 * side if s == "L" else -4.), rx(-36 if s == "R" else -40))
                if s == "R":
                    a = _fit(lambda a: -at({**G, BI["thighR"]: q(ry(sp), rx(a))}, calm, hip0)[BI["footR"], 1], -100., -55., -(ankle + .012))
                    G[BI["thighR"]] = q(ry(sp), rx(a)); G[BI["footR"]] = q(ry(8.), rx(-6.))
                else:
                    G[BI["thighL"]] = q(ry(-2.), rx(a)); G[BI["footL"]] = q(ry(-16.), rx(4.))
                G[BI["toe" + s]] = G[BI["foot" + s]]
        if cross:                                                                # the left ankle a little over and beside the right one
            R = at(G, calm, hip0)[BI["footR"]]
            for _ in range(3):
                yaw = _fit(lambda y: at({**G, BI["shinL"]: q(ry(y), rx(-40))}, calm, hip0)[BI["footL"], 0], -10., 60., R[0] - .01)
                G[BI["shinL"]] = q(ry(yaw), rx(-40))
                th = _fit(lambda a: -at({**G, BI["thighL"]: q(ry(-2.), rx(a))}, calm, hip0)[BI["footL"], 1], -100., -55., -(R[1] + .085))
                G[BI["thighL"]] = q(ry(-2.), rx(th))
        P0 = at(G, calm, hip0)
        # the hands on the thighs a little behind the knees, palms down (or in the lap, one over the other)
        for s, side in (("L", -1), ("R", 1)):
            hand = q(rz(90 * side), ry(-12 * side), rx(-84 if not cross else -70))
            if cross:
                G[BI["uarm" + s]] = q(rz(-6 * side), rx(-14)); G[BI["farm" + s]] = q(ry(-50 * side), rx(-74)); G[BI["hand" + s]] = q(rz(90 * side), ry(-60 * side), rx(-74))
                continue
            thigh_top = lambda: P0[BI["thigh" + s]] + .62 * (P0[BI["shin" + s]] - P0[BI["thigh" + s]])
            want = thigh_top()[1] + .085
            def wrist(u):
                g = {**G, BI["uarm" + s]: q(rz(-4 * side), rx(-u)), BI["farm" + s]: q(ry(-8 * side), rx(-u - 52)), BI["hand" + s]: hand}
                return at(g, calm, hip0)[BI["hand" + s], 1]
            u = _fit(wrist, -10., 60., want)
            G[BI["uarm" + s]] = q(rz(-4 * side), rx(-u)); G[BI["farm" + s]] = q(ry(-8 * side), rx(-u - 52)); G[BI["hand" + s]] = hand
        unhand(G)
        L = upright(_locals(G, calm), -lean * .8)
        hips = np.tile(hip0, (n, 1)); hips[:, 1] += .004 * breathe
        finish(name, L, hips)

    # ---- on the ground: knees up (thighs GROUND_KNEES degrees over level, the shins down to the feet flat in front), the trunk back, the hands on the
    # ground behind, the arms as far back as it takes them there
    calm = _calm(bl, .3); G = {BI["hips"]: np.stack([qmul(rx(-GROUND_LEAN), calm[f, 0]) for f in range(n)])}
    hip0 = lift(G, calm, OVER_GROUND)
    for s, side in (("L", -1), ("R", 1)):
        G[BI["thigh" + s]] = q(ry(14 * side), rx(-90 - GROUND_KNEES))
        b = _fit(lambda b: at({**G, BI["shin" + s]: q(ry(6 * side), rx(-b))}, calm, hip0)[BI["foot" + s], 1], 0., 89., ankle + .004)
        G[BI["shin" + s]] = q(ry(6 * side), rx(-b)); G[BI["foot" + s]] = q(ry(8 * side)); G[BI["toe" + s]] = G[BI["foot" + s]]

    def tips_y(back):
        for s, side in (("L", -1), ("R", 1)):
            G[BI["uarm" + s]] = q(rz(-12 * side), rx(back)); G[BI["farm" + s]] = q(rz(-10 * side), rx(back * .85)); G[BI["hand" + s]] = q(rz(-8 * side), rx(88))
        P = at(G, calm, hip0)
        return float(min(P[BI["tipsL"], 1], P[BI["tipsR"], 1]))
    tips_y(_fit(tips_y, 0., 80., HAND))                         # more back: the hands higher
    L = upright(_locals(G, calm), GROUND_LEAN * .75)
    hips = np.tile(hip0, (n, 1)); hips[:, 1] += .003 * breathe
    finish("ground", L, hips)

    # ---- lying on the back, the head where the figure looks away from (its place under the hips), hands on the belly, the left knee up and its foot flat
    calm = _calm(bl, .15); lying = rx(-90); G = {BI["hips"]: np.stack([qmul(lying, calm[f, 0]) for f in range(n)])}
    G[BI["head"]] = q(rx(-90 + 4)); hip0 = lift(G, calm, LYING)
    G[BI["neck"]] = q(rx(_fit(lambda a: at({**G, BI["neck"]: rx(a)}, calm, hip0)[BI["head"], 1], -130., -70., LYING_HEAD)))
    for s, side in (("L", -1), ("R", 1)):
        if s == "L":
            G[BI["thighL"]] = q(lying, ry(-6), rx(-50))
            b = _fit(lambda b: -at({**G, BI["shinL"]: q(lying, rx(b))}, calm, hip0)[BI["footL"], 1], 20., 100., -(ankle + .004))
            G[BI["shinL"]] = q(lying, rx(b)); G[BI["footL"]] = q(ry(-6)); G[BI["toeL"]] = G[BI["footL"]]
        else:
            G[BI["footR"]] = q(lying, ry(10), rx(30)); G[BI["toeR"]] = G[BI["footR"]]                     # the leg out, the heel on the ground
            leg = lambda a: {**G, BI["thighR"]: q(lying, ry(4), rz(4), rx(a)), BI["shinR"]: q(lying, rx(a + 4))}
            a = _fit(lambda a: -at(leg(a), calm, hip0)[BI["footR"], 1], -10., 20., -LYING_HEEL)
            G.update(leg(a))
        G[BI["uarm" + s]] = q(lying, rz(-8 * side), rx(-14)); G[BI["farm" + s]] = q(lying, ry(-72 * side), rx(-78)); G[BI["hand" + s]] = q(lying, ry(-80 * side), rx(-70))
    L = _locals(G, calm)
    hips = np.tile(hip0, (n, 1)); hips[:, 1] += .004 * breathe
    finish("lie", L, hips)
    return out

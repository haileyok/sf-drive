"""Riding a bicycle (the cyclists of the traffic): a clip in walkers.py's skeleton terms, made for one look of the crowd on the bicycle BIKE describes,
seated, the feet on the pedals and the hands round the grips. One loop is one turn of the cranks, to be played by the way ridden (BIKE["metres"] a turn):
in its first frame the right crank points straight up, and they turn forward (seen from the right, clockwise). The pelvis rocks a little with each
stroke, the shoulders a little against it; the head looks ahead.

The bicycle comes in sizes (BIKE's numbers times the size): each rider's clip is for the size that fits their legs (the knees KNEE_LOW degrees bent
where the legs reach furthest), the clip's `bike`, at the figure's own scale; on a bicycle of size b the figure is drawn at b / bike. Its frame: x to
the right, y up, z forward, the ground under the wheels, z = 0 midway between the axles; the figure stands at the bicycle's origin facing the way it does.
helmet() makes another head for a rider, with a helmet on.
Body axes as walkers.py: x to the person's right, y up, z where they look; a turn about x by a positive angle brings what is below backward."""
import math

import numpy as np

from walkers import BI, chain, qmul, qrot, quat, skin, slerp
from walkers_life import _calm, _fit, _locals, rx, ry, rz, upright

#: the hips (the skeleton's root standing, shod) of a rider whom size 1 fits about (the crowd's run 0.94 .. 1.03): where the fit starts
H0 = 1.0
#: the bicycle at size 1 (metres, its frame as above), between the props' cyclists (round7 cyclist.v0-v3 measured: wheels 0.33-0.345, axles 1.0-1.14
#: apart, the crank's axle 0.09-0.11 behind their middle and 0.27-0.31 up, cranks 0.17, pedals' middles 0.114 out, saddles 0.67-0.77 from the crank's
#: axle, grips 0.52-0.78 ahead of the saddle and 0.13 under to 0.10 over it): a town bike between theirs, with flat bars
BIKE = dict(
    wheel_r=.34, axles=[-.53, .53],             # wheel radius; the rear and front axles' z (at y = wheel_r)
    bb=[.28, -.09],                             # the cranks' axle: y, z
    crank=.17,                                  # from the axle to the pedal's spindle
    pedal_x=.125, pedal_top=.012,               # each pedal's middle out from the middle; its top over the spindle (the sole's on it)
    sit=[.894, -.34],                           # the saddle's top under the sitting bones (its broad back, 0.07 from the back edge): y, z; the nose 0.18 ahead
    grip=[.27, 1.02, .27],                      # each grip's middle (the bar inside the fist runs along x there): x (either side), y, z
    metres=5.2,                                 # a turn of the cranks
)
#: frames a turn; degrees the pelvis rolls with each stroke (its side going down dips), the chest against it and turning with it
FRAMES, ROLL, CHEST_ROLL, CHEST_TURN = 32, 2.2, 1.2, 1.5
#: of the trunk's lean: the pelvis's share, the spine's, the spine2's and the chest's; the neck and head take this much of it back to look ahead
LEAN_SHARE, LOOK_UP = (.45, .2, .15, .2), .8
#: the arms reach this share of their length to the wrists (the elbows a little bent); the bar in the hand (the crowd's hands are one piece, the
#: fingers half curled): inside the curl, this many times the way from the wrist to the knuckles along it, and this share of that toward the palm
REACH, GRIP_ALONG, GRIP_UNDER = .965, 1.08, .42
#: the hip joints over the saddle's top and ahead of the sitting point, when no body is given to sit it on; how far the seat's flesh sinks into it,
#: and the crotch's cloth further
OVER, AHEAD, SINK, CROTCH = .123, .045, .004, .015
#: degrees the knees are bent where the legs reach furthest (a bicycle that fits)
KNEE_LOW = 30.
#: degrees the foot points down (the forefoot's sole from level) as the crank turns: mean, and with cos and sin of its angle from straight up
TOES = (16., -3., -10.)
#: where the knees point: out (a share of forward)
KNEE_OUT = .04


def _frame(d, n):
    """columns d, n made square to d, and d x n"""
    d = d / np.linalg.norm(d); n = n - d * (n @ d); n /= np.linalg.norm(n)
    return np.stack([d, n, np.cross(d, n)], 1)


def _turn(d0, n0, d1, n1):
    """the turn (a quaternion) that takes direction d0 to d1, and n0 (square to it) to n1 as near as can be"""
    return quat(_frame(d1, n1) @ _frame(d0, n0).T)


def _two(H, A, l1, l2, pole):
    """the middle joint of a limb from H to A with bones l1, l2, bent toward `pole`; how far it reaches as a share of its length"""
    d = A - H; L = float(np.linalg.norm(d)); u = d / L; share = L / (l1 + l2)
    L = min(max(L, abs(l1 - l2) + 1e-4), (l1 + l2) * .9995)
    p = pole - u * (pole @ u); p /= np.linalg.norm(p)
    c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L); s = math.sqrt(max(0., 1 - c * c))
    return H + l1 * (c * u + s * p), share


def sole_point(J, m=None, s="R"):
    """the sole under the ball of the foot (the toe joint), at rest: from the body's corners if given"""
    toe = J[BI["toe" + s]].copy()
    if m is None:
        return toe - [0, .002, 0]
    v, W = m["v"], m["W"]
    on = (W[:, [BI["foot" + s], BI["toe" + s]]].sum(1) > .5) & (np.abs(v[:, 2] - toe[2]) < .03) & (np.abs(v[:, 0] - toe[0]) < .08)    # the sole has few corners
    return np.array([toe[0], float(v[on, 1].min()) if on.any() else toe[1] - .002, toe[2]])


def ride_clip(J, base, hip, m=None, log=None):
    """the riding clip (dict(local, hips, seconds, metres, loop, bike)) for a body with joints at rest J (shod, as its clips are laid), hips `hip` high,
    from its standing clip `base`; m: its body (dict v, W at rest) to sit it on the saddle and put its soles on the pedals"""
    n = FRAMES; B = BIKE; g = dict(k=hip / H0, over=OVER * hip / H0)        # the bicycle's size, the hip joints over its saddle
    th = 2 * np.pi * np.arange(n) / n                                                # the right crank from straight up, forward
    calm = _calm(np.repeat(base["local"][:1], n, axis=0), .25)
    lth, lsh = float(np.linalg.norm(J[BI["shinL"]] - J[BI["thighL"]])), float(np.linalg.norm(J[BI["footL"]] - J[BI["shinL"]]))
    lua, lfa = float(np.linalg.norm(J[BI["farmL"]] - J[BI["uarmL"]])), float(np.linalg.norm(J[BI["handL"]] - J[BI["farmL"]]))
    soles = {s: sole_point(J, m, s) for s in "LR"}

    def trunk(lean, f):
        """locals and the hips' world turn for a lean (degrees) at frame f, with the stroke's rocking"""
        r = math.sin(th[f]); C = calm[f:f + 1].copy()
        for b, sh in zip(("spine", "spine2", "chest"), LEAN_SHARE[1:]):
            extra = rx(lean * sh)
            if b == "chest":
                extra = qmul(qmul(extra, rz(CHEST_ROLL * r)), ry(-CHEST_TURN * r))
            C[0, BI[b]] = qmul(extra, C[0, BI[b]])
        hips = qmul(qmul(rx(lean * LEAN_SHARE[0]), rz(-ROLL * r)), C[0, 0])
        return C, {BI["hips"]: hips}

    def joints(C, G, root):
        L = _locals(G, C)
        return chain(L, np.asarray(root, float)[None], J)[1][0]

    def place(C, G):
        """the root that puts the hip joints' middle `over` the saddle's top and AHEAD of the sitting point"""
        P = joints(C, G, [0, 0, 0]); mid = (P[BI["thighL"]] + P[BI["thighR"]]) / 2; k = g["k"]
        return np.array([0., B["sit"][0] * k + g["over"], (B["sit"][1] + AHEAD) * k]) - mid

    def grip(side):
        return np.array([side * B["grip"][0], B["grip"][1], B["grip"][2]]) * g["k"]

    def arms(C, G, root, apply=True):
        """the arms to the grips (hands round them): how far the arms reach, as a share of their length, the worse side"""
        P = joints(C, G, root); worst = 0.
        for s, side in (("L", -1), ("R", 1)):
            S = P[BI["uarm" + s]]; Cg = grip(side); x = np.array([1., 0, 0])
            a = Cg - S; a -= x * (a @ x); a /= np.linalg.norm(a)
            a0 = J[BI["fingers" + s]] - J[BI["hand" + s]]; Lh = float(np.linalg.norm(a0))
            n0 = np.array([-side, 0., 0]); n0 -= a0 * (n0 @ a0) / Lh ** 2; n0 /= np.linalg.norm(n0)   # the palm, at rest facing in
            inside = GRIP_ALONG * a0 + GRIP_UNDER * Lh * n0                     # the bar, from the wrist, at rest
            for _ in range(4):
                nrm = -np.cross(a, x); nrm = nrm if nrm[1] < 0 else -nrm              # the palm faces down onto the bar, a little back
                h = _turn(a0, n0, a, nrm); Wt = Cg - qrot(h, inside)
                E, share = _two(S, Wt, lua, lfa, np.array([side * .6, -.25, -.75]))
                fa = Wt - E; a = fa - x * (fa @ x); a /= np.linalg.norm(a)
            worst = max(worst, share)
            if apply:
                pole = E - S - (Wt - S) * ((E - S) @ (Wt - S)) / ((Wt - S) @ (Wt - S))
                Nt = np.cross(Wt - S, pole); N0 = np.cross(J[BI["hand" + s]] - J[BI["uarm" + s]], [0, 0, -1.])
                G[BI["uarm" + s]] = _turn(J[BI["farm" + s]] - J[BI["uarm" + s]], N0, E - S, Nt)
                G[BI["farm" + s]] = _turn(J[BI["hand" + s]] - J[BI["farm" + s]], N0, Wt - E, Nt)
                G[BI["hand" + s]] = h
        return worst

    def legs(C, G, root, f):
        """the feet on the pedals at frame f: how far the legs reach (the worse), the knees' bend (degrees, each side)"""
        P = joints(C, G, root); worst = 0.; bend = []; k = g["k"]; crank = B["crank"] * k
        for s, side, t in (("L", -1, th[f] + np.pi), ("R", 1, th[f])):
            pitch = TOES[0] + TOES[1] * math.cos(t) + TOES[2] * math.sin(t)
            spindle = np.array([side * B["pedal_x"] * k, B["bb"][0] * k + crank * math.cos(t), B["bb"][1] * k + crank * math.sin(t)])
            Rf = rx(pitch); up = np.array([0, math.cos(math.radians(pitch)), -math.sin(math.radians(pitch))])
            off = soles[s] - J[BI["foot" + s]]
            A = spindle + B["pedal_top"] * k * up - qrot(Rf, off)                    # the ankle that puts the ball's sole on the pedal's top
            H = P[BI["thigh" + s]]
            K, share = _two(H, A, lth, lsh, np.array([side * KNEE_OUT, 0, 1.]))
            worst = max(worst, share)
            N0 = np.cross(J[BI["foot" + s]] - J[BI["thigh" + s]], [0, 0, 1.]); Nt = np.cross(A - H, K - H - (A - H) * ((K - H) @ (A - H)) / ((A - H) @ (A - H)))
            G[BI["thigh" + s]] = _turn(J[BI["shin" + s]] - J[BI["thigh" + s]], N0, K - H, Nt)
            G[BI["shin" + s]] = _turn(J[BI["foot" + s]] - J[BI["shin" + s]], N0, A - K, Nt)
            G[BI["foot" + s]] = Rf; G[BI["toe" + s]] = Rf
            u, w = K - H, A - K; bend.append(math.degrees(math.acos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1))))
        G[BI["spare"]] = slerp(G[BI["thighL"]][None], G[BI["thighR"]][None], np.full((1, 1), .5))[0]
        return worst, bend

    def bent(lean):
        """the knees' least bend over a turn"""
        least = 180.
        for f in range(0, n, 2):
            C, G = trunk(lean, f); least = min(least, *legs(C, G, place(C, G), f)[1])
        return least

    def seat(lean):
        """how far over the saddle's top the crotch (the pelvis's own skin within 3.5 cm of the middle) and the seat (all within 7 cm, over the saddle's
        broad back) are at their lowest, over two frames"""
        k = g["k"]; sy, sz = B["sit"][0] * k, B["sit"][1] * k; low = [1., 1.]
        for f in (0, n // 4):
            C, G = trunk(lean, f); root = place(C, G); legs(C, G, root, f); arms(C, G, root)
            Gw, Pj = chain(_locals(G, C), root[None], J); V = skin(m["v"], m["W"], Gw, Pj, J)[0]
            nose = mid & (np.abs(V[:, 0]) < .035 * k) & (V[:, 2] > sz - .06 * k) & (V[:, 2] < sz + .2 * k)
            back = (np.abs(V[:, 0]) < .07 * k) & (V[:, 2] > sz - .06 * k) & (V[:, 2] < sz + .04 * k) & (V[:, 1] > sy - .1 * k)
            if nose.any(): low[0] = min(low[0], float(V[nose, 1].min()) - sy)
            if back.any(): low[1] = min(low[1], float(V[back, 1].min()) - sy)
        return low

    def reach(lean):
        C, G = trunk(lean, 0); return -arms(C, G, place(C, G), apply=False)

    # the bicycle as big as puts the knees KNEE_LOW degrees bent where the legs reach furthest, the seat on its saddle (the crotch may sink CROTCH
    # further, its cloth is soft), then the lean that lets the arms reach REACH of their length at the first frame (the rocking is small)
    mid = m["W"][:, [BI["hips"], BI["spare"]]].sum(1) >= .5 if m is not None else None
    lean = 25.; low = [0., 0.]
    for _ in range(3):
        g["k"] = _fit(lambda k: -bent(lean) if g.update(k=k) is None else 0., .75, 1.3, -KNEE_LOW, steps=24)
        if m is not None:
            low = seat(lean); g["over"] -= min(low[1], low[0] + CROTCH) + SINK * g["k"]
        lean = _fit(reach, 0., 75., -REACH)
    if m is not None:
        low = seat(lean)
    k = g["k"]
    local = np.zeros_like(calm); hips = np.zeros((n, 3)); stats = dict(leg=0., arm=0., bend=[180., 0.])
    for f in range(n):
        C, G = trunk(lean, f); root = place(C, G)
        ls, bend = legs(C, G, root, f); ar = arms(C, G, root)
        L = _locals(G, C)
        local[f] = upright(L, -lean * LOOK_UP)[0]; hips[f] = root
        stats["leg"] = max(stats["leg"], ls); stats["arm"] = max(stats["arm"], ar); stats["bend"] = [min(stats["bend"][0], *bend), max(stats["bend"][1], *bend)]
    local[:, BI["spare"]] = slerp(local[:, BI["thighL"]], local[:, BI["thighR"]], np.full((n, 1), .5))
    local *= np.where(local[..., 3:] < 0, -1, 1)
    if log:
        log(f"the bicycle at {k:.3f} (hips {hip:.3f}), lean {lean:.1f} deg, hip joints {g['over']:.3f} over the saddle (the crotch {low[0] * 1e3:+.0f} mm "
            f"over its top, the seat {low[1] * 1e3:+.0f} mm), legs reach {stats['leg']:.3f} of their length at most, the knees bent "
            f"{stats['bend'][0]:.0f}..{stats['bend'][1]:.0f} deg, the arms reach {stats['arm']:.3f}")
    return dict(local=local, hips=hips, seconds=B["metres"] / 5., metres=B["metres"] * k, loop=True, bike=k, lean=lean)


def bike():
    """BIKE for moves_walkers.json (a person's `bike` is the size of bicycle their ride clip is for, the figure's own scale aside), with how its
    clip goes: frames a turn, and the foot's (and pedal's) tilt over a turn"""
    return dict(BIKE, frames=FRAMES, toes=list(TOES))


#: a helmet (helmet()): its inside over the skull this many times the size HELMET_SKULL gives for a head (metres: half its width, height over the middle,
#: half its length, by the eyes' height over the head's joint), as far as the hair asks and at most HELMET_MOST times; the shell's thickness; the rim's
#: height over the eyes in front and under them behind; the vents: degrees round from the front (to the right) of each, and from where to where down to
#: the rim, in front and behind
HELMET_SKULL, HELMET_MOST, HELMET_THICK = (.083, .105, .112), 1.12, .024
HELMET_RIM = (.042, -.035)
HELMET_VENTS = (((-42., -15., 15., 42.), (.2, .62)), ((-160., -134., 134., 160.), (.25, .72)))
#: their colours (sRGB): white, black, red, grey, blue, a bright yellow-green; the vents' and the rim's foam
HELMET_COLOURS = ((236, 236, 232), (28, 28, 30), (196, 38, 36), (118, 122, 126), (40, 88, 160), (196, 214, 48))
HELMET_FOAM = (24, 24, 26)


def helmet(q, colour):
    """the head of a staged person (walkers.py body()) with a cycling helmet on: its own head mesh, the hair under the helmet pressed into it, and the shell
    (outside, inside and rim) with dark vents along its top; a mesh `<name> helmet` to put on in place of `<name> head`"""
    h = q["meshes"][1]; v = h["v"].astype(float).copy(); f = h["f"]; kinds = [m_.get("kind") for m_ in h["materials"]]
    eyes = np.unique(f[np.isin(h["mats"], [i for i, k in enumerate(kinds) if k == "eyes"])])
    E = v[eyes].mean(0) if len(eyes) else q["J"][BI["head"]] + [0, .075, .1]          # the eyes' middle
    up = E[1] - q["J"][BI["head"], 1]; s = up / .075                                  # the head's size by the eyes' height over its joint
    R0 = np.array(HELMET_SKULL) * s; c = np.array([0., E[1] + .03 * s, E[2] - .088 * s])
    # the rim: a plane through the front (over the brows) and the back (under the eyes' height), level across
    zf, zb = c[2] + R0[2], c[2] - R0[2]; yf, yb = E[1] + HELMET_RIM[0] * s, E[1] + HELMET_RIM[1] * s
    over = lambda p: (p[..., 1] - (yb + (yf - yb) * (p[..., 2] - zb) / (zf - zb)))       # > 0 above the rim
    hair = np.unique(f[np.isin(h["mats"], [i for i, k in enumerate(kinds) if k in ("hair", "skin")])])     # the scalp too
    rr = lambda p: np.linalg.norm((p - c) / R0, axis=-1)
    top = hair[over(v[hair]) > 0]
    grow = float(np.clip(rr(v[top]).max() * 1.01 if len(top) else 1., 1., HELMET_MOST)); Ri = R0 * grow; Ro = Ri + HELMET_THICK
    # the hair over the rim into the helmet (and that within 4 cm under it partly, so that it neither steps nor stands out)
    if len(hair):
        p = v[hair]; r = np.linalg.norm((p - c) / Ri, axis=-1); a = np.clip(over(p) / (.04 * s) + 1, 0, 1)
        k = np.where(r > .985, .985 / r, 1.); v[hair] = c + (p - c) * (1 - a + a * k)[:, None]
    # the shell: around (phi from the front, toward the right) and down (theta from the top) to the rim
    NP, NT = 56, 14; d = lambda ph, th: np.stack([np.sin(th) * np.sin(ph), np.cos(th), np.sin(th) * np.cos(ph)], -1)
    ph = 2 * np.pi * np.arange(NP) / NP; trim = np.zeros(NP)
    for i, a_ in enumerate(ph):
        lo, hi = .1, 2.6
        for _ in range(30):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if over(c + Ro * d(a_, mid)) > 0 else (lo, mid)
        trim[i] = (lo + hi) / 2
    th = trim[None, :] * (np.arange(1, NT + 1) / NT)[:, None]
    D = d(ph[None, :], th)                                                         # (NT, NP, 3)
    out_v = np.concatenate([[c + Ro * [0, 1, 0]], (c + Ro * D).reshape(-1, 3)])
    in_v = np.concatenate([[c + Ri * [0, 1, 0]], (c + Ri * D).reshape(-1, 3)])
    idx = lambda t, p: 1 + t * NP + p % NP
    fo = [[0, idx(0, p + 1), idx(0, p)] for p in range(NP)] + [[idx(t, p), idx(t, p + 1), idx(t + 1, p + 1)] for t in range(NT - 1) for p in range(NP)] + \
         [[idx(t, p), idx(t + 1, p + 1), idx(t + 1, p)] for t in range(NT - 1) for p in range(NP)]
    fo = np.array(fo)
    # outward winding? (the first triangle's normal against the way out)
    t0 = out_v[fo[NP + 3]]; nrm = np.cross(t0[1] - t0[0], t0[2] - t0[0])
    if nrm @ (t0.mean(0) - c) < 0: fo = fo[:, ::-1]
    fi = fo[:, ::-1]
    rim = np.concatenate([out_v[[idx(NT - 1, p) for p in range(NP)]], in_v[[idx(NT - 1, p) for p in range(NP)]]])
    fr = np.array([[p, (p + 1) % NP, NP + (p + 1) % NP] for p in range(NP)] + [[p, NP + (p + 1) % NP, NP + p] for p in range(NP)])
    t0 = rim[fr[0]]; nrm = np.cross(t0[1] - t0[0], t0[2] - t0[0]); low = np.array([0, -1., 0])
    if nrm @ low < 0: fr = fr[:, ::-1]
    # vents: the outside's quads in a column round from the front and a stretch down to the rim
    col = np.r_[np.zeros(NP, int), np.tile(np.arange(NP), NT - 1), np.tile(np.arange(NP), NT - 1)]
    row = np.r_[np.zeros(NP), np.repeat(np.arange(NT - 1), NP), np.repeat(np.arange(NT - 1), NP)] / NT
    deg = (np.degrees(ph[col]) + 180) % 360 - 180 + 180 / NP                             # the quad's middle round from the front
    vent = np.zeros(len(fo), bool)
    for at_, (lo_, hi_) in HELMET_VENTS:
        for a_ in at_:
            vent |= (np.abs((deg - a_ + 180) % 360 - 180) < 180 / NP + 1e-6) & (row >= lo_) & (row < hi_)
    V = np.concatenate([out_v, in_v, rim]); n_o, n_i = len(out_v), len(in_v)
    F = np.concatenate([fo, fi + n_o, fr + n_o + n_i])
    shell = len(h["materials"]); foam = shell + 1
    mats = np.concatenate([np.where(vent, foam, shell), np.full(len(fi), foam), np.full(len(fr), foam)])
    N = np.zeros_like(V); tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for j in range(3): np.add.at(N, F[:, j], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    lin = lambda c_: [round(((x / 255 + .055) / 1.055) ** 2.4 if x / 255 > .04045 else x / 255 / 12.92, 4) for x in c_]
    name = h["name"].rsplit(" ", 1)[0]
    m = dict(name=f"{name} helmet", v=np.vstack([v, V]).astype(np.float32), n=np.vstack([h["n"], N]).astype(np.float32), u=np.vstack([h["u"], np.zeros((len(V), 2))]).astype(np.float32),
             f=np.vstack([f, F + len(v)]), mats=np.concatenate([h["mats"], mats]),
             materials=h["materials"] + [dict(name=f"walker {name} helmet", kind="metal", family="pbr", base=lin(colour), rough=.3, metal=0),
                                         dict(name=f"walker {name} helmet foam", kind="metal", family="pbr", base=lin(HELMET_FOAM), rough=.85, metal=0)])
    return m, dict(size=round(float(grow), 3), tris=int(len(F)), pressed=int(len(top)))

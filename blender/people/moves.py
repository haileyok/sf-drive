"""How the crowd moves: moves.py <out folder> -> moves.<hash>.bin and moves.json (the `clips` of docs/PEOPLE.md). Walking and standing come from motion capture (CMU, 100STYLE; docs/CREDITS.md),
the mean of the steadiest cycles of a clip, laid on each of our body types: the soles stay on the ground, the legs are worked out from hips and feet, and a cycle covers the same way in every moment."""
import csv, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../player"))
from bvh import Bvh, qmul, qinv, rot, axis
from mh import BONES, BI, PARENT, Person, base, turn, between, norm
from looks import TYPES

RAW = os.path.expanduser("~/scratch-ref/sf-drive/raw/player/")
CMU = dict(hips="Hips", spine="LowerBack", chest="Spine1", neck="Neck1", head="Head", clavL="LeftShoulder", uarmL="LeftArm", farmL="LeftForeArm", handL="LeftHand", thighL="LeftUpLeg", shinL="LeftLeg", footL="LeftFoot", toeL="LeftToeBase", clavR="RightShoulder", uarmR="RightArm", farmR="RightForeArm", handR="RightHand", thighR="RightUpLeg", shinR="RightLeg", footR="RightFoot", toeR="RightToeBase")
STY = dict(hips="Hips", spine="Chest", chest="Chest4", neck="Neck", head="Head", clavL="LeftCollar", uarmL="LeftShoulder", farmL="LeftElbow", handL="LeftWrist", thighL="LeftHip", shinL="LeftKnee", footL="LeftAnkle", toeL="LeftToe", clavR="RightCollar", uarmR="RightShoulder", farmR="RightElbow", handR="RightWrist", thighR="RightHip", shinR="RightKnee", footR="RightAnkle", toeR="RightToe")
X, Y, Z = np.eye(3)
UP = ["hips", "spine", "chest", "neck", "head", "clavL", "uarmL", "farmL", "handL", "clavR", "uarmR", "farmR", "handR"]


def mats(q):
    x, y, z, w = np.moveaxis(q, -1, 0); return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1), np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def smooth(a, k):
    k = max(1, int(k)); p = np.concatenate([np.repeat(a[:1], k, 0), a, np.repeat(a[-1:], k, 0)]); w = np.hanning(k + 2)[1:-1]; w /= w.sum(); return np.stack([np.convolve(c, w, "same") for c in p.reshape(len(p), -1).T], -1).reshape(p.shape)[k:-k]


class Clip:
    """a recording in our names: g (frames, bones, 4) turns against a T with the arms out, p places in metres, T places in the T"""
    def __init__(s, name):
        if "/" in name:
            f, a, b = name, 0, None; path = RAW + f + ".bvh"
        else:
            path = RAW + ("100style/" if os.path.exists(RAW + f"100style/{name}.bvh") else "100style_b/") + name + ".bvh"; cut = {r[0]: r for r in csv.reader(open(RAW + "100style/Frame_Cuts.csv"))}; h = cut["STYLE_NAME"]; st, mv = name.split("_"); a, b = int(cut[st][h.index(mv + "_START")]), int(cut[st][h.index(mv + "_STOP")])
        B = Bvh(path); M = CMU if "/" in name else STY; g, p = B.world(); J = [B.names.index(M[k]) for k in M]; s.i = {k: i for i, k in enumerate(M)}; s.dt = B.dt
        if "/" in name: T, tp = g[0], p[0]; g, p = g[1:], p[1:]; g = qmul(g, np.broadcast_to(qinv(T), g.shape)); s.T = tp[J]
        else: B.q[:1] = [0, 0, 0, 1.]; g0, p0 = B.world(); s.T = p0[0][J]; g, p = g[a:b], p[a:b]
        s.g, s.p = g[:, J], p[:, J]; s.leg = np.linalg.norm(s.T[s.i["shinL"]] - s.T[s.i["thighL"]]) + np.linalg.norm(s.T[s.i["footL"]] - s.T[s.i["shinL"]])
        if s.T[s.i["footL"]][1] > 0 or True: s.T = s.T - s.T[s.i["hips"]]
    def __getitem__(s, k): return s.p[:, s.i[k]]
    def turns(s, k): return s.g[:, s.i[k]]


def peaks(f, dt, least):
    k = max(1, int(.5 * least / dt)); return np.array([i for i in range(k, len(f) - k) if f[i] == f[i - k:i + k + 1].max() and f[i] > f.mean() + .3 * f.std()], int)


def cycles(c, least=.55, many=8, straight=9, half=False):
    """the steadiest steps: for each a dict of turns (32 moments) and places against the smoothed way"""
    dt = c.dt; hip = c["hips"]; ref = hip.copy(); v = None; yaw = None
    fw = rot(c.turns("hips"), np.broadcast_to(Z, hip.shape)); yaw = np.unwrap(np.arctan2(fw[:, 0], fw[:, 2])); yaw = smooth(yaw, .8 / dt); per = 1.05
    for _ in range(3):
        fz = lambda q: q[:, 0] * np.sin(yaw) + q[:, 2] * np.cos(yaw); hs = {k: peaks(smooth(fz(c["foot" + k] - hip), max(1, .05 / dt)), dt, least) for k in "LR"}; d = np.diff(hs["L"]); per = np.median(d) if len(d) else 2 * abs(hs["L"][0] - hs["R"][0]); ref = smooth(hip, per * 1.0); ref = smooth(ref, per * .5); v = np.gradient(ref, axis=0) / dt; y2 = np.unwrap(np.arctan2(v[:, 0], v[:, 2])); ok = np.hypot(v[:, 0], v[:, 2]) > .25; y2 = np.interp(np.arange(len(y2)), np.flatnonzero(ok), y2[ok]) if ok.any() else yaw; yaw = smooth(y2, per * .5)
    speed = np.hypot(v[:, 0], v[:, 2]); L = []
    for a, b in zip(hs["L"][:-1], hs["L"][1:]):
        m = hs["R"][(hs["R"] > a) & (hs["R"] < b)]
        if len(m) != 1 or not .8 * per < b - a < 1.2 * per or a < per * .3 or b > len(yaw) - per * .3: continue
        L.append((a, m[0], b, abs(np.degrees(yaw[b] - yaw[a])), speed[a:b].mean()))
    if not L: raise SystemExit("no cycles")
    sp = np.median([l[4] for l in L]); good = [l for l in L if l[3] < straight and abs(l[4] / sp - 1) < .15] or L; out = []; n = 32
    for a, m, b, _, u in good:
        t = np.r_[np.linspace(a, m, n // 2, endpoint=False), np.linspace(m, b, n // 2 + 1)]; i = np.floor(t).astype(int); f = (t - i)[:, None]; j = np.minimum(i + 1, len(yaw) - 1); at = lambda q: q[i] * (1 - f) + q[j] * f; back = axis(Y, -at(yaw[:, None])[:, 0])
        def atq(q): A, B = q[i], q[j]; B = B * np.sign((A * B).sum(-1, keepdims=True)); r = A * (1 - f) + B * f; return qmul(back, r / np.linalg.norm(r, axis=-1, keepdims=True))
        o = {k: atq(c.turns(k)) for k in c.i}; o.update({"@" + k: rot(back, (at(c[k]) - at(ref)) * [1, 0, 1]) + at(c[k]) * [0, 1, 0] for k in ("hips", "thighL", "thighR", "footL", "footR", "toeL", "toeR", "handL", "handR")}); o["secs"], o["speed"], o["first"] = (b - a) * dt, u, (m - a) * dt; out.append(o)
    if half: out += [mirrored(o) for o in out]
    # the ones most like the mean
    def mean(l):
        r = {}
        for k in l[0]:
            if k in ("secs", "speed", "first"): r[k] = float(np.mean([o[k] for o in l])); continue
            q = np.stack([o[k] for o in l]); q = q * np.sign((q * q[:1]).sum(-1, keepdims=True)) if k[0] != "@" else q; q = q.mean(0); r[k] = q if k[0] == "@" else q / np.linalg.norm(q, axis=-1, keepdims=True)
        return r
    for _ in range(3):
        M = mean(out); far = [sum(np.abs(np.sign((o[k] * M[k]).sum(-1, keepdims=True)) * o[k] - M[k]).mean() for k in c.i) + np.abs(o["@footL"] - M["@footL"]).mean() * 3 for o in out]; out = [out[i] for i in np.argsort(far)[:max(many, len(out) * 2 // 3) if _ < 2 else many]]
    M = mean(out)
    for k in list(M):                                                             # closed: what is missing at the end is spread over the cycle
        if k in ("secs", "speed", "first"): continue
        q = M[k]; w = np.linspace(-.5, .5, n + 1)[:, None]; d = q[0] * (np.sign((q[0] * q[-1]).sum()) if k[0] != "@" else 1) - q[-1]; q = q + d * (w + .0); q = q if k[0] == "@" else q / np.linalg.norm(q, axis=-1, keepdims=True); M[k] = q[:n]
    M["leg"], M["T"], M["i"] = c.leg, c.T, c.i; M["n"] = len(out); return M


def mirrored(o):
    """left and right change places, and the second half of the cycle comes first"""
    q = {}; sw = lambda k: k[:-1] + {"L": "R", "R": "L"}[k[-1]] if k[-1] in "LR" else k
    for k, a in o.items():
        if k in ("secs", "speed"): q[k] = a; continue
        if k == "first": q[k] = o["secs"] - a; continue
        a = a[:32]; a = np.roll(a, -16, 0); a = np.vstack([a, a[:1]]); q[sw(k)] = a * ([-1, 1, 1] if k[0] == "@" else [1, -1, -1, 1])
    return q


def standing(c, secs, seed=0, start=None, rate=8):
    """a quiet piece of a clip of somebody who stands, closed by a slow change over its last two seconds"""
    dt = c.dt; n = int(secs / dt); x = int(2. / dt); f = np.stack([c["footL"], c["footR"]], 1); best = None
    for a in range(x, len(f) - n, max(1, int(.25 / dt))):
        q = f[a - x:a + n]; k = np.ptp(q, axis=0).max() + 2 * np.abs(q[-1] - q[x]).max()
        if best is None or k < best[0]: best = (k, a)
    a = best[1] if start is None else int(start / dt); fw = rot(c.turns("hips"), np.broadcast_to(Z, f.shape[:1] + (3,)))[a:a + n].mean(0); toe = (c["toeL"] + c["toeR"] - c["footL"] - c["footR"])[a:a + n].mean(0); fw = norm(fw * [1, 0, 1]) + norm(toe * [1, 0, 1]); yaw = np.arctan2(fw[0], fw[2]); back = axis(Y, np.full(1, -yaw)); mid = f[a:a + n].mean((0, 1)) * [1, 0, 1]; N = int(secs * rate); t = a + np.arange(N) / rate / dt; w = np.clip((np.arange(N) / rate - (secs - 2.)) / 2., 0, 1); w = (w * w * (3 - 2 * w))[:, None]; o = {}
    ix = np.round(t).astype(int); iy = np.maximum(ix - n, 0)
    for k in c.i: q = smooth(c.turns(k), .12 / dt); q /= np.linalg.norm(q, axis=-1, keepdims=True); A, B = q[ix], q[iy]; B = B * np.sign((A * B).sum(-1, keepdims=True)); r = A * (1 - w) + B * w; o[k] = qmul(np.broadcast_to(back, r.shape), r / np.linalg.norm(r, axis=-1, keepdims=True))
    for k in ("hips", "thighL", "thighR", "footL", "footR", "toeL", "toeR", "handL", "handR"): q = smooth(c[k], .12 / dt); o["@" + k] = rot(np.broadcast_to(back, (N, 4)), (q[ix] * (1 - w) + q[iy] * w) - mid)
    o["secs"], o["speed"], o["leg"], o["T"], o["i"] = secs, 0., c.leg, c.T, c.i; o["n"] = 1; print("   quiet from %.1f s, feet move %.3f m" % (a * dt, best[0])); return o


# ------------------------------------------------------------------ onto our bodies

def frame(d, f):
    """a turn whose second column runs along d and whose third one looks to f"""
    d = norm(d); f = norm(f - d * (d * f).sum(-1, keepdims=True)); return np.stack([np.cross(d, f), d, f], -1)


def two(a, b, la, lb, pole):
    """the joint between: from a to b with the lengths la, lb, bent towards the pole"""
    d = b - a; r = np.linalg.norm(d, axis=-1, keepdims=True); r1 = np.minimum(r, (la + lb) * .9985); u = d / r; k = (la * la - lb * lb + r1 * r1) / (2 * r1); h = np.sqrt(np.maximum(la * la - k * k, 0)); p = norm(pole - u * (u * pole).sum(-1, keepdims=True)); return a + u * k + p * h, a + u * r1


def lay(B, M, walk, wide=0., stride=None, arms=None, lean=0., nod=None, chin=None, feet=None, shift=None, apart=.045, run=False, bent=0.):
    """M on a body: (moments, 24, 3, 4). wide: degrees the arms keep away from the hips; arms: f(pose so far) -> hands; shift: (moments, x) of the hips; nod: (moments, 3) degrees the head goes down, to its left and over; apart: metres between the soles and the middle; run: both feet leave the ground; bent: how much more the knees stay bent (radians)"""
    J = B.J; n = len(M["@hips"]); s = (np.linalg.norm(J["shinL"] - J["thighL"]) + np.linalg.norm(J["footL"] - J["shinL"])) / M["leg"]; T = M["T"]; I = M["i"]; R = {}
    for k in UP: R[k] = mats(M[k])
    for S, d in (("L", -1), ("R", 1)):
        for a, b in (("uarm", "farm"), ("farm", "hand")): A = between(J[b + S] - J[a + S], T[I[b + S]] - T[I[a + S]]); R[a + S] = turn(Z, d * wide) @ (R[a + S] @ A)
        R["hand" + S] = R["farm" + S] @ np.stack([np.eye(3)] * n); R["clav" + S] = mats(slerp1(M["hips"], M["clav" + S], .75))
    if lean: 
        for k in ("spine", "chest", "neck", "head", "clavL", "clavR"): R[k] = turn(X, lean * (.5 if k == "spine" else 1)) @ R[k]
    f = R["head"][:, :, 2]; pitch = np.degrees(np.arcsin(-f[:, 1])); R["head"] = np.stack([turn(np.cross(Y, q), (-pitch.mean() + (4 if chin is None else chin))) @ r for q, r in zip(f, R["head"])]); R["neck"] = mats(slerp1(quat(R["chest"]), quat(R["head"]), .45))
    if nod is not None: h = np.stack([turn(Y, -b) @ turn(X, a) @ turn(Z, c) for a, b, c in nod]); R["head"] = h @ R["head"]; R["neck"] = mats(slerp1(quat(R["chest"]), quat(R["head"]), .45))
    # the hips: height over the ankles as in the recording, in our size
    hipc = (M["@thighL"] + M["@thighR"]) / 2; P = np.zeros((n, 3)); foot = {}; low = []
    for S in "LR":
        F = M["foot" + S]; fv = rot(F, np.broadcast_to(Z, (n, 3))); rv = rot(F, np.broadcast_to(X, (n, 3))); pit = -np.arcsin(fv[:, 1]); yw = np.unwrap(np.arctan2(fv[:, 0], fv[:, 2])); rl = np.arcsin(np.clip(rv[:, 1], -1, 1)); a = M["@foot" + S].copy(); ph = (np.arange(n) / n + (0 if S == "L" else .5)) % 1; flat = (ph > .08) & (ph < .22) if run else (ph > .14) & (ph < .32) if walk else np.ones(n, bool)
        th = rot(M["thigh" + S], np.broadcast_to(Z, (n, 3))); foot[S] = [a, pit - np.median(pit[flat]), yw, np.clip(rl - np.median(rl[flat]), -.2, .2), np.arctan2(th[:, 0], th[:, 2]), ph, flat]; low.append(np.median(a[flat][:, 1]))
    ah = (J["footL"][1] + J["footR"][1]) / 2; hy = (hipc[:, 1] - np.mean(low)) * s + ah; th0 = (J["thighL"] + J["thighR"]) / 2 - J["hips"]; P[:, 0] = hipc[:, 0] * s; P[:, 2] = hipc[:, 2] * s; P[:, 1] = hy; P -= np.einsum("nij,j->ni", R["hips"], th0)
    if walk: P[:, 0] -= P[:, 0].mean()
    if shift is not None: P[:, 0] += shift
    own = M["speed"] * M["secs"] * s; far = 1. if stride is None or not walk else stride / own; stride = own * far; T2 = {}; off = {}
    for S, d in (("L", -1), ("R", 1)):
        a, pit, yw, rl, kn, ph, flat = foot[S]; ank = J["foot" + S]; toe = J["toe" + S] - ank; yaw0 = np.arctan2(toe[0], toe[2]); long = np.hypot(toe[0], toe[2]); ball = np.array([0, -ank[1], long]); heel = np.array([0, -ank[1], -.050]); a = a * s * [1, 1, far] * [1, 1, far]
        if not walk: pit = pit * 0; rl = rl * 0
        Rx = np.stack([turn(X, np.degrees(t)) for t in pit]); Ry_ = np.stack([turn(Y, np.degrees(t)) for t in yw]); piv = np.where(pit[:, None] > 0, ball, heel); swing = np.einsum("nij,nj->ni", Ry_, np.einsum("nij,nj->ni", Rx, piv) - piv); spot = a + swing; h = spot[:, 1] - np.median(spot[flat][:, 1])
        if walk:
            vz = np.gradient(np.r_[spot[-1, 2] + stride * 0, spot[:, 2], spot[0, 2]])[1:-1] * n; rel = spot[:, 2] + stride * ph; c0 = np.median(rel[flat]); on = (h < .035) & (np.abs(rel - c0) < .06) & (ph < .75); end = float(np.clip(ph[on].max() if on.any() else .6, *((.28, .42) if run else (.5, .68)))); off[S] = end
            line = c0 - stride * ph; w = np.clip((end - ph) / .02 + 1, 0, 1) * (ph <= end + .02); err0 = c0 - stride * end - np.interp(end, np.sort(ph), spot[np.argsort(ph), 2]); q = np.argsort(ph); err1 = c0 - (spot[q[0], 2]); g = np.clip((ph - end) / (1 - end), 0, 1); g = g * g * (3 - 2 * g); swingz = spot[:, 2] + err0 * (1 - g) + err1 * g; spot[:, 2] = np.where(ph <= end, line, swingz); mx = np.median(spot[flat][:, 0]); mx = d * max(d * mx, apart); gx = np.sin(np.pi * np.clip((ph - end) / (1 - end), 0, 1)); spot[:, 0] = np.where(ph <= end, mx, mx + (spot[:, 0] - np.median(spot[flat][:, 0])) * gx); yw = np.full(n, np.clip(np.median(yw[flat]) * d, np.radians(2), np.radians(16)) * d) * 1. + np.where(ph > end, (yw - np.median(yw[flat])) * gx, 0)
            h = np.where(ph <= end, 0, np.maximum(h, 0) * np.minimum(1, np.minimum((ph - end) / .06, (1 - ph) / .05))); rl = np.where(ph <= end, 0, rl * gx); bend = np.clip(pit, 0, .9) * np.clip((end + .12 - ph) / .12, 0, 1) * (ph < .9)
        else: m = np.median(a, 0); spot[:] = m; h = np.zeros(n); yw = np.full(n, np.median(yw)); bend = np.zeros(n)
        if feet is not None and S in feet: spot[:, 0], spot[:, 2] = feet[S][0], feet[S][1]; yw = np.full(n, np.radians(feet[S][2]) * d)
        Ry_ = np.stack([turn(Y, np.degrees(t - yaw0)) @ np.eye(3) for t in yw]); Yq = np.stack([turn(Y, np.degrees(t)) for t in yw]); F = np.einsum("nij,njk,nkl->nil", Yq, Rx, np.stack([turn(Z, np.degrees(t)) for t in rl])); swing = np.einsum("nij,nj->ni", Yq, np.einsum("nij,nj->ni", Rx, piv) - piv); ankle = spot - swing; ankle[:, 1] = ank[1] + h - swing[:, 1]; un = turn(Y, np.degrees(-yaw0)); R["foot" + S] = F @ un; R["toe" + S] = np.einsum("nij,njk,nkl->nil", Yq, np.stack([turn(X, np.degrees(t)) for t in pit - bend]), np.stack([turn(Z, np.degrees(t)) for t in rl])) @ un
        if walk:                                                                  # neither heel nor ball nor the tip of the toes goes into the ground, and in the swing they pass 13 mm over it
            u = norm(toe * [1, 0, 1]); knuckle = ankle + np.einsum("nij,j->ni", R["foot" + S], toe); pts = [ankle + np.einsum("nij,j->ni", R["foot" + S], np.array([0, -ank[1], 0]) + u * z) for z in (-.055, long)] + [knuckle + np.einsum("nij,j->ni", R["toe" + S], np.array([0, .006 - J["toe" + S][1], 0]) + u * z) for z in (.0, .085)]
            over = .013 * np.clip((ph - end - .06) / .1, 0, 1) * np.clip((.96 - ph) / .1, 0, 1) * (not run); up = np.maximum(over - np.min([p[:, 1] for p in pts], 0), 0); up = np.maximum(up, smooth(np.concatenate([up] * 3)[:, None], 3)[n:2 * n, 0]) * (ph > end - .1); ankle[:, 1] += up
        T2[S] = (ankle, kn)
    # nobody's legs are pulled longer than they are: the hips come down a little where they would be
    drop = 0
    for S in "LR":
        la, lb = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S]); t0 = P + np.einsum("nij,j->ni", R["hips"], J["thigh" + S] - J["hips"]); d = T2[S][0] - t0; flatd = np.hypot(d[:, 0], d[:, 2]); m = (la + lb) * .9965; can = np.sqrt(np.maximum(m * m - flatd ** 2, .01)); drop = np.maximum(drop, -d[:, 1] - can)
    drop = np.maximum(drop, 0); k = 7; dd = np.concatenate([drop] * 3); dd = np.array([dd[max(0, i - 2):i + 3].max() for i in range(len(dd))]); dd = smooth(dd[:, None], k)[:, 0][n:2 * n]; P[:, 1] -= dd
    if walk and not run:                                                          # and they rise again over the leg they stand on: its knee gives by 18 degrees when it takes the weight and is nearly straight at half way. With more of it people creep
        want = np.full(n, 1.)
        for S in "LR":
            la, lb = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S]); t0 = P + np.einsum("nij,j->ni", R["hips"], J["thigh" + S] - J["hips"]); d = T2[S][0] - t0; ph = foot[S][5]; f = np.radians(np.interp(ph, [0, .10, .20, .32, .45, .55], [6, 18, 16, 10, 6, 3])) + bent; l2 = np.where(ph < off[S], la * la + lb * lb + 2 * la * lb * np.cos(f), ((la + lb) * .9965) ** 2); want = np.minimum(want, np.sqrt(np.maximum(l2 - d[:, 0] ** 2 - d[:, 2] ** 2, .01)) + d[:, 1])
        up = np.clip(np.concatenate([want] * 3), 0, .024); up = np.array([up[max(0, i - 1):i + 2].min() for i in range(len(up))]); P[:, 1] += smooth(up[:, None], 6)[:, 0][n:2 * n]
    for S in "LR":
        la, lb = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S]); t0 = P + np.einsum("nij,j->ni", R["hips"], J["thigh" + S] - J["hips"]); ankle, kn = T2[S]; pole = np.stack([np.sin(kn) * .6, np.zeros(n), np.cos(kn)], 1); knee, _ = two(t0, ankle, la, lb, pole); r0 = lambda a, b: frame(J[b + S] - J[a + S], Z[None] * 1.)
        R["thigh" + S] = frame(knee - t0, pole) @ frame((J["shin" + S] - J["thigh" + S])[None], Z[None])[0].T; R["shin" + S] = frame(ankle - knee, pole) @ frame((J["foot" + S] - J["shin" + S])[None], Z[None])[0].T
    # what hangs on them follows a little late
    late = lambda a, k, amp: np.stack([turn(X, amp * a[(i - k) % n, 1] + 0) @ turn(Z, -amp * .8 * a[(i - k) % n, 0]) for i in range(n)]); vel = np.zeros((n, 2)); vel[:, 0] = np.gradient(np.r_[P[-1:, 0], P[:, 0], P[:1, 0]])[1:-1] * n; vel[:, 1] = np.gradient(np.r_[P[-1:, 1], P[:, 1], P[:1, 1]])[1:-1] * n; amp = 9. if walk else 0.
    R["bag"] = R["chest"] @ late(vel, 3, amp * .8); R["tail"] = R["head"] @ late(vel, 4, amp * 1.6); R["spare"] = R["hips"] @ late(vel, 4, amp)
    if arms is not None: arms(J, R, P, n)
    O = {"hips": P}; out = np.zeros((n, 24, 3, 4))
    for k in BONES:
        if k != "hips": pa = PARENT[k]; O[k] = O[pa] + np.einsum("nij,j->ni", R[pa], J[k] - J[pa])
        out[:, BI[k], :, :3] = R[k]; out[:, BI[k], :, 3] = O[k] - np.einsum("nij,j->ni", R[k], J[k])
    if walk: out[:, BI["spare"]] = skirt(J, R, P, n)
    return out, dict(stride=stride, seconds=M["secs"], off=off, drop=float(dd.max()))


def skirt(J, R, P, n, deep=.45, half=.13):
    """what the cloth of a coat or a dress between the legs belongs to: no bone, but a stretch to the front and to the back, as far as the two thighs reach `deep` metres below the hips. The hem follows with its weight (garments.hanging)"""
    f, u = [], []
    for S in "LR": a = J["shin" + S] - J["thigh" + S]; l = np.linalg.norm(a); v = np.einsum("nji,njk,k->ni", R["hips"], R["thigh" + S], a / l); f.append(v[:, 2] - a[2] / l); u.append(v[:, 1] - a[1] / l)
    f, u = np.array(f), np.array(u); soft = lambda a: np.log1p(np.exp(a * 24)) / 24 - np.log(2) / 24; F, B = np.maximum(soft(f).max(0), 0) * deep, np.maximum(soft(-f).max(0), 0) * deep; up = np.maximum(u.max(0), 0) * deep * .6; s = (F + B) / (2 * half); zc = J["thighL"][2]; A = np.tile(np.eye(3), (n, 1, 1)); A[:, 2, 2] = 1 + s; t = np.zeros((n, 3)); t[:, 1] = up; t[:, 2] = -zc * s + (F - B) / 2
    M = np.zeros((n, 3, 4)); M[:, :, :3] = R["hips"] @ A; M[:, :, 3] = np.einsum("nij,nj->ni", R["hips"], t - J["hips"]) + P; return M


def quat(R):
    t = np.trace(R, axis1=1, axis2=2); w = np.sqrt(np.maximum(1 + t, 1e-9)) / 2; return np.stack([(R[:, 2, 1] - R[:, 1, 2]) / (4 * w), (R[:, 0, 2] - R[:, 2, 0]) / (4 * w), (R[:, 1, 0] - R[:, 0, 1]) / (4 * w), w], -1)


def slerp1(a, b, t): b = b * np.sign((a * b).sum(-1, keepdims=True)); q = a * (1 - t) + b * t; return q / np.linalg.norm(q, axis=-1, keepdims=True)


def reach(J, R, P, n, S, hand, palm, along, out=.35, keep=None):
    """an arm to a place: hand (moments, 3) in the axes of the chest from the chest's joint, along: where the fingers point, palm: where the palm looks"""
    d = -1 if S == "L" else 1; O = {"hips": P}
    for k in ("spine", "chest", "clav" + S, "uarm" + S): O[k] = O[PARENT[k]] + np.einsum("nij,j->ni", R[PARENT[k]], J[k] - J[PARENT[k]])
    C = R["chest"]; at = O["chest"] + np.einsum("nij,nj->ni", C, np.broadcast_to(hand, (n, 3))); pole = np.einsum("nij,j->ni", C, norm(np.array([d * out, -1., -.35]))); la, lb = np.linalg.norm(J["farm" + S] - J["uarm" + S]), np.linalg.norm(J["hand" + S] - J["farm" + S]); el, w = two(O["uarm" + S], at, la, lb, pole)
    fr = lambda a, b: frame(b - a, np.cross(b - a, pole)); r = frame((J["farm" + S] - J["uarm" + S])[None], np.array([[d * -1., 0, 0]]) * 0 + np.cross(J["farm" + S] - J["uarm" + S], np.array([d * out, -.2, -1.]))[None])[0]
    hinge = np.cross(el - O["uarm" + S], w - el); hinge = norm(hinge); rh = norm(np.cross(J["farm" + S] - J["uarm" + S], J["hand" + S] - J["farm" + S])); F0 = lambda u: np.stack([rh, norm(u), np.cross(rh, norm(u))], -1); F1 = lambda u: np.stack([hinge, norm(u), np.cross(hinge, norm(u))], -1)
    R["uarm" + S] = F1(el - O["uarm" + S]) @ F0(J["farm" + S] - J["uarm" + S]).T; R["farm" + S] = F1(w - el) @ F0(J["hand" + S] - J["farm" + S]).T
    f0 = norm(J["finger3-1." + S] - J["hand" + S]); s0 = norm(np.cross(J["finger2-1." + S] - J["hand" + S], J["finger5-1." + S] - J["hand" + S])); s0 *= -np.sign(s0[0]) * d; al, pa = (np.einsum("nij,nj->ni", C, np.broadcast_to(norm(np.array(a, float)), (n, 3))) for a in (along, palm)); H = frame(al, pa) @ frame(f0[None], s0[None])[0].T
    # part of the hand's turn round the forearm belongs to the forearm
    ax = norm(w - el); D = np.einsum("nij,nkj->nik", H, R["farm" + S]); q = quat(D); tw = 2 * np.arctan2((q[:, :3] * ax).sum(1), q[:, 3]); tw = (tw + np.pi) % (2 * np.pi) - np.pi; R["farm" + S] = np.stack([turn(a, np.degrees(t) * .5) for a, t in zip(ax, tw)]) @ R["farm" + S]; R["hand" + S] = H


def phone(look=.0, S="R", low=0.):
    def f(J, R, P, n):
        t = np.arange(n) / n * 2 * np.pi; d = 1 if S == "R" else -1; hand = np.stack([d * (.075 + .006 * np.sin(2 * t)), -.035 + low + .008 * np.sin(t), .285 + .006 * np.cos(3 * t)], 1); reach(J, R, P, n, S, hand, (-d * .25, .55, -.75), (-d * .32, .62, .66), .55)
    return f


def cup(S="R"):
    """a drink held in front of the ribs"""
    def f(J, R, P, n):
        t = np.arange(n) / n * 2 * np.pi; d = 1 if S == "R" else -1; hand = np.stack([d * (.165 + .005 * np.sin(t)), -.165 + .007 * np.sin(2 * t + 1), .235 + .008 * np.cos(t)], 1); reach(J, R, P, n, S, hand, (-d * .92, .10, .38), (-d * .34, .16, .92), .30)
    return f


def carry(S="L"):
    """an arm with a weight at its end hardly swings"""
    def f(J, R, P, n):
        d = 1 if S == "R" else -1
        for b, k in (("uarm", .24), ("farm", .22), ("hand", .15)): q = quat(R[b + S]); i = np.tile([0, 0, 0, 1.], (n, 1)); R[b + S] = turn([0, 0, 1], d * 3.5) @ mats(slerp1(i, q, k))
    return f


def strap(S="R"):
    """a hand at the strap of a bag, in front of the shoulder"""
    def f(J, R, P, n):
        t = np.arange(n) / n * 2 * np.pi; d = 1 if S == "R" else -1; hand = np.stack([d * (.135 + .003 * np.sin(t)), -.055 + .005 * np.sin(2 * t), .185 + .004 * np.cos(t)], 1); reach(J, R, P, n, S, hand, (-d * .35, .10, -.93), (-d * .55, .80, .22), .75)
    return f


def sway(M, n, side=1, amount=.042):
    """weight on one leg, later on the other: the hips go over it, tip, and the shoulders answer"""
    t = np.arange(n) / n; s = np.tanh(3.2 * np.sin(2 * np.pi * t + .6)) * side; s = s + .10 * np.sin(6 * np.pi * t); tip = 4.2 * s
    for k, a in (("hips", 1.), ("spine", .35), ("chest", -.35), ("neck", -.15), ("clavL", -.35), ("clavR", -.35), ("uarmL", .1), ("uarmR", .1), ("farmL", .1), ("farmR", .1), ("handL", .1), ("handR", .1), ("head", -.10)): M[k] = qmul(axis(Z, np.radians(-tip * a)), M[k])
    return amount * s


def landed(M):
    """a running cycle that begins where the left foot comes down, not where it is farthest ahead"""
    h = np.minimum(M["@footL"][:, 1], M["@toeL"][:, 1] + M["T"][M["i"]["footL"]][1] - M["T"][M["i"]["toeL"]][1]); k = int(np.argmax(h < h.min() + .022)); print("   lands %d moments after it is farthest ahead" % k); return {a: np.roll(b, -k, 0) if isinstance(b, np.ndarray) and a not in ("T",) else b for a, b in M.items()}


def girth(B, y, a):
    """how far the skin is from the middle of the trunk at the height y, a degrees from the front to the side"""
    v = B.v[np.unique(base()["f"][base()["g"] == "body"])]; k = np.flatnonzero((np.abs(v[:, 1] - y) < .02) & (np.abs(v[:, 0]) < .30)); c = np.array([0, B.J["hips"][2]]); q = v[k][:, [0, 2]] - c; t = np.degrees(np.arctan2(np.abs(q[:, 0]), q[:, 1])); m = np.abs(t - a) < 9; r = np.hypot(*q.T)[m]; return float(np.percentile(r[r < np.median(r) + .06], 90))


def pocket(B, S="R", y=.075, a=70, b=34):
    """a hand in the pocket of a jacket: the wrist a hand deep under the cloth at the side, so that only the cuff is seen, the fingers along the belly. It goes with the hips"""
    d = 1 if S == "R" else -1; h = B.J["thighL"][1] + y
    def spot(a, h, more): r = girth(B, h, a) + more; q = np.radians(a); return np.array([d * r * np.sin(q), h, B.J["hips"][2] + r * np.cos(q)])
    at, tip = spot(a, h, -.078), spot(b, h - .085, -.118); go = tip - at; out = norm(np.array([d * np.sin(np.radians(a - 18)), .1, np.cos(np.radians(a - 18))]))
    def f(J, R, P, n):
        w = np.einsum("nij,j->ni", R["hips"], at - J["hips"]) + P; O = {"hips": P}
        for k in ("spine", "chest"): O[k] = O[PARENT[k]] + np.einsum("nij,j->ni", R[PARENT[k]], J[k] - J[PARENT[k]])
        C = np.einsum("nji,njk->nik", R["chest"], R["hips"]); turned = lambda v: np.einsum("nij,j->ni", C, v); reach(J, R, P, n, S, np.einsum("nji,nj->ni", R["chest"], w - O["chest"]), turned(-out), turned(go), .42)
    return f


def clasp(B, over=.052):
    """both hands before the belly, the left one round the wrist of the right; over: how thick the cloth there is"""
    y = B.J["thighL"][1] + .075; z = B.J["hips"][2] + girth(B, y, 12) + over
    def f(J, R, P, n):
        for S, x, up, o in (("R", .062, .0, 0.), ("L", -.050, .018, .026)):
            d = 1 if S == "R" else -1; w = np.einsum("nij,j->ni", R["hips"], np.array([x, y + up, z + o]) - J["hips"]) + P; O = {"hips": P}
            for k in ("spine", "chest"): O[k] = O[PARENT[k]] + np.einsum("nij,j->ni", R[PARENT[k]], J[k] - J[PARENT[k]])
            reach(J, R, P, n, S, np.einsum("nji,nj->ni", R["chest"], w - O["chest"]), (d * .10, -.12, -1.), (-d * .80, -.58, .08), .55)
    return f


def rest(M, n, side=1, amount=.058):
    """all the weight on one leg, the hip out over it and the other knee loose; a slow breath of movement, no more"""
    t = np.arange(n) / n * 2 * np.pi; s = side * (1 + .10 * np.sin(t) + .05 * np.sin(2 * t + 1)); tip = 5.6 * s
    for k, a in (("hips", 1.), ("spine", .30), ("chest", -.55), ("neck", -.15), ("clavL", -.55), ("clavR", -.55), ("uarmL", .1), ("uarmR", .1), ("farmL", .1), ("farmR", .1), ("handL", .1), ("handR", .1), ("head", -.25)): M[k] = qmul(axis(Z, np.radians(-tip * a)), M[k])
    return amount * s


def both(*fs):
    def f(J, R, P, n):
        for g in fs: g(J, R, P, n)
    return f


def keys(n, ks):
    """a closed curve through (share of the clip, values...), at rest at every one"""
    k = np.array(ks, float); t = np.arange(n) / n; i = np.clip(np.searchsorted(k[:, 0], t, "right") - 1, 0, len(k) - 2); u = np.clip((t - k[i, 0]) / (k[i + 1, 0] - k[i, 0]), 0, 1); u = (u * u * (3 - 2 * u))[:, None]; return k[i, 1:] * (1 - u) + k[i + 1, 1:] * u


# share of the clip, how far the arm is up, the hand (in the axes of the chest, from its joint), how far the palm looks up
SAYS = dict(R=[(0, 0, .17, -.24, .22, .3), (.07, 0, .17, -.24, .22, .3), (.13, 1, .17, -.17, .29, .6), (.17, 1, .21, -.21, .30, .8), (.21, 1, .18, -.15, .31, .5), (.26, 1, .24, -.19, .29, .9), (.31, 1, .23, -.21, .28, .9), (.36, 1, .15, -.16, .30, .3), (.40, 1, .16, -.21, .30, .4), (.47, .25, .17, -.26, .22, .3), (.52, .25, .17, -.26, .22, .3), (.58, 1, .20, -.13, .30, .7), (.62, 1, .20, -.19, .31, .7), (.66, 1, .25, -.14, .28, 1.), (.73, 1, .22, -.20, .28, .8), (.82, 0, .17, -.24, .22, .3), (1, 0, .17, -.24, .22, .3)],
            L=[(0, 0, .18, -.23, .21, .5), (.21, 0, .18, -.23, .21, .5), (.27, .9, .22, -.20, .27, .9), (.31, .9, .21, -.22, .27, .9), (.37, 0, .18, -.23, .21, .5), (.60, 0, .18, -.23, .21, .5), (.66, 1, .25, -.16, .27, 1.), (.73, 1, .22, -.21, .27, .9), (.80, 0, .18, -.23, .21, .5), (1, 0, .18, -.23, .21, .5)])


def says(S):
    """what an arm does while its owner talks; it begins and ends hanging, as in standing"""
    def f(J, R, P, n):
        d = 1 if S == "R" else -1; k = smooth(np.concatenate([keys(n, SAYS[S])] * 3), 4)[n:2 * n]; w = k[:, :1]; was = {b: quat(R[b + S]) for b in ("uarm", "farm", "hand")}; up = k[:, 4]
        palm = np.stack([-d * (1 - .55 * up), .95 * up, -.15 + 0 * up], 1); along = np.stack([-d * (.38 - .45 * up), .10 + .10 * up, .92 + 0 * up], 1); Q = {k: v.copy() for k, v in R.items()}
        reach(J, Q, P, n, S, k[:, 1:4] * [d, 1, 1], palm, along, .28)
        for b in was: R[b + S] = mats(slerp1(was[b], quat(Q[b + S]), w))
    return f


# name: what it is made of. `for`: f body types it is meant for is written into people.json by the looks
def clips(B, same=None):
    """same: the strides of the first body, so that one number per clip holds for all"""
    C = {}; get = lambda n: Clip(n); wide = B.wide; st = lambda k: same[k] if same else None
    few = lambda c: (c[0][::2], c[1])                                            # slow ones need no more than four pictures a second
    K = "walk_w"; C[K] = lay(B, SRC("walk_w", lambda: cycles(get("cmu/16_58"), many=3, straight=15)), True, wide, st(K))
    K = "walk_m"; C[K] = lay(B, SRC("walk_m", lambda: cycles(get("cmu/35_01"), many=3, straight=15)), True, wide, st(K))
    K = "walk_old"; C[K] = lay(B, SRC("walk_w", None), True, wide + 1, 1.04, lean=5, chin=9, bent=.10)              # shorter steps, a little bent (the recording of an old walk is an actor's shuffle)
    K = "walk_rush"; C[K] = lay(B, SRC(K, lambda: cycles(get("Rushed_FW"), half=True)), True, wide, st(K))
    q = {k: v for k, v in SRC("stand_a", lambda: standing(get("Neutral_ID"), 12)).items()}; sh = sway(q, 96); C["stand_a"] = few(lay(B, q, False, wide, feet=dict(L=(-.125, .02, 14), R=(.125, -.03, 17)), shift=sh))
    q = {k: v for k, v in SRC("stand_phone", lambda: standing(get("OnPhoneRight_ID"), 12)).items()}; sh = sway(q, 96, -1, .034); C["stand_phone"] = few(lay(B, q, False, wide, feet=dict(L=(-.12, .05, 11), R=(.115, -.03, 14)), shift=sh, arms=phone(), chin=27, lean=2))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = sway(q, 96, 1, .026); C["stand_old"] = few(lay(B, q, False, wide + 1, feet=dict(L=(-.115, .015, 12), R=(.115, -.02, 14)), shift=sh, chin=10, lean=6))       # a little bent (the recording of an old stance is an actor's stoop)
    K = "walk_phone"; C[K] = lay(B, SRC("walk_w", None), True, wide, st(K) or 1.18, arms=phone(low=-.05), chin=24, lean=2)
    K = "walk_cup"; C[K] = lay(B, SRC("walk_m", None), True, wide, st(K), arms=cup())
    K = "walk_carry"; C[K] = lay(B, SRC("walk_m", None), True, wide, st(K), arms=carry())
    K = "walk_strap"; C[K] = lay(B, SRC("walk_w", None), True, wide, st(K), arms=strap())
    q = {k: v for k, v in SRC("stand_cup", lambda: standing(get("Neutral_ID"), 12)).items()}; sh = sway(q, 96, -1, .036); C["stand_cup"] = few(lay(B, q, False, wide, feet=dict(L=(-.12, .04, 16), R=(.12, -.02, 12)), shift=sh, arms=cup()))
    # at the end, so that what is there keeps its place. Talking and listening are standing with something added that is nothing at both ends: one follows on the other without a jump
    K = "jog"; C[K] = lay(B, SRC(K, lambda: landed(cycles(get("cmu/35_17"), least=.4, many=3, straight=15))), True, wide + 2, st(K), run=True, apart=.035)
    K = "walk_pocket"; C[K] = lay(B, SRC("walk_m", None), True, wide, st(K), arms=pocket(B))
    q = {k: (v * 1 if isinstance(v, np.ndarray) else v) for k, v in SRC("walk_m", None).items()}; q["hips"] = qmul(axis(Z, np.radians(2.6 * np.sin(2 * np.pi * (np.arange(32) / 32 - .02)))), q["hips"]); K = "walk_heavy"; C[K] = lay(B, q, True, wide + 2, 1.17, lean=-2, apart=.078)
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = sway(q, 96, -1, .036); C["stand_pocket"] = few(lay(B, q, False, wide, feet=dict(L=(-.125, -.02, 15), R=(.12, .03, 13)), shift=sh, arms=both(pocket(B, "L"), pocket(B, "R"))))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = sway(q, 96); F = dict(L=(-.125, .02, 14), R=(.125, -.03, 17)); C["stand_talk"] = lay(B, q, False, wide, feet=F, shift=sh, arms=both(says("L"), says("R")), nod=keys(96, [(0, 0, 0, 0), (.10, 0, 0, 0), (.14, 5, 2, 1), (.18, -1, 3, 2), (.24, 4, -4, -2), (.33, 0, -5, -3), (.40, 6, 1, 0), (.50, 2, 16, 3), (.57, 2, 14, 2), (.62, 5, 0, 0), (.67, -2, -2, -4), (.74, 3, -3, -4), (.85, 0, 0, 0), (1, 0, 0, 0)]))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = sway(q, 96); C["stand_listen"] = lay(B, q, False, wide, feet=F, shift=sh, nod=keys(96, [(0, 0, 0, 0), (.10, 1, 0, 4), (.16, 7, 0, 4), (.19, 0, 0, 4), (.22, 6, 0, 4), (.26, 0, 0, 4), (.40, 1, 3, 5), (.47, 2, -34, 0), (.56, 1, -36, 0), (.63, 1, 0, -3), (.70, 7, 0, -4), (.74, 0, 0, -4), (.86, 1, 1, -3), (1, 0, 0, 0)]))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = rest(q, 96); C["stand_b"] = few(lay(B, q, False, wide, feet=dict(L=(-.150, .085, 24), R=(.092, -.025, 9)), shift=sh, chin=7))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = rest(q, 96, -1, .040); C["stand_clasp"] = few(lay(B, q, False, wide, feet=dict(L=(-.100, -.01, 12), R=(.140, .035, 18)), shift=sh, arms=clasp(B)))
    q = {k: v for k, v in SRC("stand_a", None).items()}; sh = rest(q, 96, 1, .046); C["stand_strap"] = few(lay(B, q, False, wide, feet=dict(L=(-.140, .05, 20), R=(.098, -.02, 10)), shift=sh, arms=strap()))
    return C


_S = {}
def SRC(k, f):
    if k not in _S: print(k); _S[k] = f(); print("   %d cycles, %.2f s, %.2f m/s" % (_S[k]["n"], _S[k]["secs"], _S[k]["speed"]))
    return _S[k]


if __name__ == "__main__":
    out = sys.argv[1]; rows, meta = [], None
    for i, T in enumerate(TYPES):
        B = Person(more=T.get("more", ()), **T["body"]); B.wide = T.get("wide", 0); C = clips(B, meta and {k: v["stride"] for k, v in meta.items()}); m, at = {}, 0
        for k, (a, d) in C.items(): m[k] = dict(first=at, moments=len(a), seconds=round(d["seconds"], 3), stride=round(d["stride"], 3)); at += len(a); rows.append(a); print(T["name"], k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in d.items()})
        meta = meta or m
    a = np.concatenate(rows).astype("<f2"); h = hashlib.sha1(a.tobytes()).hexdigest()[:10]; f = f"moves.{h}.bin"; a.tofile(f"{out}/{f}"); json.dump(dict(file=f, bodies=len(TYPES), moments=at, clips=meta), open(f"{out}/moves.json", "w"), indent=1); print(f, a.nbytes, "bytes", a.shape)

"""Walking, jogging and running for a person of ours, from motion capture (CMU, see docs/CREDITS.md), and standing at ease, made by hand.
  python moves.py <girl.bin> <folder of bvh files> <out.bin>
A gait is a few real cycles in a row, each from left heel strike to left heel strike, the right one exactly in the middle, so that gaits can be mixed while they
run. A frame holds the turns of the upper body against the parent bone, the place of the hips, and for each foot where it would stand if it were flat, how high,
and how it is turned: the legs themselves are worked out in the page, on the real ground."""
import json, struct, sys, os
import numpy as np
from bvh import Bvh, qmul, qinv, rot, between, axis

UP = ["hips", "spine1", "spine2", "chest", "neck", "head", "clavL", "uarmL", "farmL", "handL", "clavR", "uarmR", "farmR", "handR"]
FROM = dict(hips="Hips", spine1="LowerBack", spine2="Spine", chest="Spine1", neck="Neck1", head="Head", clavL="LeftShoulder", uarmL="LeftArm", farmL="LeftForeArm", handL="LeftHand", clavR="RightShoulder", uarmR="RightArm", farmR="RightForeArm", handR="RightHand")
FOOT = ["x", "z", "h", "pitch", "yaw", "roll", "toe", "knee"]
X, Y, Z = np.eye(3)
# clips one after the other (a cycle that ends in * is the first half and its mirror picture), frames of a cycle
GAITS = dict(walk=(["39_12", "39_01"], 32), jog=(["35_17", "35_19"], 32), run=(["16_46*"], 32))
MIRROR = np.array([1, -1, -1, 1.])


def smooth(a, k):
    """mean over k frames, ends held"""
    k = max(1, int(k)); p = np.concatenate([np.repeat(a[:1], k, 0), a, np.repeat(a[-1:], k, 0)]); w = np.ones(k) / k
    return np.stack([np.convolve(c, w, "same") for c in p.reshape(len(p), -1).T], -1).reshape(p.shape)[k:-k]


def turn_of(q, v, u):
    """angle by which q turns v about u"""
    d = rot(q, np.broadcast_to(v, q.shape[:-1] + (3,))); s = np.cross(u, v); return np.arctan2(d @ s, d @ v)


class Body:
    def __init__(s, path):
        b = open(path, "rb").read(); n = struct.unpack("<I", b[:4])[0]; h = json.loads(b[4:4 + n]); s.names = [x["name"] for x in h["bones"]]; s.parent = [x["parent"] for x in h["bones"]]; s.at = np.array([x["at"] for x in h["bones"]])
    def __getitem__(s, k): return s.at[s.names.index(k)]


def crossings(f, dt, least):
    """places of the peaks of f, at least `least` seconds apart"""
    k = max(1, int(.5 * least / dt)); out = []
    for i in range(1, len(f) - 1):
        a = f[max(0, i - k):i + k + 1]
        if f[i] == a.max() and f[i] > f.mean() + .3 * f.std() and k * .6 < i < len(f) - k * .6 and (not out or i - out[-1] > k): out.append(i)
    return out


def gait(me, path, frames, name):
    half = path.endswith("*"); B = Bvh(path.rstrip("*") + ".bvh"); g, p = B.world(); n = B.names; T = g[0]; tp = p[0]; g, p = g[1:], p[1:]; J = n.index
    rel = lambda k: qmul(g[:, J(k)], np.broadcast_to(qinv(T[J(k)]), g[:, 0].shape))
    src = np.linalg.norm(B.off[J("LeftLeg")]) + np.linalg.norm(B.off[J("LeftFoot")]); mine = np.linalg.norm(me["shinL"] - me["thighL"]) + np.linalg.norm(me["footL"] - me["shinL"]); s = mine / src; p = p * s
    hip = p[:, J("Hips")]; feet = {"L": p[:, J("LeftFoot")], "R": p[:, J("RightFoot")]}
    # which way: first roughly, then along the path without its swaying
    way = hip[-1] - hip[0]; yaw = np.full(len(hip), np.arctan2(way[0], way[2]))
    for _ in range(3):
        fz = lambda q: q[:, 0] * np.sin(yaw) + q[:, 2] * np.cos(yaw)
        hs = {k: crossings(smooth(fz(feet[k] - hip), .03 / B.dt), B.dt, .55 if name == "walk" else .4) for k in "LR"}
        period = 2 * abs(hs["L"][0] - hs["R"][0]) if half else np.median(np.concatenate([np.diff(hs[k]) for k in "LR" if len(hs[k]) > 1]))
        ref = smooth(hip, period); v = np.gradient(ref, axis=0) / B.dt; e = int(period / 2); v[:e], v[-e:] = v[e], v[-e - 1]; yaw = np.unwrap(np.arctan2(v[:, 0], v[:, 2])); yaw = smooth(yaw, period / 2)
        # the ends of the smoothed path would run into its ends: carried on straight
        ref[:e] = ref[e] + (np.arange(e) - e)[:, None] * v[e] * B.dt; ref[-e:] = ref[-e - 1] + (np.arange(e) + 1)[:, None] * v[-e - 1] * B.dt
    back = axis(Y, -yaw); speed = np.hypot(v[:, 0], v[:, 2]); flat = np.array([1, 0, 1.])
    G = {}
    for k in UP:
        A = np.array([0, 0, 0, 1.])
        kids = dict(uarm=("farm", "ForeArm"), farm=("hand", "Hand"), hand=("middle1", "HandIndex1"))
        if k[:-1] in kids:
            m, t = kids[k[:-1]]; side = {"L": "Left", "R": "Right"}[k[-1]]; A = between(me[m + k[-1]] - me[k], tp[J(side + t)] - tp[J(FROM[k])])
        G[k] = qmul(qmul(back, rel(FROM[k])), np.broadcast_to(A, back.shape))
    foot = {}
    sway = rot(back, (p[:, J("LeftUpLeg")] + p[:, J("RightUpLeg")]) / 2 - ref); sway[:, 1] = (p[:, J("LeftUpLeg"), 1] + p[:, J("RightUpLeg"), 1]) / 2
    for S, N in (("L", "Left"), ("R", "Right")):
        F = qmul(back, rel(N + "Foot")); f = rot(F, np.broadcast_to(Z, back.shape[:1] + (3,))); r = rot(F, np.broadcast_to(X, back.shape[:1] + (3,)))
        pitch = -np.arcsin(f[:, 1]); fy = np.arctan2(f[:, 0], f[:, 2]); roll = np.arcsin(np.clip(r[:, 1], -1, 1)); a = rot(back, feet[S] - ref); a[:, 1] = feet[S][:, 1]
        th = rot(qmul(back, rel(N + "UpLeg")), np.broadcast_to(Z, f.shape)); knee = np.arctan2(th[:, 0], th[:, 2])
        foot[S] = [a, pitch, fy, roll, knee]
    hs = {k: np.array(hs[k]) for k in "LR"}; cyc = []
    if half: a, m = hs["L"][0], hs["R"][hs["R"] > hs["L"][0]][0]; run = [(a, m, 2 * m - a)]
    else:
        for i in range(len(hs["L"]) - 1):
            a, b = hs["L"][i], hs["L"][i + 1]; m = hs["R"][(hs["R"] > a) & (hs["R"] < b)]
            if len(m) == 1 and .8 * period < b - a < 1.2 * period: cyc.append((a, m[0], b))
        runs = [[cyc[0]]]
        for c in cyc[1:]: runs[-1].append(c) if c[0] == runs[-1][-1][2] else runs.append([c])
        run = max(runs, key=len)
    ends = min(run[-1][2], len(speed)); print(name, os.path.basename(path), "scale %.2f" % s, "period %.3f s" % (period * B.dt), "cycles", len(run), "speed %.2f m/s" % speed[run[0][0]:ends].mean(), "halves", [round(float((m - a) / (b - a)), 3) for a, m, b in run])
    t = np.concatenate([np.concatenate([np.linspace(a, m, frames // 2, endpoint=False), np.linspace(m, b, frames // 2, endpoint=False)]) for a, m, b in run] + [[run[-1][2]]]); 
    if half: t = np.minimum(t, run[0][1])
    i = np.floor(t).astype(int); u = (t - i)[:, None]
    at = lambda c: (c[i] * (1 - u) + c[np.minimum(i + 1, len(c) - 1)] * u) if c.ndim > 1 else (c[i] * (1 - u[:, 0]) + c[np.minimum(i + 1, len(c) - 1)] * u[:, 0])
    def atq(q): a, b = q[i], q[np.minimum(i + 1, len(q) - 1)]; b = b * np.sign((a * b).sum(-1, keepdims=True)); c = a * (1 - u) + b * u; return c / np.linalg.norm(c, axis=-1, keepdims=True)
    G = {k: atq(q) for k, q in G.items()}; sway = at(sway); foot = {k: [at(c) for c in f] for k, f in foot.items()}; secs = (run[-1][2] - run[0][0]) * B.dt; v = speed[run[0][0]:ends].mean()
    if half:
        # the second half is the first one in the mirror
        k = frames // 2; other = lambda b: b[:-1] + {"L": "R", "R": "L"}.get(b[-1], b[-1]); G = {b: np.concatenate([G[b][:k], G[other(b)][:k + 1] * MIRROR]) for b in G}; sway = np.concatenate([sway[:k], sway[:k + 1] * [-1, 1, 1]])
        flip = [np.array([-1, 1, 1.]), 1, -1, -1, -1]; foot = {S: [np.concatenate([foot[S][j][:k], foot[other("x" + S)[-1]][j][:k + 1] * flip[j]]) for j in range(5)] for S in "LR"}
    return dict(name=name, G=G, sway=sway, foot=foot, cycles=len(run), frames=frames, speed=v, period=secs / len(run))


def finish(me, c):
    """to what the page needs; the loop is closed; the feet are put on the ground"""
    N = c["cycles"] * c["frames"]; G = c["G"]; name = c["name"]
    # her own way to carry herself: the camera of a clip knows no zero for the head
    level = lambda k, to: (lambda f: axis(X, np.full(N + 1, to + np.arcsin(f[:, 1].mean()))))(rot(G[k], np.broadcast_to(Z, (N + 1, 3))))
    G["head"] = qmul(level("head", np.radians(3)), G["head"]); G["neck"] = qmul(level("neck", np.radians(1)), G["neck"])
    out = np.zeros((N + 1, len(UP) * 4 + 3 + 16))
    par = {b: me.names[me.parent[me.names.index(b)]] for b in UP if b != "hips"}
    for j, b in enumerate(UP):
        q = G[b] if b == "hips" else qmul(qinv(G[par[b]]), G[b]); q = q * np.sign(q[:, 3:])
        for k in range(1, N + 1):
            if q[k] @ q[k - 1] < 0: q[k] *= -1
        out[:, j * 4:j * 4 + 4] = q
    o = len(UP) * 4; sway = c["sway"].copy(); lift = {}
    for n, S in enumerate("LR"):
        a, pitch, yaw, roll, knee = [x.copy() for x in c["foot"][S]]; ph = (np.arange(N + 1) / c["frames"] + (0 if S == "L" else .5)) % 1; ank = me["foot" + S]; ball = me["toe" + S] - ank; ball[1] = -ank[1]; heel = np.array([0, -ank[1], -.045])
        ball[0] = 0
        still = (ph > .16) & (ph < .30) if name == "walk" else (ph > .10) & (ph < .18)
        pitch -= np.median(pitch[still]); roll -= np.median(roll[still])
        for y, lim in ((roll, .2),): y[:] = np.clip(y, -lim, lim)
        P = np.where(pitch[:, None] > 0, ball, heel); R = axis(X, pitch); spot = a + rot(axis(Y, yaw), rot(R, P) - P); h = spot[:, 1]; h -= np.median(h[still]) + ank[1] - ank[1]
        c["foot"][S] = [spot, h, pitch, yaw, roll, knee, ph, still]; lift[S] = np.median(a[still][:, 1])
    sway[:, 1] += me["footL"][1] - (lift["L"] + lift["R"]) / 2 - me["thighL"][1]
    # contact: the sole near the ground and hardly moving over it
    v = c["speed"]; dt = c["period"] / c["frames"]; on = []
    for S in "LR":
        spot, h, pitch, yaw, roll, knee, ph, still = c["foot"][S]; vz = np.gradient(spot[:, 2]) / dt + v; k = (np.abs(vz) < .45 * v) & (h < .045); on.append([ph[k & (ph < .8)].max() if k.any() else 0, (h[still]).std(), vz[still].mean(), [round(float(x), 3) for x in np.quantile(h, [0, .5, 1])]])
    off = float(np.median([x[0] for x in on])); print("  on the ground until", [round(x[0], 3) for x in on], "sole height spread", [round(x[1], 4) for x in on], "slip m/s", [round(x[2], 3) for x in on], [x[3] for x in on])
    for n, S in enumerate("LR"):
        spot, h, pitch, yaw, roll, knee, ph, still = c["foot"][S]; f = np.zeros((N + 1, 8)); mid = np.median(spot[still][:, 0]); f[:, 0] = spot[:, 0]; f[:, 1] = spot[:, 2]; down = np.clip((off - ph) / .05, 0, 1) * (ph < .8); near = np.clip((1 - ph) / .05, 0, 1); f[:, 2] = np.maximum(h, 0) * (1 - down) * near ** .5; f[:, 3] = pitch; f[:, 4] = yaw; f[:, 5] = roll * (1 - down); f[:, 7] = knee
        rise = np.clip(pitch, 0, 1.); f[:, 6] = rise * np.clip((off + .10 - ph) / .10, 0, 1) * (ph < .85)
        out[:, o + 3 + n * 8:o + 11 + n * 8] = f
        print("  hips", (sway[:, 1].min()).round(3), sway[:, 1].max().round(3), "along %.3f" % sway[:, 2].mean(), "\n  foot", S, "x %.3f" % mid, "reach %.2f … %.2f" % (f[:, 1].max(), f[:, 1].min()), "pitch", np.degrees([pitch.min(), pitch.max()]).round(0), "yaw %.0f" % np.degrees(np.median(yaw[still])), "knee", np.degrees([knee.min(), knee.max()]).round(0), "lift %.3f" % f[:, 2].max())
    sway[:, 0] -= sway[:, 0].mean(); out[:, o:o + 3] = sway
    c["off"] = off; c["data"] = out; return c


def join(cs):
    """pieces of one gait, each led to the beginning of the next, the last one to the beginning of the first"""
    out = []; Q = len(UP) * 4
    for k, c in enumerate(cs):
        d = c["data"]; n = c["cycles"] * c["frames"]; to = cs[(k + 1) % len(cs)]["data"][0].copy()
        for j in range(0, Q, 4): to[j:j + 4] *= np.sign(to[j:j + 4] @ d[-1, j:j + 4])
        w = np.clip((np.arange(n + 1) - n + c["frames"]) / c["frames"], 0, 1)[:, None]; w = w * w * (3 - 2 * w); d = d + w * (to - d[-1]); q = d[:, :Q].reshape(n + 1, -1, 4); q /= np.linalg.norm(q, axis=-1, keepdims=True)
        out.append(d[:n])
    c = cs[0]; n = [x["cycles"] for x in cs]; return dict(name=c["name"], cycles=sum(n), frames=c["frames"], speed=float(np.average([x["speed"] for x in cs], weights=n)), period=float(np.average([x["period"] for x in cs], weights=n)), off=float(np.mean([x["off"] for x in cs])), data=np.concatenate(out))


def bake(me, folder):
    return [join([finish(me, gait(me, os.path.join(folder, f), fr, k)) for f in fs]) for k, (fs, fr) in GAITS.items()]


if __name__ == "__main__":
    me = Body(sys.argv[1]); gs = bake(me, sys.argv[2]); head, blob, at = [], [], 0
    for c in gs:
        d = c["data"]; head.append(dict(name=c["name"], cycles=c["cycles"], frames=c["frames"], speed=round(c["speed"], 3), period=round(c["period"], 4), off=round(c["off"], 3), at=at)); blob.append(d.astype("<f4")); at += d.size
    h = json.dumps(dict(up=UP, foot=FOOT, size=gs[0]["data"].shape[1], gaits=head)).encode(); h += b" " * (-len(h) % 4)
    raw = np.clip(np.round(np.concatenate([b.ravel() for b in blob]) * 16384), -32767, 32767).astype("<i2").tobytes()
    open(sys.argv[3], "wb").write(struct.pack("<I", len(h)) + h + raw); print("bytes", 4 + len(h) + len(raw), head)

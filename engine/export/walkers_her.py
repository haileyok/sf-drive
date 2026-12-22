"""Her as a walker (walkers.py her): the player of blender/player (work/player/pub/girl.bin, as people_her.py reads her) on the walkers' one skeleton,
and the clips made for her.

Her own rig has 55 bones; the walkers' skeleton has hers in fewer: spine1 is `spine`, the twist bones go with the arm and forearm, the thumb's two
bones are `thumb`, the first bones of the four fingers `fingers` and their second ones `tips`; the eyes ride on the head, the flaps of her open
jacket (hem bones, from the chest down) on spine2; her ponytail is a mesh of its own on two bones of the skeleton's, tail1 and tail2.

At rest she stands as the crowd does (blender/people/mh.py Person): upper arm 11 degrees off the body, forearm 15 degrees to the front, the back of
the hand outwards and a little to the front, legs turned as a whole until the ankles are 0.105 m from the middle, feet 7 degrees out; her fingers
hang as at ease in the game (people_her.Her.fingers). That way a clip made for anybody fits her too. Her meshes are posed into it on the CPU with her
own rig (people_her.mesh, her own 55 bones), then the head (face, eyes, lashes, brows, hair) is cut off as a rigid mesh of its own.

Clips for her: motion capture of CMU laid on her own joints by the crowd's way (blender/people/moves.py: the steadiest cycles, the soles on the
ground, the legs worked out from hips and feet), the hands closing more the faster she goes."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import people_her  # noqa: E402
import walkers as W  # noqa: E402

# her bones in the walkers' skeleton (her name without its side -> ours without it)
SAME = {"hips": "hips", "spine1": "spine", "spine2": "spine2", "chest": "chest", "neck": "neck", "head": "head", "tail1": "head", "tail2": "head", "tail3": "head",
        "tail4": "head", "hemB": "spine2"}
SIDED = {"clav": "clav", "uarm": "uarm", "utw": "uarm", "farm": "farm", "ftw": "farm", "hand": "hand", "thumb1": "thumb", "thumb2": "thumb",
         "index1": "fingers", "middle1": "fingers", "ring1": "fingers", "pinky1": "fingers", "index2": "tips", "middle2": "tips", "ring2": "tips", "pinky2": "tips",
         "thigh": "thigh", "shin": "shin", "foot": "foot", "toe": "toe", "eye": "head", "hem": "spine2"}
# the triangle budget (the body some 25 000, the head 12 000 without its hair): the share of each material's triangles that stays (people_mesh.slim, a
# material at a time, so that the edge between head and body stays one); the lashes and the line of water stay whole. Her hair: every 50th strand,
# 18 times as wide, every third point
KEEP = {"face": .24, "head and neck": .25, "hands": .37, "twill": .37, "leather": .40, "jersey": .38, "metal": .65, "eyes": .5, "cornea": .5}
HAIR = dict(every=50, widen=18.0, along=3)
# the ponytail's bones in hers: the head's (and the tie's), the upper half's, the lower half's; where ours stand (joints of hers)
TAIL = (("head", "tail1"), ("tail2", "tail3"), ("tail4",))
TAIL_AT = ("tail2", "tail4")
CLEAR = .032                       # metres between the ponytail and her back at rest


def ours(name):
    """the walkers' bone a bone of hers goes with"""
    if name in SAME:
        return SAME[name]
    base, s = name[:-1], name[-1]
    o = SIDED[base]
    return o if o in ("head", "hips", "spine2") else o + s


def rest_pose(her):
    """her bones in the crowd's resting pose: world turns against her own rest (bones, 3, 3), joints (bones, 3), the matrices that take her there
    (bones, 3, 4); soles on y = 0"""
    from mh import between, norm, turn
    at, nb = her.at, len(her.names)
    J = {n: at[i] for i, n in enumerate(her.names)}
    T = {}
    for S, d in (("L", -1), ("R", 1)):
        u, f = J["farm" + S] - J["uarm" + S], J["hand" + S] - J["farm" + S]
        a, e = math.radians(11.), math.radians(15.)
        R1 = between(u, np.array([d * math.sin(a), -math.cos(a), -.03]))
        R2 = between(R1 @ f, np.array([d * math.sin(a * .55), -math.cos(e), math.sin(e)])) @ R1
        side = norm(np.cross(J["index1" + S] - J["hand" + S], J["pinky1" + S] - J["hand" + S]))
        side *= np.sign((R2 @ side)[0]) * d                                   # the back of the hand
        ax = norm(R2 @ f); want = norm(np.array([d * 1., 0, .38]))
        a0, a1 = R2 @ side, want
        a0, a1 = norm(a0 - ax * (a0 @ ax)), norm(a1 - ax * (a1 @ ax))
        tw = math.degrees(math.atan2(np.cross(a0, a1) @ ax, a0 @ a1))
        Rh = turn(ax, tw) @ R2
        Rh = between(Rh @ (J["middle1" + S] - J["hand" + S]), norm(ax + np.array([0, -.35, .06]))) @ Rh
        T["uarm" + S] = T["utw" + S] = R1; T["farm" + S] = R2; T["ftw" + S] = turn(ax, tw * .5) @ R2; T["hand" + S] = Rh   # half the hand's twist in the forearm's twist bone
        l = J["foot" + S] - J["thigh" + S]
        goal = np.array([d * .105 - J["thigh" + S][0], 0, l[2]]); goal[1] = -math.sqrt(l @ l - goal @ goal)
        T["thigh" + S] = T["shin" + S] = between(l, goal)
        out = J["toe" + S] - J["foot" + S]
        T["foot" + S] = T["toe" + S] = turn([0, 1, 0], d * (7 - math.degrees(math.atan2(out[0] * d, out[2]))))
        her.twist = getattr(her, "twist", {}); her.twist[S] = tw
    q = np.tile([0, 0, 0, 1.], (nb, 1))
    her.fingers(q, 0.)                                                         # the hands as they hang at ease: turns of the finger bones against the hand
    R = np.zeros((nb, 3, 3)); P = np.zeros((nb, 3))
    for i, n in enumerate(her.names):
        p = her.parent[i]
        if p < 0:
            R[i], P[i] = np.eye(3), at[i]
            continue
        R[i] = T[n] if n in T else R[p] @ people_her.matrix(q[i])
        P[i] = P[p] + R[p] @ (at[i] - at[p])
    M = np.zeros((nb, 3, 4)); M[:, :, :3] = R; M[:, :, 3] = P - np.einsum("bij,bj->bi", R, at)
    # soles on the ground
    c = her.meshes["cloth"]
    A = np.einsum("vk,vkij->vij", c["w"], M[c["b"]]); v = np.einsum("vij,vj->vi", A[:, :, :3], c["p"]) + A[:, :, 3]
    dy = -float(v[:, 1].min()); M[:, 1, 3] += dy; P[:, 1] += dy
    return R, P, M


def joints(her, P):
    """the walkers' joints at rest (bones, 3) from hers"""
    J = np.zeros((len(W.NAMES), 3)); g = lambda n: P[her.idx(n)]
    for n in ("hips", "spine2", "chest", "neck", "head"):
        J[W.BI[n]] = g(n)
    J[W.BI["spine"]] = g("spine1")
    for s in "LR":
        for n in ("clav", "uarm", "farm", "hand", "thigh", "shin", "foot", "toe"):
            J[W.BI[n + s]] = g(n + s)
        J[W.BI["thumb" + s]] = g("thumb1" + s); J[W.BI["fingers" + s]] = g("middle1" + s); J[W.BI["tips" + s]] = g("middle2" + s)
    J[W.BI["tail1"]], J[W.BI["tail2"]] = g(TAIL_AT[0]), g(TAIL_AT[1])
    J[W.BI["spare"]] = J[W.BI["hips"]] + [0, -.02, 0]; J[W.BI["bag"]] = J[W.BI["chest"]] + [0, .06, -.12]
    return J


def weights(her, m):
    """a mesh's weights in the walkers' bones (corners, bones)"""
    A = np.zeros((len(her.names), len(W.NAMES)))
    for i, n in enumerate(her.names):
        A[i, W.BI[ours(n)]] = 1
    Wh = np.zeros((len(m["p"]), len(her.names)))
    for k in range(4):
        np.add.at(Wh, (np.arange(len(m["p"])), m["b"][:, k]), m["w"][:, k])
    Wo = Wh @ A
    return Wo / np.maximum(Wo.sum(1, keepdims=True), 1e-9)


# which of girl.bin's meshes a material of people_her.mesh comes from
def source(name, label):
    t = name[len(label) + 1:]
    if t in ("face", "head and neck", "hands"):
        return "skin"
    if t in ("eyes", "cornea"):
        return "eyes"
    if t in ("lashes", "brows", "hair"):
        return "hair"
    if t == "tear line":
        return "tear"
    return "cloth"


def staged(mats, x):
    q = mats[x]
    return dict(name=x, kind=q["kind"], **({"color": q["files"][0], "detail": q["files"][1]} if q.get("files") and q["files"][0] else {}),
                rough=q["rough"], metal=q["metal"], base=q.get("base", [1, 1, 1]), **{k: q[k] for k in ("family", "p", "flags", "weave") if k in q})


def slimmed(V, F, T, label):
    """fewer triangles, a material at a time (KEEP), the corners that stay where they were"""
    import people_mesh
    outF, outT = [], []
    for t in sorted(set(T.tolist())):
        f = F[T == t]; k = KEEP.get(t[len(label) + 1:])
        if k is not None and len(f) > 64:
            f, _ = people_mesh.slim(f, np.zeros(len(f), int), int(len(f) * k), V)
        outF.append(f); outT += [t] * len(f)
    return np.vstack(outF), np.array(outT)


def tail_words(her, posed_cards, hv, hu, hx):
    """how far down the ponytail each corner of her strands is (0: wholly the head's, 128: the upper half's, 255: the lower half's; shares of the
    two neighbours between), from the bones of the card corner nearest to it (TAIL), never less towards the tip of a strand; and which strands are
    in the ponytail"""
    m = her.meshes["hair"]; _, j = cKDTree(posed_cards).query(hv)
    w = np.zeros((len(hv), 3))
    for k, names in enumerate(TAIL):
        for n in names:
            i = her.idx(n)
            w[:, k] += ((m["b"][j] == i) * m["w"][j]).sum(1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    v = np.where(w[:, 2] > w[:, 0], 128 + 127 * w[:, 2] / np.maximum(w[:, 1] + w[:, 2], 1e-9), 128 * w[:, 1] / np.maximum(w[:, 0] + w[:, 1], 1e-9))
    sid = hx & 0xFFFF; tail = np.zeros(len(hv), bool)
    for q in np.unique(sid):
        c = np.flatnonzero(sid == q); c = c[np.argsort(hu[c, 1], kind="stable")]
        a = np.maximum.accumulate(v[c])
        a = np.convolve(np.r_[a[:2], a, a[-2:]], np.ones(5) / 5, "valid")                   # both corners of a step, and the steps around
        v[c] = np.maximum.accumulate(a)
        tail[c] = v[c].max() > 16
    return np.clip(np.round(v), 0, 255).astype(np.uint32), tail


def body(out, name="her"):
    """her as a walker: body (bending), head (rigid) and ponytail (bending on its own bones) in the resting pose, as walkers.body makes one of the
    crowd"""
    her = people_her.Her()
    R, P, M = rest_pose(her)
    her.pose = lambda: M                                                       # people_her.mesh and .hair pose her with this
    people_her.LIGHT, people_her.BODY_MOST, people_her.LIGHT_HAIR = True, 10 ** 9, HAIR
    V, N, U, F, T, mats = people_her.mesh(her, out)
    L = her.label
    F, T = slimmed(V, F, T, L)
    posed = her.skinned()
    # every corner's weights: those of the corner of girl.bin it is (the same place in the same mesh; the iris and the cornea lie within a millimetre)
    key = np.array([source(t, L) for t in T])
    Wv = np.zeros((len(V), len(W.NAMES))); found = np.zeros(len(V), bool); far = 0.
    for k in ("skin", "eyes", "hair", "cloth", "tear"):
        c = np.unique(F[key == k])
        if not len(c):
            continue
        d, i = cKDTree(posed[k][0]).query(V[c])
        Wv[c] = weights(her, her.meshes[k])[i]; found[c] = True; far = max(far, float(d.max()))
    used = np.unique(F); assert found[used].all()
    J = joints(her, P)
    head = np.isin(key, ("eyes", "hair", "tear")) | (Wv[F, W.HEAD].mean(1) > .5)
    fb, fh = F[~head], F[head]
    edge = np.intersect1d(np.unique(fb), np.unique(fh))
    Wv[edge] = 0; Wv[edge, W.HEAD] = 1
    # her hair as strands: those of the ponytail a mesh of their own, the rest part of the head; their corner words are the hair's
    (_, (hv, hn, hu, hf, hx, info)), = people_her.hair(her)
    down, tail = tail_words(her, posed["hair"][0], hv, hu, hx.astype(np.uint32))
    colour = dict(people_her.HAIR, name=f"{L} hair", base=[round(float(c), 4) for c in her.hair_colour])
    meshes = []
    for which, ff, tt in (("body", fb, T[~head]), ("head", fh, T[head])):
        u_, inv = np.unique(ff, return_inverse=True); lf = inv.reshape(-1, 3)
        names = sorted(set(tt.tolist()))
        m = dict(name=f"{name} {which}", v=V[u_], n=N[u_], u=U[u_], f=lf, mats=np.array([names.index(x) for x in tt]), edge=np.isin(u_, edge),
                 materials=[staged(mats, x) for x in names])
        if which == "body":
            w = Wv[u_]; top = np.argsort(-w, 1)[:, :3]; tw = np.take_along_axis(w, top, 1); tw /= tw.sum(1, keepdims=True)
            a = np.round(tw[:, 0] * 127).astype(np.int64); b = np.minimum(np.round(tw[:, 1] * 127).astype(np.int64), 127 - a)
            m["x"] = (top[:, 0] | top[:, 1] << 6 | top[:, 2] << 12 | a << 18 | b << 25).astype(np.uint32)
            m["W"] = w
        else:
            keep = ~tail[hf[:, 0]]; c, inv = np.unique(hf[keep], return_inverse=True); n0 = len(m["v"])
            m.update(v=np.vstack([m["v"], hv[c]]), n=np.vstack([m["n"], hn[c]]), u=np.vstack([m["u"], hu[c]]), f=np.vstack([m["f"], inv.reshape(-1, 3) + n0]),
                     mats=np.r_[m["mats"], np.full(int(keep.sum()), len(m["materials"]))], x=np.r_[np.zeros(n0, np.uint32), hx[c].astype(np.uint32)])
            m["materials"].append(colour)
        meshes.append(m)
    # the ponytail: the hair's word in bits 0 to 23, how far down in 24 to 31
    sel = tail[hf[:, 0]]; c, inv = np.unique(hf[sel], return_inverse=True)
    meshes.append(dict(name=f"{name} tail", v=hv[c], n=hn[c], u=hu[c], f=inv.reshape(-1, 3), mats=np.zeros(int(sel.sum()), int), materials=[colour],
                       x=(hx[c].astype(np.uint32) & 0xFFFFFF) | (down[c] << 24), down=down[c], edge=np.zeros(len(c), bool)))
    # the ponytail a little further from her back than it was made (the clothes, as she stands): turned back about its upper joint, as far as its
    # bones take it, until it hangs CLEAR from them at the nearest
    tm = meshes[-1]; cl = cKDTree(V[np.unique(F[key == "cloth"])]); o = J[W.BI["tail1"]]; share = np.minimum(tm["down"] / 128., 1)[:, None]
    below = tm["v"][:, 1] < o[1] - .03; v0 = tm["v"].copy(); n0 = tm["n"].copy()
    for deg in np.arange(0, 25.1, .5):
        Rx = people_her.matrix(people_her.about([1, 0, 0], deg))                # below the joint: towards -z, behind her
        v = v0 + share * ((v0 - o) @ Rx.T + o - v0)
        clear = cl.query(v[below])[0]
        if clear.min() >= CLEAR:
            break
    tm["v"] = v; tm["n"] = n0 + share * (n0 @ Rx.T - n0); tm["n"] /= np.linalg.norm(tm["n"], axis=1, keepdims=True); her.tail_back = deg
    J[W.BI["tail2"]] = o + Rx @ (J[W.BI["tail2"]] - o)                         # its lower joint goes with it
    tip = tm["v"][np.argmin(tm["v"][:, 1])]
    print(f"  the ponytail turned back {deg:.1f} degrees: {clear.min() * 1e3:.0f} mm from her clothes at the nearest, {np.median(clear) * 1e3:.0f} mm in the middle", flush=True)
    print(f"  her rest: hands twisted {her.twist['L']:.0f} and {her.twist['R']:.0f} degrees about the forearm; corners found within {far * 1e3:.2f} mm; "
          f"hair {info}; {int(tail.sum())} of {len(hv)} hair corners in the ponytail", flush=True)
    return dict(name=name, body=None, J=J, hip=float(J[0, 1]), meshes=meshes, walk="her_walk", her=her, M=M, P=P, tip=tip)


# ---------------------------------------------------------------- clips

# the ponytail as a hanging thing (per kilogram): springs towards where it hangs at rest with the head (HEAD_K) and as gravity would have it,
# the head only turned about the up (DOWN_K), damping against the way its place at rest goes (DAMP), air against the way she goes (AIR); kept 1 cm
# off her back
HEAD_K, DOWN_K, DAMP, AIR, STEP = 120., 90., 5., 1.6, 1 / 240


def swing(c, J, tip, back):
    """the ponytail's two bones in a clip of hers (c["local"], changed): as it would swing behind her head, worked out over six rounds of a looped
    clip and its last one kept, what it misses at the end spread over the round. tip: its end at rest; back: the farthest back her clothes reach
    behind the shoulders (in the chest's axes at rest, z)"""
    n = len(c["local"]); G, P = W.chain(c["local"], c["hips"], J); h, ch, t1, t2 = W.HEAD, W.BI["chest"], W.BI["tail1"], W.BI["tail2"]
    d1, d2 = J[t2] - J[t1], tip - J[t2]; L1, L2 = np.linalg.norm(d1), np.linalg.norm(d2)
    v_air = np.array([0, 0, -c["metres"] / c["seconds"]])                      # the clip walks on the spot: the air comes from the front
    sub = max(1, int(round(c["seconds"] / n / STEP))); dt = c["seconds"] / n / sub
    def at(k, u):                                                             # head and chest between frames k and k + 1
        k1 = (k + 1) % n
        q = W.slerp(G[k, [h, ch]], G[k1, [h, ch]], np.full((2, 1), u)); p = P[k, [h, ch]] * (1 - u) + P[k1, [h, ch]] * u
        return q, p
    def targets(q, p):
        A = p[0] + W.qrot(q[0], J[t1] - J[h])
        yaw = q[0] * [0, 1, 0, 1]; yaw /= np.linalg.norm(yaw)                  # the head's turn about the up alone
        a1, b1 = A + W.qrot(q[0], d1), A + W.qrot(yaw, d1)
        return A, (a1, b1), (W.qrot(q[0], d1 + d2) + A, W.qrot(yaw, d1 + d2) + A)
    q, p = at(0, 0.); A, (a1, b1), (a2, b2) = targets(q, p)
    x = np.array([(a1 + b1) / 2, (a2 + b2) / 2]); v = np.zeros((2, 3)); last = np.array([(a1 + b1) / 2, (a2 + b2) / 2])
    rounds, keep = 6, np.zeros((n, 2, 3))
    for r in range(rounds):
        for k in range(n):
            if r == rounds - 1:
                keep[k] = x - targets(*at(k, 0.))[0]                              # against the upper joint
            for s in range(sub):
                q, p = at(k, s / sub); A, (a1, b1), (a2, b2) = targets(q, p)
                goal = np.array([HEAD_K * a1 + DOWN_K * b1, HEAD_K * a2 + DOWN_K * b2]) / (HEAD_K + DOWN_K)
                gv = (goal - last) / dt; last = goal
                acc = (HEAD_K + DOWN_K) * (goal - x) - DAMP * (v - gv) + AIR * (v_air - v)
                v = v + acc * dt; xn = x + v * dt
                # the lengths of the two pieces, and her back
                xn[0] = A + (xn[0] - A) * L1 / np.linalg.norm(xn[0] - A); xn[1] = xn[0] + (xn[1] - xn[0]) * L2 / np.linalg.norm(xn[1] - xn[0])
                for i in (0, 1):
                    loc = W.qrot(W.qconj(q[1]), xn[i] - p[1]) + J[ch]
                    if loc[2] > back - .01 and loc[1] < J[h][1]:
                        loc[2] = back - .01; xn[i] = W.qrot(q[1], loc - J[ch]) + p[1]
                v = (xn - x) / dt; x = xn
    # closed: what the round after would begin with against what this one began with, spread over the round
    miss = (x - targets(*at(0, 0.))[0]) - keep[0]; keep -= miss[None] * (np.arange(n) / n)[:, None, None]
    loc = c["local"]
    from mh import between
    for k in range(n):
        Rh = W.qmat(G[k, h]); A = P[k, h] + Rh @ (J[t1] - J[h])
        R1 = between(Rh @ d1, keep[k, 0]) @ Rh; m1 = keep[k, 0]
        R2 = between(R1 @ d2, keep[k, 1] - m1) @ R1
        q1, q2 = W.quat(R1[None])[0], W.quat(R2[None])[0]
        loc[k, t1] = W.qmul(W.qconj(G[k, h]), q1); loc[k, t2] = W.qmul(W.qconj(q1), q2)
    loc[:, [t1, t2]] /= np.linalg.norm(loc[:, [t1, t2]], axis=-1, keepdims=True)
    loc[:, [t1, t2]] *= np.where(loc[:, [t1, t2], 3:] < 0, -1, 1)
    ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return dict(miss_mm=round(float(np.linalg.norm(miss, axis=1).max()) * 1e3, 1),
                swing_deg=round(float(max(ang(W.qmat(loc[k, t1])) for k in range(n))), 1))


def steady(c, J, k):
    """the head nods and tips less: its turn in the world taken a share k of the way to the mean of the clip (c["local"], changed)"""
    G, _ = W.chain(c["local"], c["hips"], J); h = G[:, W.HEAD]
    h = h * np.sign((h * h[:1]).sum(-1, keepdims=True)); m = h.mean(0); m /= np.linalg.norm(m)
    want = W.slerp(h, np.broadcast_to(m, h.shape), np.full((len(h), 1), k))
    loc = W.qmul(W.qconj(G[:, W.PARENT[W.HEAD]]), want); loc /= np.linalg.norm(loc, axis=-1, keepdims=True)
    c["local"][:, W.HEAD] = loc * np.where(loc[:, 3:] < 0, -1, 1)


def gait(c, J):
    """what a clip does, in numbers to hold against what is asked: how far hips and chest turn about the up (and against each other), how much the
    head nods and tips, how far the elbows are bent, how far the upper arms swing"""
    G, P = W.chain(c["local"], c["hips"], J)
    def yaw(b):
        f = W.qrot(G[:, b], np.broadcast_to([0, 0, 1.], (len(G), 3))); return np.degrees(np.unwrap(np.arctan2(f[:, 0], f[:, 2])))
    def pitch_roll(b):
        f = W.qrot(G[:, b], np.broadcast_to([0, 0, 1.], (len(G), 3))); r = W.qrot(G[:, b], np.broadcast_to([1., 0, 0], (len(G), 3)))
        return np.degrees(np.arcsin(-f[:, 1])), np.degrees(np.arcsin(r[:, 1]))
    hy, cy = yaw(W.BI["hips"]), yaw(W.BI["chest"]); hp, hr = pitch_roll(W.HEAD)
    elbow = {}; swing_ = {}
    for s in "LR":
        u = P[:, W.BI["farm" + s]] - P[:, W.BI["uarm" + s]]; f = P[:, W.BI["hand" + s]] - P[:, W.BI["farm" + s]]
        e = np.degrees(np.arccos(np.clip((u * f).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(f, axis=1), -1, 1)))
        a = np.degrees(np.arctan2(u[:, 2], -u[:, 1])); elbow[s] = (round(float(e.min())), round(float(e.max()))); swing_[s] = (round(float(a.min())), round(float(a.max())))
    corr = float(np.corrcoef(hy - hy.mean(), cy - cy.mean())[0, 1]) if np.ptp(hy) > 1e-6 and np.ptp(cy) > 1e-6 else 0.
    return dict(hips_yaw=round(float(np.ptp(hy)), 1), chest_yaw=round(float(np.ptp(cy)), 1), together=round(corr, 2),
                head_nod=round(float(np.ptp(hp)), 1), head_tip=round(float(np.ptp(hr)), 1), head_pitch=round(float(hp.mean()), 1), elbow=elbow, upper_arm_fore_aft=swing_)


class Shape:
    """her joints as blender/people/moves.py's lay wants a body: J by the crowd's names (and the fingers it reaches with), wide"""
    def __init__(self, J):
        g = lambda n: J[W.BI[n]]
        self.J = {n: g(n) for n in ("hips", "spine", "chest", "neck", "head")}
        for s in "LR":
            for n in ("clav", "uarm", "farm", "hand", "thigh", "shin", "foot", "toe"):
                self.J[n + s] = g(n + s)
        self.J["bag"], self.J["spare"] = g("bag"), g("spare"); self.J["tail"] = g("head") + [0, .06, -.10]
        self.wide = 0.


# what each clip of hers is made of: source, cycles to take, lay's arguments, how far the hands close (0: as they hang, 1: a loose fist), how much
# of the head's nodding and tipping is taken out (steady). Chosen by the numbers of gait() among CMU's walks and runs: the pelvis and the chest turn
# against each other, the elbows bent and swinging from the shoulder (39_12, the game's walk, bends the elbows to 65 degrees and back each step;
# 35_17 and 35_22 turn pelvis and chest the same way)
RECIPES = {
    "her_walk": dict(src="cmu/07_01", cyc=dict(many=3, straight=15), lay=dict(), close=.1, steady=.5),
    "her_jog": dict(src="cmu/02_03", cyc=dict(least=.4, many=3, straight=20, half=True), landed=True, lay=dict(run=True, apart=.035, wide=2), close=.45, steady=.5),
    # the take's left step is the even one (its right one reaches far and sinks): both steps from it, a little quicker, the body over the
    # foot that comes down (hips 7 cm further ahead, the trunk 7 degrees forward) and rising and sinking 8 to 9 cm
    "her_sprint": dict(src="cmu/104_37", cyc=dict(least=.3, many=3, straight=25), step="L", faster=1.08, landed=True, ahead=.07, bob=1.25,
                       lay=dict(run=True, apart=.03, wide=3, lean=7), close=.7, steady=.5),
    "her_stand": dict(src="Neutral_ID", stand=12, lay=dict(feet=dict(L=(-.115, .02, 12), R=(.11, -.02, 14))), sway=(1, .036), close=.0),
}


def one_step(M, keep):
    """a running cycle from one of its two steps: `keep` (L or R) is the step that stays, the other is it mirrored (left and right change
    places, x turns over), so that a take with one long and one short step runs evenly. A cycle of moves.cycles runs from the left foot
    farthest ahead to the right one (the first half, the left step) and on to the left again; the miss where the halves meet is spread over each"""
    n = len(M["@hips"]); h = n // 2
    sw = lambda k: k[:-1] + {"L": "R", "R": "L"}[k[-1]] if k[-1] in "LR" else k
    quat = lambda k: k[0] != "@"
    mir = lambda k, a: a * ([1, -1, -1, 1] if quat(k) else [-1, 1, 1])
    def part(k, first):                                                       # the half from M with its end, h + 1 moments
        a = M[k]; a = np.vstack([a, a[:1]]); q = a[:h + 1] if first else a[h:]
        if quat(k):
            q = q * np.sign((q * q[:1]).sum(-1, keepdims=True))
        return q
    out = dict(M); arrays = [k for k in M if isinstance(M[k], np.ndarray) and M[k].shape[:1] == (n,)]
    first = keep == "L"
    for k in arrays:
        own, other = part(k, first), mir(k, part(sw(k), first))             # the kept step for this bone, and the mirrored step of its twin
        A, B = (own, other) if first else (other, own)                        # A runs 0..h, B runs h..n
        if quat(k):
            B = B * np.sign((B[:1] * A[-1:]).sum(-1, keepdims=True))
        w = np.linspace(0, 1, h + 1)[:, None]
        if first:                                                             # A stays; B ends where A begins
            end = A[:1] * (np.sign((A[:1] * B[-1:]).sum()) if quat(k) else 1)
            B = B + (end - B[-1:]) * w + (A[-1:] - B[:1]) * (1 - w)
        else:                                                                 # B stays; A begins where B ends and ends where B begins
            end = B[-1:] * (np.sign((B[-1:] * A[:1]).sum()) if quat(k) else 1)
            A = A + (end - A[:1]) * (1 - w) + (B[:1] - A[-1:]) * w
        q = np.vstack([A[:h], B[:h]])
        if quat(k):
            q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        out[k] = q
    half = M["first"] if first else M["secs"] - M["first"]
    out["speed"] = M["speed"]; out["secs"] = 2 * half; out["first"] = half
    print(f"   one step: the {keep} one, {half:.3f} s of {M['secs']:.3f} s, the cycle now {2 * half:.3f} s")
    return out


def clips(J, tip, back, only=None):
    """her clips, as walkers.Source.clip gives the crowd's: name -> dict(local, hips, seconds, metres, loop)"""
    import moves as mv
    B = Shape(J); out = {}
    for name, r in RECIPES.items():
        if only and name not in only:
            continue
        c = mv.Clip(r["src"])
        if "stand" in r:
            M = mv.standing(c, r["stand"]); n = len(M["@hips"])
            sh = mv.sway(M, n, *r.get("sway", (1, .036)))
            A, meta = mv.lay(B, M, False, B.wide, shift=sh, **r["lay"])
            A = A[::2]                                                                   # four moments a second are enough for standing
        else:
            M = mv.cycles(c, **r["cyc"])
            if r.get("step"):
                M = one_step(M, r["step"])
            if r.get("faster"):                                                          # the same steps, quicker (a sprint has a higher cadence)
                M = dict(M); M["secs"] /= r["faster"]; M["speed"] *= r["faster"]
            if r.get("landed"):
                M = mv.landed(M)
            if r.get("ahead") or r.get("bob"):                                           # the hips further over the feet, or rising and sinking more
                leg = np.linalg.norm(B.J["shinL"] - B.J["thighL"]) + np.linalg.norm(B.J["footL"] - B.J["shinL"]); M = dict(M)
                for b in ("@hips", "@thighL", "@thighR"):
                    a = M[b].copy(); a[:, 2] += r.get("ahead", 0) * M["leg"] / leg; y = a[:, 1]; a[:, 1] = y.mean() + (y - y.mean()) * r.get("bob", 1); M[b] = a
            k = dict(r["lay"]); wide = k.pop("wide", 0)
            A, meta = mv.lay(B, M, True, B.wide + wide, **k)
        c = out[name] = W.from_matrices(A, J, meta["stride"], meta["seconds"], loop=True, close=r["close"])
        if r.get("steady"):
            steady(c, J, r["steady"])
        sw = swing(c, J, tip, back)
        print(f"  {name}: from {r['src']}, {len(A)} moments, {meta['seconds']:.3f} s, {meta['stride']:.3f} m a cycle; ponytail {sw}; {gait(c, J)}", flush=True)
    return out

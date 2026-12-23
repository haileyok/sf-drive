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
import os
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
# on the head every 25th strand, 12.5 times a hair's width (1.5 mm at the root), laid flat on it (`flat`: share of the ribbon's turn taken away), and
# lifted off it in the middle of their length by up to `volume` metres (each strand a share of it of its own), so that the hair has some body and is
# not painted on
HEAD_HAIR = dict(every=25, widen=12.5, flat=.7, volume=.002)
# the ponytail thicker than the rest: every 10th of its strands, 12 times as wide and up to twice that in its middle (`full`), each cut short by
# up to 45 % at random so that its end thins out, drawn together towards its middle line below the tie (`together`)
TAIL_HAIR = dict(every=10, widen=12.0, cut=.45, full=1.0, together=.4)
# the hairline (where strands are rooted within `band` of skin with no hair on it): short strands besides (one for every `every` rooted there, `length`
# metres, `widen` times a hair's width), grown along the skin from such a root the way the hair nearby runs, `over` metres off it at the root and at
# the end, in steps of `step`, bending a little (`bend`, degrees a step at most)
EDGE = dict(band=.012, every=5, widen=6.0, length=(.012, .036), over=(.0003, .0022), step=.004, bend=3.)
# loose hairs: some from the hairline over the forehead and from the top of the head that stand off the rest (`lift`: metres off at their end), thin;
# and `nape` more from the lowest hair at the back of the head, short, standing off the neck
FLY = dict(count=90, widen=3.0, length=(.035, .10), lift=(.004, .018), nape=50, nape_length=(.015, .045))
# under the strands a layer the colour of her hair (CAP), on the scalp where hair grows: what one sees between strands is hair, not skin. Hair grows
# where a root is within `reach` metres, and on bare patches amid it of no more than `island` m² with roots round them within `round` (not on specks
# of `speck` m² by themselves), that smoothed `soft` metres wide; the layer begins where it is `edge`, `low` metres off the skin, and rises to `high`
# where it is whole (above the strands' roots, below where they lie); the triangles its edge crosses split once if longer than `fine`; about `most`
# triangles; its strands' word: number CAP_ID, lightness `light` (darker: the hair below lies in the shade of that above)
CAP = dict(reach=.004, island=25e-4, round=.035, speck=2e-4, soft=.005, edge=.5, fine=.004, low=.00015, high=.0008, most=3200, light=.15)
CAP_ID = 0xFFFE
# SF_HAIR=coarse: a coarser form to try against the glitter of her hair while she moves. The live picture traces some 0.4 of 1440 lines, so where the
# camera usually is (2.5 to 3 m) a traced pixel is about 4 mm; the strands above are 1.5 mm at the root and 0.5 mm at the tip on the head, 1.5 and 0.5 in
# the ponytail, 0.7 and 0.4 along the hairline and the loose ones: half a pixel to a tenth, so each ray hits or misses them by chance from frame to frame.
# Coarse: about a quarter of the strands, three to four times as wide (7 mm at the root, 2.4 at the tip: two pixels to half of one), no hairline strands
# and no loose hairs; the strands' own detail would have to come from their pictures.
if os.environ.get("SF_HAIR") == "coarse":
    HEAD_HAIR.update(every=140, widen=60.0, flat=.8, volume=0.); TAIL_HAIR.update(every=40, widen=36.0, full=.7, together=.6); EDGE.update(on=False); FLY.update(count=0, nape=0)
    CAP.update(on=False)
# her hair's colour: a natural copper red, strands from auburn (base) to strawberry blond (light), roots darker, the highlight broad and soft
HAIR_COLOUR = dict(base=[.26, .08, .03], light=[.55, .27, .12], root=.30, rough=.40, tilt=.30)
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


def ribbon_shape(v, n, u, middle, flat, tail):
    """people_hair's ribbons (two corners a point, a strand's points one after the other, uv.y 0 at its root) changed: turned towards lying flat on the
    head (flat: share), and for the ponytail wider in the middle of its length (TAIL_HAIR full) and drawn together below the tie (TAIL_HAIR together)"""
    L, R = v[0::2], v[1::2]; mid, half = (L + R) / 2, (R - L) / 2; w = np.linalg.norm(half, axis=1, keepdims=True); side = half / np.maximum(w, 1e-12)
    s = u[0::2, 1]; start = s == 0; end = np.r_[start[1:], True]
    prv = np.where(start[:, None], mid, np.roll(mid, 1, 0)); nxt = np.where(end[:, None], mid, np.roll(mid, -1, 0)); g = nxt - prv; g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    out = mid - middle; out /= np.linalg.norm(out, axis=1, keepdims=True)
    if flat > 0:
        sf = np.cross(g, out); sf /= np.maximum(np.linalg.norm(sf, axis=1, keepdims=True), 1e-12); sf *= np.sign((sf * side).sum(1, keepdims=True) + 1e-9)
        side = side * (1 - flat) + sf * flat; side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    if tail:
        w = w * (1 + TAIL_HAIR["full"] * np.sin(np.pi * np.clip(s / .9, 0, 1))[:, None] ** 1.2)
        # its middle line: where its strands are at each height, smoothed; below the tie (8 cm under the top of the ponytail) they come closer to it
        top = mid[:, 1].max(); bins = np.round((top - mid[:, 1]) / .02).astype(int); line = np.zeros((bins.max() + 1, 3))
        for b in range(len(line)):
            k = bins == b; line[b] = mid[k].mean(0) if k.any() else line[b - 1]
        line = np.array([line[max(0, b - 2):b + 3].mean(0) for b in range(len(line))]); c = line[bins]
        k = np.clip((top - mid[:, 1] - .08) / .10, 0, 1)[:, None] * (1 - TAIL_HAIR["together"]); c[:, 1] = mid[:, 1]
        mid = mid + (c - mid) * k
    nrm = np.cross(side, g); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12); nrm *= np.sign((nrm * n[0::2]).sum(1, keepdims=True) + 1e-9)
    v2 = np.empty_like(v); v2[0::2], v2[1::2] = mid - side * w, mid + side * w
    return v2, np.repeat(nrm, 2, 0)


def cap(her, posed, hv, hu, roots):
    """the layer under her strands (CAP): the skin where hair grows (roots: where strands leave the skin), cut where the share of hair is
    CAP["edge"] along a smooth line (not along the triangles), off the skin by CAP["low"] at that edge rising
    to CAP["high"] where it is whole; the triangles that line crosses a step finer, those within thinned, about CAP["most"] triangles in all. Every triangle has
    corners of its own, its uv laid so that v runs the way the strands nearby run (hv, hu: their ribbons; the family `hair` shines across that way)
    and stays near 0.3 (a little way from the root). Returns positions, normals, uv, triangles, words"""
    import people_mesh
    P, N = posed["skin"]; f = her.meshes["skin"]["f"]
    # where hair grows: a corner with a root within CAP["reach"]; a bare patch amid it too (no more than CAP["island"] square metres, with roots
    # round it on 7 of 8 sides within CAP["round"]: not an eye, an ear or the neck), as roots are sparse where the hair began on cards of an outer
    # layer. That as 1 or 0 at each corner, smoothed in space (CAP["soft"] wide, weighted by the corners' areas), so that the line where the layer
    # ends is smooth though the corners are not
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    RT = cKDTree(roots); n = len(P); hairy = RT.query_ball_point(P, CAP["reach"], return_length=True) > 0; bare = ~hairy
    ar = np.linalg.norm(np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]), axis=1) / 6; A = np.bincount(f.ravel(), np.repeat(ar, 3), n)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); eb = e[bare[e[:, 0]] & bare[e[:, 1]]]
    _, lab = cg.connected_components(sp.coo_matrix((np.ones(len(eb)), (eb[:, 0], eb[:, 1])), shape=(n, n)), directed=False)
    area = np.bincount(lab[bare], A[bare], minlength=lab.max() + 1)
    for L in np.flatnonzero((area > 0) & (area <= CAP["island"])):
        m = bare & (lab == L); c = (P[m] * A[m, None]).sum(0) / A[m].sum(); nn = N[m].sum(0); nn /= max(np.linalg.norm(nn), 1e-12)
        t1 = np.cross(nn, [0., 1., 0.] if abs(nn[1]) < .9 else [1., 0., 0.]); t1 /= np.linalg.norm(t1); t2 = np.cross(nn, t1)
        r = roots[RT.query_ball_point(c, CAP["round"])] - c
        if len(r) and len(np.unique((np.arctan2(r @ t2, r @ t1) / (np.pi / 4)).astype(int) % 8)) >= 7:
            hairy |= m
    # and not on a speck of no more than CAP["speck"] square metres off by itself (a root or two below the ear)
    eh = e[hairy[e[:, 0]] & hairy[e[:, 1]]]
    _, lab = cg.connected_components(sp.coo_matrix((np.ones(len(eh)), (eh[:, 0], eh[:, 1])), shape=(n, n)), directed=False)
    area = np.bincount(lab[hairy], A[hairy], minlength=lab.max() + 1); hairy &= area[lab] > CAP["speck"]
    used = np.unique(f); PU, IU, AU = P[used], hairy[used].astype(float), A[used]; TU = cKDTree(PU); sig = CAP["soft"]
    def grows(Q):
        out = np.empty(len(Q))
        for i, js in enumerate(TU.query_ball_point(Q, 2.5 * sig)):
            if not js:
                out[i] = IU[TU.query(Q[i])[1]]; continue
            w = AU[js] * np.exp(-(np.linalg.norm(PU[js] - Q[i], axis=1) / sig) ** 2); out[i] = (w * IU[js]).sum() / max(w.sum(), 1e-20)
        return out
    db = grows(P)
    tau = CAP["edge"]
    f = f[(db[f] >= tau).any(1)]
    # the triangles the line crosses a step finer, the share of hair at their new corners worked out anew where it may cross (not halfway between),
    # halfway between where both ends are within (so that they meet the whole triangles beside them)
    cross = (db[f] < tau).any(1); inner = f[~cross]
    long_ = np.max([np.linalg.norm(P[f[:, i]] - P[f[:, (i + 1) % 3]], axis=1) for i in range(3)], 0) > CAP["fine"]
    plain = f[cross & ~long_]; edge = cross & long_
    fe = f[edge]; a, b, c_ = P[fe[:, 0]], P[fe[:, 1]], P[fe[:, 2]]; na, nb, nc = N[fe[:, 0]], N[fe[:, 1]], N[fe[:, 2]]
    ab, bc, ca = (a + b) / 2, (b + c_) / 2, (c_ + a) / 2; nab, nbc, nca = (na + nb) / 2, (nb + nc) / 2, (nc + na) / 2
    da, dbb, dc = db[fe[:, 0]], db[fe[:, 1]], db[fe[:, 2]]
    mid_d = lambda q, d0, d1: np.where((d0 >= tau) & (d1 >= tau), (d0 + d1) / 2, grows(q))
    dab, dbc, dca = mid_d(ab, da, dbb), mid_d(bc, dbb, dc), mid_d(ca, dc, da)
    T = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c_), (ab, bc, ca))])
    Tn = np.concatenate([np.stack(t, 1) for t in ((na, nab, nca), (nab, nb, nbc), (nca, nbc, nc), (nab, nbc, nca))])
    Td = np.concatenate([np.stack(t, 1) for t in ((da, dab, dca), (dab, dbb, dbc), (dca, dbc, dc), (dab, dbc, dca))])
    T, Tn, Td = np.concatenate([T, P[plain]]), np.concatenate([Tn, N[plain]]), np.concatenate([Td, db[plain]])
    keep = (Td >= tau).any(1); T, Tn, Td = T[keep], Tn[keep], Td[keep]
    # those within, thinned to what is left of about CAP["most"] (their border, which they share with the finer ones, stays where it is)
    near = int((Td >= tau).all(1).sum() + 2 * ((Td >= tau).sum(1) == 2).sum() + ((Td >= tau).sum(1) == 1).sum())
    if len(inner) > 64:
        inner, _ = people_mesh.slim(inner, np.zeros(len(inner), int), max(CAP["most"] - near, 64), P)
    T, Tn, Td = np.concatenate([T, P[inner]]), np.concatenate([Tn, N[inner]]), np.concatenate([Td, db[inner]])
    # cut along the share tau: each triangle's corners of its own, those outside moved onto the line
    out_t, out_n, out_d = [], [], []
    for k in range(4):
        ins = Td >= tau; cnt = ins.sum(1)
        if k == 0:
            keep = cnt == 3; out_t.append(T[keep]); out_n.append(Tn[keep]); out_d.append(Td[keep]); continue
        sel = cnt == k if k < 3 else np.zeros(len(T), bool)
        if k == 3 or not sel.any():
            continue
        t, n_, d = T[sel], Tn[sel], Td[sel]; i_ = ins[sel]
        o = np.argsort(~i_, axis=1, kind="stable"); r = np.arange(len(t))[:, None]      # inside corners first
        t, n_, d = t[r, o], n_[r, o], d[r, o]
        cut = lambda a, b: np.clip((tau - d[:, a]) / np.where(np.abs(d[:, b] - d[:, a]) > 1e-12, d[:, b] - d[:, a], 1e-12), 0, 1)[:, None]
        lerp = lambda X, a, b, w: X[:, a] + (X[:, b] - X[:, a]) * w
        if k == 1:                                                              # one inside: a smaller triangle
            w1, w2 = cut(0, 1), cut(0, 2)
            out_t.append(np.stack([t[:, 0], lerp(t, 0, 1, w1), lerp(t, 0, 2, w2)], 1)); out_n.append(np.stack([n_[:, 0], lerp(n_, 0, 1, w1), lerp(n_, 0, 2, w2)], 1))
            out_d.append(np.stack([d[:, 0], np.full(len(t), tau), np.full(len(t), tau)], 1))
        else:                                                                   # two inside: a quad, two triangles
            w0, w1 = cut(0, 2), cut(1, 2); a0, a1 = lerp(t, 0, 2, w0), lerp(t, 1, 2, w1); m0, m1 = lerp(n_, 0, 2, w0), lerp(n_, 1, 2, w1); tt = np.full(len(t), tau)
            out_t += [np.stack([t[:, 0], t[:, 1], a1], 1), np.stack([t[:, 0], a1, a0], 1)]; out_n += [np.stack([n_[:, 0], n_[:, 1], m1], 1), np.stack([n_[:, 0], m1, m0], 1)]
            out_d += [np.stack([d[:, 0], d[:, 1], tt], 1), np.stack([d[:, 0], tt, tt], 1)]
    T, Tn, Td = np.concatenate(out_t), np.concatenate(out_n), np.concatenate(out_d)
    Tn /= np.maximum(np.linalg.norm(Tn, axis=2, keepdims=True), 1e-12)
    k = np.clip((Td - tau) / (1 - tau), 0, 1); T = T + Tn * (CAP["low"] + (CAP["high"] - CAP["low"]) * k * k * (3 - 2 * k))[..., None]
    mid = (hv[0::2] + hv[1::2]) / 2; s_ = hu[0::2, 1]; start = s_ == 0; end = np.r_[start[1:], True]
    g = np.where(end[:, None], mid, np.roll(mid, -1, 0)) - np.where(start[:, None], mid, np.roll(mid, 1, 0)); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n *= np.sign((n * Tn.sum(1)).sum(1, keepdims=True) + 1e-12)
    d, h = cKDTree(mid).query(c, k=12); flow = (g[h] / np.maximum(d, .002)[..., None]).sum(1); flow -= n * (flow * n).sum(1, keepdims=True)
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-12); side = np.cross(n, flow)
    rel = T - c[:, None]; L = np.maximum(np.linalg.norm(rel, axis=2).max(1), 1e-6)[:, None]
    U = np.stack([.5 + .02 * (rel * side[:, None]).sum(2) / L, .3 + .02 * (rel * flow[:, None]).sum(2) / L], 2).reshape(-1, 2)
    V = T.reshape(-1, 3); Nn = Tn.reshape(-1, 3); F = np.arange(len(V)).reshape(-1, 3)
    X = np.full(len(V), CAP_ID | (int(round(CAP["light"] * 255)) << 16), np.uint32)
    return V, Nn, U, F, X


def hairline(her, posed, hv, hu, roots, rg):
    """short strands along the skin from each root (EDGE): ribbons as people_hair makes them (positions, normals, uv, triangles, number of each corner's
    strand). Which way: the way the head's strands (hv, hu: their ribbons) run near the root, along the skin"""
    import people_hair
    P, N = posed["skin"]; f = her.meshes["skin"]["f"]; top = her.at[her.idx("neck")][1] + .03; f = f[(P[f][:, :, 1] > top).all(1)]
    a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]; area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    k = rg.choice(len(f), 250000, p=area / area.sum()); r1, r2 = rg.uniform(0, 1, (2, len(k))); su = np.sqrt(r1); w = np.stack([1 - su, su * (1 - r2), su * r2], 1)
    sp = (P[f[k]] * w[:, :, None]).sum(1); sn = (N[f[k]] * w[:, :, None]).sum(1); sn /= np.linalg.norm(sn, axis=1, keepdims=True); ST = cKDTree(sp)
    on = lambda q: ST.query(q)[1]
    mid = (hv[0::2] + hv[1::2]) / 2; s_ = hu[0::2, 1]; start = s_ == 0; end = np.r_[start[1:], True]
    g = np.where(end[:, None], mid, np.roll(mid, -1, 0)) - np.where(start[:, None], mid, np.roll(mid, 1, 0)); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    HT = cKDTree(mid)
    V, Nn, U, F, X, at = [], [], [], [], [], 0
    for i, r0 in enumerate(roots):
        j = on(r0); p = sp[j]; nrm = sn[j]
        d, h = HT.query(p, k=12); flow = (g[h] / np.maximum(d, .002)[:, None]).sum(0); flow -= nrm * (flow @ nrm)
        if np.linalg.norm(flow) < 1e-9:
            continue
        flow /= np.linalg.norm(flow); steps = max(3, int(rg.uniform(*EDGE["length"]) / EDGE["step"])); pts, nrms = [p + nrm * EDGE["over"][0]], [nrm]
        ang = rg.normal(0, 8); turn = rg.uniform(-EDGE["bend"], EDGE["bend"])
        for t in range(1, steps + 1):
            q_ = flow * math.cos(math.radians(ang)) + np.cross(nrm, flow) * math.sin(math.radians(ang)); ang = turn             # its first step aside, then a little bend
            j = on(pts[-1] - nrms[-1] * EDGE["over"][0] + q_ * EDGE["step"]); nrm = sn[j]; flow = q_ - nrm * (q_ @ nrm); flow /= max(np.linalg.norm(flow), 1e-9)
            over = EDGE["over"][0] + (EDGE["over"][1] - EDGE["over"][0]) * t / steps; pts.append(sp[j] + nrm * over); nrms.append(nrm)
        p, nn = np.array(pts), np.array(nrms); m = len(p); s = np.linspace(0, 1, m)
        gg = np.gradient(p, axis=0); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-12); side = np.cross(gg, nn); side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        wd = (people_hair.WIDTH[0] + (people_hair.WIDTH[1] - people_hair.WIDTH[0]) * s ** 1.5)[:, None] * .5 * EDGE["widen"]
        V.append(np.stack([p - side * wd, p + side * wd], 1).reshape(-1, 3)); Nn.append(np.repeat(nn, 2, 0))
        U.append(np.stack(np.broadcast_arrays(np.array([0., 1.])[None, :], s[:, None]), -1).reshape(-1, 2)); X.append(np.full(2 * m, i))
        q = np.arange(m - 1) * 2 + at; F.append(np.concatenate([np.stack([q, q + 1, q + 2], 1), np.stack([q + 1, q + 3, q + 2], 1)])); at += 2 * m
    return np.concatenate(V), np.concatenate(Nn), np.concatenate(U), np.concatenate(F), np.concatenate(X)


def lift_field(root, seed, wide=.025):
    """for every strand a share of HEAD_HAIR's volume, 0.3 to 1.3, smooth over where they leave the skin (neighbours within `wide` metres alike), so
    that the hair lifts in locks and not strand by strand"""
    rg = np.random.default_rng(seed + 5); c = rg.uniform(-.15, .15, (60, 3)) + np.median(root, 0); r = rg.uniform(0, 1, 60)
    d = np.linalg.norm(root[:, None] - c[None], axis=2); w = np.exp(-(d / wide) ** 2) + 1e-9
    return .3 + (w * r).sum(1) / w.sum(1)


def hair_strands(her, M, posed, seed=11):
    """her hair as walkers' strands, posed: (positions, normals, uv, triangles, words, what was checked), how far down the ponytail each corner is and
    which corners are in it. Of people_hair's full head of strands: every HAIR["every"]-th on the head, every TAIL_HAIR["every"]-th in the ponytail,
    more short ones along the hairline (EDGE) and some loose ones (FLY). A strand's lightness (bits 16..23: 0 the darkest colour, 255 the lightest):
    its lock's, its own, a few far off either way"""
    import people_hair
    rg = np.random.default_rng(seed)
    S = people_hair.strands(name=her.name)
    # all of them once, thin, to see which are in the ponytail and where each begins
    v0, n0, u0, f0, x0, _ = people_hair.ribbons(her, M, S=S, every=1, widen=1.0, along=3)
    _, t0 = tail_words(her, posed["hair"][0], v0, u0, x0.astype(np.uint32))
    sid0 = (x0 & 0xFFFF).astype(int)
    in_tail = np.zeros(len(S), bool); in_tail[sid0[t0]] = True
    first = np.flatnonzero(u0[:, 1] == 0); root = np.zeros((len(S), 3)); root[sid0[first]] = v0[first]
    sk = posed["skin"][0]; scalp = sk[sk[:, 1] > her.at[her.idx("neck")][1] + .03]
    d_skin, _ = cKDTree(scalp).query(root)
    grown = d_skin < .005                                                       # begins on the skin (not on a card of an outer layer)
    near = cKDTree(root[grown]).query_ball_point(scalp, .006, return_length=True)
    bare = scalp[near == 0]
    d_bare, _ = cKDTree(bare).query(root)
    edge = grown & ~in_tail & (d_bare < EDGE["band"])
    ids = np.arange(len(S))
    on_head = ids % HEAD_HAIR["every"] == 0
    head_ids = ids[~in_tail & on_head]
    tail_ids = ids[in_tail & (ids % TAIL_HAIR["every"] == 0)]
    top = grown & ~in_tail & (root[:, 1] > np.percentile(root[grown, 1], 85))
    high = root[:, 1] > np.percentile(root[grown, 1], 55)                    # not from round the ears: a loose hair there lies across the cheek
    pool = ids[(edge | top) & high & ~on_head & (ids % EDGE["every"] != 0)]
    fly_ids = rg.choice(pool, min(FLY["count"], len(pool)), replace=False)
    middle = scalp.mean(0)
    low = grown & ~in_tail & (root[:, 1] < np.percentile(root[grown & ~in_tail, 1], 18)) & (root[:, 2] < middle[2]) & ~on_head & ~np.isin(ids, fly_ids)
    nape_ids = rg.choice(ids[low], min(FLY["nape"], int(low.sum())), replace=False) if FLY["nape"] else np.zeros(0, int)
    # the strands themselves, in the cards' frame (z up)
    centre = np.mean([q[0][0] for q in S], 0)
    arc = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    def cut(q, length):
        p, n = q[0], q[1]; a = arc(p); k = max(3, int(np.searchsorted(a, length)) + 1)
        return (p[:k], n[:k]) + tuple(q[2:])
    def tail_cut(q):
        p = q[0]; a = arc(p); keep = a[-1] * (1 - rg.uniform(0, TAIL_HAIR["cut"]) ** 1.5)          # most nearly whole, some much shorter
        return cut(q, keep)
    def loose(q, length=FLY["length"]):
        p, n = cut(q, rg.uniform(*length))[:2]; a = arc(p); t = a / max(a[-1], 1e-6)
        out = p[-1] - centre; out /= np.linalg.norm(out); side = np.cross(out, p[-1] - p[0]); side /= max(np.linalg.norm(side), 1e-9)
        off = (out * rg.uniform(*FLY["lift"]) + side * rg.normal(0, .004)) * (t ** 1.6)[:, None]
        return (p + off, n) + tuple(q[2:])
    sets = [("head", head_ids, [S[i] for i in head_ids], HEAD_HAIR["widen"], HAIR["along"]),
            ("fly", np.r_[fly_ids, nape_ids].astype(int), [loose(S[i]) for i in fly_ids] + [loose(S[i], FLY["nape_length"]) for i in nape_ids], FLY["widen"], HAIR["along"]),
            ("tail", tail_ids, [tail_cut(S[i]) for i in tail_ids], TAIL_HAIR["widen"], HAIR["along"])]
    sets = [s for s in sets if len(s[2])]                                       # no loose hairs in the coarse form
    flat = dict(head=HEAD_HAIR["flat"], fly=0., tail=0.)
    # lightness: the lock's (the card's picture), the strand's own, now and then one much darker or lighter
    lock = np.array([q[2] for q in S]); lock = (lock - lock.mean()) / max(lock.std(), 1e-6)
    own = np.clip(.32 + .10 * lock + .11 * rg.standard_normal(len(S)), .02, .98)
    odd = rg.uniform(0, 1, len(S)); own = np.where(odd < .05, rg.uniform(.0, .12, len(S)), np.where(odd > .95, rg.uniform(.75, 1., len(S)), own))
    word = (np.maximum(np.round(own * 255), 1).astype(np.uint32) << 16)
    V, Nn, U, F, X, at, info, part = [], [], [], [], [], 0, {}, []
    for which, sel, strands, widen, along in sets:
        v, n, u, f, x, inf = people_hair.ribbons(her, M, S=strands, every=1, widen=widen, along=along)
        v, n = ribbon_shape(v, n, u, middle, flat[which], which == "tail")
        orig = sel[(x & 0xFFFF).astype(int)]                                    # the strand's number in the full head of hair
        if which == "head" and HEAD_HAIR["volume"] > 0:                         # body: off the head in the middle of their length, each its own share
            out = (v - middle) / np.maximum(np.linalg.norm(v - middle, axis=1, keepdims=True), 1e-9)
            own_v = lift_field(root, seed)[orig]
            v = v + out * (HEAD_HAIR["volume"] * own_v * np.sin(np.pi * np.clip(u[:, 1] / .85, 0, 1)) ** .7)[:, None]
        V.append(v); Nn.append(n); U.append(u); F.append(f + at); X.append(orig.astype(np.uint32) | word[orig]); part += [which] * len(v); at += len(v)
        info[which] = dict(strands=len(strands), triangles=len(f))
        if which == "head" and EDGE.get("on", True):                            # the hairline's strands go the way these run
            e_ids = ids[edge][::EDGE["every"]]
            v, n, u, f, x = hairline(her, posed, v, u, root[e_ids], rg)
            own_e = np.clip(.32 + .11 * rg.standard_normal(len(e_ids)), .02, .98)
            x = (len(S) + x).astype(np.uint32) | (np.maximum(np.round(own_e[x] * 255), 1).astype(np.uint32) << 16)
            V.append(v); Nn.append(n); U.append(u); F.append(f + at); X.append(x); part += ["edge"] * len(v); at += len(v)
            info["edge"] = dict(strands=len(e_ids), triangles=len(f))
    if CAP.get("on", True):                                                     # the layer under the strands
        pa = np.array(part); hm, hu_ = np.concatenate(V)[pa == "head"], np.concatenate(U)[pa == "head"]
        cv, cn, cu, cf, ci = cap(her, posed, hm, hu_, root[grown])
        V.append(cv); Nn.append(cn); U.append(cu); F.append(cf + at); X.append(ci); part += ["cap"] * len(cv); at += len(cv)
        info["cap"] = dict(triangles=len(cf))
    V, Nn, U, F, X = map(np.concatenate, (V, Nn, U, F, X)); part = np.array(part)
    down, _ = tail_words(her, posed["hair"][0], V, U, X)
    tail = part == "tail"; down = np.where(tail, down, 0).astype(np.uint32)
    info["ponytail_of_all"] = int(in_tail.sum()); info["hairline_of_all"] = int(edge.sum()); info["bare_scalp_corners"] = int(len(bare))
    return (V, Nn, U, F, X, info), down, tail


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
    (hv, hn, hu, hf, hx, info), down, tail = hair_strands(her, M, posed)
    hc = HAIR_COLOUR; p = list(people_her.HAIR["p"]); p[2] = hc["rough"]; p[4:7] = hc["light"]; p[7] = hc["root"]; p[8] = hc["tilt"]
    colour = dict(people_her.HAIR, name=f"{L} hair", base=hc["base"], rough=hc["rough"], p=p)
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
    loop, root = c.get("loop", True), c.get("root")
    v_air = np.array([0, 0, -c["metres"] / c["seconds"]])                      # the clip walks on the spot: the air comes from the front
    Gl = G
    if root is not None:                                                      # a clip that goes somewhere: worked out where it goes, still air
        Y = np.stack([np.zeros(n), np.sin(root[:, 2] / 2), np.zeros(n), np.cos(root[:, 2] / 2)], 1)
        G = W.qmul(np.repeat(Y[:, None], G.shape[1], 1), G); P = W.qrot(np.repeat(Y[:, None], P.shape[1], 1), P) + np.stack([root[:, 0], np.zeros(n), root[:, 1]], 1)[:, None]
        v_air = np.zeros(3)
    sub = max(1, int(round(c["seconds"] / n / STEP))); dt = c["seconds"] / n / sub
    def at(k, u):                                                             # head and chest between frames k and k + 1
        k1 = (k + 1) % n if loop else min(k + 1, n - 1)
        q = W.slerp(G[k, [h, ch]], G[k1, [h, ch]], np.full((2, 1), u)); p = P[k, [h, ch]] * (1 - u) + P[k1, [h, ch]] * u
        return q, p
    def targets(q, p):
        A = p[0] + W.qrot(q[0], J[t1] - J[h])
        yaw = q[0] * [0, 1, 0, 1]; yaw /= np.linalg.norm(yaw)                  # the head's turn about the up alone
        a1, b1 = A + W.qrot(q[0], d1), A + W.qrot(yaw, d1)
        return A, (a1, b1), (W.qrot(q[0], d1 + d2) + A, W.qrot(yaw, d1 + d2) + A)
    q, p = at(0, 0.); A, (a1, b1), (a2, b2) = targets(q, p)
    x = np.array([(a1 + b1) / 2, (a2 + b2) / 2]); v = np.zeros((2, 3)); last = np.array([(a1 + b1) / 2, (a2 + b2) / 2])
    rounds, keep = (6 if loop else 1), np.zeros((n, 2, 3))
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
    miss = (x - targets(*at(0, 0.))[0]) - keep[0]
    if loop:
        keep -= miss[None] * (np.arange(n) / n)[:, None, None]
    else:
        miss = np.zeros((2, 3))
    if root is not None:                                                      # back into the clip's own axes
        keep = W.qrot(np.repeat(W.qconj(Y)[:, None], 2, 1), keep)
    G = Gl; G_, P = W.chain(c["local"], c["hips"], J)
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
    # turning on the spot, a quarter to the left (CMU 69_16, the second of its four) and to the right (the same in the mirror); half round (its second
    # and third, the still moment between them shortened)
    "her_turn_l90": dict(src="cmu_69/69_16", free=[(1.45, 3.45)], begins=True, ends=True, close=.0),
    "her_turn_r90": dict(src="cmu_69/69_16", free=[(1.45, 3.45)], mirror=True, begins=True, ends=True, close=.0),
    "her_turn_l180": dict(src="cmu_69/69_16", free=[(1.45, 3.35), (3.7, 5.45)], begins=True, ends=True, close=.0),
    "her_turn_r180": dict(src="cmu_69/69_16", free=[(1.45, 3.35), (3.7, 5.45)], mirror=True, begins=True, ends=True, close=.0),
    # setting off from standing (CMU 69_01, left foot first) and stopping from a walk (CMU 16_33: it begins with the left foot down ahead and the
    # right one passing it, about 0.28 into the walk's cycle; her_stop_r the same in the mirror, 0.78 into it)
    "her_start": dict(src="cmu/69_01", free=[(.8, 2.8)], begins=True, walks_on=True, close=.05),
    "her_stop": dict(src="cmu/16_33", free=[(.9, 2.4)], ends=True, close=.05),
    "her_stop_r": dict(src="cmu/16_33", free=[(.9, 2.4)], mirror=True, ends=True, close=.05),
}


class Mirrored:
    """a recording (moves.Clip) in the mirror: left and right change places, x turns over"""
    def __init__(self, c):
        sw = {k: (k[:-1] + {"L": "R", "R": "L"}[k[-1]] if k[-1] in "LR" else k) for k in c.i}; j = [c.i[sw[k]] for k in c.i]
        self.i, self.dt, self.leg = c.i, c.dt, c.leg
        self.p = c.p[:, j] * [-1, 1, 1]; self.g = c.g[:, j] * [1, -1, -1, 1]; self.T = c.T[j] * [-1, 1, 1]
    def __getitem__(self, k): return self.p[:, self.i[k]]
    def turns(self, k): return self.g[:, self.i[k]]


def free_lay(B, c, spans, still=.12, chin=4., stance=None, begins=False, ends=False, walks_on=False):
    """a stretch of a recording that is no cycle (turning on the spot, setting off, stopping) on her joints, at 30 a second: spans = [(from, to)
    seconds, ...] joined one after the other. The trunk, arms and head turn as the recording's; the hips go as its hips (in her size); each foot goes
    where the recording's goes, kept still where it stands (slower than `still` m/s, near the ground) and flat there; the legs reach for the feet.
    stance = {L: (x, z, heading), R: ...}: where her standing clip has her ankles (metres, radians, in its own frame); if it `begins` standing, each
    foot stands there until its first step (which then goes from there to where the recording's lands), and if it `ends` standing, each stands
    there (in the frame where the figure has gone) from its last step on, so that the standing clip comes in and goes without a foot sliding.
    walks_on: it ends walking, and its feet at the end are set about the middle line as her walk's are (where the figure goes moved across
    over its second half, the moments the other way: the feet stay where they are on the ground).
    Returns (moments, 24, 3, 4) as moves.lay and where the whole figure goes: (moments, 3) = across, ahead (metres) and the turn about the up
    (radians, to her right positive), from where and how it stood at the first moment; the moments carry the rest (rotated back by the turn)."""
    import moves as mv
    from mh import BONES as CB_, BI as CBI, PARENT as CP
    J = B.J; T, I = c.T, c.i
    s = (np.linalg.norm(J["shinL"] - J["thighL"]) + np.linalg.norm(J["footL"] - J["shinL"])) / c.leg
    step = max(1, int(round(1 / 30 / c.dt))); idx = np.concatenate([np.arange(int(a / c.dt), int(b / c.dt), step) for a, b in spans]); n = len(idx)
    g = lambda k: c.g[idx, I[k]]; P = lambda k: c.p[idx, I[k]] * s
    # where it stands at the first moment: between its feet, facing as its hips
    f0 = mv.rot(g("hips")[:1], np.array([[0, 0, 1.]]))[0]; yaw0 = math.atan2(f0[0], f0[2]); o = (P("footL")[0] + P("footR")[0]) / 2 * [1, 0, 1]
    Y0 = mv.turn([0, 1, 0], -math.degrees(yaw0)); place = lambda q: (q - o) @ Y0.T; R = {}
    for k in ("hips", "spine", "chest", "neck", "head", "clavL", "clavR", "uarmL", "uarmR", "farmL", "farmR", "handL", "handR", "thighL", "thighR", "footL", "footR"):
        R[k] = Y0 @ mv.mats(g(k))
    for S in "LR":
        for a, b in (("uarm", "farm"), ("farm", "hand")):
            R[a + S] = R[a + S] @ mv.between(J[b + S] - J[a + S], T[I[b + S]] - T[I[a + S]])
        R["hand" + S] = R["farm" + S].copy(); R["clav" + S] = Y0 @ mv.mats(mv.slerp1(g("hips"), g("clav" + S), .75))
    f = R["head"][:, :, 2]; pitch = np.degrees(np.arcsin(-f[:, 1]))
    R["head"] = np.stack([mv.turn(np.cross([0, 1, 0], q), -pitch.mean() + chin) @ r for q, r in zip(f, R["head"])]); R["neck"] = mv.mats(mv.slerp1(mv.quat(R["chest"]), mv.quat(R["head"]), .45))
    # the feet: the recording's ankles in her size, still where they stand
    ah = {S: J["foot" + S][1] for S in "LR"}; feet = {}
    for S in "LR":
        a = place(P("foot" + S)); v = np.linalg.norm(np.gradient(a, axis=0), axis=1) * 30; low = np.percentile(a[:, 1], 10)
        on = (v < still) & (a[:, 1] < low + .02); on = np.convolve(on, np.ones(3), "same") >= 2
        fv = R["foot" + S][:, :, 2]; yw = np.unwrap(np.arctan2(fv[:, 0], fv[:, 2])); pit = -np.arcsin(np.clip(fv[:, 1], -1, 1))
        flat = np.median(pit[on]) if on.any() else np.median(pit); pit = pit - flat
        y = a[:, 1] - low + ah[S]
        lab = np.cumsum(np.r_[on[0], on[1:] & ~on[:-1]]) * on
        for q in np.unique(lab[lab > 0]):                                     # each time it stands: where it stands on the whole, flat
            k = lab == q; a[k, 0] = a[k, 0].mean(); a[k, 2] = a[k, 2].mean(); y[k] = ah[S]; pit[k] = 0; yw[k] = yw[k].mean()
        w = np.convolve(on.astype(float), np.ones(5) / 5, "same")             # and softly into it and out of it
        a = mv.smooth(a, 2) * (1 - w[:, None]) + a * w[:, None]; a[:, 1] = y; pit = pit * (1 - w); feet[S] = (a, yw, pit, on)
    # the hips: as the recording's, over the feet as there
    hipc = place((P("thighL") + P("thighR")) / 2); low = np.mean([np.percentile(place(P("foot" + S))[:, 1], 10) for S in "LR"])
    th0 = (J["thighL"] + J["thighR"]) / 2 - J["hips"]; Ph = hipc.copy(); Ph[:, 1] = hipc[:, 1] - low + np.mean(list(ah.values())); Ph -= np.einsum("nij,j->ni", R["hips"], th0)
    # where the whole figure goes: the hips' place along the ground and their heading, smoothed (the moments are given without it, below)
    fw = R["hips"][:, :, 2]; turn = mv.smooth(np.unwrap(np.arctan2(fw[:, 0], fw[:, 2]))[:, None], 6)[:, 0]; turn -= turn[0]
    # (across smoothed over a second and a half, so that the hips' sway from foot to foot stays in the moments, as it does in her walk)
    mid = np.stack([mv.smooth(Ph[:, :1], 45)[:, 0], np.zeros(n), mv.smooth(Ph[:, 2:], 9)[:, 0]], 1); mid -= mid[0]   # (kept from where it stands at the first)
    if stance:                                                                # standing as her standing clip stands, before the first step, after the last
        for S in "LR":
            a, yw, pit, on = feet[S]; a = a.copy(); yw = yw.copy(); lab = np.cumsum(np.r_[on[0], on[1:] & ~on[:-1]]) * on; spans_ = [np.where(lab == q)[0] for q in np.unique(lab[lab > 0])]
            for first in (True, False):
                if not spans_ or (first and not (begins and on[0])) or (not first and not (ends and on[-1])) or (not first and len(spans_) == 1 and begins and on[0]):
                    continue
                k = spans_[0] if first else spans_[-1]; t = 0 if first else n - 1; x, z, hd = stance[S]; cs, sn = math.cos(turn[t]), math.sin(turn[t])
                gx, gz = mid[t, 0] + cs * x + sn * z, mid[t, 2] - sn * x + cs * z; dx, dz, dy = gx - a[k[0], 0], gz - a[k[0], 2], turn[t] + hd - yw[k[0]]
                w = np.zeros(n); w[k] = 1
                if first:                                                     # the step after it goes from there to where the recording's lands
                    e = spans_[1][0] if len(spans_) > 1 else n; r = np.arange(k[-1] + 1, e); g = (r - k[-1]) / max(e - k[-1], 1); w[r] = 1 - g * g * (3 - 2 * g)
                else:
                    b = spans_[-2][-1] if len(spans_) > 1 else -1; r = np.arange(b + 1, k[0]); g = (r - b) / max(k[0] - b, 1); w[r] = g * g * (3 - 2 * g)
                a[:, 0] += dx * w; a[:, 2] += dz * w; yw += dy * w
            feet[S] = (a, yw, pit, on)
    drop = np.zeros(n)
    for S in "LR":
        la, lb = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S]); t0 = Ph + np.einsum("nij,j->ni", R["hips"], J["thigh" + S] - J["hips"])
        d = feet[S][0] - t0; m = (la + lb) * .9965; drop = np.maximum(drop, -d[:, 1] - np.sqrt(np.maximum(m * m - d[:, 0] ** 2 - d[:, 2] ** 2, .01)))
    Ph[:, 1] -= mv.smooth(np.maximum(drop, 0)[:, None], 5)[:, 0]
    for S in "LR":
        a, yw, pit, on = feet[S]; ank = J["foot" + S]; toe = J["toe" + S] - ank; yaw_r = math.atan2(toe[0], toe[2])
        un = mv.turn([0, 1, 0], -math.degrees(yaw_r))
        R["foot" + S] = np.stack([mv.turn([0, 1, 0], math.degrees(y_)) @ mv.turn([1, 0, 0], math.degrees(p_)) for y_, p_ in zip(yw, pit)]) @ un; R["toe" + S] = R["foot" + S].copy()
        # neither heel nor ball nor the tip of the toes goes into the ground
        u = toe * [1, 0, 1]; u /= np.linalg.norm(u); long = float(np.hypot(toe[0], toe[2]))
        pts = [np.einsum("nij,j->ni", R["foot" + S], np.array([0, -ank[1], 0]) + u * z) for z in (-.055, long)] + [np.einsum("nij,j->ni", R["foot" + S], toe + np.array([0, .006 - J["toe" + S][1], 0]) + u * .085)]
        up = np.maximum(-(a[:, 1:2] + np.min([q[:, 1:2] for q in pts], 0)), 0)[:, 0]
        a = a.copy(); a[:, 1] += np.maximum(up, mv.smooth(up[:, None], 3)[:, 0])
        la, lb = np.linalg.norm(J["shin" + S] - J["thigh" + S]), np.linalg.norm(J["foot" + S] - J["shin" + S]); t0 = Ph + np.einsum("nij,j->ni", R["hips"], J["thigh" + S] - J["hips"])
        th = R["thigh" + S][:, :, 2]; kn = np.arctan2(th[:, 0], th[:, 2]); pole = np.stack([np.sin(kn), np.zeros(n), np.cos(kn)], 1)
        knee, _ = mv.two(t0, a, la, lb, pole)
        R["thigh" + S] = mv.frame(knee - t0, pole) @ mv.frame((J["shin" + S] - J["thigh" + S])[None], np.array([[0, 0, 1.]]))[0].T
        R["shin" + S] = mv.frame(a - knee, pole) @ mv.frame((J["foot" + S] - J["shin" + S])[None], np.array([[0, 0, 1.]]))[0].T
    R["bag"], R["tail"], R["spare"] = R["chest"], R["head"], R["hips"]
    if walks_on:                                                              # its feet at the end about the middle line, as in her walk
        t = n - 1; cs, sn = math.cos(turn[t]), math.sin(turn[t]); right = np.array([cs, 0, -sn])
        across = float(np.mean([(feet[S][0][t] - mid[t]) @ right for S in "LR"])); g = np.clip((np.arange(n) - n / 2) / (n / 2), 0, 1)
        mid = mid + (g * g * (3 - 2 * g) * across)[:, None] * right
    # the moments without where the whole figure goes
    root = np.stack([mid[:, 0], mid[:, 2], turn], 1)
    O = {"hips": Ph}; out = np.zeros((n, len(CB_), 3, 4))
    for k in CB_:
        if k != "hips":
            pa = CP[k]; O[k] = O[pa] + np.einsum("nij,j->ni", R[pa], J[k] - J[pa])
    for t in range(n):
        Yt = mv.turn([0, 1, 0], -math.degrees(turn[t]))
        for k in CB_:
            Rk = Yt @ R[k][t]; Ok = Yt @ (O[k][t] - mid[t]); out[t, CBI[k], :, :3] = Rk; out[t, CBI[k], :, 3] = Ok - Rk @ J[k]
    return out, root, dict(seconds=n / 30, planted={S: float(feet[S][3].mean()) for S in "LR"})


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
    B = Shape(J); out = {}; stance = None
    for name, r in RECIPES.items():
        if only and name not in only:
            continue
        c = mv.Clip(r["src"])
        if "free" in r:
            A, root, meta = free_lay(B, Mirrored(c) if r.get("mirror") else c, r["free"], stance=stance, begins=r.get("begins", False), ends=r.get("ends", False),
                                     walks_on=r.get("walks_on", False))
            c = out[name] = W.from_matrices(A, J, 0., meta["seconds"], loop=False, close=r["close"]); c["root"] = root
            sw = swing(c, J, tip, back)
            print(f"  {name}: from {r['src']}{' in the mirror' if r.get('mirror') else ''}, {len(A)} moments, {meta['seconds']:.3f} s, goes {np.hypot(*root[-1, :2]):.2f} m and turns "
                  f"{np.degrees(root[-1, 2]):.0f} degrees; feet still {meta['planted']}; ponytail {sw}; {gait(c, J)}", flush=True)
            continue
        if "stand" in r:
            M = mv.standing(c, r["stand"]); n = len(M["@hips"])
            sh = mv.sway(M, n, *r.get("sway", (1, .036)))
            A, meta = mv.lay(B, M, False, B.wide, shift=sh, **r["lay"])
            A = A[::2]                                                                   # four moments a second are enough for standing
            stance = {}                                                                  # where it has the ankles (the one-shots begin and end so)
            for S in "LR":
                k = W.crowd.BONES.index("foot" + S); ank = np.einsum("tij,j->ti", A[:, k, :, :3], B.J["foot" + S]) + A[:, k, :, 3]
                toe = np.einsum("tij,j->ti", A[:, k, :, :3], B.J["toe" + S] - B.J["foot" + S]); stance[S] = (float(ank[:, 0].mean()), float(ank[:, 2].mean()), float(np.arctan2(toe[:, 0], toe[:, 2]).mean()))
            print(f"  {name}: ankles at", {S: (round(x, 3), round(z, 3), round(math.degrees(h), 1)) for S, (x, z, h) in stance.items()}, flush=True)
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

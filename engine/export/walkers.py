"""Part walkers: people who move. One mesh in its resting pose per body; the card bends it every frame from the bones' turns, which it works out
itself from the clips (moves_walkers.json, moves_walkers.bin); script only says which clips and how far into them (src/moves/walkers.ts).

    venv/bin/python engine/export/walkers.py [look ...]       -> STAGE: stage.json, walkers.bin, pictures, moves.json, moves.bin
    node engine/export/walkers.mjs                            -> parts/walkers

ONE skeleton for everybody (SKELETON: parents before children, at most 64). At rest every bone's turn is nil and its axes are those of the body
(x to the person's right, y up, z where they look), so a bone at rest is only a place: the offset from its parent. A person differs only by those
offsets and the height of the hips; every clip fits everybody.

A clip, 30 frames a second (standing ones 15, FPS_STAND: they move slowly, and the card goes between frames): per bone its turn against its parent as a quaternion, and the place of the hips divided by the height of the hips (a
looped clip walks on the spot: the way it covers is `metres`, per cycle and divided by the height of the hips, so that no foot slides).
moves.bin: Int16 little endian, per frame: hips x, y, z (/8192) and one unused, then per bone x, y, z, w (/32767).

A body's corner word `x`: bone a | b << 6 | c << 12 | weight of a << 18 | weight of b << 25 (shares of 127, c has the rest), heaviest first. The head
(with hair, eyes, lashes) is a mesh of its own, rigid on the head bone; the body's corners along its edge belong wholly to the head bone.

The bodies and clips here come from the crowd (people.py's sources): the looks as baked in their resting pose with their 24 bones, and the clips of
build_6 (motion capture of CMU and 100STYLE laid on the crowd's bodies; docs/CREDITS.md), turned into this skeleton's terms."""
import json, math, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "blender/people"))
import people as crowd  # noqa: E402
import weaves  # noqa: E402

STAGE = Path(os.environ.get("SF_STAGE") or Path.home() / "scratch-ref/sf-drive/work/walkers/stage")      # SF_STAGE: another folder
GROUND = Path.home() / "scratch-ref/sf-drive/engine/parts"
FPS = 30
FPS_STAND = 15

SKELETON = [("hips", None), ("spine", "hips"), ("spine2", "spine"), ("chest", "spine2"), ("neck", "chest"), ("head", "neck")]
for _s in "LR":
    SKELETON += [(f"clav{_s}", "chest"), (f"uarm{_s}", f"clav{_s}"), (f"farm{_s}", f"uarm{_s}"), (f"hand{_s}", f"farm{_s}"),
                 (f"thumb{_s}", f"hand{_s}"), (f"fingers{_s}", f"hand{_s}"), (f"tips{_s}", f"fingers{_s}")]
for _s in "LR":
    SKELETON += [(f"thigh{_s}", "hips"), (f"shin{_s}", f"thigh{_s}"), (f"foot{_s}", f"shin{_s}"), (f"toe{_s}", f"foot{_s}")]
SKELETON += [("spare", "hips"), ("bag", "chest")]          # spare: the cloth between the legs (coats, skirts), half way between the thighs
SKELETON += [("tail1", "head"), ("tail2", "tail1")]        # a ponytail (a mesh "<person> tail": figures.ts bends it by the hair's corner words, bits 24 to 31)
NAMES = [n for n, _ in SKELETON]
# leaning and looking (figures.ts Pose: lean, look), spread over the bones: a share of the leaning below 1 (spine, the sum 1), 1 + a share of the
# looking from 1 on (neck and head, the sum of the shares 1)
BEND = dict(spine=.3, spine2=.35, chest=.35, neck=1.4, head=1.6)
# the hands closing (a clip's `close`, 0: as they hang at rest, 1: a loose fist): degrees for the first bones of the fingers, their second ones, the
# thumb, all about one axis: the one round which the fingers of the crowd's resting hand close (blender/people/mh.py Person, the back of the hand
# outwards and a little to the front), for the left hand; the right one's mirrored
CLOSE = dict(fingers=55., tips=70., thumb=18.)
PARENT = [NAMES.index(p) if p else -1 for _, p in SKELETON]
BI = {n: i for i, n in enumerate(NAMES)}
HEAD = BI["head"]
assert len(NAMES) <= 64 and all(p < i for i, p in enumerate(PARENT))
# the crowd's 24 bones (people.BONES) in this skeleton; its `tail` (hair behind the head) is the head's, rigid. `spine2` has no corners of the
# crowd's: it stands where their chest does and takes half of the chest's turn
FROM = [BI[n] if n in BI else HEAD for n in crowd.BONES]
CB = crowd.B


# ---------------------------------------------------------------- quaternions (x, y, z, w)

def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q): return q * np.array([-1, -1, -1, 1.])


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qmat(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat(R):
    """rotation matrices (..., 3, 3), made orthonormal first (the crowd's are half floats), as quaternions"""
    U, _, Vt = np.linalg.svd(R); R = U @ Vt
    R = np.where((np.linalg.det(R) < 0)[..., None, None], -R, R)
    m = R.reshape(-1, 3, 3); out = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = math.sqrt(t + 1) * 2; out[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
        else:
            k = int(np.argmax(np.diag(r))); a, b = (k + 1) % 3, (k + 2) % 3; s = math.sqrt(1 + r[k, k] - r[a, a] - r[b, b]) * 2
            q = np.empty(4); q[k] = s / 4; q[a] = (r[a, k] + r[k, a]) / s; q[b] = (r[b, k] + r[k, b]) / s; q[3] = (r[b, a] - r[a, b]) / s; out[i] = q
    return out.reshape(R.shape[:-2] + (4,))


def slerp(a, b, u):
    d = (a * b).sum(-1, keepdims=True); b = np.where(d < 0, -b, b); d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1)); s = np.sin(th)
    wa = np.where(s > 1e-6, np.sin((1 - u) * th) / np.where(s > 1e-6, s, 1), 1 - u); wb = np.where(s > 1e-6, np.sin(u * th) / np.where(s > 1e-6, s, 1), u)
    q = wa * a + wb * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ---------------------------------------------------------------- the crowd's bodies and clips in this skeleton's terms

class Source:
    def __init__(self):
        self.c = crowd.Crowd()

    def rest(self, body):
        """this skeleton's joints at rest (bones, 3) for crowd body type `body`, as the crowd's clips were laid on it (blender/people/mh.py Person,
        looks.py TYPES): the hand's own bones at the thumb's middle joint and the middle finger's first two"""
        if not hasattr(self, "_rest"):
            self._rest = {}
        if body not in self._rest:
            from mh import Person
            from looks import TYPES
            T = TYPES[body]; P = Person(more=T.get("more", ()), **T["body"]).J
            J = np.zeros((len(NAMES), 3))
            for n in NAMES:
                if n in P:
                    J[BI[n]] = P[n]
            for s in "LR":
                J[BI["thumb" + s]] = P[f"finger1-2.{s}"]; J[BI["fingers" + s]] = P[f"finger3-1.{s}"]; J[BI["tips" + s]] = P[f"finger3-2.{s}"]
            J[BI["spine2"]] = P["chest"]
            J[BI["tail1"]] = P["head"] + [0, .05, -.10]; J[BI["tail2"]] = J[BI["tail1"]] + [0, -.17, -.02]
            self._rest[body] = J
        return self._rest[body]

    def clip(self, body, name, J):
        """a crowd clip for body `body` in this skeleton's terms (from_matrices); every one of them is closed: walks are cycles, standing ends as it began"""
        c = self.c.clips[name]
        return from_matrices(self.c.moves[body, c["first"]:c["first"] + c["moments"]], J, c["stride"], c["seconds"], True, fps=FPS_STAND if name.startswith("stand") else FPS)


def closing():
    """the axis round which the fingers of a resting left hand close (3,), as mh.Person makes the crowd's resting hands: the forearm 15 degrees to
    the front and 6 to the side, the fingers further down than it, the back of the hand outwards and a little to the front"""
    from mh import norm
    a, e = math.radians(11.), math.radians(15.)
    ax = norm(np.array([-math.sin(a * .55), -math.cos(e), math.sin(e)]))
    h = norm(ax + np.array([0, -.35, .06])); side = norm(np.array([-1., 0, .38]))
    return -norm(np.cross(h, side))


def about(axis, deg):
    t = math.radians(deg) / 2
    return np.array([*(np.asarray(axis) * math.sin(t)), math.cos(t)])


def from_matrices(M, J, stride, seconds, loop, close=0., fps=FPS):
    """a clip as the crowd's are kept (moments, 24 bones, 3, 4: each bone placed * inverse(rest), blender/people/moves.py lay) in this skeleton's
    terms, for joints at rest J: local turns (frames, bones, 4), hips (frames, 3) in metres, seconds and metres a cycle; resampled to fps, a looped
    clip without its last frame doubled. The hand's own bones close by `close` (CLOSE); spine2 takes half of the chest's turn"""
    n = len(M); G = quat(M[..., :3])                                                                   # turns against rest, per crowd bone
    Wt = np.zeros((n, len(NAMES), 4))
    for i, b in enumerate(crowd.BONES):
        if b in BI and b != "spare":
            Wt[:, BI[b]] = G[:, i]
    for s in "LR":
        for b in ("thumb", "fingers", "tips"):
            Wt[:, BI[b + s]] = Wt[:, BI["hand" + s]]
    Wt[:, BI["spare"]] = slerp(Wt[:, BI["thighL"]], Wt[:, BI["thighR"]], np.full((n, 1), .5))
    Wt[:, BI["spine2"]] = slerp(Wt[:, BI["spine"]], Wt[:, BI["chest"]], np.full((n, 1), .5))
    Wt[:, BI["tail1"]] = Wt[:, BI["tail2"]] = Wt[:, HEAD]                                                  # a ponytail hangs as at rest (swing: walkers_her)
    for t in range(1, n):                                                                               # one sign along time
        Wt[t] *= np.sign((Wt[t] * Wt[t - 1]).sum(-1, keepdims=True) + 1e-12)
    hips = np.einsum("tij,j->ti", M[:, CB["hips"], :, :3], J[0]) + M[:, CB["hips"], :, 3]
    frames = max(2, round(seconds * fps))
    # resample: frame f at moment f * n / frames (looped: wrapping round)
    t_ = np.arange(frames) * n / frames if loop else np.arange(frames) * (n - 1) / max(frames - 1, 1)
    i0 = np.floor(t_).astype(int); u = (t_ - i0)[:, None]; i1 = (i0 + 1) % n if loop else np.minimum(i0 + 1, n - 1)
    Wr = np.stack([slerp(Wt[i0, b], Wt[i1, b], u) for b in range(len(NAMES))], 1)
    Hr = hips[i0] * (1 - u) + hips[i1] * u
    local = np.empty_like(Wr)
    for b, p in enumerate(PARENT):
        local[:, b] = Wr[:, b] if p < 0 else qmul(qconj(Wr[:, p]), Wr[:, b])
    if close:
        ac = closing()
        for s, a in (("L", ac), ("R", ac * [1, -1, -1])):                                            # an axis in the mirror: x stays, y and z turn round
            for b in ("fingers", "tips", "thumb"):
                local[:, BI[b + s]] = about(a, CLOSE[b] * close)
    local /= np.linalg.norm(local, axis=-1, keepdims=True)
    for t in range(frames):
        local[t] *= np.where(local[t, :, 3:] < 0, -1, 1)                                                # w >= 0: the card turns signs to match anyway
    return dict(local=local, hips=Hr, seconds=frames / fps, metres=stride, loop=loop, world=Wr)


def chain(local, hips, J):
    """down the skeleton: world turns (frames, bones, 4) and places of the joints (frames, bones, 3) from local turns, hips and joints at rest"""
    n = len(local); G = np.zeros_like(local); P = np.zeros((n, len(NAMES), 3))
    for b, p in enumerate(PARENT):
        if p < 0:
            G[:, b] = local[:, b]; P[:, b] = hips
        else:
            G[:, b] = qmul(G[:, p], local[:, b]); P[:, b] = P[:, p] + qrot(G[:, p], np.broadcast_to(J[b] - J[p], (n, 3)))
    return G, P


def skin(v, W, G, P, J):
    """corners at rest (v, 3), weights (v, bones) -> posed (frames, v, 3): every bone placed * inverse(rest), rest being a pure shift"""
    R = qmat(G)                                                                                           # (n, bones, 3, 3)
    T = P - np.einsum("nbij,bj->nbi", R, J)
    return np.einsum("vb,nbij,vj->nvi", W, R, v) + np.einsum("vb,nbi->nvi", W, T)


def contacts(loc, hips, J, seconds):
    """when each heel comes down, as a share of the cycle: the foot furthest forward (it walks on the spot)"""
    G, P = chain(loc, hips, J); n = len(loc); out = []
    for s in "LR":
        z = P[:, BI["foot" + s], 2]; out.append(round(float(np.argmax(z)) / n, 3))
    return out


def meets(c, walk, J):
    """for each frame of a clip that goes somewhere (its corners as they are against its root), the point of the walk's cycle (0 .. 1) where the
    foot planted then stands as far ahead of the body as the walk has the same foot planted; -1 where neither foot is planted. A walk let go of
    hands over to such a clip there without the planted foot sliding"""
    def feet(cl):
        G, P = chain(cl["local"], cl["hips"], J)
        return {s: (P[:, BI["foot" + s]] + P[:, BI["toe" + s]]) / 2 for s in "LR"}
    W, S = feet(walk), feet(c); n = len(walk["local"]); out = []
    low = {s: W[s][:, 1].min() for s in "LR"}
    r = c["root"]; cs, sn = np.cos(r[:, 2]), np.sin(r[:, 2])
    on = {s: np.c_[cs * S[s][:, 0] + sn * S[s][:, 2] + r[:, 0], -sn * S[s][:, 0] + cs * S[s][:, 2] + r[:, 1]] for s in "LR"}     # on the ground
    back = walk["metres"] / n                                                                              # the walk's ground goes back so far a frame
    for f in range(len(c["local"])):
        best, at = .03, -1.0
        for s in "LR":
            y, z = S[s][f, 1], S[s][f, 2]
            if y > low[s] + .02 or (f and np.hypot(*(on[s][f] - on[s][f - 1])) > .006):
                continue
            for i in range(n):
                if W[s][i, 1] > low[s] + .02 or abs(W[s][i, 2] - W[s][i - 1, 2] + back) > .006:
                    continue
                d = abs(W[s][i, 2] - z)
                if d < best:
                    best, at = d, i / n
        out.append(round(at, 3))
    return out


def slide(loc, hips, J, metres):
    """how far a planted foot slides on the ground, metres a frame at most: its lowest point (heel or ball), wherever it is within 4 mm of the
    ground, in the ground's frame (the clip walks on the spot, the ground goes back by `metres` a cycle)"""
    G, P = chain(loc, hips, J); n = len(loc); back = np.arange(n) * metres / n
    worst = 0.
    for s in "LR":
        for b in ("foot", "toe"):
            y = P[:, BI[b + s], 1]; z = P[:, BI[b + s], 2] + back; low = y < y.min() + .004
            for t in range(n - 1):
                if low[t] and low[t + 1]:
                    worst = max(worst, abs(z[t + 1] - z[t]), abs(P[t + 1, BI[b + s], 0] - P[t, BI[b + s], 0]))
    return worst


def soles(m, c, J, low=.0015):
    """how far the soles slide where they stand on the ground: the body's corners that are within `low` of the ground in three frames running, how far
    they go between the last two along the ground (the clip walks on the spot, the ground goes back by `metres` a cycle): the most, and 19 in 20 below"""
    k = m["v"][:, 1] < .05
    n = len(c["local"]); V = skin(m["v"][k], unpack(m["x"][k]), *chain(c["local"], c["hips"], J), J)
    V[:, :, 2] += (np.arange(n) * c["metres"] / n)[:, None]
    if c.get("root") is not None:                                            # a clip that goes somewhere (walkers_her.free_lay): on the ground as it goes
        r = c["root"]; cs, sn = np.cos(r[:, 2])[:, None], np.sin(r[:, 2])[:, None]; x, z = V[:, :, 0].copy(), V[:, :, 2].copy()
        V[:, :, 0] = cs * x + sn * z + r[:, :1]; V[:, :, 2] = -sn * x + cs * z + r[:, 1:2]
    on = V[:, :, 1] < low                                                    # the ground is y = 0, where the soles are at rest
    if c["loop"]:
        on, V = np.concatenate([on, on[:1]]), np.concatenate([V, V[:1] + [0, 0, c["metres"]]])
    both = on[:-2] & on[1:-1] & on[2:]                                       # on the ground the frame before too: not where a heel comes down
    d = np.linalg.norm(V[2:, :, [0, 2]] - V[1:-1, :, [0, 2]], axis=2)[both]
    return (float(d.max()), float(np.percentile(d, 95)), int(both.any(1).sum()), float(-V[:, :, 1].min())) if len(d) else (0., 0., 0, float(-V[:, :, 1].min()))


# ---------------------------------------------------------------- a body

# the garments a colour set changes, in the order of a set's four colours (figure.wgsl skin: the corner's colour alpha says which, 1 to 4)
GARMENTS = ("top", "jacket", "legs", "shoes")
PART = {v: k for k, v in crowd.TINTED.items()}
SETS = 3
# each garment a material of the family `cloth` with the threads of its cloth over it (weaves.py, one small set of pictures for all): by the kind of
# weave its normal's strength, how much the threads lighten and darken, the light loose fibres catch, how much the white weft shows; and how much
# darker and greyer the back of the cloth is (a jacket's inside, seen past its front)
WEAVE_P = dict(denim=(.8, .8, .12, .7), twill=(.6, .7, .12, 0), wool=(.5, .7, .35, 0), knit=(.9, .8, .30, 0), jersey=(.6, .7, .20, 0),
               fleece=(.5, .6, .45, 0), nylon=(.5, .6, 0, 0), leather=(.6, .5, 0, 0))
BACK = dict(top=.3, jacket=.5, legs=.3, shoes=.2)
WEAVES = {}                                                 # {kind: (file in the stage, metres a tile)}: main() writes them


def fabrics(name):
    """what a look's garments are woven of (blender/people/looks.py: a garment's cloth by the part it is worn as; shoes by their kind): {garment: kind
    of weave}"""
    import looks
    L = {q["name"]: q for q in looks.LOOKS}[name]; out = {}
    for g in L.get("wear", []):
        part = g.get("part", 4 if g.get("cut") == "trousers" else 3 if g.get("cut") == "skirt" else 2)
        out[crowd.TINTED[part]] = weaves.OF.get(g.get("cloth"), "twill")
    if L.get("shoes"):
        out["shoes"] = weaves.OF.get(L["shoes"][0], "leather")
    return out


# the crowd's hair in the family `hair` (wgsl/surfaces/hair.wgsl, p9 = 1: a sheet): its painted colour, and the way it runs in the detail picture,
# so that its shine lies across the locks as it does on hair, not round as on a helmet. Melanin, redness, roughness along and across; tilt
HAIR_SHEET_P = [.38, .92, .34, .36, 0, 0, 0, 0, .14, 1, 0, 0]


def hair_flow(look, size, colour_file, detail_file, shell_file=None, cover=.5):
    """the way the look's hair runs, into the hair's texels of its detail picture (r, g: along u and v, unit, 0.5 + 0.5 x): along the strokes of its
    painted locks where there are clear ones (the picture's structure tensor), else away from the crown and, below it, down; the strokes' sign from that
    too (root to tip). With shell_file: the picture of the shell over the hair (hair_shell) too, the colour of the hair a little lighter, cut out to
    strands that cover `cover` of it. Returns the share of the hair's texels that follow strokes"""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter, sobel, distance_transform_edt
    part = crowd.parts_map(look, size); hair = part == 1
    if not hair.any():
        return 0.
    col = np.asarray(Image.open(colour_file).convert("RGB")).astype(np.float32) / 255
    g = (crowd.linear_(col) * [.2126, .7152, .0722]).sum(-1)
    gx, gy = sobel(g, 1), sobel(g, 0); m = hair.astype(np.float32); wsum = gaussian_filter(m, 2.5) + 1e-6
    jxx, jxy, jyy = (gaussian_filter(a * m, 2.5) / wsum for a in (gx * gx, gx * gy, gy * gy))
    th = .5 * np.arctan2(2 * jxy, jxx - jyy)                                   # the way the brightness changes most: across the strokes
    st = np.stack([-np.sin(th), np.cos(th)], -1)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    # the way it would run: per triangle of hair, away from the crown, down below it, in the triangle's uv
    f = look.f[look.p[look.f[:, 0]] == 1]; v, u = look.v, look.u
    hv = v[np.unique(f)]; top = hv[:, 1].max(); crown = np.array([np.median(hv[:, 0]), top - .015, np.median(hv[:, 2]) - .03])
    P = v[f].mean(1); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    away = P - crown; away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    down = np.clip((crown[1] - P[:, 1] - .03) / .08, 0, 1)[:, None] * 1.5
    T = away + down * [0, -1, 0]; T -= n * (T * n).sum(1, keepdims=True)
    E = np.stack([v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]], 2)            # (t, 3, 2)
    D = np.stack([u[f[:, 1]] - u[f[:, 0]], u[f[:, 2]] - u[f[:, 0]]], 2)            # (t, 2, 2)
    ok = np.abs(np.linalg.det(D)) > 1e-14
    Jm = np.zeros((len(f), 3, 2)); Jm[ok] = E[ok] @ np.linalg.inv(D[ok])            # dP/du, dP/dv
    x = np.einsum("tij,tj->ti", np.linalg.pinv(Jm), T); x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    ids = Image.new("I", (size, size), -1); dr = ImageDraw.Draw(ids)
    for k, t in enumerate(u[f] * size):
        dr.polygon([tuple(q) for q in t], fill=k)
    ids = np.array(ids); miss = ids < 0
    near = distance_transform_edt(miss, return_distances=False, return_indices=True); ids = ids[near[0], near[1]]
    model = x[ids]
    st = np.where(((st * model).sum(-1) < 0)[..., None], -st, st)
    w = np.clip((coh - .15) / .35, 0, 1)[..., None]
    flow = w * st + (1 - w) * model; flow /= np.maximum(np.linalg.norm(flow, axis=-1, keepdims=True), 1e-9)
    det = np.asarray(Image.open(detail_file)).astype(np.float32) / 255
    det[..., :2] = np.where(hair[..., None], .5 + .5 * flow, det[..., :2])
    Image.fromarray(np.round(np.clip(det, 0, 1) * 255).astype(np.uint8), "RGBA").save(detail_file, lossless=True, method=4, exact=True)
    # the edge of the hair in single strands: streaks along the way it runs (noise drawn out along it, a line integral) decide where it is cut, so
    # that the hair ends in fine strands and not in blunt teeth; within, the same streaks a little lighter and darker
    rgba = np.asarray(Image.open(colour_file).convert("RGBA")).astype(np.float32) / 255
    lic = streaks(flow, hair, np.random.default_rng(size + len(f)))
    a = rgba[..., 3]; e = np.clip(a + HAIR_EDGE * (lic - .5), 0, 1)
    rgba[..., 3] = np.where(hair, np.clip((e - .5) * 2.5 + .5, 0, 1), a)
    rgba[..., :3] = np.where(hair[..., None], crowd.srgb(np.clip(crowd.linear_(rgba[..., :3]) * (1 + HAIR_STREAK * (lic - .5))[..., None], 0, 1)), rgba[..., :3])
    Image.fromarray(np.round(rgba * 255).astype(np.uint8), "RGBA").save(colour_file, quality=94, method=6, exact=True)
    if shell_file is not None:
        lic2 = streaks(flow, hair, np.random.default_rng(size + len(f) + 1), steps=14)
        thr = np.quantile(lic2[hair], 1 - cover); sa = np.clip((lic2 - thr) * 10 + .5, 0, 1) * np.clip((rgba[..., 3] - .3) / .4, 0, 1) * hair
        sh = np.dstack([crowd.srgb(np.clip(crowd.linear_(rgba[..., :3]) * SHELL_LIGHT, 0, 1)), sa])
        Image.fromarray(np.round(sh * 255).astype(np.uint8), "RGBA").save(shell_file, quality=94, method=6, exact=True, alpha_quality=100)
    return float((w[..., 0] > .5)[hair].mean())


HAIR_EDGE, HAIR_STREAK = .9, .35          # how much the streaks move the hair's edge (in alpha), and its brightness within
# a shell over the crowd's hair (hair_shell): the hair's triangles again (thinned to `keep` of them), `off` metres further out along their normals
# (varying 0.6 to 1.4 times that in locks, nothing at the hair's edge and growing over `edge` metres from it), cut out to strands covering `cover`
# of it (hair_flow), a little lighter (SHELL_LIGHT): the hair has depth and its outline is strands, not a blob. By style (looks.py hair); none on
# hair too short for it
SHELL = dict(keep=.5, edge=.015)
SHELL_STYLE = dict(short=(.003, .55), swept=(.003, .55), quiff=(.004, .55), pixie=(.003, .55), bob=(.004, .6), lob=(.004, .6), long=(.004, .6),
                   tail=(.003, .55), curly=(.006, .6), crop=(.0025, .5), mid=(.003, .55), fringe=(.003, .55), low=(.003, .55), locs=(.005, .6),
                   braids=(.003, .55))
if os.environ.get("SF_SHELL") == "0":                                          # SF_SHELL=0: no shells, to compare
    SHELL_STYLE = {}
SHELL_LIGHT = 1.08


def hair_shell(look, fh, off, seed):
    """the shell over a look's hair (SHELL): of the head's triangles fh (numbers of the look's corners) those of hair, thinned; their corners
    moved out. Returns (corners: numbers of the look's, positions, triangles as numbers into those corners)"""
    import people_mesh
    from scipy.spatial import cKDTree
    v, n = look.v, look.n; hair = look.p[fh[:, 0]] == 1; f = fh[hair]
    if len(f) < 64:
        return None
    f, _ = people_mesh.slim(f, np.zeros(len(f), int), int(len(f) * SHELL["keep"]), v)
    c, inv = np.unique(f, return_inverse=True)
    rim = np.intersect1d(np.unique(fh[hair]), np.unique(look.f[look.p[look.f[:, 0]] != 1]))       # where hair meets skin or cloth
    d = cKDTree(v[rim]).query(v[c])[0] if len(rim) else np.full(len(c), 1.)
    k = np.clip(d / SHELL["edge"], 0, 1); k = k * k * (3 - 2 * k)
    rg = np.random.default_rng(seed); ctr = rg.uniform(-.15, .15, (40, 3)) + v[c].mean(0); r = rg.uniform(0, 1, 40)
    w = np.exp(-(np.linalg.norm(v[c][:, None] - ctr[None], axis=2) / .04) ** 2) + 1e-9; lock = .6 + .8 * (w * r).sum(1) / w.sum(1)
    nn = n[c] / np.maximum(np.linalg.norm(n[c], axis=1, keepdims=True), 1e-12)
    return c, v[c] + nn * (off * k * lock)[:, None], inv.reshape(-1, 3)


def streaks(flow, on, rg, steps=9, step=.8):
    """noise of single texels drawn out along a field of ways (flow: (h, w, 2), x along the columns, y down the rows), over the texels `on`: a
    picture of strands, 0..1, its mean 0.5"""
    h, w = on.shape; n0 = rg.uniform(0, 1, (h, w)).astype(np.float32)
    ys, xs = np.nonzero(on); acc = n0[ys, xs].copy(); cnt = np.ones(len(ys), np.float32)
    for sign in (1., -1.):
        x, y = xs.astype(np.float32), ys.astype(np.float32)
        for _ in range(steps):
            fx = flow[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]
            x = x + sign * step * fx[:, 0]; y = y + sign * step * fx[:, 1]
            xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1); ok = on[yi, xi]
            acc += np.where(ok, n0[yi, xi], 0); cnt += ok
    out = np.full((h, w), .5, np.float32); v = acc / cnt
    out[ys, xs] = np.clip(.5 + (v - v.mean()) / max(v.std(), 1e-6) * .18, 0, 1)
    return out


def metres_a_uv(v, u, f):
    """metres on the body that one unit of uv spans, over triangles f"""
    a3 = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    d1, d2 = u[f[:, 1]] - u[f[:, 0]], u[f[:, 2]] - u[f[:, 0]]
    a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()
    return float(np.sqrt(a3 / max(a2, 1e-12)))


def colour_sets(L, n=SETS):
    """up to n colour sets of a look, for each garment it has one of the options of its palette (looks.py tint): the first set the look's own (option 0
    everywhere), each further one for every garment the option least like those of the sets before (lightness counts twice), shoes only every other
    time. Sets that come out alike are left out"""
    T = L["tint"]; out = [{g: 0 for g in GARMENTS if g in T}]
    for k in range(1, n):
        s = {}
        for g in out[0]:
            o = np.array(T[g], float)
            if len(o) < 2 or (g == "shoes" and k % 2 == 0):
                s[g] = out[-1][g]; continue
            ok = np.sqrt(np.maximum(o, 1e-4)); lit = ok.mean(1)
            far = [min(np.linalg.norm(ok[i] - ok[q[g]]) + abs(lit[i] - lit[q[g]]) for q in out) for i in range(len(o))]
            s[g] = int(np.argmax(far))
        if s not in out:
            out.append(s)
    return out


def body(src, name, out, skin=0):
    """one person of the crowd as a walker: body (bending) and head (rigid), in the resting pose; materials as people.py writes them for a look.
    `skin`: the option of the look's palette for skin (and hair). Colour sets (colour_sets): the picture has each garment in the lightest colour any set
    gives it, channel by channel; a set multiplies that by its own (moves.json people[].sets, sRGB as the card unpacks a corner's colour), on the
    corners of that garment only (their colour's alpha: 1 + its place in GARMENTS)"""
    look = crowd.Look(name); L = src.c.looks[name]; k = L["body"]
    # the crowd's bodies stand barefoot on y = 0 as their clips were laid; shod they stand higher by the soles of their shoes
    lift = float(-look.v[:, 1].min()); up = np.array([0, lift, 0])
    J0 = src.rest(k); J = J0 + up
    W = np.zeros((len(look.v), len(NAMES)))
    for i, b in enumerate(FROM):
        W[:, b] += look.W[:, i]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    f = look.f; p = look.p
    head = np.isin(p[f], (1, 7)).any(1) | (W[f, HEAD].mean(1) > .5)
    fb, fh = f[~head], f[head]
    edge = np.intersect1d(np.unique(fb), np.unique(fh))
    W[edge] = 0; W[edge, HEAD] = 1
    T = L["tint"]; sets = colour_sets(L)
    pal = {kk: [float(c) for c in T[kk][min(skin, len(T[kk]) - 1) if kk in ("skin", "hair") else 0]] for kk in crowd.TINTED.values() if kk in T}
    for g in sets[0]:
        pal[g] = np.max([T[g][s[g]] for s in sets], 0).tolist()
    c, d = crowd.pictures(look, pal, out, f"walker_{name}")
    # how much of the palette's colour each garment takes (people.pictures: c * (1 + tint * (2 * colour - 1))), on the whole
    size = look.pics["colour"].shape[0]; part = crowd.parts_map(look, size); tm = look.pics["tint"]
    import looks
    style = ({q["name"]: q for q in looks.LOOKS}[name].get("hair") or (None,))[0]; sh = SHELL_STYLE.get(style)
    shell_pic = f"walker_{name}_shell_c.webp" if sh else None
    strokes = hair_flow(look, size, out / c, out / d, out / shell_pic if sh else None, sh[1] if sh else .5)
    mult = np.ones((len(sets), len(GARMENTS), 3))
    for j, g in enumerate(GARMENTS):
        if g not in sets[0]:
            continue
        t = float(tm[part == PART[g]].mean()) if (part == PART[g]).any() else 1.0
        for i, s in enumerate(sets):
            mult[i, j] = (1 + t * (2 * np.array(T[g][s[g]]) - 1)) / (1 + t * (2 * np.array(pal[g]) - 1))
    # the garment of each corner, by the triangles it belongs to
    tp = p[f[:, 0]]; vg = np.full(len(look.v), 255, np.uint8)
    for j, g in enumerate(GARMENTS):
        vg[np.unique(f[tp == PART[g]])] = j + 1
    # each garment a material of its own, its threads by what it is woven of (fabrics); the metres a unit of uv spans, from its triangles
    fab = fabrics(name); woven = {}
    for g, kind in fab.items():
        t = f[tp == PART[g]]
        if not len(t):
            continue
        wf, wide = WEAVES[kind]; s, br, fz, wt = WEAVE_P[kind]
        woven[g] = dict(family="cloth", weave=wf, p=[round(metres_a_uv(look.v, look.u, t) / wide, 3), s, br, BACK[g], fz, 0, wt, 0, 0, 0, 0, 0], rough=1, metal=0)
    woven["hair"] = dict(family="hair", p=HAIR_SHEET_P, rough=1, metal=0)
    mat_of = lambda q: crowd.TINTED[q] if crowd.TINTED.get(q) in woven and q != 1 else crowd.MATS[q]
    meshes = []
    for which, ff in (("body", fb), ("head", fh)):
        u_, inv = np.unique(ff, return_inverse=True); lf = inv.reshape(-1, 3)
        mats = np.array([mat_of(int(q)) for q in p[ff[:, 0]]]); names = sorted(set(mats))
        m = dict(name=f"{name} {which}", v=look.v[u_] + up, n=look.n[u_], u=look.u[u_], f=lf, mats=np.array([names.index(x) for x in mats]), src=u_, edge=np.isin(u_, edge),
                 materials=[dict(name=f"walker {name} {x}", kind=("shoes" if x == "shoes" else "cloth") if x in woven and x != "hair" else x, color=c, detail=d,
                                 **woven.get(x, {})) for x in names])
        if which == "body":
            w = W[u_]; top = np.argsort(-w, 1)[:, :3]; tw = np.take_along_axis(w, top, 1); tw /= tw.sum(1, keepdims=True)
            a = np.round(tw[:, 0] * 127).astype(np.int64); b = np.minimum(np.round(tw[:, 1] * 127).astype(np.int64), 127 - a)
            m["x"] = (top[:, 0] | top[:, 1] << 6 | top[:, 2] << 12 | a << 18 | b << 25).astype(np.uint32)
            m["W"] = w
            m["col"] = np.c_[np.full((len(u_), 3), 255, np.uint8), vg[u_]]
        elif sh:
            got = hair_shell(look, ff, sh[0], len(name) * 7 + skin)
            if got is not None:
                cs, vs, fs = got; n0 = len(m["v"])
                m.update(v=np.vstack([m["v"], vs + up]), n=np.vstack([m["n"], look.n[cs]]), u=np.vstack([m["u"], look.u[cs]]), f=np.vstack([m["f"], fs + n0]),
                         mats=np.r_[m["mats"], np.full(len(fs), len(m["materials"]))], src=np.r_[m["src"], cs], edge=np.r_[m["edge"], np.zeros(len(cs), bool)])
                m["materials"].append(dict(name=f"walker {name} hair shell", kind="hair", color=shell_pic, detail=d, **woven["hair"]))
                m["shell"] = len(fs)
        meshes.append(m)
    C = L["clips"]; stands = list(C.get("stand", [])); talk = list(C.get("talk", []))
    return dict(name=name, body=k, J=J, J0=J0, lift=lift, hip=float(J[0, 1]), meshes=meshes, walk=C.get("walk", "walk_m"), stands=stands, talk=talk,
                sets=np.round(crowd.srgb(np.clip(mult, 0, 1)), 4), set_choice=sets, strokes=round(strokes, 3), fabrics=fab, tall=L["tall"], pace=L["pace"], share=L["share"], kind=L["kind"],
                height=float((look.v[:, 1] + lift).max()))


def unpack(x):
    """the weights a corner word holds (v, bones)"""
    a, b, c = x & 63, (x >> 6) & 63, (x >> 12) & 63; wa, wb = ((x >> 18) & 127) / 127, ((x >> 25) & 127) / 127
    W = np.zeros((len(x), len(NAMES))); r = np.arange(len(x))
    np.add.at(W, (r, a), wa); np.add.at(W, (r, b), wb); np.add.at(W, (r, c), 1 - wa - wb)
    return W


# ---------------------------------------------------------------- where the first one walks

def ground_tile(i, j):
    """part ground's heights for walking in tile (i, j): heights (1024, 1024) and kinds, row r at scene z = 256 j - 128 + (r + .5) / 4, column c at
    x = 256 i - 128 + (c + .5) / 4 (engine/CONTRACT.md, ground.bin)"""
    b = (GROUND / f"ground@{i}_{j}" / "ground.bin").read_bytes()
    h = np.frombuffer(b, "<f4", 1024 * 1024).reshape(1024, 1024); k = np.frombuffer(b, np.uint8, 1024 * 1024, 1024 * 1024 * 4).reshape(1024, 1024)
    return h, k


def walk_line(x0, z0, length=24.0):
    """a straight line on the pavement near world (x0, z0), the one of every direction and place within 12 m that runs on the walk longest, with the
    ground's height every half metre"""
    h, k = ground_tile(0, 0)
    s = np.linspace(-length / 2, length / 2, int(length / .5) + 1)
    best = None
    for a in np.radians(np.arange(0, 180, 3)):
        d = np.array([math.cos(a), math.sin(a)]); side = np.array([-d[1], d[0]])
        for off in np.arange(-12, 12.01, .25):
            for along in np.arange(-6, 6.01, 1.5):
                P = np.array([x0, z0]) - crowd.ORIGIN[[0, 2]] + side * off + d * along + s[:, None] * d
                c = ((P[:, 0] + 128) * 4).astype(int); r = ((P[:, 1] + 128) * 4).astype(int)
                if not ((0 <= c).all() and (c < 1024).all() and (0 <= r).all() and (r < 1024).all()):
                    continue
                good = (k[r, c] == 3).mean()
                if best is None or good > best[0]:
                    best = (good, P, h[r, c])
    good, P, y = best
    return dict(pts=np.round(P, 3).ravel().tolist(), y=np.round(np.nan_to_num(y, nan=float(np.nanmedian(y))), 3).tolist(), on_walk=round(float(good), 3))


# ---------------------------------------------------------------- writing

def write(people, clips, walks, out, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    blob = open(out / "walkers.bin", "wb"); at = 0

    def put(a):
        nonlocal at
        b = np.ascontiguousarray(a).tobytes(); blob.write(b); here = at; at += len(b); return here
    meshes = []
    for q in people:
        for m in q["meshes"]:
            e = dict(name=m["name"], verts=len(m["v"]), tris=len(m["f"]), pos=put(m["v"].astype("<f4")), nrm=put(m["n"].astype("<f4")), uv=put(m["u"].astype("<f4")),
                     idx=put(m["f"].astype("<u4")), mats=put(m["mats"].astype("<u2")), materials=m["materials"])
            if "x" in m:
                e["x"] = put(m["x"].astype("<u4"))
            if "col" in m:
                e["col"] = put(np.ascontiguousarray(m["col"], np.uint8))
            meshes.append(e)
    blob.close()
    json.dump(dict(bin="walkers.bin", meshes=meshes, moving=[m["name"] for m in meshes]), open(out / "stage.json", "w"), indent=0)
    # the moves: bones, people, clips, and one binary file of all frames
    frames, cl = [], []
    for name, c in clips.items():
        h = c["hips"] / c["hip"]; first = sum(len(f) for f in frames)
        f = np.zeros((len(h), 4 + 4 * len(NAMES)))
        f[:, :3] = np.clip(np.round(h * 8192), -32768, 32767); f[:, 4:] = np.round(c["local"].reshape(len(h), -1) * 32767)
        frames.append(f)
        cl.append(dict(name=name, first=first, frames=len(h), loop=c["loop"], metres=round(c["metres"] / c["hip"], 5), seconds=round(c["seconds"], 4),
                       feet=c["feet"], made_for=c["made_for"]))
        if c.get("root") is not None:                                         # where the figure goes: per frame across, ahead (by the hips' height) and its turn
            r = c["root"]; cl[-1]["root"] = np.round(np.c_[r[:, :2] / c["hip"], r[:, 2:]], 4).ravel().tolist()
        if c.get("meets") is not None:
            cl[-1]["meets"] = c["meets"]
    allf = np.concatenate(frames).astype("<i2")
    allf.tofile(out / "moves.bin")
    data = dict(bones=[dict(name=n, parent=p, **({"bend": BEND[n]} if n in BEND else {})) for n, p in zip(NAMES, PARENT)], head=HEAD, tail=[HEAD, BI["tail1"], BI["tail2"]],
                people=[dict(name=q["name"], hip=round(q["hip"], 4), offsets=np.round([q["J"][b] - (q["J"][p] if p >= 0 else 0) for b, p in enumerate(PARENT)], 4).ravel().tolist(),
                             **({k: q[k] for k in ("clips", "tall", "pace", "share", "kind", "bike", "helmet") if k in q}),
                             **({"sets": q["sets"].ravel().tolist(), "height": round(q["height"], 3)} if "sets" in q else {}))
                        for q in people],
                clips=cl, walks=walks, frame_bytes=allf.shape[1] * 2, **(extra or {}))
    json.dump(data, open(out / "moves.json", "w"))
    return data


def check(name, c, J, m):
    """what a clip does on the body it was made for: when the heels come down, how far the soles slide where they stand"""
    c["feet"] = contacts(c["local"], c["hips"], J, c["seconds"])
    sl = soles(m, c, J)
    print(f"  {name}: {len(c['local'])} frames, {c['seconds']:.3f} s, {c['metres']:.3f} m a cycle ({c['metres'] / c['seconds']:.2f} m/s), heels down at {c['feet']}, "
          f"soles on the ground slide {sl[0] * 1e3:.1f} mm a frame at most, {sl[1] * 1e3:.1f} mm for 19 in 20 ({sl[2]} frames with some), "
          f"{sl[3] * 1e3:.1f} mm into the ground at most", flush=True)


# the crowd: its looks (looks.py) and the option of each one's palette for skin and hair, so that there are as many dark as light
CROWD = dict(m01=0, w01=3, w02=0, m07=2, w04=0, m05=2, w03=0, m08=0, m10=2, w11=3, m09=0, w20=0, w12=0, m15=0, w19=2, m24=1)


#: who of the crowd jogs too: those dressed nearest to it (leggings, a fleece, canvas shoes)
JOG = {"w02", "w19", "w03", "m07", "m24"}
#: who of the crowd rides a bicycle (walkers_ride.py): all but those in skirts (and who has something in hand)
RIDE = {"m01", "w02", "m07", "w04", "m05", "m08", "m10", "w11", "m09", "m15", "w19", "m24"}
#: and which of them has a helmet to put on (another head: walkers_ride.helmet()), in which of its colours: those with nothing on their heads
HELMET = dict(m01=0, w02=2, w04=4, m05=1, m09=3, w19=5)


def holds(q, far=.22):
    """whether a person carries something in a hand (corners that the hands bend, farther than `far` from both hands' joints at rest): they don't sit or lie"""
    m = q["meshes"][0]; W = m["W"]; J = q["J"]
    hand = W[:, [BI[b + s] for b in ("hand", "thumb", "fingers", "tips") for s in "LR"]].sum(1) > .9
    d = np.minimum(np.linalg.norm(m["v"] - J[BI["handL"]], axis=1), np.linalg.norm(m["v"] - J[BI["handR"]], axis=1))
    return int((hand & (d > far)).sum()) > 50


def main():
    import walkers_life, walkers_ride                                     # they take the skeleton from here
    names = [a.rstrip("!") for a in sys.argv[1:]] or ["m01"]
    names = [n for a in names for n in (CROWD if a == "crowd" else [a])]
    src = Source(); out = STAGE
    out.mkdir(parents=True, exist_ok=True)
    WEAVES.update(weaves.write(out))
    people, clips = [], {}
    for name in names:
        if name == "her":
            import pickle
            import walkers_her
            keep = out / "her_body.pkl"                                   # her body takes minutes; `her` again makes only her clips anew, `her!` both
            if keep.exists() and name + "!" not in sys.argv[1:]:
                q = pickle.loads(keep.read_bytes())
            else:
                q = walkers_her.body(out); q = {k: v for k, v in q.items() if k not in ("her", "M", "P")}; keep.write_bytes(pickle.dumps(q))
            people.append(q)
            print(f"her: hips at {q['hip']:.3f} m, {dict((m['name'], len(m['f'])) for m in q['meshes'])}", flush=True)
            # the farthest back her clothes reach between the ponytail's ends, near the middle (at rest, in the chest's axes as at rest)
            v = q["meshes"][0]["v"]; band = (np.abs(v[:, 0]) < .06) & (v[:, 1] > q["tip"][1]) & (v[:, 1] < q["J"][BI["tail1"], 1])
            back = float(v[band, 2].min())
            for cn, c in walkers_her.clips(q["J"], q["tip"], back).items():
                c["hip"] = q["hip"]; c["made_for"] = name; check(cn, c, q["J"], q["meshes"][0]); clips[cn] = c
            for cn in ("her_start", "her_stop", "her_stop_r"):
                if cn in clips and "her_walk" in clips:
                    clips[cn]["meets"] = meets(clips[cn], clips["her_walk"], q["J"])
                    m_ = clips[cn]["meets"]; print(f"  {cn} meets the walk: " + " ".join(f"{f}:{m_[f]:.3f}" for f in range(0, len(m_), 3)), flush=True)
            continue
        q = body(src, name, out, CROWD.get(name, 0)); people.append(q)
        tri = {m["name"]: len(m["f"]) for m in q["meshes"]}
        print(f"{name}: body type {q['body']}, hips at {q['hip']:.3f} m, {tri}, colour sets {q['set_choice']}, woven {q['fabrics']}, "
              f"hair following its strokes {q['strokes']:.0%}, shell over it {sum(m.get('shell', 0) for m in q['meshes'])} triangles", flush=True)
        # the clips as the crowd laid them on this body type: one of each for everybody of that type
        own = {}
        for role, names_ in (("walk", [q["walk"]]), ("stands", q["stands"]), ("talk", q["talk"])):
            own[role] = []
            for cn in names_:
                key = f"{cn}@{q['body']}"; own[role].append(key)
                if key in clips:
                    continue
                c = src.clip(q["body"], cn, q["J0"]); c["hips"][:, 1] += q["lift"]; c["hip"] = q["hip"]; c["made_for"] = name
                check(key, c, q["J"], q["meshes"][0])
                if role == "walk":                                        # the same as the crowd's own matrices? (the body's corners both ways)
                    M = src.c.moves[q["body"], src.c.clips[cn]["first"]]
                    bm = q["meshes"][0]; mine = skin(bm["v"], unpack(bm["x"]), *chain(c["local"][:1], c["hips"][:1], q["J"]), q["J"])[0]
                    theirs = crowd.Look(name).skin(M)[0][bm["src"]] + [0, q["lift"], 0]; e = np.linalg.norm(mine - theirs, axis=1)[~bm["edge"]]
                    print(f"  frame 0 against the crowd's own matrices (corners off the neck's edge): off by {np.median(e) * 1e3:.1f} mm in the middle, "
                          f"{np.percentile(e, 99) * 1e3:.1f} mm for 99 in 100, {e.max() * 1e3:.1f} mm at most", flush=True)
                clips[key] = c
        # at rest on seats and lawns (walkers_life.py): one set per body type, made on the first of that type who has nothing in hand; jogging for those
        # dressed nearest to it
        if not holds(q):
            own["rests"] = []
            for cn, c in walkers_life.life_clips(q["J"], clips[own["stands"][0]]).items():
                key = f"{cn}@{q['body']}"; own["rests"].append(key)
                if key not in clips:
                    c["hip"] = q["hip"]; c["made_for"] = name; check(key, c, q["J"], q["meshes"][0]); clips[key] = c
        if name in JOG:
            key = f"jog@{q['body']}"; own["jog"] = key
            if key not in clips:
                c = src.clip(q["body"], "jog", q["J0"]); c["hips"][:, 1] += q["lift"]; c["hip"] = q["hip"]; c["made_for"] = name
                check(key, c, q["J"], q["meshes"][0]); clips[key] = c
        # on a bicycle (the traffic's cyclists): one clip for each, fitted to their own legs and arms, and the size of bicycle it is for
        if name in RIDE and not holds(q):
            key = f"ride@{name}"; own["ride"] = key
            c = walkers_ride.ride_clip(q["J"], clips[own["stands"][0]], q["hip"], q["meshes"][0], log=lambda t: print(f"  {key}: {t}", flush=True))
            c["hip"] = q["hip"]; c["made_for"] = name; c["feet"] = []; clips[key] = c; q["bike"] = round(c["bike"], 4)
            if name in HELMET:
                hm, info = walkers_ride.helmet(q, walkers_ride.HELMET_COLOURS[HELMET[name]]); q["meshes"].append(hm); q["helmet"] = True
                print(f"  {hm['name']}: {info['tris']} triangles more, {info['size']:.2f} times the skull's size, {info['pressed']} corners of hair and scalp pressed in", flush=True)
        q["clips"] = dict(walk=own["walk"][0], stands=own["stands"], talk=own["talk"], rests=own.get("rests", []), jog=own.get("jog"), ride=own.get("ride"))
    walks = [walk_line(797.0, 2193.0)]
    print("walk:", walks[0]["on_walk"], "of it on the pavement", flush=True)
    write(people, clips, walks, out, dict(bike=walkers_ride.bike()))
    print("stage:", out, flush=True)


if __name__ == "__main__":
    main()

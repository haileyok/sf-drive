"""Part walkers: people who move. One mesh in its resting pose per body; the card bends it every frame from the bones' turns, which it works out
itself from the clips (moves_walkers.json, moves_walkers.bin); script only says which clips and how far into them (src/moves/walkers.ts).

    venv/bin/python engine/export/walkers.py [look ...]       -> STAGE: stage.json, walkers.bin, pictures, moves.json, moves.bin
    node engine/export/walkers.mjs                            -> parts/walkers

ONE skeleton for everybody (SKELETON: parents before children, at most 64). At rest every bone's turn is nil and its axes are those of the body
(x to the person's right, y up, z where they look), so a bone at rest is only a place: the offset from its parent. A person differs only by those
offsets and the height of the hips; every clip fits everybody.

A clip, 30 frames a second: per bone its turn against its parent as a quaternion, and the place of the hips divided by the height of the hips (a
looped clip walks on the spot: the way it covers is `metres`, per cycle and divided by the height of the hips, so that no foot slides).
moves.bin: Int16 little endian, per frame: hips x, y, z (/8192) and one unused, then per bone x, y, z, w (/32767).

A body's corner word `x`: bone a | b << 6 | c << 12 | weight of a << 18 | weight of b << 25 (shares of 127, c has the rest), heaviest first. The head
(with hair, eyes, lashes) is a mesh of its own, rigid on the head bone; the body's corners along its edge belong wholly to the head bone.

The bodies and clips here come from the crowd (people.py's sources): the looks as baked in their resting pose with their 24 bones, and the clips of
build_6 (motion capture of CMU and 100STYLE laid on the crowd's bodies; docs/CREDITS.md), turned into this skeleton's terms."""
import json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "blender/people"))
import people as crowd  # noqa: E402

STAGE = Path.home() / "scratch-ref/sf-drive/work/walkers/stage"
GROUND = Path.home() / "scratch-ref/sf-drive/engine/parts"
FPS = 30

SKELETON = [("hips", None), ("spine", "hips"), ("chest", "spine"), ("neck", "chest"), ("head", "neck")]
for _s in "LR":
    SKELETON += [(f"clav{_s}", "chest"), (f"uarm{_s}", f"clav{_s}"), (f"farm{_s}", f"uarm{_s}"), (f"hand{_s}", f"farm{_s}"),
                 (f"thumb{_s}", f"hand{_s}"), (f"fingers{_s}", f"hand{_s}"), (f"tips{_s}", f"fingers{_s}")]
for _s in "LR":
    SKELETON += [(f"thigh{_s}", "hips"), (f"shin{_s}", f"thigh{_s}"), (f"foot{_s}", f"shin{_s}"), (f"toe{_s}", f"foot{_s}")]
SKELETON += [("spare", "hips"), ("bag", "chest")]          # spare: the cloth between the legs (coats, skirts), half way between the thighs
NAMES = [n for n, _ in SKELETON]
PARENT = [NAMES.index(p) if p else -1 for _, p in SKELETON]
BI = {n: i for i, n in enumerate(NAMES)}
HEAD = BI["head"]
assert len(NAMES) <= 64 and all(p < i for i, p in enumerate(PARENT))
# the crowd's 24 bones (people.BONES) in this skeleton; its `tail` (hair behind the head) is the head's, rigid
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
            self._rest[body] = J
        return self._rest[body]

    def clip(self, body, name, J):
        """a crowd clip for body `body` in this skeleton's terms: local turns (frames, bones, 4), hips (frames, 3) in metres, seconds a cycle, metres a
        cycle; resampled to FPS, a looped clip without its last frame doubled"""
        c = self.c.clips[name]; M = self.c.moves[body, c["first"]:c["first"] + c["moments"]]          # (n, 24, 3, 4)
        n = len(M); G = quat(M[..., :3])                                                                   # turns against rest, per crowd bone
        # this skeleton's turns in the world (frames, bones, 4): the crowd's; the hand's own bones with the hand; spare half way between the thighs
        W = np.zeros((n, len(NAMES), 4))
        for i, b in enumerate(crowd.BONES):
            if b in BI and b != "spare":
                W[:, BI[b]] = G[:, i]
        for s in "LR":
            for b in ("thumb", "fingers", "tips"):
                W[:, BI[b + s]] = W[:, BI["hand" + s]]
        W[:, BI["spare"]] = slerp(W[:, BI["thighL"]], W[:, BI["thighR"]], np.full((n, 1), .5))
        for t in range(n):                                                                                  # one sign along time
            if t:
                W[t] *= np.sign((W[t] * W[t - 1]).sum(-1, keepdims=True) + 1e-12)
        hips = np.einsum("tij,j->ti", M[:, CB["hips"], :, :3], J[0]) + M[:, CB["hips"], :, 3]
        loop = c["stride"] > 0 or name.startswith(("walk", "jog"))
        frames = max(2, round(c["seconds"] * FPS))
        # resample: frame f at the crowd's moment f * n / frames (looped: wrapping round)
        s = np.arange(frames) * n / frames; i0 = np.floor(s).astype(int); u = (s - i0)[:, None]; i1 = (i0 + 1) % n if loop else np.minimum(i0 + 1, n - 1)
        Wr = np.stack([slerp(W[i0, b], W[i1, b], u) for b in range(len(NAMES))], 1)
        Hr = hips[i0] * (1 - u) + hips[i1] * u
        local = np.empty_like(Wr)
        for b, p in enumerate(PARENT):
            local[:, b] = Wr[:, b] if p < 0 else qmul(qconj(Wr[:, p]), Wr[:, b])
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
        for t in range(frames):
            local[t] *= np.where(local[t, :, 3:] < 0, -1, 1)                                                # w >= 0: the card turns signs to match anyway
        return dict(local=local, hips=Hr, seconds=frames / FPS, metres=c["stride"], loop=loop, world=Wr)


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


# ---------------------------------------------------------------- a body

def body(src, name, out):
    """one person of the crowd as a walker: body (bending) and head (rigid), in the resting pose; materials as people.py writes them for a look"""
    look = crowd.Look(name); L = src.c.looks[name]; k = L["body"]
    J = src.rest(k)
    W = np.zeros((len(look.v), len(NAMES)))
    for i, b in enumerate(FROM):
        W[:, b] += look.W[:, i]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    f = look.f; p = look.p
    head = np.isin(p[f], (1, 7)).any(1) | (W[f, HEAD].mean(1) > .5)
    fb, fh = f[~head], f[head]
    edge = np.intersect1d(np.unique(fb), np.unique(fh))
    W[edge] = 0; W[edge, HEAD] = 1
    pal = {kk: [float(c) for c in L["tint"][kk][0]] for kk in crowd.TINTED.values() if kk in L["tint"]}
    c, d = crowd.pictures(look, pal, out, f"walker_{name}")
    meshes = []
    for which, ff in (("body", fb), ("head", fh)):
        u_, inv = np.unique(ff, return_inverse=True); lf = inv.reshape(-1, 3)
        mats = np.array([crowd.MATS[int(q)] for q in p[ff[:, 0]]]); names = sorted(set(mats))
        m = dict(name=f"{name} {which}", v=look.v[u_], n=look.n[u_], u=look.u[u_], f=lf, mats=np.array([names.index(x) for x in mats]), src=u_, edge=np.isin(u_, edge),
                 materials=[dict(name=f"walker {name} {x}", kind=x, color=c, detail=d) for x in names])
        if which == "body":
            w = W[u_]; top = np.argsort(-w, 1)[:, :3]; tw = np.take_along_axis(w, top, 1); tw /= tw.sum(1, keepdims=True)
            a = np.round(tw[:, 0] * 127).astype(np.int64); b = np.minimum(np.round(tw[:, 1] * 127).astype(np.int64), 127 - a)
            m["x"] = (top[:, 0] | top[:, 1] << 6 | top[:, 2] << 12 | a << 18 | b << 25).astype(np.uint32)
            m["W"] = w
        meshes.append(m)
    return dict(name=name, body=k, J=J, hip=float(J[0, 1]), meshes=meshes, walk=L["clips"].get("walk", "walk_m"))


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

def write(people, clips, walks, out):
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
    allf = np.concatenate(frames).astype("<i2")
    allf.tofile(out / "moves.bin")
    data = dict(bones=[dict(name=n, parent=p) for n, p in zip(NAMES, PARENT)], head=HEAD,
                people=[dict(name=q["name"], hip=round(q["hip"], 4), offsets=np.round([q["J"][b] - (q["J"][p] if p >= 0 else 0) for b, p in enumerate(PARENT)], 4).ravel().tolist())
                        for q in people],
                clips=cl, walks=walks, frame_bytes=allf.shape[1] * 2)
    json.dump(data, open(out / "moves.json", "w"))
    return data


def main():
    names = sys.argv[1:] or ["m01"]
    src = Source(); out = STAGE
    out.mkdir(parents=True, exist_ok=True)
    people, clips = [], {}
    for name in names:
        q = body(src, name, out); people.append(q)
        tri = {m["name"]: len(m["f"]) for m in q["meshes"]}
        print(f"{name}: body type {q['body']}, hips at {q['hip']:.3f} m, {tri}", flush=True)
        cn = q["walk"]
        if cn not in clips:
            c = src.clip(q["body"], cn, q["J"]); c["hip"] = q["hip"]; c["made_for"] = name
            c["feet"] = contacts(c["local"], c["hips"], q["J"], c["seconds"])
            print(f"  {cn}: {len(c['local'])} frames, {c['seconds']:.3f} s, {c['metres']:.3f} m a cycle ({c['metres'] / c['seconds']:.2f} m/s), heels down at {c['feet']}, "
                  f"planted heel slides {slide(c['local'], c['hips'], q['J'], c['metres']) * 1e3:.1f} mm a frame at most", flush=True)
            # the same as the crowd's own matrices? (the body's corners both ways)
            M = src.c.moves[q["body"], src.c.clips[cn]["first"]]
            bm = q["meshes"][0]; mine = skin(bm["v"], unpack(bm["x"]), *chain(c["local"][:1], c["hips"][:1], q["J"]), q["J"])[0]
            theirs = crowd.Look(name).skin(M)[0][bm["src"]]; e = np.linalg.norm(mine - theirs, axis=1)[~bm["edge"]]
            print(f"  frame 0 against the crowd's own matrices (corners off the neck's edge): off by {np.median(e) * 1e3:.1f} mm in the middle, "
                  f"{np.percentile(e, 99) * 1e3:.1f} mm for 99 in 100, {e.max() * 1e3:.1f} mm at most", flush=True)
            clips[cn] = c
    walks = [walk_line(797.0, 2193.0)]
    print("walk:", walks[0]["on_walk"], "of it on the pavement", flush=True)
    write(people, clips, walks, out)
    print("stage:", out, flush=True)


if __name__ == "__main__":
    main()

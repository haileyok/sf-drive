"""Heads of ICT-FaceKit for the near crowd (close.py), as the player and the woman at the café table have them (blender/player/head.py): a mix of
ICT's identity shapes, its skull laid onto the crowd's skull (so that the look's hair, cap and headphones still sit where they sat), its neck laid onto
the crowd's neck; the crowd's own head goes.

    py heads.py fit <name>     ~/scratch-ref/sf-drive/work/player/near_<name>_head.npz (as head.py writes it, for thick.py, skin.py, eye.py)
                               and near_<name>.json (the person, as person.py's PEOPLE has them); WORK/near/<name>_fit.npz (the cut, the weights)

The head is built in the player's frame (z up, looking to -y), with its eyes where the player's are (so that the heights skin.py knows hold), and
taken back to the crowd's frame (y up, looking to +z) with the crowd's matrices of the pose."""
import json, os, pickle, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.spatial import cKDTree

from mh import BI, WORK, normals
from looks import LOOKS

PLAYER_CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../player")
sys.path.append(PLAYER_CODE)
import head as ict_head  # noqa: E402  (blender/player/head.py: laplacian, eyeball, MORPHS, EYES, SKIN)
from skin import L68  # noqa: E402
sys.path[:] = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(PLAYER_CODE)]
PW = os.path.expanduser("~/scratch-ref/sf-drive/work/player")
EYE_MID = np.array([0, -.1135, 1.5335])                       # where the player's eyes are (head.py): skin.py's heights hold for this place
R_CP = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])         # crowd -> player: x stays, y = -z, z = y


def line(name): return next(l for l in LOOKS if l["name"] == name)


def sphere(p):
    """middle and radius of the sphere through points"""
    q = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return q[:3], np.sqrt(q[3] + (q[:3] ** 2).sum())


def person(name, look, seed):
    """the person's numbers, as person.py has them for the player: identity (100 numbers of ICT), the face at rest, skin, eyes"""
    r = np.random.default_rng(seed)
    man = look["body"].startswith("man"); age = look.get("age", 35); race = np.array(look.get("as", {}).get("race") or (0, 0, 1), float)
    c = r.normal(0, .72, 100); c[0] = r.uniform(.9, 1.7) if not man else r.uniform(-.3, .7)
    tint = np.array(look["tint"]["skin"][0], float)
    lum = float(tint @ [.3, .6, .1])                             # the skin as the look's first palette has it (people.py gives the near view that one)
    mel = float(np.clip(.30 + (.45 - lum) / .22 * .75 + .04 * r.normal(), .18, 1.30))
    rest = {"eyeBlink_L": .04, "eyeBlink_R": .04, "eyeSquint_L": .06 + .04 * r.random(), "eyeSquint_R": .06 + .04 * r.random(),
            "mouthSmile_L": .04 + .12 * r.random(), "mouthSmile_R": .04 + .12 * r.random(), "mouthShrugLower": .08 + .10 * r.random()}
    if age > 55:
        rest |= {"mouthFrown_L": .10, "mouthFrown_R": .10, "browDown_L": .05, "browDown_R": .05}
    iris = [(.040, .026, .017), (.060, .036, .020), (.090, .060, .030), (.075, .085, .055), (.090, .120, .150), (.110, .140, .160)]
    w_ = np.array([3, 3, 2, 1, 1, .6]) * np.array([1, 1, 1, 1 - .9 * (1 - race[2]), 1 - .95 * (1 - race[2]), 1 - .95 * (1 - race[2])])
    hair = look["tint"].get("hair", [[.03, .02, .015]])[0]
    return dict(look=look["name"], coeffs=c.round(4).tolist(), rest=rest, touch=dict(nose=.05 * r.normal(), lips=.10 + .10 * race[0], chin=.05 * r.normal(), brow=1.0 + .4 * man),
                jaw=float(.93 + .05 * man + .02 * r.normal()), taper=float(.04 - .03 * man), head_scale=1.0, stature=1.0,
                skin=dict(melanin=round(mel, 3), blood=round(float(.20 + .06 * r.random() + .04 * race[2]), 3), freckles=float(.15 * race[2] * r.random()), seed=int(seed % 97 + 3)),
                iris=list(iris[r.choice(len(iris), p=w_ / w_.sum())]), hair=dict(color=list(hair), seed=int(seed % 13), lift=.007, loose=4, wisps=2), age=age, man=man,
                tint=tint.tolist(), beard=float(look.get("skin", {}).get("beard", 0)) if man else 0.0)


def ict(P):
    """ICT's head for the numbers P, in the player's frame, metres, before it is placed: head.py's mix, rest, jaw and touches"""
    D = np.load(f"{PW}/ict.npz"); names = list(D["names"]); turn = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1) * .01
    v = turn(D["v"].astype(np.float64) + np.tensordot(np.array(P["coeffs"]), D["identity"].astype(np.float64), 1))
    X = {n: turn(D["expression"][names.index(n)].astype(np.float64)) for n in set(sum(ict_head.MORPHS.values(), ())) | set(P["rest"])}
    v += sum(k * X[n] for n, k in P["rest"].items())
    c = [v[L68[k]] for k in (4, 12)]; w = sum(np.exp(-(((v - q) / [.040, .042, .034]) ** 2).sum(1)) for q in c); v[:, 0] *= 1 - (1 - P["jaw"]) * np.clip(w * 1.15, 0, 1)
    c = [v[L68[k]] for k in (5, 11)]; w = sum(np.exp(-(((v - q) / [.034, .040, .026]) ** 2).sum(1)) for q in c); v[:, 0] *= 1 - P.get("taper", 0) * np.clip(w * 1.1, 0, 1)
    k = P.get("touch", {}); at = lambda q, *r: np.exp(-(((v - q) / np.array(r)) ** 2).sum(1)); l = v[L68].copy()
    w = at(l[30], .015, .017, .020); y0 = (l[31, 1] + l[35, 1]) / 2; v[:, 1] += k.get("nose", 0) * np.clip(y0 - v[:, 1], -.02, .02) * w; v[:, 0] = l[30, 0] + (v[:, 0] - l[30, 0]) * (1 - .6 * k.get("nose", 0) * w); v[:, 2] += .012 * k.get("nose", 0) * w
    m = (l[62] + l[66]) / 2; w = at(m, .021, .016, .0105); v[:, 2] = m[2] + (v[:, 2] - m[2]) * (1 + k.get("lips", 0) * w); v[:, 1] -= .006 * k.get("lips", 0) * w
    w = at(l[8], .026, .030, .022); v[:, 0] = l[8, 0] + (v[:, 0] - l[8, 0]) * (1 - k.get("chin", 0) * w); v[:, 2] += .012 * k.get("chin", 0) * w
    v[:, 1] += .0010 * k.get("brow", 0) * (at(l[19], .017, .02, .007) + at(l[24], .017, .02, .007) + at((l[21] + l[22]) / 2, .012, .02, .008))
    return v, D, X


def eyes_of(v):
    """the middles of ICT's eyeballs, from the back half of each"""
    out = []
    for a, b in ict_head.EYES:
        e = v[a:b]; h = e[e[:, 1] > np.median(e[:, 1])]; out.append(sphere(h)[0])
    return np.array(out)


def surface(v, f, only=None, k=10):
    """nearest point on a triangle surface (its triangles with a corner of `only`): the closest point on each triangle round the k nearest corners,
    and the normal there, blended from the corners'. (The tangent plane of the nearest corner alone leaves steps a corner apart where the
    surface is coarse, as the crowd's neck is: lumps that came through the collar.)"""
    n = normals(v, f); f = f if only is None else f[only[f].any(1)]; c = np.flatnonzero(np.bincount(f.ravel(), minlength=len(v)) > 0); T = cKDTree(v[c])
    order = np.argsort(f.ravel(), kind="stable"); tri_of = order // 3; start = np.searchsorted(f.ravel()[order], np.arange(len(v) + 1))

    def near(p):
        _, i = T.query(p, k, workers=8); i = c[i]; best = np.full(len(p), np.inf); q = p.copy(); nq = np.zeros_like(p)
        cand = [np.unique(np.concatenate([tri_of[start[a]:start[a + 1]] for a in row])) for row in i]
        m = max(len(x) for x in cand); C = np.full((len(p), m), -1)
        for r, x in enumerate(cand): C[r, :len(x)] = x
        for j in range(m):
            ok = C[:, j] >= 0; t = f[C[ok, j]]; x, (u, w) = closest(p[ok], v[t[:, 0]], v[t[:, 1]], v[t[:, 2]])
            d = np.linalg.norm(x - p[ok], axis=1); b = d < best[ok]; r = np.flatnonzero(ok)[b]; best[r] = d[b]; q[r] = x[b]
            nq[r] = (n[t[b, 0]] * (1 - u[b] - w[b])[:, None] + n[t[b, 1]] * u[b][:, None] + n[t[b, 2]] * w[b][:, None])
        return q, nq / np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-12)
    return near


def closest(p, a, b, c):
    """closest points on triangles abc to p (rows), with their barycentric u (towards b) and w (towards c): Ericson, Real-Time Collision Detection 5.1.5"""
    ab, ac, ap = b - a, c - a, p - a; dot = lambda x, y: (x * y).sum(1)
    d1, d2 = dot(ab, ap), dot(ac, ap); bp = p - b; d3, d4 = dot(ab, bp), dot(ac, bp); cp = p - c; d5, d6 = dot(ab, cp), dot(ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.maximum(va + vb + vc, 1e-30); u = vb / den; w = vc / den                                        # inside
    t_ab = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3); t_ac = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    for cond, uu, ww in (((vc <= 0) & (d1 >= 0) & (d3 <= 0), t_ab, 0 * t_ab), ((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0 * t_ac, t_ac),
                         ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 1 - t_bc, t_bc),
                         ((d1 <= 0) & (d2 <= 0), 0., 0.), ((d3 >= 0) & (d4 <= d3), 1., 0.), ((d6 >= 0) & (d5 <= d6), 0., 1.)):
        u = np.where(cond, uu, u); w = np.where(cond, ww, w)
    return a + ab * u[:, None] + ac * w[:, None], (u, w)


def fit(name):
    L = line(name); d = pickle.load(open(WORK + f"stand/{name}_c.pkl", "rb")); P = d["pieces"]; sk = P[0]; J = d["J"]
    eye = next(p for p in P if p["kind"] == "eye")
    # the crowd's body in the player's frame, the eyes where the player's are
    x = sk["x"]; W = sk["W"]; f = sk["f"]
    ex = eye["x"]; cL = sphere(ex[ex[:, 0] < 0])[0]; cR = sphere(ex[ex[:, 0] > 0])[0]
    mid_c = (cL + cR) / 2; t = EYE_MID - R_CP @ mid_c
    to_p = lambda a: a @ R_CP.T + t
    b = to_p(x); jn, jh = to_p(J["neck"]), to_p(J["head"])
    headw = W[:, BI["head"]] + W[:, BI["neck"]]
    # chin of the crowd's head: the lowest point of the front of the face above the neck
    n_p = normals(b, f); front = (np.abs(b[:, 0]) < .012) & (n_p[:, 1] < -.5) & (b[:, 2] > jn[2] + .02) & (b[:, 2] < EYE_MID[2])
    chin_c = b[front][np.argmin(b[front][:, 2])]
    seed = sum(map(ord, name)) * 7 + 11
    Pp = person(name, L, seed)
    v, D, X = ict(Pp)
    e = eyes_of(v); mid_i = e.mean(0)
    chin_i = v[L68[8]]
    s_ipd = np.linalg.norm(cR - cL) / np.linalg.norm(e[1] - e[0])
    s_face = (EYE_MID[2] - chin_c[2]) / (mid_i[2] - chin_i[2])
    s = float(np.sqrt(s_ipd * s_face))
    v = (v - mid_i) * s + EYE_MID
    for k in X: X[k] = X[k] * s
    print(f"{name}: eyes {np.linalg.norm(cR - cL) * 1e3:.1f} mm apart (ICT {np.linalg.norm(e[1] - e[0]) * 1e3:.1f}), eyes to chin {(EYE_MID[2] - chin_c[2]) * 1e3:.0f} mm "
          f"(ICT {(mid_i[2] - chin_i[2]) * 1e3:.0f}); scale {s:.3f} (by the eyes {s_ipd:.3f}, by the face {s_face:.3f})", flush=True)
    # where on ICT's skin: face (stays as ICT has it), skull (onto the crowd's skull), neck edge (onto the crowd's neck), the rest between them
    SK = ict_head.SKIN; sv = v[:SK]; fs = D["f"][:11144]
    rel = sv - EYE_MID                                            # y: towards the back, z: up
    ears = [sv[np.argmax(sv[:, 0] * k * (sv[:, 2] > EYE_MID[2] - .063))] for k in (-1, 1)]
    ear = np.zeros(SK, bool)
    for q in ears:
        ear |= np.linalg.norm((sv - q) / [.020, .028, .036], axis=1) < 1.25
    face = (rel[:, 1] < -.012) & (rel[:, 2] < .052) & (rel[:, 2] > -.16)
    skull = (((rel[:, 1] > .025) & (rel[:, 2] > -.035)) | (rel[:, 2] > .075)) & ~ear
    cut = lambda r: s * (-.1985 + .30 * np.clip(r[..., 1] - .1135, 0, .06))   # ICT's skin ends here, low on the neck, as the player's: under the collar
    low = rel[:, 2] < cut(rel) + .057 * s                                    # and lies on the crowd's neck up to here (pose() puts it under the cloth)
    hb = surface(b, f, headw > .5)
    nb = surface(b, f)
    to_skull, _ = hb(sv[skull]); to_neck, nrm = nb(sv[low])
    to_neck = to_neck + nrm * .0004                              # a hair's breadth outside the crowd's neck, which stays under it
    Lp = ict_head.laplacian(SK, fs)
    w = np.zeros(SK); dsp = np.zeros((SK, 3))
    w[face] = 1e3; w[skull] = 1e3; w[low] = 1e3
    dsp[skull] = to_skull - sv[skull]; dsp[low] = to_neck - sv[low]
    M = (Lp @ Lp + sp.diags(w)).tocsc(); lu = sl.splu(M)
    move = np.stack([lu.solve(w * dsp[:, j]) for j in range(3)], 1)
    print(f"   skull moved by up to {np.linalg.norm(dsp[skull], axis=1).max() * 1e3:.1f} mm (median {np.median(np.linalg.norm(dsp[skull], axis=1)) * 1e3:.1f}), "
          f"neck edge by up to {np.linalg.norm(dsp[low], axis=1).max() * 1e3:.1f} mm; in between up to {np.linalg.norm(move[~(face | skull | low)], axis=1).max() * 1e3:.1f} mm", flush=True)
    v[:SK] = sv + move
    out = {"v": v, "f": D["f"], "u": D["vt"][D["ft"].clip(0)] * (D["ft"] >= 0)[..., None], "low": low}
    for m_, parts in ict_head.MORPHS.items(): out["m_" + m_] = sum(X[n] for n in parts)
    for s_, (a, b_) in zip("LR", ict_head.EYES):
        e_ = v[a:b_]; h = e_[e_[:, 1] > np.median(e_[:, 1])]; c, r = sphere(h); r *= 1e3
        front = v[a:b_, 1].min(); c = c.copy(); c[1] = front + (16.3 * r / 14.2) * 1e-3
        out["ev" + s_], out["ef"], out["eu"] = ict_head.eyeball(c, r); out["ec" + s_] = c
    pname = f"near_{name}"
    json.dump(Pp, open(f"{PW}/{pname}.json", "w"), indent=1)
    # ICT's skin as the player has it (export.py): face and back of the head, the neck down to `cut`; the crowd's skin above
    # that line and 15 mm more goes (the strip between lies under ICT's, which is laid onto it), and so do its eyes
    rel = v - EYE_MID; fc = np.concatenate([np.arange(0, 11144), np.arange(13226, 14034)])
    cf = rel[D["f"][fc, :3]].mean(1); keep_f = fc[cf[:, 2] > cut(cf)]
    q = D["f"][keep_f]; tri = np.vstack([q[q[:, 3] < 0][:, :3], q[q[:, 3] >= 0][:, [0, 1, 2]], q[q[:, 3] >= 0][:, [0, 2, 3]]])
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1); u_, c_ = np.unique(e, axis=0, return_counts=True)
    loop = np.unique(u_[c_ == 1]); loop = loop[rel[loop, 2] < -.08]                         # the lower edge of ICT's skin, round the neck
    ang = lambda p: np.arctan2(p[:, 0] - jn[0], p[:, 1] - jn[1])
    a_l = ang(v[loop]); o = np.argsort(a_l); a_l, z_l = a_l[o], v[loop][o, 2]
    a_s = np.r_[a_l - 2 * np.pi, a_l, a_l + 2 * np.pi]; z_s = np.r_[z_l, z_l, z_l]
    zb = np.interp(ang(b), a_s, z_s)
    above = (b[:, 2] > zb + .015) & (b[:, 2] > jn[2] - .03)
    gone = above[f].all(1)
    out["keep_f"] = keep_f
    np.savez(f"{PW}/{pname}_head.npz", **out)
    # ICT's weights: those of the nearest corner of the crowd's skin (rest), the head's own where its corner went
    i = cKDTree(b).query(v, workers=8)[1]; Wv = W[i].copy()
    keep_head = np.zeros(len(v), bool); keep_head[SK:] = True
    Wv[keep_head] = 0; Wv[keep_head, BI["head"]] = 1
    os.makedirs(WORK + "near", exist_ok=True)
    # glasses sit on ICT's nose: how far ICT's bridge is ahead of the crowd's (the crowd's rest frame, along z)
    br = to_crowd(v[L68[27]][None], t)[0]; xc = x[(np.abs(x[:, 0]) < .006) & (np.abs(x[:, 1] - br[1]) < .006) & (headw > .5)]
    bridge = float(br[2] - xc[:, 2].max()) if len(xc) else 0.0
    np.savez(WORK + f"near/{name}_fit.npz", gone=gone, W=Wv.astype(np.float32), R=R_CP, t=t, scale=s, chin=chin_c, bridge=bridge)
    print(f"   the crowd's head: {gone.sum()} of {len(f)} triangles go; written {PW}/{pname}_head.npz", flush=True)
    return v, out


def pose(name):
    """ICT's head posed as close.py posed the body: skinned with the weights fit found, smoothed over its neck, and where its neck still comes
    through the collar of what the look wears, back under it (bake.tuck) -> WORK/near/<name>_posed.npz (v: every corner of ICT, the look's posed frame)"""
    import bake
    from saddle import NAMES
    fit_ = np.load(WORK + f"near/{name}_fit.npz"); D = np.load(f"{PW}/near_{name}_head.npz")
    J = pickle.load(open(WORK + f"stand/{name}_c.pkl", "rb"))["J"]; d = pickle.load(open(WORK + f"posed/{name}_c.pkl", "rb")); T, Q = d["rest"]
    M = np.stack([np.c_[T[n], Q[n] - T[n] @ J[n]] for n in NAMES])[:24]
    W = fit_["W"].astype(float); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    SK = ict_head.SKIN; rel = D["v"][:SK] - EYE_MID
    W[:SK] = neck_weights(W[:SK], rel, D["f"][:11144], D["low"])
    x = to_crowd(D["v"], fit_["t"]); A = np.einsum("vb,bij->vij", W, M); v = np.einsum("vij,vj->vi", A[:, :, :3], x) + A[:, :, 3]
    P = d["pieces"]; over = bake.worn_over(P, 0); neck = np.flatnonzero(rel[:, 2] < -.09)
    y = bake.tuck(v[neck], over, .0015, most=.006, times=2); moved = np.linalg.norm(y - v[neck], axis=1); v[neck] = y
    np.savez(WORK + f"near/{name}_posed.npz", v=v, M=M)
    print(f"   {name}'s head posed; {int((moved > 1e-5).sum())} corners of its neck under the collar, by up to {moved.max() * 1e3:.1f} mm", flush=True)


def neck_weights(W, rel, quads, low):
    """the nearest corner of the crowd's skin gives the throat its chin's weights (the head), so that it swings out through the collar when the head
    bends: the weights stay the crowd's on the head above the jaw and on the band laid onto its neck, and run smoothly (harmonic) in between"""
    jaw = np.interp(rel[:, 1], [-.05, -.026, .004, .026, .05, .12], [-.110, -.110, -.098, -.068, -.050, -.045])
    fixed = low | ((rel[:, 2] > jaw + .003) & (W[:, BI["head"]] > .9))
    e = np.vstack([quads[:, [k, (k + 1) % 4]] for k in range(4)]); e = e[(e >= 0).all(1) & (e < len(W)).all(1)]
    n = len(W); A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1
    L = (sp.diags(A.sum(1).A1) - A).tocsr(); fr = np.flatnonzero(~fixed); fx = np.flatnonzero(fixed)
    if not len(fr): return W
    lu = sl.splu(L[fr][:, fr].tocsc()); W = W.copy(); W[fr] = np.stack([lu.solve(-(L[fr][:, fx] @ W[fx, j])) for j in range(W.shape[1])], 1)
    W = np.clip(W, 0, None); return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def to_crowd(p, t):
    """from the player's frame (as fit placed the head) back to the crowd's rest frame"""
    return (p - t) @ R_CP


if __name__ == "__main__":
    what, name = sys.argv[1], sys.argv[2]
    dict(fit=fit, pose=pose)[what](name)

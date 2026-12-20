"""Head of a person: ICT's shapes mixed, set onto the body of the CC0 bundle, its lower edge laid onto the body's skin.
   head.py <person>  ->  WORK/<person>_head.npz: v (all of ICT's corners, metres, z up, looks to -y), blink etc. as offsets, f, u"""
import sys, os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK, identity

from skin import L68
SKIN = 11248                                                  # corners of face, back of the head and neck
EYES = ((21451, 22221), (23021, 23791))                       # outside of the eyeballs with the cornea
MORPHS = {"blink": ("eyeBlink_L", "eyeBlink_R"), "smile": ("mouthSmile_L", "mouthSmile_R", "cheekSquint_L", "cheekSquint_R"),
          "brow": ("browInnerUp_L", "browInnerUp_R", "browOuterUp_L", "browOuterUp_R"), "open": ("jawOpen",)}


def laplacian(n, f):
    """uniform weights are enough: only displacements are smoothed"""
    q = f[(f >= 0).all(1)]; t = f[(f < 0).any(1)][:, :3]
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]], t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); A = (A + A.T).tocsr()
    return sp.diags(np.asarray(A.sum(1)).ravel()) - A


def closest(p, v, f):
    """nearest point of a finely divided surface: the nearest corner is good to half a millimetre there, its tangent plane gives the rest"""
    q = f[:, :4]; n = np.zeros_like(v); c = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    for j in range(4): np.add.at(n, q[:, j], c)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    i = cKDTree(v).query(p)[1]; d = ((v[i] - p) * n[i]).sum(1)
    return p + n[i] * d[:, None], n[i]


def eyeball(c, r0, seg=48):
    """white and cornea in one skin, middle c, looking to -y. Corner numbers: place, texture (round map: angle from the pole / 180 degrees)"""
    a = np.radians(np.r_[0, 3, 6, 9, 12, 15, 18, 20.5, 22.5, 24.5, 26.5, 28.5, 31, 34, 39, 46, 54, 63, 73, 84, 96, 108]); k = r0 / 14.2
    t = 8.0 * np.cos(a) + np.sqrt(np.maximum(8.3 ** 2 - (8 * np.sin(a)) ** 2, 0)); d = t - 14.2; r = (14.2 + .5 * (d + np.sqrt(d * d + .10))) * k        # the bulge meets the white in a soft furrow
    h = np.arange(seg) * 2 * np.pi / seg; v = [c + [0, -r[0] * 1e-3, 0]]; u = [[.5, .5]]
    for i in range(1, len(a)):
        for g in h: v.append(c + 1e-3 * r[i] * np.array([np.sin(a[i]) * np.cos(g), -np.cos(a[i]), np.sin(a[i]) * np.sin(g)])); u.append([.5 + a[i] / np.pi * np.cos(g), .5 + a[i] / np.pi * np.sin(g)])
    f = [(0, 1 + j, 1 + (j + 1) % seg, -1) for j in range(seg)]
    for i in range(len(a) - 2):
        p, q = 1 + i * seg, 1 + (i + 1) * seg
        f += [(p + j, q + j, q + (j + 1) % seg, p + (j + 1) % seg) for j in range(seg)]
    return np.array(v), np.array(f), np.array(u)


def build(name):
    P = PEOPLE[name]; D = np.load(f"{WORK}/ict.npz"); B = np.load(f"{WORK}/body.npz")
    names = list(D["names"]); turn = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1) * .01 * P["head_scale"]
    v = turn(D["v"].astype(np.float64) + np.tensordot(identity(name), D["identity"].astype(np.float64), 1))
    X = {n: turn(D["expression"][names.index(n)].astype(np.float64)) for n in set(sum(MORPHS.values(), ())) | set(P["rest"])}
    v += sum(k * X[n] for n, k in P["rest"].items())
    # narrower at the corners of the jaw, fading out to the ears, the chin and the neck
    c = [v[L68[k]] for k in (4, 12)]; w = sum(np.exp(-(((v - q) / [.040, .042, .034]) ** 2).sum(1)) for q in c); v[:, 0] *= 1 - (1 - P["jaw"]) * np.clip(w * 1.15, 0, 1)
    c = [v[L68[k]] for k in (5, 11)]; w = sum(np.exp(-(((v - q) / [.034, .040, .026]) ** 2).sum(1)) for q in c); v[:, 0] *= 1 - P.get("taper", 0) * np.clip(w * 1.1, 0, 1)       # and towards the chin
    mid = (v[EYES[0][0]:EYES[0][1]].mean(0) + v[EYES[1][0]:EYES[1][1]].mean(0)) / 2
    v += np.array([0, -.1135, 1.5335]) - mid
    # small corrections by hand: nose shorter and slimmer, lips fuller, chin narrower, brow bone flatter
    k = P.get("touch", {}); at = lambda q, *r: np.exp(-(((v - q) / np.array(r)) ** 2).sum(1)); l = v[L68].copy()
    w = at(l[30], .015, .017, .020); y0 = (l[31, 1] + l[35, 1]) / 2; v[:, 1] += k.get("nose", 0) * np.clip(y0 - v[:, 1], -.02, .02) * w; v[:, 0] = l[30, 0] + (v[:, 0] - l[30, 0]) * (1 - .6 * k.get("nose", 0) * w); v[:, 2] += .012 * k.get("nose", 0) * w
    m = (l[62] + l[66]) / 2; w = at(m, .021, .016, .0105); v[:, 2] = m[2] + (v[:, 2] - m[2]) * (1 + k.get("lips", 0) * w); v[:, 1] -= .006 * k.get("lips", 0) * w
    w = at(l[8], .026, .030, .022); v[:, 0] = l[8, 0] + (v[:, 0] - l[8, 0]) * (1 - k.get("chin", 0) * w); v[:, 2] += .012 * k.get("chin", 0) * w
    v[:, 1] += .0010 * k.get("brow", 0) * (at(l[19], .017, .02, .007) + at(l[24], .017, .02, .007) + at((l[21] + l[22]) / 2, .012, .02, .008))
    # the lower edge lies on the body, the neck in between gives way smoothly
    b, bf = B["v2"].astype(np.float64), B["f2"]; keep = b[:, 2] > 1.2; f = D["f"]
    s = v[:SKIN]; fs = f[:11144]; to, _ = closest(s, b, bf)
    jaw = s[:, 2] + .35 * (s[:, 1] + .06)                      # the border between neck and head runs up towards the back
    low = s[:, 2] < 1.392 + .12 * np.clip(s[:, 1] + .04, 0, .1); high = jaw > 1.452
    L = laplacian(SKIN, fs); w = np.where(low, 1e3, np.where(high, 1e3, 0)); d = np.where(low[:, None], to - s, 0)
    M = (L @ L + sp.diags(w)).tocsc(); lu = sl.splu(M); s += np.stack([lu.solve(w * d[:, j]) for j in range(3)], 1)
    print(name, "neck moved by up to %.1f mm at the edge, %.1f mm in between" % (np.linalg.norm(d, axis=1).max() * 1e3, 0))
    v[:SKIN] = s
    out = {"v": v, "f": f, "u": D["vt"][D["ft"].clip(0)] * (D["ft"] >= 0)[..., None], "low": low}
    for m, parts in MORPHS.items(): out["m_" + m] = sum(X[n] for n in parts)
    for s_, (a, b) in zip("LR", EYES):                          # the ball that fits ICT's: from its back half
        e = v[a:b]; h = e[e[:, 1] > np.median(e[:, 1])]; q = np.linalg.lstsq(np.c_[2 * h, np.ones(len(h))], (h ** 2).sum(1), rcond=None)[0]; r = np.sqrt(q[3] + (q[:3] ** 2).sum()) * 1e3
        front = v[a:b, 1].min(); c = q[:3].copy(); c[1] = front + (16.3 * r / 14.2) * 1e-3; print("eye", s_, c.round(4), "radius %.2f mm" % r)
        out["ev" + s_], out["ef"], out["eu"] = eyeball(c, r); out["ec" + s_] = c
    np.savez(f"{WORK}/{name}_head.npz", **out)
    e = [v[a:b].mean(0) for a, b in EYES]; print("eyes", *[x.round(4) for x in e], "crown %.3f" % s[:, 2].max(), "chin %.3f" % s[(abs(s[:, 0]) < .01) & (s[:, 1] < -.10), 2].min())


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "girl")

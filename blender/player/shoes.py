"""Low trainers round the foot of the base mesh: shoes.py <person> -> WORK/<person>_shoe.npz (her left one; the right one is its mirror picture)
   x n uv f part (0 sole, 1 upper, 2 tongue, 3 laces, 4 lining), s: place in the shoe's own frame (across to the outside, forward from the heel, up), metres. Ground at z = -sole below the foot."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import WORK
from cloth import norm

HEEL, DIR, LEN = np.array([.1214, .0896]), np.array([.2233, -.9747]), .2345
SOLE = .022                                                     # how high the foot stands
L = LEN + .023; K = lambda s, x, y: np.interp(s, x, y)


def smoothed(x, y, n=400, w=9):
    s = np.linspace(0, 1, n); v = np.interp(s, x, y); k = np.hanning(w * 2 + 1); k /= k.sum(); p = np.pad(v, w, mode="reflect", reflect_type="odd"); return s, np.convolve(p, k, "valid")


LAT = smoothed([0, .02, .06, .14, .25, .40, .55, .68, .80, .89, .95, .985, 1], [0, .013, .0225, .0310, .0335, .0350, .0400, .0440, .0425, .0355, .0245, .0130, 0], w=5)
MED = smoothed([0, .02, .06, .14, .25, .40, .55, .68, .80, .89, .95, .985, 1], [0, .013, .0225, .0310, .0325, .0325, .0370, .0440, .0480, .0440, .0335, .0185, 0], w=5)


def outline(n):
    """points round the sole, from the heel over the outside to the toe and back inside: across, forward (0..1 of the length)"""
    s = (1 - np.cos(np.linspace(0, np.pi, 400))) / 2; a = np.stack([np.interp(s, *LAT), s * L], 1); b = np.stack([-np.interp(s, *MED), s * L], 1)[::-1]; p = np.vstack([a, b[1:-1]]); q = np.vstack([p, p[:1]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, d[-1], n + 1); return np.stack([np.interp(t, d, q[:, k]) for k in (0, 1)], 1), d[-1]


def spring(y): return .010 * np.clip((y / L - .72) / .28, 0, 1) ** 2 + .002 * np.clip((.08 - y / L) / .08, 0, 1) ** 2      # toe and heel stand up a little


def grid(P, uv, part, wrap=True):
    """P (rows, n+1, 3)"""
    r, n = P.shape[:2]; i = (np.arange(r - 1)[:, None] * n + np.arange(n - 1)[None]).ravel(); return P.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)]), np.full(r * n, part)


def build(n=88):
    O, per = outline(n); mid = np.stack([np.zeros(n + 1), np.clip(O[:, 1], .035, L - .045)], 1); inn = lambda d: O + norm(mid - O) * np.minimum(d, np.linalg.norm(mid - O, axis=1) * .9)[:, None]; u = np.linspace(0, 1, n + 1); y = O[:, 1] / L; sp = spring(O[:, 1]); parts = []
    # sole: bottom, rounded edge, wall with a groove and a lip, up to where the upper goes in
    hs = K(y, [0, .3, .6, .85, 1], [.0275, .0245, .0225, .0215, .0225]); rows = []; V = []
    for d, z, v in ((.030, 0, 0), (.006, 0, .10), (.0018, .0012, .14), (.0002, .0040, .18), (-.0006, .0090, .24), (-.0007, .0135, .30), (.0002, .0142, .32), (.0002, .0152, .34), (-.0007, .0160, .36), (-.0004, 1.0, .44), (.0008, 1.02, .46), (.0032, 1.0, .50)):
        zz = np.where(z >= .99, hs * z, z) + sp * (1 if d < .02 else .8); rows.append(np.c_[inn(d), zz]); V.append(np.full(n + 1, v))
    parts.append(grid(np.array(rows), np.stack([np.tile(u, (len(V), 1)), np.array(V) * .5], -1), 0))
    # upper: from the sole's edge up to the opening. The opening runs round the ankle and down both sides of the tongue
    rim = np.zeros((n + 1, 3)); side = np.sign(O[:, 0] + 1e-9); half = np.interp(y, [0, .05, .15, .30, .38, .44, .56, .67, .70], [0, .020, .0275, .0285, .0225, .0165, .0135, .0115, 0]); ys = y.copy()
    f = y > .70; ys[f] = .70 - .0005; half = np.where(f, 0.0115 * np.clip((1 - y) / .30, 0, 1) ** .6 * 1.0, half); rim[:, 0] = side * half + .0015; rim[:, 1] = np.where(f, .70, np.maximum(y, .012)) * L
    rim[:, 1] = np.where(f, (.672 + .028 * (1 - np.clip((1 - y) / .30, 0, 1)) ** .5) * L, rim[:, 1])
    rim[:, 2] = np.interp(ys, [0, .06, .16, .28, .38, .46, .56, .70], [.094, .088, .078, .079, .0885, .0835, .0735, .0580]); base = np.c_[inn(.0030), hs - .001 + sp]; rows, V = [], []; m = 15
    out = np.c_[norm(O - mid), np.zeros(n + 1)]; d = rim - base; ln = np.linalg.norm(d, axis=1); t0 = np.c_[out[:, :2] * .10, np.ones(n + 1)] * (ln * np.interp(y, [0, .2, .6, .85, 1], [1.0, 1.0, 1.15, 1.25, 1.35]))[:, None]
    t1 = np.c_[-out[:, :2] * np.interp(y, [0, .12, .3, .45, .7, 1], [.10, .25, .45, .95, 1.1, 1.1])[:, None], np.interp(y, [0, .3, .45, .7, 1], [1.1, .8, .45, .42, .40])] * ln[:, None]
    for k in range(m):
        t = k / (m - 1); h = (2 * t ** 3 - 3 * t * t + 1, t ** 3 - 2 * t * t + t, -2 * t ** 3 + 3 * t * t, t ** 3 - t * t); rows.append(base * h[0] + t0 * h[1] + rim * h[2] + t1 * h[3]); V.append(np.full(n + 1, .5 + .40 * t))
    # rolled edge: padding round the ankle, a cut edge beside the laces
    pad = np.interp(y, [0, .30, .42, 1], [.0032, .0032, .0010, .0008])[:, None]; inw = np.c_[-out[:, :2], np.zeros(n + 1)]; inw[f] = [0, -1, -.2]; top = rows[-1]
    for a, b, v in ((.45, .75, .925), (1.2, .85, .94), (1.9, .2, .955), (2.1, -1.2, .97), (1.8, -4.5, .985), (1.2, -9., 1.)): rows.append(top + inw * pad * a + np.array([0, 0, 1]) * pad * b); V.append(np.full(n + 1, v))
    up = np.array(rows); parts.append(grid(up, np.stack([np.tile(u, (len(V), 1)), np.array(V)], -1), 1))
    # tongue: a tongue-shaped pad under the slit, standing out at the top
    a, b = np.linspace(-1, 1, 9), np.linspace(0, 1, 14); ty = np.interp(b, [0, 1], [.725, .325]) * L; tz = np.interp(b, [0, .12, .4, .75, .9, 1], [.0475, .0555, .0710, .0860, .0980, .1075]) + .000; tw = np.interp(b, [0, .5, .8, .94, 1], [.018, .022, .0255, .0245, .0190]); T = np.zeros((14, 9, 3)); T[..., 0] = a[None] * tw[:, None] + .0015; T[..., 1] = ty[:, None] - .006 * (a ** 2)[None] * 0; T[..., 2] = tz[:, None] - (a ** 2)[None] * np.interp(b, [0, .6, 1], [.010, .012, .009])[:, None]
    n1 = np.zeros_like(T); n1[..., 2] = .7; n1[..., 1] = .7 * np.interp(b, [0, 1], [.5, 1.6])[:, None]; back = T - norm(n1) * .0055 * 1.0; rows = np.concatenate([back[:, :1], T, back[:, -1:]], 1); rows = np.concatenate([rows, (back[-1:, :] * 1.0)[:, [0] + list(range(9)) + [8]]], 0); r, c = rows.shape[:2]
    uv = np.stack(np.broadcast_arrays(.02 + .30 * np.linspace(0, 1, c)[None], np.linspace(0, 1, r)[:, None] * .23 + .005), -1) + [0, 1.0]; parts.append(grid(rows, uv, 2))
    # laces: flat bands from eyelet to eyelet, six rows, and a bow
    P = up[14]; lat = np.flatnonzero((O[:, 0] > 0) & ~f); med = np.flatnonzero((O[:, 0] < 0) & ~f)
    def eye(k, s, off=.0065):                                   # eyelet k (0 at the toes) on side s: a point on the upper beside the edge
        yy = (.655 - .052 * k) * L; ids = lat if s > 0 else med; i = ids[np.argmin(np.abs(P[ids, 1] - yy))]; q = up[12:15, i]; return q[2] + norm(q[1] - q[2]) * off, norm(np.cross(up[14, (i + 1) % n] - up[14, i - 1], up[13, i] - up[14, i]))
    def band(line, up_, w, lab, th=.0011):
        line = np.asarray(line); t = norm(np.gradient(line, axis=0)); up_ = norm(up_ - t * (up_ * t).sum(1, keepdims=True)); sd = np.cross(t, up_); prof = np.array([[-1, 0], [-.7, .9], [0, 1.15], [.7, .9], [1, 0], [0, -.7], [-1, 0]]); G = line[:, None] + sd[:, None] * (prof[None, :, :1] * w / 2) + up_[:, None] * (prof[None, :, 1:] * th); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        uv = np.stack(np.broadcast_arrays(.36 + .06 * np.linspace(0, 1, 7)[None], 1.0 + .005 + L_[:, None] / .30 * .23), -1); parts.append(grid(G, uv, 3))
    for k in range(6):
        (p, a1), (q, b1) = eye(k, 1), eye(k, -1)
        for s, (e, ne), (e2, ne2) in ((1, (p, a1), eye(min(k + 1, 5), -1)), (-1, (q, b1), eye(min(k + 1, 5), 1))) if k < 5 else ((1, (p, a1), (q, b1)),):
            t = np.linspace(0, 1, 9)[:, None]; ln = e * (1 - t) + e2 * t; ln[:, 2] += (.0050 + (.0014 if s > 0 else 0)) * np.sin(np.pi * t[:, 0]) + .0012; ln[0, 2] -= .002; ln[-1, 2] -= .002; band(ln, np.tile([0, .45, .9], (9, 1)), .0068, 0)
    c = (eye(5, 1)[0] + eye(5, -1)[0]) / 2 + [0, .001, .0075]
    for s in (1, -1):
        t = np.linspace(0, 1, 15)[:, None]; an = t[:, 0] * 2 * np.pi; r = .019; loop = c + np.stack([s * (.021 * (1 - np.cos(an)) / 2 * 1.25), .004 + .011 * np.sin(an) + .010 * (1 - np.cos(an)) / 2, -.006 * (1 - np.cos(an)) / 2 + .002 * np.sin(an)], 1); band(loop, np.tile([0, .35, .95], (15, 1)), .0062, 0)
        t = t[:9]; e = c + np.stack([s * .004 + s * .024 * t[:, 0] ** .8, .003 + .024 * t[:, 0], .001 - .017 * t[:, 0] ** 1.5], 1); band(e, np.tile([s * .3, .35, .9], (9, 1)), .0055, 0)
    kn = np.linspace(0, 1, 7)[:, None]; band(c + np.stack([0 * kn[:, 0], -.004 + .010 * kn[:, 0], .0025 * np.sin(np.pi * kn[:, 0])], 1), np.tile([0, .3, .95], (7, 1)), .0085, 0, .0022)
    v, uv, f, part = [], [], [], []; at = 0
    for a, b, c_, d in parts: v.append(a); uv.append(b); f.append(c_ + at); part.append(d); at += len(a)
    v, uv, f, part = np.vstack(v), np.vstack(uv), np.vstack(f), np.concatenate(part)
    a, b, c_ = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; f = f[np.linalg.norm(np.cross(b - a, c_ - a), axis=1) > 1e-10]; return v, uv, f, part


def orient(v, f, part):
    """outwards: away from the middle of the shoe for the closed parts, up for the bands"""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); m = v[f].mean(1); p = part[f[:, 0]]; mid = np.c_[np.zeros(len(m)), np.clip(m[:, 1], .035, L - .045), np.full(len(m), .02)]
    for k in range(4): q = p == k; s = (n[q] * (m[q] - mid[q])).sum(); f[q] = f[q][:, ::-1] if s < 0 else f[q]
    return f


if __name__ == "__main__":
    name = sys.argv[1]; s, uv, f, part = build(); f = orient(s, f, part)[:, ::-1];   # the shoe's own frame is left-handed
    R = np.array([-DIR[1], DIR[0]]); x = np.zeros_like(s); h = HEEL - DIR * .0115; x[:, :2] = h + s[:, 1:2] * DIR + s[:, :1] * R; x[:, 2] = s[:, 2] - SOLE; key = np.round(s, 6); _, one = np.unique(key, axis=0, return_inverse=True); one = one.ravel()
    n = np.zeros((one.max() + 1, 3)); fn = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3): np.add.at(n, one[f[:, k]], fn)
    n = norm(n)[one]; np.savez(f"{WORK}/{name}_shoe.npz", x=x, n=n, uv=uv, f=f, part=part, s=s, one=np.arange(len(x)), len=L); print("shoe", len(x), len(f), np.bincount(part[f[:, 0]]))

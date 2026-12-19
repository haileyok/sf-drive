"""Cut a building outline into parts with flat, gabled, hipped or sloping roofs, from the 0.5 m lidar surface.

The outline is laid in its own axes (u, v). A region starts as the whole outline with the best single roof. Then, as long
as it pays, it is cut in two along u or v, or a rectangle that stands above or below the roof is carved out of it.
All borders between parts are therefore straight and square to the building.
"""
from __future__ import annotations

import numpy as np
import shapely
from numba import njit
from shapely.geometry import Polygon

CAP = 2.0  # m: a cell that is off by more counts as off by this much, so towers and wells do not drown the rest
FLAT, GABLE_U, GABLE_V, HIP, SHED_V, SHED_U = range(6)


@njit(cache=True, nogil=True)
def _flat(z, w, n):
    """Best constant under capped absolute error: the better of the median and the fullest 0.4 m band."""
    lo, hi = 1e9, -1e9
    for k in range(n):
        lo, hi = min(lo, z[k]), max(hi, z[k])
    m = int((hi - lo) / 0.1) + 1
    h = np.zeros(m + 1)
    tot = 0.0
    for k in range(n):
        h[int((z[k] - lo) / 0.1)] += w[k]
        tot += w[k]
    acc, med = 0.0, lo
    for b in range(m):
        acc += h[b]
        if acc >= tot / 2:
            med = lo + (b + 0.5) * 0.1
            break
    best, mode, run = -1.0, med, 0.0
    for b in range(m):
        run += h[b]
        if b >= 4:
            run -= h[b - 4]
        if run > best:
            best, mode = run, lo + (b - 1) * 0.1
    s, t = 0.0, 1e-9
    for k in range(n):
        if abs(z[k] - mode) < 0.35:
            s += z[k] * w[k]
            t += w[k]
    mode = s / t if t > 1e-8 else mode
    c1 = c2 = 0.0
    for k in range(n):
        c1 += w[k] * min(abs(z[k] - med), CAP)
        c2 += w[k] * min(abs(z[k] - mode), CAP)
    return (c1, med) if c1 < c2 else (c2, mode)


@njit(cache=True, nogil=True)
def _linear(z, w, f, n, a0):
    """Robust y = a + s f, starting from cells near a0."""
    a, s = a0, 0.0
    for it in range(6):
        sw = sf = sz = sff = sfz = 0.0
        lim = 5.0 if it == 0 else (3.0 if it == 1 else 1.5)
        for k in range(n):
            r = abs(z[k] - a - s * f[k])
            if r > lim:
                continue
            q = w[k] / max(r, 0.12) if it else w[k]
            sw += q
            sf += q * f[k]
            sz += q * z[k]
            sff += q * f[k] * f[k]
            sfz += q * f[k] * z[k]
        det = sw * sff - sf * sf
        if sw <= 0 or det < 1e-6 * sw * sw:
            return 1e18, a, s
        s = (sw * sfz - sf * sz) / det
        a = (sz - s * sf) / sw
    c = 0.0
    for k in range(n):
        c += w[k] * min(abs(z[k] - a - s * f[k]), CAP)
    return c, a, s


@njit(cache=True, nogil=True)
def fit(Z, W, u0, u1, v0, v1, cell, slopes):
    """Best roof for the cells of a rectangle. Returns cost (m3), kind, a, s, count, extents of the valid cells."""
    n = 0
    m = (u1 - u0) * (v1 - v0)
    z, w = np.empty(m), np.empty(m)
    U, V = np.empty(m), np.empty(m)
    umin, umax, vmin, vmax = 1e9, -1e9, 1e9, -1e9
    for i in range(u0, u1):
        for j in range(v0, v1):
            if W[i, j] > 0:
                z[n], w[n], U[n], V[n] = Z[i, j], W[i, j], i, j
                n += 1
                umin, umax, vmin, vmax = min(umin, i), max(umax, i), min(vmin, j), max(vmax, j)
    if n < 6:
        return 0.0, -1, 0.0, 0.0, n, umin, umax, vmin, vmax
    A = cell * cell
    c, a = _flat(z, w, n)
    best = (c * A, FLAT, a, 0.0)
    if not slopes or c < 0.12 * n:
        return best[0], best[1], best[2], best[3], n, umin, umax, vmin, vmax
    # half extents in metres, with the eroded rim put back
    hu, hv = (umax - umin + 1) * cell / 2 + 0.4, (vmax - vmin + 1) * cell / 2 + 0.4
    cu, cv = (umin + umax) / 2, (vmin + vmax) / 2
    f = np.empty(m)
    pen = 1.5 + 0.03 * n * A  # a sloping roof must explain clearly more than a flat one
    for kind in range(1, 6):
        # outlines and lidar disagree by up to a metre, so the ridge may sit a little off the middle
        off, ck, ak, s = 0.0, 1e18, 0.0, 0.0
        for step in range(5 if kind in (GABLE_U, GABLE_V) else 1):
            o = (0.0, 0.5, -0.5, 1.0, -1.0)[step]
            if step == 3 and off <= 0 or step == 4 and off >= 0:
                continue
            for k in range(n):
                du, dv = abs(U[k] - cu) * cell, abs(V[k] - cv) * cell
                if kind == GABLE_U:
                    f[k] = abs((V[k] - cv) * cell - o)
                elif kind == GABLE_V:
                    f[k] = abs((U[k] - cu) * cell - o)
                elif kind == HIP:
                    f[k] = min(hu - du, hv - dv)
                elif kind == SHED_V:
                    f[k] = (V[k] - cv) * cell
                else:
                    f[k] = (U[k] - cu) * cell
            c1, a1, s1 = _linear(z, w, f, n, a)
            if c1 < ck:
                off, ck, ak, s = o, c1, a1, s1
        rise = abs(s) * (hv if kind == GABLE_U else hu if kind == GABLE_V else min(hu, hv) if kind == HIP
                         else 2 * hv if kind == SHED_V else 2 * hu)
        if kind in (GABLE_U, GABLE_V):
            if s > -0.14 or s < -2.2 or rise < 0.7 or min(hu, hv) < 1.4:
                continue
        elif kind == HIP:
            if s < 0.14 or s > 2.2 or rise < 0.7 or min(hu, hv) < 1.6:
                continue
        elif abs(s) < 0.07 or abs(s) > 1.8 or rise < 0.8:
            continue
        cost = ck * A + pen * (1.0 if kind in (GABLE_U, GABLE_V) else 1.4)
        if cost < best[0] and cost < 0.8 * c * A:
            best = (cost, kind, ak, s)
    return best[0], best[1], best[2], best[3], n, umin, umax, vmin, vmax


@njit(cache=True, nogil=True)
def surface(kind, a, s, i, j, umin, umax, vmin, vmax, cell):
    if kind == FLAT:
        return a
    cu, cv = (umin + umax) / 2, (vmin + vmax) / 2
    du, dv = abs(i - cu) * cell, abs(j - cv) * cell
    if kind == GABLE_U:
        return a + s * dv
    if kind == GABLE_V:
        return a + s * du
    if kind == HIP:
        hu, hv = (umax - umin + 1) * cell / 2 + 0.4, (vmax - vmin + 1) * cell / 2 + 0.4
        return a + s * max(0.0, min(hu - du, hv - dv))
    if kind == SHED_V:
        return a + s * (j - cv) * cell
    return a + s * (i - cu) * cell


@njit(cache=True, nogil=True)
def best_cut(Z, W, u0, u1, v0, v1, cell, slopes, minw):
    """Best straight cut of a rectangle: cost of the two halves, axis, position."""
    best, ax, at = 1e18, -1, 0
    for axis in range(2):
        lo, hi = (u0, u1) if axis == 0 else (v0, v1)
        if hi - lo < 2 * minw:
            continue
        step = 1 if hi - lo <= 40 else 2 if hi - lo <= 90 else 4
        bk, bc = -1, 1e18
        ks = list(range(lo + minw, hi - minw + 1, step))
        for ph in range(2):
            if ph == 1:
                if step == 1 or bk < 0:
                    break
                ks = [k for k in range(max(lo + minw, bk - step + 1), min(hi - minw, bk + step - 1) + 1)]
            for k in ks:
                if axis == 0:
                    p, q = fit(Z, W, u0, k, v0, v1, cell, slopes), fit(Z, W, k, u1, v0, v1, cell, slopes)
                else:
                    p, q = fit(Z, W, u0, u1, v0, k, cell, slopes), fit(Z, W, u0, u1, k, v1, cell, slopes)
                if p[4] < 12 or q[4] < 12:
                    continue
                c = p[0] + q[0]
                if c < bc:
                    bc, bk = c, k
        if bc < best:
            best, ax, at = bc, axis, bk
    return best, ax, at


@njit(cache=True, nogil=True)
def best_box(S, minw):
    """Rectangle with the largest sum of S (Kadane over all row ranges). Returns sum, i0, i1, j0, j1."""
    nu, nv = S.shape
    best = (0.0, 0, 0, 0, 0)
    acc = np.empty(nv)
    pre = np.empty(nv + 1)
    for i0 in range(nu):
        acc[:] = 0
        for i1 in range(i0, nu):
            for j in range(nv):
                acc[j] += S[i1, j]
            if i1 - i0 + 1 < minw:
                continue
            pre[0] = 0
            for j in range(nv):
                pre[j + 1] = pre[j] + acc[j]
            lowest, at = 1e18, 0
            for j in range(minw, nv + 1):
                if pre[j - minw] < lowest:
                    lowest, at = pre[j - minw], j - minw
                if pre[j] - lowest > best[0]:
                    best = (pre[j] - lowest, i0, i1 + 1, at, j)
    return best


@njit(cache=True, nogil=True)
def residual_score(Z, W, u0, u1, v0, v1, m, cell, sign, tau):
    S = np.zeros((u1 - u0, v1 - v0))
    for i in range(u0, u1):
        for j in range(v0, v1):
            if W[i, j] > 0:
                r = sign * (Z[i, j] - surface(int(m[1]), m[2], m[3], i, j, m[5], m[6], m[7], m[8], cell))
                S[i - u0, j - v0] = W[i, j] * (max(-CAP, min(CAP, r)) - tau)
            else:
                S[i - u0, j - v0] = -0.02
    return S


def segment(Z, W, cell, slopes=True, max_parts=8, lam=5.0, minw=4):
    """Cut the grid into regions. Returns [(u0,u1,v0,v1, fit, carved boxes)]."""
    W = W.copy()
    nu, nv = Z.shape
    todo = []

    def make(W, box):
        """A region: its own weight mask, best roof and best next move."""
        m = fit(Z, W, *box, cell, slopes)
        if m[1] < 0:
            return None
        r = {"W": W, "box": box, "m": m, "gain": 0.0, "move": None}
        if m[0] < lam:
            return r
        u0, u1, v0, v1 = box
        c, ax, at = best_cut(Z, W, *box, cell, slopes, minw)
        if ax >= 0 and m[0] - c > lam:
            r["gain"], r["move"] = m[0] - c, ("cut", ax, at)
        for sign in (1, -1):
            S = residual_score(Z, W, *box, m, cell, sign, 0.6)
            # large grids: look at half resolution
            q = 1
            while S.shape[0] * S.shape[0] * S.shape[1] > 6e7:
                a, b = S.shape[0] // 2 * 2, S.shape[1] // 2 * 2
                S = S[:a, :b].reshape(a // 2, 2, b // 2, 2).sum((1, 3))
                q *= 2
            s, i0, i1, j0, j1 = best_box(S, max(1, minw // q))
            if s * cell * cell < lam * 0.8:
                continue
            i0, i1, j0, j1 = u0 + i0 * q, u0 + i1 * q, v0 + j0 * q, v0 + j1 * q
            if i0 - u0 < minw - 1:
                i0 = u0
            if u1 - i1 < minw - 1 + q:
                i1 = u1
            if j0 - v0 < minw - 1:
                j0 = v0
            if v1 - j1 < minw - 1 + q:
                j1 = v1
            if (i0, i1, j0, j1) == box:
                continue
            W1 = W.copy()
            W1[i0:i1, j0:j1] = 0
            a, b = fit(Z, W1, *box, cell, slopes), fit(Z, W, i0, i1, j0, j1, cell, slopes)
            if a[4] < 12 or b[4] < 12:
                continue
            g = m[0] - a[0] - b[0]
            if g > lam and g > r["gain"] * 0.98:
                r["gain"], r["move"] = g, ("box", i0, i1, j0, j1)
        return r

    first = make(W, (0, nu, 0, nv))
    if first is None:
        return []
    regs = [first]
    while len(regs) < max_parts:
        k = max(range(len(regs)), key=lambda q: regs[q]["gain"])
        r = regs[k]
        if r["move"] is None:
            break
        u0, u1, v0, v1 = r["box"]
        if r["move"][0] == "cut":
            _, ax, at = r["move"]
            bs = [(u0, at, v0, v1), (at, u1, v0, v1)] if ax == 0 else [(u0, u1, v0, at), (u0, u1, at, v1)]
            new = [make(r["W"], b) for b in bs]
            for b, n in zip(bs, new):
                if n:
                    n["carved"] = [c for c in r.get("carved", [])]
        else:
            _, i0, i1, j0, j1 = r["move"]
            W1 = r["W"].copy()
            W1[i0:i1, j0:j1] = 0
            new = [make(W1, r["box"]), make(r["W"], (i0, i1, j0, j1))]
            if new[0]:
                new[0]["carved"] = r.get("carved", []) + [(i0, i1, j0, j1)]
            if new[1]:
                new[1]["carved"] = r.get("carved", [])
        if any(n is None for n in new):
            r["gain"], r["move"] = 0.0, None
            continue
        regs[k:k + 1] = new
    return [(*r["box"], r["m"], r.get("carved", [])) for r in regs]


def frame(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])  # world (x, z) -> (u, v)


def roof_parts(poly, theta, sample, ground, max_parts=8, lam=5.0, slopes=True, rim=0.45):
    """poly: outline (world x/z). sample(x, z) -> (surface, weight). ground: elevation of the ground at the building.

    Returns [{poly, kind, y1, ridge, axis}], open courts left out, and the mean error of the roofs in metres.
    """
    R = frame(theta)
    P = shapely.transform(poly, lambda a: a @ R.T)
    u0, v0, u1, v1 = P.bounds
    cell = 0.5 if poly.area < 5000 else 1.0
    nu, nv = max(3, int(np.ceil((u1 - u0) / cell))), max(3, int(np.ceil((v1 - v0) / cell)))
    uu, vv = u0 + (np.arange(nu) + 0.5) * cell, v0 + (np.arange(nv) + 0.5) * cell
    U, V = np.meshgrid(uu, vv, indexing="ij")
    inner = P.buffer(-rim)
    if inner.is_empty or inner.area < 0.35 * P.area:
        inner = P.buffer(-0.15)
    shapely.prepare(inner)
    inside = shapely.contains_xy(inner, U.ravel(), V.ravel()).reshape(nu, nv)
    xz = np.column_stack([U.ravel(), V.ravel()]) @ R
    z, w = sample(xz[:, 0], xz[:, 1])
    Z, W = z.reshape(nu, nv).astype(float), w.reshape(nu, nv).astype(float)
    W[~inside | ~np.isfinite(Z)] = 0
    Z = np.where(np.isfinite(Z), Z, 0.0)
    regs = segment(Z, W, cell, slopes, max_parts, lam)
    if not regs:
        return [], None
    # cuts snap to corners of the outline that are close by
    pts = np.concatenate([np.asarray(r.coords) for r in (P.exterior, *P.interiors)])

    def snap(k, n, o, col):
        if k <= 0:
            return o - 5
        if k >= n:
            return o + n * cell + 5
        c = o + k * cell
        d = np.abs(pts[:, col] - c)
        i = np.argmin(d)
        return pts[i, col] if d[i] < 0.7 else c

    def box(b):
        return shapely.box(snap(b[0], nu, u0, 0), snap(b[2], nv, v0, 1), snap(b[1], nu, u0, 0), snap(b[3], nv, v0, 1))

    out, cost, cnt = [], 0.0, 0
    for r in regs:
        m = r[4]
        g = box(r[:4])
        for c in r[5]:
            g = g.difference(box(c))
        g = g.intersection(P)
        cost, cnt = cost + m[0], cnt + m[4]
        for q in shapely.get_parts(g):
            if q.geom_type == "Polygon" and q.area > 0.5:
                out.append(_part(q, m, cell, u0, v0, ground))
    out = _merge(out)
    back = []
    for p in out:
        if p["y1"] - ground < 2.2 and p["ridge"] is None or (p["ridge"] or 0) - ground < 2.2 and p["ridge"] is not None:
            continue
        p["poly"] = shapely.transform(p["poly"], lambda a: a @ R)
        if p["dir"] is not None:
            d = np.array(p["dir"]) @ R
            p["axis"] = float(np.arctan2(d[0], d[1]))
        back.append(p)
    return back, cost / max(cnt * cell * cell, 1e-6)


def _part(q, m, cell, u0, v0, ground):
    kind, a, s = int(m[1]), m[2], m[3]
    b = q.bounds
    hu, hv = (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
    # centre of the roof in the frame, and the shift of the part's own centre from it
    cu, cv = u0 + ((m[5] + m[6]) / 2 + 0.5) * cell, v0 + ((m[7] + m[8]) / 2 + 0.5) * cell
    p = {"poly": q, "kind": "flat", "y1": a, "ridge": None, "dir": None}
    if kind == GABLE_U:
        p |= {"kind": "gable", "ridge": a, "y1": a + s * hv, "dir": (1.0, 0.0)}
    elif kind == GABLE_V:
        p |= {"kind": "gable", "ridge": a, "y1": a + s * hu, "dir": (0.0, 1.0)}
    elif kind == HIP:
        sq = 0.8 < hu / hv < 1.25
        p |= {"kind": "pyramid" if sq else "hip", "y1": a, "ridge": a + s * min(hu, hv),
              "dir": (1.0, 0.0) if hu >= hv else (0.0, 1.0)}
    elif kind in (SHED_U, SHED_V):
        h, c = (hv, (b[1] + b[3]) / 2 - cv) if kind == SHED_V else (hu, (b[0] + b[2]) / 2 - cu)
        mid = a + s * c
        d = (0.0, 1.0) if kind == SHED_V else (1.0, 0.0)
        p |= {"kind": "shed", "y1": mid - abs(s) * h, "ridge": mid + abs(s) * h, "dir": tuple(-np.sign(s) * np.array(d))}
    return p


def _merge(parts):
    """Join slivers to a neighbour, and flat neighbours of nearly the same height."""
    def shared(a, b):
        return a["poly"].buffer(0.02).intersection(b["poly"]).area / 0.02 if a["poly"].distance(b["poly"]) < 0.01 else 0.0

    def join(k, j):
        g = shapely.union_all([parts[k]["poly"], parts[j]["poly"]], grid_size=0.001)
        if g.geom_type != "Polygon":
            return False
        parts[j]["poly"] = g
        del parts[k]
        return True

    again = True
    while again and len(parts) > 1:
        again = False
        for k in sorted(range(len(parts)), key=lambda k: parts[k]["poly"].area):
            p = parts[k]
            sliver = p["poly"].area < 3 or p["poly"].buffer(-0.45).is_empty
            nb = sorted(((shared(p, q), j) for j, q in enumerate(parts) if j != k), reverse=True)
            nb = [(s, j) for s, j in nb if s > 0.3]
            if sliver and nb:
                if join(k, nb[0][1]):
                    again = True
                    break
            elif p["kind"] == "flat":
                c = [(s, j) for s, j in nb if s > 1.0 and parts[j]["kind"] == "flat" and abs(parts[j]["y1"] - p["y1"]) < 0.55]
                if c:
                    s, j = c[0]
                    A, B = p["poly"].area, parts[j]["poly"].area
                    y = (p["y1"] * A + parts[j]["y1"] * B) / (A + B)
                    if join(k, j):
                        parts[j - (j > k)]["y1"] = y
                        again = True
                        break
    return parts

"""Retaining walls between the sidewalk and lots that lie higher or lower.

Called by ground_surface.py (`python ground_surface.py walls` repeats only this). The lidar's 1 m terrain turns a wall into a
ramp; here the ramp becomes a wall again. Along every line where paving meets a lot, the lot's level is read from the terrain
a metre or two inside and compared with the sidewalk's plane. Where they differ and no building stands on the line, a RUN
of wall is made:

  p      (n, 2) points on the lot line, world metres, the lot on the left
  foot   sidewalk height there, kerb included            top   underside of the cap
  back   the lot's height just behind the wall           s     metres along the run
  off    mitred offset directions into the lot           cap, over, thick   sizes of cap, overhang and wall
  look   what it is made of and its colour (LOOKS)

`build` also returns the lots' height field, which runs level with the walls' tops, and how deep each cell lies behind a wall.
"""
from __future__ import annotations

import pickle

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
from scipy.spatial import cKDTree
from shapely.geometry import box

import ground_levels as gl
from common import CORE, WORK
from ground_curbs import buildings, parcels
from ground_profile import bil
from heightfield import NX, NZ, X0, Z0

CURB_H = 0.15
STEP = 0.5                     # sampling along the lines
UP, KEEP = 0.40, 0.25          # a wall starts where the levels differ by UP and goes on down to KEEP
NATURAL = 0.70                 # the same for parks and hillsides
SHORT, GAP = 1.5, 1.25         # no wall shorter, no gap narrower
LONE = 2.0, 3.0                # nor one that stands alone, between lots and beside untended ground: the slope does without it
PAVED = {"sidewalk", "brick", "curbtop", "median", "tactile"}
# what walls are made of, as the ground shader numbers it; the second number is one of 8 colours
POURED, BOARDS, STUCCO, BRICK, STONE = range(5)
LOOKS = dict(yard=(0.34, 0.10, 0.32, 0.14, 0.10), lot=(0.50, 0.18, 0.16, 0.08, 0.08), wild=(0.25, 0.30, 0.0, 0.0, 0.45))       # shares of each
LOTS = {"lot", "path", "pitch", "parking", "grass", "dirt", "rock", "meadow", "ivy", "weeds"}
WILD = {"grass", "dirt", "rock", "meadow", "ivy", "weeds"}


def median_nan(f):
    """The gaps of a cell or two in a line of heights, closed by their neighbours."""
    i = np.arange(len(f))
    ok = np.isfinite(f)
    if not ok.any():
        return f
    j = np.interp(i, i[ok], f[ok])
    d = np.abs(i[:, None] - i[ok][None]).min(1) if len(f) < 4000 else np.zeros(len(f))
    return np.where(d <= 3, j, np.nan)


def lot_lines():
    """Directed lines between paving and lots, lot on the left: [(coordinates, is it wild ground)]."""
    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    seg, kind = [], []
    for f, lv in zip(S["faces"], S["level"]):
        if lv or f[3] not in PAVED | LOTS:
            continue
        g = shapely.geometry.polygon.orient(f[2])
        for r in [g.exterior] + list(g.interiors):
            c = np.round(np.asarray(r.coords) * 1000).astype(np.int64)
            seg.append(np.concatenate([c[:-1], c[1:]], 1))
            kind.append(np.full(len(c) - 1, 0 if f[3] in PAVED else 2 if f[3] in WILD else 1))
    seg, kind = np.concatenate(seg), np.concatenate(kind)
    lot, pav = kind > 0, kind == 0
    rev = {tuple(s) for s in seg[pav][:, [2, 3, 0, 1]].tolist()}
    out = []
    for wild in (1, 2):
        ls = [((a, b), (c, d)) for a, b, c, d in seg[kind == wild].tolist() if (a, b, c, d) in rev]
        m = shapely.line_merge(shapely.multilinestrings([np.array(l) / 1000 for l in ls]), directed=True)
        out += [(np.asarray(g.coords), wild == 2) for g in shapely.get_parts(m)]
    return out


def building_grid():
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    n = int(CORE[2] - CORE[0] + 128) * 2
    t = Affine(0.5, 0, CORE[0] - 64, 0, 0.5, CORE[1] - 64)
    return rasterize([(g.buffer(0.1), 1) for g, _ in buildings()], (n, n), transform=t, dtype=np.uint8), CORE[0] - 64, CORE[1] - 64


def sample_line(c, wild):
    """Points every STEP metres, corners kept, with unit normals to the left."""
    d = np.diff(c, axis=0)
    ln = np.hypot(*d.T)
    ok = ln > 1e-6
    c, d, ln = np.vstack([c[:-1][ok], c[-1:]]), d[ok], ln[ok]
    P, N, C = [], [], []
    for a, v, l in zip(c, d, ln):
        n = max(int(round(l / STEP)), 1)
        t = np.arange(n) / n
        P.append(a + v * t[:, None])
        N.append(np.tile([-v[1] / l, v[0] / l], (n, 1)))
        C.append(np.arange(n) == 0)
    P.append(c[-1:])
    N.append(N[-1][-1:])
    C.append(np.array([True]))
    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


def look(who, where):
    """(material, colour) of an owner's walls: `who` is any number that stands for the owner."""
    r = np.random.default_rng(int(who) * 7919 + 13).random(2)
    m = int(np.searchsorted(np.cumsum(LOOKS[where]), r[0] * 0.9999))
    return min(m, 4), int(r[1] * 8)


def intervals(m):
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


STAIR = 0.35                   # a step in a wall's top is one that can be seen, or there is none
RUN = 3.5                      # metres between two steps
CLIMB = 0.045                  # from here on a street climbs, and the wall along it goes with it


def level_top(s, y, foot, along):
    """The top's line where the ground behind lies at y: level, or parallel to the street if that climbs and the wall belongs to it (along), and where
    the ground leaves that line for long, one clear step up or down. Never a slope of its own: a wall whose top follows the ground looks like a row of
    gables. [[from, to, heights of the points between]]"""
    y, n = np.asarray(y, float), len(s)
    k = np.polyfit(s, foot, 1)[0] if n > 3 else 0.0
    base = gaussian_filter(np.asarray(foot, float), 3.0 / STEP, mode="nearest") if along and abs(k) > CLIMB and s[-1] > 6 else np.zeros(n)
    d = median_filter(y - base, 5, mode="nearest")
    # the best row of level pieces: what they miss the ground by, and a fixed price for each step
    least = max(int(RUN / STEP), 2)
    q = np.unique(np.r_[np.arange(0, n - 1, max(least // 2, 1)), n - 1])
    q = q[(q == 0) | (q == n - 1) | ((q >= least) & (q <= n - 1 - least))]
    cost, back = np.full(len(q), np.inf), np.zeros(len(q), int)
    cost[0] = 0
    for j in range(1, len(q)):
        for i in range(j):
            if q[j] - q[i] < least and not (i == 0 and j == len(q) - 1) or q[j] - q[i] > 160:
                continue
            e = d[q[i]:q[j] + 1]
            c = cost[i] + np.abs(e - np.median(e)).sum() * STEP + 2.4
            if c < cost[j]:
                cost[j], back[j] = c, i
    if not np.isfinite(cost[-1]):
        cut = [0, n - 1]
    else:
        cut = [len(q) - 1]
        while cut[-1]:
            cut.append(back[cut[-1]])
        cut = [int(q[c]) for c in cut[::-1]]
    mid = lambda a, b: float(np.median(d[a:b + 1]))
    while len(cut) > 2:                                       # a step of a hand's breadth is no step
        v = [mid(a, b) for a, b in zip(cut[:-1], cut[1:])]
        w = np.abs(np.diff(v))
        if w.min() >= STAIR:                                  # nor is there a short piece that sticks out above, or below, both its neighbours
            odd = [i for i in range(1, len(v) - 1) if (v[i] - v[i - 1]) * (v[i] - v[i + 1]) > 0 and s[cut[i + 1]] - s[cut[i]] < 9]
            if not odd:
                break
            i = min(odd, key=lambda i: min(w[i - 1], w[i]))
            del cut[i if w[i - 1] < w[i] else i + 1]
            continue
        del cut[int(w.argmin()) + 1]
    return [[s[a], s[b], base[a:b + 1] + mid(a, b)] for a, b in zip(cut[:-1], cut[1:])]


def build(street, upper, yards=(), others=(), level=None, banks=None):
    """yards: polygons that ground_yards.py looks after; others: its walls; level: like `street`, with the edge of the paving levelled, for the foot
    of the walls. Where there is a wall is said by the ground as it is: levelled, every bank would look like one. banks: the height of planted ground
    that a wall holds between two streets, NaN elsewhere (ground_banks.shelf)."""
    h = np.load(WORK / "ground_h_in.npy", mmap_mode="r")
    soft = gaussian_filter(np.array(h, np.float32), 0.7) - CURB_H
    bg, bx, bz = building_grid()
    if banks is not None:
        held = np.isfinite(banks)
        soft, upper = np.where(held, banks, soft), np.where(held, banks, upper)

    def built(p):
        i, k = ((p[..., 0] - bx) * 2).astype(int), ((p[..., 1] - bz) * 2).astype(int)
        return bg[np.clip(k, 0, bg.shape[0] - 1), np.clip(i, 0, bg.shape[1] - 1)] > 0

    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    away = shapely.unary_union([gl.zone_poly(n) for n in gl.ZONES]).buffer(16)
    shapely.prepare(away)
    front = shapely.STRtree(list(yards)) if len(yards) else None
    par = [g for g, _ in parcels()]
    pst = shapely.STRtree(par)
    probe = np.arange(0.25, 4.3, 0.25)
    runs, tot = [], 0.0
    for c, wild in lot_lines():
        if len(c) < 2:
            continue
        p, n, corner = sample_line(c, wild)
        tot += len(p) * STEP
        foot, base = bil(street if level is None else level, p) + CURB_H, bil(street, p) + CURB_H
        # room behind the line until a building starts or the lot ends
        q = p[:, None] + n[:, None] * probe[None, :, None]
        inlot = np.isin(cls[np.clip(np.rint(q[..., 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(q[..., 0] - X0).astype(int), 0, NX - 1)], (0, 5))
        stop = built(q) | (~inlot & (probe > 1.3))
        room = np.where(stop.any(1), probe[stop.argmax(1)] - 0.25, 4.25)
        near = np.where(room >= 1.9, 1.5, room * 0.75)
        far = np.minimum(np.maximum(near, room - 0.4), 3.2)
        y1, y2 = bil(soft, p + n * near[:, None]), bil(soft, p + n * far[:, None])
        with np.errstate(all="ignore"):
            slope = np.where(far - near > 0.8, (y2 - y1) / (far - near), 0.0)
        # back to the line along the lot's own slope; the terrain model still ramps a little there
        slope = np.clip(slope, -0.45, 0.45) if not wild else slope
        back = y1 - near * slope * (1.0 if wild else 0.5) + CURB_H
        # never beyond what the survey has around the line
        around = bil(soft, p[:, None] + n[:, None] * np.arange(-0.5, 2.6, 0.5)[None, :, None]) + CURB_H
        low, high = around.min(1) - 0.1, around.max(1) + 0.1
        back = np.clip(back, low, high)
        if banks is not None:
            f = p + n * 0.6
            f = banks[np.clip(np.rint(f[:, 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(f[:, 0] - X0).astype(int), 0, NX - 1)] + CURB_H
            f = np.where(np.isfinite(f) | (len(f) < 9), f, median_nan(f))
            held_ = np.isfinite(f)
            back, slope, room = np.where(held_, f, back), np.where(held_, 0.0, slope), np.where(held_, np.maximum(room, 1.0), room)
            low, high = np.where(held_, f - 0.02, low), np.where(held_, f + 0.02, high)
            # a street up there, close behind the wall: it needs a parapet
            q = p[:, None] + n[:, None] * np.arange(1.0, 5.6, 0.5)[None, :, None]
            up_ = cls[np.clip(np.rint(q[..., 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(q[..., 0] - X0).astype(int), 0, NX - 1)] == 1
            guard = held_ & (up_ & (np.abs(bil(street if level is None else level, q) + CURB_H - np.where(held_, f, 0)[:, None]) < 0.45)).any(1)
        open_ = (room >= 0.75) & ~shapely.contains_xy(away, *p.T) & (np.abs(back - base) < 9)
        if front is not None:
            open_[front.query(shapely.points(p + n * 0.15), predicate="intersects")[0]] = False
        # a steep hillside is no wall: there the line back to the paving is long and says little
        steep = near * np.maximum(np.abs(slope) - 0.4, 0) if wild else np.zeros(len(p))
        for a, b in intervals(open_):
            if b - a < 4:
                continue
            lim = NATURAL + float(np.median(steep[a:b])) if wild else UP
            dy = median_filter(back[a:b] - base[a:b], 5, mode="nearest")
            dy = gaussian_filter(dy, 1.2, mode="nearest")
            for sign in (1, -1):
                keep = np.zeros(b - a, bool)
                for u, v in intervals(sign * dy > KEEP):
                    if (sign * dy[u:v]).max() > lim:
                        keep[u:v] = True
                for u, v in intervals(~keep):
                    if u > 0 and v < b - a and (v - u) * STEP < GAP and (sign * dy[u:v]).min() > 0.0:
                        keep[u:v] = True
                for u, v in intervals(keep):
                    if (v - u) * STEP < SHORT:
                        continue
                    sl = slice(a + u, a + v)
                    runs.append(dict(p=p[sl], n=n[sl], corner=corner[sl], foot=foot[sl], back=base[sl] + dy[u:v], up=sign > 0, wild=wild,
                                     low=low[sl], high=high[sl], guard=guard[sl] if banks is not None else np.zeros(v - u, bool)))
    # a stub in the grass holds nothing back
    P, own = np.concatenate([r["p"] for r in runs] + [r["fp"] for r in others]), np.repeat(np.arange(len(runs) + len(others)), [len(r["p"]) for r in runs] + [len(r["fp"]) for r in others])
    tree, few = cKDTree(P), []
    for k, r in enumerate(runs):
        size = np.hypot(*np.ptp(r["p"], axis=0))
        if r["wild"] and size < 0.66 * (len(r["p"]) - 1) * STEP and size < 8:                 # folded onto itself: the tip of a road, not a wall
            few.append(k)
        elif (len(r["p"]) - 1) * STEP < LONE[r["wild"]] and not any(own[q] != k for e in (0, -1) for q in tree.query_ball_point(r["p"][e], 0.75)):
            few.append(k)
    print(f"walls: {len(few)} lone stubs and knots left out")
    few = set(few)
    runs = [r for k, r in enumerate(runs) if k not in few]
    # one piece per parcel, so that each owner's wall has its own height
    out, whole = [], box(*CORE)
    for r in runs:
        pts = shapely.points(r["p"] + r["n"] * 0.8)
        who = np.full(len(pts), -1)
        a, b = pst.query(pts, predicate="intersects")
        who[a] = b
        if r["wild"]:
            who[:] = -1
        cut = [0] + [i for i in range(1, len(who)) if who[i] != who[i - 1] and min(i, len(who) - i) * STEP >= SHORT] + [len(who)]
        cut = [c for k, c in enumerate(cut) if k == 0 or c - cut[k - 1] >= 3 or c == len(who)]
        for i, j in zip(cut[:-1], cut[1:]):
            e = min(j + 1, len(who))                         # pieces share the point between them
            if e - i < 3:
                continue
            sl = slice(i, e)
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r["p"][sl], axis=0).T))])
            rnd = np.random.default_rng(int(abs(r["p"][i] @ [73, 179]) * 100) % (1 << 31))
            made = look(who[i] if who[i] >= 0 else abs(r["p"][i] @ [73, 179]), "wild" if r["wild"] else "lot")
            sizes = shape(rnd, made)                           # one owner, one wall: only the level changes along it
            pieces = level_top(s, r["back"][sl], r["foot"][sl], r["wild"] or who[i] < 0)
            for s0, s1, v in pieces:
                k = np.nonzero((s >= s0 - 1e-6) & (s <= s1 + 1e-6))[0]
                if len(k) < 2:
                    continue
                kk = np.arange(i, e)[k]
                out.append(piece(r, kk, s[k], v, sizes, made))
    keep = [r for r in out if whole.contains(shapely.Point(r["p"][len(r["p"]) // 2]))]
    ln = np.array([r["s"][-1] for r in keep])
    ht = np.array([np.abs(r["back"] - r["foot"]).max() for r in keep])
    print(f"walls: {len(keep)} pieces, {ln.sum() / 1000:.1f} km of {tot / 1000:.0f} km of lot lines; height median {np.median(ht):.2f} m, "
          f"p90 {np.percentile(ht, 90):.2f}, max {ht.max():.2f}; {sum(not r['up'] for r in keep)} pieces go down from the sidewalk")
    lot, behind = lot_field(upper, soft, keep)
    return lot, behind, keep


def shape(rnd, made):
    """(cap, overhang, thickness, how far the top stands above the lot, the same for one that goes down from the sidewalk)"""
    cap, over, thick = 0.07 + 0.03 * rnd.random(), 0.03 + 0.03 * rnd.random(), 0.22 + 0.06 * rnd.random()
    if made[0] in (POURED, BOARDS) and rnd.random() < 0.55 or made[0] == STUCCO and rnd.random() < 0.35:
        over = 0.0                                             # no cap: the top is part of the wall
    return cap, over, thick, 0.03 + 0.12 * rnd.random(), 0.80 + 0.12 * rnd.random()


def piece(r, k, s, v, sizes, made):
    p, n, foot = r["p"][k], r["n"][k], r["foot"][k]
    m = n.copy()
    m[1:] += n[:-1]
    m /= np.maximum(np.hypot(*m.T), 1e-9)[:, None]
    m /= np.maximum((m * n).sum(1), 0.5)[:, None]             # mitre
    cap, over, thick, above, rail = sizes
    if r["up"]:
        top = v + (rail if "guard" in r and r["guard"][k].mean() > 0.5 and (v - foot).max() > 1.0 else above)
        top = top + max(0.12 - float((top - foot).min()), 0.0)      # where the sidewalk climbs up to it, it still stands out
    else:
        deep = (foot - v).max()
        top = foot + (0.10 if deep < 0.75 else rail)
    # drop the points that a straight line gives as well
    keep = np.zeros(len(k), bool)
    keep[[0, -1]] = True
    keep |= r["corner"][k]
    s_ = s
    lastk = 0
    for q in range(1, len(k) - 1):
        if keep[q] or s_[q] - s_[lastk] >= 3.0:
            keep[q] = True
            lastk = q
    fine = dict(fp=p, fn=n, fy=np.clip(v, r["low"][k] - 0.4, r["high"][k] + 0.4) if "low" in r else np.asarray(v))      # for the lots' height field
    return dict(p=p[keep], off=m[keep], foot=foot[keep], back=np.asarray(v)[keep], top=top[keep], s=s[keep], up=r["up"], cap=cap, over=over,
                thick=thick, wild=r["wild"], look=made, **fine)


def lot_field(upper, soft, runs):
    """`upper` with the lots' own level behind the walls (and a little in front, so that it can be read right at the line)."""
    lot, behind = upper.copy(), np.zeros(upper.shape, np.float32)
    if not runs:
        return lot, behind
    P, N, Y, T = (np.concatenate([r[k] for r in runs]) for k in ("fp", "fn", "fy", "fn"))
    end = np.concatenate([np.r_[1, np.zeros(len(r["fp"]) - 2), 2] for r in runs]).astype(int)
    m = np.zeros(upper.shape, bool)
    m[np.clip(np.rint(P[:, 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(P[:, 0] - X0).astype(int), 0, NX - 1)] = True
    k, i = np.nonzero(distance_transform_edt(~m) < 7.0)
    c = np.column_stack([i + X0, k + Z0]).astype(float)
    d, j = cKDTree(P).query(c)
    r = c - P[j]
    dep = (r * N[j]).sum(1)                                     # metres behind the line
    along = r[:, 0] * N[j][:, 1] - r[:, 1] * N[j][:, 0]         # along the line's direction (the lot is on its left)
    past = np.where(end[j] == 1, -along, np.where(end[j] == 2, along, 0.0)) > 0.5
    ok = ~past & (dep > -2.6)
    k, i, dep, j = k[ok], i[ok], dep[ok], j[ok]
    x = np.clip((dep - 0.6) / 2.2, 0, 1)
    x = x * x * (3 - 2 * x)
    top = Y[j] - CURB_H
    lot[k, i] = top * (1 - x) + soft[k, i] * x
    # beyond the reach of the smoothing the lot field is the plain terrain; meet it again within the last metres
    f = np.clip((dep - 4.5) / 2.0, 0, 1)
    lot[k, i] = lot[k, i] * (1 - f) + upper[k, i] * f
    behind[k, i] = np.maximum(dep, 0)
    return lot, behind


# ---- geometry ------------------------------------------------------------------------------------------------------

def mesh(r):
    """One piece as (positions, normals, uv, triangles), world x/z. uv.x: metres along the wall. uv.y: metres above its foot (-1 .. 7.4) + 16 number,
    on level tops 8 + metres across + 16 number. number = 1 + material + 8 colour (`look`); a cap that stands out is concrete."""
    p, off, s, foot, top = r["p"], r["off"], r["s"], r["foot"], r["top"]
    made, tone = r["look"]
    body = 16.0 * (1 + made + 8 * tone)
    lid = body if r["over"] == 0 and made != BRICK else 16.0 * (1 + POURED + 8 * ((tone * 3 + 1) % 8))
    low = np.minimum(foot, r["back"]) if not r["up"] else foot
    s = s + float(np.abs(p[0] @ [0.37, 0.71]) % 24.0)          # so that the joints of two walls are not in step
    o0, o1, cap, ov = -0.02, r["thick"], r["cap"], r["over"]
    deep = r.get("deep", 0.25)                                # how far it goes on below the ground
    low_b = (np.minimum(r["back"], foot) if not r["up"] else r["back"]) - deep - 0.05
    n = len(p)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    left = np.column_stack([-d[:, 1], d[:, 0]])
    # cross section from the front foot over the cap to the back foot: (offset, height)
    f = lambda o, y: (np.full(n, o), y)
    # the edge above the sidewalk is worn round
    w = 0.012
    sec = [f(o0, foot - deep), f(o0, top), f(o0 - ov, top), f(o0 - ov, top + cap - w), f(o0 - ov + w, top + cap), f(o1 + ov, top + cap), f(o1 + ov, top), f(o1, top), f(o1, low_b)]
    P, N, U, T = [], [], [], []
    m = 0
    rise = lambda y, num, e=slice(None): np.clip(y - low[e], -0.95, 7.4) + num
    for q, ((oa, ya), (ob, yb)) in enumerate(zip(sec[:-1], sec[1:])):
        num = body if q in (0, 7) else lid
        if np.abs(oa - ob).max() < 1e-6 and np.abs(ya - yb).max() < 1e-6:
            continue
        dy, do = (yb - ya).mean(), (ob - oa).mean()
        L = max(np.hypot(dy, do), 1e-9)
        # going up the front the outside is on the street's side (-left)
        nn = np.column_stack([-left[:, 0] * dy / L, np.full(n, do / L), -left[:, 1] * dy / L])
        A = np.column_stack([p[:, 0] + off[:, 0] * oa, ya, p[:, 1] + off[:, 1] * oa])
        B = np.column_stack([p[:, 0] + off[:, 0] * ob, yb, p[:, 1] + off[:, 1] * ob])
        P += [A, B]
        N += [nn, nn] if q != 3 else [np.column_stack([-left[:, 0], np.zeros(n), -left[:, 1]]), np.tile([0.0, 1.0, 0.0], (n, 1))]
        U += ([np.column_stack([s, 8 + np.asarray(oa) - o0 + ov + num]), np.column_stack([s, 8 + np.asarray(ob) - o0 + ov + num])] if abs(dy) < 1e-6 or q == 3 else
              [np.column_stack([s, rise(ya, num)]), np.column_stack([s, rise(yb, num)])])
        i = np.arange(n - 1)
        T += [np.column_stack([m + i, m + i + 1, m + n + i + 1]), np.column_stack([m + i, m + n + i + 1, m + n + i])]
        m += 2 * n
    # both ends
    for e, sg in ((0, -1), (n - 1, 1)):
        q = [np.array([p[e, 0] + off[e, 0] * o[e], y[e], p[e, 1] + off[e, 1] * o[e]]) for o, y in sec]
        q = [q[0], q[1], q[7], q[8]], [q[2], q[3], q[4], q[5], q[6]]
        nn = np.array([d[e, 0] * sg, 0, d[e, 1] * sg])
        for w, num in zip(q, (body, lid)):
            w = np.array(w)
            P.append(w)
            N.append(np.tile(nn, (len(w), 1)))
            U.append(np.column_stack([s[e] + (w[:, [0, 2]] - p[e]) @ left[e], rise(w[:, 1], num, e)]))
            T.append(np.array([[0, k, k + 1] for k in range(1, len(w) - 1)]) + m)
            m += len(w)
    P, N, U, T = np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(T)
    # counter-clockwise from outside in this frame: check each triangle against its normal
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    g = np.cross(b - a, c - a)
    # x right, z up on paper and y towards the viewer make a left-handed triad, so an outward face has cross . n < 0
    bad = (g * N[T[:, 0]]).sum(1) > 0
    T[bad] = T[bad][:, ::-1]
    return P, N, U, T


def tiles(runs):
    """{(i, j): mesh dict} in tile coordinates; a piece belongs to the tile of its middle."""
    from common import TILE

    got = {}
    for r in runs:
        c = r["p"][len(r["p"]) // 2]
        got.setdefault((int(np.floor(c[0] / TILE)), int(np.floor(c[1] / TILE))), []).append(mesh(r))
    out = {}
    for (i, j), ms in got.items():
        n = np.cumsum([0] + [len(m[0]) for m in ms])
        P = np.concatenate([m[0] for m in ms]) - [i * TILE, 0, j * TILE]
        out[i, j] = dict(name="retaining", material="structure", position=P, normal=np.concatenate([m[1] for m in ms]),
                         uv=np.concatenate([m[2] for m in ms]), index=np.concatenate([m[3] + a for m, a in zip(ms, n)]))
    return out

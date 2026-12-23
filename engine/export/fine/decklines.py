"""Lane lines on the freeway decks: solid yellow along the left of each carriageway, solid white along its right, dashed white between lanes.

The carriageways are OpenStreetMap's freeway ways on bridges (motorway, trunk and their links, bridge=*), joined end to start where one way
simply goes on as the next, in the way the traffic goes, with their `lanes`. Where each carriageway lies across the deck is the deck's own:
at every metre along the way a ray to either side finds the outline (or half the way to the carriageway beside it, the other way's or one
running alongside behind a barrier), and the lanes sit between those, 3.66 m each, the left shoulder narrow and the rest on the right; where
one side is only another carriageway of the same direction about to part or just joined (a gore), the lanes keep to the other side. A way
that is lower-ranked than one it parts from or joins keeps its paint off that one's lanes.

Each line keeps to one piece of the deck along its length (decks.pieces(): where roadways cross at two levels a line under the upper deck
stays on the lower one), going on to another piece only at the same height, and is laid 2.5 mm thick on that piece's own top triangles as
fine/paint.py lays the street paint, so it follows the slab exactly. Everything is worked out for the whole of each way, from where it lies
alone, so tiles built apart meet; the dashes are counted from where the carriageway starts.

Caltrans' freeway lines: 6 in wide, the broken ones 12 ft long with 36 ft gaps.

Where a carriageway parts from another or joins it, the gore between their lanes has white chevrons (gores()); in the middle of each gap of
a broken line sits a white raised marker (fine/markers.py).

  lines(box) -> {piece key: [(polygon or point (world xz), material, angle of the way)]}   every line, chevron and marker near box
  meshes(top, F, own) -> [mesh dict]                                                own of those laid on one piece's top triangles (world)
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import pickle
from types import SimpleNamespace

import numpy as np
import shapely
from scipy import ndimage

import decks as dk

LANE = 3.66                 # m: a lane (12 ft)
WIDTH = 0.15                # m: a line (6 in)
DASH, GAP = 3.66, 10.97     # m: the broken line, 12 ft painted and 36 ft not
CLEAR = 0.5                 # m: the lines keep this far inside the outline (the parapet stands on it)
STEP = 1.0                  # m between the stations along a way
REACH = 30.0                # m: how far the rays look for the outline
SL_SHARE, SL_MAX = 0.35, 1.2   # the left shoulder: this share of the room beyond the lanes, at most this wide; the rest is the right's
SL_DEF, SR_DEF = 0.9, 1.8   # m: the shoulders where only one side of the carriageway is known
MIN_LANE = 2.9              # m: narrower than this a lane is not where OSM says it is
JUMP = 0.3                  # m: one metre further along a line its deck may rise or fall this much, more is another level
PARALLEL = 0.7              # |cos|: another way this near parallel is beside this one (less: crossing)
LEVEL = 1.0                 # m: another way beside this one whose deck is this much higher or lower is on another level
SMOOTH = 4.0                # m: the lines' offsets are smoothed along the way over this much (after a median over 9 m)
SHORTEST = 8.0              # m: a stretch of line shorter than this is not drawn
BLEND = 25.0                # m: a carriageway's lines run over this far from where the one before it left them
THICK, SINK = 0.0025, 0.001
GORE_CLOSE = 6.0            # m: a gore is what closing the two carriageways' lanes over this much adds between them
GORE_REACH = 120.0          # m from where the two part or meet
GORE_STEP, GORE_WIDTH = 6.1, 0.3   # m: a chevron every 20 ft, 12 in wide


def _lanes(t):
    v = str(t.get("lanes", "")).split(";")[0].strip()
    return int(v) if v.isdigit() and 0 < int(v) < 12 else None


def _rank(hw, n):
    return (0 if hw in ("motorway", "trunk") else 1, -(n or 0))


_ways = _chains_ = None


def _load():
    """[(line, lanes, highway)] of the freeway ways on bridges over a freeway deck, each the way the traffic goes."""
    global _ways
    if _ways is None:
        ways, _ = pickle.loads(dk.OSM.read_bytes())
        fw = shapely.union_all([d["poly"] for d in dk.plan() if d["freeway"]]).buffer(5.0)
        shapely.prepare(fw)
        _ways = []
        for g, t in ways:
            if t.get("highway") not in dk.ROADS or t.get("bridge", "no") == "no" or g.geom_type != "LineString" or not fw.intersects(g):
                continue
            if str(t.get("oneway", "")) == "-1":
                g = shapely.reverse(g)
            _ways.append((g, _lanes(t), t.get("highway")))
    return _ways


def chains():
    """The carriageways: [dict(line, s, P, T, n, rank, phase)]: stations every STEP m along each joined line (arc length s, smoothed
    plan position P, unit way T), lanes n per station (0 where OSM has none), the start of its dashes."""
    global _chains_
    if _chains_ is not None:
        return _chains_
    W = _load()
    merged = shapely.line_merge(shapely.MultiLineString([g for g, _, _ in W]), directed=True)
    lines = [g for g in shapely.get_parts(merged) if g.length > 2 * STEP]
    lines.sort(key=lambda g: tuple(np.round(g.coords[0], 2)) + tuple(np.round(g.coords[-1], 2)))
    tree = shapely.STRtree([g for g, _, _ in W])
    out = []
    for g in lines:
        s = np.r_[np.arange(0.0, g.length - 0.5 * STEP, STEP), g.length]
        P0 = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
        # smoothed, the ends held where they are (the line mirrored through each end), so that the next carriageway meets it
        e = min(9, len(P0) - 1)
        X = np.concatenate([2 * P0[0] - P0[e:0:-1], P0, 2 * P0[-1] - P0[-2:-e - 2:-1]])
        P = ndimage.gaussian_filter1d(X, 3.0, axis=0, mode="nearest")[e:e + len(P0)]
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.hypot(*T.T), 1e-9)[:, None]
        # the lanes and kind of the way each station lies on (the nearest; at a node either)
        idx = tree.query_nearest(shapely.points(P0), all_matches=False)[1]
        n = np.array([W[i][1] or 0 for i in idx])
        hw = [W[i][2] for i in idx]
        main = max(set(hw), key=hw.count)
        out.append(dict(line=g, s=s, P=P, T=T, n=n, rank=_rank(main, int(np.median(n)) if n.any() else 0), phase=0.0, prev=None))
    # dashes go on from the carriageway that comes before (the highest-ranked of those ending where this one starts)
    ends = shapely.STRtree(shapely.points([c["line"].coords[-1] for c in out]))
    order = sorted(range(len(out)), key=lambda i: out[i]["rank"])
    done = set()

    def phase(i, depth=0):
        if i in done or depth > 50:
            return out[i]["phase"]
        done.add(i)
        prev = [int(j) for j in ends.query(shapely.Point(out[i]["line"].coords[0]).buffer(0.5), predicate="intersects") if j != i]
        if prev:
            j = min(prev, key=lambda j: (out[j]["rank"], j))
            out[i]["prev"] = j
            out[i]["phase"] = (phase(j, depth + 1) + out[j]["line"].length) % (DASH + GAP)
        return out[i]["phase"]

    for i in order:
        phase(i)
    # where one goes on from another, its way eased in from the other's at the node, so that their lines meet
    for c in out:
        if c["prev"] is not None:
            w = np.clip(1.0 - c["s"] / BLEND, 0.0, 1.0)[:, None]
            T = c["T"] + (out[c["prev"]]["T"][-1] - c["T"][0]) * w
            c["T"] = T / np.maximum(np.hypot(*T.T), 1e-9)[:, None]
    # one order of all: the first carries the lanes where two of one direction run on as one
    for q, i in enumerate(sorted(range(len(out)), key=lambda i: (out[i]["rank"], -round(out[i]["line"].length, 1), i))):
        out[i]["prio"] = q
    _chains_ = out
    return out


def _segments(lines):
    """Two-point segments of lines: (STRtree, a (m, 2), b (m, 2), owner (m,), number in its line (m,))."""
    A, B, O, J = [], [], [], []
    for k, g in enumerate(lines):
        c = shapely.get_coordinates(g)
        if len(c) < 2:
            continue
        A.append(c[:-1]); B.append(c[1:]); O.append(np.full(len(c) - 1, k)); J.append(np.arange(len(c) - 1))
    a, b, o, j = np.concatenate(A), np.concatenate(B), np.concatenate(O), np.concatenate(J)
    return shapely.STRtree(shapely.linestrings(np.stack([a, b], 1))), a, b, o, j


def _ray_hits(p, v, seg):
    """Every crossing of the rays p + t v (0 <= t <= REACH) with the segments: (ray index, t, segment index)."""
    tree, a, b = seg[:3]
    rays = shapely.linestrings(np.stack([p, p + v * REACH], 1))
    ri, si = tree.query(rays, predicate="intersects")
    if not len(ri):
        return ri, np.zeros(0), si
    d = b[si] - a[si]
    r = v[ri] * REACH
    w = a[si] - p[ri]
    den = r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]
    ok = np.abs(den) > 1e-12
    t = np.full(len(ri), np.nan)
    t[ok] = (w[ok, 0] * d[ok, 1] - w[ok, 1] * d[ok, 0]) / den[ok] * REACH
    ok &= np.isfinite(t)
    return ri[ok], t[ok], si[ok]


_rim = _wayseg = _nm = None
_wh = {}


def _nmed():
    """Each carriageway's usual lanes (2 where OSM has none)."""
    global _nm
    if _nm is None:
        _nm = np.array([max(int(np.median(c["n"][c["n"] > 0])), 1) if c["n"].any() else 2 for c in chains()])
    return _nm


def _level(k):
    """The height of carriageway k's deck at each station (NaN off the decks)."""
    if k not in _lv:
        c = chains()[k]
        keys = _assign(c["P"])
        h = np.full(len(keys), np.nan)
        for key in {q for q in keys if q is not None}:
            at = np.array([i for i, q in enumerate(keys) if q == key])
            h[at] = _height(key, c["P"][at, 0], c["P"][at, 1])
        _lv[k] = h
    return _lv[k]


_lv = {}


def _runmed(x, w):
    """Running median over w stations, NaN left out."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(w // 2, np.nan), x, np.full(w // 2, np.nan)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(sliding_window_view(pad, w), axis=1)


def _fill(x, most):
    """NaN gaps of at most `most` stations between two numbers filled in straight."""
    ok = np.isfinite(x)
    y = x.copy()
    for a, b in _runs(~ok):
        if a > 0 and b < len(x) and b - a <= most:
            y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [x[a - 1], x[b]])
    return y


def _where(c, k):
    """Offsets (left +) of the left and right edges of carriageway k's lanes at each station, NaN where it has none of its own; lanes."""
    global _rim, _wayseg
    if k in _wh:
        return _wh[k]
    C = chains()
    if _rim is None:
        _rim = _segments(shapely.get_parts(shapely.union_all([d["poly"] for d in dk.plan()]).boundary))
        _wayseg = _segments([shapely.LineString(q["P"]) for q in C])
    P, T, n = c["P"], c["T"], c["n"]
    m = len(P)
    nl = np.column_stack([-T[:, 1], T[:, 0]])
    lim = np.full((2, m), np.nan)
    _, wa, wb, wo, wj = _wayseg
    wt = wb - wa
    wt /= np.maximum(np.hypot(*wt.T), 1e-9)[:, None]
    Hk = _level(k)
    prio = np.array([q["prio"] for q in C])
    add = np.zeros((2, m), int)              # lanes of carriageways of this way that run on as one with this one here, left and right
    gone = np.zeros(m, bool)                 # where one first in the order carries this one's lanes
    for side, sg in ((0, 1.0), (1, -1.0)):
        v = nl * sg
        ri, t, _ = _ray_hits(P, v, _rim)
        out = np.full(m, np.inf)
        np.minimum.at(out, ri, t)
        L = out - CLEAR
        ri, t, si = _ray_hits(P, v, _wayseg)
        o, j = wo[si], wj[si]
        dot = (wt[si] * T[ri]).sum(1)
        keep = (o != k) & (t < out[ri]) & (t > 0.05) & (np.abs(dot) > PARALLEL)
        ri, t, o, j, dot = ri[keep], t[keep], o[keep], j[keep], dot[keep]
        first = np.lexsort((t, o, ri))                   # the nearest crossing of each other carriageway
        ri, t, o, j, dot = ri[first], t[first], o[first], j[first], dot[first]
        u = np.ones(len(ri), bool)
        u[1:] = (np.diff(ri) != 0) | (np.diff(o) != 0)
        ri, t, o, j, dot = ri[u], t[u], o[u], j[u], dot[u]
        Ho = np.full(len(o), np.nan)
        for q in np.unique(o):
            Ho[o == q] = _level(int(q))[np.minimum(j[o == q], len(C[q]["P"]) - 1)]
        no, nk = _nmed()[o], np.maximum(n[ri], 1)
        other = np.isfinite(Hk[ri]) & np.isfinite(Ho) & (np.abs(Hk[ri] - Ho) > LEVEL)
        opp = dot < 0
        apart = ~opp & (t > (nk + no) * LANE / 2 + 1.0)
        # the other way, another level or one of this way with room for a barrier between: the edge half way (by their lanes)
        sep = np.where(opp | other, t / 2 - 0.4, np.where(apart, t * nk / (nk + no) - 0.4, np.inf))
        np.minimum.at(L, ri, sep)
        # one of this way so near that the two are one carriageway: the first in the order carries both's lanes
        one = ~opp & ~apart & ~other & (t < L[ri] + CLEAR)
        mine = one & (prio[o] > prio[k])
        np.add.at(add[side], ri[mine], no[mine])
        gone[ri[one & (prio[o] < prio[k])]] = True
        x = np.where(np.isfinite(out) & (L > 0.5), L, np.nan)
        # where another roadway crosses below or above, the outline of the two together is no edge of this one: such jumps are left out
        # and filled in from either side
        med = _runmed(x, 41)
        x[np.abs(x - med) > 1.5] = np.nan
        lim[side] = _fill(x, 60)
    for side in (0, 1):                      # (no flicker where a partner is about as far as can be told)
        add[side] = ndimage.median_filter(add[side], size=9, mode="nearest")
    both = np.isfinite(lim[0]) & np.isfinite(lim[1])
    Wd = lim[0] + lim[1]
    tot = add[0] + add[1]
    # OSM without lanes: as many as fit, where both sides are known
    nn = np.where(n > 0, n, np.where(both, np.floor((Wd - 1.0) / LANE) - tot, 0)).astype(float)
    have = (nn >= 1) & ~gone
    # the shoulders and the lane where it is alone: the left one narrow, the right one the rest; lanes narrower where there is no room
    extra = Wd - nn * LANE
    alone = both & have & (tot == 0)
    lw = np.where(alone & (extra < 0), Wd / np.maximum(nn, 1), LANE)
    sl = np.where(extra >= 0, np.minimum(SL_SHARE * np.maximum(extra, 0), SL_MAX), 0.0)
    sr = np.where(extra >= 0, extra - sl, 0.0)
    ok = alone & (lw >= MIN_LANE)
    # and carried on (straight between, the nearest at either end) where it runs on with a partner or one side is not known
    def carry(x, d):
        if not ok.any():
            return np.full(m, d)
        y = np.where(ok, x, np.nan)
        y = _fill(y, m)
        i = np.flatnonzero(np.isfinite(y))
        y[:i[0]] = y[i[0]]; y[i[-1] + 1:] = y[i[-1]]
        return y
    SL, SR, LW = carry(sl, SL_DEF), carry(sr, SR_DEF), carry(lw, LANE)
    # the left edge of its own lanes: from the left side unless a partner is there (then from the right, its own lanes and the partner's
    # beyond); with partners on both sides, all the lanes centred as if one
    eL = np.full(m, np.nan)
    L0, L1 = np.isfinite(lim[0]), np.isfinite(lim[1])
    a = have & (add[0] == 0) & L0
    eL = np.where(a, lim[0] - SL, eL)
    b = have & ~a & (add[1] == 0) & L1
    eL = np.where(b, -lim[1] + SR + nn * LW, eL)
    c2 = have & np.isnan(eL) & both
    allw = (nn + tot) * LANE
    sl2 = np.minimum(SL_SHARE * np.maximum(Wd - allw, 0), SL_MAX)
    eL = np.where(c2, lim[0] - sl2 - add[0] * LANE, eL)
    LW = np.where(np.isfinite(eL), LW, np.nan)
    _wh[k] = eL, LW, np.where(have & np.isfinite(eL), nn, 0).astype(int), add, lim
    return _wh[k]



def _runs(ok, least=1):
    """(start, end exclusive) of the runs of True at least `least` long."""
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(i), int(j)) for i, j in zip(a, b) if j - i >= least]


def _smooth(x, ok):
    y = np.full_like(x, np.nan)
    for a, b in _runs(ok):
        v = ndimage.median_filter(x[a:b], size=min(9, b - a), mode="nearest")
        y[a:b] = ndimage.gaussian_filter1d(v, SMOOTH / STEP, mode="nearest")
    return y


_pieces_tree = None
_filled = {}


def _height(key, x, z):
    """decks.height with each piece's heights filled in once."""
    if key not in _filled:
        h, o = dk.tops()[key]
        _filled[key] = (np.nan_to_num(h, nan=float(np.nanmean(h))), o)
    h, o = _filled[key]
    return ndimage.map_coordinates(h, [np.asarray(z) - o[1] - dk.ORIGIN[2], np.asarray(x) - o[0] - dk.ORIGIN[0]], order=1, mode="nearest")


def _assign(Q):
    """The piece each point of a line lies on: [key or None], keeping to one level (JUMP) and to as much deck as it can."""
    global _pieces_tree
    PS = [d for d in dk.pieces() if d["freeway"]]
    if _pieces_tree is None:
        _pieces_tree = shapely.STRtree([d["poly"] for d in PS])
    m = len(Q)
    pi, qi = _pieces_tree.query(shapely.points(Q), predicate="within")
    H = [dict() for _ in range(m)]
    for q in np.unique(qi):
        at = np.sort(pi[qi == q])
        for i, y in zip(at, _height(PS[q]["key"], Q[at, 0], Q[at, 1])):
            H[i][int(q)] = float(y)
    H = [dict(sorted(h.items())) for h in H]
    # least cost path: a station off every piece costs 1, a change of piece a little, a jump in height is not allowed
    INF = 1e18
    cost = [dict() for _ in range(m)]
    back = [dict() for _ in range(m)]
    for i in range(m):
        opts = list(H[i].keys()) + [None]
        for b in opts:
            here = 1.0 if b is None else 0.0
            if i == 0:
                cost[i][b], back[i][b] = here, None
                continue
            best, arg = INF, None
            for a, ca in cost[i - 1].items():
                if a is not None and b is not None:
                    if abs(H[i][b] - H[i - 1][a]) > JUMP:
                        continue
                    ca = ca + (0.0 if a == b else 0.01)
                if ca < best:
                    best, arg = ca, a
            cost[i][b], back[i][b] = best + here, arg
    keys = [None] * m
    b = min(cost[-1], key=lambda q: (cost[-1][q], q is None, str(q)))
    for i in range(m - 1, -1, -1):
        keys[i] = b
        b = back[i][b]
    return [None if q is None else PS[q]["key"] for q in keys]


def _strip(P, nl, off, s, lo, hi, step=2.0):
    """The polygon of a line `off` left of the stations' positions P (unit left nl, arc lengths s) from arc length lo to hi."""
    if hi - lo < 0.05:
        return None
    u = np.r_[np.arange(lo, hi, step), hi]
    x = np.interp(u, s, P[:, 0]); z = np.interp(u, s, P[:, 1])
    nx = np.interp(u, s, nl[:, 0]); nz = np.interp(u, s, nl[:, 1])
    o = np.interp(u, s, off)
    k = np.hypot(nx, nz)
    nx, nz = nx / k, nz / k
    c = np.column_stack([x + o * nx, z + o * nz])
    nv = np.column_stack([nx, nz]) * (WIDTH / 2)
    ring = np.concatenate([c + nv, (c - nv)[::-1]])
    g = shapely.Polygon(ring)
    if not g.is_valid:
        g = shapely.make_valid(g)
    return g if g.area > 1e-4 else None


_lines = {}
_off = {}


def _offsets(k, depth=0):
    """The left edge of carriageway k's own lanes and their width at each station, smoothed; where it goes on from another carriageway at
    a node, eased in from where that one's lines were (the two may place them differently)."""
    if k in _off:
        return _off[k]
    c = chains()[k]
    eL, lw, n, add, lim = _where(c, k)
    ok = np.isfinite(eL) & (n >= 1)
    EL, LW = _smooth(eL, ok), _smooth(lw, ok)
    j = c["prev"]
    if j is not None and depth < 30 and np.isfinite(EL[0]):
        pe = _offsets(j, depth + 1)[0]
        d = chains()[j]
        if len(pe) and np.isfinite(pe[-1]) and abs(int(_where(d, j)[3][0][-1]) - int(add[0][0])) == 0:
            # the other's left edge at its end, in this one's frame (both lines meet at the node; their ways there nearly agree)
            dl_ = (pe[-1] * float(np.dot(np.array([-d["T"][-1, 1], d["T"][-1, 0]]), np.array([-c["T"][0, 1], c["T"][0, 0]])))) - EL[0]
            if abs(dl_) < 3.0:
                w = np.clip(1.0 - c["s"] / BLEND, 0.0, 1.0)
                EL = EL + dl_ * w
    _off[k] = EL, LW
    return _off[k]



def _chain_lines(k):
    """[(key, polygon, material, angle)] of carriageway k: every line cut where it goes from one piece to another."""
    if k in _lines:
        return _lines[k]
    C = chains()
    c = C[k]
    s, P, T = c["s"], c["P"], c["T"]
    nl = np.column_stack([-T[:, 1], T[:, 0]])
    eL, lw, n, add, lim = _where(c, k)
    ok = np.isfinite(eL) & (n >= 1)
    EL, LW = _offsets(k)
    # no line off the deck: the edges held CLEAR inside the outline (or the edge half way to the next carriageway), lines beyond it left out
    rL = np.where(np.isfinite(lim[0]), _smooth(lim[0], ok & np.isfinite(lim[0])), np.inf)
    rR = np.where(np.isfinite(lim[1]), -_smooth(lim[1], ok & np.isfinite(lim[1])), -np.inf)
    rL, rR = np.nan_to_num(rL, nan=np.inf), np.nan_to_num(rR, nan=-np.inf)
    out = []
    if not ok.any():
        _lines[k] = out
        return out
    lo_j, hi_j = int(-add[0][ok].max()), int((n + add[1])[ok].max())
    # boundary j lies j lanes right of the left edge of its own lanes: the leftmost (yellow) and the rightmost (white) solid, all between
    # broken; a stretch of one style is one line
    for jb in range(lo_j, hi_j + 1):
        style = np.where(jb == -add[0], 1, np.where(jb == n + add[1], 2, 3))
        off = EL - jb * LW
        off = np.where(style == 1, np.minimum(off, rL), np.where(style == 2, np.maximum(off, rR), off))
        exists = ok & (jb >= -add[0]) & (jb <= n + add[1]) & (off <= rL + 1e-6) & (off >= rR - 1e-6)
        for st, mat, dashed in ((1, "paint_yellow", False), (2, "paint_white", False), (3, "paint_white", True)):
            has = exists & (style == st)
            for a, b in _runs(has, int(SHORTEST / STEP)):
                Q = P[a:b] + off[a:b, None] * nl[a:b]
                keys = _assign(Q)
                i = 0
                while i < b - a:
                    j = i
                    while j < b - a and keys[j] == keys[i]:
                        j += 1
                    if keys[i] is not None and (j - i) * STEP >= 2.0:
                        lo = s[a + i] - (1.5 if i > 0 else 0.5 if a > 0 else 0.0)
                        hi = s[a + j - 1] + (1.5 if j < b - a else 0.5)
                        if a + j == len(s):
                            hi = c["line"].length                    # (the next carriageway goes on from the node)
                        sl, offl = s[a:b], off[a:b]
                        pieces = []
                        if dashed:
                            per = DASH + GAP
                            # the m-th dash of the pattern begins m per - phase along this carriageway (phase: what came before it)
                            mm = np.arange(np.floor((lo + c["phase"]) / per) - 1, np.ceil((hi + c["phase"]) / per) + 1)
                            for t0 in mm * per - c["phase"]:
                                u0, u1 = max(t0, lo), min(t0 + DASH, hi)
                                if u1 - u0 > 0.05:
                                    pieces.append((u0, u1))
                                # a white marker in the middle of each gap (markers.py)
                                g = t0 + DASH + GAP / 2
                                if lo + 0.5 < g < hi - 0.5:
                                    oo = np.interp(g, sl, offl)
                                    pm = np.array([np.interp(g, sl, P[a:b, 0]), np.interp(g, sl, P[a:b, 1])])
                                    tg = np.array([np.interp(g, sl, T[a:b, 0]), np.interp(g, sl, T[a:b, 1])])
                                    out.append((keys[i], shapely.Point(pm + oo * np.array([-tg[1], tg[0]]) / max(np.hypot(*tg), 1e-9)), "marker_white",
                                                float(np.arctan2(tg[1], tg[0]))))
                        else:
                            cuts = np.r_[np.arange(lo, hi, 25.0), hi]
                            pieces = list(zip(cuts[:-1], cuts[1:]))
                        for u0, u1 in pieces:
                            g = _strip(P[a:b], nl[a:b], offl, sl, u0, u1)
                            if g is None:
                                continue
                            tm = np.interp((u0 + u1) / 2, s, T[:, 0]), np.interp((u0 + u1) / 2, s, T[:, 1])
                            out.append((keys[i], g, mat, float(np.arctan2(tm[1], tm[0]))))
                    i = j
    # off the lanes of a higher-ranked carriageway this one parts from or joins
    mine = shapely.LineString(P)
    higher = []
    for q, d in enumerate(C):
        if q == k or d["prio"] > c["prio"] or c["prev"] == q or d["prev"] == k:      # (not the one it goes on from or into)
            continue
        e = shapely.LineString(d["P"])
        touch = min(shapely.distance(shapely.Point(P[0]), e), shapely.distance(shapely.Point(P[-1]), e),
                    shapely.distance(shapely.Point(d["P"][0]), mine), shapely.distance(shapely.Point(d["P"][-1]), mine))
        if touch < 3.0:
            higher.append(q)
    if higher:
        R = shapely.union_all([_region(q) for q in higher])
        if not R.is_empty:
            R = R.buffer(0.25)
            out = [(key, g.difference(R), mat, th) for key, g, mat, th in out]
            out = [(key, g, mat, th) for key, g, mat, th in out if not g.is_empty and (g.area > 1e-3 or g.geom_type == "Point")]
    _lines[k] = out
    return out


_regions = {}


def _region(k):
    """The plan of carriageway k's lanes (between its edge lines), where it has them."""
    if k in _regions:
        return _regions[k]
    c = chains()[k]
    eL, lw, n, add, lim = _where(c, k)
    ok = np.isfinite(eL) & (n >= 1)
    EL, LW = _offsets(k)
    BL, BR = EL + add[0] * LW, EL - (n + add[1]) * LW
    BL = np.where(np.isfinite(lim[0]), np.minimum(BL, lim[0]), BL)
    BR = np.where(np.isfinite(lim[1]), np.maximum(BR, -lim[1]), BR)
    nl = np.column_stack([-c["T"][:, 1], c["T"][:, 0]])
    ps = []
    for a, b in _runs(ok, 2):
        L = c["P"][a:b] + BL[a:b, None] * nl[a:b]
        R = c["P"][a:b] + BR[a:b, None] * nl[a:b]
        quads = shapely.polygons(np.stack([L[:-1], L[1:], R[1:], R[:-1], L[:-1]], 1))
        ps.append(shapely.union_all(shapely.make_valid(quads)))
    _regions[k] = shapely.union_all(ps) if ps else shapely.Polygon()
    return _regions[k]


_gores_ = None


def gores():
    """[(key, polygon, "paint_white", angle)]: chevrons in the gores, where a carriageway parts from another or joins it: stripes 12 in wide
    every 20 ft along the gore, each a V whose point looks at the traffic coming, its arms at 45 degrees out to the gore's edge lines."""
    global _gores_
    if _gores_ is not None:
        return _gores_
    C = chains()
    out = []
    for k in range(len(C)):
        for q in range(k + 1, len(C)):
            c, d = C[k], C[q]
            if c["prev"] == q or d["prev"] == k:
                continue
            A, B = shapely.LineString(c["P"]), shapely.LineString(d["P"])
            ends = [(shapely.distance(shapely.Point(c["P"][0]), B), c["P"][0]), (shapely.distance(shapely.Point(c["P"][-1]), B), c["P"][-1]),
                    (shapely.distance(shapely.Point(d["P"][0]), A), d["P"][0]), (shapely.distance(shapely.Point(d["P"][-1]), A), d["P"][-1])]
            dist, pt = min(ends, key=lambda e: e[0])
            if dist > 3.0:
                continue
            Rk, Rq = _region(k), _region(q)
            if Rk.is_empty or Rq.is_empty:
                continue
            both = shapely.union(Rk, Rq)
            near = shapely.Point(pt).buffer(GORE_REACH)
            G = shapely.difference(both.buffer(GORE_CLOSE, join_style="mitre").buffer(-GORE_CLOSE, join_style="mitre"), both).intersection(near)
            # the way the traffic goes there: the higher-ranked carriageway's, at its station nearest the gore
            main = c if c["prio"] < d["prio"] else d
            j = int(np.argmin(np.hypot(*(main["P"] - pt).T)))
            T = main["T"][j]; N = np.array([-T[1], T[0]])
            for g in shapely.get_parts(G):
                if g.geom_type != "Polygon" or g.area < 4.0 or g.distance(Rk) > 0.3 or g.distance(Rq) > 0.3:
                    continue
                inner = g.buffer(-0.3)
                if inner.is_empty:
                    continue
                r = np.asarray(g.exterior.coords)
                along = (r - pt) @ T
                arms = []
                for t in np.arange(along.min() + GORE_STEP / 2, along.max(), GORE_STEP):
                    m0 = pt + T * t
                    cut = shapely.intersection(g, shapely.LineString([m0 - N * 40, m0 + N * 40]))
                    segs = [x for x in shapely.get_parts(cut) if x.geom_type == "LineString"]
                    if not segs:
                        continue
                    sg = max(segs, key=lambda x: x.length)
                    if sg.length < 1.2:
                        continue
                    e = np.asarray(sg.coords)
                    apex = e.mean(0); h = sg.length / 2 + 1.0
                    for side in (1, -1):
                        tip = apex + (N * side + T) * h
                        arms.append(shapely.LineString([apex - T * 0.15, tip]).buffer(GORE_WIDTH / 2, cap_style="flat"))
                if not arms:
                    continue
                V = shapely.intersection(shapely.union_all(arms), inner)
                for p in [x for x in shapely.get_parts(V) if x.geom_type == "Polygon" and x.area > 0.05]:
                    key = next((kk for kk in _assign(np.asarray(p.representative_point().coords)) if kk is not None), None)
                    if key is not None:
                        out.append((key, p, "paint_white", float(np.arctan2(T[1], T[0]))))
    _gores_ = out
    return out


def lines(box, pad=40.0):
    """{piece key: [(polygon or point (world xz), material, angle)]} of every lane line within pad of box (x0, z0, x1, z1, world), the gores'
    chevrons and the white markers in the gaps (points, material marker_white)."""
    B = shapely.box(*box).buffer(pad)
    out = {}
    for k, c in enumerate(chains()):
        if not shapely.intersects(B, c["line"]):
            continue
        for key, g, mat, th in _chain_lines(k):
            if g.intersects(B):
                out.setdefault(key, []).append((g, mat, th))
    for key, g, mat, th in gores():
        if g.intersects(B):
            out.setdefault(key, []).append((g, mat, th))
    return out


def meshes(top, F, own):
    """The lines `own` ([(polygon, material, angle)]) laid on the triangles (top (n, 3) world, F) of one piece: [mesh dict] with colours
    (rg the way cars go, cos and sin of twice its angle; b 255; a the paint's age) as fine/paint.py gives them."""
    import paint
    import markers
    if not own:
        return []
    road = paint.Road([SimpleNamespace(V=top, F=F)])
    acc = {}
    pts = [(g, th) for g, mat, th in own if g.geom_type == "Point"]
    own = [(g, mat, th) for g, mat, th in own if g.geom_type != "Point"]
    marks = []
    if pts:
        P = np.array([g.coords[0] for g, _ in pts]); th = np.array([t for _, t in pts])
        y = markers.heights(road, P)
        ok = np.isfinite(y)
        if ok.any():
            V, N, Fm = markers.solids(P[ok], th[ok], y[ok])
            marks.append(dict(name="markers", material="marker_white", position=V, normal=N, index=Fm))
    for g, mat, th in own:
        for p in [q for q in shapely.get_parts(g) if q.geom_type == "Polygon"]:
            v, nn, f = paint.drape(road, p, THICK)
            if not v:
                continue
            a = paint.age(p.centroid.coords[0])
            col = np.round([127.5 + 127 * np.cos(2 * th), 127.5 + 127 * np.sin(2 * th), 255, 255 * a]).astype(np.uint8)
            L = acc.setdefault(mat, [[], [], [], [], 0])
            # the tops only: drape's walls round them (2.5 mm) are below a pixel from a car on a freeway, and would be two thirds of it
            at, n0 = [], 0
            for vv in v:
                at.append(n0); n0 += len(vv)
            for vv, nv, fv, a0 in zip(v, nn, f, at):
                if nv[0, 1] < 0.5:
                    continue
                L[0].append(vv); L[1].append(nv); L[3].append(np.tile(col, (len(vv), 1)))
                L[2].append(fv - a0 + L[4]); L[4] += len(vv)
    acc = {k: L for k, L in acc.items() if L[0]}
    return [dict(name="deck lines", material=mat, position=np.concatenate(L[0]), normal=np.concatenate(L[1]), index=np.concatenate(L[2]),
                 color=np.concatenate(L[3])) for mat, L in sorted(acc.items())] + marks

"""What the people on foot go round: public/data/walks/{tile}.bin, from walks.bin, the props and the items.

  python walk_things.py

walks.py lays the lines beside everything that stands on the pavement; but whoever walks beside a friend, makes room for somebody or waits at the kerb leaves the line. So the people's worker
(src/world/people/things.ts) also gets every single thing: which line it stands at, from where to where along it and across it. Run it whenever props, items or walks.bin are new: a file that belongs
to another walks.bin is not used.

A file: u32 number of points of the walks.bin it belongs to, u32 how many, then for each: u32 edge, f32 from, f32 to (metres along the edge), i16 from, i16 to (centimetres to the left of it), as they are, without room for a body.
"""
import json
from collections import Counter

import numpy as np
import shapely

from common import OUT, TILE
from walks import ED, PT, SIZE, ST, THROUGH, catalogue, heights

REACH = 0.45                                                 # beyond the free width: as far as a friend or a shoulder gets
ROW = np.dtype([("e", "<u4"), ("s0", "<f4"), ("s1", "<f4"), ("l0", "<i2"), ("l1", "<i2")])


def lines():
    """walks.bin as pieces of lines: ends, edge, distance from its start, free width at both ends."""
    b = (OUT / "walks.bin").read_bytes()
    n = int(np.frombuffer(b, "<u4", 1)[0])
    h, o = json.loads(b[4:4 + n]), 4 + n
    ed = np.frombuffer(b, ED, h["edges"], o)
    pt = np.frombuffer(b, PT, h["points"], o + ed.nbytes + h["stops"] * ST.itemsize)
    e = np.repeat(np.arange(len(ed)), ed["n"])
    P = np.column_stack([ed["x"][e] + pt["x"] / 100., ed["z"][e] + pt["z"] / 100.]).astype(float)
    order = np.argsort(np.repeat(ed["first"], ed["n"]) + np.arange(len(e)) - np.repeat(np.r_[0, np.cumsum(ed["n"])[:-1]], ed["n"]), kind="stable")
    assert (order == np.arange(len(e))).all()                    # the points lie in the order of the edges
    k = np.flatnonzero(e[1:] == e[:-1])
    d = np.hypot(*(P[k + 1] - P[k]).T)
    run = np.r_[0, np.cumsum(np.where(e[1:] == e[:-1], np.hypot(*np.diff(P, axis=0).T), 0))]
    at = run - run[ed["first"]][e]
    q = d > 1e-4
    k, d = k[q], d[q]
    return dict(a=P[k], b=P[k + 1], len=d, e=e[k], at=at[k], lo=np.maximum(pt["lo"][k], pt["lo"][k + 1]) / 10, hi=np.maximum(pt["hi"][k], pt["hi"][k + 1]) / 10), len(pt)


def things():
    """(x, z, heading, half its width, half its depth) of all that stands there; the heading goes along the depth. Round ones have a negative width: their radius."""
    G, n, cat, land = [], Counter(), catalogue(), heights()
    for f in sorted((OUT / "props").glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            r = .3 if k.startswith(("tree_", "palm_")) else SIZE.get(k)      # the trunk: a foot on the soil around it does no harm
            if r is None or not rows:
                continue
            a = np.array([q[:4] for q in rows], float)
            w, d = r if isinstance(r, tuple) else (-r, r)
            G.append(np.column_stack([a[:, 0] + i * TILE, a[:, 2] + j * TILE, a[:, 3], np.full(len(a), w), np.full(len(a), d)]))
            n["props"] += len(a)
    for f in sorted((OUT / "items").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        t = json.loads(f.read_text())
        for k, name in enumerate(t.get("kinds", [])):
            c = cat.get(name)
            a = np.array([q[2:7] for q in t["rows"] if q[0] == k], float)
            if c is None or not len(a) or name in THROUGH:
                continue
            x, z, h, s = a[:, 0] + i * TILE, a[:, 2] + j * TILE, a[:, 3], a[:, 4]
            up = a[:, 1] - (land(x, z) + .15)
            lo, hi = c["min"], c["max"]
            ok = (up + lo[1] * s < 1.9) & (up + hi[1] * s > .14) & (np.maximum(c["size"][0], c["size"][2]) * s > .12)
            mx, mz = (lo[0] + hi[0]) / 2 * s, (lo[2] + hi[2]) / 2 * s
            G.append(np.column_stack([x + mx * np.cos(h) + mz * np.sin(h), z - mx * np.sin(h) + mz * np.cos(h), h, c["size"][0] / 2 * s, c["size"][2] / 2 * s])[ok])
            n["items"] += int(ok.sum())
    print("things on the ground:", dict(n))
    return np.vstack(G)


def main():
    L, points = lines()
    T = things()
    tree = shapely.STRtree(shapely.linestrings(np.stack([L["a"], L["b"]], 1)))
    size = np.where(T[:, 3] < 0, T[:, 4], np.hypot(T[:, 3], T[:, 4]))
    t, k = [], []
    for q in np.array_split(np.arange(len(T)), max(1, len(T) // 20000)):
        a, b = tree.query(shapely.points(T[q, :2]), predicate="dwithin", distance=float(7.5))
        t.append(q[a]); k.append(b)
    t, k = np.concatenate(t), np.concatenate(k)
    d = (L["b"][k] - L["a"][k]) / L["len"][k][:, None]
    r = T[t, :2] - L["a"][k]
    along = (r * d).sum(1)
    c = np.clip(along, 0, L["len"][k])
    lat = r[:, 0] * -d[:, 1] + r[:, 1] * d[:, 0]
    far = np.hypot(along - c, lat)
    keep = far < 7 + size[t]
    t, k, d, c, along, lat, far = (v[keep] for v in (t, k, d, c, along, lat, far))
    # of each line the place that is nearest to the thing
    o = np.lexsort((far, L["e"][k], t))
    first = np.r_[True, (t[o][1:] != t[o][:-1]) | (L["e"][k][o][1:] != L["e"][k][o][:-1])]
    o = o[first]
    t, k, d, c, along, lat = (v[o] for v in (t, k, d, c, along, lat))
    s, u = np.sin(T[t, 2]), np.cos(T[t, 2])                     # the depth runs along (s, u), the width along (u, -s)
    p, q = np.abs(d[:, 0] * s + d[:, 1] * u), np.abs(d[:, 0] * u - d[:, 1] * s)
    w, h = T[t, 3], T[t, 4]
    # one that stands askew to the line would fill far more of the way than it does: it goes in pieces of half a metre, each of them at its own place beside the line
    skew = (w > 0) & (np.maximum(w, h) > .35) & (np.minimum(p, q) > .2) & (np.maximum(w, h) < 9)
    if skew.any():
        i = np.flatnonzero(skew)
        nw, nh = np.ceil(2 * w[i] / .5).astype(int), np.ceil(2 * h[i] / .5).astype(int)
        m = np.repeat(i, nw * nh)
        o = np.arange(len(m)) - np.repeat(np.r_[0, np.cumsum(nw * nh)[:-1]], nw * nh)
        cw, ch = np.repeat(nw, nw * nh), np.repeat(nh, nw * nh)
        x, y = (o % cw + .5) / cw * 2 - 1, (o // cw + .5) / ch * 2 - 1
        edge = (o % cw == 0) | (o % cw == cw - 1) | (o // cw == 0) | (o // cw == ch - 1)     # the inside of a large one says nothing new
        m, x, y, cw, ch = (v[edge] for v in (m, x, y, cw, ch))
        X = np.column_stack([T[t[m], 0] + x * w[m] * u[m] + y * h[m] * s[m], T[t[m], 1] - x * w[m] * s[m] + y * h[m] * u[m]])
        # where on the same line each piece lies: on the pieces of line around the place of the whole
        best, bk, ba, bl = np.full(len(m), 1e9), k[m].copy(), along[m].copy(), lat[m].copy()
        for step in range(-4, 5):
            kk = np.clip(k[m] + step, 0, len(L["e"]) - 1)
            r = X - L["a"][kk]
            dd = (L["b"][kk] - L["a"][kk]) / L["len"][kk][:, None]
            al = (r * dd).sum(1)
            la = r[:, 0] * -dd[:, 1] + r[:, 1] * dd[:, 0]
            f = np.hypot(al - np.clip(al, 0, L["len"][kk]), la)
            better = (L["e"][kk] == L["e"][k[m]]) & (f < best)
            best[better], bk[better], ba[better], bl[better] = f[better], kk[better], al[better], la[better]
        half = np.maximum(w[m] / cw, h[m] / ch)
        o = ~skew
        t, k, along, lat = np.r_[t[o], t[m]], np.r_[k[o], bk], np.r_[along[o], ba], np.r_[lat[o], bl]
        w, h, p, q = np.r_[w[o], -half], np.r_[h[o], half], np.r_[p[o], half], np.r_[q[o], half]
        c = np.clip(along, 0, L["len"][k])
    a, b = np.where(w < 0, h, p * h + q * np.abs(w)), np.where(w < 0, h, q * h + p * np.abs(w))
    # past the end of a line: only what reaches back over it counts
    over = np.abs(along - c)
    ok = (over < a + .3) & (lat - b < L["hi"][k] + REACH + .25) & (lat + b > -L["lo"][k] - REACH - .25)
    out = np.zeros(int(ok.sum()), ROW)
    at = L["at"][k] + along
    out["e"], out["s0"], out["s1"] = L["e"][k][ok], (at - a)[ok], (at + a)[ok]
    out["l0"], out["l1"] = np.clip(np.round((lat - b)[ok] * 100), -32000, 32000), np.clip(np.round((lat + b)[ok] * 100), -32000, 32000)
    tile = np.floor(T[t[ok], :2] / TILE).astype(int)
    D = OUT / "walks"
    D.mkdir(exist_ok=True)
    old = {f.name for f in D.glob("*_*.bin")}
    n = 0
    order = np.lexsort((out["l0"], out["s0"], out["e"], tile[:, 1], tile[:, 0]))
    out, tile = out[order], tile[order]
    cut = np.r_[0, np.flatnonzero((np.diff(tile, axis=0) != 0).any(1)) + 1, len(out)]
    for a, b in zip(cut[:-1], cut[1:]):
        name = f"{tile[a, 0]}_{tile[a, 1]}.bin"
        (D / name).write_bytes(np.array([points, b - a], "<u4").tobytes() + out[a:b].tobytes())
        old.discard(name)
        n += 1
    for f in old:
        (D / f).unlink()
    print(f"walks/: {n} tiles, {len(out)} places beside lines, {len(out) * ROW.itemsize / 1e6:.1f} MB, the largest {np.diff(cut).max() * ROW.itemsize / 1000:.0f} kB")


if __name__ == "__main__":
    main()

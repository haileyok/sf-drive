"""Ways across junctions on which a car would run over a kerb, laid anew: public/data/turns.json {key: [x, z, ...] or null}, null = no car goes there.

The page lays a curve from the end of one lane to the start of the next (src/world/traffic/network.ts). It doesn't know the kerbs, so at tight corners, islands and
bent junctions some of them cut across. Here each such curve gets other handles and a bulge until both wheels stay on the road. Run after streets.py and ground.py:
    node tools/turns.mjs public/data /tmp/turns.json && python pipeline/turns.py /tmp/turns.json
"""
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

from common import OUT, WORK

HALF, AXLE = 0.98, 1.35          # half a car's width with a little air, half its wheelbase
_g = {}


def _init():
    k = np.asarray(pickle.loads((WORK / "surfaces.pkl").read_bytes())["kerbs"][0], float)
    _g["seg"] = shapely.linestrings(k.reshape(-1, 2, 2))
    _g["tree"] = shapely.STRtree(_g["seg"])


def _axles(p, u, v):
    """Middle of the front and rear axles along the curve, with four metres of the lanes on both sides."""
    q = np.vstack([p[0] - u * 4, p, p[-1] + v * 4])
    d = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
    s = np.arange(0, d[-1], 0.4)
    m = np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])]
    k = int(round(AXLE / 0.4))
    f, r = m[2 * k:], m[:-2 * k]
    return np.vstack([f, r, (f + r) / 2])


def _cost(p, u, v, near, d0):
    a = np.maximum(0, HALF - shapely.distance(shapely.points(_axles(p, u, v)), near))
    t = np.diff(p, axis=0)
    l = np.linalg.norm(t, axis=1)
    h = np.unwrap(np.arctan2(t[:, 0], t[:, 1]))
    bend = np.abs(np.diff(h)) / np.maximum(0.3, (l[1:] + l[:-1]) / 2)
    return (a ** 2).sum() * 4 + (np.maximum(0, bend - 0.17) ** 2).sum() * 60 + (bend ** 2).sum() * 1.5 + 0.05 * (l.sum() / d0 - 1), a.max()


def _lay(a, b, u, v, k1, k2, bulge, n):
    t = np.linspace(0, 1, n)[:, None]
    s = 1 - t
    p = s ** 3 * a + 3 * s * s * t * (a + u * k1) + 3 * s * t * t * (b - v * k2) + t ** 3 * b
    c = b - a
    side = np.array([c[1], -c[0]]) / max(1e-6, np.hypot(*c))
    return p + side * bulge * np.sin(np.pi * t) ** 2


def _one(t):
    p = np.array(t["pts"]).reshape(-1, 2)
    if t["way"] == "back" or np.linalg.norm(p[-1] - p[0]) < 3:
        return None
    k = _g["tree"].query(shapely.box(*(p.min(0) - 9), *(p.max(0) + 9)))
    if not len(k):
        return None
    near = shapely.multilinestrings(_g["seg"][k])
    shapely.prepare(near)
    u, v, a, b = np.array(t["u"]), np.array(t["v"]), p[0], p[-1]
    d = float(np.linalg.norm(b - a))
    c0, over0 = _cost(p, u, v, near, d)
    # what cannot be helped: the ends belong to the lanes
    ends = np.maximum(0, HALF - shapely.distance(shapely.points(np.vstack([a, b, a - u * 2, b + v * 2])), near)).max()
    if over0 < max(0.3, ends + 0.15):
        return None
    best, bp, bo = c0, p, over0
    n = max(8, int(d / 1.2) + 2)
    for bulge in (0, 0.6, -0.6, 1.2, -1.2, 2, -2, 3, -3, 4.5, -4.5):
        for k1 in (0.2, 0.4, 0.6, 0.85, 1.1):
            for k2 in (0.2, 0.4, 0.6, 0.85, 1.1):
                q = _lay(a, b, u, v, k1 * d, k2 * d, bulge, n)
                c, o = _cost(q, u, v, near, d)
                if c < best:
                    best, bp, bo = c, q, o
    return t["key"], over0, bo, max(ends, 0), (bp if best < c0 * 0.8 else None), t["way"], t["ways"]


def main():
    T = json.loads(open(sys.argv[1]).read())
    with ProcessPoolExecutor(int(os.environ.get("SF_PROCS", 16)), initializer=_init) as ex:
        R = [r for r in ex.map(_one, T, chunksize=64) if r]
    out, left, gone = {}, {}, 0
    for key, was, now, ends, p, way, ways in sorted(R, key=lambda r: -r[2]):
        lane = key.split(">")[0]
        n = left.setdefault(lane, ways)
        if now > max(0.6, ends + 0.3) and n > 1:
            out[key] = None
            left[lane] = n - 1
            gone += 1
        elif p is not None:
            out[key] = [round(float(x), 2) for x in p.ravel()]
    was, now = np.array([r[1] for r in R]), np.array([r[2] for r in R])
    print(f"{len(T)} ways, {len(R)} over a kerb by more than 0.3 m (median {np.median(was):.2f}); laid anew {len(out) - gone}, closed {gone}, still over by more than 0.3 m {sum(1 for r in R if r[2] > 0.3 and out.get(r[0], 1) is not None)} (median now {np.median(now):.2f})")
    (OUT / "turns.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()

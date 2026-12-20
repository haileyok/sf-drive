"""Plants on untended ground (ground_wild.py): thickets of low bushes where the lidar has one, tufts and weeds in the dry grass, ferns and creepers
along the edge of the woods. Called by items_place.py."""
from __future__ import annotations

import numpy as np

from common import CORE, WORK
from ground_wild import grids
from heightfield import X0, Z0
from streets_base import ground, log, rnd

# kind: share, for each sort of ground
TUFTS = {
    1: (("grass_clump", .70), ("sourgrass", .14), ("dandelions", .08), ("lavender_bush", .05), ("dock_weeds", .03)),
    2: (("grass_clump", .50), ("lavender_bush", .22), ("sourgrass", .12), ("flower_spikes", .08), ("fern_clump", .08)),
    3: (("fern_clump", .36), ("ground_cover", .26), ("periwinkle_patch", .22), ("sourgrass", .14), ("calla_lily", .02)),
}
# looks that can grow without a gardener: no red fountain grass, no red-hot pokers, no clipped camellias
LOOKS = {"grass_clump": (1, 1, 2, 4, 4), "lavender_bush": (0, 2, 2), "flower_spikes": (0, 3, 4), "shrub_round": (1, 4, 4)}
ROOM = {1: 15.0, 2: 13.0, 3: 15.0}      # square metres for each
EDGE = 24.0                              # so far into a wood; nobody sees the ferns behind


def place(P, cat, near=None):
    from scipy.ndimage import distance_transform_edt, maximum_filter

    f = WORK / "wild.npy"
    if not f.exists() or "shrub_round" not in cat:
        return
    w = np.load(f)
    tall = grids()[2]
    x0, z0, x1, z1 = (int(v) for v in CORE)
    win = np.s_[z0 - int(Z0):z1 - int(Z0), x0 - int(X0):x1 - int(X0)]
    w, tall = w[win], np.nan_to_num(tall[win])
    in_ = distance_transform_edt(w > 0)                                    # from everything that is tended or paved
    n = {}

    def add(kind, x, z, y, scale, key, first=True):
        c = cat[kind]
        if near and (x - near[0]) ** 2 + (z - near[1]) ** 2 > near[2] ** 2 or first and not P.free((x, z), .3):
            return False
        own = LOOKS.get(kind)
        look = (own[int(rnd("wl", *key) * len(own))] + .5) / c["looks"] if own else None
        scale = round(float(np.clip(scale, .5, 2.3)), 3)
        P.put(kind, np.array([x, z]), y, 6.28 * rnd("wh", *key), key, "wild", look=look, size=scale)
        P.block((x, z), .45 * c["size"][0] * scale)
        n[kind] = n.get(kind, 0) + 1
        return True

    # bushes: tops of what is between knee and roof height; each is a few round heads that grow into one another, sunk so that no ball shows
    k, i = np.where((w > 0) & (w != 3) & (tall > .55) & (tall < 3.2) & (maximum_filter(tall, 3) == tall) & (in_ > 1.0))
    p = np.column_stack([i + x0, k + z0]) + np.column_stack([[rnd("wx", a, b), rnd("wz", a, b)] for a, b in zip(i, k)]).T - .5
    y, h = ground(p), .68                                                  # height of the small-leaved looks
    heads = []
    for (x, z), yy, t in sorted(zip(p, y, tall[k, i]), key=lambda e: -e[2]):
        key = (round(float(x), 2), round(float(z), 2))
        s = min(t * 1.2 / h, 2.3)
        if add("shrub_round", x, z, yy - .16 * h * s, s, key):
            heads += [(x + .62 * s * np.cos(a), z + .62 * s * np.sin(a), s * (.5 + .3 * rnd("wq", *key, q)), (*key, q))
                      for q in range(1 + (t > .9) + (t > 1.6)) for a in [6.28 * rnd("wa", *key) + q * 2.4]]
    if heads:
        for (x, z, s, key), yy in zip(heads, ground(np.array([e[:2] for e in heads]))):
            if P.free((x, z), -.5):
                add("shrub_round", x, z, yy - .2 * h * s, s, key, False)
    for c, mix in TUFTS.items():
        m = (w == c) & (in_ > .8) & (in_ < EDGE if c == 3 else True)
        k, i = np.where(m)
        r = np.random.default_rng(c)
        pick = r.random(len(k)) < 1 / ROOM[c]
        p = np.column_stack([i[pick] + x0, k[pick] + z0]) + r.random((pick.sum(), 2)) - .5
        y = ground(p)
        for (x, z), yy in zip(p, y):
            key = (round(float(x), 2), round(float(z), 2))
            u = rnd("wk", *key)
            for kind, s in mix:
                u -= s
                if u <= 0:
                    break
            if kind in cat:
                add(kind, x, z, yy - .03, .75 + .6 * rnd("ws", *key), key)
    log("plants on untended ground", n)

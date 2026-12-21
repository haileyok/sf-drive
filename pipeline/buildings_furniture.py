"""Where the furniture stands in the shops one looks into from close by: the same sums as src/buildings/furniture.ts, for whoever puts things behind the panes.

    F = Furniture(<shops.json>'s rows in one list, <assets/facades/furniture.bin>)
    F.boxes(i)                      n x 6: from, to along the front (metres from its left end, for who stands before it), depth behind the wall from, to, height above the floor from, to
    F.clash(i, c, p, y, h, size)    does thing `c` of the items' catalogue at p, on level y, turned by h, stand in a piece of furniture of shop i?
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

LOOKS = {0: (5, 1), 2: (6,), 3: (3, 4), 6: (0, 1, 2), 7: (7,)}      # src/buildings/layers.ts
KINDS, DEEP = 11, 6.0


def room_of(byte):
    k = min(KINDS - 1, byte // 23)
    what = max(0, min(3, int(np.floor((byte - k * 23 - 3) * .2))))
    l = LOOKS.get(k, ())
    return 11 + l[what - 1] if 0 < what <= len(l) else k


class Furniture:
    def __init__(self, rooms, file):
        b = Path(file).read_bytes()
        n = struct.unpack_from("<I", b)[0]
        self.r = [(q["box"], np.array([g[4:] for g in q["groups"]], float)) for q in json.loads(b[4:4 + n])]
        self.rooms, self.had = rooms, {}

    def boxes(self, i):
        if i in self.had:
            return self.had[i]
        r = self.rooms[i]
        L, byte = float(np.hypot(r[4] - r[2], r[5] - r[3])), int(r[14])
        (W, H, D), g = self.r[room_of(byte)]
        w, h = max(3, round(L * 10) / 10), max(3, r[13] - r[6] + .35)
        y = float(np.float32(byte)) * .754878
        flip, sx, sy, sz, half = (1 if y % 1 > .5 else -1), w / W, h / H, DEEP / D, W / 2
        x0, x1, d0, d1, z0, z1 = g.T
        ax = np.where(x0 < .15 - half, -half, np.where(x1 > half - .15, half, (x0 + x1) / 2))
        fx = np.where((sx > 1) & (x1 - x0 < 2.3), 1, sx)
        hangs, stands, tall = z1 > H - .15, z0 < .3, z1 - z0
        az = np.where(hangs, H, np.where(stands, 0, (z0 + z1) / 2))
        fz = np.where((sy > 1) & ~(hangs & stands) & (tall < 2.6), 1, sy)
        a, b = L / 2 + flip * (ax * sx + (x0 - ax) * fx), L / 2 + flip * (ax * sx + (x1 - ax) * fx)
        o = np.stack([np.minimum(a, b), np.maximum(a, b), d0 * sz, d1 * sz, az * sy + (z0 - az) * fz, az * sy + (z1 - az) * fz], 1)
        if r[11] >= 0:                                       # nothing stands in the recess of the door
            inn, lo, hi = r[9] + 1.14, max(.5, r[11] - .94) - .08, min(L - .5, r[11] + .94) + .08
            o = o[~((o[:, 1] > lo) & (o[:, 0] < hi) & (o[:, 2] < inn))]
        self.had[i] = o
        return o

    def clash(self, i, c, p, y, h, size=1.0, slack=.04):
        r = self.rooms[i]
        a, u = np.array(r[2:4]), np.array([r[4] - r[2], r[5] - r[3]])
        u = u / max(np.hypot(*u), 1e-6)
        n = np.array([-u[1], u[0]])                          # into the house
        x, z = np.array([np.cos(h), -np.sin(h)]), np.array([np.sin(h), np.cos(h)])
        q = np.asarray(p, float) + (x * (c["max"][0] + c["min"][0]) + z * (c["max"][2] + c["min"][2])) / 2 * size - a
        hx, hz = (c["max"][0] - c["min"][0]) / 2 * size, (c["max"][2] - c["min"][2]) / 2 * size
        s, t, es, et = q @ u, q @ n, hx * abs(x @ u) + hz * abs(z @ u) - slack, hx * abs(x @ n) + hz * abs(z @ n) - slack
        lo, hi = y + c["min"][1] * size - r[6] + slack, y + c["max"][1] * size - r[6] - slack
        b = self.boxes(i)
        return bool(((b[:, 1] > s - es) & (b[:, 0] < s + es) & (b[:, 3] > t - et) & (b[:, 2] < t + et) & (b[:, 5] > lo) & (b[:, 4] < hi)).any())


def clear(F, cat, src, out):
    """Copies the item tiles of a folder without what stands in the furniture: rows of things in shops have the byte of the shop's light as their tenth number."""
    from scipy.spatial import cKDTree
    tree = cKDTree([((r[2] + r[4]) / 2, (r[3] + r[5]) / 2) for r in F.rooms])
    n = [0, 0, 0]
    for f in sorted(Path(src).glob("*.json")):
        if "_" not in f.stem:
            (Path(out) / f.name).write_bytes(f.read_bytes())
            continue
        d = json.loads(f.read_text())
        i, j = map(int, f.stem.split("_")[-2:])
        keep = []
        for q in d["rows"]:
            if len(q) > 9:
                n[0] += 1
                p, shop = np.array([q[2] + i * 256, q[4] + j * 256]), None
                for m in tree.query_ball_point(p, 24):
                    r = F.rooms[m]
                    a, u = np.array(r[2:4]), np.array([r[4] - r[2], r[5] - r[3]])
                    L = max(np.hypot(*u), 1e-6)
                    s, t = (p - a) @ u / L, (p - a) @ np.array([-u[1], u[0]]) / L
                    if int(r[14]) == int(q[9]) and -.5 < s < L + .5 and -.3 < t < 4.5 and abs(q[3] - r[6]) < 5:
                        shop = m
                        break
                n[2] += shop is None
                if shop is not None and F.clash(shop, cat[d["kinds"][q[0]]], p, q[3], q[5], q[6]):
                    n[1] += 1
                    continue
            keep.append(q)
        d["rows"] = keep
        (Path(out) / f.name).write_text(json.dumps(d, separators=(",", ":")))
    print(f"{n[0]} things in shops, {n[1]} left out where furniture stands, {n[2]} belong to no shop of the list")


if __name__ == "__main__":
    # python buildings_furniture.py <shops.json> <furniture.bin> [<catalogue.json> <folder of item tiles> <out>]
    F = Furniture([r for rows in json.loads(Path(sys.argv[1]).read_text()).values() for r in rows], sys.argv[2])
    if len(sys.argv) > 5:
        c = json.loads(Path(sys.argv[3]).read_text())
        clear(F, c.get("kinds", c), sys.argv[4], sys.argv[5])
    else:
        print(len(F.rooms), "shops,", sum(len(F.boxes(i)) for i in range(len(F.rooms))), "pieces")

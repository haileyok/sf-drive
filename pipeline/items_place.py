"""Where the small things of docs/ITEMS.md lie.

  python items_place.py [--near x,z,r]     -> public/data/items/{tile}.json: {"kinds": [...], "rows": [[kind, look, x, y, z, heading, scale]]}

Every house front, shop front, tree bed and stretch of kerb is a place with its own chance of having something. A place that has something
gets a group: one kind picked by its weight for that place, then more of the same group. Nothing stands in the way of people walking.
Run after the buildings, the trees and whenever the catalogue has grown.
"""
import argparse
import json

import numpy as np

from common import CORE, OUT
from heightfield import H
from streets_base import log, rnd

CAT = json.loads((OUT.parent / "assets/items/catalogue.json").read_text())
HOMES, SHOPS = {"flats", "apartments", "house"}, {"mixed", "retail"}
WALK = 0.15                       # paving above the street


class Place:
    def __init__(self):
        self.tiles, self.disc, self.n = {}, {}, {}
        self.by = {}
        for k, c in CAT.items():
            for p, w in c["places"].items():
                self.by.setdefault(p, []).append((k, w))

    def free(self, p, r):
        i, j = int(p[0] // 4), int(p[1] // 4)
        return all((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 > (q[2] + r) ** 2 for a in (-1, 0, 1) for b in (-1, 0, 1) for q in self.disc.get((i + a, j + b), ()))

    def block(self, p, r):
        self.disc.setdefault((int(p[0] // 4), int(p[1] // 4)), []).append((p[0], p[1], r))

    def pick(self, place, key, group=None):
        c = [(k, w) for k, w in self.by.get(place, ()) if group is None or CAT[k]["group"] == group]
        if not c:
            return None
        t = rnd("pick", place, *key) * sum(w for _, w in c)
        for k, w in c:
            t -= w
            if t <= 0:
                return k
        return c[-1][0]

    def put(self, kind, p, y, heading, key, place):
        c = CAT[kind]
        lo, hi = c.get("scale", [1, 1])
        t = self.tiles.setdefault((int(p[0] // 256), int(p[1] // 256)), ([], []))
        if kind not in t[0]:
            t[0].append(kind)
        t[1].append([t[0].index(kind), int(rnd("look", *key) * c["looks"]), round(float(p[0] % 256), 3), round(float(y), 3), round(float(p[1] % 256), 3),
                     round(float(heading), 3), round(lo + (hi - lo) * rnd("size", *key), 3)])
        self.n[place] = self.n.get(place, 0) + 1

    def group(self, place, n, key, o, along, out, room, height, against):
        """A few things side by side. o: middle of the spot, along/out: unit vectors, room: length there is, against: they stand at a wall."""
        first = self.pick(place, key)
        if not first:
            return
        at = -room / 2
        for i in range(n):
            k2 = (*key, i)
            kind = first if i == 0 else (self.pick(place, k2, CAT[first]["group"]) if rnd("same", *k2) < .75 else self.pick(place, k2))
            c = CAT[kind]
            w, d = c["max"][0] - c["min"][0], c["max"][2] - c["min"][2]
            at += w / 2 + .04 + .5 * rnd("gap", *k2) ** 2
            if at + w / 2 > room / 2:
                break
            turn = (rnd("turn", *k2) - .5) * (.12 if c["back"] else .7 if w / max(d, .01) > 1.6 or against else 6.28)
            deep = -c["min"][2] + .015 if against and c["back"] else d / 2 + .06 + .22 * rnd("deep", *k2) if against else (rnd("deep", *k2) - .5) * .35
            p = o + along * at + out * deep
            at += w / 2
            if self.free(p, min(w, d) * .5):
                self.put(kind, p, height(p), np.arctan2(*out) + turn, k2, place)
                self.block(p, max(w, d) * .5)

    def write(self):
        d = OUT / "items"
        d.mkdir(exist_ok=True)
        for f in d.glob("*.json"):
            f.unlink()
        for (i, j), (kinds, rows) in self.tiles.items():
            (d / f"{i}_{j}.json").write_text(json.dumps({"kinds": kinds, "rows": rows}, separators=(",", ":")))


def fronts(b, o):
    """Street fronts of a building: (a, b, outward normal, walk heights, distance to the kerb)."""
    for p in b["parts"]:
        r = np.array(p["ring"]).reshape(-1, 2) + o
        area = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
        for k, e in enumerate(p["edges"]):
            if e["k"] != "street" or "wa" not in e or "d" not in e:
                continue
            a, c = r[k], r[(k + 1) % len(r)]
            L = np.hypot(*(c - a))
            if L < 2.2:
                continue
            u = (c - a) / L
            n = np.array([u[1], -u[0]]) * (1 if area > 0 else -1)
            yield a, c, u, n, L, e["wa"], e["wb"], e["d"]


def run(near=None):
    P = Place()
    ground = lambda q: float(H.sample(q[0], q[1])) + WALK  # noqa: E731
    tiles = [(i, j) for i in range(-10, 9) for j in range(-9, 10)]
    if near:
        tiles = [(i, j) for i, j in tiles if np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) < near[2] + 190]
    trees = []
    for i, j in tiles:
        f = OUT / f"props/{i}_{j}.json"
        for k, rows in (json.loads(f.read_text()) if f.exists() else {}).items():
            for r in rows:
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                tree = k.startswith(("tree", "palm"))
                P.block(p, .32 if tree else .4)
                if tree:
                    trees.append((p, r[1]))
    for i, j in tiles:
        f = OUT / f"buildings/{i}_{j}.json"
        for b in json.loads(f.read_text())["buildings"] if f.exists() else []:
            for q, (a, c, u, n, L, ya, yb, d) in enumerate(fronts(b, np.array([i * 256., j * 256.]))):
                key = (b["id"], q)
                if d > 9 or d < 2.2:
                    continue
                y = lambda p, a=a, u=u, L=L, ya=ya, yb=yb: ya + (yb - ya) * float(np.clip((p - a) @ u / L, 0, 1))  # noqa: E731
                home, shop = b["use"] in HOMES, b["use"] in SHOPS
                s = lambda t, a=a, u=u, L=L: a + u * (L * t)  # noqa: E731
                if home and rnd("stoop", *key) < .42:                                   # beside the door: plants, parcels, shoes
                    P.group("stoop", 1 + int(rnd("ns", *key) * 3.4), (*key, "s"), s(.2 if rnd("side", *key) < .5 else .8) + n * .02, u, n, min(2.4, L * .4), y, True)
                if home and rnd("walk", *key) < .10:
                    P.group("sidewalk_home", 1 + int(rnd("nw", *key) * 2.5), (*key, "w"), s(.5) + n * .02, u, n, min(3, L * .5), y, True)
                if (home or shop) and rnd("bulk", *key) < .022:                       # moving day, or left for whoever wants it
                    P.group("kerb_bulk", 3 + int(rnd("nb", *key) * 6), (*key, "b"), s(.5) + n * (d - .75), u, -n, min(4.5, L * .8), ground, False)
                if shop:
                    if rnd("shop", *key) < .7:
                        P.group("sidewalk_shop", 1 + int(rnd("np", *key) * 3), (*key, "p"), s(.25 + .5 * rnd("pp", *key)) + n * .05, u, n, min(3.2, L * .5), y, True)
                    if d > 3.2 and rnd("board", *key) < .3:
                        P.group("sidewalk_shop", 1, (*key, "k"), s(.3 + .4 * rnd("kp", *key)) + n * (d - .7), u, n, 1.2, ground, False)
                    if d > 3.0 and rnd("cafe", *key) < .22:
                        P.group("cafe", 2 + int(rnd("nc", *key) * 4), (*key, "c"), s(.5) + n * .1, u, n, min(5, L * .7), y, True)
                for m in range(int(L // 7)):                                          # what the wind and people leave
                    if rnd("lit", *key, m) < .11:
                        k = P.pick("sidewalk_shop" if shop else "sidewalk_home", (*key, "l", m), "litter")
                        p = s((m + rnd("lx", *key, m)) * 7 / L) + n * (d - .15 - .5 * rnd("ly", *key, m) ** 2)
                        if k and P.free(p, .1):
                            P.put(k, p, ground(p), 6.28 * rnd("lh", *key, m), (*key, "l", m), "litter")
    for p, y in trees:
        key = (round(float(p[0]), 1), round(float(p[1]), 1))
        if rnd("bed", *key) < .13:
            h = 6.28 * rnd("bh", *key)
            q = p + .55 * np.array([np.sin(h), np.cos(h)])
            k = P.pick("tree_bed", key)
            if k and P.free(q, .1):
                P.put(k, q, ground(q) - .02, h, key, "tree_bed")
                P.block(q, .3)
    P.write()
    log("items", sum(P.n.values()), P.n, "tiles", len(P.tiles), "kinds", len(CAT))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--near", type=lambda s: [float(v) for v in s.split(",")])
    run(a.parse_args().near)
    assert CORE

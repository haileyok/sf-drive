"""Where the small things of docs/ITEMS.md lie.

  python items_place.py [--out folder [--near x,z,r]]     -> public/data/items/{tile}.json, or the folder (for a part of the map, to try things): {"kinds": [...], "rows": [[kind, look, x, y, z, heading, scale, (slope x, slope z)]]}

Every house front, shop front, tree bed and stretch of kerb is a place with its own chance of having something. A place that has something
gets a group: one kind picked by its weight for that place, then more of the same group. Nothing stands in the way of people walking.
Run after the buildings, the trees and whenever the catalogue has grown.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import items_wild
from common import CORE, OUT, WORK
from streets_base import ground as on_ground
from streets_base import log, rnd

CAT = json.loads((OUT.parent / "assets/items/catalogue.json").read_text())
CELL_TRIS = 250_000
HOMES, SHOPS = {"flats", "apartments", "house"}, {"mixed", "retail"}


class Place:
    def __init__(self):
        self.tiles, self.disc, self.n = {}, {}, {}
        self.by = {}
        for k, c in CAT.items():
            for p, w in c["places"].items():
                if c.get("mount") and not p.startswith("wall"):      # it hangs on a wall whatever the place: items_fixtures.py
                    continue
                self.by.setdefault(p, []).append((k, w))

    def free(self, p, r):
        i, j = int(p[0] // 4), int(p[1] // 4)
        return all((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 > (q[2] + r) ** 2 for a in (-1, 0, 1) for b in (-1, 0, 1) for q in self.disc.get((i + a, j + b), ()))

    def block(self, p, r):
        self.disc.setdefault((int(p[0] // 4), int(p[1] // 4)), []).append((p[0], p[1], r))

    def pick(self, place, key, group=None, lean=True):
        """A kind for this place by weight; lean: there is a wall for things that need one."""
        c = [(k, w) for k, w in self.by.get(place, ()) if (group is None or CAT[k]["group"] == group) and (lean or not CAT[k]["back"])]
        if not c:
            return None
        t = rnd("pick", place, *key) * sum(w for _, w in c)
        for k, w in c:
            t -= w
            if t <= 0:
                return k
        return c[-1][0]

    def put(self, kind, p, y, heading, key, place, look=None, lies=False):
        """lies: thin and flat, so it follows the slope of the ground."""
        c = CAT[kind]
        lo, hi = c.get("scale", [1, 1])
        t = self.tiles.setdefault((int(p[0] // 256), int(p[1] // 256)), ([], []))
        if kind not in t[0]:
            t[0].append(kind)
        t[1].append([t[0].index(kind), int((rnd("look", *key) if look is None else look) * c["looks"]), round(float(p[0] % 256), 3), round(float(y), 3), round(float(p[1] % 256), 3),
                     round(float(heading), 3), round(lo + (hi - lo) * rnd("size", *key), 3)])
        if lies:
            q = on_ground([p + (.2, 0), p - (.2, 0), p + (0, .2), p - (0, .2)])
            sx, sz = (q[0] - q[1]) / .4, (q[2] - q[3]) / .4
            if abs(sx) < .5 and abs(sz) < .5:
                t[1][-1] += [round(float(sx), 3), round(float(sz), 3)]
        self.n[place] = self.n.get(place, 0) + 1

    def group(self, place, n, key, o, along, out, room, height, against, first=None, same=.75):
        """A few things side by side. o: middle of the spot, along/out: unit vectors, room: length there is, against: they stand at a wall.
        first: the kind to begin with, same: chance that the next thing is of the same group."""
        first = first if first in CAT else self.pick(place, key, None, against)
        if not first:
            return
        at = -room / 2
        for i in range(n):
            k2 = (*key, i)
            kind = first if i == 0 else (self.pick(place, k2, CAT[first]["group"], against) or first if rnd("same", *k2) < same else self.pick(place, k2, None, against))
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
                self.put(kind, p, height(p), np.arctan2(*out) + turn, k2, place, None, c["max"][1] < .13)
                self.block(p, max(w, d) * .5)

    def tables(self, n, key, o, along, out, room, height):
        """Tables of one kind along a café's front, two chairs of one kind at each."""
        u = rnd("chair", *key)
        chair = "cafe_chair" if u < .75 or "folding_chair" not in CAT else "folding_chair" if u < .9 else "wood_chair"
        lt, lc = rnd("lt", *key), rnd("lc", *key)
        step = 1.95
        n = min(n, int(room / step))
        for i in range(n):
            k = (*key, i)
            p = o + along * ((i - (n - 1) / 2) * step) + out * (.5 + .06 * rnd("t", *k))
            if not self.free(p, .7):
                continue
            self.put("cafe_table", p, height(p), 6.28 * rnd("th", *k), k, "cafe", lt)
            for q, side in enumerate((-1, 1)):
                kk = (*k, q)
                if rnd("gone", *kk) < .06:
                    continue
                c = p + along * side * (.56 + .16 * rnd("pull", *kk)) + out * (rnd("off", *kk) - .5) * .14
                self.put(chair, c, height(c), np.arctan2(*(-along * side)) + (rnd("ct", *kk) - .5) * .7, kk, "cafe", lc)
            self.block(p, .85)

    def thin(self):
        """Near the camera a part of 16 m is drawn with the fine models: none may hold more than CELL_TRIS triangles. Plants go first, here and there."""
        gone = 0
        for tile, (kinds, rows) in self.tiles.items():
            cells = {}
            for m, r in enumerate(rows):
                cells.setdefault((int(r[2] // 16), int(r[4] // 16)), []).append(m)
            out = set()
            for cell, l in cells.items():
                n = sum(CAT[kinds[rows[m][0]]]["lods"][0] for m in l)
                if n <= CELL_TRIS:
                    continue
                plants = lambda m: CAT[kinds[rows[m][0]]]["group"] in ("greens", "flowers", "plants", "weeds", "hedge")  # noqa: E731
                for m in sorted(l, key=lambda m: (not plants(m), rnd("thin", *tile, *rows[m][2:5]))):
                    out.add(m)
                    n -= CAT[kinds[rows[m][0]]]["lods"][0]
                    if n <= CELL_TRIS:
                        break
            if out:
                rows[:] = [r for m, r in enumerate(rows) if m not in out]
                gone += len(out)
        return gone

    def write(self, out=None):
        d = Path(out) if out else OUT / "items"
        d.mkdir(exist_ok=True, parents=True)
        for (i, j), (kinds, rows) in self.tiles.items():      # each beside its place and then over it: the game may be reading
            t = d / f"{i}_{j}.new"
            t.write_text(json.dumps({"kinds": kinds, "rows": rows}, separators=(",", ":")))
            t.replace(d / f"{i}_{j}.json")
        for f in d.glob("*.json"):
            if tuple(map(int, f.stem.split("_"))) not in self.tiles:
                f.unlink()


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


LOW, MID, TALL = "ground_cover gazania_patch periwinkle_patch succulent_bed", "lavender_bush grass_clump fern_clump flower_spikes agapanthus calla_lily rose_bush agave calathea_clump", \
    "hydrangea shrub_round flax cordyline canna elephant_ear"
WEEDS = "dandelions dock_weeds sourgrass"


def yards(P, near=None):
    """Plants in the soil of the front yards (ground_yards.py): a few kinds per yard in clumps, low ones towards the sidewalk, tall ones at the
    house, now and then a hedge along the front, and yards nobody looks after."""
    import shapely
    f = WORK / "ground_yards.pkl"
    if not f.exists() or "shrub_round" not in CAT:
        return
    Y = pickle.loads(f.read_bytes())
    beds = {}
    for q in Y["faces"]:
        if q["name"] == "lot" and q["kind"] in ("bed", "flush"):
            beds.setdefault(q["yard"], []).append(q)
    some = lambda names, *key: [k for k in names.split() if k in CAT][int(rnd("yk", *key) * len([k for k in names.split() if k in CAT]))]  # noqa: E731
    for i, faces in beds.items():
        y = Y["yards"][i]
        o, t, n, D, L = y["o"], y["t"], y["n"], float(y["D"]), float(y["len"])
        if near and np.hypot(*(o - near[:2])) > near[2]:
            continue
        s = y["seed"]
        kind = rnd("yard", s)
        if kind > .93:                                                                # only grass or bare soil
            continue
        wild = kind < .1
        low, mid, tall = [some(LOW, s, 0), some(LOW, s, 1)], [some(MID, s, a) for a in range(3)], [some(TALL, s, a) for a in range(2)]
        looks = {k: rnd("yl", s, k) for k in {*low, *mid, *tall}}
        hedge = None if wild or kind > .3 or D < 1.6 or L < 4 else "hedge_low" if rnd("hk", s) < .6 else "hedge_mid"
        full = .8 + .5 * rnd("yf", s)                                                 # how close together
        for a, q in enumerate(faces):
            room = q["poly"].buffer(-.16)
            if room.is_empty:
                continue
            c = q["coef"]
            up = lambda u, d, c=c: float(c[0] + c[1] * u + c[2] * d + c[3] * u * d)  # noqa: E731
            shapely.prepare(room)
            if hedge and q["k"] == 0:
                for m in range(int(L)):
                    p = o + t * (m + .5 + (L - int(L)) / 2) + n * .42
                    if room.buffer(.1).contains(shapely.Point(p)) and P.free(p, .2):
                        P.put(hedge, p, up(m + .5, .42) - .02, np.arctan2(*-n) + (rnd("ht", s, m) - .5) * .08, (s, "h", m), "yard_edge", looks.get(hedge, rnd("hl", s)))
                        P.block(p, .42)
            # places on a loose grid, the big plants first
            step = 1.15 if wild else .62 / full
            x0, z0, x1, z1 = room.bounds
            spots = []
            for ix in range(int((x1 - x0) / step) + 1):
                for iz in range(int((z1 - z0) / step) + 1):
                    k = (s, a, ix, iz)
                    p = np.array([x0 + (ix + rnd("yx", *k)) * step, z0 + (iz + rnd("yz", *k)) * step])
                    if shapely.contains_xy(room, *p):
                        spots.append((p, k))
            d_ = lambda p: float((p - o) @ n) / max(D, .5)  # noqa: E731
            for p, k in sorted(spots, key=lambda e: -d_(e[0])):
                d, u, v = d_(p), float((p - o) @ t), rnd("yv", *k)
                clump = int(4 * rnd("yc", s, int(u // 1.7), int(d * 3)))              # the same kind stands together
                if wild:
                    if v > .75:
                        continue
                    who, r, look = some(WEEDS, *k), .16, rnd("yw", *k)
                else:
                    if d > .62 and v < .55 and D > 1.2:
                        who = tall[clump % 2]
                    elif d > .3 or D < 1.2:
                        who = mid[clump % 3] if v < .8 else low[clump % 2]
                    else:
                        who = low[clump % 2] if v < .72 else mid[clump % 3]
                    r = .5 * min(CAT[who]["size"][0], CAT[who]["size"][2]) * (.62 if who in low else .72)
                    look = (looks[who] + .25 * rnd("yq", *k)) % 1
                if P.free(p, r):
                    P.put(who, p, up(u, float((p - o) @ n)) - .015, 6.28 * rnd("yh", *k), k, "front_yard", look)
                    P.block(p, r)


def run(near=None, to=None):
    P = Place()
    ground = lambda q: float(on_ground([q])[0])  # noqa: E731
    tiles = [(i, j) for i in range(-10, 9) for j in range(-9, 10)]
    if near:
        tiles = [(i, j) for i, j in tiles if np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) < near[2] + 190]
    trees, lamps = [], []
    for i, j in tiles:
        f = OUT / f"props/{i}_{j}.json"
        for k, rows in (json.loads(f.read_text()) if f.exists() else {}).items():
            for r in rows:
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                tree = k.startswith(("tree", "palm"))
                if k == "parked_car":
                    f = np.array([np.sin(r[3]), np.cos(r[3])])
                    for t in (-1.6, 0, 1.6):
                        P.block(p + f * t, 1.0)
                else:
                    P.block(p, .32 if tree else .4)
                if tree:
                    trees.append((p, r[1]))
                elif k.startswith("lamp") and "pole_banner" in CAT:
                    lamps.append((p, r[1], r[3]))
    shops = {}
    for i, j in tiles:
        f = OUT / f"buildings/{i}_{j}.json"
        for b in json.loads(f.read_text())["buildings"] if f.exists() else []:
            for q, (a, c, u, n, L, ya, yb, d) in enumerate(fronts(b, np.array([i * 256., j * 256.]))):
                key = (b["id"], q)
                if d > 9 or d < 2.2:
                    continue
                y = lambda p, a=a, u=u, L=L, ya=ya, yb=yb: ya + (yb - ya) * float(np.clip((p - a) @ u / L, 0, 1))  # noqa: E731
                home, shop = b["use"] in HOMES, b["use"] in SHOPS
                if shop:
                    shops[(int(a[0] // 48), int(a[1] // 48))] = 1
                s = lambda t, a=a, u=u, L=L: a + u * (L * t)  # noqa: E731
                beside = .2 if rnd("side", *key) < .5 else .8
                if home:                                                              # who lives here shows beside the door
                    who = rnd("who", b["id"])
                    if who < .26:                                                     # likes plants
                        P.group("stoop", 2 + int(rnd("ns", *key) * 5), (*key, "s"), s(beside) + n * .02, u, n, min(3.6, L * .5), y, True, P.pick("stoop", (*key, "f"), "plants"), .93)
                    elif who < .36:                                                   # children
                        P.group("stoop", 2 + int(rnd("ns", *key) * 3), (*key, "s"), s(beside) + n * .02, u, n, min(3.2, L * .5), y, True, "kids_bike" if rnd("kb", *key) < .5 else "rain_boots", .3)
                    elif who < .70:
                        P.group("stoop", 1 + int(rnd("ns", *key) * 3.2), (*key, "s"), s(beside) + n * .02, u, n, min(2.4, L * .4), y, True)
                if home and rnd("walk", *key) < .17:
                    P.group("sidewalk_home", 1 + int(rnd("nw", *key) * 2.5), (*key, "w"), s(1 - beside) + n * .02, u, n, min(3, L * .5), y, True)
                if (home or shop) and rnd("bulk", *key) < .03:                        # moving day, or left for whoever wants it
                    P.group("kerb_bulk", 3 + int(rnd("nb", *key) * 6), (*key, "b"), s(.5) + n * (d - .75), u, -n, min(4.5, L * .8), ground, False)
                elif home and rnd("bags", *key) < .05:                                # rubbish out for the truck
                    P.group("kerb_bulk", 1 + int(rnd("nb", *key) * 3), (*key, "b"), s(.3) + n * (d - .6), u, -n, min(2.5, L * .8), ground, False, "trash_bags", .9)
                if shop:
                    what = rnd("shop", *key)
                    if what < .24 and d > 2.8:
                        P.tables(2 + int(rnd("nc", *key) * 4), (*key, "c"), s(.5) + n * .1, u, n, L * .8, y)
                    elif what < .36:
                        P.group("grocery", 4 + int(rnd("ng", *key) * 7), (*key, "g"), s(.4) + n * .03, u, n, L * .7, y, True, "produce_crate", .9)
                    elif what < .42:
                        P.group("grocery", 4 + int(rnd("ng", *key) * 7), (*key, "g"), s(.5) + n * .03, u, n, L * .75, y, True, "flower_buckets", .8)
                    elif what < .60:                                                  # a pot on each side of the door
                        k = P.pick("sidewalk_shop", (*key, "f"), "plants")
                        for t in (.38, .62):
                            q = s(t) + n * .42
                            if k and P.free(q, .25):
                                P.put(k, q, y(q), 6.28 * rnd("ph", *key, t), (*key, t), "sidewalk_shop", rnd("pl", *key))
                                P.block(q, .3)
                    elif what < .85:
                        P.group("sidewalk_shop", 1 + int(rnd("np", *key) * 3), (*key, "p"), s(.25 + .5 * rnd("pp", *key)) + n * .05, u, n, min(3.2, L * .5), y, True)
                    if d > 3.2 and rnd("board", *key) < .4 and "sandwich_board" in CAT:
                        P.group("sidewalk_shop", 1, (*key, "k"), s(.3 + .4 * rnd("kp", *key)) + n * (d - .7), u, n, 1.2, ground, False, "sandwich_board")
                # lids and boxes of the utilities, square to the kerb
                for m in range(int(L // 4.5)):
                    if d > 1.8 and rnd("lid", *key, m) < .34:
                        k = P.pick("sidewalk_flat", (*key, "lid", m))
                        if k in (None, "tree_grate", "trench_drain") or (k in ("cellar_door", "vault_lights") and not shop):
                            continue
                        free = d - 1.3 if k == "cellar_door" else .45 + (d - 1.0) * rnd("ld", *key, m) ** .5
                        p = s((m + .2 + .6 * rnd("lw", *key, m)) * 4.5 / L) + n * free
                        turn = 0 if k != "spray_marks" else 6.28 * rnd("lt", *key, m)
                        if P.free(p, .35):
                            P.put(k, p, ground(p) + .001, np.arctan2(*n) + turn, (*key, "lid", m), "sidewalk_flat", None, True)
                            P.block(p, .3)
                for m in range(int(L // 5)):                                          # what the wind and people leave: at the kerb or against the wall
                    if rnd("lit", *key, m) < (.34 if shop else .2):
                        k = P.pick("sidewalk_shop" if shop else "sidewalk_home", (*key, "l", m), "litter")
                        out = d - .12 - .4 * rnd("ly", *key, m) ** 2 if rnd("lz", *key, m) < .6 else .12 + .3 * rnd("ly", *key, m)
                        p = s((m + rnd("lx", *key, m)) * 5 / L) + n * out
                        if k and P.free(p, .1):
                            P.put(k, p, ground(p), 6.28 * rnd("lh", *key, m), (*key, "l", m), "litter", None, True)
    yards(P, near)
    items_wild.place(P, CAT, near)
    # banners of a neighbourhood's merchants: a few areas have them, there on every other lamp and all of one kind
    for p, y, h in lamps:
        area = (int(p[0] // 340), int(p[1] // 340))
        key = (round(float(p[0]), 1), round(float(p[1]), 1))
        if rnd("banner", *area) < .3 and rnd("bl", *key) < .55 and shops.get((int(p[0] // 48), int(p[1] // 48))):
            lo, hi = CAT["pole_banner"]["mount"]
            out = np.array([np.sin(h), np.cos(h)])                                    # the arm's side is the road
            P.put("pole_banner", p - out * .085, y + lo + (hi - lo) * .6, h + np.pi, key, "lamp_post", rnd("bk", *area))
    for p, y in trees:
        key = (round(float(p[0]), 1), round(float(p[1]), 1))
        for m in range(3):                                                            # leaves under the tree, most of them in the gutter
            if rnd("leaf", *key, m) < .4 and "leaf_litter" in CAT:
                h = 6.28 * rnd("lh", *key, m)
                q = p + (.7 + 1.9 * rnd("ld", *key, m)) * np.array([np.sin(h), np.cos(h)])
                P.put("leaf_litter", q, ground(q) + .002, h, (*key, "leaf", m), "litter", None, True)
        if rnd("bed", *key) < .22:
            h = 6.28 * rnd("bh", *key)
            q = p + .55 * np.array([np.sin(h), np.cos(h)])
            k = P.pick("tree_bed", key)
            while k == "leaf_litter":
                key = (*key, 1)
                k = P.pick("tree_bed", key)
            if k and P.free(q, .1):
                P.put(k, q, ground(q) - .02, h, key, "tree_bed")
                P.block(q, .3)
    f = WORK / "fixtures.json"
    for tile, rows in (json.loads(f.read_text()) if f.exists() else {}).items():      # on walls and roofs
        t = P.tiles.setdefault(tuple(map(int, tile.split("_"))), ([], []))
        at = {k: i for i, k in enumerate(t[0])}
        for r in rows:
            if r[0] not in CAT:
                continue
            if r[0] not in at:
                at[r[0]] = len(t[0])
                t[0].append(r[0])
            t[1].append([at[r[0]], min(r[1], CAT[r[0]]["looks"] - 1), *r[2:]])
        P.n["fixtures"] = P.n.get("fixtures", 0) + len(rows)
    gone = P.thin()
    P.write(to)
    log("items", sum(P.n.values()), P.n, "thinned", gone, "tiles", len(P.tiles), "kinds", len(CAT))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--near", type=lambda s: [float(v) for v in s.split(",")])
    a.add_argument("--out")
    a = a.parse_args()
    assert a.out or not a.near, "a part of the map only into a folder of its own"
    run(a.near, a.out)
    assert CORE

"""Things and the walls that hold up the lots (GROUND's WORK/ground_drops.pkl).

`Walls.clash` keeps every other thing out of them: nothing on a public stair or in a gap of a wall, no foot across a wall, large pieces half a metre away. Place.put asks it.
`Walls.fill` is what lives on them: ivy and flowers over the edge, ferns and drain pipes in the face, a rail or pots on top, and at the foot weeds, pots and what people lean against a wall behind the house.
Each wall has a character, so that ten metres of ivy are one plant and not ten things that happen to stand in a row. Without the file both do nothing."""
import pickle

import numpy as np
import shapely

import items_ground
from common import WORK
from items_rnd import rnd
from streets_base import log, masks

FAR = 1.2                              # what is longer than this keeps CLEAR metres from a wall
CLEAR = .5
SOFT = items_ground.SOFT
WILDS = {"park", "soil", "path", "median"}

# one plant: how often, the looks that are the same sort
SORTS = [("hanging_ivy", 5, (0, 1, 2, 4)), ("hanging_ivy", 1.5, (3,)), ("hanging_bloom", 2.4, (0, 6)), ("hanging_bloom", 1, (3,)), ("hanging_bloom", 2.6, (1, 4)), ("hanging_bloom", 1.6, (2,)), ("hanging_bloom", 1.2, (5,)), ("hanging_bloom", .8, (7,)),
         ("hanging_rosemary", 3.2, (0, 1, 2, 3)), ("hanging_iceplant", 2.2, (0, 2, 3)), ("hanging_iceplant", 1, (1,))]
WILD_SORTS = [("hanging_ivy", 6, (0, 1, 2, 4)), ("hanging_iceplant", 2.4, (0, 2, 3)), ("hanging_iceplant", 1.4, (1,)), ("hanging_bloom", 2, (1, 4))]

# (kind, weight, height of the wall it needs)
FACE = [("wall_pots", 5, 1.75), ("yard_plaque", 4, 2.0), ("garden_tools", 3.2, 1.75), ("hung_ladder", 3, 1.6), ("wall_fountain", 1.1, 1.75), ("trellis", 2, 2.2)]
CLIMB = [("ivy_wall", 4, 1.9), ("jasmine_wall", 1.6, 2.2), ("bougainvillea", 1.6, 2.7), ("creeping_fig", 2, 2.4)]
FOOT_HARD = ("terracotta_stack 4 geranium_pot 6 lavender_pot 5 citrus_pot 3 fern_pot 4 agave_pot 3 half_barrel 3 wood_trough 4 olive_pot 3 cactus_pot 3 rosemary_pot 3 succulent_bowl 3 hydrangea_pot 3 jade_pot 3 bamboo_planter 2 tomato_pot 2 herb_crate 2 dead_plant 2 "
             "garden_hose 5 watering_can 4 soil_bags 3 firewood 3 compost_bin 2.4 rain_barrel 2 bin_black 2.4 bin_blue 2.4 bin_green 2 wheelbarrow 2 bucket 2.4 step_ladder 1.4 monobloc_chair 2.4 folding_chair 1.4 adirondack 1 grill 1.4 cold_frame 1 garden_statue 1 stone_lantern 1 "
             "birdbath .8 potting_bench 1 lawn_mower .8 kids_bike 1.2 cardboard_bundle .8 paint_tins 1 lumber_stack .7 crack_weeds 9 daisy_tuft 5").split()
FOOT_SOFT = ("fern_clump 8 agapanthus 6 sourgrass 7 dock_weeds 5 dandelions 3 calla_lily 4 nasturtium 5 hydrangea 3 periwinkle_patch 4 ground_cover 3 grass_clump 3 lavender_bush 3 rose_bush 2 flower_spikes 2 fuchsia 2.4 shrub_round 3 geranium_pot 1.4 terracotta_stack 1 "
             "compost_bin 1.6 firewood 1.2 garden_hose 1.2 stepping_stones .7 river_stones 1 birdbath .7 garden_statue .6 raised_bed 1 daisy_tuft 6 wild_radish 1.4 cranesbill 2 foxglove 1.6 hollyhock 1.4").split()
FOOT_WILD = "fern_clump 8 sourgrass 6 dock_weeds 7 dandelions 4 daisy_tuft 5 wild_radish 4 nasturtium 4 crack_weeds 2 bunch_grass 5".split()
CAPS = "geranium_pot 6 succulent_bowl 5 cactus_pot 4 herb_crate 2 terracotta_stack 2 garden_gnome .5 jade_pot 3 agave_pot 2 lavender_pot 3 rosemary_pot 2 broken_pot 1".split()


def table(words, cat):
    return [(k, float(w)) for k, w in zip(words[::2], words[1::2]) if k in cat]


def choose(l, *key):
    t = rnd("choose", *key) * sum(e[1] for e in l)
    for e in l:
        t -= e[1]
        if t <= 0:
            return e
    return l[-1]


class Walls:
    def __init__(self, cat):
        f, self.cat, self.n = WORK / "ground_drops.pkl", cat, {}
        D = pickle.loads(f.read_bytes()) if f.exists() else {}
        self.runs = D.get("runs", [])
        body = [shapely.Polygon(np.r_[r["p"] - .04 * r["off"], (r["p"] + (r["thick"] + .04) * r["off"])[::-1]]).buffer(0) for r in self.runs]
        ways = [w["corridor"] for w in D.get("ways", [])] + list(D.get("gaps", []))
        self.body, self.ways = (shapely.STRtree([g for g in l if not g.is_empty]) if l else None for l in (body, ways))

    def clash(self, kind, p, heading, k, at_it=False):
        """Does the foot of this thing lie on a public stair or across a wall? at_it: it belongs at the wall, however large it is"""
        if self.body is None:
            return False
        c = self.cat[kind]
        (x0, _, z0), (x1, _, z1) = c["min"], c["max"]
        big = not at_it and max(x1 - x0, z1 - z0) * k > FAR
        e = 0 if big else -.12 * min(x1 - x0, z1 - z0)                                    # leaves may touch it, and what leans on it does
        s, t = np.sin(heading), np.cos(heading)
        C = np.array([(x0 - e, z0 - e), (x1 + e, z0 - e), (x1 + e, z1 + e), (x0 - e, z1 + e)]) * k
        g = shapely.Polygon(np.column_stack([p[0] + C[:, 0] * t + C[:, 1] * s, p[1] - C[:, 0] * s + C[:, 1] * t]))
        if self.ways is not None and len(self.ways.query(g, predicate="intersects")):
            self.n["on a stair"] = self.n.get("on a stair", 0) + 1
            return True
        if len(self.body.query(g, predicate="dwithin", distance=CLEAR)) if big else len(self.body.query(g, predicate="intersects")):
            self.n["across a wall"] = self.n.get("across a wall", 0) + 1
            return True
        return False

    def fill(self, P, near=None):
        cat = self.cat
        if not self.runs or "hanging_ivy" not in cat:
            return 0
        hard, soft, wild, caps = (table(l, cat) for l in (FOOT_HARD, FOOT_SOFT, FOOT_WILD, CAPS))
        caps = [e for e in caps if max(cat[e[0]]["size"][0], cat[e[0]]["size"][2]) < .8]
        face, climb = ([e for e in l if e[0] in cat] for l in (FACE, CLIMB))
        drop = lambda k, l: -cat[k]["box"][l][1]  # noqa: E731                            how far this look reaches down
        wide = lambda k, l: cat[k]["box"][l][2] - cat[k]["box"][l][0] - .3  # noqa: E731
        n = {}

        def count(what, ok):
            n[what] = n.get(what, 0) + bool(ok)
            return ok

        for q, r in enumerate(self.runs):
            p, off = np.asarray(r["p"], float), np.asarray(r["off"], float)
            m = p[len(p) // 2]
            if near and np.hypot(*(m - near[:2])) > near[2]:
                continue
            step = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            L = step[-1]
            H = np.asarray(r["top"], float) - np.asarray(r["foot"], float)
            if L < 1.2 or np.median(H) < .45:
                continue
            key = ("edge", round(float(p[0][0]), 1), round(float(p[0][1]), 1))
            u = np.gradient(p, axis=0) if len(p) > 2 else np.repeat(np.diff(p, axis=0), 2, 0)
            u /= np.maximum(1e-9, np.hypot(*u.T))[:, None]

            def at(s, r=r, p=p, off=off, step=step):
                """there: the face of the wall, into the wall, heights of its foot and its top"""
                q = np.array([np.interp(s, step, p[:, i]) for i in (0, 1)])
                o = np.array([np.interp(s, step, off[:, i]) for i in (0, 1)])
                o /= max(1e-9, np.hypot(*o))
                return q, o, float(np.interp(s, step, r["foot"])), float(np.interp(s, step, r["top"])), float(np.interp(s, step, r["back"]))

            def straight(s, w, step=step, p=p, r=r):
                """how far the wall leaves its chord over a piece w long, and how much its top climbs"""
                a, b = (np.array([np.interp(e, step, p[:, i]) for i in (0, 1)]) for e in (s - w / 2, s + w / 2))
                i = np.flatnonzero((step > s - w / 2) & (step < s + w / 2))
                d = (b - a) / max(1e-9, np.hypot(*(b - a)))
                t = np.interp([s - w / 2, s + w / 2, *step[i]], step, r["top"])
                return max((abs(float((p[j] - a) @ [d[1], -d[0]])) for j in i), default=0), float(np.ptp(t))

            S = np.arange(.35, L - .3, .5)
            A = [at(s) for s in S]
            F = items_ground.code(np.array([a[0] - a[1] * .35 for a in A]))
            T = items_ground.code(np.array([a[0] + a[1] * (r["thick"] + .35) for a in A]))
            F, T = (np.array(items_ground.NAMES)[c] for c in (F, T))
            curb = masks().curb(p[:, 0], p[:, 1])
            close = float(np.nanmin(np.abs(curb))) < 14                                    # one passes by here
            here = lambda s, S=S: min(len(S) - 1, max(0, int(round((s - .35) / .5))))  # noqa: E731
            h = float(np.median(H))
            rough = bool(r["wild"]) or np.mean([f in WILDS for f in F]) > .5 and np.mean([t in WILDS or t == "lawn" for t in T]) > .5
            char, taken = rnd("char", *key), []

            def ok(s, w, taken=taken, L=L):
                return s - w / 2 > .12 and s + w / 2 < L - .12 and all(abs(s - b) > (w + v) / 2 for b, v in taken)

            clear = lambda c, y: not (self.ways is not None and len(self.ways.query(shapely.Point(c), predicate="dwithin", distance=.35))) and not P.indoors(c, y)[0]  # noqa: E731

            # ---- a rail along all of it: where one could fall off a terrace that people use
            railed = "guard" in r and r["guard"] is not None
            if not railed and "terrace_rail" in cat and 1.0 < h and not rough and rnd("rail", *key) < .24 and np.mean([t in ("paved", "lawn", "bed") for t in T]) > .7:
                look, k = int(6 * rnd("rl", *key)), int(L // 2)
                for i in range(k):
                    s = (L - 2 * k) / 2 + 1 + 2 * i
                    a, o, _, top, _ = at(s)
                    bend, climbs = straight(s, 2.0)
                    c = a + o * (r["thick"] / 2 + .01)
                    if bend < .05 and climbs < .02 and T[here(s)] not in ("house", "road", "water") and clear(c, top):
                        railed |= bool(count("rails", P.put("terrace_rail", c, top - .004, np.arctan2(*-o), (*key, "r", i), "wall top", look, size=1.0)))
            # ---- what hangs over the edge
            sorts = [e for e in (WILD_SORTS if rough else SORTS) if e[0] in cat]
            if char < (.34 if close else .22) and np.mean([t in SOFT or t == "paved" for t in T]) > .6:
                kind, _, looks = choose(sorts, *key)
                thick, s, i = .45 + .5 * rnd("hd", *key), .2 + 1.2 * rnd("h0", *key), 0
                paved = np.mean([t in SOFT for t in T]) < .4
                while s < L - .4 and i < 60:
                    i += 1
                    k2 = (*key, "h", i)
                    fit = [l for l in looks if drop(kind, l) < h - .06]
                    if not fit:
                        break
                    look = fit[int(rnd("hl", *k2) * len(fit))]
                    w = wide(kind, look)
                    s += w * .42
                    if rnd("hq", *k2) < thick * (.45 if paved else 1) and s + w * .4 < L and s - w * .4 > 0:
                        a, o, foot, top, _ = at(s)
                        bend, climbs = straight(s, w * .8)
                        if bend < .07 and climbs < .03 and top - foot > drop(kind, look) + .05 and T[here(s)] not in ("house", "road", "water") and clear(a, foot) and clear(a + o * .4, top):
                            if count("hanging", P.put(kind, a - o * (float(np.mean(r["over"])) + .004), top - .012, np.arctan2(*-o) + (rnd("ht", *k2) - .5) * .04, k2, "wall top", look)):
                                taken.append((s, .5))
                    s += w * (.42 + .25 * rnd("hg", *k2))
            # ---- in the face
            old = rnd("old", *key)
            if h > .75 and rnd("weep", *key) < .2 and "weep_pipes" in cat:
                look, s = int(6 * rnd("wl", *key)), .9 + rnd("w0", *key)
                gap = (1.0, 1.4, 2.4, .8, 3.2, .9)[look] * 2.6
                while s < L - 1.0:
                    a, o, foot, top, _ = at(s)
                    if straight(s, 2.0)[0] < .02 and F[here(s)] not in ("house", "road", "water") and clear(a - o * .1, foot):
                        count("pipes", P.put("weep_pipes", a, foot + .16 + .08 * rnd("wh", *key), np.arctan2(*-o), (*key, "w", round(s, 1)), "wall face", look, size=1.0))
                    s += gap
            if old < .3 and "wall_fern" in cat and h > .5:
                for i in range(int(L / 2.2) + 1):
                    s, k2 = L * rnd("fs", *key, i), (*key, "f", i)
                    if rnd("fq", *k2) < .6 and ok(s, .3):
                        a, o, foot, top, _ = at(s)
                        z = .15 + (min(top - foot, 2.6) - .35) * rnd("fz", *k2) ** 1.4
                        if F[here(s)] not in ("house", "road", "water") and clear(a - o * .1, foot):
                            count("ferns", P.put("wall_fern", a, foot + z, np.arctan2(*-o), k2, "wall face"))
            # ---- at its foot, and what people hang up there
            s = 1.6 * rnd("s0", *key) + .3
            lived = np.mean([f in ("paved", "lawn", "bed") for f in F]) > .6 and not rough
            green = rnd("gr", *key)
            while s < L - .3:
                k2 = (*key, "s", round(s, 2))
                j, v = here(s), rnd("v", *k2)
                a, o, foot, top, _ = at(s)
                f, high = F[j], top - foot
                out, turn = -o, np.arctan2(*-o)
                dense, s0 = 1.0 if close else 2.1, s
                s += (1.1 + 2.6 * rnd("sg", *k2)) * dense
                if f in ("house", "road", "water", "asphalt") or not clear(a + out * .3, foot):
                    continue
                if lived and v < .22 and face and high > 1.6:
                    l = [e for e in face if e[2] < high - .02 and not P.seen(e[0], a)]
                    e = choose(l, *k2, "face") if l else None
                    if e:
                        w = cat[e[0]]["size"][0]
                        if ok(s0, w * .9) and straight(s0, w)[0] < .02:
                            a, o, foot, top, _ = at(s0)
                            lo, hi = cat[e[0]]["mount"]
                            y = foot + min(lo + (hi - lo) * rnd("fy", *k2), max(lo, top - foot - .35))
                            if clear(a - o * .3, foot) and P.free(a - o * .25, .2) and count("on the face", P.put(e[0], a, y, np.arctan2(*-o), k2, "wall face", size=1.0 if e[0] == "hung_ladder" else None)):
                                taken.append((s0, w)), P.block(a - o * .2, .3)
                    continue
                if v < .34 and climb and high > 1.9 and green < .45 and (f in SOFT or f in ("paved", "path")):
                    l = [e for e in climb if e[2] < high + .05 and not P.seen(e[0], a, 14)]
                    e = choose(l, *key, "climb") if l else None
                    if e and ok(s0, 1.7) and straight(s0, 1.6)[0] < .04:
                        a, o, foot, top, _ = at(s0)
                        if clear(a - o * .3, foot) and count("climbers", P.put(e[0], a, foot - .02, np.arctan2(*-o), k2, "wall face")):
                            taken.append((s0, 1.6))
                    continue
                if v < .36 and lived and caps and high < 2.1 and not railed and T[j] in ("paved", "lawn", "bed"):      # pots on its top
                    for i in range(1 + int(3 * rnd("cn", *k2))):
                        e = s0 + i * (.42 + .3 * rnd("cg", *k2, i))
                        if e > L - .3 or not ok(e, .3):
                            break
                        a, o, foot, top, _ = at(e)
                        c = a + o * r["thick"] / 2
                        if clear(c, top) and count("on top", P.put(choose([q for q in caps if not P.seen(q[0], c, 9)] or caps, *k2, i)[0], c, top - .003, 6.28 * rnd("ct", *k2, i), (*k2, i), "wall top")):
                            taken.append((e, .3))
                    continue
                l = wild if rough or f == "sidewalk" else soft if f in SOFT else hard
                e = choose(l, *k2, "foot")[0]
                c = cat[e]
                if f == "sidewalk" and max(c["size"][0], c["size"][2]) > .5 or f in items_ground.SOFT and e in items_ground.HARD:
                    continue
                d = max(.03, -c["min"][2]) + (.02 if c["back"] else .05 + .12 * rnd("fd", *k2)) if e not in ("crack_weeds", "daisy_tuft") else .05
                w = max(c["size"][0], c["size"][2])
                for more in (0, .14, .3):                                                  # here and there the ground climbs a little towards the wall
                    b = a - o * (d + more)
                    if ok(s0, min(w, 1.2)) and P.free(b, min(.4, w * .45)):
                        if count("at the foot", P.put(e, b, None, turn + (rnd("ft", *k2) - .5) * (.15 if c["back"] or w > .8 else 1.2), k2, "wall foot")):
                            P.block(b, w * .45), taken.append((s0, w * .8))
                            break
        log("walls", len(self.runs), n, "kept off", self.n)
        return sum(n.values())

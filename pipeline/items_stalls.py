"""What a grocer, a baker or a gift shop puts out along its front (blender/items/recipes_stalls.py), side by side from the door to the end of the window.

  gaps(P, m, u, n, L)          the stretches of a front of L metres round m, along u, that are free of doors and of what stands there already: [(middle, length)]
  front(P, r, m, u, n, L, d, key)   the rows of a grocer, a baker or a shop of gifts on Grant Avenue; True if this shop has had its share. `items_place.shop_front` calls both.

The pavement keeps 1.8 m between these things and what stands at the kerb; nothing stands before a door.
"""
import numpy as np

from items_rnd import rnd
from streets_base import ground as on_ground

CHINATOWN, MISSION = (560, 1300, 990, 2180), (-900, -3200, 120, -1150)               # x0, z0, x1, z1
# numbers of the names of shops, as in OUTSIDE of items_place.py
GROCER, BAKER, HERBS = {80, 81, 83, 84, 85, 87}, {27, 29, 32, 37}, {1}
ANY = {-1, 5, 6, 9, 10, 16, 17, 20}      # names that fit any shop (VAGUE)
GIFTS = {-1, 2, 5, 6, 7, 9, 10, 12, 16, 19, 20, 70, 74, 75, 76, 78}      # names under which a shop on Grant Avenue may sell what visitors take home
AGAIN = {"produce_tiers": 1, "produce_boxes": 1, "dried_goods": 1, "souvenir_tins": .5}      # how likely one shop puts out a second one of these
WALK, KERB = 1.8, .4          # metres that people keep, and what poles and meters take beside the kerb
# weights: in Chinatown, in the Mission, elsewhere
WARES = {"produce_tiers": (13, 9, 5), "produce_boxes": (6, 5, 3), "dried_goods": (1.6, 0, 0), "rice_sacks": (.9, .7, 0), "fruit_stand": (.8, 1.6, 2), "banana_box": (.8, 1.2, 1.2), "mesh_sacks": (.5, .9, .5), "melon_bin": (.8, 1.0, .8),
         "flower_buckets": (.5, 1.2, 1.6), "produce_crate": (.5, .8, 1.0), "basket_stack": (0, .3, .8), "lucky_bamboo": (.5, 0, 0), "seedling_table": (0, .3, .4)}

DRY = {"dried_goods": 6, "rice_sacks": 2.5, "produce_boxes": 1.2, "basket_stack": 1.5, "lucky_bamboo": 1.5, "herb_crate": 1}       # a herbalist of Chinatown

SOUVENIRS = {"souvenir_tins": 6, "trinket_bins": 4, "postcard_rack": 2.5, "paper_parasols": 1.8, "tee_wall": 1.2, "cap_spinner": 1.6, "magnet_board": 1.4, "scarf_ladder": 1.4, "toy_tiers": 1.4, "lucky_bamboo": .8, "luggage_stack": .5}


def often(p, m):
    """how likely a shop whose name says what it sells has something outside: in Chinatown and in the Mission much more so"""
    return p if p < .2 else 1 - (1 - p) * (.4 if within(m, CHINATOWN) else .65 if within(m, MISSION) else 1)


def within(p, b):
    return b[0] < p[0] < b[2] and b[1] < p[1] < b[3]


def stockton(p):
    """on Stockton Street between Sacramento Street and Broadway, where the markets are"""
    return abs(p[0] - (781 - .167 * (p[1] - 1301))) < 18 and 1440 < p[1] < 2110


def grant(p):
    """on Grant Avenue between Bush Street and Broadway, where the visitors go: gifts in one shop after the other"""
    return abs(p[0] - (918 - .1627 * (p[1] - 1317))) < 16 and 1317 < p[1] < 2110


def gaps(P, m, u, n, L, r=.20, out=.42, least=.6):
    S = np.arange(-L / 2 + .12, L / 2 - .08, .08)
    ok = [P.free(m + u * t + n * out, r) for t in S]
    res, a = [], None
    for i, v in enumerate(ok + [False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            lo, hi = max(-L / 2, S[a] - (.10 if a else .12)), min(L / 2, S[i - 1] + (.10 if i < len(S) else .12))
            if hi - lo >= least:
                res.append(((lo + hi) / 2, hi - lo))
            a = None
    return res


def slope(p, u, w):
    h = on_ground([p - u * w / 2, p + u * w / 2])
    return abs(float(h[1] - h[0])) / w


def row(P, m, u, n, d, c, G, key, wares, share=1.0, flat=("produce_boxes", "banana_box", "produce_crate", "flower_buckets"), place="grocery"):
    """fills a stretch of G metres round m + u c; flat: what may stand there instead where a post leaves less room; -> how many things"""
    room = d - WALK - KERB
    steep = slope(m + u * c + n * .5, u, max(1.0, G * .9))
    if steep > .17:
        return 0
    size = {k: (P.cat[k]["max"][0] - P.cat[k]["min"][0], P.cat[k]["max"][2] - P.cat[k]["min"][2]) for k in wares if k in P.cat}
    can = [(k, wares[k]) for k, (w, t) in size.items() if wares[k] and t < room + .06 and not (steep > .08 and w > 1.1)]
    left, got = G * share, []
    for i in range(12):
        fit = [(k, w * (AGAIN.get(k, .25) if k in got else 1)) for k, w in can if size[k][0] + .03 <= left]
        if not fit:
            break
        t = rnd("ware", *key, i) * sum(w for _, w in fit)
        for k, w in fit:
            t -= w
            if t <= 0:
                break
        got.append(k)
        left -= size[k][0] + .03
    if not got:
        return 0
    between = min(.22, (G - sum(size[k][0] for k in got)) / (len(got) + 1))
    at, num, stood = c - (sum(size[k][0] for k in got) + between * (len(got) - 1)) / 2, 0, []
    for i, k in enumerate(got):
        w, t = size[k]
        back = P.cat[k]["back"]
        p = m + u * (at + w / 2) + n * (-P.cat[k]["min"][2] + .02 if back else t / 2 + .05 + .05 * rnd("in", *key, i))
        at += w + between
        out = float((p - m) @ n) + P.cat[k]["max"][2]
        if d - out < WALK or not P.passage(m + u * (at - between - w / 2), u, n, w / 2, out):      # a post or a tree stands there: something flatter
            k = next((q for q in flat if q in size and size[q][0] <= w and size[q][1] < t - .1), None)
            if not k:
                continue
            c_ = at - between - w / 2
            w, t = size[k]
            p = m + u * c_ + n * (-P.cat[k]["min"][2] + .02 if P.cat[k]["back"] else t / 2 + .05)
            if not P.passage(m + u * c_, u, n, w / 2, float((p - m) @ n) + P.cat[k]["max"][2]):
                continue
        if all(P.free(p + u * e, .2) for e in np.linspace(-w / 2 + .1, w / 2 - .1, max(2, round(w / .4)))) and P.put(k, p, None, np.arctan2(*n) + (rnd("tw", *key, i) - .5) * .05, (*key, i), place):
            stood += [(p + u * e, min(.45, t / 2 + .05)) for e in np.linspace(-w / 2 + .3, w / 2 - .3, max(1, round(w / .5)))]
            num += 1
    for q in stood:                                                                         # only now, for they stand closer to each other than anything else may
        P.block(*q)
    return num


def front(P, r, m, u, n, L, d, key):
    if "produce_tiers" not in P.cat:
        return False
    zone = 0 if within(m, CHINATOWN) else 1 if within(m, MISSION) else 2
    if r["name"] in BAKER:
        if rnd("pink", *key) < (.8, .5, .22)[zone] and d - WALK - KERB > .5:
            at = (r["door"] - m) @ u if r["door"] is not None else -L / 2
            for s in ((1, -1) if rnd("ps", *key) < .5 else (-1, 1)):
                q = m + u * (at + s * 1.12) + n * .32
                if abs(at + s * 1.12) < L / 2 - .2 and P.free(q, .22) and P.passage(m + u * (at + s * 1.12), u, n, .2, .58) and slope(q, u, .6) < .12 and P.put("pink_boxes", q, None, np.arctan2(*n) + (rnd("pt", *key) - .5) * .3, (*key, "pink"), "cafe"):
                    P.block(q, .6)
                    break
        return False                                                                      # and its tables as well
    herbs = r["name"] in HERBS and zone == 0
    market = zone == 0 and r["name"] in ANY and (r["kind"] == 0 and rnd("turns", *key) < .12 or r["kind"] in (0, 1) and stockton(m) and rnd("turns", *key) < .85)
    gifts = r["name"] in GIFTS and grant(m) and r["kind"] in (0, 1, 6) and not market
    if r["name"] not in GROCER and not herbs and not market and not gifts or rnd("rows", *key) > (.97, .92, .72)[zone]:
        return False
    l = gaps(P, m, u, n, L)
    if r["door"] is None and len(l) == 1 and l[0][1] > L - .3 and L > 2.4:              # where its door is we don't know: one end stays open
        c, G = l[0]
        l = [(c + (.55 if rnd("end", *key) < .5 else -.55), G - 1.1)]
    if gifts:
        num = sum(row(P, m, u, n, d, c, G, (*key, i), SOUVENIRS, .9, ("souvenir_tins", "postcard_rack", "scarf_ladder"), "sidewalk_shop") for i, (c, G) in enumerate(l))
        P.n["rows of gifts"] = P.n.get("rows of gifts", 0) + num
        return num > 0
    num = sum(row(P, m, u, n, d, c, G, (*key, i), DRY if herbs else {k: v[zone] for k, v in WARES.items()}, (1, .95, .8)[zone]) for i, (c, G) in enumerate(l))
    P.n["rows of a grocer"] = P.n.get("rows of a grocer", 0) + num
    return num > 0

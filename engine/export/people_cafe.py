"""The woman at the café table on Columbus for the part `people`: a second person of the blender/player pipeline (person.py `cafe`: ICT's shapes for
her head, skin.py's skin, clothes sewn and hung by clothes.py, outfit.py, hair.py; export.py -> work/player/pub_cafe/cafe.bin), seated on the chair
where the crowd's look w02 sat (people.py seats w02 first, so the chair and the table are free of everybody else). Used by people.py.

She sits on the front of the seat, a little forward, forearms on the edge of the table, hands lying near each other. The seat is high for her legs:
thighs nearly level, heels up, the balls of the feet and the toes on the pavement; the foot on the table's side drawn back clear of the table's foot."""
import math

import numpy as np
from scipy.spatial import cKDTree

import people_her
import people_world as world

PUB_CAFE = people_her.PLAYER / "pub_cafe"
LOOK = "w02"                                   # the crowd's sitter whose place she takes
TITLE = "the café woman"
# degrees as EASE: about x forward, y to her right, z her left side down
UPPER = {"hips": [0, 0, 0], "spine1": [6, 0, 0], "spine2": [4, 1, 0], "chest": [3, 1, 0], "neck": [3, 4, 0], "head": [7, 9, -2],
         "clavL": [0, 0, 0], "clavR": [0, 0, 0]}
HAIR_P = [0.92, 0.22, 0.26, 0.34, 0, 0, 0, 0, 0, 0, 0, 0]       # family hair: melanin, redness, and as people_her.HAIR
TURNS = (6, 14, 0, 22, 30)                     # degrees on the chair away from the table, tried in this order
HANDS = {"L": -.075, "R": .065}                # wrists across her
FORWARD = .06                                  # her hip joints ahead of the middle of the seat
UNDER = .004                                   # room for the jeans between her and the seat
LEVEL = 80.0                                   # thighs at least this far up from hanging (degrees); a short leg then reaches with the toes
# shins (degrees back from upright, below 0 forward) tried for each leg: the one on the table's side drawn in, the other a little forward
SHINS = {"table": (10, 16, 22, 28, 4, -6), "free": (-6, 0, 6, -12, 12)}


def rot(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Table:
    """a café table in the pieces a body must stay out of, from its own mesh (round7's item): the foot on the ground (its height by the distance
    from the post), the post, the top, and what stands on the top (a cup: a round thing to hold; a card, braces under the top: boxes)"""
    def __init__(self, it):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        p, f = world.item_meshes(it["kind"], it["variant"])
        sc = it["scale"]
        p = p * sc
        self.it, self.sc = it, sc
        n = len(p)
        same = cKDTree(p).query_pairs(1e-5, output_type="ndarray")
        A = coo_matrix((np.ones(len(f) * 2 + len(same)), (np.r_[f[:, 0], f[:, 1], same[:, 0]], np.r_[f[:, 1], f[:, 2], same[:, 1]])), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        self.top = world.seat_height(it["kind"], it["variant"], hi=1.0) * sc            # above the table's own ground
        pieces = [p[lab == k] for k in np.unique(lab)]
        top = max((q for q in pieces if q[:, 1].max() > self.top - .01 and q[:, 1].min() > self.top - .08), key=lambda q: np.ptp(q[:, 0]) * np.ptp(q[:, 2]))
        self.half = np.abs(top[:, [0, 2]]).max(0)
        self.under = top[:, 1].min()
        base = np.vstack([q for q in pieces if q[:, 1].min() < .01 and np.ptp(q[:, 1]) < .15])
        r = np.hypot(base[:, 0], base[:, 2])
        self.foot_r = r.max()
        edges = np.linspace(0, self.foot_r + 1e-6, 12)
        k = np.clip(np.digitize(r, edges) - 1, 0, 10)
        self.foot_h = np.array([base[k >= j, 1].max() for j in range(11)])               # highest at or beyond each ring, so it only falls outwards
        self.foot_rings = edges[:-1]
        self.post_r = max(np.hypot(q[:, 0], q[:, 2]).max() for q in pieces if np.ptp(q[:, 1]) > .3 and np.ptp(q[:, 0]) < .1)
        self.cups, self.boxes = [], []
        rest = [q for q in pieces if q is not top and q[:, 1].min() > .02 and np.ptp(q[:, 1]) < .3]
        groups = []                                              # what stands on the top, the parts of one thing together
        for q in (q for q in rest if q[:, 1].min() > self.top - .003):
            lo, hi = q[:, [0, 2]].min(0), q[:, [0, 2]].max(0)
            for g in groups:
                if (lo < g[1] + .005).all() and (hi > g[0] - .005).all():
                    g[0], g[1], g[2] = np.minimum(g[0], lo), np.maximum(g[1], hi), np.vstack([g[2], q])
                    break
            else:
                groups.append([lo, hi, q])
        for lo, hi, q in groups:
            c = (lo + hi) / 2
            if q[:, 1].max() - self.top > .05 and abs(np.ptp(q[:, 0]) - np.ptp(q[:, 2])) < .01:
                self.cups.append(dict(c=c, r=float(np.hypot(q[:, 0] - c[0], q[:, 2] - c[1]).max()), y0=float(q[:, 1].min()), y1=float(q[:, 1].max())))
            else:
                self.boxes.append((q.min(0), q.max(0)))
        for q in (q for q in rest if q[:, 1].max() < self.under + .002):                    # braces under the top
            self.boxes.append((q.min(0), q.max(0)))

    def local(self, w):
        it = self.it
        return (w - [it["x"], it["y"], it["z"]]) @ rot(it["heading"])

    def world(self, q):
        it = self.it
        return q @ rot(it["heading"]).T + [it["x"], it["y"], it["z"]]

    def foot_at(self, r):
        return np.interp(r, self.foot_rings, self.foot_h)

    def into(self, w, room=.006):
        """how deep each world point is in the table, with `room` round it (0 outside)"""
        q = self.local(w)
        r = np.hypot(q[:, 0], q[:, 2])
        d = np.zeros(len(w))
        fh = self.foot_at(r) + room
        d = np.maximum(d, np.minimum(self.foot_r + room - r, fh - q[:, 1]) * (q[:, 1] < fh))
        d = np.maximum(d, (self.post_r + room - r) * (q[:, 1] < self.under))
        slab = (q[:, 1] > self.under - room) & (q[:, 1] < self.top + room)
        d = np.maximum(d, np.minimum.reduce([self.half[0] + room - np.abs(q[:, 0]), self.half[1] + room - np.abs(q[:, 2]), q[:, 1] - self.under + room,
                                             self.top + room - q[:, 1]]) * slab)
        for c in self.cups:
            rc = np.hypot(q[:, 0] - c["c"][0], q[:, 2] - c["c"][1])
            d = np.maximum(d, np.minimum.reduce([c["r"] + room - rc, q[:, 1] - c["y0"] + room, c["y1"] + room - q[:, 1]]))
        for lo, hi in self.boxes:
            d = np.maximum(d, np.minimum.reduce([q[:, 0] - lo[0] + room, hi[0] + room - q[:, 0], q[:, 1] - lo[1] + room, hi[1] + room - q[:, 1],
                                                 q[:, 2] - lo[2] + room, hi[2] + room - q[:, 2]]))
        return np.clip(d, 0, None)

    def surface(self, w):
        """the height a hand lies on at world points (x, z): the top, or a card on it; world heights"""
        q = self.local(w)
        y = np.full(len(w), self.top)
        for lo, hi in self.boxes:
            if lo[1] > self.top - .003:
                k = (q[:, 0] > lo[0] - .02) & (q[:, 0] < hi[0] + .02) & (q[:, 2] > lo[2] - .02) & (q[:, 2] < hi[2] + .02)
                y[k] = np.maximum(y[k], hi[1])
        return y + self.it["y"]

    def rim(self, n=400):
        """points round the edge of the top, world"""
        t = np.linspace(-1, 1, n // 4, endpoint=False)
        hx, hz = self.half
        q = np.vstack([np.c_[t * hx, np.full_like(t, hz)], np.c_[np.full_like(t, hx), -t * hz], np.c_[-t * hx, np.full_like(t, -hz)], np.c_[np.full_like(t, -hx), t * hz]])
        return self.world(np.c_[q[:, 0], np.full(len(q), self.top), q[:, 1]])


def find(things, q):
    """the chair the crowd's sitter was put on (round7's item) and the table beside it"""
    x, z = map(float, q["chair"].split(" at ")[1].split())
    kind = q["chair"].split(" v")[0]
    ci = min((i for i, it in enumerate(things.items) if it["kind"] == kind), key=lambda i: math.hypot(things.items[i]["x"] - x, things.items[i]["z"] - z))
    near = [(math.hypot(it["x"] - x, it["z"] - z), i) for i, it in enumerate(things.items) if "table" in it["kind"]]
    d, ti = min(near)
    return dict(things.items[ci], ref=ci), (dict(things.items[ti], ref=ti) if d < 1.3 else None)


class Seating:
    """her legs for the chair's height, and her place on it"""
    def __init__(self, her, chair, table, ground):
        self.her, self.chair, self.table = her, chair, table
        self.seat = world.seat_height(chair["kind"], chair["variant"]) * chair["scale"] + chair["y"]
        p, f = world.item_meshes(chair["kind"], chair["variant"])
        s = p[(p[:, 1] > self.seat - chair["y"] - .06) & (p[:, 1] < self.seat - chair["y"] + .01) & (np.abs(p[:, 0]) < .1)]
        self.edge = s[:, 2].max() * chair["scale"]             # the front edge of the seat, from the middle of the chair
        self.ground = ground
        h0 = chair["heading"]
        self.floor = float(np.nanmedian(ground.at([chair["x"] + math.sin(h0) * .45], [chair["z"] + math.cos(h0) * .45])))
        self.want = self.seat - self.floor
        her.ease_hips = [0, 0, 0]
        self.hip = (her.at[her.idx("thighL")] + her.at[her.idx("thighR")]) / 2
        self.side = 1.0                                         # the table towards her right (+x) or left (-1)
        if table is not None:
            d = rot(h0).T @ np.array([table["x"] - chair["x"], 0, table["z"] - chair["z"]])
            self.side = -1.0 if d[0] < 0 else 1.0
        # what the legs are measured on: the corners of the body and the clothes below the waist, not the arms
        self.sub = {k: np.flatnonzero((her.meshes[k]["p"][:, 1] < self.hip[1] + .12) & (np.abs(her.meshes[k]["p"][:, 0]) < .24)) for k in ("cloth", "skin")}

    def body(self, keys=("cloth", "skin")):
        P = self.her.skinned()
        return np.vstack([P[k][0] for k in keys])

    def lower(self):
        """the body below the waist, posed, her frame"""
        M = self.her.pose()
        out = []
        for k, s in self.sub.items():
            m = self.her.meshes[k]
            A = np.einsum("vk,vkij->vij", m["w"][s], M[m["b"][s]])
            out.append(np.einsum("vij,vj->vi", A[:, :, :3], m["p"][s]) + A[:, :, 3])
        return np.vstack(out)

    def measure(self, sit):
        """the lowest point of what rests on the seat (to its front edge, less the round of the edge), and of each foot; her frame"""
        self.her.sit = sit
        v = self.lower()
        h = self.hip
        reach = self.edge - FORWARD - .03
        rest = v[(np.abs(v[:, 0]) < .18) & (v[:, 2] > h[2] - .2) & (v[:, 2] < h[2] + reach) & (v[:, 1] < h[1])]
        low = v[v[:, 1] < h[1] - .3]
        return rest[:, 1].min(), low[low[:, 0] < 0][:, 1].min(), low[low[:, 0] > 0][:, 1].min(), v

    def thighs(self, spare=.0):
        """thighs level enough (LEVEL); for long legs higher, until upright shins and flat feet reach the floor"""
        b, sl, sr, _ = self.measure(dict(hip=LEVEL, knee=LEVEL, spread=7))
        if b - min(sl, sr) <= self.want + spare:
            return LEVEL
        lo, hi = LEVEL, 100.0
        for _ in range(12):
            mid = (lo + hi) / 2
            b, sl, sr, _ = self.measure(dict(hip=mid, knee=mid, spread=7))
            lo, hi = (mid, hi) if b - min(sl, sr) > self.want + spare else (lo, mid)
        return hi

    def place(self, turn, hip):
        """her place for a turn (degrees) on the chair away from the table: heading, and her frame's origin X, y, Z"""
        c = self.chair
        h0 = c["heading"]
        h = h0 - self.side * math.radians(turn)
        self.her.sit = dict(hip=hip, knee=hip, spread=7)
        b = self.measure(self.her.sit)[0]
        hx, hz = (rot(h) @ self.hip)[[0, 2]]
        return h, c["x"] + math.sin(h0) * FORWARD - hx, self.seat - b + UNDER, c["z"] + math.cos(h0) * FORWARD - hz

    def leg(self, s, sit, shin, place, T):
        """a leg's shin (degrees back from upright) with the foot pitched until its lowest point is on the floor, or on the table's round foot if it
        comes down over it (fully: no foot half on its rim): dict(pitch, deep = how far it is in the table, on) or None if it cannot reach"""
        h, X, y, Z = place
        R = rot(h)
        k = 1 if s == "L" else 2
        yaw = .06 if shin > 0 else .16

        def solve(floor):
            sit[s] = dict(knee=sit["hip"] + shin, yaw=yaw, pitch=0.0)
            if self.measure(sit)[k] + y < floor - .003:
                return None                                       # too long even flat: not this shin
            sit[s]["pitch"] = 55.0
            if self.measure(sit)[k] + y > floor:
                return None
            lo, hi = 0.0, 55.0
            for _ in range(11):
                mid = (lo + hi) / 2
                sit[s]["pitch"] = mid
                lo, hi = (mid, hi) if self.measure(sit)[k] + y > floor else (lo, mid)
            sit[s]["pitch"] = hi
            v = self.measure(sit)[3]
            w = v[(v[:, 0] < 0) if s == "L" else (v[:, 0] > 0)] @ R.T + [X, y, Z]
            low = w[w[:, 1] < w[:, 1].min() + .01]
            return hi, w, (np.hypot(*T.local(low)[:, [0, 2]].T) if T is not None else np.full(len(low), 9.0))
        r = solve(self.floor)
        if r is None:
            return None
        if (r[2] > T.foot_r + .01).all() if T is not None else True:
            return dict(pitch=r[0], deep=float(T.into(r[1]).max()) if T is not None else 0.0, on="pavement")
        r = solve(T.it["y"] + float(T.foot_at(r[2]).mean()))
        if r is None or (r[2] > T.foot_r - .012).any():
            return None
        return dict(pitch=r[0], deep=float(T.into(r[1], room=0).max()), on="the table's foot")


def hold(her, S, T, side, cup, R, at):
    """a hand round the cup: the palm against its side towards her, the fingers round it, the wrist a little lower; curled as far as the cup lets
    them. cup in the table's frame; R, at: her frame in the world. Returns the wrist's miss"""
    k = 1 if side == "L" else -1
    c = (T.world(np.array([[cup["c"][0], cup["y0"], cup["c"][1]]])) - at) @ R
    c = c[0]
    sh = her.at[her.idx("uarm" + side)]
    to = unit_h(c - sh)
    ahead = k * np.cross([0, 1, 0], to)
    palm = c - to * (cup["r"] + .014)
    wrist = palm - ahead * .045 - to * .01
    wrist[1] = c[1] + .04
    curl = dict(her.curl) if isinstance(her.curl, dict) else {"L": her.curl, "R": her.curl}
    curl[side] = 0.0
    her.curl = curl
    miss = her.rest(side, wrist, ahead + to * .25, drop=.05, palm_to=to)
    hand = [her.idx(n) for n in her.names if n.endswith(side) and n[:-1] in ("hand", "thumb1", "thumb2", "index1", "index2", "middle1", "middle2", "ring1", "ring2", "pinky1", "pinky2")]
    sk = her.meshes["skin"]
    mine = np.isin(sk["b"][:, 0], hand) & (sk["w"][:, 0] > .5)
    best = 0.0
    for cc in np.linspace(.1, 1.3, 13):
        curl[side] = float(cc)
        her.curl = curl
        v = her.skinned()["skin"][0][mine] @ R.T + at
        if T.into(v, room=0).max() > .002:
            break
        best = float(cc)
    curl[side] = best
    her.curl = curl
    return miss


def unit_h(v):
    v = np.array([v[0], 0.0, v[2]])
    return v / max(np.linalg.norm(v), 1e-9)


def arms(her, S, T, h, X, y, Z):
    """forearms on the edge of the table, palms down, fingers ahead and a little in, the wrists a hand's breadth inside the edge in front of them,
    on whatever lies there; the hand on the side of a cup round it instead. As low as the hands let them (the sleeves are laid onto the top
    afterwards, `settle`)"""
    R = rot(h)
    at = np.array([X, y, Z])
    rim = (T.rim() - at) @ R
    cups = [c for c in T.cups if True]
    holding = None
    if cups:
        c = min(cups, key=lambda c: np.linalg.norm(((T.world(np.array([[c["c"][0], c["y0"], c["c"][1]]])) - at) @ R)[0, [0, 2]]))
        cx = ((T.world(np.array([[c["c"][0], c["y0"], c["c"][1]]])) - at) @ R)[0, 0]
        holding = ("L" if cx < -.06 else "R", c)                # a cup before her: the right hand
    her.curl = {"L": -.45, "R": -.45}
    miss, lift = {}, 0.0
    if holding:
        # bending forward as far as she needs to reach it
        upper = {b: list(her.ease[b]) for b in ("spine1", "spine2", "chest")}
        for lean in (1.0, 1.5, 2.0, 2.5):
            for b, v in upper.items():
                her.ease[b] = [v[0] * lean, v[1], v[2]]
            miss[holding[0]] = hold(her, S, T, holding[0], holding[1], R, at)
            if miss[holding[0]] < .006:
                break
        if miss[holding[0]] > .006:
            for b, v in upper.items():
                her.ease[b] = v
            her.curl = {"L": -.45, "R": -.45}
            her.ease.pop("uarm" + holding[0], None), her.ease.pop("farm" + holding[0], None), her.ease.pop("hand" + holding[0], None)
            holding = None
    for lift in (.024, .03, .037, .045, .055):
        for sd, x in HANDS.items():
            if holding and sd == holding[0]:
                continue
            ahead = rim[(np.abs(rim[:, 0] - x) < .012) & (rim[:, 2] > 0)]
            edge = ahead[:, 2].min() if len(ahead) else rim[:, 2].min()
            k = 1 if sd == "L" else -1
            t = np.array([x, 0.0, float(np.clip(edge, .18, .5)) + .1])
            for c in T.cups:                                       # not on a cup it does not hold: beside it
                cc = ((T.world(np.array([[c["c"][0], c["y0"], c["c"][1]]])) - at) @ R)[0]
                if holding and c is holding[1]:
                    continue
                if np.hypot(t[0] - cc[0], t[2] - cc[2]) < c["r"] + .07:
                    t[0] = cc[0] + np.sign(t[0] - cc[0] or k) * np.sqrt(max((c["r"] + .07) ** 2 - (t[2] - cc[2]) ** 2, 0))
            t[1] = T.surface((t @ R.T + at)[None])[0] - y + lift
            miss[sd] = her.rest(sd, t, [.45 * k, 0, 1], drop=0.0)
        w = S.body(("skin",)) @ R.T + at
        if T.into(w, room=0).max() < .002:                    # a foot resting on the table's foot, fingers round the cup: touching, nothing in
            break
    return [miss.get(s_, 0.0) for s_ in "LR"], lift, (holding[0] if holding else None)


def seated(ground, things, q, others=()):
    """her figure on the chair: Her (posed), matrix rows (world minus ORIGIN), place, world points, what was found, chair, table"""
    her = people_her.Her("cafe", PUB_CAFE, "café woman")
    her.hair_p = HAIR_P
    her.ease = dict(UPPER)
    chair, table = find(things, q)
    S = Seating(her, chair, table, ground)
    T = Table(table) if table is not None else None
    hip = S.thighs()
    trees = [cKDTree(o[:, [0, 2]]) for o in others]
    near_side = "L" if S.side < 0 else "R"
    tries = []
    for turn in TURNS:
        her.ease = dict(UPPER)
        her.curl = 0.0
        h, X, y, Z = S.place(turn, hip)
        R = rot(h)
        sit = dict(hip=hip, knee=hip, spread=7)
        legs = {}
        for s in (near_side, "R" if near_side == "L" else "L"):
            for shin in SHINS["table" if s == near_side else "free"]:
                r = S.leg(s, sit, shin, (h, X, y, Z), T)
                if r is not None and r["deep"] < .002:
                    legs[s] = dict(shin_back=shin, toes_down=round(r["pitch"], 1), on=r["on"])
                    break
            else:
                legs[s] = None
            if legs[s] is None:
                break
        if any(legs.get(s) is None for s in "LR"):
            tries.append(dict(turn=turn, deep=1.0, near=9.0, why=f"no place for the feet {legs}"))
            continue
        her.sit = sit
        miss, lift, holds = arms(her, S, T, h, X, y, Z) if T is not None else ([], 0, None)
        w = S.body() @ R.T + [X, y, Z]
        deep = float(T.into(S.body(("skin",)) @ R.T + [X, y, Z], room=0).max()) if T is not None else 0.0
        near = min((float(t.query(w[::7, [0, 2]])[0].min()) for t in trees), default=9.0)
        tries.append(dict(deep=deep, near=near, turn=turn, place=(h, X, y, Z), ease=dict(her.ease), sit={k: (dict(v) if isinstance(v, dict) else v) for k, v in sit.items()},
                          miss=miss, lift=lift, legs=legs, curl=dict(her.curl), holds=holds))
        if deep < .002 and near > .15:
            break
    ok = [t for t in tries if "place" in t]
    if not ok:
        raise RuntimeError(f"the café woman finds no way to sit: {tries}")
    best = min(ok, key=lambda t: (t["deep"] >= .002, t["near"] <= .15, t["deep"]))
    her.ease, her.sit, her.curl = best["ease"], best["sit"], best["curl"]
    h, X, y, Z = best["place"]
    R = rot(h)
    w = S.body() @ R.T + [X, y, Z]
    b, sl, sr, _ = S.measure(her.sit)
    found = dict(chair=f"{chair['kind']} v{chair['variant']} at {chair['x']:.2f} {chair['z']:.2f}", seat=round(S.seat, 3), floor=round(S.floor, 3),
                 hip=round(hip, 1), legs=best["legs"], turned=best["turn"],
                 wrists_above_top=best["lift"], holds_the_cup=best["holds"], curl=best["curl"], wrists_miss_mm=[round(m_ * 1e3, 1) for m_ in best["miss"]], in_table_mm=round(best["deep"] * 1e3, 1),
                 nearest_person_m=round(best["near"], 2), soles_over_floor_mm=[round(float((s_ + y - S.floor) * 1e3), 1) for s_ in (sl, sr)],
                 tried=[(t["turn"], round(t["deep"] * 1e3, 1), round(t["near"], 2)) + ((t["why"],) if "why" in t else ()) for t in tries])
    # her clothes: as sit.py let them settle in this very pose if it has run for it, else skinned (and the pose written for it)
    key = write_pose(her, chair, T, (h, X, y, Z))
    sat = sat_cloth(her, key)
    if sat is not None:
        her.override = {"cloth": sat[0]}
    found.update(pose=key, clothes=sat[1] if sat is not None else f"skinned: run blender/player/sit.py cafe for pose {key}")
    m = [R[0, 0], 0, R[0, 2], X - world.ORIGIN[0], 0, 1, 0, y - world.ORIGIN[1], R[2, 0], 0, R[2, 2], Z - world.ORIGIN[2]]
    return her, [round(float(a), 6) for a in m], (h, X, y, Z), w, found, chair, table


def settle(V, cloth, T, place):
    """cloth that went into the table's top (her sleeves, as her forearms lie on it) laid onto it, 1.5 mm over the top: V her frame, cloth a mask"""
    h, X, y, Z = place
    R = rot(h)
    q = T.local(V @ R.T + [X, y, Z])
    k = cloth & (np.abs(q[:, 0]) < T.half[0]) & (np.abs(q[:, 2]) < T.half[1]) & (q[:, 1] > T.under - .03) & (q[:, 1] < T.top + .0015)
    q[k, 1] = T.top + .0015
    V = V.copy()
    V[k] = (T.world(q[k]) - [X, y, Z]) @ R
    return V, int(k.sum())


def seat_down(V, cloth, chair, place):
    """cloth that went into the seat (sit.py leaves the seat out: under her the jeans have no room to lie between a body that doesn't give and a
    seat that doesn't either, and pulled tight they tear the rest) laid onto it, 1.5 mm over the top: V her frame, cloth a mask"""
    h, X, y, Z = place
    R, Rc, sc = rot(h), rot(chair["heading"]), chair["scale"]
    p, _ = world.item_meshes(chair["kind"], chair["variant"])
    lo, hi = p.min(0) * sc, p.max(0) * sc
    seat = world.seat_height(chair["kind"], chair["variant"]) * sc
    c0 = np.array([chair["x"], chair["y"], chair["z"]])
    q = (V @ R.T + [X, y, Z] - c0) @ Rc
    k = cloth & (q[:, 0] > lo[0]) & (q[:, 0] < hi[0]) & (q[:, 2] > -.15 * sc) & (q[:, 2] < hi[2]) & (q[:, 1] > seat - .05) & (q[:, 1] < seat + .0015)
    q[k, 1] = seat + .0015
    V = V.copy()
    V[k] = (q[k] @ Rc.T + c0 - [X, y, Z]) @ R
    return V, int(k.sum())


POSE = people_her.PLAYER / "cafe_sit_pose.npz"        # the pose for blender/player/sit.py
SAT = people_her.PLAYER / "cafe_sit.npz"               # her clothes as sit.py let them settle in it
FRAMES = 16
SOLE = .022                                            # blender/player/shoes.py: how high the foot stands in her frame there


def box_points(lo, hi, step=.006):
    """points on the faces of a box (its own frame) with their outward normals"""
    P, N = [], []
    for ax in range(3):
        a, b = [j for j in range(3) if j != ax]
        ua = np.linspace(lo[a], hi[a], max(2, int(np.ceil((hi[a] - lo[a]) / step)) + 1))
        ub = np.linspace(lo[b], hi[b], max(2, int(np.ceil((hi[b] - lo[b]) / step)) + 1))
        A_, B_ = np.meshgrid(ua, ub)
        for side, v in ((-1, lo[ax]), (1, hi[ax])):
            q = np.zeros((A_.size, 3)); q[:, a], q[:, b], q[:, ax] = A_.ravel(), B_.ravel(), v
            nn = np.zeros_like(q); nn[:, ax] = side
            P.append(q); N.append(nn)
    return np.vstack(P), np.vstack(N)


def cylinder_points(c, r, y0, y1, step=.006):
    a = np.linspace(0, 2 * np.pi, max(12, int(2 * np.pi * r / step)), endpoint=False)
    ys = np.linspace(y0, y1, max(2, int((y1 - y0) / step) + 1))
    A_, Y = np.meshgrid(a, ys)
    side = np.c_[c[0] + r * np.cos(A_.ravel()), Y.ravel(), c[1] + r * np.sin(A_.ravel())]
    sn = np.c_[np.cos(A_.ravel()), np.zeros(A_.size), np.sin(A_.ravel())]
    rr = np.linspace(0, r, max(2, int(r / step) + 1))
    R_, A2 = np.meshgrid(rr, a)
    lid = np.c_[c[0] + (R_ * np.cos(A2)).ravel(), np.full(R_.size, y1), c[1] + (R_ * np.sin(A2)).ravel()]
    return np.vstack([side, lid]), np.vstack([sn, np.tile([0, 1.0, 0], (len(lid), 1))])


def touches(chair, T, R, at):
    """what her clothes may lie on, in her frame: the seat, the chair's back and arms, the table's top and what stands on it; and which of these each
    point is (0 the seat, 1 the rest of the chair, 2 the table and what is on it)"""
    sc = chair["scale"]
    p, f = world.item_meshes(chair["kind"], chair["variant"])
    p = p * sc
    seat = world.seat_height(chair["kind"], chair["variant"]) * sc
    lo, hi = p.min(0), p.max(0)
    boxes = [(np.array([lo[0], seat - .03, -.15 * sc]), np.array([hi[0] - 0, seat, hi[2]]))]
    above = p[p[:, 1] > seat + .08]
    for sel in (above[:, 2] < -.12 * sc, (above[:, 2] >= -.12 * sc) & (above[:, 0] < 0), (above[:, 2] >= -.12 * sc) & (above[:, 0] > 0)):
        q = above[sel]
        if len(q) > 3:
            boxes.append((q.min(0) - .004, q.max(0) + .004))
    P, N, K = [], [], []
    Rc = rot(chair["heading"])
    for b, (lo_, hi_) in enumerate(boxes):
        q, n = box_points(lo_, hi_)
        P.append(q @ Rc.T + [chair["x"], chair["y"], chair["z"]]); N.append(n @ Rc.T); K.append(np.full(len(q), 0 if b == 0 else 1, np.int8))
    if T is not None:
        Rt = rot(T.it["heading"])
        parts = [box_points(np.array([-T.half[0], T.under, -T.half[1]]), np.array([T.half[0], T.top, T.half[1]]))]
        parts += [cylinder_points(c["c"], c["r"], c["y0"], c["y1"]) for c in T.cups]
        parts += [box_points(lo_, hi_) for lo_, hi_ in T.boxes if lo_[1] > T.top - .003]
        for q, n in parts:
            P.append(T.world(q)); N.append(n @ Rt.T); K.append(np.full(len(q), 2, np.int8))
    P, N = np.vstack(P), np.vstack(N)
    return (P - at) @ R, N @ R, np.concatenate(K)


def pose_key(names, M):
    """which pose: the bones' last places but the fingers' (sit.py leaves the hands out)"""
    import hashlib
    keep = [i for i, n in enumerate(names) if not n.startswith(("thumb", "index", "middle", "ring", "pinky"))]
    return hashlib.sha1(np.round(np.asarray(M)[keep], 4).tobytes()).hexdigest()[:12]


def write_pose(her, chair, T, place):
    """the pose in steps from standing (the rest of girl.bin's figure) to seated, for sit.py; and a key that says which pose it was"""
    h, X, y, Z = place
    R = rot(h)
    final = (dict(her.ease), dict(her.sit), her.curl)
    M = [np.concatenate([np.tile(np.eye(3), (len(her.names), 1, 1)), np.zeros((len(her.names), 3, 1))], 2)]
    scale = lambda v, t: [a * t for a in v] if isinstance(v, (list, tuple)) else v * t
    for k in range(1, FRAMES + 1):
        t = k / FRAMES
        her.ease = {b: scale(v, t) for b, v in final[0].items()}
        her.sit = {a: ({c: scale(d, t) for c, d in v.items()} if isinstance(v, dict) else scale(v, t)) for a, v in final[1].items()}
        her.curl = {a: c * t for a, c in final[2].items()} if isinstance(final[2], dict) else final[2] * t
        M.append(her.pose())
    her.ease, her.sit, her.curl = final
    M = np.array(M)
    key = pose_key(her.names, M[-1])
    tp, tn, tk = touches(chair, T, R, np.array([X, y, Z]))
    np.savez(POSE, names=np.array(her.names), M=M, touch_p=tp, touch_n=tn, touch_k=tk, key=key)
    return key


def closest_on(tri, p):
    """closest points on triangles (n,3,3) to points (n,3): barycentric (n,3)"""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    v, w = np.clip(v, 0, 1), np.clip(w, 0, 1)
    over = v + w > 1
    v[over], w[over] = v[over] / (v[over] + w[over]), w[over] / (v[over] + w[over])
    return np.c_[1 - v - w, v, w]


GARMENT_OF = {0: "jacket", 1: "jeans", 2: "tee"}             # outfit.py's kinds of cloth; 4 (metal: rivets, buttons) goes with the nearer


def sat_cloth(her, key):
    """her clothes as sit.py let them settle in this pose, carried over to the corners of girl.bin's cloth (her frame, posed): each corner keeps
    where it lay on the nearest triangle of its garment as they hung standing, and how far off it, and goes there on the garment as it settled.
    None if sit.py has not run for this pose; the shoes stay skinned (None there)"""
    if not SAT.exists():
        return None
    D = np.load(SAT)
    if str(D["key"]) != key:
        return None
    k = her.head["height"] / (1.6413 + SOLE)
    o = np.array([0, SOLE, 0])
    Ab = np.array([[-1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    to_b = lambda e: (e / k - o) @ Ab
    to_e = lambda b: (b @ Ab.T + o) * k
    m = her.meshes["cloth"]
    rest = to_b(m["p"])
    kind = np.round(m["k"][:, 0] * 8).astype(int)
    out = np.full(rest.shape, np.nan)
    best = np.full(len(rest), np.inf)
    for g in ("jacket", "jeans", "tee"):
        r, x, f = D[f"{g}_rest"], D[f"{g}_x"], D[f"{g}_f"]
        tr, tx = r[f], x[f]
        want = np.flatnonzero(np.isin(kind, [q for q, n in GARMENT_OF.items() if n == g] + ([4] if g != "tee" else [])))
        if not len(want):
            continue
        _, near = cKDTree(tr.mean(1)).query(rest[want], 12)
        cand = []
        for j in range(near.shape[1]):
            t = tr[near[:, j]]
            bc = closest_on(t, rest[want])
            q = (bc[:, :, None] * t).sum(1)
            cand.append((np.linalg.norm(rest[want] - q, axis=1), bc, near[:, j], q))
        dist = np.stack([c[0] for c in cand], 1)
        pick = dist.argmin(1)
        rows = np.arange(len(want))
        d = dist[rows, pick]
        bc = np.stack([c[1] for c in cand], 1)[rows, pick]
        ti = np.stack([c[2] for c in cand], 1)[rows, pick]
        q = np.stack([c[3] for c in cand], 1)[rows, pick]
        fn = lambda T_: (lambda n_: n_ / np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-12))(np.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0]))
        off = ((rest[want] - q) * fn(tr[ti])).sum(1)
        posed = (bc[:, :, None] * tx[ti]).sum(1) + fn(tx[ti]) * off[:, None]
        better = (d < best[want]) & (d < .03)
        best[want[better]] = d[better]
        out[want[better]] = posed[better]
    ok = ~np.isnan(out[:, 0])
    out[ok] = to_e(out[ok])
    # a corner further than that off its sim garment (a collar band, pockets, the turn-up of a hem) goes as the carried corners around it went from
    # where skinning puts them, or it would tear away from them; only the shoes and the socks (jersey too, but below the knee) stay skinned
    held = getattr(her, "override", None); her.override = {}
    sk = her.skinned()["cloth"][0]
    her.override = held if held is not None else {}
    fill = ~ok & (kind != 3) & ((kind != 2) | (rest[:, 2] > .35))
    if fill.any() and ok.sum() > 8:
        d_, j_ = cKDTree(rest[ok]).query(rest[fill], 8)
        wgt = 1 / np.maximum(d_, 1e-3) ** 2
        wgt /= wgt.sum(1, keepdims=True)
        move = (out[ok] - sk[ok])[j_]
        out[fill] = sk[fill] + (wgt[..., None] * move).sum(1)
    return out, dict(carried=int(ok.sum()), by_neighbours=int(fill.sum()), of=len(out), worst_mm=round(float(best[ok].max() * 1e3), 1) if ok.any() else None)


def stage_cafe(S_, out, write_person):
    """stages her (cafe.json, cafe.bin) in place of the crowd's w02 of the scene S_ (people.Scene); returns what was found"""
    k = next(i for i, p in enumerate(S_.people) if p["look"] == LOOK and p["role"] == "sitting")
    q = S_.people[k]
    others = [c for i, c in enumerate(S_.cloud) if i != k and np.hypot(*(c[:, [0, 2]].mean(0) - [q["x"], q["z"]])) < 6]
    her, m, (h, X, y, Z), w, found, chair, table = seated(S_.ground, S_.things, q, others)
    V, N, U, F, T, mats = people_her.mesh(her, out)
    laid = 0
    on = np.zeros(len(V), bool)
    names = T.astype(str)
    on[F[np.char.endswith(names, " cloth") | np.char.endswith(names, " leather")].ravel()] = True
    V, sat = seat_down(V, on, chair, (h, X, y, Z))
    if table is not None:
        V, laid = settle(V, on, Table(table), (h, X, y, Z))
    w = V @ rot(h).T + [X, y, Z]
    # what she may touch: her chair and her table (checked in `seated` by their real shapes), and the same two in the engine's items part
    skip = [(chair["kind"], chair["ref"])] + ([(table["kind"], table["ref"])] if table else [])
    for o, _, _, what in S_.things.shapes:
        if isinstance(what, str) and what.startswith("items: ") and any(t in what for t in ("chair", "table")):
            e = o.get_extents()
            if math.hypot((e.x0 + e.x1) / 2 - chair["x"], (e.y0 + e.y1) / 2 - chair["z"]) < 1.3:
                skip.append(what)
    hit = S_.things.hits(w[::4], skip=skip)
    if S_.built is not None:
        hit += ["houses as drawn"] * (S_.built.hits(w[::2], w[:, 1].min()) > 0)
    info = write_person(out, "cafe", TITLE, her, V, N, U, F, T, mats, m, replaces=[f"sitting: {LOOK}"])
    found.update(x=round(X, 3), y=round(y, 3), z=round(Z, 3), heading=round(h, 4), triangles=len(F), sleeve_corners_laid_on_the_table=laid, cloth_corners_laid_on_the_seat=sat, hit=hit, hair=info)
    print(f"café woman: {found}", flush=True)
    return found

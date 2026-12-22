"""The people of the block for the engine (engine/CONTRACT.md, part `people`), standing still at five in the afternoon:
each person a mesh of their own, posed on the CPU from the crowd's clips and placed on round7's ground.

  venv/bin/python engine/export/people.py [--seed N] [--only 3,7]      -> ~/scratch-ref/sf-drive/work/player/engine/stage/
  node engine/export/people.mjs                                         -> ~/scratch-ref/sf-drive/engine/parts/people/

Reads the crowd's looks as they were baked (~/scratch-ref/sf-drive/work/people/baked/<look>/baked.npz: corners in the resting pose, 24 bone weights,
the pictures as floats), the clips (moves.bin of the newest export) and round7 (people_world.py). Who stands where is written to scene.json beside
the meshes, with every check that was made."""
import argparse, json, math, os, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import people_world as world  # noqa: E402

CROWD = Path.home() / "scratch-ref/sf-drive/work/people"
EXPORT = CROWD / "build_6"                                    # the newest export of the crowd: people.json (looks, palettes, clips) and moves.bin
STAGE = Path.home() / "scratch-ref/sf-drive/work/player/engine/stage"
ORIGIN = np.array([830.0, 0.0, 2135.0])
BLOCK = (700.0, 960.0, 2010.0, 2260.0)
BONES = ["hips", "spine", "chest", "neck", "head", "clavL", "uarmL", "farmL", "handL", "clavR", "uarmR", "farmR", "handR",
         "thighL", "shinL", "footL", "toeL", "thighR", "shinR", "footR", "toeR", "bag", "tail", "spare"]
B = {n: i for i, n in enumerate(BONES)}
PARTS = ["skin", "hair", "top", "jacket", "legs", "shoes", "bag", "eyes", "metal"]
TINTED = {0: "skin", 1: "hair", 2: "top", 3: "jacket", 4: "legs", 5: "shoes"}
# materials of a person, by part
MATS = {0: "skin", 1: "hair", 2: "cloth", 3: "cloth", 4: "cloth", 5: "shoes", 6: "cloth", 7: "eyes", 8: "metal"}

HER = dict(x=863.523, z=2195.508, heading=-1.83)              # the player on the pavement beside her coupe, by its passenger door, her left hand near it,
                                                               # looking west over the crossing at Columbus (people_her.BY_THE_CAR)
from people_coupe import AT as COUPE                           # the coupe at the kerb of Broadway's north side, behind her (people_coupe.py)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def four(m):
    return np.vstack([m, [0, 0, 0, 1]])


# ---------------------------------------------------------------- looks and clips

class Crowd:
    def __init__(self):
        self.json = json.load(open(EXPORT / "people.json"))
        mv = json.load(open(EXPORT / "moves.json"))
        self.clips = mv["clips"]
        self.moves = np.fromfile(EXPORT / mv["file"], "<f2").astype(np.float64).reshape(mv["bodies"], mv["moments"], 24, 3, 4)
        self.looks = {l["name"]: l for l in self.json["looks"]}
        self._joints = {}

    def matrices(self, body, clip, moment):
        c = self.clips[clip]
        return self.moves[body, c["first"] + moment % c["moments"]].copy()

    def joints(self, body):
        """where the joints of the legs are in the resting pose: the point that a bone and its parent move alike, over every moment"""
        if body not in self._joints:
            M = self.moves[body]
            J = {}
            for c, p in ((13, 0), (17, 0), (14, 13), (18, 17), (15, 14), (19, 18), (16, 15), (20, 19), (1, 0)):
                A = (M[:, c, :, :3] - M[:, p, :, :3]).reshape(-1, 3)
                y = (M[:, p, :, 3] - M[:, c, :, 3]).reshape(-1)
                J[c] = np.linalg.lstsq(A, y, rcond=None)[0]
            self._joints[body] = J
        return self._joints[body]


def once(f, p):
    """hair and lashes are baked as two shells back to back; one of them is enough here"""
    k = np.isin(p[f[:, 0]], (1, 7))
    first = np.zeros(len(f), bool)
    first[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]] = True
    return f[first | ~k]


class Look:
    def __init__(self, name):
        z = np.load(CROWD / f"baked/{name}/baked.npz")
        self.name = name
        self.v, self.f, self.u, self.n, self.p = z["v0"].astype(float), z["f0"], z["u0"].astype(float), z["n0"].astype(float), z["p0"]
        W = z["w0"].astype(float)
        self.W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        self.f = once(self.f, self.p)
        self.n /= np.maximum(np.linalg.norm(self.n, axis=1, keepdims=True), 1e-9)
        self.pics = {k: z[f"{k}0"] for k in ("colour", "tint", "bump")}
        self.sole = (self.p == 5) | (self.W[:, [B["footL"], B["toeL"], B["footR"], B["toeR"]]].sum(1) > .5)
        self.seat = (self.W[:, [B["hips"], B["thighL"], B["thighR"], B["spare"]]].sum(1) > .5) & (self.p != 6)

    def skin(self, M):
        A = np.einsum("vb,bij->vij", self.W, M[:, :, :3])
        t = self.W @ M[:, :, 3]
        v = np.einsum("vij,vj->vi", A, self.v) + t
        n = np.einsum("vij,vj->vi", A, self.n)
        return v, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def sitting(crowd, body, M, hip, knee, spread, lean):
    """a standing pose with the legs of somebody on a chair: thighs forward by `hip` degrees, the shins back by `knee`, knees apart by `spread`, the trunk
    leant forward by `lean`; the cloth between the legs goes with the thighs"""
    J = crowd.joints(body)
    out = M.copy()
    H = four(M[0])
    for th, sh, ft, to in ((13, 14, 15, 16), (17, 18, 19, 20)):
        s = 1 if J[th][0] > 0 else -1
        G = {th: ry(math.radians(s * spread)) @ rx(math.radians(-hip)), sh: ry(math.radians(s * spread * .4)) @ rx(math.radians(-hip + knee))}
        G[ft] = ry(math.radians(s * spread * .3)) @ rx(math.radians(max(0, knee - hip) * .6))
        G[to] = G[ft]
        P = {th: J[th]}
        P[sh] = P[th] + G[th] @ (J[sh] - J[th])
        P[ft] = P[sh] + G[sh] @ (J[ft] - J[sh])
        P[to] = P[ft] + G[ft] @ (J[to] - J[ft])
        for b in (th, sh, ft, to):
            T = np.eye(4)
            T[:3, :3] = G[b]
            T[:3, 3] = P[b] - G[b] @ J[b]
            out[b] = (H @ T)[:3]
    out[B["spare"]] = (out[13] + out[17]) / 2
    if lean:
        L = np.eye(4)
        L[:3, :3] = rx(math.radians(lean))
        c = J[1]
        L[:3, 3] = c - L[:3, :3] @ c
        K = H @ L @ np.linalg.inv(H)
        for b in list(range(1, 13)) + [21, 22]:
            out[b] = (K @ four(M[b]))[:3]
    return out


# ---------------------------------------------------------------- the scene

class Scene:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.ground = world.Ground()
        self.things = world.Things(self.ground)
        self.built = world.Built(("houses",))                 # the houses as the engine draws them
        self.walks = world.walks()
        self.windows = world.shop_windows(self.things)
        self.surface = np.array(Image.open(world.ROUND / "data/surface.png"))
        self.crowd = Crowd()
        self.people = []                                    # placed: dict with look, pose, place, points
        self.used = set()
        self.cloud = []                                     # points of everybody placed, for keeping them apart
        self.things.box(COUPE["x"], COUPE["z"], COUPE["heading"], 2.45, 1.02, -1e3, 1e3, "the coupe")
        self.things.disc(HER["x"], HER["z"], .45, -1e3, 1e3, "her")

    def pavement(self, x, z):
        c = self.surface[int(math.floor(10 * 256 - z)), int(math.floor(x + 14 * 256))]
        return c in (2, 3, 7)

    def in_block(self, x, z):
        return BLOCK[0] <= x <= BLOCK[1] and BLOCK[2] <= z <= BLOCK[3]

    # looks
    def pick_look(self, want):
        """a look nobody has yet, for which want(look) gives a clip or a pose (or None)"""
        names = [n for n in self.crowd.looks if n not in self.used]
        self.rng.shuffle(names)
        for n in names:
            r = want(self.crowd.looks[n])
            if r is not None:
                return n, r
        return None, None

    def dress(self, name):
        L = self.crowd.looks[name]
        pal = {k: [float(c) for c in L["tint"][k][self.rng.integers(len(L["tint"][k]))]] for k in TINTED.values() if k in L["tint"]}
        tall = float(self.rng.uniform(*L["tall"]))
        return pal, tall

    # placing
    def table_hit(self, w, tops):
        """does anything of a person pass through the top of a table: (outline, height) pairs"""
        for o, y in tops:
            k = (w[:, 1] > y - .045) & (w[:, 1] < y + .005)
            if k.any() and o.contains_points(w[k][:, [0, 2]]).any():
                return True
        return False

    def place(self, role, name, M, x, z, heading, tall, pal, clip, moment, seat=None, skip=(), pair=None, tries=1, jitter=0.0, top=None, wall=False):
        look = self.cache(name)
        v, n = look.skin(M)
        k = tall / 1.72
        v = v * k
        best = None
        for t in range(tries):
            dx, dz, dh = (0, 0, 0) if t == 0 else (self.rng.normal(0, jitter), self.rng.normal(0, jitter), self.rng.normal(0, .25))
            X, Z, h = x + dx, z + dz, heading + dh
            c, s = math.cos(h), math.sin(h)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            w = v @ R.T + [X, 0, Z]
            if seat is None:
                if not self.pavement(X, Z):
                    continue
                sole = w[look.sole]
                low = sole[sole[:, 1] < sole[:, 1].min() + .025]
                g = self.ground.at(low[:, 0], low[:, 2])
                if np.isnan(g).any():
                    continue
                y = float(np.max(g - low[:, 1]))
            else:
                y = seat
            w[:, 1] += y
            pts = w[::3]
            hit = self.things.hits(pts[pts[:, 1] < y + 2.2], skip=skip)
            if hit:
                best = best or ("in " + ", ".join(sorted({h if isinstance(h, str) else h[0] for h in hit})))
                continue
            if not wall and self.built.hits(pts, w[:, 1].min()):
                best = best or "in a house as drawn"
                continue
            if top is not None and self.table_hit(w, top):
                best = best or "arms in the table"
                continue
            near = [c_ for c_ in self.cloud if np.hypot(*(c_[:, [0, 2]].mean(0) - pts[:, [0, 2]].mean(0))) < 6]
            d = min((cKDTree(c_[:, [0, 2]]).query(pts[:, [0, 2]])[0].min() for c_ in near), default=9)
            if d < (.06 if pair else .25):
                best = best or f"too close to somebody ({d:.2f} m)"
                continue
            self.cloud.append(pts)
            self.used.add(name.removesuffix("_c"))
            self.people.append(dict(role=role, look=name, clip=clip, moment=int(moment), x=round(X, 3), y=round(y, 3), z=round(Z, 3), heading=round(h, 4),
                                    tall=round(tall, 3), palette=pal, M=M, scale=k))
            return True, None
        return False, best

    def cache(self, name):
        if not hasattr(self, "_looks"):
            self._looks = {}
        if name not in self._looks:
            self._looks[name] = Look(name)
        return self._looks[name]

    def standing(self, role, x, z, heading, stands, tries=12, jitter=.25, pair=None):
        def want(L):
            ok = [c for c in L["clips"].get("stand", []) if c in stands]
            return ok[self.rng.integers(len(ok))] if ok else None
        for _ in range(6):
            name, clip = self.pick_look(want)
            if not name:
                return False, "no look for " + ",".join(stands)
            pal, tall = self.dress(name)
            m = int(self.rng.integers(self.crowd.clips[clip]["moments"]))
            M = self.crowd.matrices(self.crowd.looks[name]["body"], clip, m)
            ok, why = self.place(role, name, M, x, z, heading, tall, pal, clip, m, tries=tries, jitter=jitter, pair=pair)
            if ok:
                return True, None
        return False, why

    def walking(self, x, z, heading, tries=10):
        def want(L):
            w = L["clips"].get("walk")
            if w == "jog" and sum(p["clip"] == "jog" for p in self.people) >= 1:
                return None
            return w
        for _ in range(4):
            name, clip = self.pick_look(want)
            if not name:
                return False, "no look"
            pal, tall = self.dress(name)
            m = int(self.rng.integers(self.crowd.clips[clip]["moments"]))
            M = self.crowd.matrices(self.crowd.looks[name]["body"], clip, m)
            ok, why = self.place("walking", name, M, x, z, heading, tall, pal, clip, m, tries=tries, jitter=.3)
            if ok:
                return True, None
        return False, why

    def talking(self, x, z, along, out):
        """two who talk, facing each other and a little open towards the street"""
        def want(L):
            t = L["clips"].get("talk")
            return t if t else None
        a, b = np.array(along), np.array(out)
        for _ in range(6):
            n1, t1 = self.pick_look(want)
            if not n1:
                return False, "no look"
            self.used.add(n1)
            n2, t2 = self.pick_look(want)
            self.used.discard(n1)
            if not n2:
                return False, "no second look"
            gap = self.rng.uniform(.85, 1.05)
            p1, p2 = np.array([x, z]) - a * gap / 2, np.array([x, z]) + a * gap / 2
            h1 = math.atan2(*(a + .45 * b)) + self.rng.normal(0, .08)
            h2 = math.atan2(*(-a + .45 * b)) + self.rng.normal(0, .08)
            m = int(self.rng.integers(self.crowd.clips["stand_talk"]["moments"]))
            done = []
            for nm, p, h, clip in ((n1, p1, h1, "stand_talk"), (n2, p2, h2, "stand_listen")):
                pal, tall = self.dress(nm)
                M = self.crowd.matrices(self.crowd.looks[nm]["body"], clip, m)
                ok, why = self.place("talking", nm, M, p[0], p[1], h, tall, pal, clip, m, tries=1, pair=True)
                if not ok:
                    break
                done.append(nm)
            if len(done) == 2:
                return True, None
            for nm in done:                                   # take the first one back
                i = next(i for i, q in enumerate(self.people) if q["look"] == nm)
                self.people.pop(i)
                self.cloud.pop(i)
                self.used.discard(nm)
        return False, why

    def sit(self, item, chair):
        """somebody on a chair (an item of round7), facing where the chair faces, arms as in a clip where they are before the body"""
        kind, variant = chair["kind"], chair["variant"]
        seat = world.seat_height(kind, variant) * chair["scale"] + chair["y"]
        h = chair["heading"]
        f = np.array([math.sin(h), math.cos(h)])
        # the chair itself and the tables next to it are not walls for them; a table's top is, for hands and elbows
        skip, tops = [(chair["kind"], chair["ref"])], []
        for i, it in enumerate(self.things.items):
            if "table" in it["kind"] and math.hypot(it["x"] - chair["x"], it["z"] - chair["z"]) < 1.3:
                skip.append((it["kind"], i))
                top = world.seat_height(it["kind"], it["variant"], hi=1.0) * it["scale"] + it["y"]
                o = next(o for o, _, _, w in self.things.shapes if w == (it["kind"], i))
                tops.append((o, top))
        # the same chair and tables as the engine's items part has them
        for o, _, _, w in self.things.shapes:
            if isinstance(w, str) and w.startswith("items: ") and any(k in w for k in ("chair", "table", "stool", "bench")):
                e = o.get_extents()
                if math.hypot((e.x0 + e.x1) / 2 - chair["x"], (e.y0 + e.y1) / 2 - chair["z"]) < 1.3:
                    skip.append(w)

        def want(L):
            ok = [c for c in L["clips"].get("stand", []) if c in ("stand_cup", "stand_clasp", "stand_phone")]
            return ok[self.rng.integers(len(ok))] if ok else None
        h0 = h
        for attempt in range(10):
            # the first try square on the chair; then turned on it a little, as people at a small table sit, knees beside their neighbour's
            h = h0 + (0 if attempt == 0 else self.rng.choice((-1, 1)) * self.rng.uniform(.25, .6))
            f = np.array([math.sin(h), math.cos(h)])
            name, clip = self.pick_look(want)
            if not name:
                return False, "no look"
            pal, tall = self.dress(name)
            body = self.crowd.looks[name]["body"]
            look = self.cache(name)
            k = tall / 1.72
            m = int(self.rng.integers(self.crowd.clips[clip]["moments"]))
            M0 = self.crowd.matrices(body, clip, m)
            # what rests on the seat: the buttocks and the top of the thighs, not the backs of the knees (which go lowest when the thighs slope down)
            J = self.crowd.joints(body)
            rest = look.seat & (look.v[:, 1] > (J[13][1] + J[17][1]) / 2 - .14)
            spread, lean = self.rng.uniform(4, 12), self.rng.uniform(4, 10)
            # thighs forward until the feet reach the ground, shins upright; long legs reach forward instead
            gy = float(np.nanmean(self.ground.at([chair["x"] + f[0] * .45], [chair["z"] + f[1] * .45])))
            def feet(hip, knee):
                M = sitting(self.crowd, body, M0, hip, knee, spread, lean)
                v, _ = look.skin(M)
                v *= k
                s = v[rest]
                bottom = s[:, 1].min()
                return M, v[look.sole][:, 1].min() - bottom + seat - gy, v, s
            lo, hi = 50.0, 98.0
            M, d_hi, v, s = feet(hi, hi)
            if d_hi < 0:                                        # long legs: shins reach forward
                a, b = 30.0, hi
                for _ in range(14):
                    c = (a + b) / 2
                    if feet(hi, c)[1] < 0:
                        b = c
                    else:
                        a = c
                hip, knee = hi, a
            else:
                a, b = lo, hi
                for _ in range(14):
                    c = (a + b) / 2
                    if feet(c, c)[1] > 0:
                        b = c
                    else:
                        a = c
                hip, knee = b, b
            M, d, v, s = feet(hip, knee)
            low = s[s[:, 1] < s[:, 1].min() + .02]
            cx, cz = low[:, 0].mean(), low[:, 2].mean()              # where they rest on the seat, in their own frame
            X, Z = chair["x"] + math.sin(h0) * .02, chair["z"] + math.cos(h0) * .02
            c_, s_ = math.cos(h), math.sin(h)
            X -= c_ * cx + s_ * cz
            Z -= -s_ * cx + c_ * cz
            y = seat - s[:, 1].min()
            ok, why = self.place("sitting", name, M, X, Z, h, tall, pal, clip, m, seat=y, skip=skip, tries=1, top=tops)
            if ok:
                self.people[-1].update(chair=f"{kind} v{variant} at {chair['x']:.2f} {chair['z']:.2f}", hip=round(hip, 1), knee=round(knee, 1), feet_off_ground=round(float(d), 3),
                                       turned_on_chair=round(math.degrees(h - h0), 1))
                return True, None
        return False, why


def plan(S):
    """who stands where: 6 at café tables, 8 waiting at crossings, 4 at shop windows, 3 on the phone, 2 pairs talking, 15 walking"""
    log = []
    rng = S.rng
    items = S.things.items
    ref = {(it["kind"], round(it["x"], 2), round(it["z"], 2)): i for i, it in enumerate(items)}

    def chair(kind, x, z):
        i = ref[(kind, x, z)]
        return dict(items[i], ref=i)
    for kind, x, z in (("cafe_chair", 824.79, 2150.79), ("cafe_chair", 825.75, 2150.06), ("cafe_chair", 853.43, 2172.83), ("cafe_chair", 854.67, 2173.05),
                       ("folding_chair", 889.27, 2202.65), ("folding_chair", 852.68, 2157.26)):
        ok, why = S.sit(None, chair(kind, x, z))
        log.append(("sitting", x, z, ok, why))
    # where one of those would not take anybody: other café chairs of the block, not beside a chair already taken
    spare = [i for i, it in enumerate(items) if it["kind"] in ("cafe_chair", "folding_chair") and S.in_block(it["x"], it["z"])]
    rng.shuffle(spare)
    for i in spare:
        sat = [p_ for p_ in S.people if p_["role"] == "sitting"]
        if len(sat) >= 6:
            break
        it = items[i]
        if any(math.hypot(it["x"] - p_["x"], it["z"] - p_["z"]) < 1.0 for p_ in sat):
            continue
        ok, why = S.sit(None, dict(it, ref=i))
        log.append(("sitting", round(it["x"], 2), round(it["z"], 2), ok, why))
    # waiting at the crossings: at the end of a crossing, a step back from the kerb, facing over
    ends = []
    for e in S.walks:
        if e["kind"] != 1:
            continue
        for a, b in ((0, 1), (-1, -2)):
            p = np.array([e["x"][a], e["z"][a]])
            if not S.in_block(*p) or not S.pavement(*p):
                continue
            d = np.array([e["x"][b], e["z"][b]]) - p
            ends.append((p, d / np.linalg.norm(d)))
    centre = np.array([815.0, 2180.0])
    ends.sort(key=lambda q: np.linalg.norm(q[0] - centre))
    want, at = 8, 0
    for p, d in ends:
        if at >= want or np.linalg.norm(p - [HER["x"], HER["z"]]) < 2.5:
            continue
        side = np.array([d[1], -d[0]])
        for k in range(int(rng.integers(1, 4))):
            if at >= want:
                break
            q = p - d * rng.uniform(.5, 1.3) + side * rng.uniform(-1.2, 1.2)
            h = math.atan2(*d) + rng.normal(0, .3)
            ok, why = S.standing("waiting at a crossing", q[0], q[1], h, ("stand_a", "stand_b", "stand_pocket", "stand_phone", "stand_clasp", "stand_strap", "stand_cup", "stand_old"))
            log.append(("waiting", *q.round(2), ok, why))
            at += ok
    # at shop windows
    wins = [w for w in S.windows if w["width"] > 1.4 and S.in_block(*w["mid"])]
    rng.shuffle(wins)
    at = 0
    for w in wins:
        if at >= 4:
            break
        t = np.array([-w["out"][1], w["out"][0]])
        q = w["mid"] + w["out"] * rng.uniform(.55, .8) + t * rng.uniform(-.3, .3) * w["width"]
        h = math.atan2(*(-w["out"])) + rng.normal(0, .15)
        ok, why = S.standing("looking into a shop window", q[0], q[1], h, ("stand_a", "stand_b", "stand_clasp", "stand_pocket", "stand_cup", "stand_strap"), tries=6, jitter=.1)
        log.append(("window", *q.round(2), ok, why))
        at += ok
    # on the phone, near a house front
    rng.shuffle(wins)
    at = 0
    for w in wins:
        if at >= 3:
            break
        t = np.array([-w["out"][1], w["out"][0]])
        q = w["mid"] + w["out"] * rng.uniform(.5, .9) + t * rng.uniform(-.5, .5) * w["width"]
        h = math.atan2(*(t if rng.random() < .5 else -t)) + rng.normal(0, .5)
        ok, why = S.standing("on the phone", q[0], q[1], h, ("stand_phone",), tries=6, jitter=.15)
        log.append(("phone", *q.round(2), ok, why))
        at += ok
    # two pairs talking on wide pavement
    rng.shuffle(wins)
    at = 0
    for w in wins:
        if at >= 2:
            break
        t = np.array([-w["out"][1], w["out"][0]])
        q = w["mid"] + w["out"] * rng.uniform(1.2, 1.8)
        ok, why = S.talking(q[0], q[1], t, -w["out"])
        log.append(("talking", *q.round(2), ok, why))
        at += ok
    # walking along the pavements, more of them near the big crossing
    side = [e for e in S.walks if e["kind"] == 0]
    lens = np.array([np.hypot(np.diff(e["x"]), np.diff(e["z"])).sum() for e in side])
    at, n = 0, 0
    while at < 15 and n < 400:
        n += 1
        e = side[rng.choice(len(side), p=lens / lens.sum())]
        seg = np.hypot(np.diff(e["x"]), np.diff(e["z"]))
        i = rng.choice(len(seg), p=seg / seg.sum())
        t = rng.random()
        p = np.array([e["x"][i] + t * (e["x"][i + 1] - e["x"][i]), e["z"][i] + t * (e["z"][i + 1] - e["z"][i])])
        if not S.in_block(*p) or rng.random() > math.exp(-np.linalg.norm(p - centre) / 90):
            continue
        d = np.array([e["x"][i + 1] - e["x"][i], e["z"][i + 1] - e["z"][i]]) / seg[i]
        off = rng.uniform(-min(e["lo"][i], .8), min(e["hi"][i], .8)) * .7
        p = p + np.array([d[1], -d[0]]) * off
        if rng.random() < .5:
            d = -d
        ok, why = S.walking(p[0], p[1], math.atan2(*d) + rng.normal(0, .05))
        log.append(("walking", *p.round(2), ok, why))
        at += ok
    return log


# ---------------------------------------------------------------- the near view

SPOTS = ((797.0, 2193.0), (823.0, 2155.0), (812.0, 2188.0))       # the first view, the café, the corner of the crossing
NEAR_R = 15.0
# light, while the engine's speed comes first: only the near people (the plan's crowd is not written), at most 8 with the café woman, each under
# MOST triangles with head and hair (the body thinned to NEAR_BODY, the head's skin to NEAR_SKIN, cards of hair in what is left), clothes' pictures 1024
LIGHT = True
MOST, NEAR_BODY, NEAR_SKIN, CLOTH_PIC = 58000, 27000, 12000, 1024
LIGHT_NEAR = ("m24", "w28", "m30", "w13+w29", "m12", "m22")          # the corner of the crossing, the first view, the café's window
I24 = np.tile(np.c_[np.eye(3), np.zeros(3)], (24, 1, 1))
# who stands within NEAR_R of the spots: made for the near view (blender/people/close.py: posed, their clothes simulated into the pose), so their
# resting form is their pose. how: "street" faces away from the nearest house, "window" faces it from in front, "lean" has the back on its wall,
# a number is a heading (radians, as everywhere here: the way they look is (sin, cos)); turn is added in degrees
NEAR = (
    # the corner of the crossing, waiting
    ("m24", 815.30, 2190.60, -1.45, 0), ("w28", 816.30, 2189.45, -1.75, 0), ("m30", 814.50, 2190.95, -1.25, 0), ("w09", 817.55, 2189.50, -2.60, 0),
    ("m05", 818.70, 2189.95, -1.90, 0),
    # the first view: two who talk, one at the wall, one at a window, one with a coffee
    ("w13+w29", 796.75, 2205.10, "talk", 0), ("m12", 803.40, 2200.60, "lean", 0), ("w04", 807.60, 2196.60, "window", 8), ("m16", 800.40, 2201.70, "street", -25),
    # the café: one at its window, two who talk, one on her phone, one at the wall, one with a coffee, one who waits
    ("m22", 823.84, 2151.71, -2.43, 0), ("w05+m14", 816.60, 2160.30, "talk", 0), ("w16", 829.20, 2148.60, "street", 60), ("m21", 820.30, 2155.70, "lean", 0),
    ("w20", 812.60, 2163.20, "street", 15), ("w03", 827.40, 2150.20, "street", -30),
)


def walls(S):
    """the outlines of the houses down to the pavement, as segments: (a, b) pairs"""
    if not hasattr(S, "_walls"):
        seg = []
        for o, y0, y1, w in S.things.shapes:
            if isinstance(w, str) and w.startswith("house"):
                v = o.vertices
                g = S.ground.at(np.array([v[:, 0].mean()]), np.array([v[:, 1].mean()]))
                if not np.isnan(g).all() and y0 > np.nanmax(g) - 1:      # down to the pavement only (Things lowers those 5 m below their base)
                    continue
                if v[:, 0].max() < BLOCK[0] or v[:, 0].min() > BLOCK[1] or v[:, 1].max() < BLOCK[2] or v[:, 1].min() > BLOCK[3]:
                    continue
                seg += [(v[i], v[(i + 1) % len(v)], w) for i in range(len(v))]
        S._walls = seg
    return S._walls


def wall_at(S, x, z):
    """the nearest house wall: the point on it, the way out of the house, the distance, the house"""
    p = np.array([x, z]); best = None
    for a, b, w in walls(S):
        d = b - a; L2 = d @ d
        if L2 < 1e-6:
            continue
        t = np.clip((p - a) @ d / L2, 0, 1); q = a + t * d; r = np.linalg.norm(p - q)
        if best is None or r < best[2]:
            n = np.array([d[1], -d[0]]) / math.sqrt(L2)
            probe = q + n * .05
            o = next(o for o, _, _, w_ in S.things.shapes if w_ == w)
            if o.contains_points(probe[None])[0]:
                n = -n
            best = (q, n, r, w)
    return best


def near(S):
    """the near view: everybody of the plan within NEAR_R of a spot goes, and so does anybody who has a look of the near people (they come back
    with another look where they were); then the near people, placed as NEAR has them"""
    rows = [row for row in NEAR if not LIGHT or row[0] in LIGHT_NEAR]
    names = [n for row in rows for n in row[0].split("+")]
    close = lambda q: min(math.hypot(q["x"] - a, q["z"] - b) for a, b in SPOTS) < NEAR_R
    again, keep, cloud = [], [], []
    for q, c in zip(S.people, S.cloud):
        if q["role"] == "sitting" and q["look"] == "w02":
            keep.append(q); cloud.append(c); continue
        if close(q):
            continue
        if q["look"] in names:
            again.append(q); continue
        keep.append(q); cloud.append(c)
    S.people, S.cloud = keep, cloud
    S.used = {q["look"] for q in S.people} | set(names)
    log = []
    for row in rows:
        who, x, z, how, turn = row
        if not all(near_ready(n) for n in who.split("+")):
            log.append((f"near {who}", x, z, False, "not made yet")); continue
        q, out, d, house = wall_at(S, x, z)
        if how == "talk":
            n1, n2 = who.split("+"); a = np.array([-out[1], out[0]]); gap = S.rng.uniform(.85, 1.0)
            for nm, p, h in ((n1, np.array([x, z]) - a * gap / 2, math.atan2(*(a + .45 * out))), (n2, np.array([x, z]) + a * gap / 2, math.atan2(*(-a + .45 * out)))):
                ok, why = near_one(S, nm, p[0], p[1], h + S.rng.normal(0, .06), pair=True)
                log.append((f"near {nm} talking", *p.round(2), ok, why))
            continue
        if how == "lean":
            ok, why = near_lean(S, who, q, out, house)
        else:
            h = how if isinstance(how, float) else math.atan2(*out) if how == "street" else math.atan2(*(-out))
            if how == "window":
                p = q + out * .62; x, z = p
            ok, why = near_one(S, who, x, z, h + math.radians(turn))
        log.append((f"near {who}", x, z, ok, why))
    # the ones whose looks were taken, somewhere else with another look
    for q in again:
        if q["role"] == "walking":
            ok, why = S.walking(q["x"], q["z"], q["heading"])
        elif q["role"] == "sitting":
            continue
        else:
            ok, why = S.standing(q["role"], q["x"], q["z"], q["heading"], ("stand_a", "stand_b", "stand_pocket", "stand_phone", "stand_clasp", "stand_cup"))
        log.append(("again", q["role"], q["x"], q["z"], ok, why))
    return log


def near_ready(n):
    """made for the near view: baked without the crowd's head (after heads.py fitted ICT's), and the head's pictures there"""
    b, fit = CROWD / f"baked/{n}_c/baked.npz", CROWD / f"near/{n}_fit.npz"
    pw = Path.home() / "scratch-ref/sf-drive/work/player"
    return b.exists() and fit.exists() and b.stat().st_mtime > fit.stat().st_mtime and all((pw / f"near_{n}{x}").exists() for x in ("_skin_face_c.png", "_skin_back_c.png", "_eye.png"))


def near_one(S, name, x, z, h, pair=None, wall=False, tries=10):
    base = S.crowd.looks[name]
    pal = {k: [float(c) for c in base["tint"][k][0 if k in ("skin", "hair") else S.rng.integers(len(base["tint"][k]))]] for k in TINTED.values() if k in base["tint"]}          # skin and hair as heads.py took them for the face, brows and lashes
    tall = float(np.mean(base["tall"]))
    return S.place("near", name + "_c", I24, x, z, h, tall, pal, "close", 0, pair=pair, tries=tries, jitter=.12, wall=wall)


def near_lean(S, name, q, out, house):
    """the back on the wall: facing out of the house, as far from it as the body reaches behind (above the knees), a centimetre to spare"""
    look = S.cache(name + "_c"); base = S.crowd.looks[name]; k = float(np.mean(base["tall"])) / 1.72
    v = look.v * k; band = v[(v[:, 1] > .55) & (v[:, 1] < 1.55)]
    back = -band[:, 2].min()                                    # how far behind the soles' place the body reaches
    p = q + out * (back + .01)
    h = math.atan2(*out)
    return near_one(S, name, p[0], p[1], h, wall=True, tries=1)


# ---------------------------------------------------------------- pictures and files

def parts_map(look, size):
    """which part each texel of the look's picture belongs to, from the triangles' parts; empty texels take their nearest neighbour"""
    img = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(img)
    uv = look.u * size
    tp = look.p[look.f[:, 0]]
    for k in np.argsort(tp, kind="stable"):
        t = uv[look.f[k]]
        d.polygon([tuple(q) for q in t], fill=int(tp[k]))
    a = np.array(img)
    i = distance_transform_edt(a == 255, return_distances=False, return_indices=True)
    return a[i[0], i[1]]


def srgb(x):
    return np.where(x < .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def pictures(look, pal, out, key):
    """colour with the palette in it (sRGB, alpha = how much hair is there) and detail (normal along u and v, roughness, metal)"""
    c, t, b = look.pics["colour"], look.pics["tint"], look.pics["bump"]
    size = c.shape[0]
    part = parts_map(look, size)
    col = c.copy()
    for p, k in TINTED.items():
        if k not in pal:
            continue
        m = part == p
        tint = 1.0 if p == 1 else t[m][:, None]
        col[m] = c[m] * (1 + tint * (np.array(pal[k]) * 2 - 1))
    # as the game has it (crowdShade.ts): the palest skin sends back no more than about a third of the light
    col[part == 0] /= 1 + .55 * col[part == 0][:, 1:2]
    col = np.clip(col, .02, .85)
    alpha = np.where(part == 1, smooth(.22, .72, t), 1.0)
    rgba = np.concatenate([srgb(col), alpha[..., None]], 2)
    Image.fromarray(np.round(rgba * 255).astype(np.uint8), "RGBA").save(out / f"{key}_c.webp", quality=94, method=6, exact=True)
    # roughness as the game draws it: skin and hair no smoother than 0.5 (smoother, the middle of a face shone like a mask in the sky), the wet eye 0.09
    rough = np.clip(b[..., 2], .08, 1)
    rough = np.where((part == 0) | (part == 1), np.maximum(rough, .5), rough)
    rough = np.where(part == 7, .09, rough)
    metal = (part == 8).astype(float)
    det = np.stack([b[..., 0], 1 - b[..., 1], rough, metal], 2)
    Image.fromarray(np.round(np.clip(det, 0, 1) * 255).astype(np.uint8), "RGBA").save(out / f"{key}_d.webp", lossless=True, method=4, exact=True)
    return f"{key}_c.webp", f"{key}_d.webp"


def near_body(look, pal, out, key, name, scale):
    """pictures() of a near look, its skin in the family `skin` (detail a: how thick the tissue is, 20 mm), and the gain that takes its head's skin
    (people_near) to the colour of the body's skin where they meet"""
    import people_near, people_her
    c, d = pictures(look, pal, out, key)
    rgba = np.asarray(Image.open(out / c).convert("RGBA")).astype(np.float32) / 255
    col = linear_(rgba[..., :3])
    det = np.asarray(Image.open(out / d)).astype(np.float32) / 255
    size = col.shape[0]
    part = parts_map(look, size)
    # the hair's surface lies under the cards of strands (people_near.cards): closed but at its very ends, and a little darker, the hair inside
    hair = part == 1; tint = look.pics["tint"]
    rgba[..., 3] = np.where(hair, np.maximum(rgba[..., 3], smooth(.03, .20, tint)), rgba[..., 3])
    rgba[..., :3] = np.where(hair[..., None], srgb(col * .78), rgba[..., :3])
    Image.fromarray(np.round(rgba * 255).astype(np.uint8), "RGBA").save(out / c, quality=94, method=6, exact=True)
    det[..., 3] = np.where(part == 0, .5, det[..., 3])
    Image.fromarray(np.round(det * 255).astype(np.uint8), "RGBA").save(out / d, lossless=True, method=4, exact=True)
    e = people_near.edge(name)
    tri = look.f[look.p[look.f[:, 0]] == 0]
    cen = look.v[tri].mean(1)
    dist = cKDTree(e).query(cen)[0]
    band = (dist < .035) & (cen[:, 1] < e[:, 1].max())
    uv = look.u[tri[band]].mean(1)
    px = np.clip((uv[:, 0] * size).astype(int), 0, size - 1); py = np.clip((uv[:, 1] * size).astype(int), 0, size - 1)
    body = col[py, px].mean(0) if band.any() else col[part == 0].mean(0)
    face = people_near.neck_colour(name)
    gain = np.clip(body / np.maximum(face, 1e-4), .25, 2.5)
    if LIGHT and size > CLOTH_PIC:                          # mostly clothes: 1024 is what 1.5 m shows of them
        for f_, how in ((c, dict(quality=94, method=6, exact=True)), (d, dict(lossless=True, method=4, exact=True))):
            people_her.capped(Image.open(out / f_), CLOTH_PIC).save(out / f_, **how)
    return c, d, gain, dict(body_neck=body.round(4).tolist(), head_neck=face.round(4).tolist(), gain=gain.round(3).tolist(), band=int(band.sum()))


def linear_(x):
    return np.where(x < .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def write(S, out, only_near=False):
    out.mkdir(parents=True, exist_ok=True)
    blob = open(out / "people.bin", "wb")
    at = 0

    def put(a):
        nonlocal at
        b = np.ascontiguousarray(a).tobytes()
        blob.write(b)
        here = at
        at += len(b)
        return here
    meshes = []
    cafe = None
    if not only_near:
        stage_her(S.ground, S.things, S.built, out)
        import people_cafe
        cafe = people_cafe.stage_cafe(S, out, write_person)
    import people_near, people_mesh
    for i, q in enumerate(S.people):
        if (only_near or LIGHT) and q["role"] != "near":
            continue
        look = S.cache(q["look"])
        v, n = look.skin(q["M"])
        v *= q["scale"]
        lf, lu = look.f, look.u
        mats = np.array([MATS[int(p)] for p in look.p[lf[:, 0]]])
        near = q["role"] == "near"
        if near and LIGHT:                                   # the body thinned where it does not show, so that with its head and hair it stays under MOST
            lf, mats = people_mesh.slim(lf, mats, NEAR_BODY, v, keep=["eyes"])
            u_, inv = np.unique(lf, return_inverse=True); v, n, lu, lf = v[u_], n[u_], lu[u_], inv.reshape(-1, 3)
        names = sorted(set(mats))
        key = f"p{i:02d}_{q['look']}"
        base = q["look"].removesuffix("_c")
        if near:
            c, d, gain, q["skin"] = near_body(look, q["palette"], out, key, base, q["scale"])
        else:
            c, d = pictures(look, q["palette"], out, key)
        h = q["heading"]
        cs, sn = math.cos(h), math.sin(h)
        m = [cs, 0, sn, q["x"] - ORIGIN[0], 0, 1, 0, q["y"] - ORIGIN[1], -sn, 0, cs, q["z"] - ORIGIN[2]]
        fam = lambda x: dict(family="skin", p=people_near.SKIN_P, rough=1, metal=0) if near and x == "skin" else {}
        meshes.append(dict(name=f"{q['role']}: {q['look']}", verts=len(v), tris=len(lf), pos=put(v.astype("<f4")), nrm=put(n.astype("<f4")),
                           uv=put(lu.astype("<f4")), idx=put(lf.astype("<u4")), mats=put(np.array([names.index(x) for x in mats], "<u2")),
                           materials=[dict(name=f"{q['look']} {x}", kind=x, color=c, detail=d, **fam(x)) for x in names], m=[round(a, 6) for a in m]))
        tri = len(lf)
        if near:
            # ICT's head, a mesh of its own with the same place and scale
            hc = np.array(q["palette"]["hair"], float) if "hair" in q["palette"] else None          # linear, as pictures() takes it
            V, N, U, F, T, hm, info, X = people_near.head(base, out, gain, body=len(lf), hair=hc, most=MOST if LIGHT else 90000, skin=NEAR_SKIN if LIGHT else None)
            V = V * q["scale"]
            hn = sorted(set(T.tolist()))
            meshes.append(dict(name=f"{q['role']}: {q['look']}'s head", verts=len(V), tris=len(F), pos=put(V.astype("<f4")), nrm=put(N.astype("<f4")),
                               uv=put(U.astype("<f4")), idx=put(F.astype("<u4")), x=put(X.astype("<u4")), mats=put(np.array([hn.index(x) for x in T], "<u2")),
                               materials=[dict(name=x, kind=hm[x]["kind"], **({"color": hm[x]["files"][0], "detail": hm[x]["files"][1]} if hm[x]["files"][0] else {}),
                                               rough=hm[x]["rough"], metal=hm[x]["metal"], base=hm[x].get("base", [1, 1, 1]),
                                               **{k_: hm[x][k_] for k_ in ("family", "p", "flags") if k_ in hm[x]}) for x in hn], m=[round(a, 6) for a in m]))
            q["head"] = info; tri += len(F)
        print(f"{key:12s} {q['role']:28s} {tri:6d} triangles", flush=True)
    blob.close()
    json.dump(dict(meshes=meshes), open(out / "stage.json", "w"), indent=0)
    keep = [{k: v for k, v in q.items() if k not in ("M", "scale")} for q in S.people]
    json.dump(dict(origin=ORIGIN.tolist(), her=HER, cafe=cafe, coupe=COUPE, people=keep), open(out / "scene.json", "w"), indent=1)


def write_person(out, file, title, her, V, N, U, F, T, mats, m, hair=None, **more):
    """one person staged by herself: <file>.json and <file>.bin (her body, her hair as strands in two forms, or none while people_her.LIGHT: her
    cards are in the body's mesh then), all in her own frame, placed by m"""
    import people_her
    hair = not people_her.LIGHT if hair is None else hair
    blob = open(out / f"{file}.bin", "wb")
    at = 0

    def put(a):
        nonlocal at
        b = np.ascontiguousarray(a).tobytes()
        blob.write(b)
        here = at
        at += len(b)
        return here
    names = sorted(set(T.tolist()))
    keys = ("family", "p", "flags", "weave")
    meshes = [dict(name=title, verts=len(V), tris=len(F), pos=put(V.astype("<f4")), nrm=put(N.astype("<f4")), uv=put(U.astype("<f4")), idx=put(F.astype("<u4")),
                   mats=put(np.array([names.index(x) for x in T], "<u2")),
                   materials=[dict(name=x, kind=mats[x]["kind"], **({"color": mats[x]["files"][0], "detail": mats[x]["files"][1]} if mats[x]["files"][0] else {}),
                                   rough=mats[x]["rough"], metal=mats[x]["metal"], base=mats[x].get("base", [1, 1, 1]), **{k: mats[x][k] for k in keys if k in mats[x]})
                              for x in names], m=m)]
    info = {}
    if hair:
        colour = dict(people_her.HAIR, base=[round(float(c), 4) for c in her.hair_colour], **({"p": her.hair_p} if getattr(her, "hair_p", None) else {}))
        for form, (hv, hn, hu, hf, hx, info[form]) in people_her.hair(her):
            meshes.append(dict(name=f"{title}'s hair ({form})", form=form, verts=len(hv), tris=len(hf), pos=put(hv.astype("<f4")), nrm=put(hn.astype("<f4")),
                               uv=put(hu.astype("<f4")), idx=put(hf.astype("<u4")), x=put(hx.astype("<u4")), mats=put(np.zeros(len(hf), "<u2")),
                               materials=[dict(name=f"{her.label} hair", **colour)], m=m))
    blob.close()
    json.dump(dict(bin=f"{file}.bin", meshes=meshes, **more), open(out / f"{file}.json", "w"), indent=0)
    return info


def stage_her(ground, things, built, out):
    """the player, staged by herself (her.json, her.bin), so that she can be made again without the crowd (people.py --her): her body as she
    stands at ease in the game, soles on the ground under them, and her hair as strands, a mesh of its own with the same place"""
    import people_her
    her = people_her.Her()
    V, N, U, F, T, mats = people_her.mesh(her, out)
    h = HER["heading"]
    cs, sn = math.cos(h), math.sin(h)
    R = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]])
    w = V @ R.T + [HER["x"], 0, HER["z"]]
    low = w[w[:, 1] < w[:, 1].min() + .02]
    g = ground.at(low[:, 0], low[:, 2])
    y = float(np.nanmax(g - low[:, 1]))
    w[:, 1] += y
    hit = things.hits(w[::4][w[::4, 1] < y + 2.2], skip=("her",))
    if built is not None:
        hit += ["houses as drawn"] * (built.hits(w[::2], y) > 0)
    m = [cs, 0, sn, HER["x"] - ORIGIN[0], 0, 1, 0, y - ORIGIN[1], -sn, 0, cs, HER["z"] - ORIGIN[2]]
    info = write_person(out, "her", "the player", her, V, N, U, F, T, mats, m)
    HER.update(y=round(y, 3), hit=hit, triangles=len(F), hair=info)
    print(f"her: {len(F)} triangles at y {y:.3f}, in: {hit}; hair: {info}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=str(STAGE))
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--her", action="store_true", help="only the player, again (her.json, her.bin, her entry of scene.json)")
    ap.add_argument("--cafe", action="store_true", help="only the woman at the café table, again (cafe.json, cafe.bin, cafe entry of scene.json)")
    ap.add_argument("--near-only", action="store_true", help="only the near people (a stage to look at them: no player, no café woman, nobody else)")
    a = ap.parse_args()
    if a.her:
        ground = world.Ground()
        stage_her(ground, world.Things(ground), None, Path(a.out))
        sc = Path(a.out) / "scene.json"
        if sc.exists():
            j = json.load(open(sc))
            j["her"] = HER
            json.dump(j, open(sc, "w"), indent=1)
        return
    S = Scene(a.seed)
    log = plan(S)
    log += near(S)
    if a.cafe:
        import people_cafe
        found = people_cafe.stage_cafe(S, Path(a.out), write_person)
        sc = Path(a.out) / "scene.json"
        if sc.exists():
            j = json.load(open(sc))
            j["cafe"] = found
            json.dump(j, open(sc, "w"), indent=1)
        return
    for l in log:
        if not l[3]:
            print("not placed:", l)
    from collections import Counter
    print(len(S.people), "placed:", dict(Counter(q["role"] for q in S.people)))
    if a.plan_only:
        json.dump([{k: v for k, v in q.items() if k not in ("M", "scale")} for q in S.people], open(Path(a.out) / "plan.json", "w"), indent=1)
        return
    write(S, Path(a.out), only_near=a.near_only)


if __name__ == "__main__":
    main()

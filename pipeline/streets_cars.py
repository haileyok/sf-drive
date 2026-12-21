"""Parked cars along the curbs: legal places only, lying on the hill, with the city's mix of bodies and colours. And in the parking lots, in the bays of lots_layout.py.

  python streets_cars.py lots              # the cars of the lots alone, into the files that are there (those of the last time go out first)
  python streets_cars.py lots --out DIR    # the same, but the files go to DIR
  python streets_cars.py all --out DIR     # all cars and scooters anew (works everything else out, too, and says how much of it differs from the files), the files go to DIR
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict

import numpy as np

from common import OUT, TILE, WORK
from streets_base import Props, base, ground, in_core, log, masks, rnd, signs, tree_of
from streets_data import right_of, road_polys

#        length, width, share
BODY = [(4.85, 1.84, .16), (4.30, 1.79, .13), (4.65, 1.86, .24), (5.05, 2.00, .11), (4.70, 1.85, .10), (4.58, 1.78, .08), (5.80, 2.03, .06),
        (5.95, 2.05, .04), (3.95, 1.75, .05), (4.70, 1.72, .04), (5.15, 1.99, .05)]
CUM = np.cumsum([b[2] for b in BODY]) / sum(b[2] for b in BODY)
KERB = .16, .33                                     # metres between the tyres and the kerb
CLEAR = 6.1                                         # metres to a painted crosswalk (20 feet, before and behind it)
STEEP = np.cos(np.radians(20))                      # no street that people park in is steeper; where the ground says so it is a bank, a wall or noise
PAINT = [(0xE9EAE8, .23), (0x101214, .19), (0x55595E, .17), (0xA9ADB1, .14), (0x2B3F5C, .09), (0x7C1D1F, .05), (0x3C4F7A, .03), (0x2F4238, .03),
         (0xC9C3B4, .02), (0x6E5F4C, .015), (0x8FA7B4, .015), (0xB5562A, .01), (0xD9B23A, .005), (0x5A6B52, .01)]
PC = np.cumsum([p[1] for p in PAINT]) / sum(p[1] for p in PAINT)


class Kerbs:
    """The edges of the asphalt as they are drawn. The masks have half a metre to the cell, enough to tell where a car may stand, not how it stands."""

    def __init__(self):
        import shapely
        p, ring = shapely.get_coordinates(shapely.boundary(np.array(road_polys(), object)), return_index=True)
        k = ring[1:] == ring[:-1]
        self.a, self.d = p[:-1][k], np.diff(p, axis=0)[k]
        self.d[np.hypot(*self.d.T) > 400] = 0                          # from one ring to the next
        self.tree = shapely.STRtree(shapely.linestrings(np.stack([self.a, self.a + self.d], 1)))
        self.road = shapely.union_all(road_polys())
        shapely.prepare(self.road)

    def ray(self, p, r, far=6.0):
        """Metres from p along the unit vector r to the first edge; `far` if there is none."""
        import shapely
        i = self.tree.query(shapely.LineString([p, p + r * far]))
        a, d = self.a[i] - p, self.d[i]
        den = r[0] * d[:, 1] - r[1] * d[:, 0]
        with np.errstate(all="ignore"):
            t, u = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / den, (a[:, 0] * r[1] - a[:, 1] * r[0]) / den
        t = t[(np.abs(den) > 1e-9) & (u >= 0) & (u <= 1) & (t >= 0)]
        return min(far, float(t.min())) if len(t) else far

    def beside(self, inn, t, r, L0, W0, gap):
        """Middle and direction of a car as long as L0 that stands `gap` from the kerb and parallel to it. inn: a point in the road, t along it, r towards the kerb. Or why not."""
        at = np.array([-.42, -.2, 0, .2, .42]) * L0
        ds = np.array([self.ray(inn + t * q, r) for q in at])
        if ds.max() > 2.6 + 2.4:                                       # the mouth of a yard, a bay for buses: nobody stops there
            return "no kerb beside it"
        slope, mid = np.polyfit(at, ds, 1)
        if abs(slope) > .12 or np.abs(ds - mid - slope * at).max() > .3:
            return "kerb bends"
        n = np.hypot(1, slope)
        tk, rk = (t + r * slope) / n, (r - t * slope) / n
        return inn + r * mid + rk * ((ds - mid - slope * at).min() / n - gap - W0 / 2), tk


def zebras(bands):
    """Tree of the crosswalks' areas, and how far a parked car has to stay away: 20 feet where there is paint."""
    import shapely
    area = [shapely.Polygon([b["c"] + b["u"] * x + b["t"] * y for x, y in ((b["a"], -b["w"] / 2), (b["b"], -b["w"] / 2), (b["b"], b["w"] / 2), (b["a"], b["w"] / 2))]) for b in bands]
    return shapely.STRtree(area), np.array([CLEAR if b["style"] else 1.0 for b in bands])


def crossing(tree, clear, q, t, half, wide):
    """Does a car at q that reaches `half` metres along the street t and is `wide` across stand on a crosswalk, or too near one before or behind it?"""
    import shapely
    n = np.array([t[1], -t[0]]) * wide / 2
    box = lambda f: shapely.Polygon([q + t * f + n, q + t * f - n, q - t * f - n, q - t * f + n])      # noqa: E731
    return any(clear[i] >= CLEAR or tree.geometries[i].intersects(box(half + clear[i])) for i in tree.query(box(half + CLEAR), predicate="intersects"))


def run(nopark: list, crowd: list) -> Props:
    """nopark: (x, z, radius) where nobody may stop; crowd: (x, z) of all that stands about already."""
    P, stat, m = Props(), defaultdict(int), masks()
    g, bands = base()
    zt, zc = zebras(bands)
    kerbs = Kerbs()
    stop = tree_of([n[:2] for n in nopark])
    rad = np.array([n[2] for n in nopark])
    moto = [r["p"] for r in signs() if "MOTORCYCLE PRK" in (r.get("legend") or "") and r["sd"] < 2.6]
    mt = tree_of(moto)
    f = WORK / "ground_ramps.pkl"                      # lowered kerbs in front of garages (ground_ramps.py)
    cuts = [r for r in pickle.loads(f.read_bytes())["ramps"] if r.get("drive")] if f.exists() else []
    ct = tree_of([c["p"] for c in cuts]) if cuts else None
    placed = []
    for e in g.edges:
        if e.level or not e.onroad or not e.parking or e.cls in ("motorway", "motorway_link", "trunk_link"):
            continue
        L = e.line.len
        if L < 14 or not in_core([e.line.at(L / 2)], 100)[0]:
            continue
        busy = 0.86 if e.rank >= 5 else 0.80
        for ln in e.lanes:
            if ln.kind != "parking":
                continue
            side = 1 if ln.offset > e.shift else -1
            pk = e.parking.get(side)
            if pk is None:
                continue
            go = 1 if (side == 1 or e.oneway) else -1
            a, b = e.trim[0] + 3.0, L - e.trim[1] - 3.0          # daylight at the corners
            outer = ln.offset + side * ln.width / 2
            s = a + 1.5 * rnd("st", e.id, side)
            n = 0
            while s < b:
                n += 1
                key = (e.id, side, n)
                u = rnd("body", *key)
                k = int(np.searchsorted(CUM, u))
                L0, W0, _ = BODY[k]
                angled = pk["type"] != "parallel"
                step = 2.75 if angled else L0 + 0.75 + 0.75 * rnd("gap", *key)
                c = s + (step / 2 if angled else L0 / 2)
                s += step
                if c + L0 / 2 > b and not angled or c > b:
                    break
                if rnd("full", *key) > busy:
                    stat["free places"] += 1
                    continue
                t = e.line.tan(c, 2.0)
                p0 = e.at(np.array([c]), np.array([outer]))[0]
                r = right_of(t) * side
                # distance to the real curb here, so that cars follow bays and stay out of bulb-outs
                inn = p0 - r * 2.6
                d = float(m.ray(inn[:1], inn[1:], r[:1], r[1:], 6.0)[0]) if m.curb(*inn) > 0.3 else 0.0
                if d == 0.0:
                    continue
                track = e.bike.get(side) == "track" and d > 4          # the bicycles ride between the cars and the kerb
                if not track and not angled:                           # beside the kerb as it runs here, all along the car
                    qt = kerbs.beside(inn, t, r, L0, W0, KERB[0] + (KERB[1] - KERB[0]) * rnd("kerb", *key))
                    if isinstance(qt, str):
                        stat[qt] += 1
                        continue
                if angled:
                    if d < 2.2:
                        continue
                    ang = np.pi / 2 if pk["type"] == "perp" else np.radians(52)
                    q = inn + r * (min(d, 3.2) - 0.35 - (L0 / 2) * np.sin(ang) - (W0 / 2) * abs(np.cos(ang)))
                    f = t * go * np.cos(ang) + r * np.sin(ang)
                    if rnd("back", *key) < 0.25:
                        f = -f
                elif track:
                    q = inn + r * (min(d, 2.6) - .22 - W0 / 2)
                    f = t * go
                else:
                    q, f = qt[0], qt[1] * go
                # nobody parks in front of a garage: on to the end of its kerb cut
                over = [(cuts[i]["p"] - q) @ t + cuts[i]["w"] / 2 for i in (ct.query_ball_point(q, 9) if ct else [])
                        if abs((cuts[i]["p"] - q) @ r) < 4.5 and abs((cuts[i]["p"] - q) @ t) < cuts[i]["w"] / 2 + (W0 if angled else L0) / 2 + 0.25]
                if over:
                    stat["kept clear for garages"] += 1
                    s = max(c + max(over) + 0.3, s - step + 0.3)
                    continue
                h = float(np.arctan2(*f)) + (rnd("yaw", *key) - 0.5) * 0.025
                fx, rx = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
                cor = np.array([q + fx * i * (L0 / 2 - 0.1) + rx * j * (W0 / 2 - 0.05) for i in (-1, 0, 1) for j in (-1, 1)])
                cd = m.curb(cor[:, 0], cor[:, 1])
                if cd.min() < 0.02 or not kerbs.road.contains(outline(*q, h, k)):
                    stat["no room"] += 1
                    continue
                near = stop.query_ball_point(q, 20)
                if any(np.hypot(*(np.array(nopark[i][:2]) - q)) < rad[i] + (L0 / 2 if not angled else 1.3) for i in near):
                    stat["kept clear for hydrants, stops, docks"] += 1
                    continue
                if crossing(zt, zc, q, t, *((W0 / 2 + .4, L0) if angled else (L0 / 2, W0))):
                    stat["kept clear for crosswalks"] += 1
                    continue
                if not in_core([q])[0]:
                    continue
                placed.append((q[0], q[1], h, k, key))
                if len(moto) and mt.query(q)[0] < 5:
                    for i in range(3):
                        qq = q + fx * (i - 1) * 1.1
                        P.add("scooter", qq[0], float(ground([qq], False)[0]), qq[1], h - side * go * np.pi / 2 * -1, 1, int(rnd(i, *key) < 0.5), _paint(rnd("sc", i, *key)))
                    placed.pop()
    # crossing edges can both claim a corner
    q = np.array([[p[0], p[1]] for p in placed])
    dead = np.zeros(len(q), bool)
    for i, j in tree_of(q).query_pairs(3.4, output_type="ndarray"):
        dq = q[j] - q[i]
        for w in (i,):
            f = np.array([np.sin(placed[w][2]), np.cos(placed[w][2])])
            along, side = abs(dq @ f), abs(dq @ np.array([f[1], -f[0]]))
            par = abs(np.cos(placed[i][2] - placed[j][2])) > 0.8
            if not dead[i] and not dead[j] and ((par and along < 4.3 and side < 1.8) or (not par and max(along, side) < 3.2)):
                dead[j] = True
    import shapely
    body = np.array([outline(*p[:4], -.05) for p in placed], object)
    for i, j in shapely.STRtree(body).query(body, predicate="intersects").T:
        if i < j and not dead[i] and not dead[j]:
            dead[j] = True
    last = []
    for (x, z, h, k, key), d in zip(placed, dead):
        if d:
            continue
        L0, W0, _ = BODY[k]
        f, r = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
        c = np.array([x, z])
        ys = ground([c + f * L0 * 0.3, c - f * L0 * 0.3, c + r * W0 * 0.42, c - r * W0 * 0.42], False)
        pitch = -float(np.arctan2(ys[0] - ys[1], L0 * 0.6))
        roll = float(np.arctan2(ys[2] - ys[3], W0 * 0.84))
        if np.cos(pitch) * np.cos(roll) < STEEP:
            stat["ground too steep"] += 1
            continue
        col = 0xF0F1EF if k == 7 and rnd("van", *key) < 0.7 else _paint(rnd("paint", *key))
        for again in range(3):                      # chance alone makes rows of white cars, which look like one car copied
            if col not in last[-2:] or k == 7:
                break
            col = _paint(rnd("paint", again, *key))
        last.append(col)
        P.add("parked_car", x, float(ys.mean()), z, h, 1, k, col, round(pitch, 4), round(roll, 4))
    log("parked cars", len(P.rows["parked_car"]), "scooters", len(P.rows["scooter"]), dict(stat))
    P.merge(lots(P.rows["parked_car"], crowd))
    return P


def outline(x, z, h, k, grow=0.0):
    """Outline of a car as a polygon."""
    import shapely
    L0, W0, _ = BODY[k]
    f, r = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
    return shapely.Polygon([[x, z] + f * a * (L0 / 2 + grow) + r * b * (W0 / 2 + grow) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def on_beds(boxes) -> np.ndarray:
    """Which of these outlines stand on the paths and beds of front yards, or on planted banks (WORK/ground_yards_plan.pkl, ground_lot_banks.pkl)."""
    import shapely

    bad, soil = np.zeros(len(boxes), bool), []
    f, b = WORK / "ground_yards_plan.pkl", WORK / "ground_lot_banks.pkl"
    if f.exists():
        soil += [y["poly"] for y in pickle.loads(f.read_bytes())["faces"]]
    if b.exists():
        soil += [q[0] for q in pickle.loads(b.read_bytes())]
    if soil and len(boxes):
        i, k = shapely.STRtree(soil).query(boxes, predicate="intersects")
        a = np.bincount(i, shapely.area(shapely.intersection(np.array(boxes, object)[i], np.array(soil, object)[k])), len(boxes))
        bad = a > .3
    return bad


def lots(others=(), crowd=()) -> Props:
    """Cars in the bays of the parking lots (WORK/lots.json). `others`: rows of the cars that stand in the streets, `crowd`: (x, z) of trees, posts and all else."""
    import shapely

    import items_ground
    P, stat = Props(), defaultdict(int)
    f = WORK / "lots.json"
    if not f.exists():
        log("no lots.json, no cars in the lots")
        return P
    high = WORK / "ground_drops.pkl"                                                    # the walls between levels, those of the yards are in the other file
    walls = list(pickle.loads((WORK / "ground_walls.pkl").read_bytes())) + (pickle.loads(high.read_bytes())["runs"] if high.exists() else [])
    walls = shapely.STRtree([shapely.LineString(w["p"]) for w in walls if len(w["p"]) > 1])
    street = shapely.STRtree([outline(r[0], r[2], r[3], r[5]) for r in others] or [shapely.Point(1e9, 1e9)])
    posts = shapely.STRtree(shapely.points(np.array(crowd if len(crowd) else [[1e9, 1e9]], float)))
    ok = [items_ground.NAMES.index(n) for n in ("asphalt", "paved", "path")]
    cars = []
    for lot in json.loads(f.read_text()):
        lk = (lot["osm"], lot["part"])
        back = .06 + .40 * rnd("lot back", *lk) ** 2                                   # share that backed in: every lot has its habits
        for i, (x, z, h, w, d, row, taken) in enumerate(lot["bays"]):
            if taken >= lot["full"]:
                continue
            key = ("lot", *lk, i)
            k = int(np.searchsorted(CUM, rnd("body", *key)))
            L0, W0, _ = BODY[k]
            f, r = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
            # people stop at the wheel stop or a little before it, seldom in the middle and never quite straight
            head = d / 2 - .1 - .7 * rnd("along", *key) ** 1.7
            off = (rnd("off", *key) + rnd("off2", *key) - 1) * min(.26, (w - W0) / 2 - .16)
            yaw = (rnd("yaw", *key) + rnd("yaw2", *key) + rnd("yaw3", *key) - 1.5) * .055
            c = np.array([x, z]) + f * (head - L0 / 2) + r * off
            behind = rnd("back", *key) < back
            a = h + yaw + (np.pi if behind else 0)
            cars.append((c, a, k, key, behind))
    q = np.array([c[0] for c in cars])
    F = np.array([[np.sin(c[1]), np.cos(c[1])] for c in cars])
    R = np.c_[F[:, 1], -F[:, 0]]
    S = np.array([BODY[c[2]][:2] for c in cars])
    # the ground under it: nine points for what it is and how high, four of them under the wheels
    uv = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    pt = np.array([q + F * (S[:, :1] / 2 * a) + R * (S[:, 1:] / 2 * b) for a, b in uv])
    soil = np.isin(items_ground.code(pt.reshape(-1, 2)), ok).reshape(9, -1).all(0)
    wh = np.array([q + F * (S[:, :1] * .3 * a) + R * (S[:, 1:] * .42 * b) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
    ys = ground(wh.reshape(-1, 2)).reshape(4, -1)
    under = ground(pt.reshape(-1, 2)).reshape(9, -1)
    curb = masks().curb(pt[:, :, 0].ravel(), pt[:, :, 1].ravel()).reshape(9, -1).max(0)
    boxes, last = [outline(*c[0], c[1], c[2]) for c in cars], []
    dead, beds = np.zeros(len(cars), bool), on_beds(boxes)
    tree = shapely.STRtree(boxes)
    for n, (c, a, k, key, behind) in enumerate(cars):
        L0, W0, _ = BODY[k]
        y = ys[:, n]
        pitch = -float(np.arctan2(y[:2].mean() - y[2:].mean(), L0 * .6))
        roll = float(np.arctan2(y[[0, 2]].mean() - y[[1, 3]].mean(), W0 * .84))
        warp = abs(y[0] - y[1] - y[2] + y[3]) / 4
        plane = np.array([y.mean() + (y[:2].mean() - y[2:].mean()) / (L0 * .6) * L0 / 2 * i + (y[[0, 2]].mean() - y[[1, 3]].mean()) / (W0 * .84) * W0 / 2 * j for i, j in uv])
        why = ("on a kerb or in the street" if curb[n] > -.05 else "ground is something else" if not soil[n] or beds[n]
               else "tree or post" if len(posts.query(boxes[n].buffer(.35), predicate="intersects"))
               else "wall" if len(walls.query(boxes[n].buffer(.08), predicate="intersects"))
               else "ground not even" if warp > .05 or np.abs(under[:, n] - plane).max() > .14 or abs(pitch) > .16 or abs(roll) > .16
               else "car in the street" if len(street.query(boxes[n].buffer(.25), predicate="intersects"))
               else "car beside it" if any(j < n and not dead[j] and boxes[j].distance(boxes[n]) < .12 for j in tree.query(boxes[n].buffer(.2))) else "")
        if why:
            stat[why] += 1
            dead[n] = True
            continue
        col = 0xF0F1EF if k == 7 and rnd("van", *key) < .7 else _paint(rnd("paint", *key))
        for again in range(3):
            if col not in last[-2:] or k == 7:
                break
            col = _paint(rnd("paint", again, *key))
        last.append(col)
        stat["backed in"] += behind
        P.add("parked_car", c[0], float(y.mean()), c[1], a, 1, k, col, round(pitch, 4), round(roll, 4))
    log("cars in lots", len(P.rows["parked_car"]), "of", len(cars), dict(stat))
    return P


def merge_lots(out):
    """The cars of the lots into the tile files as they are, without a new run of everything else."""
    d, mine = OUT / "props", WORK / "streets" / "lot_cars.json"
    old = json.loads(mine.read_text()) if mine.exists() else {}
    T, street, crowd = {}, [], []
    for f in sorted(d.glob("*.json")):
        T[f.stem] = t = json.loads(f.read_text())
        gone = {json.dumps(r) for r in old.get(f.stem, ())}
        if gone and "parked_car" in t:
            t["parked_car"] = [r for r in t["parked_car"] if json.dumps(r) not in gone]
        i, j = map(int, f.stem.split("_"))
        street += [[r[0] + i * TILE, r[1], r[2] + j * TILE, *r[3:]] for r in t.get("parked_car", ())]
        crowd += [(r[0] + i * TILE, r[2] + j * TILE) for k, rows in t.items() if k != "parked_car" for r in rows]
    new = {k: v["parked_car"] for k, v in lots(street, crowd).tiles().items()}
    out.mkdir(parents=True, exist_ok=True)
    for k in sorted(set(new) | set(old)):
        t = T.setdefault(k, {})
        t["parked_car"] = t.get("parked_car", []) + new.get(k, [])
        (out / f"{k}.new").write_text(json.dumps(t, separators=(",", ":")))
        (out / f"{k}.new").replace(out / f"{k}.json")
    if out == d:
        mine.write_text(json.dumps(new, separators=(",", ":")))
    log("tiles written", len(set(new) | set(old)), "to", out, "street cars", len(street))


def anew(out):
    """All cars and scooters again, into the tile files as they are."""
    from streets import gather
    from streets_signals import run as signals
    kinds, src = ("parked_car", "scooter"), OUT / "props"
    T, n, same, other = gather(signals()).tiles(), defaultdict(int), 0, 0
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.json")):
        t, new = json.loads(f.read_text()), T.get(f.stem, {})
        for k in set(t) | set(new):
            if k in kinds:
                n[k, "before"] += len(t.get(k, ()))
                n[k, "now"] += len(new.get(k, ()))
                t.pop(k, None)
                if new.get(k):
                    t[k] = new[k]
            else:
                a, b = ({json.dumps(r) for r in q.get(k, ())} for q in (t, new))
                same, other = same + len(a & b), other + len(a ^ b)
        (out / f"{f.stem}.new").write_text(json.dumps(t, separators=(",", ":")))
        (out / f"{f.stem}.new").replace(out / f"{f.stem}.json")
    log("cars", dict(n), "written to", out, "| everything else: rows as in the files", same, "different", other)


def _paint(u):
    return PAINT[int(np.searchsorted(PC, u))][0]


if __name__ == "__main__":
    from pathlib import Path
    if sys.argv[1:2] not in (["lots"], ["all"]):
        sys.exit(__doc__)
    np.seterr(all="ignore")
    (anew if sys.argv[1] == "all" else merge_lots)(Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else OUT / "props")

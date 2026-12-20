"""Everything small on the sidewalk: meters, hydrants, shelters, benches, bins, racks, boxes, bike share, delineators."""
from __future__ import annotations

import pickle
import re
from collections import defaultdict

import numpy as np
import shapely

import ground_ramps
from common import WORK
from streets_base import Props, base, ground, in_core, layer, log, masks, off_ramps, on_sidewalk, rnd, signs, to_road, tree_of, xz
from streets_data import norm_name, osm, right_of
from streets_signs import nearest_edge

CAP = {"Grey": 0, "Yellow": 1, "Red": 2, "Green": 3, "Blue": 4, "Black": 5, "Brown": 6}


class Room:
    """What is already on the sidewalk, so that new things keep a distance."""

    def __init__(self, solid):
        self.p = [(float(s[0]), float(s[1]), float(s[2])) for s in solid] + ground_ramps.taken()      # nothing stands on a kerb ramp
        self.g = defaultdict(list)
        for s in self.p:
            self.g[int(s[0] // 4), int(s[1] // 4)].append(s)

    def free(self, x, z, r):
        a, b = int(x // 4), int(z // 4)
        for i in range(a - 1, a + 2):
            for j in range(b - 1, b + 2):
                for u, v, w in self.g.get((i, j), ()):
                    if (u - x) ** 2 + (v - z) ** 2 < (r + w) ** 2:
                        return False
        return True

    def put(self, x, z, r):
        s = (float(x), float(z), float(r))
        self.p.append(s)
        self.g[int(x // 4), int(z // 4)].append(s)

    def slide(self, p, r, d, m, far=8.0):
        """Nearest free place along the curb to p, d metres behind it."""
        for ds in np.r_[0, np.repeat(np.arange(0.8, far, 0.8), 2) * np.tile([1, -1], len(np.arange(0.8, far, 0.8)))]:
            gx, gz = m.grad(*p)
            q, ok = on_sidewalk([[p[0] - gz * ds, p[1] + gx * ds]], d, 4)
            if ok[0] and m.bdist(*q[0]) > min(r, 0.5) and self.free(*q[0], r):
                return q[0]
        return None


def nodes(**kv):
    out = [n for n in osm()["node"] if all(n["t"].get(k) == v for k, v in kv.items())]
    q = np.array([[n["x"], n["z"]] for n in out]).reshape(-1, 2)
    k = in_core(q)
    return [n for n, a in zip(out, k) if a], q[k]


def deg(t):
    v = t.get("direction")
    try:
        return np.radians(float(v))
    except (TypeError, ValueError):
        c = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
        return np.radians(c.index(v) * 22.5) if v in c else None


def run(solid: list) -> tuple[Props, Room, list]:
    """Returns the props, the occupied places, and the curb stretches where nobody may park: (x, z, radius)."""
    P, stat, m = Props(), defaultdict(int), masks()
    room, nopark = Room(solid), []

    def add(kind, p, h, *a, r=0.3, scale=1.0, variant=0, walk=True):
        P.add(kind, p[0], float(ground([p], walk)[0]), p[1], h, scale, variant, *a)
        room.put(*p, r)
        stat[kind] += 1

    # ---- hydrants first: they are law
    hyd, hq = nodes(emergency="fire_hydrant")
    have = []
    for n, p in zip(hyd, hq):
        t = n["t"]
        if t.get("fire_hydrant:type") in ("wall", "pipe") or m.in_building(*p):
            continue
        q = p
        if m.curb(*p) > -0.5:
            w, ok = on_sidewalk([p], 0.6, 4)
            if not ok[0]:
                continue
            q = w[0]
        q = off_ramps([q])[0]
        col = (t.get("colour") or "").lower()
        hi = "red" in col or "blue" in col or "black" in col or "AWSS" in str(t)
        have.append(q)
        y = float(ground([q])[0])
        zone = 0 if y < 42 else 1 if y < 92 else 2
        if "red" in col:
            zone = 1
        elif "blue" in col:
            zone = 0
        elif "black" in col:
            zone = 2
        add("hydrant_awss" if hi else "hydrant", q, float(to_road([q])[0]), variant=zone if hi else 0)
        stat["hydrants from OSM"] += 1
    # OSM has some of them; every junction in the city has one within reach
    g, _ = base()
    seen = set()
    aps = defaultdict(list)
    for a in g.approaches:
        if a.edge.level == 0 and a.edge.onroad and a.edge.cls not in ("service", "busway", "motorway", "motorway_link"):
            aps[a.cluster].append(a)
    for c, al in sorted(aps.items(), key=lambda t: t[0]):
        ctr = (g.clusters[c]["x"], g.clusters[c]["z"])
        if len(al) < 3 or not in_core([ctr])[0] or c in seen:
            continue
        n_near = sum(np.hypot(p[0] - ctr[0], p[1] - ctr[1]) < 38 for p in have)
        want = 1 + (rnd("awss", c) < 0.30)
        for i, a in enumerate(sorted(al, key=lambda a: rnd("hy", c, a.id))[:4]):
            if n_near >= want:
                break
            q = room.slide(a.pos(2.5 + 3 * rnd(a.id), a.half[1] + 0.5), 0.35, 0.6, m)
            if q is None or min((np.hypot(p[0] - q[0], p[1] - q[1]) for p in have), default=99) < 25:
                continue
            y = float(ground([q])[0])
            hi = n_near >= 1 or rnd("hi", a.id) < 0.22
            add("hydrant_awss" if hi else "hydrant", q, float(to_road([q])[0]), variant=(0 if y < 42 else 1 if y < 92 else 2) if hi else 0)
            have.append(q)
            n_near += 1
            stat["hydrants by rule"] += 1
    nopark += [(*p, 4.6) for p in have]

    # ---- parking meters, at their surveyed places
    stations = defaultdict(list)
    for r, p in zip(layer("meters"), xz(layer("meters"))):
        if r["on_offstreet_type"] != "ON" or r["active_meter_flag"] not in ("M", "P", "T") or not in_core([p])[0]:
            continue
        if r["meter_type"] == "MS":
            stations[r.get("ms_pay_station_id") or r["blockface_id"]].append(p)
            continue
        w, ok = on_sidewalk([p], 0.45, 3)
        if not ok[0] or not room.free(*w[0], 0.12):
            stat["meters without a place"] += 1
            continue
        add("meter", w[0], float(to_road(w)[0]), variant=CAP.get(r["cap_color"], 0), r=0.12)
    for k, ps in stations.items():
        ps = np.array(ps)
        c = ps[np.hypot(*(ps - ps.mean(0)).T).argmin()]
        q = room.slide(c, 0.3, 0.55, m)
        if q is not None:
            add("paystation", q, float(to_road([q])[0]))

    # ---- bus stops
    for r, p in zip(layer("muni_stops"), xz(layer("muni_stops"))):
        if not in_core([p])[0]:
            continue
        if m.curb(*p) < -40:
            continue
        w, ok = on_sidewalk([p], 0.6, 11)
        if not ok[0]:
            stat["stops without a place"] += 1
            continue
        p = w[0]
        h = float(to_road([p])[0])
        nopark.append((*p, 15.0 if r.get("serviceplanningstoptype") == "BZ" else 7.0))
        if r.get("shelter") == "1":
            t = np.array([np.cos(h), -np.sin(h)])
            back = np.array([np.sin(h), np.cos(h)])
            done = False
            for ds in (0, 3, -3, 6, -6, 9, -9):
                for d, v in ((2.3, 0), (1.6, 2)):
                    c = p + t * ds - back * (d - 0.6)
                    half = 2.15 if v == 0 else 1.45
                    cor = np.array([c + t * a + back * b for a in (-half, 0, half) for b in (-0.75, 0.75)])
                    if (m.curb(cor[:, 0], cor[:, 1]) < -0.35).all() and (m.bdist(cor[:, 0], cor[:, 1]) > 0.35).all() and all(room.free(*k, 0.3) for k in cor):
                        add("bus_shelter", c, h, r=0.4, variant=v if v else int(rnd(p[0]) < 0.25))
                        for k in cor:
                            room.put(*k, 0.4)
                        done = True
                        break
                if done:
                    break
            stat["shelters without a place"] += not done
        q = room.slide(p, 0.12, 0.55, m, 5)
        if q is not None:
            add("bus_stop_pole", q, h, r=0.12)

    # ---- things OSM maps one by one
    for kv, kind, d, r in (({"amenity": "post_box"}, "mailbox", 0.75, 0.4), ({"amenity": "waste_basket"}, "bin", 0.75, 0.35),
                           ({"emergency": "fire_alarm_box"}, "fire_alarm_box", 0.6, 0.2), ({"advertising": "column"}, "ad_column", 1.4, 0.8),
                           ({"amenity": "bench"}, "bench", 1.2, 0.7), ({"man_made": "flagpole"}, "flagpole", 1.0, 0.2), ({"barrier": "bollard"}, "bollard", 0.5, 0.15)):
        ns, q = nodes(**kv)
        for n, p in zip(ns, q):
            t = n["t"]
            if m.in_building(*p) or t.get("level", "0") not in ("0", "1") and kind == "bench":
                stat[f"{kind} indoors"] += 1
                continue
            s = float(m.curb(*p))
            if s > -d * 0.8:
                if s > 3.5 and kind != "bollard":
                    continue
                w = room.slide(p, r, d, m, 6)
                if w is None:
                    continue
                p = w
            elif not room.free(*p, r):
                continue
            h = deg(t)
            if h is None:
                h = float(to_road([p])[0]) if s > -7 else rnd(p[0], p[1]) * 6.28
            v = 0
            sc = 1.0
            if kind == "bin":
                v = int("bigbelly" in str(t).lower() or rnd("bb", p[0]) < 0.18)
            if kind == "flagpole":
                v = 1 if "rainbow" in str(t).lower() or "pride" in str(t).lower() else 0
                try:
                    sc = float(np.clip(float(re.match(r"[\d.]+", t.get("height", "9")).group(0)) / 9, 0.6, 2.6))
                except AttributeError:
                    sc = 1.0
            add(kind, p, h, r=r, variant=v, scale=sc)
    # the rainbow flag of the Castro, on Harvey Milk Plaza
    rb = np.array([-1801.0, -1888.0])
    if not any(np.hypot(r[0] - rb[0], r[2] - rb[1]) < 40 and r[5] == 1 for r in P.rows["flagpole"]):
        w, ok = on_sidewalk([rb], 2.5, 15)
        if ok[0]:
            add("flagpole", w[0], 0.7, scale=2.3, variant=1)
        stat["rainbow flag added"] = int(ok[0])

    # ---- bike racks from the city's inventory, then OSM
    racks = [r["p"] for r in signs() if r.get("sign_category") == "BIKE RACK" and -5 < r["sd"] < 2.4 and in_core([r["p"]])[0]]
    for p in racks:
        q = room.slide(p, 0.35, 0.7, m, 4)
        if q is None:
            stat["racks without a place"] += 1
            continue
        u = rnd("rack", q[0], q[1])
        # racks stand along the curb, or across it on wide sidewalks
        h = float(to_road([q])[0])
        add("bike_rack", q, h, r=0.4, variant=2 if u < 0.30 else 1 if u > 0.95 else 0)

    # ---- downtown corners: news racks
    for a in g.approaches:
        if a.edge.level or a.edge.cls == "service" or not a.edge.onroad or a.edge.rank > 4:
            continue
        p = a.pos(9, a.half[1] + 0.5)
        x, z = p
        if not (x > 480 and z > 300 and z - x > -700) or rnd("news", a.id) > 0.30 or not in_core([p])[0]:
            continue
        q = room.slide(p, 1.0, 0.75, m)
        if q is not None and m.bdist(*q) > 2.2:
            add("news_rack", q, float(to_road([q])[0]) + np.pi, r=1.0, variant=int(rnd("nr", a.id) < 0.25))

    # ---- bike share stations, in the parking lane or on the sidewalk along the curb
    st = [(n["t"], np.array([n["x"], n["z"]])) for n in osm()["node"] if n["t"].get("amenity") == "bicycle_rental" and "Bay Wheels" in str(n["t"])]
    st += [(w["t"], w["p"].mean(0)) for w in osm()["other"] if w["t"].get("amenity") == "bicycle_rental" and "Bay Wheels" in str(w["t"])]
    done = []
    for t, p in st:
        if not in_core([p])[0] or m.in_building(*p) or any(np.hypot(*(p - d)) < 12 for d in done):
            continue
        done.append(p)
        n = min(int(re.match(r"\d+", t.get("capacity", "15")).group(0)), 31)
        s = float(m.curb(*p))
        if abs(s) > 8:
            continue
        gx, gz = m.grad(*p)
        road = s > -0.6
        c = p - np.array([gx, gz]) * (s - (1.15 if road else -1.5))
        tg = np.array([-gz, gx])
        h = float(np.arctan2(gx, gz))
        k = 0
        for i in range(-(n // 2), n - n // 2):
            q = c + tg * (i * 0.75)
            sq = float(m.curb(*q))
            if road and not 0.9 < sq < 1.6 or not road and not -2.2 < sq < -1.1 or not room.free(*q, 0.3):
                continue
            u = rnd(q[0], q[1], "bs")
            P.add("bikeshare", q[0], float(ground([q])[0]), q[1], h + np.pi, 1, 2 if i == -(n // 2) else 0 if u < 0.6 else 1)
            room.put(*q, 0.35)
            k += 1
        stat["bikeshare docks"] += k
        if road:
            nopark.append((*c, n * 0.375 + 1.5))

    # ---- parklets
    for w in osm()["other"]:
        if w["t"].get("leisure") in ("parklet", "outdoor_seating") and len(w["p"]) > 3:
            c = w["p"][:-1].mean(0)
            s = float(m.curb(*c))
            if not in_core([c])[0] or not 0.2 < s < 2.6:
                continue
            gx, gz = m.grad(*c)
            q = c - np.array([gx, gz]) * (s - 1.0)
            P.add("parklet", q[0], float(ground([q])[0]), q[1], float(np.arctan2(gx, gz)), 1, 0)
            nopark.append((*q, 4.2))
            stat["parklet"] += 1

    # ---- subway entrances, toilets
    f = WORK / "ground_wells.pkl"                                          # sunken places with stairs of their own (ground_wells.py)
    wells = pickle.loads(f.read_bytes())["under"] if f.exists() else []
    for n, p in zip(*nodes(railway="subway_entrance")):
        if m.in_building(*p) or m.curb(*p) > -1.2 or n["t"].get("level", "0") not in ("0", "-1;0", "0;-1"):
            continue
        h = float(to_road([p])[0]) + np.pi / 2
        # the opening runs along the curb; keep the whole box off the road and out of the walls
        for hh in (h, h + np.pi):
            f, sd = np.array([np.sin(hh), np.cos(hh)]), np.array([np.cos(hh), -np.sin(hh)])
            c = p - f * 4.5
            cor = np.array([c + f * a + sd * b for a in (-4.5, 0, 4.5) for b in (-1.5, 1.5)])
            if any(shapely.MultiPoint(cor).convex_hull.intersects(u) for u in wells):
                break
            if (m.curb(cor[:, 0], cor[:, 1]) < -0.4).all() and (m.bdist(cor[:, 0], cor[:, 1]) > 0.2).all():
                add("subway_entrance", c, hh, r=1.5)
                for k in cor:
                    room.put(*k, 1.0)
                break
        else:
            stat["subway entrances without room"] += 1
    for w in [*osm()["other"], *[{"t": n["t"], "p": np.array([[n["x"], n["z"]]])} for n in osm()["node"] if n["t"].get("amenity") == "toilets"]]:
        t = w["t"]
        if t.get("amenity") == "toilets" and ("JCDecaux" in str(t) or "Pit Stop" in str(t) or t.get("toilets:position") or len(w["p"]) > 3):
            c = w["p"].mean(0)
            if in_core([c])[0] and -6 < m.curb(*c) < -1.2 and m.bdist(*c) > 1.6:
                add("street_toilet", c, float(to_road([c])[0]), r=1.8)

    # ---- posts along separated bikeways
    for e in g.edges:
        if e.level or not e.onroad:
            continue
        for ln in e.lanes:
            if ln.kind != "bike":
                continue
            side = 1 if ln.offset > e.shift else -1
            if e.bike.get(side) != "track":
                continue
            inner = ln.offset - side * (ln.width / 2 + 0.05)
            a, b = e.trim[0] + 2, e.line.len - e.trim[1] - 2
            for s in np.arange(a, b, 6.0 if side in e.parking else 4.0):
                q = e.at(np.array([s]), np.array([inner]))[0]
                if in_core([q])[0] and m.curb(*q) > 0.8:
                    P.add("delineator", q[0], float(ground([q])[0]), q[1], 0, 1, 0)
                    stat["delineator"] += 1
    log("furniture", dict(stat))
    return P, room, nopark

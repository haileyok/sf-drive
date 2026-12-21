"""Stop signs (every row of the city's layer), street name blades and the other signs of the inventory."""
from __future__ import annotations

import re
from collections import defaultdict
from functools import cache

import numpy as np

from streets_base import (Props, base, compass, ground, in_core, layer, log, masks, nearest_walk, off_ramps, on_sidewalk, rnd, signs, to_road, tree_of, xz)
from streets_data import norm_name, right_of

COMPASS = {"NB": 0, "EB": 90, "SB": 180, "WB": 270}
SIDE = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
ORD = {"NE": (1, 1), "NW": (-1, 1), "SE": (1, -1), "SW": (-1, -1)}


def _stand(rec, a, q0):
    """Settle the sign at q0 on the sidewalk, facing the traffic of approach a."""
    w, ok = on_sidewalk([q0], 0.6, 7.0)
    if not ok[0]:
        near = nearest_walk(q0, 8.0)
        w, ok = ([near], [True]) if near is not None else (w, ok)
    rec["p"], rec["ok"], rec["face"] = (w[0] if ok[0] else q0), bool(ok[0]), a.heading + np.pi


def _loose(rec, inv, it, used):
    """A row for a leg that OSM closed to cars, or at a bend or a driveway, where the graph has no approach: on the right-hand
    corner before the junction, for traffic that runs in the row's direction along the local street grid."""
    p, want = rec["node"], rec["row"].get("st_facing")
    e = nearest_edge(p, None, 30)
    deg = np.radians(COMPASS.get(want, 0) - 11)
    if e is not None:
        s = float(np.clip(e.line.project(p)[0][0], 0, e.line.len))
        t = e.line.tan(s, 5)
        h = np.arctan2(t[0], t[1]) + np.arange(4) * np.pi / 2
        c = np.radians(COMPASS.get(want, 0) - 22)
        deg = h[np.abs((h - c + np.pi) % (2 * np.pi) - np.pi).argmin()]
    v = np.array([np.sin(deg), np.cos(deg)])
    q = p - v * 8 + right_of(v) * 6.5
    near = [i for i in it.query_ball_point(q, 14) if i not in used and inv[i]["dir"] == want and -4 < inv[i]["sd"] < 1.6]
    if near:
        i = min(near, key=lambda i: np.hypot(*(inv[i]["p"] - q)))
        used.add(i)
        q, rec["kind"], rec["post"] = inv[i]["p"], "inventory", inv[i].get("sign_support") or rec["post"]
    w = nearest_walk(q, 10.0)
    rec["p"], rec["ok"], rec["face"] = (q if w is None else w), w is not None, float(deg) + np.pi


def _assign(rows, q, cand, ends, inv, it):
    """City rows -> approaches, junction by junction. A row names a street and a direction of travel, and the two contradict each
    other at times (BROADWAY, NB). The sign inventory then settles it, and two rows never share an approach while one is free."""
    from scipy.optimize import linear_sum_assignment
    tr = tree_of(ends)
    seen = defaultdict(set)
    for i, a in enumerate(cand):
        seen[i] = {inv[k]["dir"] for k in it.query_ball_point(ends[i], 26)}
    by = defaultdict(list)
    for k, p in enumerate(q):
        by[tuple(p.round(1))].append(k)
    out = {}
    for ks in by.values():
        p = q[ks[0]]
        ids = tr.query_ball_point(p, 34)
        if not ids:
            continue
        C = np.full((len(ks), 2 * len(ids)), 1e3)
        for r, k in enumerate(ks):
            want, name = rows[k].get("st_facing"), norm_name(rows[k].get("street"))
            for c, i in enumerate(ids):
                a = cand[i]
                off = abs((np.degrees(a.heading) + 22 - COMPASS[want] + 180) % 360 - 180) if want in COMPASS else 60
                nm = norm_name(a.edge.name) == name
                if off > (100 if nm else 46):
                    continue
                cost = np.hypot(*(ends[i] - p)) + (0 if nm else 14) + off * .22 + (8 if a.edge.cls == "service" and not nm else 0)
                cost -= 16 if want in seen[i] and off < 50 else 0
                cost += 0 if a.inbound else 8 if nm else 30          # OSM says one-way the other way: the sign may stand there all the same
                C[r, c] = cost
                C[r, c + len(ids)] = cost + 40          # a second sign on the same approach
        for r, c in zip(*linear_sum_assignment(C)):
            if C[r, c] < 100:
                out[ks[r]] = ids[c % len(ids)]
    return out


@cache
def stops() -> list[dict]:
    """Every stop sign: {row, a: approach or None, p, face, post: support, source}.

    source 'city': a row of the city's stop sign layer, matched to an approach. 'inventory': a live STOP plate of the sign
    inventory that the layer lacks. 'second plate': the inventory has another one for the same traffic, often on the left side.
    """
    from streets_signals import signal_sites
    g, _ = base()
    rows = [r for r in layer("stop_signs") if r["g"] is not None]
    q = xz(rows)
    rows = [r for r, k in zip(rows, in_core(q, 30)) if k]
    q = xz(rows)
    cand = [a for a in g.approaches if a.edge.level == 0]
    ends = np.array([g.node[a.edge.b if a.end else a.edge.a] for a in cand])
    inv = [r for r in signs() if r["code"] == "R1-1"]
    it = tree_of([r["p"] for r in inv])
    aw = tree_of([r["p"] for r in signs() if r["code"] == "R1-3P"])
    own = _assign(rows, q, cand, ends, inv, it)
    out, taken, used = [], defaultdict(int), set()

    def put(rec, a, p):
        k = taken[id(a)]
        taken[id(a)] += 1
        lf, rt = a.half
        q0 = a.pos(-0.6, rt + 0.6) if k == 0 else a.pos(-0.6, -(lf + 0.6))
        c = compass(a.heading)
        near = [i for i in it.query_ball_point(a.pos(0), 26) if i not in used and inv[i]["dir"] in (c, rec["row"].get("st_facing"))]
        if near:
            i = min(near, key=lambda i: np.hypot(*(inv[i]["p"] - q0)))
            used.add(i)
            s = inv[i]
            rec["post"] = s.get("sign_support") or rec["post"]
            # the inventory's own place, where it lies on the curb close to the stop line
            d = s["p"] - a.pos(0)
            if -4 < s["sd"] < 1.6 and abs(d @ a.dir) < 5 and (d @ a.right > 0) == (k == 0):
                q0, rec["kind"] = s["p"], "inventory"
        _stand(rec, a, q0)
        rec.update(a=a, second=k, allway=bool(aw.query_ball_point(p, 16)))

    for k, (r, p) in enumerate(zip(rows, q)):
        rec = {"row": r, "node": p, "a": None, "kind": "computed", "post": "2IN IRON POST", "source": "city"}
        if k in own:
            put(rec, cand[own[k]], p)
        else:
            _loose(rec, inv, it, used)
            rec["allway"] = False
        out.append(rec)
    # plates of the inventory that no row explains
    lit = {id(a) for s in signal_sites() for a in s["aps"]}
    pos = tree_of([a.pos(0) for a in cand])
    first = {id(s["a"]): s for s in out if s["a"] is not None}
    for i, s in enumerate(inv):
        if i in used or s["dir"] not in COMPASS or not in_core([s["p"]], 30)[0]:
            continue
        best = None
        for j in pos.query_ball_point(s["p"], 22):
            a = cand[j]
            off = abs((np.degrees(a.heading) + 22 - COMPASS[s["dir"]] + 180) % 360 - 180)
            if not a.inbound or off > 50:
                continue
            d = s["p"] - a.pos(0)
            cost = abs(d @ a.dir) + max(abs(d @ a.right) - a.edge.width / 2, 0) + off * .1
            if best is None or cost < best[0]:
                best = (cost, a)
        if best is None or best[0] > 16 or id(best[1]) in lit:
            continue
        a = best[1]
        rec = {"row": s, "node": ends[cand.index(a)], "a": None, "kind": "inventory", "post": s.get("sign_support") or "2IN IRON POST"}
        if id(a) in first:
            if not -4 < s["sd"] < 1.6 or np.hypot(*(first[id(a)]["p"] - s["p"])) < 3 or taken[id(a)] > 1:
                continue
            taken[id(a)] += 1
            _stand(rec, a, s["p"])
            rec.update(a=a, second=1, allway=first[id(a)]["allway"], source="second plate")
        else:
            rec["source"] = "inventory"
            rec["row"] = {**s, "st_facing": s["dir"]}
            put(rec, a, s["p"])
            first[id(a)] = rec
        out.append(rec)
    # all-way without a plaque in the inventory: when every approach of the junction has a sign
    by = defaultdict(set)
    for s in out:
        if s["a"] is not None:
            by[s["a"].cluster].add(id(s["a"]))
    n_in = defaultdict(int)
    for a in cand:
        if a.inbound and a.edge.cls != "service":
            n_in[a.cluster] += 1
    for s in out:
        if s["a"] is not None and len(by[s["a"].cluster]) >= max(n_in[s["a"].cluster], 3):
            s["allway"] = True
    return out


# legend -> plate variant (docs/PROPS.md), most specific first
RULES = [
    (r"^ALL WAY", 1), (r"^YIELD", 2), (r"^ONE WAY \(RA\)", 3), (r"^ONE WAY \(LA\)", 4), (r"^DO NOT ENTER", 5),
    (r"NO RIGHT TURN \(SYM\) ON RED|NO TURN ON RED", 10), (r"NO LEFT TURN \(SYM\) ON RED", 11), (r"NO LEFT TURN ?\(SYM\)/NO U", 8), (r"^NO LEFT TURN", 6),
    (r"^NO RIGHT TURN", 7), (r"^NO U TURN", 9), (r"^SPEED LIMIT 15", 12), (r"^SPEED LIMIT 20", 13), (r"^SPEED LIMIT 25", 14),
    (r"^SPEED LIMIT 30", 15), (r"^SPEED LIMIT 35", 16), (r"SCHOOL/SPEED LIMIT 15", 36), (r"^NPRK ANY TIME(?! VEH)", 17),
    (r"TANSAT|^TANS|^TANP|TOW", 18), (r"STCL", 19), (r"HR PRK", 20), (r"H/C ?\(?SYM|\(H/C", 21), (r"PLO |PLO$|LOADING", 22), (r"PARK AT 90", 23),
    (r"^PEDESTRIAN|^YIELD HERE TO PED|STATE LAW YIELD", 24), (r"^SCHOOL", 25), (r"STOP AHEAD", 26), (r"^KEEP RIGHT", 27), (r"RIGHT LANE MUST", 28),
    (r"LEFT LANE MUST", 29), (r"BUSE?S|TAXI|MUNI ONLY|TRANSIT", 30), (r"BIKE WAYFINDING|BIKE ROUTE", 31), (r"^DEAD END", 32), (r"SPEED HUMP|SPEED BUMP", 33),
    (r"TURNING VEHICLES", 35), (r"49 MILE", 37), (r"^EXCEPT BIKE|^EXC BICYCLES", 38), (r"^\(45 ", 39), (r'^"P"|^PAY HERE', 40), (r"NO TRUCKS", 41),
    (r"^NPRK|^NO DBL|^MOTORCYCLE PRK", 18),
]
SIZE = {0: .76, 1: .15, 2: .66, 3: .30, 4: .30, 5: .76, 6: .61, 7: .61, 8: .61, 9: .61, 10: .76, 11: .76, 12: .76, 13: .76, 14: .76, 15: .76, 16: .76,
        17: .46, 18: .46, 19: .46, 20: .46, 21: .46, 22: .53, 23: .46, 24: 1.08, 25: .76, 26: 1.08, 27: .76, 28: .76, 29: .76, 30: .91, 31: .46, 32: 1.08,
        33: 1.08, 34: .61, 35: .76, 36: 1.14, 37: .61, 38: .30, 39: .30, 40: .46, 41: .61, 42: .61, 43: 1.08}
CURBSIDE = {17, 18, 19, 20, 21, 22, 23, 40}


def variant(r) -> int | None:
    lg, cls = (r.get("legend") or "").upper(), r.get("sign_class")
    for pat, v in RULES:
        if re.search(pat, lg):
            return v
    if cls == "REG" and re.match(r"R", r["code"]):
        return 42
    if cls == "WARNING" and r["code"].startswith("W"):
        return 43
    return None


def _edge_index():
    g, _ = base()
    es = [e for e in g.edges if e.level == 0 and e.onroad and e.cls != "service"]
    pts, own = [], []
    for e in es:
        s = np.arange(1.0, max(e.line.len, 1.1), 4.0)
        pts.append(e.line.at(s))
        own += [(e, float(k)) for k in s]
    return tree_of(np.concatenate(pts)), own


edge_index = cache(_edge_index)


def nearest_edge(p, name=None, maxd=30):
    tr, own = edge_index()
    d, k = tr.query(p, k=12, distance_upper_bound=maxd)
    first = None
    for dd, kk in zip(d, k):
        if not np.isfinite(dd):
            break
        e = own[kk][0]
        first = first or e
        if name is None or norm_name(e.name) == name:
            return e
    return first


def place(r) -> np.ndarray | None:
    """Sidewalk position of an inventory sign. Rows that the city left on the street centre go to the side it names."""
    p = r["p"]
    if -4 < r["sd"] < 2.6:
        w, ok = on_sidewalk([p], 0.55, 4.0)
        return w[0] if ok[0] else None
    if r["corner"]:
        v = np.array(ORD[r["corner"]], float) / 2 ** 0.5
        # SoMa: the city's compass is turned by 45 degrees there
        e = nearest_edge(p, None, 25)
        if e is None:
            return None
        t = e.line.tan(e.line.len / 2)
        deg = np.degrees(np.arctan2(t[0], t[1])) % 90
        if 30 < deg < 60:
            c, s = np.cos(np.radians(45)), np.sin(np.radians(45))
            v = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
        w, ok = on_sidewalk([p + v * 9], 0.6, 9.0)
        return w[0] if ok[0] else None
    if r["side"]:
        e = nearest_edge(p, None, 25)
        if e is None:
            return None
        s = float(e.line.project(p)[0][0])
        t = e.line.tan(s)
        c = compass(np.arctan2(*t))
        # which side of the edge has the asked compass point
        right = {"NB": "E", "EB": "S", "SB": "W", "WB": "N"}[c]
        left = {"NB": "W", "EB": "N", "SB": "E", "WB": "S"}[c]
        if r["side"] not in (left, right):
            return None
        off = e.shift + (e.width / 2 + 0.5) * (1 if r["side"] == right else -1)
        w, ok = on_sidewalk([e.at(np.array([s]), np.array([off]))[0]], 0.55, 4.0)
        return w[0] if ok[0] else None
    return None


def facing(r, p, v) -> float:
    """Heading of the printed face."""
    e = nearest_edge(p, None, 24)
    if v in CURBSIDE or not r["dir"]:
        road = float(to_road([p])[0])
        if e is None:
            return road
        # parking signs stand at an angle to the curb, turned towards the cars that come along it
        s = float(e.line.project(p)[0][0])
        t = e.line.tan(s)
        side = 1 if e.line.project(p)[1][0] > e.shift else -1
        go = t if (side == 1 or e.oneway) else -t
        h = np.arctan2(*(-go))
        d = (h - road + np.pi) % (2 * np.pi) - np.pi
        return road + d * 0.6
    # regulatory signs face the traffic they name
    best = None
    tr, own = edge_index()
    for k in tr.query_ball_point(p, 26):
        e, s = own[k]
        t = e.line.tan(s)
        for go in ((t,) if e.oneway else (t, -t)):
            h = np.arctan2(*go)
            if compass(h) == r["dir"]:
                d = np.hypot(*(e.line.at(s) - p))
                if best is None or d < best[0]:
                    best = (d, h)
    h = best[1] if best else np.radians(COMPASS[r["dir"]] - 9)
    return h + np.pi


def short(n: str) -> str:
    n = re.sub(r"\s+", " ", (n or "").upper().strip())
    n = re.sub(r"\b(STREET|ST)$", "", n).strip()
    for a, b in (("AVENUE", "AVE"), ("BOULEVARD", "BLVD"), ("PLACE", "PL"), ("TERRACE", "TER"), ("COURT", "CT"), ("LANE", "LN"), ("ALLEY", "ALY"),
                 ("DRIVE", "DR"), ("NORTH", "N"), ("SOUTH", "S")):
        n = re.sub(rf"\b{a}$", b, n)
    n = re.sub(r"\b0(\d)", r"\1", n)
    if n == "OFARRELL":
        n = "O'FARRELL"
    return n


def block_of(e) -> int:
    """Hundred block of an edge, from the address range of the city's centreline."""
    v = [int(float(e.city[k])) for k in ("lf_fadd", "rt_fadd") if e.city and e.city.get(k) and float(e.city[k]) > 0]
    return min(v) // 100 * 100 if v else 0


def run(poles: np.ndarray, sig_poles: list) -> tuple[Props, dict, dict]:
    """poles: light-pole positions that carry signs get a lamp later (returned as `carry`)."""
    g, _ = base()
    P, stat = Props(), defaultdict(int)
    posts = []                  # [x, z, y of the top, kind] for street blades
    carry = {"light": [], "muni": [], "wood": []}

    for s in stops():
        if s["a"] is None:
            stat["stop signs without an approach"] += 1
        p, h = s["p"], s["face"]
        if not in_core([p])[0]:
            continue
        p = off_ramps([p])[0]
        y = float(ground([p])[0])
        up = str(s["post"])
        f = np.array([np.sin(h), np.cos(h)])
        if up in ("LIGHT POLE", "MUNI POLE", "UTILITY POLE"):
            carry[{"LIGHT POLE": "light", "MUNI POLE": "muni", "UTILITY POLE": "wood"}[up]].append(p)
            off = 0.16 if up != "UTILITY POLE" else 0.19
            stat["stop signs on a pole that carries something else"] += 1
        else:
            P.add("sign_post", p[0], y, p[1], h, 1, 1)
            posts.append([*p, y, h])
            off = 0.045
        q = p + f * off
        P.add("sign", q[0], y + 2.55, q[1], h, 1, 0)
        stat["stop signs"] += 1
        stat[f"stop signs placed: {s['kind']}"] += 1
        stat["stop signs off the sidewalk"] += not s["ok"]
        if s["allway"]:
            P.add("sign", q[0], y + 2.07, q[1], h, 1, 1)
            stat["all-way plaques"] += 1

    # the rest of the inventory, grouped by what holds them
    stop_xy = tree_of([s["p"] for s in stops() if "p" in s])
    items = []
    for r in signs():
        if r["code"] == "R1-1" or r["code"].startswith(("D3-", "TYPE-", "G-L", "SOLAR", "BLUETOOTH")) or r.get("sign_category") == "BIKE RACK":
            continue
        v = variant(r)
        if v is None or v == 1:
            continue
        if not in_core([r["p"]])[0]:
            continue
        p = place(r)
        if p is None or not in_core([p])[0]:
            stat["signs without a place"] += 1
            continue
        items.append((p, v, r))
    log("inventory signs", len(items))
    pts = np.array([i[0] for i in items])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = tree_of(pts).query_pairs(0.9, output_type="ndarray")
    _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(pts), len(pts))), directed=False)
    grp = defaultdict(list)
    for k, it in zip(lab, items):
        grp[k].append(it)
    sig = tree_of([[r[0], r[2]] for r in sig_poles])
    st_post = tree_of([[q[0], q[1]] for q in posts])
    for its in grp.values():
        p = np.mean([i[0] for i in its], axis=0)
        sup = [i[2].get("sign_support") or "" for i in its]
        holder = max(sorted(set(sup)), key=lambda s: (sup.count(s), "POLE" in s))    # as many of each: the pole that stands there anyway (never by the order of a set, which changes from run to run)
        off, top = 0.045, 2.95
        d, k = sig.query(p)
        if holder in ("SIGNAL POLE", "OVERHEAD MAST ARM", "2 POST ALUMINUM", "LIGHT POLE") and d < (7 if "SIGNAL" in holder or "MAST" in holder else 1.5):
            p, off, top = np.array([sig_poles[k][0], sig_poles[k][2]]), 0.12, 2.9
        elif holder == "LIGHT POLE":
            p = off_ramps([p])[0]
            carry["light"].append(p)
            off, top = 0.16, 3.0
        elif holder in ("MUNI POLE", "MUNI LANDOR POLE 3\" X121\""):
            p = off_ramps([p])[0]
            carry["muni"].append(p)
            off, top = 0.16, 3.0
        elif holder == "UTILITY POLE":
            p = off_ramps([p])[0]
            carry["wood"].append(p)
            off, top = 0.19, 3.0
        elif len(posts) and st_post.query(p)[0] < 1.2:
            k = st_post.query(p)[1]
            p, top = np.array(posts[k][:2]), 1.9
        else:
            near = sig.query_ball_point(p, 3.0)
            p = off_ramps([p], [(sig_poles[i][0], sig_poles[i][2]) for i in near])[0]
            P.add("sign_post", p[0], float(ground([p])[0]), p[1], 0, 1, 0)
            stat["posts"] += 1
        y = float(ground([p])[0])
        # stack per facing direction
        faces = defaultdict(list)
        for _, v, r in its:
            h = facing(r, p, v)
            key = next((k for k in faces if abs((k - h + np.pi) % (2 * np.pi) - np.pi) < 0.5), h)
            faces[key].append(v)
        for h, vs in faces.items():
            yy = y + top
            seen = set()
            for v in sorted(vs, key=lambda v: (v in CURBSIDE, v in (38, 39), v)):
                if v in seen or yy - y < 1.5 + SIZE[v] / 2:
                    continue
                seen.add(v)
                yy -= SIZE[v] / 2
                P.add("sign", p[0] + np.sin(h) * off, yy, p[1] + np.cos(h) * off, h, 1, v)
                yy -= SIZE[v] / 2 + 0.03
                stat["other signs"] += 1
    _blades(P, stat, posts, sig_poles)
    return P, carry, stat


def _blades(P, stat, posts, sig_poles):
    """Street names: the inventory's blades on the nearest post, and two blades on one post where a junction has none."""
    g, _ = base()
    names = [r for r in signs() if r["code"] in ("D3-1", "D3-2") and in_core([r["p"]], 20)[0]]
    by_cl = defaultdict(list)
    for a in g.approaches:
        if a.edge.name and a.edge.level == 0:
            by_cl[a.cluster].append(a)
    cl = [c for c, aps in by_cl.items() if len({norm_name(a.edge.name) for a in aps}) >= 2]
    ctr = np.array([[g.clusters[c]["x"], g.clusters[c]["z"]] for c in cl])
    ct = tree_of(ctr)
    has = defaultdict(set)
    for r in names:
        d, i = ct.query(r["p"])
        if d < 34:
            has[cl[i]].add((r["code"], norm_name(r["legend"]), r["corner"], r["sign_support"]))
    pt = tree_of([p[:2] for p in posts])
    st = tree_of([[r[0], r[2]] for r in sig_poles])
    for c, (x, z) in zip(cl, ctr):
        if not in_core([[x, z]], 10)[0]:
            continue
        aps = by_cl[c]
        streets = {}
        for a in sorted(aps, key=lambda a: a.edge.rank):
            n = norm_name(a.edge.name)
            streets.setdefault(n, []).append(a)
        pair = list(streets.items())[:3]
        near = [i for i in pt.query_ball_point([x, z], 22)]
        spots = []
        # signalised junction: large blades on signal poles; elsewhere on the stop sign's post
        sg = [i for i in st.query_ball_point([x, z], 24)]
        if sg:
            sg.sort(key=lambda i: rnd("bl", c, i))
            for i in sg[:2]:
                spots.append((np.array([sig_poles[i][0], sig_poles[i][2]]), sig_poles[i][1], "signal"))
            stat["junctions with names on signal poles"] += 1
        elif near:
            near.sort(key=lambda i: rnd("bl", c, i))
            for i in near[:2 if len(near) > 2 else 1]:
                spots.append((np.array(posts[i][:2]), posts[i][2], "stop"))
            stat["junctions with names on stop posts"] += 1
        else:
            w, ok = on_sidewalk([[x, z] + right_of(np.array(aps[0].dir)) * (aps[0].half[1] + 1) - aps[0].dir * -6], 0.7, 12)
            if not ok[0]:
                stat["junctions without a name sign"] += 1
                continue
            w = off_ramps(w)
            y = float(ground(w)[0])
            P.add("sign_post", w[0][0], y, w[0][1], 0, 1, 1)
            spots.append((w[0], y, "own"))
            stat["junctions with names on their own post"] += 1
        for p, y, how in spots:
            for k, (n, aa) in enumerate(pair):
                a = aa[0]
                t = a.dir
                h = float(np.arctan2(t[1], -t[0]))                  # the face looks across the street it names
                yy = y + (3.42 + 0.21 * k if how != "signal" else 3.05 + 0.0 * k + (0.33 if k else 0) + (1.0 if False else 0))
                v = 1 if how == "signal" else 0
                q = p
                if how == "signal":                              # clamped to the side of the pole, reaching along its street
                    q = p + np.array([np.sin(h), np.cos(h)]) * 0.09
                P.add("street_blade", q[0], yy, q[1], h, 1, v, short(a.edge.name), block_of(a.edge))
                stat["street blades"] += 1


if __name__ == "__main__":
    import collections
    st = stops()
    log("stop rows", len(st), collections.Counter((s["a"] is not None, s["kind"]) for s in st))
    log("name differs", [(s["row"]["street"], s["row"]["x_street"], s["a"].edge.name) for s in st if s["a"] is not None and not s["named"]][:20])

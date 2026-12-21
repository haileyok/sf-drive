"""Building sites, street works, alleys, parking lots, parks, waterfront and rear yards: whole scenes of the things of docs/ITEMS.md.

items_place.py calls `run(P, near)` before it goes along the house fronts, so that everything else keeps clear of them. Street works and the boxes of
builders stand only in a stretch of the parking lane where no car stands, no garage opens, and no hydrant or bus stop needs the kerb: never in a lane
that traffic uses. All kinds, places and chances are picked by `rnd`, so a rebuild changes nothing that hasn't changed itself.
"""
import json
import pickle

import numpy as np
import shapely

import items_busy
import items_city
import items_corner
import items_courts
import items_fair
import items_ground
import items_over
import items_poi
import items_trades
import items_wheels
import items_hills
from common import OUT, WORK
from items_rnd import rnd
from streets_base import base, masks, tree_of
from streets_base import ground as on_ground
from streets_data import right_of

FLAT = {"commercial_old", "office_mid", "storefront", "midcentury", "modern_res", "warehouse", "civic"}      # fronts without bay windows


def grid(p, m):
    return int(p[0] // m), int(p[1] // m)


class Scene:
    """Things set out by hand: u along the kerb or wall, v towards `out`. A thing's front looks towards `out` when turn is 0."""

    def __init__(self, P, o, out, key, place):
        self.P, self.o, self.out, self.along, self.key, self.place, self.n = P, np.asarray(o, float), np.asarray(out, float), np.array([out[1], -out[0]]), key, place, 0
        self.head = float(np.arctan2(*out))

    def at(self, u, v):
        return self.o + self.along * u + self.out * v

    def put(self, kind, u, v, turn=0.0, look=None, up=0.0, y=None, clear=True, jitter=.06):
        if kind not in self.P.cat:
            return False
        self.n += 1
        k, c, p = (*self.key, self.n), self.P.cat[kind], self.at(u, v)
        w, d = c["max"][0] - c["min"][0], c["max"][2] - c["min"][2]
        s, t = np.sin(self.head + turn), np.cos(self.head + turn)
        x = np.array([t, -s])                                                      # its own x
        spots = [p + x * (q - (w - min(w, d)) / 2) for q in np.linspace(0, w - min(w, d), max(1, round(w / max(.6, min(w, d)))))] if w > d else [p]
        if clear and not all(self.P.free(q, min(w, d) * .42) for q in spots):
            return False
        if not self.P.put(kind, p, y, self.head + turn + (rnd("j", *k) - .5) * 2 * jitter, k, self.place, look, up):
            return False
        for q in spots:
            self.P.block(q, min(w, d) * .5)
        return True

    def some(self, kinds, i):
        kinds = kinds.split()
        return kinds[int(rnd("some", *self.key, i) * len(kinds))]


# ------------------------------------------------------------------ stretches of the parking lane without a car
def free_kerb(P, clear, near):
    """Pieces of at least 9 m: c middle, go the way traffic runs beside it, out unit vector to the road, L length, kerb and road: metres from c to both sides.
    clear: what needs the kerb for itself (hydrants, bus stops)."""
    (g, _), m = base(), masks()
    f = WORK / "ground_ramps.pkl"
    cuts = [r for r in pickle.loads(f.read_bytes())["ramps"]] if f.exists() else []
    ct, ht = tree_of([c["p"] for c in cuts]), tree_of(clear)
    out = []
    for e in g.edges:
        if e.level or not e.onroad or e.cls in ("motorway", "motorway_link", "trunk_link") or e.line.len < 40:
            continue
        if near and np.hypot(*(e.line.at(e.line.len / 2) - near[:2])) > near[2] + 150:
            continue
        for ln in e.lanes:
            side = 1 if ln.offset > e.shift else -1
            if ln.kind != "parking" or e.bike.get(side) == "track" or (e.parking.get(side) or {}).get("type") != "parallel":
                continue
            s = np.arange(e.trim[0] + 7, e.line.len - e.trim[1] - 7, .5)
            if len(s) < 18:
                continue
            q, t = e.at(s, np.full(len(s), ln.offset)), e.line.tan(s)
            kerb = m.curb(q[:, 0], q[:, 1])
            ok = (kerb > .55) & (kerb < 2.2)
            for i in np.flatnonzero(ok):
                ok[i] = P.free(q[i], .95) and not ht.query_ball_point(q[i], 5.5) and not any(
                    abs((cuts[j]["p"] - q[i]) @ t[i]) < cuts[j]["w"] / 2 + .9 for j in ct.query_ball_point(q[i], 5))
            i = 0
            while i < len(s):
                j = i
                while j < len(s) and ok[j]:
                    j += 1
                if (j - i) * .5 >= 9:
                    a, b, c = i, j - 1, (i + j - 1) // 2
                    r = right_of(t[c]) * side                                       # towards the sidewalk
                    y = on_ground(q[[a, b]], False)
                    if t[a] @ t[b] > .998 and abs(y[0] - y[1]) / ((b - a) * .5) < .055:
                        go = t[c] * (1 if side == 1 or e.oneway else -1)
                        out.append(dict(c=q[c], go=go, out=-r, L=(b - a) * .5, kerb=float(kerb[c]), road=ln.width / 2, name=e.name, key=(e.id, side, i)))
                i = max(j, i + 1)
    return out


def cone_look(key, i):
    """The cones of one row are alike, one in eight has been run over (look 3)."""
    return 3 if rnd("bent", *key, i) < .12 else int(3 * rnd("cone", *key))


# What stands behind the row of drums, by the job that is done there: a name, or name:look. The room along the kerb comes from the catalogue, or from JOB_ROOM.
JOBS = [(3, "mini_digger spoil_heap pipe_stack tool_chest light_tower crew_break"),
        (2, "steel_plate steel_plate generator jackhammer work_light sandbag tool_barrel"),
        (2, "skid_steer broken_slabs broken_slabs jackhammer traffic_drum tool_barrel crew_break"),
        (2, "road_roller spoil_heap plate_compactor wheelbarrow tool_chest asphalt_heap:0"),
        (3, "paver_stack plate_compactor spoil_heap cement_bags wheelbarrow cable_drum rebar_bundle"),
        (4, "splice_tent cable_drum vent_blower tool_chest crew_break cable_drum"),
        (4, "trench_shield pipe_stack trash_pump spoil_heap hydrant_meter mini_digger tool_barrel"),
        (3, "asphalt_heap concrete_saw plate_compactor broken_slabs tool_barrel crew_break generator"),
        (3, "form_panels:2 kerb_stones mortar_tub cement_bags concrete_saw kerb_stones tool_barrel broken_slabs"),
        (2, "pole_stored cable_drum tool_barrel broken_slabs mortar_tub"),
        (3, "boxed_tree boxed_tree bulk_bag:2 boxed_tree tool_barrel boxed_tree wheelbarrow crew_break"),
        (1, "line_striper line_striper:2 traffic_cone generator crew_break"),
        (2, "hydrant_meter bulk_bag trash_pump pipe_stack steel_plate steel_plate tool_barrel")]
JOB_ROOM = dict(mini_digger=3.4, spoil_heap=2.8, pipe_stack=3.3, tool_chest=1.7, light_tower=2.5, steel_plate=3.0, generator=3.0, jackhammer=1.9, work_light=1.3, sandbag=.8, skid_steer=4.3, broken_slabs=2.4, traffic_drum=.8,
                road_roller=3.0, plate_compactor=1.3, wheelbarrow=1.6, paver_stack=1.4, cement_bags=1.4, cable_drum=1.7, rebar_bundle=3.5,
                hydrant_meter=(4.4, 1.7, 1.2, 1.2), trash_pump=(3.2, 3.2, 3.2, 1.2), pole_stored=(6.3, 4.7, 7.0, 1.4), asphalt_heap=(2.6, 1.8, 2.2), line_striper=(2.4, 2.7, 1.2), tool_barrel=(.8, .7, 1.8, 1.7),
                crew_break=(1.2, 2.1, 1.4, 1.4, 1.8, .9), vent_blower=(3.4, 2.4, 2.5), concrete_saw=(2.0, 1.7, 2.1, 1.7), block_pallet=(1.4, 1.4, 1.4, 2.0, 1.4), kerb_stones=(2.0, 1.6, 1.6, 1.6, 1.4))      # look by look
FACE = {"splice_tent", "crew_break", "line_striper", "form_panels", "fuel_cube"}      # shown from the road


def pick_job(P, key, room):
    """The job of this place, its things in an order of their own behind the first; a long place has more of them."""
    t = rnd("kd", *key) * sum(w for w, _ in JOBS)
    for w, l in JOBS:
        t -= w
        if t <= 0:
            break
    l = l.split()
    rest = sorted(range(1, len(l)), key=lambda i: rnd("ord", *key, i) + i * .12)
    return [l[0], *(l[i] for i in rest), *(["crew_break"] if room > 15 and "crew_break" not in l else [])]


def street_works(P, runs):
    """A trench in the parking lane: signs and drums against the traffic first, then the hole with what digs it, then the store."""
    best = {}
    for r in runs:
        if r["L"] >= 14:
            best.setdefault(grid(r["c"], 330), []).append(r)
    n = 0
    for cell, l in sorted(best.items()):
        if rnd("works", *cell) > .75:
            continue
        r = min(l, key=lambda r: rnd("wk", *r["key"]) - (.4 if r["L"] > 19 else 0))
        key = ("works", *r["key"])
        S = Scene(P, r["c"], r["out"], key, "street_work")
        k = np.sign(S.along @ r["go"]) or 1                                          # u grows the way the traffic goes when k = 1
        L = min(r["L"] - 1, 26)
        put = lambda kind, a, v, turn=0.0, **kw: S.put(kind, k * (a - L / 2), v, turn, **kw)  # noqa: E731   a: metres from the end that traffic reaches first
        edge, look = min(r["road"], 1.15) - .32, rnd("lk", *key)                     # v of the row towards the traffic
        cone = "traffic_drum" if rnd("co", *key) < .5 else "traffic_cone"
        for i in range(3):                                                           # a taper from the kerb to the lane
            put(cone, .4 + i * 1.3, -.7 + (edge + .7) * i / 2, 6.28 * rnd("ct", *key, i), look=look if cone == "traffic_drum" else cone_look(key, i))
        if r["L"] > 18:                                                              # it points away from the kerb: look 0 to the right, look 1 to the left
            say = "message_board" if rnd("mb", *key) < .35 and "message_board" in P.cat else "arrow_board"
            put(say, 4.5, -.2, -k * np.pi / 2, look=rnd("mbl", *key) if say == "message_board" else .75 if r["out"] @ right_of(r["go"]) < 0 else .25, clear=False, jitter=.03)
        a, b = (6.0 if r["L"] > 18 else 3.6), L - .6
        fence = S.some("water_barrier orange_net barricade traffic_drum k_rail", 1)
        step = {"water_barrier": 3.9, "orange_net": 2.0, "barricade": 1.9, "traffic_drum": 2.4, "k_rail": 3.05}[fence]
        for i in range(int((b - a) / step)):
            put(fence, a + (i + .5) * step, edge, look=look, clear=False, jitter=.02)
        rest = pick_job(P, key, b - a)
        at = a + .3
        for i, what in enumerate(rest):
            what, _, own = what.partition(":")
            if what not in P.cat:
                continue
            c, turn = P.cat[what], np.pi if rnd("tn", *key, i) < .5 and what not in FACE else 0
            m = int(own) if own else int(rnd("jl", *key, i) * c["looks"])
            w = JOB_ROOM.get(what) or c["size"][0] + .15
            w = w[m % len(w)] if isinstance(w, tuple) else w
            if at + w > b:
                continue
            put(what, at + w / 2, -.42, turn, up=.004 if what == "steel_plate" else 0, jitter=.05, look=(m + .5) / c["looks"])
            at += w + .35
        if rnd("dw", *key) < .55:                                                    # straw round the drain, against the kerb
            m = int(5 * rnd("dwl", *key))
            put("drain_wattle", 2.4, -r["kerb"] + (.36, .38, .36, .16, .33)[m], look=(m + .5) / 5, jitter=.02)
        put("barricade", L - .1, 0, np.pi / 2, look=look)
        S2 = Scene(P, r["c"] - r["out"] * (r["kerb"] + .55), r["out"], (*key, "s"), "street_work")
        S2.put("temp_sign", -k * (L / 2 + 1.2), 0, -k * np.pi / 2)                   # on the sidewalk, for those who walk
        for i, a in enumerate((9.5, 7.5, 12, 14.5)):                                 # the big one of cloth for those who drive, some way before
            if P.on("sidewalk", S2.at(-k * (L / 2 + a), -.35), .3) and S2.put("work_sign", -k * (L / 2 + a), -.35, -k * np.pi / 2, look=rnd("ws", *key)):
                break
        if rnd("sst", *key) < .4:                                                    # signs of yesterday's job wait against each other at the end
            put("sign_stack", L - 1.3, -.5, look=rnd("ssl", *key))
        n += 1
    return n


def renovations(P, runs, fronts):
    """A house in scaffolding: a covered walk under it, the scaffold on its deck, a box for the debris at the kerb."""
    near = {}
    for r in runs:
        near.setdefault(grid(r["c"], 24), []).append(r)
    best = {}
    for f in fronts:
        b, key, a, u, n, L, ya, yb, d, garage = f
        if garage or P.on("grass", a + u * L / 2 + n) or b["style"] not in FLAT or not 5.2 < L < 24 or abs(yb - ya) / L > .035 or not 3.3 < d < 6.8 or b.get("stories", 1) < 2 or b.get("landmark"):
            continue
        mid = a + u * L / 2 + n * d
        c = grid(mid, 24)
        r = [r for i in (-1, 0, 1) for j in (-1, 0, 1) for r in near.get((c[0] + i, c[1] + j), ()) if abs((r["c"] - mid) @ n) < 3.2 and abs((r["c"] - mid) @ u) < L / 2 + 3 and r["out"] @ n > .9]
        if r:
            best.setdefault(grid(mid, 400), []).append((f, max(r, key=lambda r: r["L"])))
    done = 0
    for cell, l in sorted(best.items()):
        (b, key, a, u, n, L, ya, yb, d, _), r = min(l, key=lambda e: rnd("reno", *e[0][1]))
        k = ("reno", *key)
        S = Scene(P, a + u * L / 2, n, k, "construction")
        m, look = int((L - .1) / 2.44), rnd("cw", *k)
        y0 = float(on_ground([S.at(q * L * .45, v) for q in (-1, 0, 1) for v in (.4, 1.7)]).min())
        for i in range(m):
            S.put("covered_walk", (i - (m - 1) / 2) * 2.44, 1.0, look=look, y=y0, clear=False, jitter=0)
        q = int((L - .2) / 2.13)
        lifts = 1 if b["stories"] < 4 else 2
        for h in range(lifts):
            for i in range(q):
                S.put("scaffold", (i - (q - 1) / 2) * 2.13, .95, look=rnd("sc", *k), y=y0 + 2.705 + h * 3.86, clear=False, jitter=0)
        end = m * 1.22 + .5
        S.put("site_sign", end, .4, look=rnd("ss", *k))
        # at the kerb, in front of it
        T = Scene(P, r["c"], r["out"], (*k, "k"), "construction")
        w = r["L"]
        T.put("debris_box" if rnd("db", *k) < .7 else "dumpster", -w / 2 + 2.6, -.12, 0, jitter=.02)
        at = -w / 2 + 5.3
        for i, (what, s) in enumerate((("portable_toilet", 1.5), ("hand_wash" if rnd("hw", *k) < .4 and "hand_wash" in P.cat else "traffic_drum", 1.0), (T.some("lumber_stack sheet_stack cement_bags old_beams form_panels steel_beams window_crate", 1), 3.6), (T.some("mixer cable_drum tool_chest bulk_bag block_pallet mortar_tub", 2), 1.9), (T.some("generator light_tower pipe_stack", 3), 3.3))):
            if at + s > w / 2 - .3:
                break
            T.put(what, at + s / 2, -.3, np.pi if what in ("portable_toilet", "hand_wash") else 0)
            at += s
        for i, x in enumerate((-w / 2 + .1, 0, w / 2 - .1)):
            cone = rnd("tc", *k) < .6
            T.put("traffic_cone" if cone else "traffic_drum", x, .78 if i % 2 == 0 else .95, look=cone_look(k, i) if cone else rnd("tl", *k))
        S.put("crowd_barrier", -end - 1.3, .75, np.pi / 2 if rnd("cb", *k) < .4 else 0, look=(3.5 if rnd("cl", *k) < .6 else .5) / 5)      # "please keep off": beside the covered walk, on the other side from the board
        done += 1
    return done


def sites(P, near, houses, walk):
    """The city's own building sites (OpenStreetMap): a wall of plywood along the sidewalk with a gate of wire, inside it the machines and stores."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        if t.get("landuse") not in ("construction", "brownfield") or g.area < 220:
            continue
        c = np.array(g.representative_point().coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2] + 60:
            continue
        g = g.simplify(.6)
        free = g.buffer(-.4).difference(shapely.union_all([h.buffer(1.0) for h in houses(g)]))
        if free.is_empty or free.area < 180:
            continue
        if free.area < .45 * g.area:                                                  # the map is older or newer than our houses: they have finished building here
            continue
        yard = free.buffer(.4)
        key = ("site", t["osm"])
        gate = False
        fence = (0, 1, 3, 4, 5, 11)[int(rnd("hl", *key) * 11)] if rnd("hl", *key) < 6 / 11 else None      # painted in one colour, or bare plywood, each sheet another
        for ring in [q.exterior for q in shapely.get_parts(g) if q.geom_type == "Polygon"]:
            p = np.array(ring.coords)
            if not ring.is_ccw:
                p = p[::-1]
            for i, (a, b) in enumerate(zip(p, p[1:])):
                L = np.hypot(*(b - a))
                if L < 5:
                    continue
                u = (b - a) / L
                out = np.array([u[1], -u[0]])                                         # a ring against the clock has its outside on the right
                S = Scene(P, (a + b) / 2, out, (*key, i), "construction")
                m = int(L / 2.44)
                hole = int(rnd("gt", *key, i) * (m - 3)) + 1 if m > 6 and (not gate or m > 30) else -9
                for j in range(m):
                    x = (j - (m - 1) / 2) * 2.44
                    q = S.at(x, -.15)
                    if not free.buffer(1.2).contains(shapely.Point(q)) or not walk(S.at(x, 2.0)) or not yard.contains(shapely.Point(S.at(x, -3.2))) or not yard.contains(shapely.Point(S.at(x, -5.5))):
                        continue
                    if hole <= j < hole + 2:
                        if j == hole:
                            S.put("fence_panel", x + 1.22, -.3, clear=False, jitter=.01)
                            S.put("site_sign", x - 1.6, .25, jitter=.03)
                            gate = True
                        continue
                    S.put("hoarding", x, -.35, look=((fence if fence is not None and rnd("hp", *key, i, j) < .9 else (6, 6, 10, 7, 8, 6, 2, 9)[int(rnd("hs", *key, i, j) * 8)]) + .5) / P.cat["hoarding"]["looks"], clear=False, jitter=.004,
                          y=float(on_ground([S.at(x + e, v) for e in (-1.15, 0, 1.15) for v in (-.35, -.1, .15)]).min()) - .01)
        # inside: the big things first
        room = free.buffer(-2.2)
        if room.is_empty:
            continue
        x0, z0, x1, z1 = room.bounds
        A = room.area
        if t["landuse"] == "construction":
            items_over.frames(P, room, key)
        want = ["excavator", "site_trailer", "shipping_container", "mini_digger", "spoil_heap", "dumpster", "portable_toilet", "hand_wash", "generator", "lumber_stack", "sheet_stack", "rebar_bundle", "pipe_stack", "cable_drum", "light_tower",
                "cement_bags", "mixer", "tool_chest", "paver_stack", "work_light", "debris_box", "spoil_heap", "tarp_heap", "wheelbarrow", "barricade", "pallet", "old_door", "extension_ladder",
                "scissor_lift", "boom_lift", "forklift", "sign_stack", "crowd_barrier", "gas_cylinders", "ibc_tote", "oil_drums", "cargo_trailer", "k_rail", "k_rail"]
        want = ["steel_beams", "trench_shield", "rebar_cage", "block_pallet", "form_panels", *want[:12], "window_crate", "washout_pit", "bulk_bag", "old_beams", "wood_mats", "crane_weights", "fuel_cube", *want[12:],
                "block_pallet", "form_panels", "steel_beams", "bulk_bag", "tool_barrel", "crew_break", "mortar_tub", "trash_pump", "kerb_stones", "grade_stakes", "grade_stakes", "concrete_saw", "boxed_tree", "crew_break"]
        want = [w for i, w in enumerate(want) if rnd("has", *key, i) < A / 1500]      # a small one hasn't got everything
        if t["landuse"] == "brownfield":
            want = ["spoil_heap", "tarp_heap", "pallet", "cinder_block", "dock_weeds", "sourgrass", "dock_weeds", "car_tyre", "dandelions", "shopping_cart", "cable_drum", "dock_weeds"]
        want = want * (1 if A < 2500 else 2 if A < 9000 else 4)
        S = Scene(P, (0, 0), (0, 1), (*key, "in"), "construction")
        h = rnd("sh", *key) * 6.28
        for i, kind in enumerate(want):
            for q in range(8):
                p = np.array([x0 + (x1 - x0) * rnd("sx", *key, i, q), z0 + (z1 - z0) * rnd("sz", *key, i, q)])
                if room.contains(shapely.Point(p)):
                    if S.put(kind, p[0], p[1], h + (np.pi / 2) * int(rnd("st", *key, i) * 4), jitter=.25):
                        break
        n += 1
    return n


def alleys(P, near, walls):
    """Along the walls of alleys: what the shops and flats there put out at the back."""
    ways, _ = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in ways:
        if t.get("service") not in ("alley", None) or t.get("highway") != "service" or t.get("tunnel") or t.get("bridge") or g.length < 15:
            continue
        place, share = ("alley", .4) if t.get("service") else ("loading_dock", .2)
        for q in range(int(g.length // 9)):
            for side in (-1, 1):
                key = ("alley", t["osm"], q, side)
                if rnd(*key) > share:
                    continue
                s = (q + .2 + .6 * rnd("s", *key)) * 9
                p, p2 = np.array(g.interpolate(s).coords[0]), np.array(g.interpolate(s + .5).coords[0])
                if near and np.hypot(*(p - near[:2])) > near[2]:
                    continue
                w = walls(p, (p2 - p) / max(1e-6, np.hypot(*(p2 - p))), side)
                if w is None or P.on("grass", w[0] + w[2] * .6):
                    continue
                o, u, out, L = w
                P.group(place, 1 + int(3.4 * rnd("n", *key)), key, o + out * .02, u, out, min(5.5, L), True, None, .6)
                n += 1
                if rnd("chute", *key) < .05:
                    S = Scene(P, o, out, (*key, "c"), "construction")
                    if S.put("debris_box", 0, P.cat["debris_box"]["size"][2] / 2 + .08, jitter=0):      # the chute ends over the open box
                        S.put("debris_chute", 0, .02, y=float(on_ground([S.at(0, .5)])[0]) + P.cat["debris_box"]["max"][1] - .75, clear=False, jitter=0)
    return n


def lots(P, near, houses):
    """Parking lots: chargers, trolleys, a box for clothes, along their edges."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        if t.get("amenity") != "parking" or t.get("parking") in ("underground", "multi-storey", "street_side", "lane", "rooftop") or t.get("building") or not 250 < g.area < 20000:
            continue
        c = np.array(g.representative_point().coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2]:
            continue
        inner = g.buffer(-.9)
        if inner.is_empty:
            continue
        inner = max(shapely.get_parts(inner), key=lambda q: q.area)
        ring = inner.exterior
        here = houses(g.buffer(1.5))
        blocked = shapely.union_all([h.buffer(.5) for h in here])
        for i in range(max(2, min(16, int(ring.length // 24)))):
            key = ("lot", t["osm"], i)
            s = ring.length * rnd("s", *key)
            p, p2 = np.array(ring.interpolate(s).coords[0]), np.array(ring.interpolate(s + .5).coords[0])
            u = (p2 - p) / max(1e-6, np.hypot(*(p2 - p)))
            inn = np.array([-u[1], u[0]]) * (1 if ring.is_ccw else -1)
            kind = P.pick("parking_lot", key)
            if not kind or blocked.contains(shapely.Point(p)) or P.on("grass", p):
                continue
            S = Scene(P, p, inn, key, "parking_lot")
            n += S.put(kind, 0, 0)
            if kind in ("ev_charger", "motorbike", "moped", "shopping_cart"):          # these come in rows
                for j in range(1, 2 + int(3 * rnd("m", *key))):
                    S.put(kind, j * {"ev_charger": 2.7, "motorbike": 1.1, "moped": 1.0, "shopping_cart": .75}[kind], 0, look=None if kind != "ev_charger" else rnd("el", *key))
        # at the walls that stand on the lot: what the houses there put out
        for q, h in enumerate(here):
            r = np.array(h.exterior.coords)
            r = r if h.exterior.is_ccw else r[::-1]
            for m, (a, b) in enumerate(zip(r, r[1:])):
                L = np.hypot(*(b - a))
                key = ("lotwall", t["osm"], q, m)
                if L < 5 or rnd(*key) > .45:
                    continue
                u = (b - a) / L
                out = np.array([u[1], -u[0]])
                o = a + u * L * (.25 + .5 * rnd("o", *key))
                if inner.contains(shapely.Point(o + out * 1.6)):
                    P.group("loading_dock" if rnd("k", *key) < .5 else "alley", 2 + int(3 * rnd("n", *key)), key, o + out * .02, u, out, min(6, L * .5), True, "trash_compactor" if L > 16 and rnd("tc", *key) < .14 and "trash_compactor" in P.cat else "dumpster" if rnd("f", *key) < .3 else None, .4)
                    n += 1
        # cones that keep a bay or two free
        if rnd("cones", t["osm"]) < .3:
            key = ("cones", t["osm"])
            s = ring.length * rnd("cs", *key)
            p, p2 = np.array(ring.interpolate(s).coords[0]), np.array(ring.interpolate(s + .5).coords[0])
            u = (p2 - p) / max(1e-6, np.hypot(*(p2 - p)))
            inn = np.array([-u[1], u[0]]) * (1 if ring.is_ccw else -1)
            S = Scene(P, p + inn * 4.4, inn, key, "parking_lot")
            for i in range(2 + int(4 * rnd("cn", *key))):
                n += S.put("traffic_cone", (i - 1.5) * 1.35, .5 * rnd("cv", *key, i), 6.28 * rnd("ct", *key, i), look=cone_look(key, i))
    return n


def parklets(P, near, runs, rooms):
    """Decks in the parking lane before cafes, restaurants and bars, where no car stands: level with the walk, tables on them. The mesh has its skirt .18 under the road and its deck .33 above its lowest point."""
    n, there, c = 0, [], P.cat.get("parklet")
    if not c:
        return 0
    seats = {0: "cafe_table", 1: "cafe_table", 2: "cafe_table", 3: "cafe_table", 4: "bar_stool", 5: "cafe_table", 6: "cafe_table", 7: "cafe_table"}
    for r in sorted(runs, key=lambda r: rnd("pk", *r["key"])):
        if r["L"] < 7.4:
            continue
        side = r["c"] - r["out"] * (r["kerb"] + 3)
        g = grid(side, 24)
        near_ = [(abs((q["m"] - side) @ r["go"]), q) for i in (-1, 0, 1) for j in (-1, 0, 1) for q in rooms.get((g[0] + i, g[1] + j), ()) if (r["c"] - q["m"]) @ r["out"] > 0 and abs((q["m"] - side) @ r["out"]) < 6 and abs((q["m"] - side) @ r["go"]) < r["L"] / 2 + 1]
        near_ = [e for e in near_ if e[1]["kind"] in (2, 3, 8, 10)]
        if not near_:
            continue
        q = min(near_, key=lambda e: (e[1]["kind"] == 10, e[0]))[1]
        key = ("parklet", *r["key"])
        old = q["kind"] == 10
        if rnd("yes", *key) > (.12 if old else .62) or P.on("grass", side):
            continue
        S = Scene(P, r["c"] - r["out"] * (r["kerb"] - 1.02), r["out"], key, "sidewalk_shop")
        half = 3.35
        u = float(np.clip((q["m"] - S.o) @ S.along, -(r["L"] / 2 - half), r["L"] / 2 - half))
        S.o = S.at(u, 0)
        if any(np.hypot(*(S.o - t[0])) < 24 for t in there):
            continue
        if not all(P.free(S.at(e, 0), .85) for e in (-2.4, -1.2, 0, 1.2, 2.4)):
            continue
        far = {t[1] for t in there if np.hypot(*(S.o - t[0])) < 260}
        look = 8 if old or rnd("old", *key) < .05 else next((m for m in ((int(8 * rnd("lk", *key)) + e) % 8 for e in range(8)) if m not in far), int(8 * rnd("lk", *key)))
        w = on_ground([S.at(e, -1.35) for e in (-3, -1, 1, 3)])                       # the walk along the kerb
        g = (w[3] - w[0]) / 6
        road = on_ground([S.at(e, .7) for e in (-3, 3)])
        if abs(g) > .045 or abs(w.mean() - w[1:3].mean()) > .03 or not .08 < w.mean() - road.mean() < .26:
            continue
        y, tilt = float(w.mean()), S.along * g
        if not P.put("parklet", S.o, y - .33, S.head, key, "sidewalk_shop", (look + .5) / c["looks"], 0, tilt):
            continue
        for e in (-2.4, -1.2, 0, 1.2, 2.4):
            P.block(S.at(e, 0), 1.0)
        there.append((S.o, look))
        n += 1
        deck = lambda u, v: dict(y=y + g * u + .002, clear=False)  # noqa: E731
        if look == 8:
            for i, (kind, u) in enumerate((("throwup", -1.3), ("tag_spray", .9), ("tag_marker", 2.1), ("tag_spray", -2.3))):
                if kind in P.cat and rnd("pt", *key, i) < .8:
                    box = [m for m, b in enumerate(P.cat[kind]["box"]) if b[3] - b[1] < .82 and b[2] - b[0] < 1.7]
                    if box:
                        m = box[int(len(box) * rnd("pb", *key, i))]
                        b = P.cat[kind]["box"][m]
                        P.put(kind, S.at(u, .972), y + g * u + .06 - b[1] + (.86 - b[3] + b[1]) * rnd("ph", *key, i), S.head, (*key, "p", i), "wall_shop", (m + .5) / P.cat[kind]["looks"], 0, tilt)
            continue
        lt, lc = rnd("t", *key), rnd("c", *key)
        if look == 4:
            for i in range(5):
                if rnd("st", *key, i) < .8:
                    S.put("bar_stool", (i - 2) * .92 + .1 * rnd("su", *key, i), .22, 6.28 * rnd("sh", *key, i), look=lt, **deck((i - 2) * .92, 0))
            continue
        for i in range(3):
            u = (i - 1) * 1.75
            v = -.12 if look in (0, 1, 3, 6) else -.05
            S.put("cafe_table", u, v, 6.28 * rnd("th", *key, i), look=lt, **deck(u, v))
            sides = ((0, -.62, np.pi),) if look in (0, 1, 3, 6) else ((-.62, 0, -np.pi / 2), (.62, 0, np.pi / 2))      # the others sit on the bench along the road side
            for m, (a, b, turn) in enumerate(sides):
                if rnd("gone", *key, i, m) < .9:
                    S.put("cafe_chair", u + a, v + b, turn + (rnd("cw", *key, i, m) - .5) * .6, look=lc, **deck(u + a, v + b))
    return n


def flower_stands(P, near, fronts):
    """One to a few corners of the busy streets, at the kerb with its back to the road, where the walk is wide."""
    best = {}
    if "flower_stand" not in P.cat:
        return 0
    for b, key, a, u, n, L, ya, yb, d, garage in fronts:
        if b["use"] not in ("mixed", "retail", "office", "hotel", "commercial") or not 4.7 < d < 9 or L < 6 or abs(yb - ya) / L > .04:
            continue
        m = a + u * L * (.3 + .4 * rnd("fs", *key))
        best.setdefault(grid(m, 300), []).append((rnd("fst", *key), m, n, d, key))
    k = 0
    for cell, l in sorted(best.items()):
        if rnd("fsc", *cell) > .32:
            continue
        for _, m, n, d, key in sorted(l, key=lambda e: e[0])[:12]:
            o = m + n * (d - 1.35)
            S = Scene(P, o, -n, ("fstand", *key), "sidewalk_shop")
            if S.P.on("sidewalk", o, .2) and S.put("flower_stand", 0, 0, jitter=0):
                P.block(S.at(0, .9), 1.0)
                k += 1
                break
    return k


# where people sell on the sidewalk: x0, z0, x1, z1, how many shop fronts of a hundred have somebody before them, what they have
VENDORS = ((-420, -2300, 60, -1250, 17, "vendor_blanket vendor_blanket vendor_blanket fruit_stand flower_buckets paleta_cart fruit_cart corn_cart corn_cart candy_cart tshirt_stand book_table"),
           (-600, -3050, 300, -2750, 11, "vendor_blanket fruit_cart corn_cart paleta_cart fruit_stand"), (-620, -2420, -420, -1250, 8, "book_table jewelry_table print_rack vendor_blanket tarot_table"),
           (-1800, -2100, -1450, -1700, 10, "jewelry_table print_rack tshirt_stand incense_table"),
           (300, 350, 1000, 1250, 13, "vendor_blanket hotdog_cart hotdog_cart souvenir_cart souvenir_cart jewelry_table bucket_drums caricature_stand"),
           (-3300, -1150, -1850, -500, 13, "print_rack vendor_blanket tarot_table incense_table tshirt_stand jewelry_table book_table"),
           (1500, 1700, 2200, 2300, 18, "print_rack caricature_stand souvenir_cart souvenir_cart jewelry_table hotdog_cart candy_cart bucket_drums tshirt_stand"),
           (650, 1300, 950, 2100, 11, "vendor_blanket print_rack fruit_cart fruit_cart souvenir_cart incense_table"), (100, 2100, 1000, 2560, 11, "print_rack caricature_stand souvenir_cart hotdog_cart tarot_table"))
SHADE = {"hotdog_cart", "fruit_cart", "corn_cart", "souvenir_cart", "tarot_table"}      # with a parasol: two metres deep


def vendors(P, fronts):
    """At the kerb side of a wide sidewalk before shops, open to who walks by."""
    n = 0
    for b, k, a, u, nn, L, ya, yb, d, drive in fronts:
        if b["use"] not in ("mixed", "retail", "commercial") or not 3.0 < d < 7.5 or L < 4 or drive:
            continue
        c = a + u * L * (.3 + .4 * rnd("vx", *k))
        for x0, z0, x1, z1, many, kinds in VENDORS:
            if x0 < c[0] < x1 and z0 < c[1] < z1 and rnd("vendor", *k) * 100 < many:
                kind = kinds.split()[int(rnd("vk", *k) * len(kinds.split()))]
                if kind in SHADE and d < 4.1:
                    break
                S = Scene(P, c + nn * (d - (1.35 if kind in SHADE else 1.15)), -nn, ("vendor", *k), "market")
                if kind in P.cat and S.put(kind, 0, 0, jitter=.05):
                    n += 1
                    if kind not in ("vendor_blanket", "print_rack"):                   # the others have their own seat
                        break
                    S.put("milk_crate" if rnd("vc", *k) < .6 else "folding_chair", 1.5, -.1)
                break
    return n


def markets(P, near, houses):
    """The farmers' markets: two rows of tents that face each other, at the squares that have one and now and then on a car park."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    if "market_tent" not in P.cat:
        return 0
    for g, t in areas:
        named = t.get("name") in ("United Nations Plaza", "Ferry Plaza", "Harry Bridges Plaza", "Proxy") and t.get("highway", "") in ("pedestrian", "")
        lot = t.get("amenity") == "parking" and t.get("parking", "surface") == "surface" and not t.get("building") and 1300 < g.area < 9000 and rnd("mk", t["osm"]) < .035
        if not (named or lot):
            continue
        c = np.array(g.representative_point().coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2]:
            continue
        room = g.buffer(-2.6).difference(shapely.union_all([h.buffer(2.2) for h in houses(g)]))
        if room.is_empty:
            continue
        r = np.array(shapely.minimum_rotated_rectangle(room).exterior.coords)
        a, b = r[1] - r[0], r[2] - r[1]
        u = a if np.hypot(*a) > np.hypot(*b) else b
        L = np.hypot(*u)
        u = u / L
        v = np.array([u[1], -u[0]])
        key, best = ("market", t["osm"]), None
        for i in range(24):                                                          # where most of two rows fits
            o = c + u * (rnd("mu", *key, i) - .5) * L * .6 + v * (rnd("mv", *key, i) - .5) * 24
            fit = [(j, s) for s in (-1, 1) for j in range(-5, 6) if room.contains(shapely.Point(o + u * j * 3.15 + v * s * 4.3)) and P.free(o + u * j * 3.15 + v * s * 4.3, 1.5)]
            if best is None or len(fit) > len(best[1]):
                best = (o, fit)
        o, fit = best
        if len(fit) < 5:
            continue
        for j, s in fit:
            k = (*key, j, s)
            if rnd("gap", *k) < .1:
                continue
            S = Scene(P, o + u * j * 3.15 + v * s * 4.3, -v * s, k, "market")
            if named and t["name"] in ("Ferry Plaza", "Harry Bridges Plaza") and rnd("crab", *k) < .09 and S.put("crab_stand", 0, 0, jitter=.03, clear=False):      # not on the dry squares inland
                n += 1
            elif S.put("market_tent", 0, 0, jitter=.012, clear=False):
                n += 1
                if rnd("x", *k) < .45:                                                # what found no room under it
                    S.put(S.some("produce_crate banana_box flower_buckets melon_bin fruit_stand sandwich_board herb_crate", 1), 1.2 * (rnd("xu", *k) - .5), 2.0)
                elif rnd("x", *k) < .8 and "farm_table" in P.cat:                       # honey, eggs, soap: a table of its own before the crates
                    S.put("farm_table", .5 * (rnd("xu", *k) - .5), 2.1)
    return n


def quays(P, near):
    """Along the edge of the water: bollards, a ring every now and then, what fishermen leave."""
    S = [f[2] for f in pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"] if f[3] == "water"]
    n, sea = 0, shapely.union_all(S)
    shapely.prepare(sea)
    if "dock_bollard" not in P.cat:
        return 0
    birds = items_hills.Set(P, near)
    lines = [q for g in shapely.get_parts(sea) for q in (g.exterior, *g.interiors) if q.length > 40]
    for i, line in enumerate(lines):
        for m in range(int(line.length / 13)):
            key = ("quay", i, m)
            s = (m + .5) * 13 + 1.5 * rnd("s", *key)
            p, p2 = np.array(line.interpolate(s).coords[0]), np.array(line.interpolate(s + .8).coords[0])
            if near and np.hypot(*(p - near[:2])) > near[2] or np.hypot(*(p2 - p)) < .5:
                continue
            u = (p2 - p) / np.hypot(*(p2 - p))
            v = np.array([u[1], -u[0]])
            v = v if not shapely.contains_xy(sea, *(p + v * 1.5)) else -v
            if not all(items_ground.name(p + v * e) in ("path", "paved", "asphalt", "sidewalk") for e in (.6, 1.9)):
                continue
            w = rnd("w", *key)
            pier = int((p @ (1, .7)) // 160)                                          # the same post along one pier
            S = Scene(P, p + v * 1.15, -v, key, "waterfront")
            if w < .62:
                look = rnd("pier", pier)
                if S.put("dock_bollard", 0, 0, look=look, jitter=.03):
                    n += 1
                    items_hills.perch(birds, S.at(0, 0), float(on_ground([S.at(0, 0)])[0]), int(look * P.cat["dock_bollard"]["looks"]), key)
            elif w < .72:
                n += S.put("life_ring", 0, -.2, np.pi, look=rnd("ring", pier))
            if rnd("f", *key) < .11:
                kind = S.some("crab_pots crab_pots crab_pots rope_coil float_heap", 3)
                for e in range(1 + int(2.6 * rnd("fe", *key)) if kind == "crab_pots" else 1):
                    n += S.put(kind, 2.4 + e * 2.3, -1.2 - .3 * rnd("fv", *key), 6.28 * rnd("fh", *key, e), jitter=.2)
    return n


def parks(P, near, green, wet):
    """Tables on the lawn, a fountain at the path, balls and bikes at a playground; along the water the same with gulls."""
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        kind = t.get("leisure")
        if kind not in ("park", "playground", "garden", "dog_park") or g.area < 300 or t.get("access") == "private":
            continue
        c = np.array(g.representative_point().coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2] + 100:
            continue
        x0, z0, x1, z1 = g.bounds
        shapely.prepare(g)
        place = "playground" if kind == "playground" else "park"
        spots = min(26, int(g.area / (260 if place == "playground" else 900)) + 1)
        for i in range(spots):
            key = ("park", t["osm"], i)
            for q in range(6):
                p = np.array([x0 + (x1 - x0) * rnd("x", *key, q), z0 + (z1 - z0) * rnd("z", *key, q)])
                if shapely.contains_xy(g, *p) and green(p):
                    break
            else:
                continue
            what = P.pick(place, key)
            if what in (None, "tent_small", "portable_toilet", "food_cart", "leaf_litter", "drinking_fountain", "bag_post"):
                continue
            h = 6.28 * rnd("h", *key)
            S = Scene(P, p, (np.sin(h), np.cos(h)), key, place)
            n += S.put(what, 0, 0)
            if what == "picnic_table":
                for j in range(int(2.4 * rnd("m", *key))):
                    S.put(what, (j + 1) * (2.9 + .6 * rnd("d", *key, j)), .5 * rnd("e", *key, j), jitter=.3)
    # at the paths, half a metre beside them
    for g, t in ways:
        if t.get("highway") not in ("footway", "path", "pedestrian", "cycleway") or t.get("footway") in ("sidewalk", "crossing") or g.length < 20 or t.get("tunnel") or t.get("bridge"):
            continue
        for i in range(int(g.length // 45) + 1):
            key = ("path", t["osm"], i)
            s = min(g.length - 1, 45 * (i + rnd("s", *key)))
            p, p2 = np.array(g.interpolate(max(0, s)).coords[0]), np.array(g.interpolate(max(0, s) + .5).coords[0])
            if near and np.hypot(*(p - near[:2])) > near[2]:
                continue
            u = (p2 - p) / max(1e-6, np.hypot(*(p2 - p)))
            side = 1 if rnd("d", *key) < .5 else -1
            r = np.array([u[1], -u[0]]) * side
            q = p + r * 2.1
            shore = wet(p)
            if not shore and not green(q) or rnd("no", *key) > (.55 if shore else .22):
                continue
            what = P.pick("waterfront", key) if shore else "drinking_fountain" if rnd("w", *key) < .3 else "bag_post" if rnd("w", *key) < .7 else "garden_bench"
            if masks().curb(*q) > -.4 or masks().in_building(*q):
                continue
            n += Scene(P, q, -r, key, "waterfront" if shore else "park").put(what, 0, 0)
    return n


def rear_yards(P, near, backs, behind):
    """Behind the houses: a grill, chairs, beds of vegetables, a rack of washing. Few see them from the street, but everybody from a hill."""
    n = 0
    for key, o, u, out, L, home in backs:
        if rnd("rear", *key) > (.42 if home else .16) or near and np.hypot(*(o - near[:2])) > near[2]:
            continue
        deep = behind(o, out)
        if deep < 2.8:
            continue
        k = (*key, "ry")
        g = items_ground.name(o + out * 1.4)
        if g in ("asphalt", "road") or not home:                                      # cars stand there, or a firm: bins, pallets
            P.group("alley" if home else "loading_dock", 1 + int(3 * rnd("n", *k)), k, o + out * .05, u, out, min(5, L), True, None, .6)
            n += 1
            continue
        P.group("yard", 1 + int(3 * rnd("n", *k)), k, o + out * .05, u, out, min(5, L), True, P.pick("yard", (*k, 0), None) if rnd("p", *k) < .7 else "raised_bed", .55)
        n += 1
        if deep > 5 and rnd("tb", *k) < .62:
            S = Scene(P, o, out, (*k, "t"), "yard")
            soft = items_ground.name(o + out * 4) in items_ground.SOFT
            big = "trampoline swing_set playhouse garden_shed greenhouse chicken_coop picnic_table hammock laundry_line fire_pit birdbath pergola garden_arch paddling_pool cornhole koi_pond koi_pond dog_house garden_oven garden_oven sundial" if soft else "garden_shed garden_shed hot_tub basketball_hoop playhouse firewood picnic_table patio_umbrella bistro_set fire_pit laundry_line adirondack garden_fountain pergola patio_sofa patio_set patio_set barrel_sauna sun_lounger"
            what = S.some(big, 0)
            if what in P.cat:
                back = what in ("garden_shed", "playhouse", "greenhouse", "chicken_coop", "dog_house", "garden_oven", "basketball_hoop", "firewood", "barrel_sauna")      # these face the house from the end of the yard
                d = P.cat[what]["size"][2] / 2
                v = min(deep - d - .5, 7.6 - d) if back else 2.6 + min(2.5, (deep - 5) * .5)
                S.put(what, (rnd("tu", *k) - .5) * L * .5, v, np.pi if back else 6.28 * rnd("tt", *k), jitter=.05 if back else .06)
                if soft and rnd("tb2", *k) < .3:
                    S.put(S.some("garden_shed picnic_table hammock raised_bed adirondack", 1), (rnd("tu2", *k) - .5) * L * .7, 3.4, np.pi / 2 * int(4 * rnd("tt2", *k)))
    return n


def run(P, near, fronts, polys, backs, rooms, trees):
    """fronts: [(building, key, a, u, n, L, ya, yb, d, has a garage)], polys: footprints, backs: rear walls (rears())."""
    tree = shapely.STRtree(polys)
    houses = lambda g: [polys[i] for i in tree.query(g, predicate="intersects")]  # noqa: E731
    m = masks()
    S = pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"]
    by = {}
    for want in ("grass", "sidewalk", "water"):
        g = [f[2] for f in S if f[3] == want]
        by[want] = shapely.STRtree(g)
    del S
    on = lambda name, p, r=0: len(by[name].query(shapely.Point(p) if not r else shapely.Point(p).buffer(r), predicate="intersects")) > 0  # noqa: E731
    P.on, P.rooms = on, rooms
    clear, halts = [], []
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            if k in ("hydrant", "hydrant_awss", "bus_stop_pole", "bus_shelter", "parklet", "bikeshare"):
                clear += [(r[0] + i * 256, r[2] + j * 256) for r in rows]
                halts += [(r[0] + i * 256, r[2] + j * 256) for r in rows if k in ("bus_stop_pole", "bus_shelter")]
    runs = free_kerb(P, clear, near)
    P.halts = [np.array(q) for q in halts]
    done = dict(kerb=len(runs), reno=renovations(P, runs, fronts))
    runs = [r for r in runs if P.free(r["c"], 1.0) and P.free(r["c"] + r["go"] * r["L"] * .3, 1.0) and P.free(r["c"] - r["go"] * r["L"] * .3, 1.0)]
    done["parklets"] = parklets(P, near, runs, rooms)
    runs = [r for r in runs if P.free(r["c"], 1.0) and P.free(r["c"] + r["go"] * r["L"] * .3, 1.0) and P.free(r["c"] - r["go"] * r["L"] * .3, 1.0)]
    done["works"] = street_works(P, runs)
    runs = [r for r in runs if P.free(r["c"], 1.0) and P.free(r["c"] + r["go"] * r["L"] * .3, 1.0) and P.free(r["c"] - r["go"] * r["L"] * .3, 1.0)]
    done["wheels"] = items_wheels.kerb(P, runs, rooms)
    runs = [r for r in runs if P.free(r["c"], 1.0)]
    done["corner"] = items_corner.run(P, near, fronts, runs, items_poi.Fronts(fronts), Scene, right_of)
    done["busy"] = items_busy.run(P, near, fronts, [r for r in runs if P.free(r["c"], 1.0)], items_poi.Fronts(fronts), Scene, trees)
    done["trades"] = items_trades.run(P, near, fronts, [r for r in runs if P.free(r["c"], 1.0)], items_poi.Fronts(fronts), Scene)
    done["city"] = items_city.run(P, near)
    done["flowers"] = flower_stands(P, near, fronts)
    done["markets"] = markets(P, near, houses)
    done["vendors"] = vendors(P, fronts)
    done["quays"] = quays(P, near)
    done["addresses"] = items_poi.run(P, fronts, near)
    done["wild"] = items_hills.run(P, near, fronts, polys, rooms)
    done["over"] = items_over.garlands(P, near, fronts, trees)
    done["shoes"] = items_over.shoes(P, near)
    done["water"] = items_over.water(P, near)
    done["sites"] = sites(P, near, houses, lambda p: m.curb(*p) < 0 and not m.in_building(*p) and on("sidewalk", p, .5))

    def wall(p, t, side):
        """The wall beside a point of an alley: middle of a piece of it, along, outwards, length."""
        r = np.array([t[1], -t[0]]) * side
        ray = shapely.LineString([p, p + r * 9])
        best = None
        for i in tree.query(ray, predicate="intersects"):
            q = np.array(polys[i].exterior.coords)
            for a, b in zip(q, q[1:]):
                L = np.hypot(*(b - a))
                if L < 1.6:
                    continue
                u = (b - a) / L
                if abs(u @ t) < .95:
                    continue
                out = np.array([u[1], -u[0]])
                out = out if out @ r < 0 else -out
                d = (a - p) @ -out
                s = (p - r * 0 - a) @ u
                if 1.4 < d < 9 and .8 < s < L - .8 and (best is None or d < best[0]):
                    best = (d, a + u * s, np.array([out[1], -out[0]]), out, 2 * min(s, L - s))
        return best and best[1:]
    done["alleys"] = alleys(P, near, wall)
    done["courts"] = items_courts.courts(P, near)
    done["art"] = items_courts.art(P, near)
    done["petrol"] = items_courts.stations(P, near)
    done["carts"] = items_courts.carts(P, near)
    done["bays"] = items_courts.bays(P, near)
    done["on bays"] = items_wheels.lots(P, near)
    done["lots"] = lots(P, near, houses)
    done["parks"] = parks(P, near, lambda p: on("grass", p), lambda p: on("water", p, 22))

    def behind(o, out):
        """How far it is from a rear wall to the next house, up to 9 m."""
        ray = shapely.LineString([o + out * .4, o + out * 9])
        return min([9.0] + [polys[i].distance(shapely.Point(o + out * .4)) + .4 for i in tree.query(ray, predicate="intersects")])
    done["rear"] = rear_yards(P, near, backs, behind)
    done["fair"] = items_fair.run(P, near, runs, rooms, Scene)                       # last, so that all the others stay where they were
    return done

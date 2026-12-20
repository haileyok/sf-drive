"""Parked cars along the curbs: legal places only, lying on the hill, with the city's mix of bodies and colours."""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np

from common import WORK
from streets_base import Props, base, ground, in_core, log, masks, rnd, signs, tree_of
from streets_data import right_of

#        length, width, share
BODY = [(4.85, 1.84, .16), (4.30, 1.79, .13), (4.65, 1.86, .24), (5.05, 2.00, .11), (4.70, 1.85, .10), (4.58, 1.78, .08), (5.80, 2.03, .06),
        (5.95, 2.05, .04), (3.95, 1.75, .05), (4.70, 1.72, .04), (5.15, 1.99, .05)]
CUM = np.cumsum([b[2] for b in BODY]) / sum(b[2] for b in BODY)
PAINT = [(0xE9EAE8, .23), (0x101214, .19), (0x55595E, .17), (0xA9ADB1, .14), (0x2B3F5C, .09), (0x7C1D1F, .05), (0x3C4F7A, .03), (0x2F4238, .03),
         (0xC9C3B4, .02), (0x6E5F4C, .015), (0x8FA7B4, .015), (0xB5562A, .01), (0xD9B23A, .005), (0x5A6B52, .01)]
PC = np.cumsum([p[1] for p in PAINT]) / sum(p[1] for p in PAINT)


def run(nopark: list, crowd: list) -> Props:
    P, stat, m = Props(), defaultdict(int), masks()
    g, bands = base()
    stop = tree_of([n[:2] for n in nopark])
    rad = np.array([n[2] for n in nopark])
    moto = [r["p"] for r in signs() if "MOTORCYCLE PRK" in (r.get("legend") or "") and r["sd"] < 2.6]
    mt = tree_of(moto)
    bt = tree_of([b["c"] for b in bands])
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
                track = e.bike.get(side) == "track"
                lat = (min(d, 2.6) if not track else 2.6) - 0.22
                if angled:
                    if d < 2.2:
                        continue
                    ang = np.pi / 2 if pk["type"] == "perp" else np.radians(52)
                    q = inn + r * (min(d, 3.2) - 0.35 - (L0 / 2) * np.sin(ang) - (W0 / 2) * abs(np.cos(ang)))
                    f = t * go * np.cos(ang) + r * np.sin(ang)
                    if rnd("back", *key) < 0.25:
                        f = -f
                else:
                    q = inn + r * (lat - W0 / 2)
                    f = t * go
                # nobody parks in front of a garage: on to the end of its kerb cut
                over = [(cuts[i]["p"] - q) @ t + cuts[i]["w"] / 2 for i in (ct.query_ball_point(q, 9) if ct else [])
                        if abs((cuts[i]["p"] - q) @ r) < 4.5 and abs((cuts[i]["p"] - q) @ t) < cuts[i]["w"] / 2 + (W0 if angled else L0) / 2 + 0.25]
                if over:
                    stat["kept clear for garages"] += 1
                    s = max(c + max(over) + 0.3, s - step + 0.3)
                    continue
                h = float(np.arctan2(*f)) + (rnd("yaw", *key) - 0.5) * 0.035
                fx, rx = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
                cor = np.array([q + fx * i * (L0 / 2 - 0.1) + rx * j * (W0 / 2 - 0.05) for i in (-1, 0, 1) for j in (-1, 1)])
                cd = m.curb(cor[:, 0], cor[:, 1])
                if cd.min() < 0.02:
                    stat["no room"] += 1
                    continue
                near = stop.query_ball_point(q, 20)
                if any(np.hypot(*(np.array(nopark[i][:2]) - q)) < rad[i] + (L0 / 2 if not angled else 1.3) for i in near):
                    stat["kept clear for hydrants, stops, docks"] += 1
                    continue
                if any(abs((bands[i]["c"] - q) @ bands[i]["t"]) < bands[i]["w"] / 2 + L0 / 2 + 1.0 and abs((bands[i]["c"] - q) @ bands[i]["u"]) < 16
                       and abs(bands[i]["t"] @ t) > 0.7 for i in bt.query_ball_point(q, 14)):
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
        col = 0xF0F1EF if k == 7 and rnd("van", *key) < 0.7 else _paint(rnd("paint", *key))
        for again in range(3):                      # chance alone makes rows of white cars, which look like one car copied
            if col not in last[-2:] or k == 7:
                break
            col = _paint(rnd("paint", again, *key))
        last.append(col)
        P.add("parked_car", x, float(ys.mean()), z, h, 1, k, col, round(pitch, 4), round(roll, 4))
    log("parked cars", len(P.rows["parked_car"]), "scooters", len(P.rows["scooter"]), dict(stat))
    return P


def _paint(u):
    return PAINT[int(np.searchsorted(PC, u))][0]

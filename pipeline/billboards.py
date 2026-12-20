"""Where the billboards stand: OSM's `advertising=billboard` nodes, put on the roof, the wall or the pole that lidar shows there.

  python billboards.py     -> public/data/billboards.json: [{x, y, z, heading, w, h, on: roof|wall|pole, lift, design}]
`y` is what it stands on (roof or street), `lift` the height of the panel's lower edge above that; the front looks along `heading`.
Run after the buildings: the legs of a roof board have to stand on the roof that is drawn.
"""
import json
from functools import lru_cache

import numpy as np

from common import OUT, WORK
from heightfield import NX, NZ, X0, Z0, H
from streets_base import base, in_core, log, masks, rnd
from streets_data import osm

FT = .3048
SIZES = {"bulletin": (48 * FT, 14 * FT), "poster": (24.5 * FT, 7.2 * FT)}
ADS = json.load(open(OUT.parent / "assets/billboards/ads.json")) if (OUT.parent / "assets/billboards/ads.json").exists() else {"bulletin": [0] * 40}
POINTS = {k: i * np.pi / 8 for i, k in enumerate("N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


@lru_cache(None)
def tile(i, j):
    f = OUT / f"buildings/{i}_{j}.json"
    if not f.exists():
        return []
    o = np.array([i * 256., j * 256.])
    return [(np.array(p["ring"]).reshape(-1, 2) + o, p["y1"], p["roof"]["type"] == "flat") for b in json.loads(f.read_text())["buildings"] for p in b["parts"] if p.get("roof")]


def around(p, r):
    """Roof parts near a point: (ring, height, flat)."""
    i, j = (np.floor(p / 256)).astype(int)
    return [q for a in (-1, 0, 1) for b in (-1, 0, 1) for q in tile(int(i + a), int(j + b)) if (q[0].min(0) < p + r).all() and (q[0].max(0) > p - r).all()]


def within(ring, q):
    a, b = ring, np.roll(ring, -1, 0)
    x, z = q[:, 0, None], q[:, 1, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        k = ((a[:, 1] > z) != (b[:, 1] > z)) & (x < (b[:, 0] - a[:, 0]) * (z - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0])
    return k.sum(1) % 2 == 1


def stand(p, h, w, hh, others):
    """The nearest place and turn for a roof board where every leg has a flat roof of one height under it."""
    parts = [q for q in around(p, 36) if q[2]]
    u, d = np.meshgrid(np.linspace(-.5, .5, 5) * (w - .6), [-.3, -.48 - hh * .62 - .2])
    u, d = u.ravel(), d.ravel()
    best = None
    for turn in np.radians([0, 8, -8, 16, -16, 25, -25, 35, -35]):
        a, c = np.sin(h + turn), np.cos(h + turn)
        legs = np.stack([d * a + u * c, d * c - u * a], 1)
        for r in np.arange(0, 19, 1.5):
            for k in np.arange(0, 2 * np.pi, np.pi / 8) if r else [0]:
                cost = r + abs(turn) * 14
                if best and cost >= best[0]:
                    continue
                q = p + r * np.array([np.sin(k), np.cos(k)])
                # back to back is fine, side by side needs room
                if any(np.hypot(*(q - o)) < (7.5 if np.cos(h + turn - g) < -.3 else (w + v) / 2 + 1) for o, g, v in others):
                    continue
                y = np.full(len(u), -1e9)
                for ring, top, _ in parts:
                    y = np.where(within(ring, q + legs), np.maximum(y, top), y)
                if y.min() > -1e8 and np.ptp(y) < .3:
                    best = (cost, q, h + turn, float(y.max()))
    return best


def run():
    g, _ = base()
    m, dsm = masks(), np.load(WORK / "dsm.npy", mmap_mode="r")
    assert dsm.shape == (NZ, NX), dsm.shape
    top = lambda x, z: float(np.median(dsm[int(z - Z0) - 1:int(z - Z0) + 2, int(x - X0) - 1:int(x - X0) + 2]))  # noqa: E731
    es = [e for e in g.edges if e.level == 0 and e.name and e.cls != "service" and e.line.len > 5]
    out, used, stat, placed = [], {}, {}, []
    for n in osm()["node"]:
        t = n["t"]
        if t.get("advertising") != "billboard":
            continue
        p = np.array(n["p"] if "p" in n else [n["x"], n["z"]], float)
        if not in_core([p], -20)[0]:
            continue
        # the street it is meant for: the busiest one within reach
        q = []
        for e in es:
            if np.abs(e.line.p - p).max(1).min() < 160:
                s, _, d = e.line.project([p])
                if d[0] < 70:
                    q.append((d[0] + 9 * e.rank, e, float(s[0])))
        if not q:
            stat["no street"] = stat.get("no street", 0) + 1
            continue
        _, e, s = min(q, key=lambda a: a[0])
        c = e.at(s, e.shift)
        to = c - p
        d = t.get("direction", "")
        if d in POINTS:
            h = POINTS[d]
        elif d.replace(".", "").isdigit():
            h = np.radians(float(d))
        else:
            # turned towards the traffic that comes along, not flat to the street
            u = e.line.tan(s) * (1 if rnd("way", *np.round(p)) < .5 or e.oneway else -1)
            v = to / max(np.hypot(*to), .1) + u * -1.1
            h = float(np.arctan2(*v))
        ground, roof, inside = float(H.sample(*p)), top(*p), bool(m.in_building(*p))
        big = np.hypot(*to) > 14 or e.rank <= 2 or rnd("size", *np.round(p)) < .35
        w, hh = SIZES["bulletin" if big else "poster"]
        near = around(p, 1.5) if inside or roof - ground > 3 else []
        if near and max(q[1] for q in near) - ground > 3:
            kind, spot = "roof", stand(p, h, w, hh, placed)
            if not spot and big:
                w, hh = SIZES["poster"]
                spot = stand(p, h, w, hh, placed)
            if not spot:
                stat["no room on the roof"] = stat.get("no room on the roof", 0) + 1
                continue
            _, p, h, y = spot
            # lidar often saw the real board: then its upper edge is known
            lift = roof - y - hh if hh + 1 < roof - y < hh + 11 else 1.2 + 1.5 * rnd("lift", *np.round(p))
        else:
            kind, y, lift = "pole", ground, 6.0 + 3.5 * rnd("lift", *np.round(p))
            # against a wall it hangs on the wall
            k = np.arange(0, 2 * np.pi, np.pi / 12)
            for r in (.6, 1.2, 1.8, 2.4):
                hit = [a for a in k if m.in_building(p[0] + r * np.sin(a), p[1] + r * np.cos(a))]
                if hit:
                    a = np.arctan2(np.mean(np.sin(hit)), np.mean(np.cos(hit)))
                    f = float(top(p[0] + 4 * np.sin(a), p[1] + 4 * np.cos(a)) - ground)
                    if f > 6:
                        kind, h, lift = "wall", float(a + np.pi), max(3.0, min(f - hh - .6, 7.0))
                        p = p + (r - .35) * np.array([np.sin(a), np.cos(a)])
                    break
        placed.append((np.array(p, float), h, w))
        i = int(rnd("ad", *np.round(p)) * len(ADS["bulletin"]))
        while used.get(i, 0) > len(out) // len(ADS["bulletin"]):              # every design once before any comes twice
            i = (i + 7) % len(ADS["bulletin"])
        used[i] = used.get(i, 0) + 1
        out.append({"x": round(float(p[0]), 2), "y": round(y, 2), "z": round(float(p[1]), 2), "heading": round(float(h), 3), "w": round(w, 2), "h": round(hh, 2),
                    "on": kind, "lift": round(float(lift), 2), "design": i, "street": e.name})
        stat[kind] = stat.get(kind, 0) + 1
    (OUT / "billboards.json").write_text(json.dumps(out))
    log("billboards", len(out), stat, "designs used", len(used))


if __name__ == "__main__":
    run()

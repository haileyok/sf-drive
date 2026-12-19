"""Traffic signals: which junctions have them (the city's list), poles, heads, phases, offsets.

Head groups: `"<signal>:<n>"` for the traffic of approach n, `"<signal>:<n>L"` for its protected left turn, `"<signal>:<n>P"` for the
crosswalk over leg n. A phase lists the groups that are green in it.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import cache

import numpy as np

from common import CORE, OUT
from streets_base import (Props, base, compass, ground, in_core, layer, log, masks, on_sidewalk, real_poles, rnd, signs, to_road, tree_of, xz)
from streets_data import norm_name, osm, right_of, unit

YELLOW, ALLRED = 3.5, 1.0


def angdiff(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


# ------------------------------------------------------------------ junctions

@cache
def osm_signals():
    """KD-tree and list of OSM's traffic signal nodes: the independent second source."""
    ns = [n for n in osm()["node"] if n["t"].get("highway") == "traffic_signals"]
    return tree_of([(n["x"], n["z"]) for n in ns]), ns


@cache
def signal_sites() -> list[dict]:
    """One dict per working signal of the city: {id, row, p, aps: approaches (in and out), mid}.

    The city has one row for a whole junction on Market Street, where the side streets often meet each other half a block away.
    Such a second crossing (named in the same row and with a signal in OSM) becomes a site of its own with its own phases.
    """
    g, bands = base()
    ot, _ = osm_signals()
    rows = [r for r in layer("signals") if r["g"] is not None and r.get("type") in ("SIGNAL", "FLASHER", "OTHER")]
    # two cable car crossings and one in Mission Bay are listed as flasher or other, but OSM has full signals there and the
    # sign inventory has signal poles
    rows = [r for r in rows if r["type"] == "SIGNAL" or ot.query(xz([r])[0])[0] < 12]
    q = xz(rows)
    keep = in_core(q, 60)
    rows, q = [r for r, k in zip(rows, keep) if k], q[keep]
    by_cl = defaultdict(list)
    for a in g.approaches:
        if a.edge.cls != "service" and a.edge.level == 0 or a.edge.rank <= 1:
            by_cl[a.cluster].append(a)
    tr = tree_of(q)
    named = [{norm_name(re.sub(r"\(.*?\)", "", r.get(f"street{n}") or "")) for n in (1, 2, 3, 4)} - {""} for r in rows]
    same = lambda a, b: a == b or len(min(a, b, key=len)) > 5 and (a.startswith(b) or b.startswith(a))        # noqa: E731
    own, extra = defaultdict(list), defaultdict(list)
    for c, aps in by_cl.items():
        nn = np.array([g.node[n] for n in g.clusters[c]["nodes"]])
        streets = {norm_name(a.edge.name) for a in aps} - {""}
        lit = min(ot.query(nn)[0].min(), min(ot.query(a.pos(0))[0] for a in aps))
        best = None
        for i in {i for w in tr.query_ball_point(nn, 62) for i in w}:
            d = np.hypot(*(nn - q[i]).T).min()
            sh = sum(any(same(a, b) for b in named[i]) for a in streets)
            main = d < (13 if sh < 2 else 27)
            also = lit < 14 and (sh >= 2 or sh == 1 and d < 36 or not streets and d < 27)
            if (main or also) and (best is None or d < best[0]):
                best = (d, i, main)
        if best:
            (own if best[2] else extra)[best[1]].append(c)
    sites = []
    for i, r in enumerate(rows):
        groups = [own.get(i, [])]
        for c in extra.get(i, []):
            v = np.array([g.clusters[c]["x"], g.clusters[c]["z"]])
            for grp in groups:
                if any(np.hypot(g.clusters[k]["x"] - v[0], g.clusters[k]["z"] - v[1]) < 26 for k in grp):
                    grp.append(c)
                    break
            else:
                groups.append([c])
        if not groups[0] and len(groups) > 1:
            groups = groups[1:]
        for n, grp in enumerate(groups):
            aps = [a for c in grp for a in by_cl[c]]
            p = q[i] if n == 0 else np.array([[g.clusters[c]["x"], g.clusters[c]["z"]] for c in grp]).mean(0)
            s = {"id": int(r["objectid"]) + 100000 * n, "row": r, "p": p, "aps": aps, "mid": False, "part": n}
            if n == 0 and (sum(a.inbound for a in aps) < 1 or "MIDBLOCK" in str([r.get(f"street{k}") for k in (1, 2, 3)])):
                s["aps"], s["mid"] = _midblock(g, bands, q[i], named[i]), True
            sites.append(s)
    return sites


class Mid:
    """Stand-in for an approach at a signalled crosswalk in the middle of a block."""

    def __init__(self, e, end, band, stop):
        self.edge, self.end, self.band, self.stop = e, end, band, stop
        t = e.line.tan(stop, 2.5) * (1 if end else -1)
        self.heading = float(np.arctan2(t[0], t[1]))
        want = 1 if end else -1
        self.lanes = [ln for ln in e.lanes if ln.kind in ("drive", "bus") and (ln.dir == want or getattr(e, "single", False) and not e.oneway)]
        self.inbound, self.outbound, self.cluster = bool(self.lanes), False, None

    pos = property(lambda self: lambda back=0.0, off=0.0: self.edge.at(
        np.clip(self.stop - back if self.end == 1 else self.stop + back, 0, self.edge.line.len), off if self.end == 1 else -off))
    dir = property(lambda self: np.array([np.sin(self.heading), np.cos(self.heading)]))
    right = property(lambda self: right_of(self.dir))

    @property
    def half(self):
        e = self.edge
        r, lf = e.width / 2 + e.shift, e.width / 2 - e.shift
        return (lf, r) if self.end == 1 else (r, lf)


def _midblock(g, bands, p, named):
    """Stop lines on both sides of a signalled crosswalk in the middle of a block."""
    ok = lambda e: e.cls != "service" and e.level == 0 and e.onroad        # noqa: E731
    near = [b for b in bands if np.hypot(*(b["c"] - p)) < 32 and ok(g.edges_by_id[b["edge"]])]
    sig = [b for b in near if b["signal"]] or near
    if not sig:
        # OSM has no crossing here: the crosswalk runs through the city's position of the signal
        es = [e for e in g.edges if ok(e) and np.hypot(*(e.line.at(np.linspace(0, e.line.len, 9)) - p).T).min() < 40]
        es = [e for e in es if e.line.project(p)[2][0] < 16]
        es = [e for e in es if norm_name(e.name) in named] or es
        for e in es:
            k = float(np.clip(e.line.project(p)[0][0], 0, e.line.len))
            t = e.line.tan(k, 3)
            b = {"c": e.at(k, e.shift), "u": right_of(t), "t": t, "a": -e.width / 2, "b": e.width / 2, "w": 4.0, "style": "bars", "color": "white",
                 "edge": e.id, "s": k, "way": 0, "signal": True, "score": 0.0, "stripes": 0.0, "id": len(bands), "ap": None}
            bands.append(b)
            sig.append(b)
    if not sig:
        return []
    b0 = min(sig, key=lambda b: np.hypot(*(b["c"] - p)))
    out = []
    for b in sig:
        if np.hypot(*(b["c"] - b0["c"])) > 24 or abs(b["t"] @ b0["t"]) < 0.8:
            continue
        e = g.edges_by_id[b["edge"]]
        for end in (0, 1):
            off = b["w"] / 2 + 1.2
            m = Mid(e, end, b, float(np.clip(b["s"] - off if end else b["s"] + off, 0, e.line.len)))
            if m.inbound:
                out.append(m)
    return out


# ------------------------------------------------------------------ phases

def _compatible(a, b):
    """May the traffic of two approaches move at the same time (turns yield)?"""
    d = angdiff(a.heading, b.heading)
    return d < np.radians(32) or d > np.radians(180 - 32)


def _protected(a, aps):
    """Does this approach get its own left-turn phase? Only with a left lane of its own against real opposing traffic."""
    if not a.lanes or a.edge.oneway and not any(angdiff(b.heading, a.heading) > 2.5 for b in aps if b is not a and b.inbound):
        return False
    lt = [ln for ln in a.lanes if ln.turn == "left"]
    thru = [ln for ln in a.lanes if ln.turn != "left"]
    opp = [b for b in aps if b is not a and b.inbound and angdiff(b.heading, a.heading) > np.radians(148)]
    return bool(lt) and len(thru) >= 1 and sum(len(b.lanes) for b in opp) >= 2 and a.edge.rank <= 3 and len(a.lanes) >= 3


def _crossable(leg, group, thr=np.radians(38)):
    """May people cross leg while the approaches in `group` (and their turns, which yield) move?"""
    for a in group:
        if a is leg or a.edge is leg.edge and a.end == leg.end:
            return False
        # straight-on traffic must neither come out of this leg nor drive into it
        d = angdiff(a.heading, leg.heading)
        if d < thr or d > np.pi - thr:
            return False
    return True


def zone_cycle(p, aps) -> int:
    ranks = [a.edge.rank for a in aps]
    names = " ".join({a.edge.name for a in aps})
    if any(n in names for n in ("Van Ness", "Embarcadero", "Octavia", "King Street", "Geary Boulevard")) or min(ranks, default=6) <= 1:
        return 90
    if "Market Street" in names:
        return 80
    x, z = p
    if x > -260 and (z - 0.98 * x) > 0 - 60:       # downtown, north of Market
        return 60
    if x > -260:                                # South of Market: wide streets
        return 70
    return 70


@cache
def plans() -> list[dict]:
    """Phases with the approaches, turns and crosswalks that run in them."""
    out = []
    for s in signal_sites():
        inb = [a for a in s["aps"] if a.inbound]
        if not inb:
            s["skip"] = "no approach"
            continue
        for k, a in enumerate(s["aps"]):
            a.gid = f"{s['id']}:{k}"
        # partition the approaches into phases of mutually compatible ones, the widest first
        groups = []
        for a in sorted(inb, key=lambda a: (a.edge.rank, -len(a.lanes), a.gid)):
            for grp in groups:
                if all(_compatible(a, b) for b in grp):
                    grp.append(a)
                    break
            else:
                groups.append([a])
        phases = []
        for grp in groups:
            left = [a for a in grp if _protected(a, s["aps"])]
            for a in left:
                a.left = True
            if left:
                phases.append({"through": [], "left": left, "legs": []})
            phases.append({"through": grp, "left": [], "legs": []})
        # crosswalks
        legs = [a for a in s["aps"] if a.band is not None]
        used = {}
        for a in legs:
            if id(a.band) in used:
                continue
            used[id(a.band)] = a
        legs = list(used.values())
        lost = []
        for leg in legs:
            ok = False
            for ph in phases:
                if ph["through"] and not s["mid"] and _crossable(leg, ph["through"]):
                    ph["legs"].append(leg)
                    ok = True
            if not ok:
                lost.append(leg)
        if lost:                    # an exclusive phase for people, as at the scrambles downtown
            phases.append({"through": [], "left": [], "legs": legs})
        out.append({**s, "phases": phases, "legs": legs})
    _timing(out)
    return out


def _timing(sites):
    for s in sites:
        C = zone_cycle(s["p"], s["aps"])
        need, want = [], []
        for ph in s["phases"]:
            long = max([b.band["b"] - b.band["a"] for b in ph["legs"]], default=0)
            ph["clear"] = int(np.ceil(max(long - 1.8, 0) / 1.2)) if ph["legs"] else 0
            if ph["left"]:
                need.append(8.0)
                want.append(0.35)
            elif not ph["through"]:
                need.append(6 + min(ph["clear"], 14))
                want.append(0.1)
            else:
                # people at the curb need 6 s of walk and time to cross, capped where a street has a refuge in the middle
                need.append(max(12.0, 6 + min(ph["clear"], 20) if ph["legs"] else 12.0))
                want.append(sum(max(len(a.lanes), 1) * (1.4 if a.edge.rank <= 3 else 1.0) for a in ph["through"]))
        lost = len(s["phases"]) * (YELLOW + ALLRED)
        if sum(need) + lost > 90:          # many phases: shorter ones, never below 7 s
            k = (90 - lost) / sum(need)
            need = [max(7.0, n * k) for n in need]
        while sum(need) + lost > C + 1e-6:
            C += 10
        spare = C - lost - sum(need)
        tw = sum(want)
        for ph, n, w in zip(s["phases"], need, want):
            ph["green"] = n + spare * w / tw
        greens = [round(ph["green"]) for ph in s["phases"]]
        greens[int(np.argmax(greens))] += C - lost - sum(greens)
        t = 0.0
        for ph, gr in zip(s["phases"], greens):
            ph["green"], ph["start"] = float(gr), t
            t += gr + YELLOW + ALLRED
        s["cycle"], s["offset"] = float(C), 0.0
        assert abs(t - C) < 1e-6, (s["id"], t, C)
    _offsets(sites)


def _offsets(sites):
    """Green waves: link neighbouring signals along each street and settle the strongest links first."""
    g, _ = base()
    owner = {}
    for i, s in enumerate(sites):
        for a in s["aps"]:
            if a.cluster is not None:
                owner[a.cluster] = i
    links = []
    for i, s in enumerate(sites):
        for a in s["aps"]:
            if a.cluster is None or not a.outbound:
                continue
            # follow the street away from the junction to the next signal
            e, end, T, L = a.edge, a.end, 0.0, 0.0
            for _ in range(12):
                if a.end == end and e is a.edge:
                    pass
                v = max(e.speed, 15) * 0.447 * 0.9
                L += e.line.len
                T += e.line.len / v
                n = e.a if end == 1 else e.b
                c = g.cluster[n]
                j = owner.get(c)
                if j is not None and j != i:
                    arr = next((b for b in sites[j]["aps"] if b.edge is e and b.end == 1 - end), None)
                    if arr is not None and arr.inbound:
                        w = (3.0 if e.oneway else 1.0) * (6 - min(e.rank, 5)) * len(arr.lanes) / (1 + L / 250)
                        links.append((w, i, j, a, arr, T))
                    break
                # straight on along the same street
                t = e.line.tan(e.line.len if end == 0 else 0.0) * (1 if end == 0 else -1)
                best = None
                for f, k in g.inc[n]:
                    if f is e or norm_name(f.name) != norm_name(e.name):
                        continue
                    u = f.line.tan(0.0 if k == 0 else f.line.len) * (1 if k == 0 else -1)
                    if u @ t > 0.7 and (not f.oneway or k == 0):
                        best = (f, k)
                if best is None:
                    break
                e, k = best
                end = k
    # potentials with union-find; the start of the green for the wave at j is offset-dependent: t' = t + offset
    par, pot = list(range(len(sites))), [0.0] * len(sites)

    def find(i):
        if par[i] == i:
            return i, 0.0
        r, p = find(par[i])
        par[i], pot[i] = r, pot[i] + p
        return r, pot[i]

    def start(s, a, out=False):
        for ph in s["phases"]:
            if any(b is a for b in ph["through"]):
                return ph["start"]
        if out:                     # the phase that sends traffic into this leg: the approach that points the same way
            for ph in s["phases"]:
                if any(angdiff(b.heading, a.heading) > np.radians(140) for b in ph["through"]):
                    return ph["start"]
        return None
    links.sort(key=lambda v: (-v[0], v[1], v[2]))
    n = 0
    for w, i, j, a, arr, T in links:
        if sites[i]["cycle"] != sites[j]["cycle"]:
            continue
        si = start(sites[i], a, True) if not any(b is a for ph in sites[i]["phases"] for b in ph["through"]) else None
        if si is None:
            for ph in sites[i]["phases"]:
                if any(angdiff(b.heading, a.heading) > np.radians(140) for b in ph["through"]):
                    si = ph["start"]
                    break
        sj = start(sites[j], arr)
        if si is None or sj is None:
            continue
        # off_j - off_i = s_j - s_i - T
        d = sj - si - T
        ri, pi = find(i)
        rj, pj = find(j)
        if ri == rj:
            continue
        par[rj] = ri
        pot[rj] = pi + d - pj
        n += 1
    for i, s in enumerate(sites):
        s["offset"] = round(find(i)[1] % s["cycle"], 1)
    log("signal links used for progression", n, "of", len(links))
    # how good are the waves: share of one-way links where a platoon arrives within the green
    ok = tot = 0
    for w, i, j, a, arr, T in links:
        if not arr.edge.oneway or sites[i]["cycle"] != sites[j]["cycle"]:
            continue
        for ph in sites[i]["phases"]:
            if any(angdiff(b.heading, a.heading) > np.radians(140) for b in ph["through"]):
                t = ph["start"] - sites[i]["offset"] + T + 2
                q = next((p for p in sites[j]["phases"] if any(b is arr for b in p["through"])), None)
                if q:
                    u = (t + sites[j]["offset"] - q["start"]) % sites[j]["cycle"]
                    ok += u < q["green"]
                    tot += 1
                break
    log(f"one-way links where the platoon meets a green: {ok}/{tot}")


# ------------------------------------------------------------------ poles and heads

def nearest_walk(want, reach):
    """Nearest point about 0.8 m behind a curb and outside buildings."""
    m = masks()
    r, a = np.meshgrid(np.arange(0.5, reach, 0.5), np.linspace(0, 2 * np.pi, 32, endpoint=False))
    q = np.asarray(want) + np.c_[(r * np.sin(a)).ravel(), (r * np.cos(a)).ravel()]
    sd = m.curb(q[:, 0], q[:, 1])
    ok = (sd < -0.55) & (sd > -1.3) & (m.bdist(q[:, 0], q[:, 1]) > 0.35)
    if not ok.any():
        return None
    q = q[ok]
    return q[np.hypot(*(q - want).T).argmin()]


class Poles:
    """Poles of one junction. Real ones (named by the sign inventory) attract the computed positions."""

    def __init__(self, real):
        self.p = [np.array(q) for q in real]
        self.real = len(self.p)
        self.kind = ["signal_post"] * len(self.p)
        self.used = [False] * len(self.p)
        self.face = [None] * len(self.p)

    def take(self, want, r_real, r_new, tall=False, avoid=()):
        best = None
        for i, q in enumerate(self.p):
            if i in avoid:
                continue
            d = np.hypot(*(q - want))
            if d < (r_real if i < self.real else r_new) and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            q, ok = on_sidewalk([want], 0.75, 5.0)
            if not ok[0]:
                w = nearest_walk(want, 9.0)
                if w is None:
                    return None
                q = [w]
            for i, o in enumerate(self.p):
                if np.hypot(*(o - q[0])) < 1.6:
                    best = (0, i)
                    break
            else:
                self.p.append(q[0])
                self.kind.append("signal_post")
                self.used.append(False)
                self.face.append(None)
                best = (0, len(self.p) - 1)
        i = best[1]
        self.used[i] = True
        if tall and self.kind[i] == "signal_post":
            self.kind[i] = "signal_pole"
        return i


def _far(a, off, m, reach):
    """First point on a sidewalk straight ahead of the stop line at lateral offset `off`, beyond the junction."""
    p0 = a.pos(0.0, off)
    d = a.dir
    k = np.arange(0.0, reach, 0.25)
    q = p0 + d * k[:, None]
    s = m.curb(q[:, 0], q[:, 1])
    seen = False
    for i in range(len(k)):
        if s[i] > 0.8:
            seen = True
        elif seen and s[i] < -0.7 and k[i] > 5:
            return q[i]
    return None


def heads():
    """(heads, Props with the poles, statistics)."""
    m = masks()
    props, out = Props(), []
    rp = real_poles()["SIGNAL POLE"]
    rt = tree_of(rp)
    arms = [r for r in signs() if r.get("sign_support") == "OVERHEAD MAST ARM" and r["dir"]]
    at = tree_of([r["p"] for r in arms])
    stat = defaultdict(int)
    for s in plans():
        ctr = np.array([a.pos(0) for a in s["aps"]]).mean(0)
        reach = max(np.hypot(*(a.pos(0) - ctr)) for a in s["aps"]) + 13
        poles = Poles(rp[rt.query_ball_point(ctr, reach)])
        near_arm = [arms[i] for i in at.query_ball_point(ctr, reach + 6)]
        s["poles"] = poles

        def put(i, a_heading, kind, y, group, mount, off=0.28, side=0.0, variant=0):
            """Head on pole i that faces traffic coming along a_heading."""
            f = a_heading + np.pi
            q = poles.p[i] + np.array([np.sin(f), np.cos(f)]) * off + np.array([np.cos(f), -np.sin(f)]) * side
            base_y = float(ground([poles.p[i]])[0])
            out.append({"group": group, "x": round(float(q[0]), 2), "y": round(base_y + y, 2), "z": round(float(q[1]), 2),
                        "heading": round(float((f + np.pi) % (2 * np.pi) - np.pi), 3), "kind": kind, "variant": variant, "mount": mount, "id": s["id"]})
            stat[kind] += 1

        for a in s["aps"]:
            if not a.inbound:
                continue
            lf, rt_ = a.half
            wide = a.edge.width
            tall = wide > 14.5 or a.edge.rank <= 2
            d = compass(a.heading)
            shared_l = a.edge.oneway and a.edge.shared[0 if a.end == 1 else 1]
            n0 = len(out)
            arm = any(r["dir"] == d for r in near_arm)
            yh = 4.7 if tall else 3.2
            # far right
            q = _far(a, rt_ + 0.9, m, 62) if not s["mid"] else a.pos(-(a.band["w"] + 2.6), rt_ + 0.8)
            i = poles.take(q, 6.0, 3.0, tall) if q is not None else None
            if i is not None:
                if arm:
                    # length: reach the middle of the traffic lanes
                    mid = np.mean([ln.offset for ln in a.lanes]) * (1 if a.end == 1 else -1)
                    lat = (poles.p[i] - a.pos(0)) @ a.right
                    want = lat - mid
                    v = 0 if want < 7 else 1 if want < 10.5 else 2
                    poles.kind[i], poles.face[i] = ("signal_mast", v), a.heading + np.pi
                    L = (6, 9, 12)[v]
                    f = a.heading + np.pi
                    along = np.array([np.cos(f), -np.sin(f)])          # local +x of a prop that faces the driver
                    for k, fr in enumerate((0.96,) if L < 9 else (0.97, 0.55)):
                        q2 = poles.p[i] + along * (L * fr) + np.array([np.sin(f), np.cos(f)]) * 0.22
                        yb = float(ground([poles.p[i]])[0]) + 6.1
                        out.append({"group": a.gid, "x": round(float(q2[0]), 2), "y": round(yb, 2), "z": round(float(q2[1]), 2),
                                    "heading": round(float((f + np.pi) % (2 * np.pi) - np.pi), 3), "kind": "signal_head_12bp", "variant": 0, "mount": "arm", "id": s["id"]})
                        stat["signal_head_12bp"] += 1
                    put(i, a.heading, "signal_head_12", 3.4, a.gid, "pole")
                    stat["mast arms"] += 1
                else:
                    put(i, a.heading, "signal_head_12", yh, a.gid, "pole")
            # far left
            q = (_far(a, -(lf + 0.9), m, 62) if not s["mid"] else a.pos(-(a.band["w"] + 2.6), -(lf + 0.8))) if not shared_l else None
            j = poles.take(q, 6.0, 3.0, tall, avoid=(i,) if i is not None else ()) if q is not None else None
            if j is not None:
                if getattr(a, "left", False):
                    put(j, a.heading, "signal_head_arrow", yh, a.gid + "L", "pole", side=0.0)
                    put(j, a.heading, "signal_head_12", yh - 1.25, a.gid, "pole")
                else:
                    put(j, a.heading, "signal_head_12" if tall else "signal_head_8", yh, a.gid, "pole")
            elif getattr(a, "left", False) and i is not None:
                put(i, a.heading, "signal_head_arrow", yh, a.gid + "L", "pole", side=0.42)
            # near right: always on wide streets, and where a far one is missing
            if tall or i is None or j is None or len(a.lanes) >= 2:
                q = a.pos(-0.7, rt_ + 0.8)
                k = poles.take(q, 4.5, 3.0, False)
                if k is not None and k not in (i, j):
                    put(k, a.heading, "signal_head_8" if not (i is None) else "signal_head_12", 2.95 if i is not None else 3.2, a.gid, "pole")
                elif i is None and k is not None:
                    put(k, a.heading, "signal_head_12", 3.2, a.gid, "pole")
            nh = sum(1 for h in out[n0:] if h["group"] == a.gid)
            if nh == 1:                     # the manual asks for two faces: use the near left corner
                k = poles.take(a.pos(-0.7, -(lf + 0.8)), 4.5, 3.0, False) if not shared_l else poles.take(a.pos(-0.7, rt_ + 0.8), 6.0, 3.0, False)
                last = poles.p[k] if k is not None else None
                if last is not None and all(np.hypot(h["x"] - last[0], h["z"] - last[1]) > 1.2 for h in out[n0:]):
                    put(k, a.heading, "signal_head_8", 2.95, a.gid, "pole")
                    nh = 2
            if nh == 0:
                # no sidewalk anywhere near: beside the lanes, rather than leave a signal that nobody can see
                poles.p.append(a.pos(-0.7, rt_ + 0.6))
                poles.kind.append("signal_post")
                poles.used.append(True)
                poles.face.append(None)
                put(len(poles.p) - 1, a.heading, "signal_head_12", 3.2, a.gid, "pole")
                stat["heads beside the lanes for want of a sidewalk"] += 1
                nh = 1
            stat[f"approaches with {min(nh, 3)}+ heads" if nh >= 3 else f"approaches with {nh} heads"] += 1
            a.nheads = nh
        # pedestrian heads: one at each end of a crosswalk, looking across it
        for leg in s["legs"]:
            b = leg.band
            for sgn, k in ((1, b["b"]), (-1, b["a"])):
                end = b["c"] + b["u"] * (k + sgn * 0.8)
                i = poles.take(end, 4.2, 4.2)
                if i is None:
                    stat["pedestrian heads without a place"] += 1
                    continue
                h = float(np.arctan2(*(b["u"] * sgn)))            # people walk towards this end along u*sgn
                put(i, h, "signal_head_ped", 2.45, leg.gid + "P", "pole", off=0.26)
        # the poles themselves
        for i, p in enumerate(poles.p):
            if not poles.used[i]:
                continue
            k, v = poles.kind[i], 0
            if isinstance(k, tuple):
                k, v = k
                h = poles.face[i]
            else:
                h = float(to_road([p])[0])
            props.add(k, p[0], float(ground([p])[0]), p[1], h, 1, v)
            stat[k] += 1
            stat["poles at a position from the inventory"] += i < poles.real
            stat["poles"] += 1
        # the controller cabinet, behind one corner
        if any(poles.used):
            i = max((i for i in range(len(poles.p)) if poles.used[i]), key=lambda i: rnd(s["id"], i))
            f = float(to_road([poles.p[i]])[0])
            for back, side in ((1.9, 1.6), (1.9, -1.6), (1.3, 2.4), (1.3, -2.4)):
                q = poles.p[i] - np.array([np.sin(f), np.cos(f)]) * back + np.array([np.cos(f), -np.sin(f)]) * side
                if m.curb(*q) < -1.4 and m.bdist(*q) > 0.7:
                    props.add("signal_cabinet", q[0], float(ground([q])[0]), q[1], f + np.pi, 1, int(rnd(s["id"], "cab") * 3))
                    break
    return out, props, stat


def check(sites) -> dict:
    """Conflicting movements must never be green together. Returns counts; raises on a conflict."""
    bad, pairs = [], 0
    for s in sites:
        t = 0.0
        spans = []
        for ph in s["phases"]:
            spans.append((t, t + ph["green"] + YELLOW, ph))
            t += ph["green"] + YELLOW + ALLRED
        assert abs(t - s["cycle"]) < 1e-6
        for i, (a0, a1, p) in enumerate(spans):
            for (b0, b1, q) in spans[i + 1:]:
                assert a1 + ALLRED <= b0 + 1e-6 or b1 + ALLRED <= a0 + 1e-6, "phases overlap"
            for x in range(len(p["through"])):
                for y in range(x + 1, len(p["through"])):
                    pairs += 1
                    if not _compatible(p["through"][x], p["through"][y]):
                        bad.append((s["id"], "vehicles"))
            for leg in p["legs"]:
                pairs += 1
                if p["through"] and not _crossable(leg, p["through"]):
                    bad.append((s["id"], "people"))
            if p["left"]:
                for a in p["left"]:
                    if any(b not in p["left"] for b in p["through"]) or p["legs"]:
                        bad.append((s["id"], "left"))
        # everybody gets a turn
        served = {id(a) for ph in s["phases"] for a in ph["through"]}
        for a in s["aps"]:
            if a.inbound and id(a) not in served:
                bad.append((s["id"], "never green"))
        for leg in s["legs"]:
            if not any(leg in ph["legs"] for ph in s["phases"]):
                bad.append((s["id"], "people never walk"))
    if bad:
        raise SystemExit(f"unsafe signals: {bad[:10]}")
    return {"signals": len(sites), "phases": sum(len(s["phases"]) for s in sites), "pairs checked": pairs, "conflicts": 0}


def write(sites, hd):
    inter = []
    core = [s for s in sites if in_core([s["p"]], 40)[0]]
    ids = {s["id"] for s in core}
    for s in core:
        ph = []
        for p in s["phases"]:
            grp = [a.gid for a in p["through"]] + [a.gid + "L" for a in p["left"]] + [a.gid + "P" for a in p["legs"]]
            ph.append({"green": p["green"], "yellow": YELLOW, "allred": ALLRED, "approaches": grp,
                       "walk": max(6.0, p["green"] - p["clear"]) if p["legs"] else 0, "clear": min(p["clear"], max(p["green"] - 6.0, 0)) if p["legs"] else 0})
        r = s["row"]
        inter.append({"id": s["id"], "x": round(float(s["p"][0]), 2), "z": round(float(s["p"][1]), 2), "cycle": s["cycle"], "offset": s["offset"],
                      "phases": ph, "name": " & ".join(x.title() for x in (r.get("street1"), r.get("street2")) if x),
                      "approaches": [{"group": a.gid, "edge": a.edge.id, "end": a.end, "stop": round(a.stop, 1), "heading": round(a.heading, 3),
                                      "left": a.gid + "L" if getattr(a, "left", False) else None} for a in s["aps"] if a.inbound]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals.json").write_text(json.dumps({"intersections": inter, "heads": [h for h in hd if h["id"] in ids]}, separators=(",", ":")))
    log("signals.json", len(inter), "junctions", len([h for h in hd if h["id"] in ids]), "heads", (OUT / "signals.json").stat().st_size // 1024, "KB")


def run() -> Props:
    p = plans()
    log("signal check", check(p))
    for s in signal_sites():
        if s.get("skip"):
            log("signal without approaches:", s["row"].get("street1"), s["row"].get("street2"), s["row"].get("street3"), s["p"].round())
    hd, props, stat = heads()
    write(p, hd)
    log(dict(stat))
    return props


if __name__ == "__main__":
    import collections
    run()
    log("phases per junction", collections.Counter(len(s["phases"]) for s in plans()), "cycles", collections.Counter(s["cycle"] for s in plans()))

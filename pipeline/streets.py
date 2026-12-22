"""Rebuild everything of the STREETS track: road graph, signals, props, markings, lamp map.

  python streets.py              # all of it (about 5 minutes; slow inputs are cached in WORK/streets)
  python streets.py props lamps  # only these parts: graph signals props lamps markings check
"""
from __future__ import annotations

import json
import sys

import numpy as np

from common import OUT, tile_id, tiles
from streets_base import Props, base, in_core, log


def write_graph():
    g, _ = base()
    from streets_signals import plans
    sig, grp = {}, {}
    for s in plans():
        for a in s["aps"]:
            if a.cluster is not None:
                sig[a.cluster] = s["id"]
                grp[a.edge.id, a.end] = (a.gid, bool(getattr(a, "left", False)))
    from streets_signs import stops
    stop = {(s["a"].edge.id, s["a"].end) for s in stops() if s["a"] is not None}
    edges, used = [], set()
    for e in g.edges:
        if not in_core(e.p, 150).any():
            continue
        used |= {e.a, e.b}
        ctl = []
        for end in (0, 1):
            k = (e.id, end)
            ctl.append({"type": "signal", "group": grp[k][0], **({"left": grp[k][0] + "L"} if grp[k][1] else {})} if k in grp
                       else {"type": "stop"} if k in stop else {"type": "none"})
        edges.append({"id": e.id, "a": e.a, "b": e.b, "name": e.name, "cls": e.cls, "oneway": e.oneway, "speed": e.speed, "level": e.level,
                      "width": round(e.width, 2), "shift": round(e.shift, 2), "trim": [round(t, 1) for t in e.trim], "ctl": ctl,
                      "lanes": [{"dir": ln.dir, "offset": round(ln.offset, 2), "width": round(ln.width, 2), "kind": ln.kind, **({"turn": ln.turn} if ln.turn else {})} for ln in e.lanes],
                      "points": [[round(float(x), 2), round(float(z), 2)] for x, z in e.p]})
    stopcl = {g.cluster[g.edges[i].b if end else g.edges[i].a] for i, end in stop}
    nodes = []
    for n in sorted(used):
        c = g.cluster[n]
        ctl = "signal" if c in sig else "stop" if c in stopcl else "none"
        nodes.append({"id": n, "x": round(float(g.node[n][0]), 2), "z": round(float(g.node[n][1]), 2), "control": ctl, "junction": c,
                      **({"signal": sig[c]} if c in sig else {})})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "roadgraph.json").write_text(json.dumps({"nodes": nodes, "edges": edges}, separators=(",", ":")))
    log("roadgraph.json", len(nodes), "nodes", len(edges), "edges", (OUT / "roadgraph.json").stat().st_size // 1024, "KB")


# of two at one place the later one goes: sources overlap, and streets that meet both ask for the same thing (metres)
ALONE = {"fire_alarm_box": .9, "hydrant": .9, "hydrant_awss": .9, "mailbox": .5, "meter": .4, "paystation": .9, "bollard": .5, "bus_stop_pole": .9, "signal_cabinet": .9, "utility_pole": .9,
         "muni_pole": .9, **{f"lamp_{k}": .9 for k in ("acorn", "cobra", "dragon", "golden_triangle", "path_of_gold", "wood_arm")}}


def singles(rows):
    """Rows of one tile or of all, by kind, without the second of two at one place. Returns how many went."""
    from scipy.spatial import cKDTree
    gone = 0
    for k, far in ALONE.items():
        a = rows.get(k)
        if not a or len(a) < 2:
            continue
        out = set()
        for i, j in sorted(cKDTree([(r[0], r[2]) for r in a]).query_pairs(far)):
            if i not in out:
                out.add(j)
        rows[k] = [r for n, r in enumerate(a) if n not in out]
        gone += len(out)
    return gone


def gather(sig):
    """Signs, lamps, furniture, trees, cars, in the order of who may push whom."""
    import streets_cable
    import streets_cars
    import streets_furniture
    import streets_hand
    import streets_landmarks
    from heightfield import H
    import streets_lamps
    import streets_lanes
    import streets_signs
    import streets_tidy
    import streets_trees
    P = Props()
    P.merge(sig)
    poles = [r for k in ("signal_post", "signal_pole", "signal_mast", "signal_mast_lamp") for r in sig.rows[k]]
    signs, carry, stat = streets_signs.run(None, poles)
    log("signs", dict(stat))
    P.merge(signs)

    def solid(p, kinds):
        return [(r[0], r[2], w) for k, w in kinds for r in p.rows.get(k, [])]
    hard = solid(P, [("signal_post", .2), ("signal_pole", .2), ("signal_mast", .3), ("signal_mast_lamp", .3), ("signal_cabinet", .6), ("sign_post", .1)])
    lamps = streets_lamps.run(carry, hard)
    P.merge(lamps)
    hard += solid(lamps, [(k, .25) for k in lamps.rows])
    fur, room, nopark = streets_furniture.run(hard)
    P.merge(fur)
    trees = streets_trees.run(hard + [(x, z, r) for x, z, r in room.p])
    P.merge(trees)
    P.merge(streets_cars.run(nopark, [(r[0], r[2]) for rows in P.rows.values() for r in rows]))
    P.merge(streets_cable.run())
    log("two at one place", singles(P.rows))
    log("one pole", dict(streets_tidy.tidy(P.rows)))
    g = json.loads((OUT / "roadgraph.json").read_text())
    log("lanes", dict(streets_lanes.free(P.rows, g["edges"])))
    streets_lanes.put(OUT / "roadgraph.json", g)
    log("landmarks", streets_landmarks.clear(P.rows))
    log("by hand", streets_hand.put(P.rows, lambda x, z: float(H.sample(x, z))))
    return P


def props(sig):
    P = gather(sig)
    d = OUT / "props"
    d.mkdir(parents=True, exist_ok=True)
    T = P.tiles()
    size = 0
    for i, j in tiles():
        f = d / f"{tile_id(i, j)}.json"
        f.write_text(json.dumps(T.get(tile_id(i, j), {}), separators=(",", ":")))
        size += f.stat().st_size
    log("props", {k: len(v) for k, v in sorted(P.rows.items())}, f"{size / 1e6:.1f} MB in {len(T)} tiles")
    return P


def main(parts):
    every = not parts
    from streets_signals import run as signals
    if every or "graph" in parts:
        write_graph()
    P = None
    if every or {"signals", "props", "lamps", "check"} & set(parts):
        sig = signals()
        P = props(sig)
    if every or "lamps" in parts:
        from streets_lamps import write
        write(P)
    if every or "markings" in parts:
        import streets_markings
        streets_markings.run()
    if every or "check" in parts:
        import streets_check
        streets_check.run(P)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main(sys.argv[1:])

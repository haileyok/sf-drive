"""Ring A of the ground at its finest, from the round7 near tiles: writes <out>/<i>_<j>.sfm (the tiles less what was rebuilt) and <out>/fine.sfm
(everything rebuilt, world coordinates less nothing: positions are world metres, the exporter moves them).
With --box any other region (world metres): the city's tiles are built as one region with some 40 m round them, then split.py cuts it.

  python build.py <out dir> [--box x0,z0,x1,z1]
  python build.py ~/scratch-ref/sf-drive/engine/cache/tiles_r0 --box 406,1711,1254,2559      (tiles -1..1 x -1..1)
"""
from __future__ import annotations

import geos_guard  # noqa: F401  (every shapely overlay tried again on a grid of 0.1 mm, then 1 mm, where GEOS gives up)

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import shapely

import tiles
from tiles import load, Heights, RING_A, TILE
from geo import footprint, polys, rng_at, runs, triangulate
import paint as pt
import slabs as sl
import tactile
import kerbs as kb
import stencils
import covers as cv
import mend
import gutters as gt
import potholes as ph
import paving as pv
import stairs as st
import cutout as co
import sfm

def tiles_of(box):
    """The round's tiles under a box that it has near files for."""
    return [(i, j) for i in range(int(box[0] // TILE), int(box[2] // TILE) + 1) for j in range(int(box[1] // TILE), int(box[3] // TILE) + 1)
            if (tiles.R7 / "data/ground" / f"{i}_{j}.sfm").exists()]


def beds(wear):
    """Outlines of the soil beds round trees (roadwear.py), each as a polygon, with what edges and fills it (from the uv code)."""
    out = []
    for m in wear:
        if m.name != "bed":
            continue
        g = footprint([m], up=0.0)
        for p in polys(g, 0.05):
            out.append(p)
    return out


# ITEMS' trees (trees@<i>_<j>/rows.json, trunk = radius at 1 m): a street tree on the walk with no bed of roadwear.py's under it gets a square
# well, at least WELL m and wide enough for its trunk; a bed too small for the trunk standing in it is widened the same way
TREES = Path(os.environ.get("SF_TREE_ROWS", Path.home() / "scratch-ref/sf-drive/work/items/trees/stage"))
WELL, ROOM, MOST = 1.2, 0.25, 2.5         # m: the least side; soil round the trunk; the largest side
FROZEN = Path(__file__).with_name("tree_wells.json")   # wells made before: a tree standing in one keeps it as it is


def street_trees(box):
    """ITEMS' street trees in the box: [(x, z, trunk radius)]."""
    rows = []
    for f in sorted(TREES.glob("trees@*/rows.json")):
        rows += [(r["x"], r["z"], float(r.get("trunk") or 0.25)) for r in json.loads(f.read_text())
                 if not r.get("park") and box[0] <= r["x"] <= box[2] and box[1] <= r["z"] <= box[3]]
    return np.array(rows).reshape(-1, 3)


def tree_wells(box, Wa, B, kerbs, R):
    """B with wells for ITEMS' street trees: new ones (square, sides along the nearest kerb run) where a tree on the walk has no bed within
    0.3 m, wider ones where the trunk (+ 10 cm) reaches past its bed's edge; kept off the road (35 cm: the kerb) and the other beds. A tree
    too near the kerb for its well gets the well moved back from the kerb by up to 1 m (the tree is to stand at the well's middle). A well
    may reach over the walk's back edge: whoever lays the floor there goes round it. A tree standing in one of the wells of FROZEN keeps
    that well as it is (ITEMS moves its trees to the wells' middles, which would otherwise move some wells again). Returns (beds, new,
    widened, {well's wkb: tree x, z})."""
    rows = []
    for f in sorted(TREES.glob("trees@*/rows.json")):
        rows += [r for r in json.loads(f.read_text()) if not r.get("park") and box[0] <= r["x"] <= box[2] and box[1] <= r["z"] <= box[3]]
    if not rows or not kerbs:
        return B, 0, 0, {}
    B = list(B)
    tree = shapely.STRtree(B) if B else None
    A = np.array([a for a, _ in kerbs]); D = np.array([b - a for a, b in kerbs])
    road = R.buffer(0.35)
    new, wide, made = [], 0, {}
    frozen = [shapely.Polygon(w["ring"]) for w in json.loads(FROZEN.read_text())["wells"]] if FROZEN.exists() else []
    ftree = shapely.STRtree(frozen) if frozen else None
    for r in rows:
        p = np.array([r["x"], r["z"]])
        pt = shapely.Point(p)
        if not Wa.contains(pt):
            continue
        near = list(tree.query(pt, predicate="dwithin", distance=0.3)) if tree is not None else []
        trunk = float(r.get("trunk") or 0.15)
        if near and min(B[k].exterior.distance(pt) for k in near) >= trunk + 0.1 and any(B[k].contains(pt) for k in near):
            continue
        hit = [frozen[j] for j in ftree.query(pt, predicate="within")] if ftree is not None else []
        if hit:
            got = [hit[0]]
            made[got[0].wkb] = (r["x"], r["z"])
            if near:
                for j in near:
                    B[j] = got[0]
                wide += 1
            else:
                new.append(got[0])
            continue
        h = min(max(WELL / 2, trunk + ROOM), MOST / 2)
        t = np.clip(((p - A) * D).sum(1) / np.maximum((D * D).sum(1), 1e-9), 0, 1)
        k = np.argmin(np.hypot(*(A + t[:, None] * D - p).T))
        d = D[k] / np.hypot(*D[k]); n = np.array([-d[1], d[0]])
        if R.distance(shapely.Point(p + 0.5 * n)) < R.distance(shapely.Point(p - 0.5 * n)):
            n = -n                                                      # n points away from the road
        c = p + min(max(0.0, 0.35 + h - R.distance(pt)), 1.0) * n
        sq = shapely.Polygon([c + h * (sa * d + sb * n) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        others = [B[j] for j in (tree.query(sq.buffer(0.2)) if tree is not None else []) if j not in near]
        sq = shapely.union_all([sq] + [B[j] for j in near]).difference(shapely.union_all([road] + [o.buffer(0.15) for o in others]))
        got = [q for q in polys(sq, 0.05) if q.contains(shapely.Point(c))]
        if not got:
            continue
        made[got[0].wkb] = (r["x"], r["z"])
        if near:
            for j in near:
                B[j] = got[0]                     # (the same polygon for every bed it took in: duplicates go below)
            wide += 1
        else:
            new.append(got[0])
    uniq = {q.wkb: q for q in B + new}
    return list(uniq.values()), len(new), wide, made


LOAD = float(os.environ.get("SF_FINE_LOAD", 96.0))     # m round the box whose round tiles are read: a block or a kerb that reaches out of
                                                       # the box comes whole, as in the build of the box next to it


def plain(out, TILES, G, marks, Wr, t0):
    """A box without a kerb in it (the bay, the middle of a park, the far land): nothing to rebuild, so its tiles go as the round has them, as
    the plain finish takes them (the paint, and of roadwear's the cracks, patches, beds and bays too: ground_plain.TAKE), with an empty fine.sfm
    and nothing for the others to place."""
    for t in TILES:
        keep = []
        wear = [m for m in Wr[t] if m.name in ("tar", "patch", "bed") or (m.name == "bays" and m.material.startswith("paint_"))]
        for m in G[t] + marks[t] + wear:
            d = dict(name=m.name, material=m.material, position=m.V - [t[0] * TILE, 0, t[1] * TILE], normal=m.N, index=m.F)
            if m.uv is not None:
                d["uv"] = np.asarray(m.uv, np.float32)
            if m.color is not None:
                d["color"] = np.asarray(m.color)
            keep.append(d)
        sfm.write(out / f"{t[0]}_{t[1]}.sfm", keep)
    stencils.atlas(out / "kerb_letters.png")
    (out / "covers.json").write_text(json.dumps({"dips": []}))
    (out / "places.json").write_text(json.dumps({"frame": "world x, z, y in metres", "wells": [], "lids": [], "kerbs": [], "flights": [], "paving": []}))
    sfm.write(out / "fine.sfm", [])
    print(f"no kerb in the box: its tiles as the round has them; written {out}; {time.time() - t0:.1f} s", flush=True)


def main(out, box=RING_A):
    t0 = time.time()
    TILES = tiles_of((box[0] - LOAD, box[1] - LOAD, box[2] + LOAD, box[3] + LOAD))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    G = {t: load(*t) for t in TILES}
    Wr = {t: load(*t, what="wear") for t in TILES}
    marks = {t: load(*t, what="markings") for t in TILES}
    walk = [m for t in TILES for m in G[t] if m.name == "sidewalk"]
    road = [m for t in TILES for m in G[t] if m.material == "asphalt"]
    area = shapely.box(*box)
    W = footprint(walk)
    comps = [p for p in polys(W, 0.5) if p.intersects(area)]
    Wa = shapely.union_all(comps)
    R = footprint(road)
    kerbs = []
    for p in polys(R, 1.0):
        if p.distance(Wa) > 2:
            continue
        p = shapely.orient_polygons(p)                          # runs go the same way round in every build
        for r in (p.exterior, *p.interiors):
            kerbs += runs(np.asarray(r.coords))
    if not kerbs:
        return plain(out, TILES, G, marks, Wr, t0)
    B = [b for t in TILES for b in beds(Wr[t])]
    B = [b.intersection(Wa.buffer(-0.05)) for b in B if b.intersects(Wa)]
    B = [p for b in B for p in polys(b, 0.05)]
    B, n_new, n_wide, for_tree = tree_wells(box, Wa, B, kerbs, R)
    trees = np.array([b.centroid.coords[0] for b in B]) if B else np.zeros((0, 2))
    ST = street_trees(box)                                  # each bed's tree's trunk (ITEMS' within 1 m of its middle, else 25 cm): roots lift by it
    if len(trees) and len(ST):
        from scipy.spatial import cKDTree
        d, k = cKDTree(ST[:, :2]).query(trees)
        trees = np.column_stack([trees, np.where(d < 1.0, ST[k, 2], 0.25)])
    wells = list(B)
    print(f"{len(comps)} pieces of walk, {Wa.area:.0f} m2; {len(kerbs)} kerb runs; {len(B)} beds ({n_new} new and {n_wide} widened for ITEMS' trees); {time.time() - t0:.1f} s", flush=True)
    surface = sl.Surface(Heights(walk))
    rng = np.random.default_rng(7)
    # the lids, boxes and grates that ITEMS sets into the ground: the slabs are cut round those in the walk
    C = cv.rows(box)
    # over the city's nine tiles ITEMS lays its own grates on the wells and drops its placement's grates within 1.3 m of one (laid round
    # round7's trunks before there were wells): no box for those
    if wells:
        wt = shapely.STRtree(wells)
        C = [c for c in C if not (c.kind == "tree_grate" and cv.CITY[0] <= c.plan.centroid.x < cv.CITY[2] and cv.CITY[1] <= c.plan.centroid.y < cv.CITY[3]
                                  and len(wt.query(c.plan.centroid, predicate="dwithin", distance=1.3)))]
    boxes = cv.walk_boxes(C, Wa)
    print(f"covers: {len(C)}, {len(boxes)} in the walk", flush=True)
    # walks of brick and stone (Jackson Square), and walks laid as stairs where they climb too steeply (Kearny's Macchiarini Steps): the slabs
    # keep off them
    PZ = pv.zones(Wa, box)
    SZ = st.zones(Wa, surface, box)
    taken = [z for z, _, _ in PZ] + [z for z, _, _ in SZ]
    tops, walls, bottoms, n = sl.slabs(Wa, kerbs, B + boxes + taken, trees, rng, surface)
    M = sl.meshes(tops, walls, bottoms, surface)
    print(f"{n} slabs; " + ", ".join(f"{k} {len(v[2])} t" for k, v in M.items()) + f"; {time.time() - t0:.1f} s", flush=True)
    more, units = {}, 0
    for z, pattern, axis in PZ:
        got, k = pv.lay(z, pattern, kerbs, axis, B + boxes, trees, surface, rng_at(51, z.centroid.coords[0]))
        units += k
        for name, v in got.items():
            more.setdefault(name, []).append(v)
    flights, nsteps = st.build(SZ, surface, rng)
    for name, v in flights.items():
        more.setdefault(name, []).append(v)
    for name, vs in more.items():
        base, F = 0, []
        for v in vs:
            F.append(v[2] + base); base += len(v[0])
        M[name] = tuple(np.concatenate([v[q] for v in vs]) if q != 2 else np.concatenate(F) for q in range(len(vs[0])))
    print(f"paving: {len(PZ)} pieces, {units} units; stairs: {len(SZ)} flights, {nsteps} treads; "
          + ", ".join(f"{k} {len(M[k][2])} t" for k in more) + f"; {time.time() - t0:.1f} s", flush=True)
    # beds: the soil 4 cm down, walls from the joint
    soil_V, soil_N, soil_F, side = [], [], [], []
    n0 = 0
    for b in B:
        V2, F = triangulate(b)
        y = surface(V2) - 0.045
        soil_V.append(np.column_stack([V2[:, 0], y, V2[:, 1]])); soil_N.append(np.tile([0, 1.0, 0], (len(V2), 1))); soil_F.append(F + n0); n0 += len(V2)
        for r, ext in [(b.exterior, True), *((q, False) for q in b.interiors)]:
            c = np.asarray(r.coords)[:-1]
            if r.is_ccw == ext:                       # this time the wall faces into the bed
                c = c[::-1]
            side.append((c, surface(c) - sl.DEPTH, surface(c) - 0.045))
    M["bed soil"] = (np.concatenate(soil_V), np.concatenate(soil_N), np.concatenate(soil_F)) if soil_V else None
    # under each box in the walk a floor at the joints' depth, so that nothing shows through before its lid is there
    Vs, Fs, n0 = [], [], 0
    for b in boxes:
        V2, F = triangulate(b)
        if len(F):
            Vs.append(np.column_stack([V2[:, 0], surface(V2) - sl.DEPTH, V2[:, 1]])); Fs.append(F + n0); n0 += len(V2)
    M["box floor"] = (np.concatenate(Vs), np.tile([0, 1.0, 0], (n0, 1)), np.concatenate(Fs)) if Vs else None
    Vs, Ns, Fs, n0 = [], [], [], 0
    for c, yt, yb in side:
        m = len(c)
        k = np.arange(m); k1 = (k + 1) % m
        d = c[k1] - c[k]
        nrm = np.column_stack([d[:, 1], np.zeros(m), -d[:, 0]]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        P = np.concatenate([np.column_stack([c[k, 0], yt[k], c[k, 1]]), np.column_stack([c[k1, 0], yt[k1], c[k1, 1]]),
                            np.column_stack([c[k1, 0], yb[k1], c[k1, 1]]), np.column_stack([c[k, 0], yb[k], c[k, 1]])])
        F = np.concatenate([np.column_stack([k, k + m, k + 2 * m]), np.column_stack([k, k + 2 * m, k + 3 * m])])
        Vs.append(P); Ns.append(np.tile(nrm, (4, 1))); Fs.append(F + n0); n0 += len(P)
    M["bed side"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs)) if Vs else None
    # kerbs: swept along every kerb line of the rebuilt walk, with their arris, joints, chips, steel and paint
    curb = [m for t in TILES for m in G[t] if m.name == "curb"]
    # concrete gutters where the road map has them: the kerbs' feet stand lower there, the road loses what they take
    x0, z0 = min(t[0] for t in TILES) * TILE, min(t[1] for t in TILES) * TILE
    x1, z1 = (max(t[0] for t in TILES) + 1) * TILE, (max(t[1] for t in TILES) + 1) * TILE
    gut = gt.Gutters(road, C, (x0, z0, x1, z1))
    K, kplan, kstat, klines = kb.build(curb, road, surface, Wa.buffer(1.0), out / "kerb_letters.png", gut=gut)
    print(f"kerbs: {kstat}; " + ", ".join(f"{k} {len(v['index'])} t" for k, v in K.items()) + f"; {time.time() - t0:.1f} s", flush=True)
    GU, gchunks, gstat = gut.meshes()
    cut = gt.cut(road, gchunks)
    road_was = road
    road = [cut.get(id(m), m) for m in road_was] + [tiles.Mesh(k, "gutter" if k == "gutter" else "asphalt", v["position"], v["normal"], v["index"])
                                                    for k, v in GU.items()]
    print(f"gutters: {gstat}; " + ", ".join(f"{k} {len(v['index'])} t" for k, v in GU.items())
          + f"; road cut in {len(cut)} meshes, {sum(len(m.F) for m in road_was)} -> {sum(len(cut.get(id(m), m).F) for m in road_was)} t; {time.time() - t0:.1f} s", flush=True)
    # the paint's shapes, the patches' outlines and the collars round lids, worked out before the potholes, which keep off them
    B = pt.bands((x0, z0, x1, z1), pad=0)
    ways = {}
    cw = pt.crosswalks(B, R.buffer(-pt.CLEAR), ways)
    ot = pt.others([m for t in TILES for m in marks[t]], B)
    cuts = []
    for m in (m for t in TILES for m in Wr[t] if m.name == "patch"):
        tone = np.floor(m.uv[:, 1] / 64)
        for p in polys(footprint([m], up=0.0), 0.05):
            inside = shapely.contains_xy(p.buffer(0.01), m.V[:, 0], m.V[:, 2])
            cuts.append((p.simplify(0.003), float(np.median(tone[inside])) if inside.any() else 3.0))
    road_plan = R.buffer(0)
    col = cv.collars(C, road_plan, rng)
    collared = [(p, float(rng_at(32, p.centroid.coords[0]).uniform(1.5, 6.5))) for p, k in col if k == "asphalt"]
    conc = [p for p, k in col if k == "concrete"]
    # fewer patches than roadwear drew, a few trenches across lanes (mend.py); the potholes keep off all that roadwear drew, as before
    mrng = np.random.default_rng(31)
    rails0 = [m for t in TILES for m in marks[t] if m.material == "rail"]
    hard = shapely.union_all([shapely.union_all([p for v in cw.values() for p in v]).buffer(0.3), shapely.union_all([p for p, _ in cuts] + conc).buffer(0.5),
                              shapely.union_all([c.plan for c in C]).buffer(0.6), footprint(rails0, up=0.0).buffer(0.5) if rails0 else shapely.Polygon()])
    trench = mend.trenches(klines, road_plan, hard, shapely.union_all([p for v in ot.values() for p in v]), shapely.union_all(gchunks) if gchunks else shapely.Polygon(), mrng)
    drawn = cuts + collared
    cuts = mend.thin(cuts, mrng) + trench + collared
    (out / "covers.json").write_text(json.dumps({"dips": cv.dips(C, road_plan, rng)}))
    # what the others need from the ground, in the world's frame: the wells' outlines (soil 4.5 cm under the walk), the lids' places and the
    # heights round them, every kerb's foot with its heights and paint, the flights of steps and the walks of brick and stone
    ring = lambda g: np.round(np.asarray(g.exterior.coords)[:-1], 3).tolist()                       # noqa: E731
    (out / "places.json").write_text(json.dumps({
        "frame": "world x, z, y in metres",
        "wells": [dict(ring=ring(b), x=round(b.centroid.x, 3), z=round(b.centroid.y, 3), y_walk=round(float(surface(np.array([b.centroid.coords[0]]))[0]), 3),
                       y_soil=round(float(surface(np.array([b.centroid.coords[0]]))[0]) - 0.045, 3),
                       **({"tree": [round(v, 3) for v in for_tree[b.wkb]]} if b.wkb in for_tree else {})) for b in wells],
        "lids": [dict(kind=c.kind, look=c.look, x=round(c.plan.centroid.x, 3), z=round(c.plan.centroid.y, 3), y=round(c.y, 3),
                      where="road" if road_plan.contains(c.plan.centroid) else "walk" if Wa.contains(c.plan.centroid) else "other") for c in C],
        "kerbs": klines,
        "flights": [dict(ring=ring(z), up=np.round(u, 4).tolist()) for z, a, u in SZ],
        "paving": [dict(ring=ring(z), pattern=pattern) for z, pattern, _ in PZ],
    }))
    # potholes: in old asphalt in the wheel paths, off paint, patches, lids, rails and gutters; the open ones cut out of the road
    rails = [m for t in TILES for m in marks[t] if m.material == "rail"]
    avoid = shapely.union_all([shapely.union_all([p for v in list(cw.values()) + list(ot.values()) for p in v]).buffer(0.1),
                               shapely.union_all([p for p, _ in drawn + trench] + conc).buffer(0.15), shapely.union_all([c.plan for c in C]).buffer(0.5),
                               shapely.union_all(gchunks).buffer(0.3) if gchunks else shapely.Polygon(),
                               footprint(rails, up=0.0).buffer(0.3) if rails else shapely.Polygon()])
    holes = ph.place(R, avoid, [m for t in TILES for m in Wr[t]], np.random.default_rng(13), box)
    hr = Heights(road)
    PH, hplan, hstat = ph.build(holes, lambda x, z: hr(x, z)[0])
    cut2 = gt.cut(road, [p for q in hplan for p in polys(shapely.make_valid(q), 1e-6)])
    now = {id(m): cut.get(id(m), m) for m in road_was}
    cut = {k: cut2.get(id(v), v) for k, v in now.items() if cut2.get(id(v), v) is not v or k in cut}
    road = [cut.get(id(m), m) for m in road_was] + road[len(road_was):]
    print(f"potholes: {hstat}; " + ", ".join(f"{k} {len(v['index'])} t" for k, v in PH.items()) + f"; {time.time() - t0:.1f} s", flush=True)
    # the warning plates, rebuilt with their domes
    d = tactile.domes([m for t in TILES for m in G[t]], box)
    plates, pplan = d if d is not None else ({}, shapely.Polygon())
    # the tiles without the walk, the kerbs and the plates that were rebuilt
    Wb, Kb, Pb = Wa.buffer(1e-4), kplan.buffer(0.01), pplan.buffer(0.002)
    shapely.prepare(Wb); shapely.prepare(Kb); shapely.prepare(Pb)
    WB = shapely.union_all(wells) if wells else None          # nothing of the round's lots, yards and paths in a well (some reach past the walk)
    for t in TILES:
        keep = []
        for m in G[t]:
            m = cut.get(id(m), m)
            if m.name in ("sidewalk", "curb", "tactile"):
                c = m.V[m.F].mean(1)[:, [0, 2]]
                gone = shapely.contains_xy({"sidewalk": Wb, "curb": Kb, "tactile": Pb}[m.name], c[:, 0], c[:, 1])
                F = m.F[~gone]
                if not len(F):
                    continue
                m = tiles.Mesh(m.name, m.material, m.V, m.N, F, m.uv)
            d = dict(name=m.name, material=m.material, position=m.V - [t[0] * TILE, 0, t[1] * TILE], normal=m.N, index=m.F)
            if m.name in ("path", "yard", "lot") and m.uv is not None:
                d["uv"] = np.asarray(m.uv, np.float32)             # what they are made of (fine/squares.py reads it)
            keep.append(d)
        if WB is not None:
            keep = co.cut(keep, WB, (t[0] * TILE, t[1] * TILE))[0]
        for m in marks[t]:
            if not m.material.startswith("paint_"):                # rails stay as they were, the paint is rebuilt whole below
                keep.append(dict(name=m.name, material=m.material, position=m.V - [t[0] * TILE, 0, t[1] * TILE], normal=m.N, index=m.F))
        sfm.write(out / f"{t[0]}_{t[1]}.sfm", keep)
    # paint: whole bars and lines, 2.5 mm thick on the road's triangles (the gutters' too)
    P = pt.meshes(pt.Road(road), {k: cw.get(k, []) + ot.get(k, []) for k in set(cw) | set(ot)}, pt.Lanes([m for t in TILES for m in Wr[t]]), ways)
    print(f"paint: {len(B)} crosswalks, {sum(map(len, cw.values()))} bars and lines, {sum(map(len, ot.values()))} other shapes; "
          + ", ".join(f"{k} {len(v[2])} t" for k, v in P.items()) + f"; {time.time() - t0:.1f} s", flush=True)
    for k, v in P.items():
        M[k] = v
    # tar: roadwear's strips of sealed and open cracks, 1 mm over the road's own triangles, with their uv for the program
    rd = pt.Road(road)
    extra = []
    # (not the sealed joints roadwear drew round its patches, codes 3 and up: each patch kept brings its own seam below)
    tar = [m for t in TILES for m in Wr[t] if m.name == "tar"]
    if tar:
        T, A = np.concatenate([m.V[m.F][:, :, [0, 2]] for m in tar]), np.concatenate([m.uv[m.F] for m in tar])
        own = np.floor((A[:, :, 1].mean(1) + 2.0) * 0.25) < 2.5
        d = pt.drape_tris(rd, T[own], A[own], 0.001)
        if d is not None:
            extra.append(dict(name="tar", material="tar", position=d[0], normal=d[1], index=d[2], uv=d[3].astype(np.float32)))
    # utility cuts and patches (their outlines worked out above): each its own slab of newer asphalt 4 mm proud of the road, cut again as a
    # saw leaves it, its age (0 new .. 7 as old as the road) as a tint, the new ones of fresher asphalt; its seam a tar strip over its edge;
    # collars round some lids, of newer asphalt (a patch like the others) or concrete
    by = {"patch": [[], [], [], [], 0], "patch new": [[], [], [], [], 0]}         # the older ones and the new: vertices, normals, faces, colours, count
    seams = []
    for p, tone in cuts:
        mrng = rng_at(43, p.centroid.coords[0])                    # each patch its own draws, from where it lies
        rgb, new = mend.tint(tone, mrng)
        v, nn, f = pt.drape(rd, mend.rough(p, mrng), 0.004)
        c = np.array([*(np.clip(rgb, 0, 1) ** (1 / 2.2) * 255), 255]).round().astype(np.uint8)
        Vs, Ns, Fs, Cs, n0 = by["patch new" if new else "patch"]
        for a, b, ff in zip(v, nn, f):                # the pieces' indices already count from the polygon's first corner
            Vs.append(a); Ns.append(b); Fs.append(ff + n0); Cs.append(np.tile(c, (len(a), 1)))
        by["patch new" if new else "patch"][4] = n0 + sum(len(a) for a in v)
        sm = mend.seam(p, rgb, mrng, new)
        if sm is not None:
            seams.append(sm)
    for k, (Vs, Ns, Fs, Cs, n0) in by.items():
        if Vs:
            extra.append(dict(name=k, material="patch", position=np.concatenate(Vs), normal=np.concatenate(Ns), index=np.concatenate(Fs), color=np.concatenate(Cs)))
    npv = sum(v[4] for v in by.values())
    if seams:
        A = np.concatenate([a for _, a in seams])
        d = pt.drape_tris(rd, np.concatenate([t for t, _ in seams]), A, 0.005)
        if d is not None:
            cs = np.column_stack([np.clip(d[3][:, 2:5], 0, 1) ** (1 / 2.2) * 255, np.full(len(d[3]), 255)]).round().astype(np.uint8)
            extra.append(dict(name="seam", material="tar", position=d[0], normal=d[1], index=d[2], uv=d[3][:, :2].astype(np.float32), color=cs))
    print(f"patches: {len(drawn)} drawn, {len(cuts)} kept with {len(trench)} trenches, {len(seams)} seams", flush=True)
    Vs, Ns, Fs, n0 = [], [], [], 0
    for p in conc:
        v, nn, f = pt.drape(rd, p, 0.004)
        for a, b, ff in zip(v, nn, f):
            Vs.append(a); Ns.append(b); Fs.append(ff + n0)
        n0 += sum(len(a) for a in v)
    if Vs:
        extra.append(dict(name="collar", material="collar", position=np.concatenate(Vs), normal=np.concatenate(Ns), index=np.concatenate(Fs)))
    print(f"collars: {len(col) - len(conc)} of asphalt, {len(conc)} of concrete", flush=True)
    print(f"tar {sum(len(e['index']) for e in extra if e['name'] == 'tar')} t, {len(cuts)} patches {npv} v; {time.time() - t0:.1f} s", flush=True)
    extra += [dict(name=k, **d) for k, d in plates.items()]
    mats = {"slab": "walk", "slab side": "walk", "joint": "joint", "bed soil": "soil", "bed side": "walk", "box floor": "joint", "kerb": "kerb", "kerb steel": "kerb_steel",
            "paver": "paver", "paver joint": "joint", "flag": "flag", "flag joint": "joint", "step": "walk", "step riser": "walk", "step side": "walk", **{k: k for k in P}}
    sfm.write(out / "fine.sfm", [dict(name=k, material=mats[k], position=v[0], normal=v[1], index=v[2], **({"color": v[3]} if len(v) > 3 else {}))
                                 for k, v in M.items() if v is not None] + [dict(name=k, material=mats[k], **v) for k, v in K.items()]
              + [dict(name=k, material="gutter" if k == "gutter" else "asphalt", **v) for k, v in GU.items()]
              + [dict(name=k, material={"pothole": "pothole", "pothole fill": "patch"}.get(k, "asphalt"), **v) for k, v in PH.items()] + extra)
    print(f"written {out}; {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    box = RING_A
    if "--box" in sys.argv:
        box = tuple(map(float, sys.argv[sys.argv.index("--box") + 1].split(",")))
    main(sys.argv[1], box)

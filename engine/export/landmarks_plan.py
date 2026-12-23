"""Where the landmarks stand, for BUILDINGS and GROUND before the models are there: which tile, the outline, the houses each replaces.

  SF_WORK=~/scratch-ref/sf-drive/work_west python engine/export/landmarks_plan.py [prep] [out]
  -> engine/export/landmarks_plan.json

Built landmarks (in prep, from blender/landmarks) give their outlines the way houses.ts (underLandmarks) finds them: pieces of the mesh joined by
triangles, pieces within 1.5 m one building, the hull of what stands more than 3 m above the piece's lowest point and 0.5 m above the ground.
Planned ones take the city's outline (OpenStreetMap). A house part goes when 85 % of its corners and edge middles lie within 1 m of an outline and
it is no more than 3 m taller; a house goes when all its parts do or 85 % of its points lie inside. `sites` are the faces looking up within 1.5 m
of the ground (paving, lawn, steps, also under the outline), the landmark's own: GROUND leaves the surface there to it or lowers it under.
Coordinates: scene = world - [830, 0, 2135] (x east, z north, metres); tile (i, j) = (round(x / 256), round(z / 256)) of the landmark's origin.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import connected_components
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.prepared import prep as prepared

HOME = Path.home()
PREP = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "scratch-ref/sf-drive/work/landmarks/eng/prep"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("landmarks_plan.json")
WORK = Path(os.environ.get("SF_WORK", HOME / "scratch-ref/sf-drive/work_west"))
R7 = HOME / "scratch-ref/sf-drive/round7/data/buildings"
NORTH = HOME / "scratch-ref/sf-drive/work/houses/ringc/out/buildings"
OX, OZ = 830.0, 2135.0
I0, I1, J0, J1 = -17, 5, -21, 1
X0G, Z0G = -3884.0, -3628.0                                  # ground_h.npy: 1 m grid, world (map/pipeline heightfield.py)
GH = np.load(WORK / "ground_h.npy", mmap_mode="r")


def ground(xw, zw):
    return map_coordinates(GH, [np.asarray(zw) - Z0G, np.asarray(xw) - X0G], order=1, mode="nearest")


def tile_of(x, z):
    i, j = int(round(x / 256)), int(round(z / 256))
    return f"{i}_{j}" if I0 <= i <= I1 and J0 <= j <= J1 else "far"


def tiles_touched(polys):
    out = set()
    for p in polys:
        x0, z0, x1, z1 = p.bounds
        for i in range(int(np.floor((x0 + 128) / 256)), int(np.floor((x1 + 128) / 256)) + 1):
            for j in range(int(np.floor((z0 + 128) / 256)), int(np.floor((z1 + 128) / 256)) + 1):
                if I0 <= i <= I1 and J0 <= j <= J1 and p.intersects(shapely.box(256 * i - 128, 256 * j - 128, 256 * i + 128, 256 * j + 128)):
                    out.add(f"{i}_{j}")
    return sorted(out)


def ring(p, tol=0.15):
    p = p.simplify(tol)
    return [[round(x, 2), round(z, 2)] for x, z in list(p.exterior.coords)[:-1]]


# ---- built: outlines from the meshes, as houses.ts finds them (world coordinates while matching)
def built():
    j = json.loads((PREP / "prep.json").read_text())
    raw = np.memmap(PREP / "prep.bin", dtype=np.uint8, mode="r")
    out = []
    for m in j["meshes"]:
        if not m.get("at") or m["name"].startswith("decks_"):      # what carries the decks (landmarks_decks.py) is no landmark
            continue
        P = np.frombuffer(raw, np.float32, m["verts"] * 3, m["pos"]).reshape(-1, 3).astype(np.float64)
        T = np.frombuffer(raw, np.uint32, m["tris"] * 3, m["idx"]).reshape(-1, 3)
        n = len(P)
        A = sparse.coo_matrix((np.ones(len(T) * 2), (np.r_[T[:, 0], T[:, 0]], np.r_[T[:, 1], T[:, 2]])), shape=(n, n))
        k, lab = connected_components(A, directed=False)
        x, y, z = P[:, 0] + OX, P[:, 1], P[:, 2] + OZ
        bx0, bz0 = np.full(k, np.inf), np.full(k, np.inf)
        bx1, bz1, by0 = np.full(k, -np.inf), np.full(k, -np.inf), np.full(k, np.inf)
        np.minimum.at(bx0, lab, x); np.minimum.at(bz0, lab, z); np.maximum.at(bx1, lab, x); np.maximum.at(bz1, lab, z); np.minimum.at(by0, lab, y)
        # pieces whose boxes come within 1.5 m: one building (1 m cells each box covers, grown by 0.75 m)
        up = np.arange(k)

        def root(a):
            while up[a] != a:
                up[a] = up[up[a]]
                a = up[a]
            return a
        cell = {}
        for r in range(k):
            for gx in range(int(np.floor(bx0[r] - .75)), int(np.floor(bx1[r] + .75)) + 1):
                for gz in range(int(np.floor(bz0[r] - .75)), int(np.floor(bz1[r] + .75)) + 1):
                    o = cell.setdefault((gx, gz), r)
                    if o != r:
                        a, b = root(o), root(r)
                        if a != b:
                            up[a] = b
        g = np.array([root(r) for r in range(k)])[lab]
        _, g = np.unique(g, return_inverse=True)
        ng = g.max() + 1
        low = np.full(ng, np.inf); np.minimum.at(low, g, y)
        top = np.full(ng, -np.inf); np.maximum.at(top, g, y)
        keep = (y > low[g] + 3) & (y > ground(x, z) + 0.5)
        hulls, sites = [], []
        order = np.argsort(g, kind="stable")
        cuts = np.searchsorted(g[order], np.arange(ng + 1))
        for q in range(ng):
            sel = order[cuts[q]:cuts[q + 1]]
            ks = sel[keep[sel]]
            if len(ks) >= 3:
                h = shapely.convex_hull(shapely.multipoints(np.c_[x[ks], z[ks]]))
                if h.geom_type == "Polygon" and h.area >= 4:
                    hulls.append((h, float(top[q])))
                    continue
        # its own ground: faces looking up that lie within 1.5 m of the ground, joined
        gy = ground(x, z)
        tx, tz, ty = x[T], z[T], y[T] - gy[T]
        e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
        nm = np.cross(e1, e2)
        ny = nm[:, 1] / np.maximum(np.linalg.norm(nm, axis=1), 1e-9)
        flat = (ny > 0.7) & (np.abs(ty).max(1) < 1.5) & (np.linalg.norm(nm, axis=1) > 1e-4)
        if flat.any():
            tri = shapely.polygons(np.stack([tx[flat], tz[flat]], -1))
            u = shapely.union_all(shapely.make_valid(tri), grid_size=0.05).buffer(0.25, quad_segs=2).buffer(-0.25, quad_segs=2)
            sites = [p for p in shapely.get_parts(u) if p.geom_type == "Polygon" and p.area >= 20]
        out.append(dict(name=m["name"], status="built", at=m["at"], tris=m["tris"], hulls=hulls, sites=sites, top=float(top.max())))
        print(f"{m['name']}: {len(hulls)} outlines, {len(sites)} sites, top {top.max():.1f}", flush=True)
    return out, j.get("lights", [])


# ---- planned: the city's outlines (OpenStreetMap buildings, world coordinates)
PLANNED = {
    # name: (OSM names or way ids, note)
    "transit_center": (["Salesforce Transit Center"], "the bus station four blocks long with the park on its roof, beside Salesforce Tower"),
    "moscone_west": (["Moscone Convention Center West"], "glass hall at 4th and Howard"),
    "moscone_north_south": (["Moscone Convention Center North", "Moscone Convention Center South", "George R Moscone Convention Center",
                             "Moscone Convention Center Ballroom"], "the halls under Yerba Buena Gardens, their glass lobbies on Howard"),
    "metreon": (["Metreon"], "glass and steel block at 4th and Mission"),
    "yerba_buena_arts": (["Yerba Buena Center for the Arts", "Yerba Buena Center for the Arts Gallery"], "theatre and galleries in the gardens"),
    "contemporary_jewish_museum": (["Contemporary Jewish Museum"], "old power station brick with a tilted blue steel cube"),
    "st_patrick_church": (["Saint Patrick Catholic Church"], "brick church of 1872 on Mission between the towers"),
    "o_farrell_store": (["w32863633"], "Union Square's big store on the south side, stone and glass (no name on it)"),
    "city_of_paris": (["w332521036"], "store on the City of Paris site with its glass rotunda, Union Square's east corner (no name on it)"),
    "post_powell_store": (["w32863589"], "store on Union Square's north side (no name on it)"),
    "main_library": (["San Francisco Public Library - Main Library"], "granite library on Civic Center Plaza"),
    "federal_building": (["Phillip Burton Federal Building & United States Courthouse"], "the long federal slab on Golden Gate Avenue, 95 m"),
    "earl_warren": (["Earl Warren Building"], "state court of granite on the plaza's north side"),
    "san_francisco_federal_building": (["San Francisco Federal Building", "San Francisco Federal Building Annex"], "the perforated steel tower on 7th and Mission"),
    "new_mint": (["San Francisco Mint"], "the mint's fortress on its rock above Market and Duboce"),
    "caltrain_depot": (["San Francisco 4th & King Street"], "the railway terminus at 4th and King"),
    # towers of the skyline from Twin Peaks and Corona Heights
    "345_california": (["w588355355"], "rose granite tower with two glass points on top, 212 m"),
    "one_rincon_hill": (["w260320982"], "the two glass towers on Rincon Hill, the tall one with an open crown"),
    "marriott_marquis": (["r6483285"], "the stepped hotel on 4th and Mission with its half-round windows on top"),
    "1550_mission": (["w693627612"], "white-framed tower at Mission and South Van Ness"),
    "fox_plaza": (["w33790323"], "the white slab on Market at Polk"),
    "one_maritime_plaza": (["w28240176"], "the dark tower held by a lattice of diagonal steel"),
    "50_fremont": (["w288716396"], "the striped tower on Fremont at Mission"),
    "park_tower": (["w611390934"], "glass tower beside the transit centre's park"),
    "1455_market": (["w103538672"], "broad office block at Market and South Van Ness"),
    "100_van_ness": (["w35174722"], "glass-clad tower at Van Ness and Fell"),
    "49_south_van_ness": (["w32945902"], "the city's permit centre, white fins"),
    "nema": (["w285840933"], "glass towers on Market at 10th"),
    "1275_market": (["w35176298"], "stepped stone block on Market at 9th"),
    "parc_55": (["w288512967"], "pale hotel tower at 55 Cyril Magnin (no name on it)"),
    "uc_law_tower": (["w256042681"], "the Gothic brick McAllister Tower"),
    "44_montgomery": (["w32963370"], "white-piered slab at Market and Montgomery"),
    "one_sansome": (["w32963344"], "granite tower at Sutter and Sansome"),
    "first_market_tower": (["w32946570"], "dark bronze glass box at 525 Market"),
    "chevron_tower": (["w32963382"], "grey granite tower at 575 Market"),
    "the_avery": (["w693629257"], "glass tower at 488 Folsom"),
    "spear_tower": (["w132238423"], "red granite tower of One Market"),
    "one_front": (["w148710877"], "stepped granite tower at 1 Front Street"),
    "706_mission": (["w693632325"], "white stone tower over the Aronson building"),
    "hilton_tower_2": (["w79375246"], "the Union Square hotel's second tower (no name on it)"),
    "russ_building": (["w129142347"], "the Gothic Russ Building of 1927"),
}


def planned(osm, built=()):
    out = []
    by = {}
    for q in osm["buildings"]:
        by.setdefault(str(q["id"]), []).append(q)
        nm = q["tags"].get("name")
        if nm:
            by.setdefault(nm, []).append(q)
    for name, (names, note) in PLANNED.items():
        if name in built:                     # modelled now: its outline comes from the mesh
            continue
        polys, hs = [], []
        for nm in names:
            for q in by.get(nm, []):
                g = q["poly"]
                for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
                    polys.append(Polygon(p.exterior))
                try:
                    hs.append(float(str(q["tags"].get("height", "")).replace("m", "").strip()))
                except ValueError:
                    pass
        if not polys:
            print("planned without an outline:", name)
            continue
        u = shapely.union_all(polys)
        c = u.centroid
        base = float(ground([c.x], [c.y])[0])
        top = base + (max(hs) if hs else 30.0)
        out.append(dict(name=name, status="planned", note=note, at=[round(c.x - OX, 2), round(c.y - OZ, 2)], hulls=[(p, top) for p in polys], sites=[], top=top))
    return out


# ---- houses (round7 tiles and ring C's northern rows; ring coordinates + 256 * tile = world)
def houses():
    for f in sorted(glob.glob(str(R7 / "*.json"))) + sorted(glob.glob(str(NORTH / "*.json"))):
        t = Path(f).stem
        if f.startswith(str(NORTH)) and (R7 / f"{t}.json").exists():
            continue
        ti, tj = map(int, t.split("_"))
        for b in json.loads(Path(f).read_text()).get("buildings", []):
            yield t, ti, tj, b


# as houses.ts: these stand among or over houses (the tunnel under the hill, the dome on its store, the tower's legs over the hilltop), so their
# hulls take nothing away
SKIP = re.compile(r"far land|^bay$|^bridge|tunnel|sutro_tower|emporium_dome")


def replaced(L):
    """{id: (landmark, whole, parts, engine tile of the house)}, by houses.ts's rule."""
    H = []
    for l in L:
        if SKIP.search(l["name"]):
            continue
        for h, top in l["hulls"]:
            H.append((l["name"], h, prepared(h), prepared(h.buffer(1.0, quad_segs=4)), top if l["status"] == "built" else np.inf))
    tree = shapely.STRtree([h[1].buffer(1.0) for h in H])
    gone, flagged, over = {}, {}, {}
    for t, ti, tj, b in houses():
        if b.get("landmark"):
            flagged[str(b["id"])] = b["landmark"]
            continue
        parts, name, inall, nall, allx, allz = set(), "", 0, 0, [], []
        for pi, p in enumerate(b["parts"]):
            r = np.asarray(p["ring"], float).reshape(-1, 2) + [ti * 256, tj * 256]
            pts = np.r_[r, (r + np.roll(r, -1, 0)) / 2]
            allx += list(r[:, 0]); allz += list(r[:, 1])
            most, strict = 0, 0
            for hi in tree.query(MultiPoint(pts).envelope):
                nm, h, ph, pb, top = H[hi]
                k = sum(pb.contains(Point(q)) for q in pts) if p["y1"] <= top + 3 else 0
                if k > most:
                    most = k
                    if not name or k >= 0.85 * len(pts):
                        name = nm
                strict = max(strict, sum(ph.contains(Point(q)) for q in pts))
            if most >= 0.85 * len(pts):
                parts.add(pi)
            inall += strict
            nall += len(pts)
        whole = len(parts) == len(b["parts"]) or (nall and inall >= 0.85 * nall)
        if not whole:
            fp = [Polygon(np.asarray(p["ring"], float).reshape(-1, 2) + [ti * 256, tj * 256]) for p in b["parts"] if len(p["ring"]) >= 6]
            fp = shapely.union_all([shapely.make_valid(q) for q in fp]) if fp else None
            if fp is not None and not fp.is_empty:
                best = max(((H[hi][0], fp.intersection(H[hi][1]).area) for hi in tree.query(fp.envelope)), key=lambda t: t[1], default=("", 0))
                if best[1] >= 0.8 * fp.area and best[0] in PLANNED:
                    parts, name, whole = set(range(len(b["parts"]))), best[0], True   # a planned outline is the city's own: 80 % under it is that building
                elif best[1] >= 4 and not parts:
                    c = fp.centroid
                    over[str(b["id"])] = dict(landmark=best[0], m2=round(best[1], 1), of=round(fp.area, 1), tile=f"{int(np.floor((c.x - OX + 128) / 256))}_{int(np.floor((c.y - OZ + 128) / 256))}")
        if parts or whole:
            mx, mz = (min(allx) + max(allx)) / 2, (min(allz) + max(allz)) / 2
            et = f"{int(np.floor((mx - OX + 128) / 256))}_{int(np.floor((mz - OZ + 128) / 256))}"
            gone[str(b["id"])] = dict(landmark=name, whole=bool(whole), parts=sorted(parts), tile=et, data=("north/" if (NORTH / f"{t}.json").exists() and not (R7 / f"{t}.json").exists() else "round7/") + t)
    return gone, flagged, over


# seen from all over town: kept on the card at a coarse level wherever one stands (the rest come and go with their tiles)
ALWAYS = {
    "transamerica_pyramid": "the skyline's mark from every hill",
    "salesforce_tower": "tallest, seen from the whole map",
    "sutro_tower": "on its hill above the west, seen from everywhere, red lamps at night",
    "coit_tower": "on Telegraph Hill, seen across the north and from the hills",
    "555_california": "dark tower on the skyline",
    "181_fremont": "spire beside Salesforce",
    "millennium_tower": "tall, beside Salesforce",
    "101_california": "skyline",
    "embarcadero_one": "the four slabs at the foot of Market",
    "embarcadero_two": "",
    "embarcadero_three": "",
    "embarcadero_four": "",
    "hyatt_regency": "",
    "city_hall": "the dome over Civic Center, lit at night",
    "st_marys_cathedral": "the cross-shaped roof on Cathedral Hill",
    "grace_cathedral": "on top of Nob Hill",
    "fairmont": "on top of Nob Hill",
    "ferry_building": "the clock tower at the end of Market, lit at night",
    "federal_building": "long 95 m slab over the Western Addition",
    "345_california": "skyline, two points",
    "one_rincon_hill": "skyline, on its hill",
    "marriott_marquis": "the jukebox on the skyline",
    "1550_mission": "nearest tall tower to Twin Peaks",
    "fox_plaza": "white slab over Civic Center",
    "one_maritime_plaza": "skyline",
    "50_fremont": "skyline",
    "park_tower": "skyline",
    "1455_market": "skyline",
    "100_van_ness": "skyline",
    "49_south_van_ness": "skyline",
    "nema": "skyline",
    "1275_market": "skyline",
    "parc_55": "skyline",
    "uc_law_tower": "skyline",
    "44_montgomery": "skyline",
    "one_sansome": "skyline",
    "first_market_tower": "skyline",
    "chevron_tower": "skyline",
    "the_avery": "skyline",
    "spear_tower": "skyline",
    "one_front": "skyline",
    "706_mission": "skyline",
    "hilton_tower_2": "skyline",
    "russ_building": "skyline",
}


def main():
    osm = pickle.load(open(WORK / "bld_osm.pkl", "rb"))
    B, lights = built()
    L = B + planned(osm, {b["name"] for b in B})
    gone, flagged, over = replaced(L)
    by = {}
    for hid, e in gone.items():
        by.setdefault(e["landmark"], []).append(hid)
    for hid, nm in flagged.items():
        by.setdefault(nm, [])
    marks = []
    for l in L:
        world = [round(l["at"][0] + OX, 2), round(l["at"][1] + OZ, 2)]
        polys = [h for h, _ in l["hulls"]]
        sc = lambda p: shapely.affinity.translate(p, -OX, -OZ)
        hulls = [sc(h) for h in polys]
        e = dict(name=l["name"], status=l["status"], tile=tile_of(*l["at"]), at=l["at"], world=world, top=round(l["top"], 1),
                 always=l["name"] in ALWAYS, touches=tiles_touched(hulls),
                 outlines=[ring(h) for h in sorted(hulls, key=lambda p: -p.area)],
                 sites=[ring(shapely.affinity.translate(s, -OX, -OZ), 0.3) for s in l["sites"]],
                 replaces=dict(whole=sorted(h for h in by.get(l["name"], []) if gone[h]["whole"]),
                               parts={h: gone[h]["parts"] for h in by.get(l["name"], []) if not gone[h]["whole"]},
                               flagged=sorted(h for h, nm in flagged.items() if nm == l["name"])))
        if "note" in l:
            e["note"] = l["note"]
        if l["status"] == "built":
            e["tris"] = l["tris"]
        marks.append(e)
    decks = []
    for q in pickle.load(open(WORK / "ground_decks.pkl", "rb")):
        p = shapely.affinity.translate(q["poly"], -OX, -OZ)
        if not tiles_touched([p]) or q["poly"].area < 150:
            continue
        decks.append(dict(freeway=bool(q["freeway"]), y0=round(float(q["y0"]), 2), touches=tiles_touched([p]), area=round(p.area),
                          outline=ring(p, 0.3), holes=[[[round(x - OX, 2), round(z - OZ, 2)] for x, z in list(r.coords)[:-1]] for r in q["poly"].interiors],
                          columns=[[round(float(c[0]) - OX, 2), round(float(c[1]) - OZ, 2)] for c in q["columns"]]))
    doc = dict(
        about="where the landmarks stand: tile of the origin, outlines, the houses each replaces (landmarks_plan.py). Built = modelled now; planned = to come, outline from OpenStreetMap.",
        coords="scene: world minus ORIGIN [830, 0, 2135], metres, x east, z north; tile (i, j) = round(x / 256), round(z / 256); far = outside tiles -17..5, -21..1",
        rule="a house part goes when 85 % of its corners and edge middles lie within 1 m of an outline and it is no more than 3 m taller; a house when all parts do or 85 % of its points lie inside (houses.ts underLandmarks); for planned ones no height test, and a house 80 % of whose area lies under the outline goes whole; broadway_tunnel, sutro_tower, emporium_dome take no house (as houses.ts)",
        houses="ids of round7/data/buildings and ring C's northern rows; replaces.flagged are houses round7 marked as the landmark itself; houses_overlapping: kept by the rule but more than 4 m2 under an outline (m2 of `of`): BUILDINGS please look",
        sites="the landmark's own ground, also within its outlines (faces looking up within 1.5 m of the ground: paving, lawn, steps, plaza): GROUND keeps its surface just under them or leaves a hole",
        always="landmarks kept on the card coarsely wherever one stands, since they are seen from all over town; Bay Bridge, Alcatraz, Treasure Island, Marin, the east bay and the Golden Gate in landmarks@far too",
        decks="freeway and other decks from the survey (map/pipeline ground_decks.py): GROUND the roadway on top (its slab, 25 cm, flush with the outline; tops in work/ground/deck_tops.npz from fine/decks.py), LANDMARKS the girders, columns at `columns`, bent caps, parapets, retaining walls and lamp posts (landmarks_decks.py, parts decks_i_j in landmarks@i_j)",
        landmarks=marks,
        houses_gone={h: {k: v for k, v in e.items()} for h, e in sorted(gone.items())},
        houses_overlapping=dict(sorted(over.items())),
        always_far=["bay_bridge", "alcatraz", "treasure_island", "yerba_buena_island", "marin_headlands", "golden_gate_bridge", "east_bay_hills", "oracle_park"],
        decks_list=decks,
    )
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"{OUT}: {len(marks)} landmarks ({sum(m['status'] == 'built' for m in marks)} built), {len(gone)} houses replaced, {len(over)} overlapping "
          f"({sum(e['whole'] for e in gone.values())} whole), {len(flagged)} flagged, {len(decks)} decks, {OUT.stat().st_size / 1e6:.2f} MB")
    for m in marks:
        print(f"  {m['name']:32s} {m['status']:8s} {m['tile']:>7s} top {m['top']:6.1f}  outlines {len(m['outlines']):3d}  sites {len(m['sites']):3d}  "
              f"houses {len(m['replaces']['whole'])}+{len(m['replaces']['parts'])}p  touches {' '.join(m['touches'])}")


if __name__ == "__main__":
    main()

"""Build everything about the buildings from the raw data: public/data/buildings/*.json, landmarks.json, buildings_far.sfm.

  python buildings.py            # all steps; downloads and rasters are kept when they exist
  python buildings.py --reuse    # keep the outlines and parts in WORK/bld_shapes.pkl, redo attributes and output
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import shapely

import buildings_attrs as A
import buildings_data as D
import buildings_doors as DO
import buildings_edges as E
import buildings_ground as GR
import buildings_landmarks as LM
import buildings_shapes as S
import buildings_trees as TR
from common import CORE, OUT, TILE, WORK, tile_id, tile_of, tiles
from heightfield import NX, NZ, X0, Z0

HERE = Path(__file__).resolve().parent
G: dict = {}
DEFAULT_ROOF = (0.42, 0.41, 0.39)
GONE = {"168809"}  # what the city's footprints show and the street does not: a leftover of a parcel in the middle of Hallidie Plaza
log = S.log


def ensure_inputs():
    from common import RAW

    if not (RAW / "sfgov" / "assessor.json").exists():
        subprocess.check_call([sys.executable, HERE / "buildings_fetch.py"])
    if not (WORK / "dsm05.npy").exists():
        subprocess.check_call([sys.executable, HERE / "lidar_fetch.py"])
        subprocess.check_call([sys.executable, HERE / "lidar_dsm.py"])


def canopy(recs):
    """Vegetation height on the 1 m grid: tall and rough returns outside buildings and bridge decks."""
    import rasterio.features as rf
    from affine import Affine
    from scipy.ndimage import binary_opening, maximum_filter, uniform_filter

    # everything in the lidar frame: take the block shifts back out
    from shapely.affinity import translate
    shapes = [(translate(r["poly"], -r["shift"][0], -r["shift"][1]).buffer(1.0), 1) for r in recs if not r.get("late")]
    b = rf.rasterize(shapes, out_shape=(NZ, NX), transform=Affine(1, 0, X0 - 0.5, 0, 1, Z0 - 0.5), dtype="uint8")
    h = np.load(WORK / "dsm.npy") - np.load(WORK / "ground_h.npy")
    mu = np.load(WORK / "multi05.npy", mmap_mode="r").astype(np.float32)
    m1 = uniform_filter(mu, 5)[::2, ::2]
    deck = maximum_filter(np.isfinite(np.load(WORK / "deck.npy")).astype(np.uint8), 5) > 0
    # gums on Mount Sutro reach 60 m; what is taller, and what stands below it, is a mast
    mast = maximum_filter(((h > 66) & (b == 0)).astype(np.uint8), 9) + maximum_filter(((h > 120) & (b == 0)).astype(np.uint8), 81) > 0
    veg = (h > 1.8) & (h < 66) & (b == 0) & ~deck & ~mast & (m1 > 18)
    veg = binary_opening(veg, np.ones((3, 3)))
    np.save(WORK / "canopy.npy", np.where(veg, h, 0).astype(np.float32))
    log(f"canopy covers {veg.mean():.1%}")


def roof_colours(recs):
    """Median colour of each roof in the aerial image, away from its edges."""
    f = WORK / "aerial_core.npy"
    if not f.exists():
        subprocess.check_call([sys.executable, HERE / "ground_aerial.py"])
    im = np.load(f, mmap_mode="r")
    px = (CORE[2] - CORE[0]) / im.shape[1]
    for r in recs:
        p = max(r["parts"], key=lambda q: q["poly"].area)["poly"]
        c = shapely.affinity.translate(p, -r["shift"][0], -r["shift"][1])
        c = c.buffer(-1.0) if c.area > 40 else c
        if c.is_empty:
            c = p
        b = c.bounds
        i0, i1 = int((b[0] - CORE[0]) / px), int((b[2] - CORE[0]) / px) + 1
        k0, k1 = int((b[1] - CORE[1]) / px), int((b[3] - CORE[1]) / px) + 1
        if i0 < 0 or k0 < 0 or i1 >= im.shape[1] or k1 >= im.shape[0]:
            r["roofColor"] = list(DEFAULT_ROOF)
            continue
        s = max(1, int(np.sqrt((i1 - i0) * (k1 - k0) / 2500)))
        a = np.asarray(im[k0:k1:s, i0:i1:s])
        x, z = np.meshgrid(CORE[0] + (np.arange(i0, i1, s) + 0.5) * px, CORE[1] + (np.arange(k0, k1, s) + 0.5) * px)
        m = shapely.contains_xy(c, x, z)
        a = a[m] if m.sum() > 3 else a.reshape(-1, a.shape[-1])
        # the middle of the pixels by brightness: no shadows, no skylights
        l = a.mean(1)
        lo, hi = np.percentile(l, [35, 85])
        col = np.median(a[(l >= lo) & (l <= hi)], 0)[:3] / 255 if len(a) else np.full(3, np.nan)
        r["roofColor"] = [round(float(v), 3) for v in col] if np.isfinite(col).all() and col.max() > 0.02 else list(DEFAULT_ROOF)


def _edges(k):
    r = G["recs"][k]
    return k, E.classify(G["sur"], r["parts"], G["first"][k], r["ground"])


def attributes(recs):
    """Use, style, storeys, names, shops."""
    parcels, assr, land = D.parcels(), D.assessor(), D.landuse()
    P = np.array([r["poly"] for r in recs])
    keys = list(parcels)
    pt = shapely.STRtree([parcels[k]["poly"] for k in keys])
    pg = pt.geometries
    i, j = pt.query(P, predicate="intersects")
    a = shapely.area(shapely.intersection(P[i], pg[j]))
    lot, cov = [None] * len(P), np.zeros(len(P))
    for k in np.argsort(a):
        lot[i[k]], cov[i[k]] = keys[j[k]], a[k]
    fire = shapely.contains(A.FIRE, shapely.centroid(P))
    tree = shapely.STRtree(P)
    # shops: OSM points sit a metre off as well; the nearest wall within 6 m gets them
    sh = A.shops()
    med = np.median([r["shift"] for r in recs], 0)
    pts = shapely.points([(s[0] + 0.8 + med[0], s[1] - 0.2 + med[1]) for s in sh])
    near = tree.query_nearest(pts, max_distance=6, all_matches=False)
    shopped = {}
    for s, b in zip(*near):
        shopped.setdefault(int(b), []).append((pts[s].x, pts[s].y, sh[s][2], sh[s][3]))
    tall = D.tall()
    tt = shapely.STRtree([t["poly"].buffer(3) for t in tall])
    c = shapely.centroid(P)
    tp, tb = tt.query(shapely.points(shapely.get_coordinates(c)), predicate="intersects")
    talls = dict(zip(tp.tolist(), tb.tolist()))
    for k, r in enumerate(recs):
        t = r["tags"]
        # the lot under the building decides; the city's own link is used when it agrees with a fair part of the building
        mbl = r["mbl"] if r["mbl"] in parcels and P[k].intersection(parcels[r["mbl"]]["poly"]).area > 0.3 * P[k].area else lot[k]
        f = A.lot_facts(mbl, parcels, assr, land)
        front = E.main_front(r["edges"])
        r["front"] = front
        g0 = front[0] if front else r["ground"]
        main = max(r["parts"], key=lambda q: q["poly"].area)
        area = P[k].area
        top = max(q["y1"] for q in r["parts"] if q["poly"].area > 0.12 * area or q is main)
        r["hgt"] = main["y1"] - g0
        ta = tall[talls[k]] if k in talls and top - g0 > 25 else None
        use = A.decide_use(t, f)
        if r.get("canopy"):
            use = "shed"
        shops = shopped.get(k, [])
        real = [s for s in shops if s[2] not in ("clinic", "community_centre", "arts_centre")]
        if real and use in ("house", "flats", "apartments"):
            use = "mixed"
        yr = f["year"]
        for key in ("start_date", "year_built"):
            v = str(t.get(key, ""))[:4]
            if v.isdigit() and 1770 < int(v) < 2027:
                yr = int(v)
        if ta and ta["year"]:
            yr = ta["year"]
        guess = r["src"] == "osm" and not r.get("canopy") and (yr is None or yr < 2008) and "start_date" not in t
        if guess:
            yr = 2016  # stands on ground that was empty or different in 2010
        elif r["src"] == "city" and yr and yr > 2011 and "start_date" not in t and not ta:
            yr = None  # the roll describes a later building than this one
        pit = main["kind"] in ("gable", "hip")
        q = {"use": use, "year": yr, "hgt": top - g0 if top - g0 > 42 else r["hgt"], "area": area, "units": f["units"], "zoning": f["zoning"],
             "hood": f["hood"], "in_fire": bool(fire[k]), "seed": k, "gable": pit, "facade": (ta or {}).get("facade") or t.get("building:material", ""),
             "x": P[k].centroid.x, "z": P[k].centroid.y, "guess": guess}
        yr = q["year"] = A.believed_year(q)
        style = A.decide_style(q)
        kn = A.known(t.get("name", ""), f["addr"] if area > 60 else "")
        style = kn.get("style", style)
        yr = kn.get("year", yr)
        if A.cafe_pavilion(t):
            use, style = "retail", "pavilion"
        hint = f["stories"]
        lv = str(t.get("building:levels", "")).split(";")[0]
        if lv.replace(".", "", 1).isdigit():
            hint = float(lv)
        if ta and ta["stories"]:
            hint = ta["stories"]
        n = A.decide_stories(style, main["y1"] - g0, hint)
        if top - g0 > 42 and ta and ta["stories"] and abs(top - main["y1"]) < 8:
            n = ta["stories"]
        col = kn.get("color") or A.hexcolor(t.get("building:colour"))
        r |= {"use": use, "style": style, "year": yr or 0, "stories": int(n), "units": int(f["units"]), "name": t.get("name"), "color": col,
              "shops": shops, "zoning": f["zoning"], "addr": f["addr"], "hood": f["hood"]}
        _shop_edges(r)


PAINTED = ((92, 58, 46), (58, 84, 104), (126, 132, 120), (150, 118, 78), (70, 92, 78), (168, 160, 146), (142, 70, 52), (48, 58, 72), (196, 170, 110), (110, 96, 84))


def afloat(recs, deck=0.55):
    """The houseboats of Mission Creek. The city draws them like any building and knows no use for them; OSM knows what they are. Wooden homes with windows all round."""
    boats = shapely.STRtree([b["poly"].buffer(1.0) for b in D.osm()["buildings"] if b["tags"]["building"] == "houseboat"])
    n = 0
    for r in recs:
        j = boats.query(r["poly"], predicate="intersects")
        if r["poly"].area > 160 or not len(j) or shapely.area(shapely.intersection(boats.geometries[j], r["poly"])).max() < 0.5 * r["poly"].area:
            continue
        k = int("".join(ch for ch in r["id"] if ch.isdigit()) or 0)
        r |= {"wood": 1, "use": "house", "style": "midcentury" if k % 5 < 3 else "modern_res", "year": 1972, "units": 1, "color": list(PAINTED[k // 7 % len(PAINTED)]), "stories": 2 if max(p["y1"] for p in r["parts"]) > 5.6 else 1}
        for _, es, hs in r["edges"]:
            for e in (*es, *(e for _, he in hs for e in he)):
                if e["k"] != "party" and "lo" not in e:
                    e |= {"k": "street", "w": deck, "wa": deck, "wb": deck, "d": 2.0}
                    e.pop("shop", None)
                    e.pop("gp", None)
        n += 1
    log("houseboats:", n)


def _shop_edges(r):
    """Shop fronts: where OSM has a shop, and along the main front of buildings with shops by the books."""
    es = [e for x in r["edges"] for e in x[1] if e["k"] == "street" and "lo" not in e and e["_l"] > 2.2]
    if not es or r["style"] in ("church", "shed", "pavilion"):
        return
    pos = [s for s in r["shops"] if s[2] not in ("clinic", "community_centre", "arts_centre", "childcare", "kindergarten")]
    zone = bool(A.SHOP_ZONES.search(r["zoning"]))
    if r["use"] in ("mixed", "retail") or (pos and r["use"] not in ("school", "hospital", "civic")) \
            or (zone and r["use"] in ("office", "hotel") and r["style"] in ("commercial_old", "storefront", "apartment_old", "office_mid")):
        f = r["front"][2]
        for e in es:
            m = [s for s in pos if np.hypot(*(np.array(s[:2]) - e["_m"])) < e["_l"] / 2 + 3
                 and abs((np.array(s[:2]) - e["_m"]) @ e["_n"]) < 7]
            if m or e["_n"] @ f > 0.8:
                e["shop"] = 1


def emit(recs, marks):
    tl = {tile_id(i, j): [] for i, j in tiles()}
    core = shapely.box(*CORE)
    stats = {"style": Counter(), "use": Counter(), "roof": Counter(), "parts": 0}
    def ring_out(R, ox, oz):
        return [round(float(v), 2) + 0.0 for v in (R - [ox, oz]).ravel()]

    def edge_out(e, base, top):
        """Leave out what the reader can do without: ground heights near the base, and everything about hidden walls."""
        lo = e.get("lo")
        if lo is not None and lo >= top - 0.06:
            return {"k": "party", "lo": 999}
        o = {"k": e["k"]}
        if e["k"] == "street":
            if lo is None:
                o |= {"w": round(float(e["w"]), 2), "wa": round(float(e["wa"]), 2), "wb": round(float(e["wb"]), 2)}
                if e.get("gp"):
                    o["gp"] = [round(v, 2) + 0.0 for q in e["gp"] for v in q]
            o["d"] = round(float(e["d"]), 1)
        elif e["k"] != "party" and lo is None and e["w"] > base + 0.4:
            o["w"] = round(float(e["w"]), 1)
        if lo is not None:
            o["lo"] = round(float(lo), 1)
        if e.get("shop"):
            o["shop"] = 1
        return o

    def sound(R, es, ox, oz):
        """Rounding to centimetres can pinch a ring: repair it and carry the wall data over."""
        q = np.round(R - [ox, oz], 2)
        if shapely.Polygon(q).is_valid:
            return R, es
        g = shapely.orient_polygons(S._biggest(shapely.make_valid(shapely.Polygon(q))))
        R2 = np.asarray(g.exterior.coords)[:-1]
        if len(R2) < 3:
            return R, es
        old = (q + np.roll(q, -1, 0)) / 2
        new = (R2 + np.roll(R2, -1, 0)) / 2
        return R2 + [ox, oz], [es[int(np.argmin(np.hypot(*(old - m).T)))] for m in new]

    for k, r in enumerate(recs):
        c = r["poly"].centroid
        if not core.contains(c):
            continue
        i, j = tile_of(c.x, c.y)
        ox, oz = i * TILE, j * TILE
        base = round(r["ground"], 2)
        parts = []
        ids = sorted(range(len(r["parts"])), key=lambda q: (-(r["parts"][q]["poly"].area * (3 if any(e["k"] == "street" and "lo" not in e for e in r["edges"][q][1]) else 1))))
        for q in ids:
            p, (R, es, hs) = r["parts"][q], r["edges"][q]
            R, es = sound(R, es, ox, oz)
            y0 = round(p["y1"] - 0.8, 2) if r.get("canopy") else round(p.get("y0", base), 2)
            o = {"ring": ring_out(R, ox, oz), "y0": y0, "y1": round(float(p["y1"]), 2), "edges": [edge_out(e, base, p["ridge"] or p["y1"]) for e in es]}
            if hs:
                o["holes"] = [ring_out(h, ox, oz) for h, _ in hs]
                o["holeEdges"] = [[edge_out(e, base, p["ridge"] or p["y1"]) for e in he] for _, he in hs]
            ro = {"type": p["kind"]}
            if p["kind"] != "flat":
                ro["ridge"] = round(float(p["ridge"]), 2)
                if p.get("axis") is not None:
                    ro["axis"] = round(p["axis"] % (2 * np.pi), 3)
            else:
                ro["parapet"] = A.parapet(r["style"], p["poly"].area, k * 7 + q, q == ids[0])
            o["roof"] = ro
            stats["roof"][p["kind"]] += 1
            parts.append(o)
        b = {"id": r["id"], "use": r["use"], "style": r["style"], "year": int(r["year"]), "stories": r["stories"], "units": r["units"],
             "seed": (int("".join(ch for ch in r["id"] if ch.isdigit()) or 0) * 7919) % 1000003, "base": base, "parts": parts, "roofColor": r["roofColor"]}
        if r["name"]:
            b["name"] = r["name"]
        if r["color"]:
            b["color"] = r["color"]
        if r.get("wood"):
            b["wood"] = 1
        s = [{"n": n, "k": kd, "x": round(x - ox, 1), "z": round(z - oz, 1)} for x, z, kd, n in r["shops"] if n]
        if s:
            b["shops"] = s
        if k in marks:
            b["landmark"] = marks[k]
        tl[tile_id(i, j)].append(b)
        stats["style"][r["style"]] += 1
        stats["use"][r["use"]] += 1
        stats["parts"] += len(parts)
    d = OUT / "buildings"
    d.mkdir(parents=True, exist_ok=True)
    tot, big = 0, (0, "")
    for t, v in tl.items():
        s = json.dumps({"buildings": v}, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        tmp = d / f"{t}.json.tmp"
        tmp.write_text(s)
        tmp.rename(d / f"{t}.json")
        tot += len(s.encode())
        big = max(big, (len(s), t))
    log(f"{sum(map(len, tl.values()))} buildings, {stats['parts']} parts, {tot / 1e6:.1f} MB, largest tile {big[1]} {big[0] / 1e3:.0f} kB")
    for k in ("style", "use", "roof"):
        log(k, dict(stats[k].most_common()))


def main():
    ensure_inputs()
    f = WORK / "bld_shapes.pkl"
    recs = pickle.loads(f.read_bytes()) if "--reuse" in sys.argv and f.exists() else S.build()
    recs = [r for r in recs if r["id"] not in GONE]
    low = TR.lower(recs, log)
    first, n = [], 0
    for r in recs:
        first.append(n)
        n += len(r["parts"])
    log("walls ...")
    G.update(recs=recs, first=first, sur=E.Surroundings(recs, D.curb_lines()))
    with ProcessPoolExecutor(S.PROCS, get_context("fork")) as ex:
        for k, (e, fr) in ex.map(_edges, range(len(recs)), chunksize=64):
            recs[k]["edges"] = e
    GR.settle(recs, log)
    log("attributes ...")
    attributes(recs)
    afloat(recs)
    TR.blank(recs, low, log=log)
    roof_colours(recs)
    marks, _ = LM.build(recs)
    emit(recs, marks)
    with open(WORK / "bld_final.pkl", "wb") as h:
        pickle.dump(recs, h, 5)
    canopy(recs)
    log("doors and steps ...")
    DO.main()
    if "--no-far" not in sys.argv:
        import buildings_far

        buildings_far.main()
    log("done")


if __name__ == "__main__":
    main()

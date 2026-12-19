"""Use, style, age, storeys and shops of each building, from parcels, assessor, land use, OSM and local knowledge."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import shapely
from shapely.geometry import Polygon

import buildings_data as D
from common import ll_to_xz

# Area burned in April 1906 (lon, lat). What stands inside was built or rebuilt later, with few exceptions.
_FIRE = [(-122.4252, 37.8060), (-122.4207, 37.7812), (-122.4256, 37.7803), (-122.4246, 37.7728), (-122.4268, 37.7690),
         (-122.4254, 37.7583), (-122.4169, 37.7588), (-122.4176, 37.7650), (-122.4120, 37.7690), (-122.4030, 37.7710),
         (-122.3895, 37.7825), (-122.3840, 37.7900), (-122.3920, 37.8010), (-122.4100, 37.8130), (-122.4250, 37.8090)]
FIRE = Polygon(np.column_stack(ll_to_xz(*np.array(_FIRE).T)))

COMMERCIAL_ZONES = re.compile(r"^(NC|C-|CRNC|CVR|CCB|CR|RCD|RC-|FOLSOM|SALI|WMUG|MUG|MUR|MUO|CMUO|UMU|NCT|NCD|SPD|RED-MX)")
SHOP_ZONES = re.compile(r"NC|NCT|NCD|C-3|CRNC|CVR|CCB|RCD|RC-|SPD")
RES_CLS = {"D", "Z", "F", "A5", "A", "LZ", "A15", "ZBM", "FS", "ZEU", "CO", "DA", "TIC", "COS", "FS5", "TH", "DD", "THBM", "PD",
           "F5", "TIA", "DBM", "FA", "DF", "F2", "LZBM", "DD5", "FS15", "OA", "AG", "XV", "AC", "ACG", "DA5", "OA5", "OA15", "TI15"}
SHOP_CLS = {"FS", "FS5", "FS15", "F2", "AC", "ACG", "C", "CZ", "CM", "HC", "RH1", "OC", "C1", "CD", "B", "BZ", "CG", "OA", "OA5", "OA15"}

FLOOR = {"victorian": 3.65, "edwardian": 3.3, "marina": 3.1, "midcentury": 2.85, "modern_res": 3.05, "apartment_old": 3.2,
         "commercial_old": 4.1, "warehouse": 4.6, "storefront": 4.6, "office_mid": 3.8, "tower_glass": 4.0,
         "tower_stone": 3.7, "civic": 4.8, "church": 7.0, "shed": 2.8}
# roof build-up and parapet above the top ceiling, and extra height of the ground floor
CAP = {"victorian": 1.0, "edwardian": 0.8, "apartment_old": 0.9, "commercial_old": 1.2, "warehouse": 0.8, "storefront": 0.8,
       "office_mid": 1.5, "tower_glass": 3.0, "tower_stone": 2.0, "civic": 1.5, "church": 0.0}


def lot_facts(mbl, parcels, assr, land):
    """Combine the assessor rows of all lots on one map lot."""
    p = parcels.get(mbl)
    lots = p["lots"] if p else [mbl]
    rows = [assr[k] for k in dict.fromkeys([mbl, *lots]) if k in assr]
    out = {"year": None, "units": 0, "cls": Counter(), "stories": 0, "con": None, "sqft": 0.0,
           "zoning": p["zoning"] if p else "", "hood": p["hood"] if p else "", "addr": p["addr"] if p else ""}
    if rows:
        ys = Counter(r["year"] for r in rows if r["year"])
        out["year"] = ys.most_common(1)[0][0] if ys else None
        out["cls"] = Counter(r["cls"] for r in rows)
        out["units"] = max(sum(max(r["units"], 1 if r["cls"] in ("Z", "ZBM", "LZ", "ZEU", "TH") else 0) for r in rows),
                           max(r["units"] for r in rows))
        out["stories"] = max(r["stories"] for r in rows)
        out["con"] = Counter(r["con"] for r in rows).most_common(1)[0][0]
        out["sqft"] = sum(r["area"] for r in rows)
    lu = land.get(mbl)
    if lu:
        out["lu"] = lu
        out["units"] = max(out["units"], int(lu["resunits"]))
    return out


def decide_use(t, f):
    """t: OSM tags, f: lot facts."""
    b, am, cls = t.get("building", ""), t.get("amenity", ""), f["cls"]
    lu = f.get("lu") or {}
    top = cls.most_common(1)[0][0] if cls else ""
    if am == "place_of_worship" or b in ("church", "cathedral", "chapel", "synagogue", "temple", "mosque", "pagoda") or top == "W":
        return "church"
    if b in ("government", "civic", "public", "train_station", "transportation", "museum", "fire_station", "library", "ferry_terminal") \
            or am in ("townhall", "courthouse", "library", "police", "fire_station", "theatre", "arts_centre", "post_office",
                      "community_centre", "embassy") or t.get("tourism") in ("museum",) or top in ("FIRG", "POLG", "LIBG", "OG", "GG"):
        return "parking" if top == "GG" or am == "parking" else "civic"
    if b in ("school", "university", "college", "kindergarten") or am in ("school", "university", "college", "kindergarten") or top in ("E", "EG"):
        return "school"
    if b == "hospital" or am in ("hospital", "clinic") or top in ("N1", "N1G", "N2"):
        return "hospital"
    if b in ("parking", "garages") or am == "parking" or top in ("G", "GZ", "PLG", "PL"):
        return "parking"
    if b in ("hotel", "motel", "hostel") or t.get("tourism") in ("hotel", "motel", "hostel") or top in ("H", "H1", "H2", "HC", "M", "RH1"):
        return "hotel"
    if b in ("industrial", "warehouse", "data_center", "service") or top in ("I", "IW", "IG", "IX", "IZ", "IXG", "IDC"):
        return "industrial"
    if b in ("roof", "shed", "garage", "carport", "tent", "container"):
        return "shed"
    res = f["units"] > 0 or top in RES_CLS or b in ("apartments", "residential", "house", "terrace", "detached", "dormitory")
    comm = lu.get("total_comm", 0)
    if top in ("RH", "RHG"):
        return "hotel"
    if res and not (top in ("O", "OZ", "C", "CZ") and f["units"] < 3 and comm > 8000):
        if any(c in SHOP_CLS for c in cls) or lu.get("retail", 0) > 200:
            return "mixed"
        return "apartments" if f["units"] >= 5 else ("flats" if f["units"] >= 2 else "house")
    if top in ("O", "OZ", "OCH", "OCM", "OCL", "OAH", "OAL", "OBH", "OMD") or b == "office" or lu.get("mips", 0) > max(2000, lu.get("retail", 0)):
        return "office"
    if top in ("C", "CZ", "B", "BZ", "S", "CD", "C1", "CM", "EC", "U", "T", "CG") or b in ("retail", "commercial", "supermarket") or lu.get("retail", 0) > 0:
        return "retail"
    if lu.get("pdr", 0) > 0:
        return "industrial"
    if lu.get("cie", 0) > 0:
        return "civic"
    if b in ("commercial",) or COMMERCIAL_ZONES.match(f["zoning"]):
        return "office" if f["zoning"].startswith("C-3") else "retail"
    return "house"


def decide_style(r):
    """r: use, year, hgt (above the front sidewalk), area, units, zoning, hood, in_fire, seed, facade, gable."""
    use, y, h, area = r["use"], r["year"], r["hgt"], r["area"]
    rnd = (r["seed"] * 2654435761 % 2**32) / 2**32
    old = y is None or y <= 1905
    fac = (r.get("facade") or "").lower()
    if use == "church":
        return "church"
    if use == "shed" or (h < 4.5 and area < 45):
        return "shed"
    # the tall ones first
    if h > 42:
        if y and y < 1950:
            return "tower_stone"
        if use in ("apartments", "house", "flats", "mixed", "hotel") and "glass" not in fac:
            if y and y >= 1995:
                return "tower_glass" if rnd < 0.7 or h > 75 else "modern_res"
            return "midcentury" if use != "hotel" else "office_mid"
        if "glass" in fac and not ("concrete" in fac and (y or 0) < 1995):
            return "tower_glass"
        if y and y >= 1995:
            return "tower_glass"
        if re.search("granite|stone|marble", fac) and (y or 0) >= 1980:
            return "tower_stone"
        return "office_mid"
    if use in ("civic", "school", "hospital"):
        if y and y < 1945:
            return "civic"
        if use == "civic" and y is None:
            return "civic"
        return "office_mid" if (y or 1960) < 1990 else ("tower_glass" if h > 18 else "modern_res")
    if use == "industrial":
        if y and y >= 1990 and h > 12:
            return "modern_res"
        return "warehouse"
    if use == "parking":
        return "warehouse" if y and y < 1945 else "office_mid"
    if use in ("retail", "office", "hotel"):
        if use == "hotel" and (y or 1910) < 1945:
            return "apartment_old" if h < 30 else "commercial_old"
        if h < 7.5:
            return "storefront"
        soma = r["hood"] in ("South of Market", "Potrero Hill", "Mission Bay") or r["zoning"].startswith(("UMU", "SALI", "PDR", "WMUG", "MUG"))
        if (y or 1912) < 1946:
            if h < 12 and area > 500 and soma:
                return "warehouse"
            if old and not r["in_fire"] and h < 14 and area < 350:
                return "victorian"
            return "commercial_old" if h >= 7.5 else "storefront"
        if y < 1985:
            return "office_mid" if h > 9 else "storefront"
        return "tower_glass" if h > 16 or rnd < 0.4 else "modern_res"
    # homes, with or without shops
    n = r["units"]
    big = n >= 7 or area > 420 or h > 16.5
    if y and y >= 1980:
        return "modern_res"
    if y and y >= 1946:
        return "midcentury"
    if y and y >= 1928 and not big:
        return "marina" if h < 12.5 else "apartment_old"
    if big and (n >= 6 or h > 16.5) and not (old and not r["in_fire"] and h < 16.5 and area < 420):
        return "apartment_old"
    if r["in_fire"]:
        if h < 6 and use == "mixed":
            return "storefront"
        return "edwardian"
    if old:  # 1900 is also the assessor's word for "unknown, old"
        if y == 1900 and not r.get("gable") and rnd < 0.25:
            return "edwardian"
        return "victorian"
    if y <= 1910 and rnd < (0.55 if y <= 1907 else 0.25):
        return "victorian"
    if y >= 1922 and n <= 2 and h < 11 and rnd < 0.6:
        return "marina"
    return "edwardian"


def decide_stories(style, h, hint):
    """Floors above the front sidewalk (a garage or raised basement counts), in agreement with the height."""
    fl, cap = FLOOR[style], CAP.get(style, 0.5)
    n = (h - cap) / fl
    if style in ("commercial_old", "office_mid", "tower_glass", "tower_stone", "apartment_old", "modern_res"):
        n = (h - cap - 1.2) / fl
    lo, hi = max(1, int(np.floor(n - 0.35))), max(1, int(np.ceil(n + 0.35)))
    k = max(1, round(n))
    if hint:
        # the assessor often leaves the garage level out of low buildings
        for c in ([hint, hint + 1] if h < 16 else [hint]):
            if lo <= c <= hi:
                per = (h - cap) / c
                if 2.6 <= per <= 6.5 or style in ("church", "civic", "warehouse"):
                    return int(c)
    return int(k)


POI_KEYS = ("shop", "amenity", "office", "craft", "healthcare", "tourism")
NOT_SHOPS = {"bench", "parking_space", "parking", "bicycle_parking", "waste_basket", "vending_machine", "post_box", "parking_entrance",
             "drinking_water", "toilets", "bicycle_rental", "atm", "telephone", "charging_station", "public_bookcase", "bbq",
             "motorcycle_parking", "fountain", "recycling", "taxi", "ticket_validator", "loading_dock", "clock", "table", "shelter",
             "bicycle_repair_station", "car_sharing", "trolley_bay", "school", "social_facility", "place_of_worship", "bus_station",
             "fire_station", "police", "university", "ferry_terminal", "townhall", "courthouse", "grave_yard", "prep_school"}


def shops():
    """[(x, z, kind, name)] for everything that keeps a shop front."""
    out = []
    for p in D.osm()["pois"]:
        t = p["tags"]
        k = None
        if t.get("shop") and t["shop"] not in ("no",):
            k = t["shop"]
        elif t.get("amenity") and t["amenity"] not in NOT_SHOPS:
            k = t["amenity"]
        elif t.get("healthcare"):
            k = "clinic"
        elif t.get("craft"):
            k = "craft"
        elif t.get("tourism") in ("gallery",):
            k = "gallery"
        elif t.get("leisure") in ("fitness_centre", "sports_centre"):
            k = "gym"
        if k:
            c = p["geom"].centroid
            out.append((c.x, c.y, k, t.get("name")))
    return out


def hexcolor(s):
    """OSM colour name or hex -> [r, g, b] in 0..1 sRGB, or None."""
    from PIL import ImageColor

    if not s:
        return None
    s = s.split(";")[0].strip()
    try:
        c = ImageColor.getrgb(s if not re.fullmatch(r"[0-9a-fA-F]{6}", s) else "#" + s)
    except ValueError:
        return None
    return [round(v / 255, 3) for v in c[:3]]


def join_osm(polys, osm_buildings, shift):
    """Index of the OSM building that covers each polygon best, or -1, and the covered share."""
    g = shapely.transform(np.array([b["poly"] for b in osm_buildings]), lambda a: a + shift)
    tree = shapely.STRtree(g)
    i, j = tree.query(polys, predicate="intersects")
    a = shapely.area(shapely.intersection(polys[i], g[j]))
    best, cov = np.full(len(polys), -1), np.zeros(len(polys))
    for k in np.argsort(a):
        best[i[k]], cov[i[k]] = j[k], a[k]
    cov /= np.maximum(shapely.area(polys), 1e-6)
    best[cov < 0.3] = -1
    return best, cov

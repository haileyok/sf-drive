"""Use, style, age, storeys and shops of each building, from parcels, assessor, land use, OSM and local knowledge."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

import buildings_data as D
from common import ll_to_xz

# Area burned in April 1906 (lon, lat). What stands inside was built or rebuilt later, with few exceptions.
_FIRE = [(-122.4252, 37.8060), (-122.4207, 37.7812), (-122.4256, 37.7803), (-122.4246, 37.7728), (-122.4268, 37.7690),
         (-122.4254, 37.7583), (-122.4169, 37.7588), (-122.4176, 37.7650), (-122.4120, 37.7690), (-122.4030, 37.7710),
         (-122.3895, 37.7825), (-122.3840, 37.7900), (-122.3920, 37.8010), (-122.4100, 37.8130), (-122.4250, 37.8090)]
FIRE = Polygon(np.column_stack(ll_to_xz(*np.array(_FIRE).T)))

# Market Street from the Ferry to Van Ness and on to Castro
_MARKET = [(-122.3945, 37.7951), (-122.4075, 37.7846), (-122.41931, 37.77518), (-122.4268, 37.7692), (-122.43515, 37.76263)]
MARKET = np.column_stack(ll_to_xz(*np.array(_MARKET).T))
DOWNTOWN, UPPER_MARKET = LineString(MARKET[:3]), LineString(MARKET[2:])
OLD_HOODS = {"Nob Hill": 0.0, "Tenderloin": 0.0, "Chinatown": 0.0, "Russian Hill": 0.1, "North Beach": 0.1}
NEW_HOODS = {"South of Market", "Mission Bay", "Potrero Hill"}
NEW_ZONES = re.compile(r"^(UMU|MU[RGO]|WMU|CMUO|RED|RH DTR|SB-DTR|TB DTR|MB|SALI|PDR|HP|P70)")
# when the ordinary house of a district was built, for those whose year is unknown or that of a later conversion
CONTEXT = {"Marina": (1922, 1936), "Potrero Hill": (1900, 1924), "Haight Ashbury": (1890, 1912), "Pacific Heights": (1892, 1926), "Hayes Valley": (1888, 1912),
           "Western Addition": (1885, 1914), "Castro/Upper Market": (1890, 1918), "Noe Valley": (1892, 1922), "Inner Sunset": (1908, 1928), "Twin Peaks": (1936, 1958),
           "Glen Park": (1900, 1938), "Bernal Heights": (1896, 1930), "Outer Mission": (1912, 1940), "Sunset/Parkside": (1928, 1942), "West of Twin Peaks": (1918, 1938),
           "Inner Richmond": (1905, 1926), "Outer Richmond": (1912, 1936), "Presidio Heights": (1900, 1926), "Lone Mountain/USF": (1902, 1928),
           "Bayview Hunters Point": (1900, 1942), "Portola": (1915, 1945), "Excelsior": (1910, 1945)}

COMMERCIAL_ZONES = re.compile(r"^(NC|C-|CRNC|CVR|CCB|CR|RCD|RC-|FOLSOM|SALI|WMUG|MUG|MUR|MUO|CMUO|UMU|NCT|NCD|SPD|RED-MX)")
SHOP_ZONES = re.compile(r"NC|NCT|NCD|C-3|CRNC|CVR|CCB|RCD|RC-|SPD")
RES_CLS = {"D", "Z", "F", "A5", "A", "LZ", "A15", "ZBM", "FS", "ZEU", "CO", "DA", "TIC", "COS", "FS5", "TH", "DD", "THBM", "PD",
           "F5", "TIA", "DBM", "FA", "DF", "F2", "LZBM", "DD5", "FS15", "OA", "AG", "XV", "AC", "ACG", "DA5", "OA5", "OA15", "TI15"}
SHOP_CLS = {"FS", "FS5", "FS15", "F2", "AC", "ACG", "C", "CZ", "CM", "HC", "RH1", "OC", "C1", "CD", "B", "BZ", "CG", "OA", "OA5", "OA15"}

# usual floor height, and what the ground floor has on top of that; roof build-up below the measured roof surface
FLOOR = {"victorian": 3.25, "edwardian": 3.1, "marina": 2.9, "midcentury": 2.75, "modern_res": 3.0, "apartment_old": 3.05,
         "commercial_old": 3.9, "warehouse": 4.6, "storefront": 4.4, "office_mid": 3.7, "tower_glass": 3.9,
         "tower_stone": 3.7, "civic": 4.8, "church": 7.0, "shed": 2.8, "pavilion": 3.8}
GROUND = {"apartment_old": 0.8, "commercial_old": 1.3, "modern_res": 0.8, "office_mid": 2.0, "tower_glass": 2.5, "tower_stone": 2.5, "civic": 1.0}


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


def modern_share(r):
    """How many of the houses that the books call new look it: hardly any in the old core, most in the districts that were rebuilt after 1995."""
    at = shapely.Point(r["x"], r["z"])
    if DOWNTOWN.distance(at) < 95:
        return 0.0
    if r["hood"] in OLD_HOODS:
        return OLD_HOODS[r["hood"]]
    if r["hood"] == "Financial District/South Beach":
        (ax, az), (bx, bz) = MARKET[0], MARKET[1]
        if (bx - ax) * (r["z"] - az) - (bz - az) * (r["x"] - ax) < 0:
            return 0.0  # north of Market
        return 0.9
    if r["hood"] in NEW_HOODS or NEW_ZONES.match(r["zoning"]) or UPPER_MARKET.distance(at) < 95:
        return 0.9
    return 0.25


def believed_year(r):
    """The year a house looks like. The roll often gives that of a conversion, and houses that only OSM has were given 2016.

    r as for decide_style, with x, z and guess: the year is only a guess. Large towers and halls keep their year."""
    y, use = r["year"], r["use"]
    if y is None or y < 1980 or use in ("parking", "church", "shed", "industrial") or r["hgt"] > 42 and not (use in ("apartments", "flats", "mixed", "hotel") and r["hgt"] < 70):
        return y
    a, b, m = ((r["seed"] * k % 2**32) / 2**32 for k in (2246822519, 3266489917, 668265263))
    share = modern_share(r)
    if use in ("civic", "school", "hospital") and share > 0:
        return y
    if use == "office" and r["hgt"] > 16:
        share = max(share, 0.3)
    lo, hi = CONTEXT.get(r["hood"], (1906, 1928))
    if r["in_fire"]:
        lo, hi = 1907, 1929
    context = int(lo + (hi - lo) * b)
    if r["hgt"] > 42:
        return context if share < 0.2 and a < 0.7 else y
    if y >= 1995 and not (r.get("guess") and share < 0.5):
        return y if a < share else context
    if share < 0.2 or r.get("guess"):
        return context
    # the eighties and early nineties: stucco boxes with aluminium windows, and copies of the neighbours
    return 1965 + int(14 * b) if m < 0.62 else context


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
    if y and 1905 < y < 1946:
        if h > 22 and r["zoning"].startswith("C-3") and rnd < (0.8 if use == "mixed" else 0.35):
            return "commercial_old"
        if r["hood"] == "Chinatown" and h > 7.5 and use != "house" and rnd < 0.8:
            return "apartment_old" if rnd < 0.48 or h > 16.5 else "commercial_old"
        if r["hood"] == "Nob Hill" and h > 12 and (n >= 4 or area > 240) and rnd < 0.5:
            return "apartment_old"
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
    """Floors above the front sidewalk (a garage or raised basement counts), in agreement with the height h of the roof or eaves.

    hint is a storey count from the assessor, OSM or the tower list. The assessor leaves the garage level out of low buildings."""
    fl, extra = FLOOR[style], GROUND.get(style, 0.0) + (4.0 if h > 45 else 0.4)
    best, out = 1e9, 1
    for k in range(1, max(2, int(h / 2.4) + 2)):
        per = (h - extra) / k
        c = abs(np.log(max(per, 0.5) / fl))
        if hint:
            d = min(abs(k - hint), abs(k - hint - 1)) if h < 16 else abs(k - hint)
            c += 0.35 * min(d / max(hint, 2), 0.6)
        if c < best:
            best, out = c, k
    return out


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


# Well-known buildings: name pattern -> facts. Colours are sRGB 0..1, the general impression of the wall.
KNOWN = [
    (r"^Transamerica Pyramid", {"style": "tower_stone", "year": 1972, "color": [0.86, 0.85, 0.82]}),
    (r"^555 California", {"style": "tower_stone", "year": 1969, "color": [0.40, 0.25, 0.20]}),
    (r"^101 California", {"style": "tower_glass", "year": 1982}),
    (r"Embarcadero Center \d|Embarcadero Center West", {"style": "office_mid", "color": [0.72, 0.69, 0.63]}),
    (r"^Russ Building", {"style": "tower_stone", "year": 1927, "color": [0.71, 0.62, 0.49]}),
    (r"Shell Building", {"style": "tower_stone", "year": 1929, "color": [0.69, 0.60, 0.48]}),
    (r"Hobart Building", {"style": "tower_stone", "year": 1914, "color": [0.78, 0.73, 0.64]}),
    (r"140 New Montgomery|Pacific Telephone", {"style": "tower_stone", "year": 1925, "color": [0.80, 0.77, 0.70]}),
    (r"Hunter-?Dulin", {"style": "tower_stone", "year": 1927, "color": [0.76, 0.66, 0.53]}),
    (r"^Mills (Building|Tower)", {"style": "commercial_old", "year": 1892, "color": [0.76, 0.70, 0.60]}),
    (r"Phelan Building", {"style": "commercial_old", "year": 1908, "color": [0.85, 0.82, 0.74]}),
    (r"^Flood Building", {"style": "commercial_old", "year": 1904, "color": [0.66, 0.64, 0.58]}),
    (r"Hibernia Bank", {"style": "civic", "year": 1892, "color": [0.80, 0.78, 0.72]}),
    (r"Hallidie Building", {"style": "commercial_old", "year": 1918, "color": [0.25, 0.33, 0.47]}),
    (r"San Francisco Federal Building$", {"style": "tower_glass", "year": 2007, "color": [0.55, 0.57, 0.58]}),
    (r"Phill?ip Burton", {"style": "office_mid", "year": 1964, "color": [0.62, 0.63, 0.62]}),
    (r"Asian Art Museum", {"style": "civic", "year": 1917, "color": [0.74, 0.72, 0.67]}),
    (r"Main Library", {"style": "civic", "year": 1996, "color": [0.76, 0.75, 0.71]}),
    (r"Bill Graham", {"style": "civic", "year": 1915, "color": [0.76, 0.74, 0.68]}),
    (r"Herbst Theatre|War Memorial", {"style": "civic", "year": 1932, "color": [0.75, 0.73, 0.67]}),
    (r"San Francisco Armory", {"style": "civic", "year": 1914, "color": [0.45, 0.27, 0.21]}),
    (r"San Francisco Mint$", {"style": "civic", "year": 1937, "color": [0.72, 0.70, 0.65]}),
    (r"Old Federal Reserve", {"style": "civic", "year": 1924, "color": [0.80, 0.78, 0.72]}),
    (r"Stanford Court", {"style": "commercial_old", "year": 1912, "color": [0.84, 0.79, 0.69]}),
    (r"^Apple Union Square", {"style": "tower_glass", "year": 2016, "color": [0.72, 0.73, 0.73]}),
    (r"^The Fairmont|Fairmont San Francisco", {"style": "civic", "year": 1907, "color": [0.88, 0.87, 0.82]}),
    (r"Mark Hopkins", {"style": "tower_stone", "year": 1926, "color": [0.75, 0.67, 0.55]}),
    (r"Westin St\.? Francis", {"style": "commercial_old", "year": 1904, "color": [0.45, 0.43, 0.41]}),
    (r"Hyatt Regency San Francisco$", {"style": "office_mid", "year": 1973, "color": [0.77, 0.74, 0.68]}),
    (r"Rincon Annex", {"style": "civic", "year": 1940, "color": [0.80, 0.78, 0.71]}),
    (r"Mission Dolores Basilica", {"style": "church", "year": 1918, "color": [0.90, 0.88, 0.82]}),
    (r"Old Mission Dolores", {"style": "church", "year": 1791, "color": [0.93, 0.91, 0.86]}),
    (r"Saints Peter and Paul", {"style": "church", "year": 1924, "color": [0.92, 0.91, 0.87]}),
    (r"Old Saint Mary", {"style": "church", "year": 1854, "color": [0.55, 0.30, 0.24]}),
    (r"Chronicle Building", {"style": "commercial_old", "year": 1924, "color": [0.74, 0.70, 0.62]}),
    (r"Contemporary Jewish Museum", {"style": "civic", "year": 1907, "color": [0.55, 0.33, 0.26]}),
    (r"Salesforce Transit Center", {"style": "tower_glass", "year": 2018, "color": [0.90, 0.90, 0.90]}),
    (r"Federal Reserve Bank", {"style": "office_mid", "year": 1983, "color": [0.72, 0.70, 0.66]}),
    (r"One Rincon Hill", {"style": "tower_glass", "year": 2008}),
    (r"Park Tower at Transbay|Millennium Tower|181 Fremont|Salesforce Tower|^Lumina|LUMINA|Infinity", {"style": "tower_glass"}),
]
# The Painted Ladies, 710 to 720 Steiner Street, and the larger house at 722: general impression of their colours.
PAINTED = {"710": [0.78, 0.66, 0.52], "712": [0.90, 0.85, 0.68], "714": [0.60, 0.68, 0.74], "716": [0.88, 0.84, 0.74],
           "718": [0.66, 0.74, 0.62], "720": [0.86, 0.74, 0.62], "722": [0.83, 0.80, 0.70]}


def cafe_pavilion(t):
    """A small glazed house on a square where people eat and drink, as on Union Square. Playgrounds have pavilions too."""
    return t.get("building") == "pavilion" and (t.get("amenity") in ("cafe", "restaurant", "fast_food", "bar", "ice_cream") or "shop" in t)


def known(name, addr=""):
    m = re.fullmatch(r"(7\d\d) STEINER ST", addr or "")
    if m and m[1] in PAINTED:
        return {"style": "victorian", "color": PAINTED[m[1]]}
    for pat, facts in KNOWN:
        if name and re.search(pat, name):
            return dict(facts)
    return {}


def parapet(style, area, seed, main):
    """Parapet height by style, with some variation."""
    r = ((seed * 2654435761) % 2**32) / 2**32
    if not main:
        return round(0.25 + 0.35 * r, 2)
    lo, hi = {"victorian": (0.5, 1.1), "edwardian": (0.5, 1.0), "marina": (0.4, 0.8), "midcentury": (0.2, 0.5), "modern_res": (0.6, 1.1),
              "apartment_old": (0.7, 1.2), "commercial_old": (0.9, 1.5), "warehouse": (0.5, 1.2), "storefront": (0.7, 1.4),
              "office_mid": (0.8, 1.2), "tower_glass": (1.0, 1.4), "tower_stone": (1.0, 1.5), "civic": (0.9, 1.5)}.get(style, (0.2, 0.4))
    return round(lo + (hi - lo) * r, 2)

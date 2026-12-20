"""Trees: the city's street-tree list plus OSM's, with a species class, a size from the trunk and, where lidar sees the crown, from its height."""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from common import CORE, OUT, WORK
from heightfield import H, X0, Z0
from streets_base import Props, ground, in_core, layer, log, masks, on_sidewalk, rnd, tree_of, xz
from streets_data import osm

# kind: (reference height, crown width at that height, (a, b): height = a * dbh_inches ** b, largest height)
CLASS = {
    "tree_plane": (11, 8, (2.6, .53), 22), "tree_brisbane": (8, 4.5, (2.5, .47), 14), "tree_ficus": (9, 8.5, (2.4, .49), 15),
    "tree_ginkgo": (9, 4, (2.8, .48), 16), "tree_magnolia": (7, 4.5, (2.3, .46), 13), "tree_pittosporum": (7, 6, (2.3, .42), 11),
    "tree_metrosideros": (7, 6, (2.2, .44), 12), "tree_plum": (5.5, 4.5, (2.3, .38), 8), "tree_cherry": (6, 4.5, (2.4, .42), 10),
    "tree_elm": (9, 8, (2.6, .48), 16), "tree_olive": (6, 5, (2.2, .41), 10), "tree_eucalyptus": (18, 10, (3.2, .55), 38),
    "tree_cypress": (13, 10, (2.6, .52), 24), "tree_pine": (14, 8, (2.8, .54), 27), "tree_redwood": (20, 6, (3.0, .62), 36),
    "palm_canary": (11, 8, (3.0, .39), 16), "palm_fan": (14, 3, (4.4, .42), 24), "palm_queen": (9, 5, (3.2, .42), 14),
    "tree_young": (3.5, 1.6, (2.4, .3), 4.5),
}
SPECIES = [  # first match wins, on the Latin name
    (r"platanus|patanus|liriodendron|acer (macro|platan|pseudo)|aesculus|catalpa", "tree_plane"),
    (r"lophostemon|tristan|melaleuca|callistemon|syzygium|agonis", "tree_brisbane"), (r"ficus|ceratonia|cinnamomum|umbellularia", "tree_ficus"),
    (r"ginkgo|liquidambar|populus|tilia|carpinus|alnus|betula|acer (rubrum|buerg|x free|sacch)", "tree_ginkgo"),
    (r"magnolia|eriobotrya|michelia|photinia|persea|citrus|macadamia", "tree_magnolia"),
    (r"pittosporum|hymenosporum|maytenus|ligustrum|laurus|myoporum|rhamnus|prunus (ilic|laur|lyon|caro)|xylosma|escallonia|viburnum|ilex|garrya|leptospermum", "tree_pittosporum"),
    (r"metrosideros|corymbia ficifolia|eucalyptus ficifolia|lagunaria|rhaphiolepis|ceanothus|bauhinia|cassia|tibouchina", "tree_metrosideros"),
    (r"prunus (cerasif|domest|x blir)|acer palmatum|robinia x|cotinus|cercis|sambucus", "tree_plum"),
    (r"prunus|pyrus|malus|crataegus|lagerstroemia|cornus|amelanchier|chitalpa", "tree_cherry"),
    (r"ulmus|zelkova|celtis|fraxinus|jacaranda|pistacia|koelreuteria|gleditsia|robinia|sophora|styphnol|tipuana|grevillea|albizia|juglans|melia", "tree_elm"),
    (r"eucalyptus|corymbia|acacia melanoxylon|casuarina", "tree_eucalyptus"),
    (r"olea|arbutus|quercus|acacia|geijera|schinus|lyonothamnus|heteromeles|brachychiton|searsia|rhus|dodonaea|feijoa|parrotia|salix", "tree_olive"),
    (r"cupressus|hesperocyparis|juniperus|taxus|thuja|chamaecyp|cupressocyp|callitris", "tree_cypress"), (r"sequoia|abies|picea|metasequoia|cedrus|araucaria", "tree_redwood"),
    (r"pinus|podocarpus|afrocarpus|pseudotsuga", "tree_pine"),
    (r"phoenix|jubaea", "palm_canary"), (r"washingtonia|trachycarpus|chamaerops|cordyline|brahea|livistona|yucca|dracaena", "palm_fan"),
    (r"syagrus|arecastrum|archontophoenix|howea|palm", "palm_queen"),
]
NOT_TREES = re.compile(r"planting site|stump|paved over|potential site|^tree\(s\)|asphalt|shrub", re.I)


def classify(species: str) -> str | None:
    s = (species or "").split("::")[0].strip().lower()
    if NOT_TREES.search(species or ""):
        return None
    for pat, k in SPECIES:
        if re.search(pat, s):
            return k
    return ""


def canopy():
    """Lidar height of vegetation above the ground on the 1 m grid, or None."""
    f = WORK / "canopy.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    d = WORK / "dsm.npy"
    if not d.exists():
        return None
    a = np.load(d, mmap_mode="r") - H.grid[:np.load(d, mmap_mode="r").shape[0]]
    return a


def crown_height(can, x, z, r, bdist):
    """Highest crown within r metres (95th percentile), away from buildings."""
    out = np.zeros(len(x))
    for n in range(len(x)):
        rr = min(r[n], max(bdist[n] - 0.7, 0.8))
        i, j, k = int(round(x[n] - X0)), int(round(z[n] - Z0)), int(np.ceil(rr))
        w = np.asarray(can[max(j - k, 0):j + k + 1, max(i - k, 0):i + k + 1], float)
        if w.size:
            out[n] = np.nanpercentile(w, 92)
    return out


def run(solid: list) -> Props:
    P, stat = Props(), defaultdict(int)
    m = masks()
    rows = []
    for r in layer("trees"):
        k = classify(r.get("species"))
        if k is None:
            stat["planting sites, stumps"] += 1
            continue
        dbh = re.match(r"\d+", str(r.get("mapdbh") or ""))
        rows.append((r["g"].x, r["g"].y, k, int(dbh.group(0)) if dbh else 0, r.get("siteinfo") or "", "city"))
    for n in osm()["node"]:
        t = n["t"]
        if t.get("natural") == "tree":
            sp = t.get("species") or t.get("genus") or t.get("taxon") or ("palm" if t.get("leaf_type") == "palm" else "")
            rows.append((n["x"], n["z"], classify(sp) or ("palm_canary" if t.get("leaf_type") == "palm" else ""), 0, "osm", "osm"))
    q = np.array([[r[0], r[1]] for r in rows])
    ok = in_core(q)
    rows, q = [r for r, k in zip(rows, ok) if k], q[ok]
    sd, inb = m.curb(q[:, 0], q[:, 1]), m.in_building(q[:, 0], q[:, 1])
    # out of the road; trees on medians stay where they are when the median exists in the curb lines
    fix = (sd > -0.45) & (sd < 3.2)
    w, good = on_sidewalk(q[fix], 0.85, 4.5)
    q[fix] = np.where(good[:, None], w, q[fix])
    drop = np.zeros(len(q), bool)
    drop[np.where(fix)[0][~good]] = True
    drop |= sd >= 3.2
    # trees whose address point is inside a house are front-yard trees: move the ones near the street
    bin_ = inb & (sd > -9) & (sd < -0.45)
    w, good = on_sidewalk(q[bin_], 1.0, 9)
    q[bin_] = np.where(good[:, None], w, q[bin_])
    drop[np.where(bin_)[0][~good]] = True
    drop |= m.in_building(q[:, 0], q[:, 1])
    stat["dropped: in the road or a building"] = int(drop.sum())
    # one tree per spot, the city's list first
    keep = []
    tr = tree_of(q)
    dead = drop.copy()
    order = sorted(range(len(q)), key=lambda i: (rows[i][5] != "city", -rows[i][3]))
    for i in order:
        if dead[i]:
            continue
        keep.append(i)
        rad = 1.6 if rows[i][5] == "city" else 2.5
        for j in tr.query_ball_point(q[i], rad if rows[i][5] == "city" else rad):
            if j != i:
                dead[j] = True
        for j in tr.query_ball_point(q[i], 5.0):
            if rows[j][5] == "osm" and j != i and rows[i][5] == "city":
                dead[j] = True
    q, rows = q[keep], [rows[i] for i in keep]
    can = canopy()
    dbh = np.array([r[3] for r in rows], float)
    bd = m.bdist(q[:, 0], q[:, 1])
    lid = crown_height(can, q[:, 0], q[:, 1], np.clip(dbh * 0.25, 1.5, 5), bd) if can is not None else np.zeros(len(q))
    gh = ground(q)
    sol = tree_of([s[:2] for s in solid]) if len(solid) else None
    n_lid = 0
    for (x, z), (_, _, kind, d, site, src), h_l, y, b in zip(q, rows, lid, gh, bd):
        u = rnd(round(x, 1), round(z, 1))
        if sol is not None and sol.query((x, z))[0] < 0.7:
            stat["dropped: on a pole"] += 1
            continue
        if not kind:            # unknown species: what is common on that kind of site
            kind = ["tree_plane", "tree_pittosporum", "tree_brisbane", "tree_ficus", "tree_elm", "tree_cherry"][int(u * 6)]
        ref, _, (a, p), top = CLASS[kind]
        if d == 0:
            d = 4 + 9 * rnd(x, "d")
        h = a * max(d, 1.5) ** p * (0.86 + 0.28 * u)
        palm = kind.startswith("palm")
        if 2.2 < h_l < 40 and b > 1.5:
            # the surveyed height wins where it is plausible for this trunk
            if 0.45 * h < h_l < 2.1 * h:
                h = h_l * 1.04
                n_lid += 1
        h = min(h, top)
        if (d <= 3 or h < 3.3) and not palm:
            kind, ref = "tree_young", 3.5
            h = float(np.clip(h, 2.6, 4.6))
        s = float(np.clip(h / ref, 0.35, 2.4))
        P.add(kind, x, y, z, u * 6.283, s, int(rnd(z, x, "v") * 3))
    stat["height from lidar"] = n_lid
    _parks(P, can, stat, q)
    log("trees", {k: len(v) for k, v in P.rows.items()}, dict(stat))
    return P


def at_sea(q):
    """Is there water at these places? (public/data/surface.png, class 6, one pixel per metre, north on top)"""
    from PIL import Image
    s = np.asarray(Image.open(OUT / "surface.png")) == 6
    return s[(CORE[3] - q[:, 1]).astype(int).clip(0, s.shape[0] - 1), (q[:, 0] - CORE[0]).astype(int).clip(0, s.shape[1] - 1)]


def _parks(P, can, stat, have):
    """Park and backyard trees that no list has: crowns seen by the lidar (local maxima of the canopy)."""
    f = WORK / "canopy.npy"
    if not f.exists():
        stat["park trees wait for canopy.npy"] = 1
        return
    from scipy.ndimage import gaussian_filter, maximum_filter
    c = np.nan_to_num(np.asarray(can, np.float32))
    s = gaussian_filter(c, 1.0)
    out = []
    # tall crowns are wide, so the window grows with the height
    for lo, hi, win in ((3.0, 6.0, 5), (6.0, 11.0, 7), (11.0, 60.0, 9)):
        pk = (maximum_filter(s, win) == s) & (c > lo) & (s > lo * 0.6) & (c <= hi)
        j, i = np.where(pk)
        out.append(np.c_[i + X0, j + Z0, c[j, i]])
    pk = np.concatenate(out)
    m = masks()
    pk = pk[in_core(pk[:, :2])]
    pk = pk[~at_sea(pk)]                                # piles, moored ferries and their floats
    sd = m.curb(pk[:, 0], pk[:, 1])
    pk = pk[(sd < -1.0) & (m.bdist(pk[:, 0], pk[:, 1]) > 1.0)]
    # crowns that belong to a listed tree
    d, _ = tree_of(have).query(pk[:, :2])
    pk = pk[d > np.clip(pk[:, 2] * 0.42, 2.8, 7)]
    pk = pk[np.argsort(-pk[:, 2])]
    keep, tr, dead = [], tree_of(pk[:, :2]), np.zeros(len(pk), bool)
    for i in range(len(pk)):
        if dead[i]:
            continue
        keep.append(i)
        for j in tr.query_ball_point(pk[i, :2], float(np.clip(pk[i, 2] * 0.33, 2.4, 6))):
            dead[j] = True
    pk = pk[keep]
    gy = ground(pk[:, :2], walk=False)
    zone = park_zones()
    for (x, z, h), y in zip(pk, gy):
        u = rnd(round(x), round(z), "park")
        mix = zone(x, z)
        if mix is None:
            stat["yard trees"] += 1
            mix = (("tree_pittosporum", .3), ("tree_olive", .5), ("tree_elm", .65), ("tree_magnolia", .75), ("tree_cherry", .85), ("tree_plum", .9), ("tree_pine", 1.0))
        else:
            stat["park trees"] += 1
        kind = next(k for k, p in mix if u <= p)
        if h > 15 and kind not in ("tree_eucalyptus", "tree_cypress", "tree_pine", "tree_redwood"):
            kind = "tree_eucalyptus" if rnd(x, "t") < 0.45 else "tree_cypress" if rnd(x, "t") < 0.75 else "tree_pine"
        if h < 7 and kind in ("tree_eucalyptus", "tree_cypress", "tree_pine", "tree_redwood"):
            kind = "tree_olive" if rnd(z, "t") < 0.6 else "tree_pittosporum"
        ref = CLASS[kind][0]
        P.add(kind, x, y, z, u * 6.283, float(np.clip(h * 1.03 / ref, 0.35, 2.4)), int(rnd(z, x, "v") * 3))


def park_zones():
    """Function (x, z) -> species mix of the park there, or None outside parks."""
    import shapely
    parks = [(shapely.Polygon(w["p"]).buffer(0), w["t"].get("name", "")) for w in osm()["other"] if w["t"].get("leisure") in ("park", "garden") and len(w["p"]) > 3]
    parks = [(p, n.replace("Buena Vista Park", "Buena Vista")) for p, n in parks if p.area > 700]
    st = shapely.STRtree([p for p, _ in parks])
    wild = (("tree_eucalyptus", .35), ("tree_cypress", .6), ("tree_pine", .8), ("tree_olive", .92), ("tree_pittosporum", 1.0))
    wood = (("tree_eucalyptus", .74), ("tree_cypress", .84), ("tree_pine", .90), ("tree_redwood", .93), ("tree_olive", .97), ("tree_pittosporum", 1.0))
    town = (("tree_elm", .2), ("tree_plane", .35), ("tree_cypress", .5), ("tree_pine", .65), ("tree_magnolia", .75), ("tree_olive", .9), ("tree_cherry", 1.0))

    from scipy.ndimage import uniform_filter
    land = np.load(WORK / "wild.npy")
    deep = uniform_filter((land == 3).astype(np.float32), 121)[::4, ::4]              # share of woodland within 60 m

    def f(x, z):
        k, i = int(round(z - Z0)), int(round(x - X0))
        if land[k, i]:
            return wood if deep[k // 4, i // 4] > 0.55 and "Buena Vista" not in [parks[j][1] for j in st.query(shapely.Point(x, z), predicate="within")] else wild
        return town if len(st.query(shapely.Point(x, z), predicate="within")) else None
    return f


if __name__ == "__main__":
    run([])

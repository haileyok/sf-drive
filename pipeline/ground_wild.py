"""Untended ground: the hills, the woods and the overgrown rest of big lots, told apart by the lidar and the aerial picture.

  python ground_wild.py          # after ground_aerial.py and ground_curbs.py -> WORK/ground_wild.pkl, WORK/wild.npy
  from ground_wild import polygons

region()    all of it: OSM's woods, scrub and nature reserves, parks that are hillsides (median slope over STEEP), and the parts
            of big lots that are far from the houses and wooded or steep
wild.npy    1 m grid like ground_h.npy: 0 tended, 1 dry grass, 2 scrub, 3 floor of a wood, 4 bare soil, 5 rock
polygons()  the same as shapes, smoothed, by the names of ground_classes.py: rock, dirt, meadow (dry grass and scrub), ivy and weeds (floors)
"""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np
import shapely

from common import CORE, WORK
from ground_io import put
from heightfield import NX, NZ, X0, Z0

STEEP = 0.29                  # rise per metre: Kite Hill and Corona Heights are above it, the parks with lawns below
NATURAL = ("wood", "scrub", "grassland", "heath", "bare_rock", "scree")
KIND = dict(grass=1, scrub=2, forest=3, dirt=4, rock=5)
EDGE = 16.0                   # the strip between a street and untended ground belongs to it, unless it is paved
F, R = WORK / "ground_wild.pkl", WORK / "wild.npy"


def grids():
    from scipy.ndimage import gaussian_filter

    h = np.load(WORK / "ground_h.npy")
    dsm = np.load(WORK / "dsm.npy")
    gz, gx = np.gradient(gaussian_filter(h, 1.0))
    slope = np.hypot(gx, gz)
    return h, slope, dsm - h - 0.5 * slope


def colours():
    """Mean colour of the aerial picture per cell of the 1 m grid, NaN outside the core."""
    a = np.load(WORK / "aerial_core.npy", mmap_mode="r")
    n = int(CORE[2] - CORE[0])
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.fromarray(np.asarray(a)).resize((n, n), Image.BOX), np.float32)
    out = np.full((NZ, NX, 3), np.nan, np.float32)
    # a cell of the height grid is centred on a whole metre, a pixel on a half
    i, k = int(CORE[0] - X0), int(CORE[1] - Z0)
    out[k:k + n, i:i + n] = im
    return out


def region(slope, tall, paved):
    """Raster of all untended ground."""
    from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt, uniform_filter

    from ground_curbs import buildings, parcels
    from ground_osm import load
    from ground_surface import rasterize

    ways, areas = load()
    core = shapely.box(*CORE)
    out = []
    for g, t in areas:
        if not g.intersects(core) or g.area < 400 or t.get("building") or t.get("tunnel") == "yes":
            continue
        na, le = t.get("natural"), t.get("leisure")
        if na in NATURAL or le == "nature_reserve" or t.get("landuse") == "forest":
            out.append(g)
        elif le in ("park", "garden", "dog_park", "common") and g.area > 3000:
            m = rasterize([g]) > 0
            if m.any() and np.median(slope[m]) > STEEP:
                out.append(g)
    w = rasterize(out) > 0
    b = rasterize([g for g, _ in buildings()]) > 0
    # big lots: what lies away from the houses, under trees or steep
    lots = [g for g, _ in parcels() if g.area > 2500 and g.intersects(core)]
    away = distance_transform_edt(~b) > 9.0
    # ... or on a slope and without paving, which is what lies around reservoirs and masts
    soil = uniform_filter((~paved).astype(np.float32), 9) > 0.8
    q = (rasterize(lots) > 0) & away & ((tall > 3.0) | (slope > 0.45) | (slope > 0.12) & soil)
    q = binary_opening(binary_closing(q, np.ones((7, 7))) & away, np.ones((7, 7)))
    # tended ground stays tended: pitches, playgrounds, car parks and the lawns of parks
    keep = [g for g, t in areas if t.get("leisure") in ("pitch", "playground", "track", "golf_course", "swimming_pool") or t.get("amenity") in ("parking", "school")
            or t.get("landuse") == "cemetery" or t.get("natural") == "water"
            or t.get("leisure") in ("park", "garden") and g.area > 3000 and np.median(slope[rasterize([g]) > 0] if (rasterize([g]) > 0).any() else [0]) <= STEEP]
    q &= rasterize(keep) == 0
    hard = rasterize([g for g, t in areas if t.get("natural") == "water" or t.get("leisure") in ("pitch", "playground")]) > 0
    D = pickle.loads((WORK / "ground_faces.pkl").read_bytes())
    land = rasterize([f for f, l in zip(D["faces"], D["label"]) if l in ("block", "island", "sliver")]) > 0
    w = (w | q) & land & ~b & ~hard
    row = land & ~b & ~hard & (rasterize([g for g, _ in parcels()]) == 0)
    w = binary_opening(w & ~(row & paved), np.ones((3, 3)))
    far = distance_transform_edt(~binary_opening(w, np.ones((9, 9))))
    strip = row & ~paved & ((far < EDGE) | (far < 3 * EDGE) & (uniform_filter(slope, 9) > 0.25))
    return binary_closing(w | binary_opening(strip, np.ones((3, 3))), np.ones((3, 3))) & land & ~b & ~hard


def smooth(m, r, least):
    """A mask as rounded shapes."""
    import rasterio.features
    from rasterio.transform import Affine

    ps = [shapely.geometry.shape(s) for s, v in rasterio.features.shapes(m.astype(np.uint8), mask=m, transform=Affine(1, 0, X0 - 0.5, 0, 1, Z0 - 0.5)) if v]
    ps = [p.buffer(r).buffer(-2 * r).buffer(r).simplify(0.5) for p in ps if p.area > least]
    out = []
    for p in ps:
        for q in shapely.get_parts(p):
            if q.geom_type == "Polygon" and q.area > least:
                out.append(shapely.Polygon(q.exterior, [h for h in q.interiors if shapely.Polygon(h).area > least]))
    return out


def build():
    from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt, gaussian_filter, median_filter

    from ground_surface import rasterize

    h, slope, tall = grids()
    c = colours()
    lum = np.nan_to_num(c.mean(2), nan=90.0)
    green = np.nan_to_num(2 * c[..., 1] - c[..., 0] - c[..., 2], nan=0.0)
    warm = np.nan_to_num(c[..., 0] - c[..., 2], nan=0.0)
    del c
    lum, green, warm = (median_filter(v, 3) for v in (lum, green, warm))
    big = median_filter(tall, 3)
    w = region(slope, tall, binary_opening((lum > 100) & (warm < 2) & (green < 7) & (big < 0.5), np.ones((3, 3))))
    wood = binary_closing(big > 3.0, np.ones((7, 7))) & w
    rock = w & ~wood & (slope > 0.75) & (green < 6) & (big < 0.7)
    rock |= w & ~wood & (slope > 1.05) & (big < 1.0)
    rock = binary_closing(binary_opening(rock, np.ones((2, 2))), np.ones((4, 4)))
    # trails and worn places are paler than the dry grass around them; only the ground itself counts for the mean
    low = (w & (big < 0.7)).astype(np.float32)
    mean = gaussian_filter(lum * low, 14) / np.maximum(gaussian_filter(low, 14), 0.02)
    bare = w & ~wood & ~rock & (lum > mean + 11) & (lum > 92) & (green < 5) & (big < 0.4)
    # soil fades into the grass by the map that lawn.ts reads, and that begins 3.5 m from the kerb
    D = pickle.loads((WORK / "ground_faces.pkl").read_bytes())
    bare = binary_opening(bare & (distance_transform_edt(rasterize([f for f, l in zip(D["faces"], D["label"]) if l in ("block", "island", "sliver")]) > 0) > 4.5), np.ones((2, 2)))
    scrub = w & ~wood & ~rock & ~bare & ((big > 0.55) | (gaussian_filter(green, 1.0) > 9))
    scrub = binary_opening(binary_closing(scrub, np.ones((3, 3))), np.ones((3, 3)))
    out = np.zeros(w.shape, np.uint8)
    out[w] = 1
    for k, m in (("scrub", scrub), ("forest", wood), ("dirt", bare), ("rock", rock)):
        out[m & w] = KIND[k]
    put(R, out)
    # below trees and in thickets: ivy and brambles in one place, needles and weeds in the next. What lies on top is cut out of what lies below
    # it by ground_classes.py, so every kind may reach under the one before
    spots = gaussian_filter(np.random.default_rng(5).normal(size=out.shape).astype(np.float32), 5.0)
    ivy = (out == 3) & (spots > np.percentile(spots[::7, ::7], 58))
    P = dict(rock=smooth(out == 5, 0.9, 14), dirt=smooth(out == 4, 0.6, 6), ivy=smooth(ivy, 1.5, 30), weeds=smooth(out == 3, 1.5, 60), meadow=smooth(out > 0, 1.5, 60))
    put(F, P)
    n = np.bincount(out.ravel(), minlength=6)
    print("untended ground, ha:", {k: round(float(n[v]) / 1e4, 1) for k, v in KIND.items()}, "shapes:", {k: len(v) for k, v in P.items()})
    print("colour there, percentiles 10 50 90: brightness", np.percentile(lum[w], [10, 50, 90]).round(), "green", np.percentile(green[w], [10, 50, 90]).round(),
          "red - blue", np.percentile(warm[w], [10, 50, 90]).round())


@lru_cache
def polygons():
    if not F.exists():
        build()
    return pickle.loads(F.read_bytes())


if __name__ == "__main__":
    build()

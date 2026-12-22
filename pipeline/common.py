"""Shared frame, paths and helpers for the map pipeline.

World frame: UTM zone 10N (EPSG:26910) metres, minus a fixed origin.
  x = east, z = north, y = up (NAVD88 metres). This is Babylon's left-handed frame.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from pyproj import Transformer

E0, N0 = 551424.0, 4181376.0
TILE = 256.0
# Core tiles: i in [I0, I1), j in [J0, J1). Tile (i, j) covers x in [i*TILE, (i+1)*TILE).
I0, I1, J0, J1 = -14, 9, -13, 10
if os.environ.get("SF_CORE"):          # another core for trying things out or adding a piece: "i0,i1,j0,j1" (with its own SF_WORK and SF_OUT)
    I0, I1, J0, J1 = map(int, os.environ["SF_CORE"].split(","))
CORE = (I0 * TILE, J0 * TILE, I1 * TILE, J1 * TILE)  # xmin, zmin, xmax, zmax
MARGIN = 300.0  # data kept around the core so that edges are complete

REPO = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("SF_RAW", Path.home() / "scratch-ref/sf-drive/raw"))
WORK = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work"))
OUT = Path(os.environ.get("SF_OUT", REPO / "public/data"))

_fwd = Transformer.from_crs(4326, 26910, always_xy=True)
_inv = Transformer.from_crs(26910, 4326, always_xy=True)


def open_url(url: str, timeout: float = 180):
    """A download that says nothing about who asks."""
    import urllib.request

    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"}), timeout=timeout)


def ll_to_xz(lon, lat):
    e, n = _fwd.transform(lon, lat)
    return np.asarray(e) - E0, np.asarray(n) - N0


def xz_to_ll(x, z):
    return _inv.transform(np.asarray(x) + E0, np.asarray(z) + N0)


def coords_to_xz(coords) -> np.ndarray:
    a = np.asarray(coords, dtype=float)
    x, z = ll_to_xz(a[:, 0], a[:, 1])
    return np.column_stack([x, z])


def geom_to_xz(geom):
    """Reproject a shapely lon/lat geometry to world x/z."""
    import shapely

    return shapely.transform(geom, coords_to_xz)


def core_ll_bbox(margin: float = MARGIN):
    """lon/lat bbox (w, s, e, n) of the core plus a margin."""
    x0, z0, x1, z1 = CORE
    lon, lat = xz_to_ll(
        [x0 - margin, x1 + margin, x0 - margin, x1 + margin],
        [z0 - margin, z0 - margin, z1 + margin, z1 + margin],
    )
    return min(lon), min(lat), max(lon), max(lat)


def tile_of(x: float, z: float) -> tuple[int, int]:
    return int(np.floor(x / TILE)), int(np.floor(z / TILE))


def tiles():
    for j in range(J0, J1):
        for i in range(I0, I1):
            yield i, j


def tile_id(i: int, j: int) -> str:
    return f"{i}_{j}"

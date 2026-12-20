"""Fetch the 2023 lidar point tiles (Entwine EPT on S3) that cover the core, cached in RAW/lidar/ept.

  python lidar_fetch.py            # octree levels 0..8 (about 0.5 m spacing), the core plus MARGIN
  python lidar_fetch.py --dry      # only count

EPT nodes are named D-X-Y-Z; every level adds points, so all levels are needed for the full density.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import urllib3
from pyproj import Transformer

from common import CORE, E0, MARGIN, N0, RAW

BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_SanFrancisco_1_B23/"
DIR = RAW / "lidar" / "ept"
MAX_LEVEL = 8  # all levels to 8 give about 16 points per square metre; level 9 would add 2 billion points
http = urllib3.PoolManager(maxsize=96, headers={"User-Agent": "asset-fetch/1.0"}, retries=urllib3.Retry(8, backoff_factor=0.5, status_forcelist=[500, 502, 503]))


def get(path: str) -> bytes:
    out = DIR / path
    if out.exists() and out.stat().st_size:
        return out.read_bytes()
    r = http.request("GET", BASE + path, timeout=60)
    if r.status != 200:
        raise RuntimeError(f"{path}: HTTP {r.status}")
    if "Content-Length" in r.headers and int(r.headers["Content-Length"]) != len(r.data):
        raise RuntimeError(f"{path}: short read")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_bytes(r.data)
    tmp.rename(out)
    return r.data


@lru_cache
def meta():
    return json.loads(get("ept.json"))


def merc_bbox(margin=MARGIN):
    t = Transformer.from_crs(26910, 3857, always_xy=True)
    x0, z0, x1, z1 = CORE
    s = np.linspace(0, 1, 20)
    xs = np.concatenate([x0 - margin + s * (x1 - x0 + 2 * margin)] * 2 + [np.full(20, x0 - margin), np.full(20, x1 + margin)])
    zs = np.concatenate([np.full(20, z0 - margin), np.full(20, z1 + margin)] + [z0 - margin + s * (z1 - z0 + 2 * margin)] * 2)
    mx, my = t.transform(xs + E0, zs + N0)
    return mx.min(), my.min(), mx.max(), my.max()


def node_bounds(key: str):
    d, i, j, k = map(int, key.split("-"))
    b = meta()["bounds"]
    s = (b[3] - b[0]) / 2**d
    return b[0] + i * s, b[1] + j * s, b[2] + k * s, b[0] + (i + 1) * s, b[1] + (j + 1) * s, b[2] + (k + 1) * s


def wanted(max_level=MAX_LEVEL, margin=MARGIN) -> dict[str, int]:
    """key -> point count, for all nodes touching the bbox down to max_level."""
    w, s, e, n = merc_bbox(margin)

    def hit(key):
        if int(key.split("-")[0]) > max_level:
            return False
        b = node_bounds(key)
        return b[0] < e and b[3] > w and b[1] < n and b[4] > s

    out, todo = {}, ["0-0-0-0"]
    with ThreadPoolExecutor(48) as ex:
        while todo:
            pages = list(ex.map(lambda k: json.loads(get(f"ept-hierarchy/{k}.json")), todo))
            todo = []
            for page in pages:
                for key, count in page.items():
                    if not hit(key):
                        continue
                    if count == -1:
                        todo.append(key)
                    elif count:
                        out[key] = count
    return out


def path(key: str):
    return DIR / f"ept-data/{key}.laz"


def main():
    keys = wanted()
    by = {}
    for k, c in keys.items():
        d = int(k.split("-")[0])
        by[d] = (by.get(d, (0, 0))[0] + 1, by.get(d, (0, 0))[1] + c)
    for d in sorted(by):
        print(f"level {d}: {by[d][0]} nodes, {by[d][1] / 1e6:.1f} M points")
    if "--dry" in sys.argv:
        return
    todo = sorted((k for k in keys if not path(k).exists()), key=lambda k: int(k.split("-")[0]))
    print(f"{len(todo)} of {len(keys)} nodes to download", flush=True)
    done = 0
    with ThreadPoolExecutor(96) as ex:
        for b in ex.map(lambda k: len(get(f"ept-data/{k}.laz")), todo):
            done += 1
            if done % 2000 == 0:
                print(done, flush=True)
    print("done")


if __name__ == "__main__":
    main()

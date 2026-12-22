"""Takes the ground out of places that others lay their own floor in (LANDMARKS' Pyramid plaza and the redwood grove's floor, inside the
property line: GROUND keeps the road, the kerbs and the public walk up to its back edge, and every tree well whole, also one that reaches
over the line: the other floor goes round it).

  python cutout.py <region dir> <rings.json>
rings.json: {"frame": "world x, z", "rings": [[[x, z], ...], ...]} (closed or not). Run after build.py and before split.py and map.py: every
file build.py wrote (<region>/<i>_<j>.sfm in the round tile's frame, fine.sfm in the world's) loses what lies inside the rings, the triangles
across a ring's edge laid anew outside it (heights, normals, colours and uv from the plane of the triangle they come from, corners of the
triangle kept bit for bit). The first run keeps the files as they were in <region>/uncut/ and every run starts from those, so it can be run
again with another outline. A file that nothing of the rings touches is copied back unchanged.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
import sfm  # noqa: E402

TILE = 256.0


def cut(M, H, off):
    """M less the polygon H (world x, z); positions of M are world less off (x, 0, z). Returns (meshes, triangles touched)."""
    Hl = shapely.affinity.translate(H, -off[0], -off[1])
    shapely.prepare(Hl)
    out, gone = [], 0
    for m in M:
        P, T = m["position"], m["index"].reshape(-1, 3)
        tri = shapely.polygons(P[T][:, :, [0, 2]].astype(np.float64))
        hit = shapely.intersects(Hl, tri)
        if not hit.any():
            out.append(m)
            continue
        keep = [T[~hit]]
        extra = {k: [] for k in m if k not in ("name", "material", "index")}
        nv = len(P)
        for t in np.flatnonzero(hit):
            rest = tri[t].difference(Hl)
            gone += 1
            if rest.is_empty:
                continue
            A3 = P[T[t]][:, [0, 2]].astype(np.float64)
            a, b, c = A3
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-12:
                continue
            for g in getattr(rest, "geoms", [rest]):
                if g.geom_type != "Polygon" or g.area < 1e-7:
                    continue
                for piece in shapely.constrained_delaunay_triangles(g).geoms:
                    if shapely.area(piece) < 1e-8:
                        continue
                    q = np.array(piece.exterior.coords)[:3]
                    u = ((b[0] - q[:, 0]) * (c[1] - q[:, 1]) - (c[0] - q[:, 0]) * (b[1] - q[:, 1])) / det
                    v = ((c[0] - q[:, 0]) * (a[1] - q[:, 1]) - (a[0] - q[:, 0]) * (c[1] - q[:, 1])) / det
                    w = np.stack([u, v, 1 - u - v], 1)
                    for i in range(3):                                  # a corner of the triangle itself: exactly that corner
                        same = np.flatnonzero((A3 == q[i]).all(1))
                        if len(same):
                            w[i] = np.eye(3)[same[0]]
                    o1 = np.sign((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
                    order = [0, 1, 2] if np.sign(det) == o1 else [0, 2, 1]
                    for k in extra:
                        A = m[k][T[t]].astype(np.float64)
                        V = w[order] @ A
                        if k == "position":
                            V[:, 0], V[:, 2] = q[order, 0], q[order, 1]
                        extra[k].append(np.round(V).astype(m[k].dtype) if m[k].dtype.kind in "iu" else V.astype(m[k].dtype))
                    keep.append(np.array([[nv, nv + 1, nv + 2]]))
                    nv += 3
        r = dict(m)
        for k in extra:
            if extra[k]:
                r[k] = np.concatenate([m[k], *extra[k]])
        r["index"] = np.concatenate(keep).astype(np.uint32)
        if len(r["index"]):
            out.append(r)
    return out, gone


def write(f, M):
    # sfm.write takes normals as -1..1 and makes bytes of them: bytes read from a file go back as they were (k / 127 * 127 rounds to k)
    sfm.write(f, [m | {"normal": m["normal"][:, :3] / 127.0} if "normal" in m and m["normal"].dtype.kind == "i" else m for m in M])


def area(region, rings):
    """The rings less the tree wells (build.py's places.json) and 1 cm round them."""
    H = shapely.union_all([shapely.Polygon(r) for r in rings]).buffer(0)
    pl = Path(region) / "places.json"
    if pl.exists():
        W = [shapely.Polygon(w["ring"]) for w in json.loads(pl.read_text())["wells"]]
        W = [w for w in W if w.intersects(H.buffer(1.0))]
        if W:
            H = H.difference(shapely.union_all(W).buffer(0.01, join_style="mitre"))
    return H


def main(region, rings):
    region = Path(region)
    J = json.loads(Path(rings).read_text())
    H = area(region, J["rings"])
    keep = region / "uncut"
    keep.mkdir(exist_ok=True)
    files = sorted(f for f in region.glob("*.sfm") if f.stem == "fine" or len(f.stem.split("_")) == 2)
    for f in files:
        if not (keep / f.name).exists():
            shutil.copy2(f, keep / f.name)
    x0, z0, x1, z1 = H.bounds
    for f in files:
        src = keep / f.name
        off = (0.0, 0.0)
        if f.stem != "fine":
            i, j = map(int, f.stem.split("_"))
            off = (i * TILE, j * TILE)
        if f.stem != "fine" and (x1 < off[0] or x0 > off[0] + TILE or z1 < off[1] or z0 > off[1] + TILE):
            N, gone = None, 0
        else:
            M = sfm.read(src)
            N, gone = cut(M, H, off)
        if gone:
            write(f, N)
            print(f"{f.name}: {gone} triangles touched, {sum(len(m['index']) for m in M)} -> {sum(len(m['index']) for m in N)}", flush=True)
        else:
            shutil.copy2(src, f)
    print(f"cut out {H.area:.0f} m2 in {len(J['rings'])} rings")


if __name__ == "__main__":
    main(*sys.argv[1:3])

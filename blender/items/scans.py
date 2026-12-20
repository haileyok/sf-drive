"""Scanned plants (polyhaven.com, CC0, glTF with 1k textures in raw/items/ph) as parts of an item: read with numpy, thinned, their texture is the label scan_<n>."""
import json
import math
from pathlib import Path

import numpy as np
from itemkit import Mat, _decimate, lin

PH = Path.home() / "scratch-ref/sf-drive/raw/items/ph"
SCANS = ["fern_02", "flower_gazania", "periwinkle_plant", "weed_plant_02", "shrub_sorrel_01", "dandelion_01", "calathea_orbifolia_01", "pachira_aquatica_01", "potted_plant_02", "shrub_01"]  # as in labels_plants.py
KIND = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
TYPE = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
MESH, THIN = {}, {}


def _array(g, blob, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    t, n = np.dtype(TYPE[a["componentType"]]), KIND[a["type"]]
    o, st = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or t.itemsize * n
    raw = np.frombuffer(blob, np.uint8, st * (a["count"] - 1) + t.itemsize * n, o)
    rows = np.lib.stride_tricks.as_strided(raw, (a["count"], t.itemsize * n), (st, 1)).copy()
    return rows.view(t).reshape(a["count"], n)


def meshes(name):
    """[(node name, material name, V z-up, T, uv v-up)] in metres, each plant round its own root"""
    if name not in MESH:
        f = next((PH / name).glob("*.gltf"))
        g = json.loads(f.read_text())
        blob = (f.parent / g["buffers"][0]["uri"]).read_bytes()
        out = []
        for nd in sorted((n for n in g["nodes"] if "mesh" in n), key=lambda n: n["name"]):
            x, y, z, w = nd.get("rotation", (0, 0, 0, 1))
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            for p in g["meshes"][nd["mesh"]]["primitives"]:
                V = _array(g, blob, p["attributes"]["POSITION"]).astype(float) * nd.get("scale", (1, 1, 1)) @ R.T
                T = _array(g, blob, p["indices"]).reshape(-1, 3).astype(int)
                uv = _array(g, blob, p["attributes"]["TEXCOORD_0"]).astype(float)
                out.append((nd["name"], g["materials"][p["material"]]["name"], np.column_stack([V[:, 0], -V[:, 2], V[:, 1]]), T, np.column_stack([uv[:, 0], 1 - uv[:, 1]])))
        MESH[name] = out
    return MESH[name]


def thinned(name, i, tris):
    """plant i of a scan with about `tris` triangles -> V, T, uv per corner"""
    k = (name, i, int(tris))
    if k not in THIN:
        _, _, V, T, uv = meshes(name)[i]
        u, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)  # corners split by the texture come together again, or the plant falls apart
        T2 = inv.ravel()[T]
        ok = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
        C = uv[T[ok]]
        if ok.sum() > tris:
            THIN[k] = _decimate(u, T2[ok], C.reshape(-1, 2), tris / ok.sum())
        else:
            THIN[k] = u, T2[ok], C.reshape(-1, 2)
    return THIN[k]


def plant(k, name, i, x=0.0, y=0.0, z=0.0, rz=0.0, s=1.0, tris=1500, tint="#ffffff", rx=0.0, ry=0.0, rough=.5, far=.24, dark=.55):
    """set plant i of a scan down; darker towards its root. far = share of the triangles that is left in the distance"""
    V, T, C = thinned(name, i, tris if k.lod == 0 else max(24, min(tris, len(meshes(name)[i][3])) * far))
    t0, top = lin(tint) * k.u(.88, 1.1), max(1e-3, np.percentile(V[:, 2], 90))
    with k.at(x, y, z, rx, ry, rz, s):
        k.add(V, T, Mat(label=f"scan_{SCANS.index(name)}", cut=True, rough=rough, wear=0, dirt=.04, var=.05, dust=0), C, sharp=180, solid=False,
              tint=lambda P: t0 * (dark + (1 - dark) * np.clip(P[:, 2] / top, 0, 1))[:, None])

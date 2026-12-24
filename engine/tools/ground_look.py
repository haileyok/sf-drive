"""The ground as its program draws it, without the graphics card: the parts' triangles near an eye, traced in Chrome's SwiftShader by
tools/ground_look.mjs with the real surface programs (wgsl/surfaces/ground.wgsl and water.wgsl, pbr for the rest) under a plain sun and sky (no bounce
light, no buildings: only what the parts named hold), through the engine's film. For judging how the ground looks from where people are:
the size of the stones, repeats, joints, paint, wear.

  python ground_look.py <out.png> --parts dir[,dir...] --at x,z (world) [--eye 1.7] [--yaw 0 (north, clockwise)] [--pitch -12] [--fov 60]
                        [--size 960x540] [--spp 4] [--hour 15] [--ev 0] [--reach 120] [--threads 4] [--views "x,z,eye,yaw,pitch;..."]

Several views of the same place go side by side when --views is given (two to a row). Pictures and the triangles are prepared here
(mip chains cached in $SF_LOOK or ~/scratch-ref/sf-drive/work/ground/look); the picture is drawn in a sandbox without /dev/dri.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
ORIGIN = np.array([830.0, 0.0, 2135.0])
CACHE = Path(os.environ.get("SF_LOOK", Path.home() / "scratch-ref/sf-drive/work/ground/look"))
NONE = 0xFFFFFFFF
FLAG = {"cutout": 1, "thin": 2, "glass": 4, "lit": 8, "nocast": 16, "timed": 32}
SIZES = [4096, 2048, 1024, 512, 256, 128]
CELL = 0.5                      # m: the plan grid the rays walk through


def oct16(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-12)
    x, y, z = n[:, 0].copy(), n[:, 1].copy(), n[:, 2]
    neg = z < 0
    x2 = (1 - np.abs(n[:, 1])) * np.where(n[:, 0] >= 0, 1, -1)
    y2 = (1 - np.abs(n[:, 0])) * np.where(n[:, 1] >= 0, 1, -1)
    x[neg], y[neg] = x2[neg], y2[neg]
    qx = np.round(np.clip(x, -1, 1) * 32767).astype(np.int32) & 0xFFFF
    qy = np.round(np.clip(y, -1, 1) * 32767).astype(np.int32) & 0xFFFF
    return (qx | (qy << 16)).astype(np.uint32)


def read_part(d):
    """[(pos (n, 3) scene, oct normals (n,), uv (n, 2), col (n,) u32, x (n,) u32, idx (m, 3), mats (m,))], part.json"""
    j = json.loads((d / "part.json").read_text())
    b = np.fromfile(d / j["bin"], np.uint8)

    def arr(off, dt, n):
        return np.frombuffer(b, dt, count=n, offset=off)

    out = []
    for inst in j["instances"]:
        if inst.get("form") == "reference":
            continue
        m = j["meshes"][inst["mesh"]]
        v, t = m["verts"], m["tris"]
        M = np.array(inst["m"], float).reshape(3, 4)
        P = arr(m["pos"], np.float32, v * 3).reshape(-1, 3).astype(float) @ M[:, :3].T + M[:, 3]
        if m.get("nrmFormat") == "oct16":
            from_oct = arr(m["nrm"], np.uint32, v)
            e = np.stack([(from_oct & 0xFFFF).astype(np.int16), (from_oct >> 16).astype(np.int16)], 1) / 32767.0
            N = np.column_stack([e, 1 - np.abs(e).sum(1)])
            k = N[:, 2] < 0
            N[k, 0], N[k, 1] = (1 - np.abs(e[k, 1])) * np.sign(e[k, 0]), (1 - np.abs(e[k, 0])) * np.sign(e[k, 1])
        else:
            N = arr(m["nrm"], np.float32, v * 3).reshape(-1, 3).astype(float)
        N = N @ M[:, :3].T
        uv = arr(m["uv"], np.float32, v * 2).reshape(-1, 2) if m.get("uv") is not None else np.zeros((v, 2), np.float32)
        col = arr(m["col"], np.uint32, v) if m.get("col") is not None else np.full(v, NONE, np.uint32)
        x = arr(m["x"], np.uint32, v) if m.get("x") is not None else np.zeros(v, np.uint32)
        F = arr(m["idx"], np.uint32, t * 3).reshape(-1, 3)
        mats = arr(m["mats"], np.uint16, t).astype(np.uint32) if m.get("mats") is not None else np.full(t, m.get("mat", 0), np.uint32)
        out.append((P, oct16(N), uv, col, x, F, mats))
    return out, j


def mip_chain(path, size, cache):
    """Raw RGBA8 levels of a picture laid on a size x size square, from size down to 1, cached."""
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{size}".encode()).hexdigest()[:20]
    f = cache / f"{key}.mip"
    if f.exists():
        return f
    im = Image.open(path).convert("RGBA")
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    a = np.asarray(im, np.float32)
    levels = []
    while True:
        levels.append(np.round(a).astype(np.uint8))
        if a.shape[0] == 1:
            break
        a = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as h:
        for l in levels:
            h.write(l.tobytes())
    tmp.rename(f)
    return f


def side(path):
    im = Image.open(path)
    s = max(im.size)
    return next(z for z in SIZES[::-1] if z >= min(s, 4096))


def ground_height(P, F, x, z):
    T = P[F]
    a, b, c = T[:, 0, [0, 2]], T[:, 1, [0, 2]], T[:, 2, [0, 2]]
    p = np.array([x, z])
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    l1 = ((b[:, 1] - c[:, 1]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[1] - c[:, 1])) / np.where(ok, d, 1)
    l2 = ((c[:, 1] - a[:, 1]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1])) / np.where(ok, d, 1)
    l3 = 1 - l1 - l2
    k = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
    if not k.any():
        return None
    y = l1[k] * T[k, 0, 1] + l2[k] * T[k, 1, 1] + l3[k] * T[k, 2, 1]
    return float(y.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--parts", required=True)
    ap.add_argument("--at", default=None)
    ap.add_argument("--eye", type=float, default=1.7)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--pitch", type=float, default=-12.0)
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--views", default=None)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--hour", type=float, default=15.0)
    ap.add_argument("--ev", type=float, default=0.0)
    ap.add_argument("--reach", type=float, default=120.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--keep", action="store_true", help="keep the bundle")
    a = ap.parse_args()
    views = [list(map(float, v.split(","))) for v in a.views.split(";")] if a.views else \
        [[*map(float, a.at.split(",")), a.eye, a.yaw, a.pitch]]
    w, h = map(int, a.size.split("x"))
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tex").mkdir(exist_ok=True)

    # --- the triangles near the eyes, of every part
    eyes = np.array([[v[0], v[1]] for v in views]) - ORIGIN[[0, 2]]
    Ps, Ns, UVs, Cs, Xs, Fs, Ms = [], [], [], [], [], [], []
    words_mat, texrefs, pics = [], [], {}
    nv = 0

    def pic(d, f):
        if not f or not isinstance(f, str):
            return NONE
        p = (d / f).resolve()
        if p not in pics:
            pics[p] = None
        return p

    mat_refs = []                  # per material: [family, flags, color, detail, height, emissive, list, ...] with paths still unresolved
    for d in [Path(s) for s in a.parts.split(",")]:
        meshes, j = read_part(d)
        mbase = len(mat_refs)
        lst = len(texrefs)
        texrefs += [pic(d, t["file"]) for t in j.get("textures", [])]
        for m in j["materials"]:
            fl = sum(FLAG[g] for g in m.get("flags", []))
            q = list(m.get("p", [])) + [0.0] * 12
            b, e = m.get("base", [1, 1, 1]), m.get("emit", [0, 0, 0])
            when = [-1, -1] if m.get("when") == "night" else (m["when"] if isinstance(m.get("when"), list) else [0, 0])
            metal = m.get("metal", 1 if m.get("detail") else 0)
            mat_refs.append(dict(fam={"ground": 1, "water": 2}.get(m.get("family"), 0), fl=fl, color=pic(d, m.get("color")), detail=pic(d, m.get("detail")),
                                 height=pic(d, m.get("height")), emissive=pic(d, m.get("emissive")), list=lst,
                                 f=[*b[:3], m.get("rough", 1), metal, m.get("bump", 1), *when, *e[:3], 0.0, *q[:12]]))
        for P, N, uv, col, x, F, mats in meshes:
            # by the distance from each eye to the triangle's box in plan (a road's triangles can be long)
            T2 = P[F][:, :, [0, 2]]
            lo, hi = T2.min(1), T2.max(1)
            near = np.zeros(len(F), bool)
            for e in eyes:
                d = np.maximum(np.maximum(lo - e, e - hi), 0.0)
                near |= np.hypot(d[:, 0], d[:, 1]) < a.reach
            if not near.any():
                continue
            F = F[near]
            used, inv = np.unique(F, return_inverse=True)
            Ps.append(P[used]); Ns.append(N[used]); UVs.append(uv[used]); Cs.append(col[used]); Xs.append(x[used])
            Fs.append(inv.reshape(-1, 3).astype(np.uint32) + nv); Ms.append(mats[near] + mbase)
            nv += len(used)
    P = np.concatenate(Ps); F = np.concatenate(Fs); M = np.concatenate(Ms)
    print(f"{len(F)} triangles, {len(P)} corners, {len(mat_refs)} materials", flush=True)

    # --- pictures: by size into the lists, each a layer
    lists = [[] for _ in range(7)]
    where = {}
    for p in sorted(pics, key=str):
        s = side(p)
        c = SIZES.index(s)
        where[p] = (c << 16) | len(lists[c])
        lists[c].append(mip_chain(p, s, CACHE / "tex"))

    def ref(p):
        return NONE if p == NONE else where[p]

    words = []
    # an instance that leaves everything where it is (hit.wgsl): world to mesh, mesh to world, info (w: tint, white)
    I = np.eye(3, 4, dtype=np.float32)
    inst = np.concatenate([I.reshape(-1), I.reshape(-1)]).view(np.uint32).tolist() + [0, 0, 0, NONE]
    words += inst                                     # 8 vec4u = 32 numbers? no: 6 vec4 + 1 info vec4 = 28; pad to 32
    words += [0] * (32 - len(words))
    at_mat = len(words) // 4
    for m in mat_refs:
        f = np.array(m["f"], np.float32).view(np.uint32).tolist()
        words += [m["fam"], m["fl"], ref(m["color"]), ref(m["detail"]), ref(m["height"]), ref(m["emissive"]), m["list"], 0] + f
    at_tex = len(words) // 4
    words += [ref(p) for p in texrefs] or [NONE]
    words += [0] * ((-len(words)) % 4)

    # --- the corners as the tracer reads them: position bits and normal; uv bits, colour, x
    pos = np.concatenate(Ps).astype(np.float32)
    V = np.zeros((len(pos), 8), np.uint32)
    V[:, 0:3] = pos.view(np.uint32)
    V[:, 3] = np.concatenate(Ns)
    V[:, 4:6] = np.concatenate(UVs).astype(np.float32).view(np.uint32)
    V[:, 6] = np.concatenate(Cs)
    V[:, 7] = np.concatenate(Xs)
    T = np.column_stack([F, M]).astype(np.uint32)

    # --- the plan grid
    TP = pos[F]
    lo = TP[:, :, [0, 2]].min(1) - 0.01
    hi = TP[:, :, [0, 2]].max(1) + 0.01
    x0, z0 = lo.min(0)
    nx = int(np.ceil((hi[:, 0].max() - x0) / CELL)) + 1
    nz = int(np.ceil((hi[:, 1].max() - z0) / CELL)) + 1
    i0 = np.floor((lo[:, 0] - x0) / CELL).astype(np.int64); i1 = np.floor((hi[:, 0] - x0) / CELL).astype(np.int64)
    j0 = np.floor((lo[:, 1] - z0) / CELL).astype(np.int64); j1 = np.floor((hi[:, 1] - z0) / CELL).astype(np.int64)
    cnt = (i1 - i0 + 1) * (j1 - j0 + 1)
    tri = np.repeat(np.arange(len(F)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    wdt = np.repeat(i1 - i0 + 1, cnt)
    ci = np.repeat(i0, cnt) + off % wdt
    cj = np.repeat(j0, cnt) + off // wdt
    cell = cj * nx + ci
    o = np.argsort(cell, kind="stable")
    starts = np.searchsorted(cell[o], np.arange(nx * nz + 1)).astype(np.uint32)
    grid = np.concatenate([starts, tri[o].astype(np.uint32)])
    print(f"grid {nx} x {nz} of {CELL} m, {len(tri)} entries", flush=True)

    # --- the eyes
    cams = []
    for v in views:
        ex, ez = v[0] - ORIGIN[0], v[1] - ORIGIN[2]
        g = ground_height(pos.astype(float), F, ex, ez)
        if g is None:
            sys.exit(f"no ground under {v[0]}, {v[1]}")
        yaw, pitch = np.radians(v[3]), np.radians(v[4])
        ahead = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
        up = np.cross(ahead, right)
        cams.append(dict(eye=[ex, g + v[2], ez], ahead=ahead.tolist(), right=right.tolist(), up=up.tolist()))
        print(f"eye at scene {ex:.1f}, {g + v[2]:.2f}, {ez:.1f} (ground {g:.2f})", flush=True)

    key = hashlib.sha1(json.dumps([a.parts, views, a.reach]).encode()).hexdigest()[:12]
    B = CACHE / f"b_{key}"
    B.mkdir(exist_ok=True)
    V.tofile(B / "verts.bin"); T.tofile(B / "tris.bin"); np.array(words, np.uint32).tofile(B / "words.bin"); grid.tofile(B / "grid.bin")
    meta = dict(lists=[dict(size=SIZES[min(c, 5)], files=[str(f) for f in L]) for c, L in enumerate(lists)], at_mat=at_mat, at_tex=at_tex,
                grid=[float(x0), float(z0), CELL, nx, nz], top=float(pos[:, 1].max()), cams=cams, w=w, h=h, spp=a.spp, hour=a.hour, ev=a.ev,
                fov=a.fov, ntris=int(len(F)))
    (B / "meta.json").write_text(json.dumps(meta))
    cmd = ["taskset", "-c", "0-11,24-35" if a.threads > 4 else "0-3", "nice", "-n", "19", "bwrap", "--bind", "/", "/", "--dev", "/dev", "--bind", "/dev/shm", "/dev/shm", "--proc", "/proc",
           "node", str(HERE / "ground_look.mjs"), str(B), str(Path(a.out).resolve())]
    r = subprocess.run(cmd)
    if not a.keep:
        for f in ("verts.bin", "tris.bin", "words.bin", "grid.bin", "meta.json"):
            (B / f).unlink(missing_ok=True)
        B.rmdir()
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

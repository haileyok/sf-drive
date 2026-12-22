"""Part `landmarks`, step 1 of 2 (CPU): everything into scene coordinates, materials as engine/CONTRACT.md wants them.

  python landmarks_prep.py [dump folder] [out folder]        then: node engine/export/landmarks.mjs [out folder]

- the landmarks: <dump>/<name>.json/.bin from landmarks_dump.py (the scripts' builders, nothing baked), placed by their Site
- the far land and the bay: round7/data/far_land.sfm (terrain with backdrop.jpg, sea), the bridge: round7/data/bridge.sfm
- materials: round7's landmark sheets (the one the script names, else the manifest's by the material's name); normal + orm of a sheet become one
  `detail` picture (r, g normal with y along +v, b roughness, a metal), the occlusion channel is left out. What the dump says for the engine
  (landmarks_engine.py: glass, rooms, lamps with lights) goes on top. Other glows give no light (emit 0); other panes with pictures of rooms
  are dark polished glass on a wall.
- lights: the dump's, into scene coordinates.
Writes <out>/prep.json and <out>/prep.bin (arrays one after another, each at a multiple of 16 bytes), <out>/tex/*.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

H = Path.home()
DUMP = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "scratch-ref/sf-drive/work/landmarks/eng/dump"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else H / "scratch-ref/sf-drive/work/landmarks/eng/prep"
R7 = H / "scratch-ref/sf-drive/round7"
LMA = R7 / "assets/landmarks"
LWT = H / "worktrees/sf-drive/landmarks/public/assets/landmarks/tex"     # sheets made since round7 (blender/landmarks writes them here)
ORIGIN = np.array([830.0, 0.0, 2135.0])
sys.path.insert(0, str(H / "worktrees/sf-drive/landmarks/pipeline"))
import sfm  # noqa: E402

SHEETS = json.loads((LMA / "manifest.json").read_text())["sheets"]
(OUT / "tex").mkdir(parents=True, exist_ok=True)
fh = open(OUT / "prep.bin", "wb")
at = 0


def put(a):
    global at
    a = np.ascontiguousarray(a)
    here = at
    fh.write(a.tobytes())
    pad = (16 - a.nbytes % 16) % 16
    fh.write(b"\0" * pad)
    at += a.nbytes + pad
    return here


def lin(h):
    h = h.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb8(c):
    c = np.clip(c, 0, 1)
    return np.rint(255 * np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)).astype(np.uint8)


def clamp_ref(c):
    return [float(min(.85, max(.02, v))) for v in c]


MATS, MIDX = [], {}


def detail(sheet):
    """normal + orm of a landmark sheet -> one detail picture; the green of the normal turned round, since v runs downwards here"""
    n, o = sheet["normal"], sheet["orm"]
    name = Path(n).stem.removesuffix("_n") + "_d.webp"
    f = OUT / "tex" / name
    if not f.exists() or f.stat().st_mtime < max((LMA / n).stat().st_mtime, (LMA / o).stat().st_mtime):
        N = np.asarray(Image.open(LMA / n).convert("RGB"))
        O = Image.open(LMA / o).convert("RGB")
        if O.size != (N.shape[1], N.shape[0]):
            O = O.resize((N.shape[1], N.shape[0]), Image.BILINEAR)
        O = np.asarray(O)
        D = np.dstack([N[..., 0], 255 - N[..., 1], O[..., 1], O[..., 2]])
        Image.fromarray(D, "RGBA").save(OUT / "tex" / name, lossless=True, quality=90)
    return "tex/" + name


def material(name, info=None):
    """one material of the part by its name in the landmark scripts (and the sheet it names: two scripts may use one name for two things)"""
    info = info or {}
    sheet = info.get("sheet")
    key = f"{name}:{sheet}" if sheet and sheet not in name else name
    if key in MIDX:
        return MIDX[key]
    s = SHEETS.get(name, {})
    ds = [d for d in (LMA / "tex", LWT) if (d / f"{sheet}_c.webp").exists()] if sheet else []
    if ds:
        d = max(ds, key=lambda d: (d / f"{sheet}_c.webp").stat().st_mtime)          # the newer of round7's and the one made since
        s = dict(color=str(d / f"{sheet}_c.webp"))
        if (d / f"{sheet}_n.webp").exists() and (d / f"{sheet}_m.webp").exists():
            s.update(normal=str(d / f"{sheet}_n.webp"), orm=str(d / f"{sheet}_m.webp"))
    m = dict(name=key, family="pbr", flags=[], base=[1, 1, 1], rough=1, metal=1, bump=1, emit=[0, 0, 0])
    col = s.get("color", None)
    if isinstance(col, str) and not col.startswith("#"):
        m["color"] = "src:" + str(LMA / col)
        if "normal" in s and "orm" in s:
            m["detail"] = detail(s)
        else:
            m["rough"], m["metal"] = s.get("roughness", info.get("rough", .5)), s.get("metallic", info.get("metal", 0.0))
    else:
        c = lin(col) if isinstance(col, str) else np.array(info.get("color", (1, 1, 1)))
        m["base"] = clamp_ref(c)
        m["rough"], m["metal"] = float(s.get("roughness", info.get("rough", .5))), float(s.get("metallic", info.get("metal", 0.0)))
    if "rooms" in s or name.endswith("rooms_windows"):       # no rooms yet: polished dark glass on a wall
        m.update(base=clamp_ref(lin(col) if isinstance(col, str) and col.startswith("#") else [.02, .02, .022]), rough=.08, metal=0)
        m.pop("color", None), m.pop("detail", None)
    if info.get("double"):
        m["flags"] = ["thin"]
        m["p"] = [.25] + [0] * 11
    m["rough"] = 1.0 if "detail" in m else float(min(1, max(.02, m["rough"])))      # perceptual, as in the scripts (Blender, Babylon)
    e = info.get("engine")
    if e:
        m.update({k: v for k, v in e.items() if k in ("flags", "rough", "metal", "emit", "family", "p")})
        if "base" in e:
            m["base"] = [float(v) for v in e["base"]] if "glass" in e.get("flags", ()) else clamp_ref(e["base"])
    MATS.append(m)
    MIDX[key] = len(MATS) - 1
    return MIDX[key]


MESHES = []


def mesh(name, pos, nrm, idx, uv=None, col=None, mats=None, mat=None, x=None):
    m = dict(name=name, verts=len(pos), tris=len(idx), pos=put(pos.astype(np.float32)), nrm=put(nrm.astype(np.float32)), idx=put(idx.astype(np.uint32)))
    if x is not None and x.any():
        m["x"] = put(x.astype(np.uint32))
    if uv is not None:
        m["uv"] = put(uv.astype(np.float32))
    if col is not None:
        m["col"] = put(col.astype(np.uint8))
    if mats is not None:
        m["mats"] = put(mats.astype(np.uint16))
    else:
        m["mat"] = mat
    MESHES.append(m)


# ------------------------------------------------------------------ the landmarks
total, LIGHTS = 0, []
for f in sorted(DUMP.glob("*.json")):
    j = json.loads(f.read_text())
    if j.get("mid"):
        continue
    n, t = j["corners"], j["tris"]
    b = open(f.with_suffix(".bin"), "rb").read()
    o = 0

    def take(dt, count):
        global o
        a = np.frombuffer(b, dt, count, o)
        o += a.nbytes + (16 - a.nbytes % 16) % 16
        return a
    P = take(np.float32, n * 3).reshape(-1, 3)
    UV = take(np.float32, n * 2).reshape(-1, 2)
    C = take(np.float32, n * 3).reshape(-1, 3)
    M = take(np.uint16, t)
    X = take(np.uint32, t) if j.get("words") else np.zeros(t, np.uint32)
    sx, sz, h, by = j["site"]
    c, s = np.cos(h), np.sin(h)
    Lm = np.array([[-c, -s, 0], [0, 0, 1], [s, -c, 0]])          # model X, Y, Z -> world x, y, z
    W = P @ Lm.T + [sx, by, sz] - ORIGIN
    for L in j.get("lights", ()):
        L = dict(L, pos=[round(float(v), 4) for v in np.asarray(L["pos"]) @ Lm.T + [sx, by, sz] - ORIGIN])
        for k in ("dir", "right"):
            if k in L:
                L[k] = [round(float(v), 5) for v in np.asarray(L[k]) @ Lm.T]
        LIGHTS.append(L)
    tri = P.reshape(-1, 3, 3)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(fn, axis=1)
    ok = ln > 1e-12
    fn = (fn[ok] / ln[ok, None]) @ Lm.T
    keep = np.repeat(ok, 3)
    W, UV, C, M, X = W[keep], UV[keep], C[keep], M[ok], X[ok]
    N = np.repeat(fn, 3, axis=0)
    UV = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]])
    col = np.column_stack([srgb8(C), np.full(len(C), 255, np.uint8)])
    gm = np.array([material(mi["name"], mi) for mi in j["mats"]], np.uint16)[M]
    Xc = np.repeat(X, 3)
    key = np.ascontiguousarray(np.concatenate([a.astype(np.float32).view(np.uint8).reshape(len(W), -1) for a in (W, N, UV)] + [col, Xc.view(np.uint8).reshape(-1, 4)], axis=1))
    _, first, inv = np.unique(key.view(np.dtype((np.void, key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    mesh(j["name"], W[first], N[first], inv.astype(np.uint32).reshape(-1, 3), UV[first], col[first], gm, x=Xc[first])      # corners that agree in everything are one vertex
    total += len(M)
    print(f"{j['name']}: {len(M)} triangles", flush=True)

# ------------------------------------------------------------------ far land, bay, bridge
def joined(path, want):
    d = [m for m in sfm.read(path) if m["name"].split()[0] in want]
    out = {}
    for m in d:
        k = m["name"].split()[0]
        out.setdefault(k, []).append(m)
    res = {}
    for k, ms in out.items():
        P, N, U, C, I, base = [], [], [], [], [], 0
        for m in ms:
            p = np.asarray(m["position"], float)
            P.append(p)
            if "normal" in m:
                nn = np.asarray(m["normal"], float)[:, :3]
                nn = nn / 127.0 if np.abs(nn).max() > 1.5 else nn
            else:                                           # no normals in the file: from the faces, weighted by their area
                ii = np.asarray(m["index"]).reshape(-1, 3)
                fn = np.cross(p[ii[:, 1]] - p[ii[:, 0]], p[ii[:, 2]] - p[ii[:, 0]])
                nn = np.zeros_like(p)
                for q in range(3):
                    np.add.at(nn, ii[:, q], fn)
            N.append(nn / np.maximum(np.linalg.norm(nn, axis=1), 1e-9)[:, None])
            if "uv" in m:
                U.append(np.asarray(m["uv"], float))
            if "color" in m:
                C.append(np.asarray(m["color"]))
            I.append(np.asarray(m["index"]).reshape(-1, 3) + base)
            base += len(p)
        res[k] = (np.concatenate(P) - ORIGIN, np.concatenate(N), np.concatenate(U) if U else None, np.concatenate(C) if C else None, np.concatenate(I))
    return res


land = joined(R7 / "data/far_land.sfm", ("terrain", "sea"))
bk = MATS.append(dict(name="far land", family="pbr", flags=[], color="src:" + str(R7 / "data/backdrop.jpg"), base=[1, 1, 1], rough=.95, metal=0, bump=1, emit=[0, 0, 0])) or len(MATS) - 1
sea = MATS.append(dict(name="bay", family="pbr", flags=[], base=[.03, .04, .045], rough=.12, metal=0, bump=1, emit=[0, 0, 0])) or len(MATS) - 1
P, N, U, C, I = land["terrain"]
mesh("far land", P, N, I, np.column_stack([U[:, 0], 1.0 - U[:, 1]]) if U is not None else None, None, None, bk)      # the picture has north in its first row, the file north at v = 1
P, N, U, C, I = land["sea"]
mesh("bay", P, N, I, None, None, None, sea)
br = joined(R7 / "data/bridge.sfm", ("steel", "fine", "concrete", "rope", "lamp"))
look = dict(steel=([.30, .31, .32], .45, .9), fine=([.30, .31, .32], .45, .9), concrete=([.35, .34, .32], .85, 0), rope=([.25, .25, .26], .5, .8), lamp=([.6, .6, .6], .3, 0))
for k, (P, N, U, C, I) in br.items():
    base, rough, metal = look[k]
    mi = MATS.append(dict(name=f"bridge {k}", family="pbr", flags=[], base=base, rough=rough, metal=metal, bump=1, emit=[0, 0, 0])) or len(MATS) - 1
    col = None
    if C is not None:
        col = np.asarray(C)
        col = col if col.dtype == np.uint8 else np.rint(np.clip(col, 0, 1) * 255).astype(np.uint8)
        if col.shape[1] == 3:
            col = np.column_stack([col, np.full(len(col), 255, np.uint8)])
    mesh(f"bridge {k}", P, N, I, None, col, None, mi)
fh.close()
json.dump(dict(meshes=MESHES, materials=MATS, lights=LIGHTS), open(OUT / "prep.json", "w"))
print(f"landmarks {total} triangles; {len(MESHES)} meshes, {len(MATS)} materials, {len(LIGHTS)} lights, {at / 1e6:.0f} MB")

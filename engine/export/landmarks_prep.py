"""Part `landmarks`, step 1 of 2 (CPU): everything into scene coordinates, materials as engine/CONTRACT.md wants them.

  python landmarks_prep.py [dump folder] [out folder]        then: node engine/export/landmarks.mjs [out folder]

- the landmarks: <dump>/<name>.json/.bin from landmarks_dump.py (the scripts' builders, nothing baked), placed by their Site
- the far land and the bay: round7/data/far_land.sfm (terrain with backdrop.jpg, sea), the bridge: round7/data/bridge.sfm
- materials: round7's landmark sheets (the one the script names, else the manifest's by the material's name); normal + orm of a sheet become one
  `detail` picture (r, g normal with y along +v, b roughness, a metal), the occlusion channel is left out. What the dump says for the engine
  (landmarks_engine.py: glass, rooms, lamps with lights) goes on top. Other glows shine at night with lamps that stand for them
  (landmarks_glow.py), with floodlights where the building has them; other panes with pictures of rooms are dark polished glass on a wall.
- normals: smooth across edges under 32 degrees, sharp elsewhere, as the game's builder makes them (lkit finish: corners closer than 0.2 mm are
  one, Blender's sharp-by-angle); faces with a normal of their own (carved relief) keep it. The bridge the same way.
- the bridge's ropes and lamps are drawn by the game as ribbons and discs that face the eye; here they become tubes and small glowing balls.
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

sys.path.insert(0, str(Path(__file__).parent))
import landmarks_glow  # noqa: E402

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
        Image.fromarray(D, "RGBA").save(OUT / "tex" / name, lossless=True, quality=90, exact=True)          # exact: keep x, y and roughness where metal (alpha) is 0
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
        if "files" in e:                                     # a sheet of the engine's own (colour, normal, orm), e.g. lm_mosaic.py's
            m["color"], m["detail"], m["rough"] = "src:" + e["files"]["color"], detail(e["files"]), 1.0
    elif name.endswith("glass"):                          # the scripts' clear panes (canopies, rails, skylights): real glass, one sheet
        m.update(flags=["glass"], base=[.86, .88, .87], rough=.03, metal=0)
        m.pop("color", None), m.pop("detail", None)
    MATS.append(m)
    MIDX[key] = len(MATS) - 1
    return MIDX[key]


MESHES = []


def smooth(P, fn, fixed=None, sharp=32.0, merge=2e-4):
    """normals of the corners of a triangle soup P (3T x 3) with face normals fn (T x 3, unit): the faces round a corner that meet it over
    edges bent less than `sharp` degrees (and shared by just two faces) give it their normal, weighted by their angle there; fixed (T) = keep fn"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    T = len(fn)
    _, v = np.unique(np.round(P / merge).astype(np.int64), axis=0, return_inverse=True)
    v = v.reshape(T, 3)
    a, b = v, np.roll(v, -1, axis=1)                           # edge k of a face: corner k -> corner k + 1
    lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
    key = lo.astype(np.int64) * (int(v.max()) + 1) + hi
    o = np.argsort(key, kind="stable")
    ks = key[o]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnt = np.diff(np.r_[start, len(ks)])
    two = start[cnt == 2]
    e1, e2 = o[two], o[two + 1]                                # edge ids (face * 3 + k)
    f1, f2 = e1 // 3, e2 // 3
    ok = (fn[f1] * fn[f2]).sum(1) > np.cos(np.radians(sharp))
    if fixed is not None:
        ok &= ~fixed[f1] & ~fixed[f2]
    e1, e2, f1, f2 = e1[ok], e2[ok], f1[ok], f2[ok]
    # the two ends of a shared edge: corners of face 1 and face 2 at the same vertex
    c1a, c1b = e1, f1 * 3 + (e1 % 3 + 1) % 3
    va = v.ravel()[c1a]
    k2 = e2 % 3
    c2a, c2b = f2 * 3 + k2, f2 * 3 + (k2 + 1) % 3
    same = v.ravel()[c2a] == va                                # face 2 runs the edge the same way (flipped neighbour)
    i = np.r_[c1a, c1b]
    j = np.r_[np.where(same, c2a, c2b), np.where(same, c2b, c2a)]
    n = 3 * T
    _, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n)), directed=False)
    tri = P.reshape(T, 3, 3).astype(np.float64)
    ang = np.empty((T, 3))
    for k in range(3):
        p, q = tri[:, (k + 1) % 3] - tri[:, k], tri[:, (k + 2) % 3] - tri[:, k]
        ang[:, k] = np.arctan2(np.linalg.norm(np.cross(p, q), axis=1), (p * q).sum(1))
    w = (ang.ravel()[:, None] * np.repeat(fn, 3, axis=0))
    acc = np.stack([np.bincount(lab, w[:, d], lab.max() + 1) for d in range(3)], 1)
    N = acc[lab]
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    bad = (N * np.repeat(fn, 3, axis=0)).sum(1) < .2                # a corner whose fan cancels out: its face's own
    N[bad] = np.repeat(fn, 3, axis=0)[bad]
    if fixed is not None:
        fx = np.repeat(fixed, 3)
        N[fx] = np.repeat(fn, 3, axis=0)[fx]
    return N


def mesh(name, pos, nrm, idx, uv=None, col=None, mats=None, mat=None, x=None, at=None):
    m = dict(name=name, verts=len(pos), tris=len(idx), pos=put(pos.astype(np.float32)), nrm=put(nrm.astype(np.float32)), idx=put(idx.astype(np.uint32)))
    if at is not None:
        m["at"] = [round(float(at[0]), 3), round(float(at[1]), 3)]           # the landmark's origin in the scene's x, z: which tile it belongs to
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
FRESH = set(range(10 ** 5))          # materials landmarks_glow.py may still give their light at night (each once, the first time it meets one)
import landmarks_core                # a fresh dump gets the dirt at the foot of its walls and, if made by hand (CORES), its closed body first
for f in sorted(DUMP.glob("*.json")):
    j = json.loads(f.read_text())
    if not j.get("mid") and "core" not in j:
        landmarks_core.run(DUMP, f.stem)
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
    F = take(np.float32, t * 3).reshape(-1, 3) if j.get("fixed") else np.zeros((t, 3), np.float32)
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
    fn = fn[ok] / ln[ok, None]
    keep = np.repeat(ok, 3)
    W, UV, C, M, X, F, P = W[keep], UV[keep], C[keep], M[ok], X[ok], F[ok], P[keep]
    fixed = np.abs(F).sum(1) > 0
    fn[fixed] = F[fixed] / np.linalg.norm(F[fixed], axis=1)[:, None]
    N = smooth(P, fn, fixed) @ Lm.T                                 # in the model's frame, where float32 is fine to 0.2 mm
    UV = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]])
    col = np.column_stack([srgb8(C), np.full(len(C), 255, np.uint8)])
    mi_of = [material(mi["name"], mi) for mi in j["mats"]]
    gm = np.array(mi_of, np.uint16)[M]
    for L in landmarks_glow.glow(j["name"], W, gm, MATS, {k: mi for k, mi in zip(mi_of, j["mats"])}, FRESH, UV):      # light at night (landmarks_glow.py)
        L["inside"] = L.get("why", "").startswith("store_ceiling_glow")       # behind the glass of a shop window (the engine asks the lamps on this side of the glass first)
        LIGHTS.append(L)
    Xc = np.repeat(X, 3)
    key = np.ascontiguousarray(np.concatenate([a.astype(np.float32).view(np.uint8).reshape(len(W), -1) for a in (W, N, UV)] + [col, Xc.view(np.uint8).reshape(-1, 4)], axis=1))
    _, first, inv = np.unique(key.view(np.dtype((np.void, key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    mesh(j["name"], W[first], N[first], inv.astype(np.uint32).reshape(-1, 3), UV[first], col[first], gm, x=Xc[first], at=(sx - ORIGIN[0], sz - ORIGIN[2]))      # corners that agree in everything are one vertex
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
def weld(name, P, N, I, col, mat):
    """a mesh from corners: those that agree in place, normal and tint are one vertex"""
    Pc, Nc = P[I.ravel()], N
    cc = col[I.ravel()] if col is not None else np.zeros((len(Pc), 4), np.uint8)
    key = np.ascontiguousarray(np.concatenate([Pc.astype(np.float32).view(np.uint8).reshape(len(Pc), -1), Nc.astype(np.float32).view(np.uint8).reshape(len(Pc), -1), cc], axis=1))
    _, first, inv = np.unique(key.view(np.dtype((np.void, key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    mesh(name, Pc[first], Nc[first], inv.astype(np.uint32).reshape(-1, 3), None, cc[first] if col is not None else None, None, mat)
    return len(I)


def bridge_mat(name, base, rough, metal=0.0, **more):
    MATS.append(dict(dict(name=name, family="pbr", flags=[], base=base, rough=rough, metal=metal, bump=1, emit=[0, 0, 0]), **more))
    return len(MATS) - 1


# painted steel (the bridge is grey paint, not bare metal) and concrete; the ropes are painted too
br = joined(R7 / "data/bridge.sfm", ("steel", "fine", "concrete"))
look = dict(steel=([.30, .31, .32], .5), fine=([.30, .31, .32], .5), concrete=([.35, .34, .32], .85))
for k, (P, N0, U, C, I) in br.items():
    tri = P[I]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(fn, axis=1)
    ok = ln > 1e-10
    fn, I = fn[ok] / ln[ok, None], I[ok]
    fn *= np.sign((fn * N0[I].sum(1)).sum(1) + 1e-12)[:, None]          # the file's normals say which side is out (its winding runs the other way)
    N = smooth(P[I.ravel()] + ORIGIN, fn, merge=1e-3)
    col = None
    if C is not None:
        col = np.asarray(C)
        col = col if col.dtype == np.uint8 else np.rint(np.clip(col, 0, 1) * 255).astype(np.uint8)
        if col.shape[1] == 3:
            col = np.column_stack([col, np.full(len(col), 255, np.uint8)])
    weld(f"bridge {k}", P, N, I, col, bridge_mat(f"bridge {k}", *look[k]))

raw = sfm.read(R7 / "data/bridge.sfm")


def ring_frame(d):
    """two unit vectors across each direction d (n x 3)"""
    up = np.where(np.abs(d[:, 1:2]) > .9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = np.cross(d, up)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    return e1, np.cross(d, e1)


def ropes():
    """the cables and hangers: the game's ribbons are two corners at each point of the rope's line (uv.y = radius, dir along it); here round tubes"""
    P, N, I = [], [], []
    base = 0
    for m in (m for m in raw if m["name"].split()[0] == "rope"):
        p, d, r = m["position"].astype(np.float64), m["dir"].astype(np.float64), m["uv"][:, 1].astype(np.float64)
        c, d, r = p[0::2], d[0::2], r[0::2]                                   # one point per pair of corners
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        pr = m["index"].astype(np.int64) // 2
        links = np.unique(np.sort(np.concatenate([pr[:, [0, 1]], pr[:, [1, 2]], pr[:, [0, 2]]]), axis=1), axis=0)
        links = links[links[:, 0] != links[:, 1]]
        e1, e2 = ring_frame(d)
        for seg, sel in ((12, r > .2), (6, (r > .04) & (r <= .2)), (4, r <= .04)):
            idx = np.flatnonzero(sel)
            if not len(idx):
                continue
            t = 2 * np.pi * np.arange(seg) / seg
            rad = np.cos(t)[None, :, None] * e1[idx, None] + np.sin(t)[None, :, None] * e2[idx, None]          # n x seg x 3
            P.append((c[idx, None] + r[idx, None, None] * rad).reshape(-1, 3))
            N.append(rad.reshape(-1, 3))
            where = np.full(len(c), -1)
            where[idx] = np.arange(len(idx))
            L = links[(where[links[:, 0]] >= 0) & (where[links[:, 1]] >= 0)]
            a, b = base + where[L[:, 0]] * seg, base + where[L[:, 1]] * seg
            for q in range(seg):
                q1 = (q + 1) % seg
                I.append(np.stack([a + q, b + q, b + q1], 1))
                I.append(np.stack([a + q, b + q1, a + q1], 1))
            base += len(idx) * seg
    P, N, I = np.concatenate(P) - ORIGIN, np.concatenate(N), np.concatenate(I)
    mesh("bridge ropes", P, N, I.astype(np.uint32), None, None, None, bridge_mat("bridge ropes", [.30, .31, .32], .45))
    return len(I)


def ico():
    """a ball of 20 faces round 0 with radius 1, faces turned outwards"""
    g = (1 + 5 ** .5) / 2
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1)[:, None]
    cen = v[f].mean(1)
    f = np.where(((np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * cen).sum(1) < 0)[:, None], f[:, ::-1], f)
    return v, f


def lamps():
    """the lamps at night (bridge.ts: kind 0 the roadway's, 1 the towers', 2 red for aircraft; x = radius): small balls that glow. They light
    the deck by themselves (no `lit`), which is slow to settle but right"""
    v, f = ico()
    kinds = {0: ("bridge lamp", [1.0, .78, .50], 20000), 1: ("bridge lamp white", [1.0, .86, .66], 20000), 2: ("bridge lamp red", [1.0, .06, .03], 3000)}
    out = 0
    ms = [m for m in raw if m["name"].split()[0] == "lamp"]
    c = np.concatenate([m["position"][0::4] for m in ms]).astype(np.float64)
    L = np.concatenate([m["lamp"][0::4] for m in ms]).astype(np.float64)
    for kd, (name, rgb, cd) in kinds.items():
        sel = np.abs(L[:, 1] - kd) < .5
        if not sel.any():
            continue
        rgb = np.array(rgb)
        mi = bridge_mat(name, [.45, .45, .44], .4, flags=["nocast"], when="night")       # frosted globes: by day grey, not white specks
        MATS[mi]["emit"] = (cd / (.2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]) * rgb).round(1).tolist()
        r = L[sel, 0]
        P = (c[sel, None] + r[:, None, None] * v[None]).reshape(-1, 3) - ORIGIN
        N = np.tile(v, (int(sel.sum()), 1))
        I = (f[None] + 12 * np.arange(sel.sum())[:, None, None]).reshape(-1, 3)
        mesh(name, P, N, I.astype(np.uint32), None, None, None, mi)
        out += len(I)
        print(f"  {name}: {int(sel.sum())} lamps")
    return out


def bay_lights():
    """The Bay Lights on the west span (since 2013, again on both sides since 2025): white LEDs up every hanger, patterns running along the bridge.
    Each hanger becomes a slim four-sided column that glows at night with a picture whose u runs along the span and v up the hanger, moving
    (family drift, wgsl/surfaces/drift.wgsl); by day it is the grey of the ropes"""
    m = next(m for m in raw if m["name"].split()[0] == "rope")
    p, d, r = m["position"][0::2].astype(np.float64), m["dir"][0::2].astype(np.float64), m["uv"][0::2, 1].astype(np.float64)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    sel = (np.abs(r - .05) < .005) & (np.abs(d[:, 1]) > .9)            # the west span's hangers (the east span's are 6 cm)
    q = p[sel]
    if not len(q):
        return 0
    key = np.round(q[:, [0, 2]] / .6).astype(np.int64)
    _, g = np.unique(key, axis=0, return_inverse=True)
    g = g.ravel()
    n = g.max() + 1
    lo = np.full(n, np.inf); np.minimum.at(lo, g, q[:, 1])
    hi = np.full(n, -np.inf); np.maximum.at(hi, g, q[:, 1])
    cx = np.bincount(g, q[:, 0]) / np.bincount(g)
    cz = np.bincount(g, q[:, 2]) / np.bincount(g)
    ok = hi - lo > 1.0
    lo, hi, cx, cz = lo[ok], hi[ok], cx[ok], cz[ok]
    A = np.column_stack([cx, cz])
    ax = np.linalg.svd(A - A.mean(0), full_matrices=False)[2][0]
    t = (A - A.mean(0)) @ ax
    # the picture: soft waves and a sparkle, 1024 along the bridge (300 m), 64 up a hanger
    W, Hh = 1024, 64
    rg = np.random.default_rng(2013)
    u = np.arange(W)[None, :] / W
    v = np.arange(Hh)[:, None] / Hh
    e = np.zeros((Hh, W))
    for k in range(7):
        f, ph, sl = rg.integers(2, 12), rg.uniform(0, 2 * np.pi), rg.uniform(-1.5, 1.5)
        e += rg.uniform(.3, .8) * np.clip(np.sin(2 * np.pi * (f * u + sl * v) + ph), 0, 1) ** 3
    e += .6 * (rg.random((Hh, W)) < .015)
    from scipy import ndimage as nd
    e = nd.gaussian_filter(e, (1.2, 1.0), mode="wrap")
    e = np.clip(e / np.quantile(e, .995), 0, 1)
    name = "bay_lights_e.webp"
    img = (np.repeat(e[..., None], 3, 2) * 255 + .5).astype(np.uint8)
    Image.fromarray(img, "RGB").save(OUT / "tex" / name, lossless=True)
    # the columns: four faces 12 cm wide round each hanger, u = metres along the span / 300, v = up the hanger
    w = .06
    e1 = np.array([ax[0], 0.0, ax[1]]) * w
    e2 = np.array([-ax[1], 0.0, ax[0]]) * w
    P, N, UV, I = [], [], [], []
    for k, (a, b) in enumerate(((e2, e1), (e1, -e2), (-e2, -e1), (-e1, e2))):       # face normal a, across b
        nn = a / np.linalg.norm(a)
        for c0, c1, y0, y1, tt in zip(cx, cz, lo, hi, t):
            base = len(P) * 4
            c = np.array([c0, 0.0, c1]) + a
            Q = np.array([c - b + [0, y0, 0], c + b + [0, y0, 0], c + b + [0, y1, 0], c - b + [0, y1, 0]])
            if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ nn < 0:
                Q = Q[[1, 0, 3, 2]]
            P.append(Q)
            N.append(np.tile(nn, (4, 1)))
            UV.append(np.array([[tt / 300.0, 1.0], [tt / 300.0, 1.0], [tt / 300.0, 0.0], [tt / 300.0, 0.0]]))
            I.append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
    P, N, UV, I = np.concatenate(P) - ORIGIN, np.concatenate(N), np.concatenate(UV), np.concatenate(I)
    rgb = np.asarray(landmarks_glow.kelvin_rgb(5600))
    k = 650.0 / (rgb @ [.2126, .7152, .0722])                          # 650 cd/m2 where the picture is white: a 12 cm strip of LEDs every 30 cm
    mi = bridge_mat("bay lights", [.30, .31, .32], .45, flags=["nocast"], when="night", family="drift", emissive="tex/" + name,
                    emit=(k * rgb).round(1).tolist(), p=[0.0, 0.0, 0.03, 0.0, 0.41] + [0.0] * 7)     # patterns run along the bridge at about 9 m/s
    mesh("bay lights", P, N, I.astype(np.uint32), UV.astype(np.float32), None, None, mi)
    print(f"  bay lights: {len(cx)} hangers over {t.max() - t.min():.0f} m")
    return len(I)


print(f"bridge ropes {ropes()} triangles, lamps {lamps()} triangles, the Bay Lights {bay_lights()} triangles")


# ------------------------------------------------------------------ the lights across the bay (far_lights.py)
FAR = H / "scratch-ref/sf-drive/work/landmarks/eng/far_lights.npz"


def far_lights():
    """small squares that glow at night, each turned to the block's upper views; one luminance per kind and band of distance, each square as
    large as its lamp's intensity asks (about a pixel for a typical lamp of its kind at the band's middle), so that what reaches the eye is right. The
    towers of downtown Oakland are plain blocks; their lit windows lie flat on the faces that look west."""
    if not FAR.exists():
        return 0
    import mapbox_earcut as earcut
    d = np.load(FAR)
    eye = np.array([830.0, 40.0, 2135.0])
    up = np.array([0.0, 1.0, 0.0])
    looks = {"led": [1.0, .88, .76], "warm": [1.0, .78, .55], "sodium": [1.0, .62, .28], "home": [1.0, .72, .45], "mast": [1.0, .9, .8],
             "red": [1.0, .06, .03]}
    typical = {"led": 600, "warm": 600, "sodium": 600, "home": 100, "mast": 2500, "red": 500}         # cd towards the block
    for k in d.files:                                         # street lamps by colour temperature (k3000 .. k5000)
        if k[:1] == "k" and k[1:].isdigit():
            looks[k], typical[k] = [round(float(v), 3) for v in landmarks_glow.kelvin_rgb(int(k[1:]))], 600
    bands = ((0, 5000, 3500.0), (5000, 9500, 7500.0), (9500, 1e9, 12500.0))
    quad = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) / 2
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    n = 0

    def squares(name, c, nrm, right, upv, w, h, L, rgb):
        nonlocal n
        V = c[:, None] + right[:, None] * (quad[None, :, :1] * w[:, None, None]) + upv[:, None] * (quad[None, :, 1:] * h[:, None, None])
        I = (tri[None] + 4 * np.arange(len(c))[:, None, None]).reshape(-1, 3)
        mi = bridge_mat(name, [.08, .08, .08] if "windows" not in name else [.10, .12, .14], 1.0, flags=["nocast"], when="night")     # by day as dark as the land round them; they only shine at night
        rgb = np.array(rgb)
        MATS[mi]["emit"] = (L / (.2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]) * rgb).round(2).tolist()
        mesh(name, V.reshape(-1, 3) - ORIGIN, np.repeat(nrm, 4, 0), I.astype(np.uint32), None, None, None, mi)
        n += len(I)

    for k, rgb in looks.items():
        if k not in d.files:
            continue
        p = d[k]
        if not len(p):
            continue
        dist = np.linalg.norm(p[:, :3] - eye, axis=1)
        for b, (d0, d1, dm) in enumerate(bands):
            sel = (dist >= d0) & (dist < d1)
            if not sel.any():
                continue
            L = typical[k] / (.0006 * dm) ** 2                # a typical lamp of the kind is about a pixel wide at the band's middle
            c, cd = p[sel, :3], p[sel, 3]
            nrm = eye - c
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            right = np.cross(up, nrm)
            right /= np.linalg.norm(right, axis=1, keepdims=True)
            upv = np.cross(nrm, right)
            s = np.sqrt(cd / L)
            squares(f"far {k} {b}", c, nrm, right, upv, s, s, L, rgb)
    if len(d["window"]):
        c = d["window"][:, :3]
        nrm = np.column_stack([d["window_n"][:, 0], np.zeros(len(c)), d["window_n"][:, 1]])
        right = np.cross(up, nrm)
        squares("far windows", c, nrm, right, np.tile(up, (len(c), 1)), np.full(len(c), 1.6), np.full(len(c), 1.4), 120.0, [1.0, .9, .76])
    # the towers: walls and a flat roof
    P, N, I = [], [], []
    rings = np.split(d["tower_ring"], np.cumsum(d["tower_len"])[:-1])
    for ring, (z0, z1) in zip(rings, d["tower_h"]):
        for a, c in zip(ring, np.roll(ring, -1, 0)):
            e = c - a
            L = np.linalg.norm(e)
            if L < .01:
                continue
            nn = np.array([e[1], 0.0, -e[0]]) / L
            base = sum(len(q) for q in P)
            P.append(np.array([[a[0], z0, a[1]], [c[0], z0, c[1]], [c[0], z1, c[1]], [a[0], z1, a[1]]]))
            N.append(np.tile(nn, (4, 1)))
            I.append(np.array([[0, 2, 1], [0, 3, 2]]) + base)
        t = np.asarray(earcut.triangulate_float64(ring.astype(np.float64), np.array([len(ring)], np.uint32))).reshape(-1, 3)
        base = sum(len(q) for q in P)
        P.append(np.column_stack([ring[:, 0], np.full(len(ring), z1), ring[:, 1]]))
        N.append(np.tile(up, (len(ring), 1)))
        r3 = np.column_stack([ring[:, 0], np.zeros(len(ring)), ring[:, 1]])
        ny = np.cross(r3[t[:, 1]] - r3[t[:, 0]], r3[t[:, 2]] - r3[t[:, 0]])[:, 1]
        I.append(np.where((ny < 0)[:, None], t[:, ::-1], t) + base)          # each triangle of the roof turned up
    if P:
        mi = bridge_mat("far towers", [.40, .40, .39], .55)
        I = np.concatenate(I)
        mesh("far towers", np.concatenate(P) - ORIGIN, np.concatenate(N), I.astype(np.uint32), None, None, None, mi)
        n += len(I)
    if "crane" in d.files and len(d["crane"]):
        n += far_cranes(d["crane"])
    return n


def far_cranes(C):
    """the port's container cranes as the eye sees them from the city, 10 to 15 km off: the portal on four legs, the boom out over the water
    and its back reach over the yard, the A-frame and its stays, the machinery house; rows x, y, z, boom direction (x, z)"""
    P, N, I = [], [], []

    def quad(q, nn, u, v):
        """a face at q with normal nn and half sides u, v, its corners turned counter-clockwise about nn (as the towers')"""
        base = sum(len(t) for t in P)
        Q = np.array([q - u - v, q + u - v, q + u + v, q - u + v])
        P.append(Q)
        N.append(np.tile(nn, (4, 1)))
        I.append((np.array([[0, 1, 2], [0, 2, 3]]) if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ nn > 0 else np.array([[0, 2, 1], [0, 3, 2]])) + base)

    def box(o, f, s, c, size):
        """box centred at local (along the boom, up, across) c of the crane at o facing f (x, z), sizes along those"""
        a = np.array([f[0], 0.0, f[1]])
        b = np.array([0.0, 1.0, 0.0])
        x = np.cross(b, a)
        ax = (a, b, x)
        ctr = o + c[0] * a + c[1] * b + c[2] * x
        for k in range(3):
            for sg in (-1, 1):
                nn = ax[k] * sg
                u, v = ax[(k + 1) % 3], ax[(k + 2) % 3]
                hu, hv, hn = size[(k + 1) % 3] / 2, size[(k + 2) % 3] / 2, size[k] / 2
                quad(ctr + nn * hn, nn, u * hu, v * hv)

    def strut(o, f, p0, p1, w):
        """a member from local p0 to p1 (along, up) at across 0 .. drawn as a box turned in the boom's plane"""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
        m = (p0 + p1) / 2
        a = np.array([f[0], 0.0, f[1]]) * np.cos(ang) + np.array([0.0, 1.0, 0.0]) * np.sin(ang)
        x = np.cross(np.array([0.0, 1.0, 0.0]), np.array([f[0], 0.0, f[1]]))
        b = np.cross(x, a)
        ctr = o + m[0] * np.array([f[0], 0.0, f[1]]) + m[1] * np.array([0.0, 1.0, 0.0]) + p0[2] * x
        for k, (nn, u, v, hn, hu, hv) in enumerate(((a, b, x, L / 2, w / 2, w / 2), (b, x, a, w / 2, w / 2, L / 2), (x, a, b, w / 2, L / 2, w / 2))):
            for sg in (-1, 1):
                quad(ctr + nn * sg * hn, nn * sg, u * hu, v * hv)

    for r in C:
        o, f = r[:3].copy(), r[3:5] / max(np.linalg.norm(r[3:5]), 1e-9)
        for al in (-15.0, 15.0):                                  # legs: 30.5 m gauge across the wharf, 18 m apart along it
            for ac in (-9.0, 9.0):
                box(o, f, None, (al, 22.5, ac), (1.8, 45.0, 1.8))
            box(o, f, None, (al, 46.0, 0), (2.2, 2.4, 20.0))      # sill beams over each rail
        for ac in (-9.0, 9.0):
            box(o, f, None, (0, 46.0, ac), (32.0, 2.0, 1.6))      # portal beams
            box(o, f, None, (0, 3.0, ac), (32.0, 1.2, 1.0))       # low ties
        for ac in (-4.5, 4.5):
            box(o, f, None, (17.5, 50.0, ac), (95.0, 3.0, 1.4))   # boom girders: back reach 30 m, out reach 65 m
            strut(o, f, (-15.0, 47.0, ac), (2.0, 84.0, ac), 1.4)  # A-frame, back leg
            strut(o, f, (15.0, 47.0, ac), (2.0, 84.0, ac), 1.4)   # front leg
            strut(o, f, (2.0, 84.0, ac), (62.0, 51.5, ac), .5)    # forestays
            strut(o, f, (2.0, 84.0, ac), (34.0, 51.5, ac), .5)
            strut(o, f, (2.0, 84.0, ac), (-29.0, 51.5, ac), .6)   # back stay
        box(o, f, None, (2.0, 84.5, 0), (2.0, 1.5, 11.0))         # apex beam
        box(o, f, None, (-24.0, 55.0, 0), (11.0, 7.0, 10.0))     # machinery house on the back reach
        box(o, f, None, (11.0, 43.0, 0), (4.0, 3.5, 5.0))         # trolley and cab under the boom
    mi = bridge_mat("far cranes", [.62, .62, .60], .5)
    I = np.concatenate(I)
    mesh("far cranes", np.concatenate(P) - ORIGIN, np.concatenate(N), I.astype(np.uint32), None, None, None, mi)
    return len(I)


print(f"lights across the bay {far_lights()} triangles")
fh.close()
json.dump(dict(meshes=MESHES, materials=MATS, lights=LIGHTS), open(OUT / "prep.json", "w"))
print(f"landmarks {total} triangles; {len(MESHES)} meshes, {len(MATS)} materials, {len(LIGHTS)} lights, {at / 1e6:.0f} MB")

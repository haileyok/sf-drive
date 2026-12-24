"""The ground of any city tile in the plain finish (engine/CONTRACT.md, "The whole map"), from the round's near tiles as they are: road, walks,
kerbs, lots, yards, parks, terrain, stairs, decks and bridges' ground, the paint and the rails, roadwear's cracks, patches and soil beds.

A city tile (i, j) covers world x 702 + 256 i .. + 256, z 2007 + 256 j .. + 256; the round's tiles lie on multiples of 256, so four of them
reach into each. Every triangle is cut at the city tile's border by fine/split.py's sums (the same edge gives the same point on both sides),
and every ground surface gets a skirt 40 cm deep there, so that a neighbour of the other finish, whose border is not the same, shows no gap.
Where the round has no near tile (the west and south edges of the map, 66 and 41 m of them), the far land fills the tile.
The decks of LANDMARKS' plan (landmarks_plan.json) get a slab of their own (fine/decks.py) instead of the round's deck, girders, parapets and
columns, which LANDMARKS makes; beyond the map's tiles (rest) the round's stay.

Per tile into <out>:
  tile/<i>_<j>.sfm     scene frame (world less (830, 0, 2135)), one mesh per name and material
  map/<i>_<j>.png      the ground map (fine/map.py: polish, oil, grime, hollows), worked out at 25 cm and given at 512 x 512
  map/<i>_<j>.pak      the heights for whoever walks (fine/map.py write_pak: 1024 x 1024 cells of 25 cm, packed), the lower street where a
                       deck runs over it
  map/<i>_<j>.deck.pak the decks' tops the same way (255 where there is none), only in tiles that have a deck
  map/<i>_<j>.json     what was made and how long it took

  python ground_plain.py <out dir> "i,j i,j ..."
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).with_name("fine")))
from tiles import R7, TILE, sfm  # noqa: E402
import split as sp  # noqa: E402
import decks  # noqa: E402
import cutout  # noqa: E402
import squares  # noqa: E402
import lots  # noqa: E402
import markers  # noqa: E402

gm = importlib.import_module("map")

ORIGIN = sp.ORIGIN
GRID = sp.GRID
LAND = Path.home() / "scratch-ref/sf-drive/engine/cache/far_land_plain.sfm"   # engine/export/ground_land.py: round7's far_land without its holes
ROUND = (-14, 8, -13, 9)                     # the round's near tiles: i0, i1, j0, j1 (its tile a, b covers 256 a .. 256 (a + 1))

# what of the round is taken: (folder, mesh name or None for all, material or None for all); roadwear's `wear` strips only feed the map
TAKE = {
    "ground": lambda m: True,
    "markings": lambda m: True,
    "wear": lambda m: m["name"] in ("tar", "patch", "bed"),          # (the bays' paint: fine/lots.py lays it anew)
}
LANDMARKS = {"deck", "girder", "parapet", "column"}     # the decks' structure: LANDMARKS' in the map's tiles (decks.py makes the slab)


class KerbPaint:
    """The colour each kerb is painted (roadwear.py's roadmap.png: 2 m a pixel over the round's tiles, row 0 at the south, alpha 255 - 8 n,
    n = colour + 8 where the gutter is concrete), as fine/kerbs.py paints it."""

    def __init__(self):
        from PIL import Image
        import kerbs
        a = np.asarray(Image.open(R7 / "data/roadmap.png"))[..., 3].astype(np.int64)
        self.code = np.rint((255 - a) / 8).astype(np.int64) % 8
        self.paint = kerbs.PAINT
        self.x0, self.z0 = ROUND[0] * TILE, ROUND[2] * TILE

    def __call__(self, V):
        """Vertex colours (n, 4) u8 for world positions V: the paint's colour with alpha 255, or white with alpha 0."""
        r = np.clip(((V[:, 2] - self.z0) / 2).astype(np.int64), 0, self.code.shape[0] - 1)
        c = np.clip(((V[:, 0] - self.x0) / 2).astype(np.int64), 0, self.code.shape[1] - 1)
        k = self.code[r, c]
        out = np.tile(np.array([255, 255, 255, 0], np.float64), (len(V), 1))
        for n, rgb in self.paint.items():
            out[k == n] = [*rgb, 255]
        return out


def cell_box(i, j):
    x0, z0 = sp.G0[0] + GRID * i, sp.G0[1] + GRID * j
    return x0, z0, x0 + GRID, z0 + GRID


def cut_to(m, off, i, j):
    """The piece of an sfm mesh in city tile (i, j), in world coordinates (float64): dict with position, index and attributes, or None.
    The same cuts as fine/split.py's split_mesh (whose pieces this gives, bit for bit)."""
    V = np.asarray(m["position"], np.float64) + off
    F = np.asarray(m["index"], np.int64).reshape(-1, 3)
    if not len(F):
        return None
    x0, z0, x1, z1 = cell_box(i, j)
    T = V[F]
    lo, hi = T.min(1), T.max(1)
    near = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 2] >= z0) & (lo[:, 2] <= z1)
    if not near.any():
        return None
    F = F[near]
    ci, cj = sp.cell_of(V[:, 0], V[:, 2])
    ti, tj = ci[F], cj[F]
    whole = (ti == i).all(1) & (tj == j).all(1)
    nv = len(V)
    A = {}
    for k in ("normal", "uv", "color"):
        if k in m:
            a = np.asarray(m[k])
            if k == "normal":
                a = a[:, :3].astype(np.float64) / (127.0 if a.dtype.kind == "i" else 1.0)
                a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
            A[k] = a.reshape(nv, -1).astype(np.float64)
    keys = list(A)
    width = [A[k].shape[1] for k in keys]
    AA = np.concatenate([A[k] for k in keys], 1) if keys else np.zeros((nv, 0))
    Ps, Qs, Fs, base = [], [], [], 0
    Fw = F[whole]
    if len(Fw):
        used = np.unique(Fw)
        remap = np.full(nv, -1, np.int64)
        remap[used] = np.arange(len(used))
        Ps.append(V[used]); Qs.append(AA[used]); Fs.append(remap[Fw]); base = len(used)
    some = ~whole & (ti.min(1) <= i) & (ti.max(1) >= i) & (tj.min(1) <= j) & (tj.max(1) >= j)
    for f in F[some]:
        r = sp.clip([V[f[q]].copy() for q in range(3)], [AA[f[q]].copy() for q in range(3)], i, j)
        if r is None:
            continue
        P, Q = np.array(r[0]), np.array(r[1])
        fan = np.column_stack([np.zeros(len(P) - 2, np.int64), np.arange(1, len(P) - 1), np.arange(2, len(P))])
        ar = np.linalg.norm(np.cross(P[fan[:, 1]] - P[fan[:, 0]], P[fan[:, 2]] - P[fan[:, 0]]), axis=1)
        fan = fan[ar > 1e-12]
        if not len(fan):
            continue
        Ps.append(P); Qs.append(Q); Fs.append(fan + base); base += len(P)
    if not Ps:
        return None
    P, Q, Fo = np.concatenate(Ps), np.concatenate(Qs), np.concatenate(Fs)
    d = dict(name=m["name"], material=m["material"], position=P, index=Fo)
    at = 0
    for k, w in zip(keys, width):
        d[k] = Q[:, at:at + w]; at += w
    return d


def land_piece(box, have):
    """Far land in the part of the tile that the round's near tiles don't cover (`have`: [x0, z0, x1, z1] of what they do), cut at the tile's
    border and theirs. [mesh dict] in world coordinates."""
    out = []
    x0, z0, x1, z1 = box
    gaps = []
    if x0 < have[0]:
        gaps.append((x0, z0, min(x1, have[0]), z1))
    if x1 > have[2]:
        gaps.append((max(x0, have[2]), z0, x1, z1))
    if z0 < have[1]:
        gaps.append((max(x0, have[0]), z0, min(x1, have[2]), min(z1, have[1])))
    if z1 > have[3]:
        gaps.append((max(x0, have[0]), max(z0, have[3]), min(x1, have[2]), z1))
    gaps = [g for g in gaps if g[2] > g[0] and g[3] > g[1]]
    if not gaps:
        return out
    for m in sfm.read(LAND):
        V = np.asarray(m["position"], np.float64)
        F = np.asarray(m["index"], np.int64).reshape(-1, 3)
        T = V[F]
        lo, hi = T.min(1), T.max(1)
        for g in gaps:
            k = (hi[:, 0] >= g[0]) & (lo[:, 0] <= g[2]) & (hi[:, 2] >= g[1]) & (lo[:, 2] <= g[3])
            if not k.any():
                continue
            N = np.asarray(m["normal"])[:, :3].astype(np.float64)
            N = N / (127.0 if np.asarray(m["normal"]).dtype.kind == "i" else 1.0)
            Ps, Qs, Fs, base = [], [], [], 0
            for f in F[k]:
                poly, att = [V[f[q]].copy() for q in range(3)], [N[f[q]].copy() for q in range(3)]
                for axis, v, low in ((0, g[0], False), (0, g[2], True), (2, g[1], False), (2, g[3], True)):
                    poly, att = sp._cut(poly, att, axis, v, low)
                    if len(poly) < 3:
                        break
                if len(poly) < 3:
                    continue
                Pp = np.array(poly)
                fan = np.column_stack([np.zeros(len(Pp) - 2, np.int64), np.arange(1, len(Pp) - 1), np.arange(2, len(Pp))])
                Ps.append(Pp); Qs.append(np.array(att)); Fs.append(fan + base); base += len(Pp)
            if Ps:
                out.append(dict(name="sea" if m["material"] == "water" else "terrain", material=m["material"], position=np.concatenate(Ps),
                                normal=np.concatenate(Qs), index=np.concatenate(Fs)))
    return out


def merge(ms):
    """One mesh per name and material."""
    by = {}
    for m in ms:
        by.setdefault((m["name"], m["material"]), []).append(m)
    out = []
    for (nm, mat), group in sorted(by.items()):
        keys = [k for k in ("normal", "uv", "color") if all(k in g for g in group)]
        base, Fs = 0, []
        for g in group:
            Fs.append(np.asarray(g["index"], np.int64).reshape(-1, 3) + base); base += len(g["position"])
        d = dict(name=nm, material=mat, position=np.concatenate([g["position"] for g in group]), index=np.concatenate(Fs))
        for k in keys:
            d[k] = np.concatenate([g[k] for g in group])
        out.append(d)
    return out


def tile(out, i, j, paint):
    t0 = time.time()
    box = cell_box(i, j)
    rt = [(a, b) for a in range(int(box[0] // TILE), int((box[2] - 1e-9) // TILE) + 1) for b in range(int(box[1] // TILE), int((box[3] - 1e-9) // TILE) + 1)]
    pieces, read = [], 0
    for a, b in rt:
        off = np.array([a * TILE, 0.0, b * TILE])
        for what, want in TAKE.items():
            f = R7 / "data" / what / f"{a}_{b}.sfm"
            if not f.exists():
                continue
            for m in sfm.read(f):
                if not want(m) or (what == "ground" and m["name"] in LANDMARKS):
                    continue
                read += len(m["index"])
                if m["name"] == "kerb":
                    m = dict(m, name="curb")             # the round's few kerbs of its own: plain kerbs here (fine has its own uv for them)
                d = cut_to(m, off, i, j)
                if d is not None:
                    if d["name"] == "curb":
                        d["color"] = paint(d["position"])
                    pieces.append(d)
    have = (ROUND[0] * TILE, ROUND[2] * TILE, (ROUND[1] + 1) * TILE, (ROUND[3] + 1) * TILE)
    pieces += land_piece(box, have)
    slabs, tops = decks.slabs(box)
    pieces += slabs
    ms = merge(squares.dress(merge(pieces)))     # squares, paths, beds and lots by what they are made of, edges at the lawns (fine/squares.py)
    ms = lots.dress(ms, box=box)                 # car parks: the bays' paint, arrows, wheel stops; filling stations' forecourts (fine/lots.py)
    ms += markers.street(ms, box=box)            # raised markers: yellow on the double yellow lines, blue at hydrants (fine/markers.py)
    holes = decks.site_holes(box)
    if holes is not None:                        # the landmarks' own ground: a hole in ours
        ms, _ = cutout.cut(ms, holes, (0.0, 0.0))
    nsk = 0
    for k, m in enumerate(ms):
        if m["name"] in sp.SKIRTED:
            ms[k], n = sp.skirt(m, box)
            nsk += n
    t1 = time.time()
    res = [scene(m) for m in ms]
    tris = sum(len(m["index"]) for m in res)
    if res:
        sfm.write(out / "tile" / f"{i}_{j}.sfm", res)
        if (i, j) == TUNNEL:
            tris = tunnel(out / "tile" / f"{i}_{j}.sfm")
    elif (out / "tile" / f"{i}_{j}.sfm").exists():
        (out / "tile" / f"{i}_{j}.sfm").unlink()
    t2 = time.time()
    # the ground map and the heights for whoever walks, from the round's own near tiles (what this tile draws, less paint and structures)
    land = [(m["position"][np.asarray(m["index"], np.int64).reshape(-1, 3)], 4.0 if m["material"] == "water" else 0.0) for m in ms if m["name"] in ("terrain", "sea")]
    stat = gm.plain_tile(out / "map" / f"{i}_{j}.png", out / "map" / f"{i}_{j}.pak", i, j, extra=land) if res else {}
    dp, dp2 = out / "map" / f"{i}_{j}.deck.pak", out / "map" / f"{i}_{j}.deck2.pak"
    if tops:
        stat["deck"] = gm.deck_pak(dp, [(T, 1.0 if fw else 3.0) for _, T, fw in tops], i, j, dp2)
        stat["decks"] = sorted({k for k, _, _ in tops})
    else:
        dp.unlink(missing_ok=True)
        dp2.unlink(missing_ok=True)
    t3 = time.time()
    info = dict(tile=[i, j], tris=int(tris), skirts=int(nsk), meshes=len(res), round_tiles=rt, read=int(read), seconds=dict(cut=round(t1 - t0, 2), write=round(t2 - t1, 2), map=round(t3 - t2, 2)), **stat)
    (out / "map" / f"{i}_{j}.json").write_text(json.dumps(info))
    print(f"tile {i},{j}: {tris} triangles ({nsk} skirt quads) in {len(res)} meshes; cut {t1 - t0:.1f} s, map {t3 - t2:.1f} s", flush=True)
    return info


MAP = (-17, 5, -21, 1)                       # the map's tiles: i0, i1, j0, j1
TUNNEL = (-2, 0)                             # the Broadway tunnel's east portal: the round's near tile closes it (engine/export/tunnel.py opens it)
TUNNEL_PART = [Path.home() / "scratch-ref/sf-drive/engine/parts" / d for d in ("landmarks@-3_0", "landmarks@-2_0", "landmarks")]


def tunnel(f):
    """The Broadway tunnel's mouth opened in the tile's file (tunnel.py, from LANDMARKS' vault); returns the triangles after."""
    import tunnel as tn
    part = next((d for d in TUNNEL_PART if (d / "part.json").exists() and '"broadway_tunnel"' in (d / "part.json").read_text()), None)
    if part is None:
        print(f"{f}: no part of LANDMARKS' with the Broadway tunnel in {[str(d) for d in TUNNEL_PART]}: the portal stays closed", flush=True)
    else:
        tn.main(str(Path(sp.__file__).resolve().parents[3] / "pipeline"), str(f), str(part), str(f), f"{ORIGIN[0]:g},{ORIGIN[2]:g}")
    return sum(np.asarray(m["index"]).size for m in sfm.read(f)) // 3


def rest(out):
    """What of the round's near tiles lies beyond the map's tiles (north of z 2519, east of x 2238), cut by the same grid, into rest/<i>_<j>.sfm
    (scene frame) and rest/rest.json, for ground@far."""
    t0 = time.time()
    (out / "rest").mkdir(parents=True, exist_ok=True)
    paint = KerbPaint()
    by = {}
    for a in range(ROUND[0], ROUND[1] + 1):
        for b in range(ROUND[2], ROUND[3] + 1):
            x0, z0 = a * TILE, b * TILE
            cells = {(i, j) for i in sp.cell_of(np.array([x0, x0 + TILE - 1e-6]), np.array([z0, z0]))[0] for j in sp.cell_of(np.array([x0, x0]), np.array([z0, z0 + TILE - 1e-6]))[1]}
            cells = {(int(i), int(j)) for i, j in cells if not (MAP[0] <= i <= MAP[1] and MAP[2] <= j <= MAP[3])}
            if not cells:
                continue
            off = np.array([x0, 0.0, z0])
            for what, want in TAKE.items():
                f = R7 / "data" / what / f"{a}_{b}.sfm"
                if not f.exists():
                    continue
                for m in sfm.read(f):
                    if not want(m):
                        continue
                    if m["name"] == "kerb":
                        m = dict(m, name="curb")
                    for c in cells:
                        d = cut_to(m, off, *c)
                        if d is not None:
                            if d["name"] == "curb":
                                d["color"] = paint(d["position"])
                            by.setdefault(c, []).append(d)
    done = []
    for c, ms in sorted(by.items()):
        res = [scene(m) for m in merge(ms)]
        sfm.write(out / "rest" / f"{c[0]}_{c[1]}.sfm", res)
        done.append(list(c))
        print(f"rest {c}: {sum(len(m['index']) for m in res)} triangles", flush=True)
    (out / "rest" / "rest.json").write_text(json.dumps({"cells": done, "round": [ROUND[0] * TILE, ROUND[2] * TILE, (ROUND[1] + 1) * TILE, (ROUND[3] + 1) * TILE],
                                                          "frame": "scene"}))
    print(f"rest: {len(done)} cells; {time.time() - t0:.1f} s", flush=True)


def scene(m):
    """A mesh in the world (float64) as written: the scene's frame in float32, unit normals, colours as bytes."""
    d = dict(name=m["name"], material=m["material"], position=(m["position"] - ORIGIN).astype(np.float32), index=m["index"].astype(np.uint32))
    if "normal" in m:
        d["normal"] = sp.fix_normals(m["position"], m["index"], m["normal"])
    if "uv" in m:
        d["uv"] = m["uv"].astype(np.float32)
    if "color" in m:
        d["color"] = np.clip(np.rint(m["color"]), 0, 255).astype(np.uint8)
    return d


def main(out, cells):
    out = Path(out)
    (out / "tile").mkdir(parents=True, exist_ok=True)
    (out / "map").mkdir(parents=True, exist_ok=True)
    paint = KerbPaint()
    for c in cells:
        tile(out, *c, paint)


if __name__ == "__main__":
    if sys.argv[2] == "--rest":
        rest(Path(sys.argv[1]))
    elif sys.argv[2] == "--decks":
        decks.build_tops()
    else:
        main(sys.argv[1], [tuple(map(int, c.split(","))) for c in sys.argv[2].replace(";", " ").split()])

"""What stands on ground that moved, and what stands in the retaining walls that came with it.

  SF_OUT=<public/data> SF_WORK=<work> python streets_walls.py <data folder that props/ and ground/ belong together in> [stage]

  1. everything of props/ whose ground is another now goes up or down with it; the signs with their poles, the cars with their wheels on it
  2. trees and what else stands in a wall or nearer to it than its trunk, roots or foot need step away from it, on their own side; who finds no room there goes
  3. the stairs through the walls stay free; the cars of the parking lots are parked anew (WORK/lots.json), clear of walls and trees
  4. a tree gets the height of the ground as it is drawn, and where the coarse heights of the game (one number for 2 m) don't tell how the ground lies at its foot,
     three more numbers: how it rises to the east and to the north, and how many metres are free of steps (0: nothing fits there but the trunk)

Reads the old ground from the folder given and the new one from SF_OUT; writes SF_OUT/props, or the folder `stage`. The files of the folder given stay as they are."""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

import ground_height
from common import CORE, OUT, TILE, WORK, tile_id
from streets_cars import BODY, lots
from streets_data import masks
from streets_tidy import FOOT, LOW, R, load, save
from streets_trees import CLASS

CLEAR = .6                  # between a trunk or a bed and a wall
POLES = [k for k in R]
CARS = {"parked_car"}
HANG = ("sign", "street_blade")


def surface(folder, p):
    """height of the drawn ground of a data folder; NaN where there is none"""
    if surface.of != folder:
        ground_height._tile.cache_clear()
    surface.of = folder
    os.environ["SF_GROUND"] = str(Path(folder) / "ground")
    y = np.asarray(ground_height.ground_y(p[:, 0], p[:, 1]), float)
    os.environ.pop("SF_GROUND")
    return y


surface.of = None


def walls():
    """(outlines of the walls, their middle lines, areas of the stairs)"""
    d = pickle.loads((WORK / "ground_drops.pkl").read_bytes())
    body = []
    for r in d["runs"]:
        p, o = r["p"], r["off"]
        if len(p) > 1:
            body.append(shapely.Polygon(np.r_[p - .04 * o, (p + (r["thick"] + .04) * o)[::-1]]).buffer(0))
    stairs = [w["g"].buffer(w["half"] + .35) for w in d["ways"]]
    return np.array([b for b in body if not b.is_empty], object), np.array(stairs, object)


def main():
    old = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    assert not (out / "props").is_symlink(), "props/ is a link to somebody else's"
    rows, keep = load(old)
    where = keep[1]
    c = np.array([(r[0], r[2]) for r in rows["parked_car"]])
    rows["parked_car"] = [r for r, s in zip(rows["parked_car"], masks().curb(c[:, 0], c[:, 1])) if s > 0]      # those in the lots stand behind a kerb, all others in the street
    print(len(c) - len(rows["parked_car"]), "cars in the lots before")
    flat = [(k, r) for k, l in rows.items() for r in l]
    xz = np.array([(r[0], r[2]) for _, r in flat])
    # ---- tiles whose ground is another, and only points there
    differ = set()
    for i, j in {(int(np.floor(x / TILE)), int(np.floor(z / TILE))) for x, z in xz}:
        f = f"ground/{tile_id(i, j)}.sfm"; a, b = old / f, OUT / f
        if a.exists() and b.exists() and (a.stat().st_size != b.stat().st_size or a.read_bytes() != b.read_bytes()):
            differ.add((i, j))
    here = np.array([(int(np.floor(x / TILE)), int(np.floor(z / TILE))) in differ for x, z in xz])
    print(len(differ), "tiles of ground differ;", here.sum(), "things stand there")
    was = np.full(len(flat), np.nan); now = was.copy()
    cars = [n for n in np.flatnonzero(here) if flat[n][0] in CARS and len(flat[n][1]) > 8]
    mid = xz[cars].reshape(-1, 2); h = np.array([flat[n][1][3] for n in cars]); S = np.array([BODY[flat[n][1][5]][:2] for n in cars]).reshape(-1, 2)
    F, Q = np.c_[np.sin(h), np.cos(h)], np.c_[np.cos(h), -np.sin(h)]
    wheels = np.concatenate([mid + F * (S[:, :1] * .3 * a) + Q * (S[:, 1:] * .42 * b) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
    was[here], under = surface(old, xz[here]), surface(old, wheels).reshape(4, -1)
    now[here] = surface(OUT, xz[here])
    said = Counter()
    # ---- what stands where a wall is now
    body, stairs = walls()
    tree = shapely.STRtree(body); steps = shapely.STRtree(stairs)
    m = masks()

    def wide(k, r):
        """(what must be free round its middle, what must be free of everything else)"""
        if k.startswith(("tree_", "palm_")):
            root = min(.85, .15 + .05 * CLASS[k][0] * r[4])                      # as src/world/props.ts reckons it for the bed
            return CLEAR + (root + .15 if m.curb(r[0], r[2]) < 0 and k != "tree_young" else .25), .7
        return FOOT.get(k, R.get(k, LOW.get(k, .3))) + .12, .5
    idx = np.unique(np.r_[tree.query(shapely.buffer(shapely.points(xz), 1.6), predicate="intersects")[0], [n for n in np.unique(steps.query(shapely.points(xz), predicate="within")[0]) if flat[n][0].startswith(("tree", "palm"))]].astype(int))
    moved, gone = {}, set()
    others = cKDTree(xz)
    for n in idx:
        k, r = flat[n]
        if k in HANG or k in CARS:
            continue
        need, room = wide(k, r)
        p = shapely.Point(xz[n])
        near = body[tree.query(p.buffer(6))]
        d = shapely.distance(near, p).min(initial=9)
        if d >= need and not (k.startswith(("tree", "palm")) and len(steps.query(p, predicate="within"))):
            continue
        said["too near to a wall", k.split("_")[0] if k.startswith(("tree", "palm")) else k] += 1
        # places round it, the nearest first
        a = np.arange(0, 2 * np.pi, np.pi / 12)
        s = np.concatenate([np.c_[np.sin(a), np.cos(a)] * q for q in np.arange(.15, 3.01, .15)]) + xz[n]
        c0, c = float(m.curb(*xz[n])), m.curb(s[:, 0], s[:, 1])
        q = shapely.points(s); go = shapely.linestrings(np.stack([np.broadcast_to(xz[n], s.shape), s], 1))
        dist = np.min([shapely.distance(b, q) for b in near], 0) if len(near) else np.full(len(s), 9.)
        inside = d < .02
        cross = np.zeros(len(s), bool) if inside or not len(near) else np.any([shapely.intersects(b, go) for b in near], 0)
        ok = (dist >= need) & ~cross & (np.abs(c - c0) < 1.2 if -4 < c0 < 0 else c < -.45) & (c < -.45) & ~m.in_building(s[:, 0], s[:, 1])
        ok &= m.bdist(s[:, 0], s[:, 1]) > min(.5, float(m.bdist(*xz[n])) + .01)
        if ok.any() and len(stairs):
            ok &= ~np.any([shapely.intersects(b, q) for b in stairs[steps.query(p.buffer(3.4))]] or [np.zeros(len(s), bool)], 0)
        for t in np.flatnonzero(ok):
            l = [i for i in others.query_ball_point(s[t], room if not k.startswith(("tree", "palm")) else 1.6) if i != n and i not in gone and flat[i][0] not in HANG
                 and (np.hypot(*(xz[i] - s[t])) < room or flat[i][0].startswith(("tree", "palm")) and k.startswith(("tree", "palm")))]
            if not l:
                moved[n] = s[t]
                break
        else:
            gone.add(n)
            said["no room, left out", k.split("_")[0] if k.startswith(("tree", "palm")) else k] += 1
    # signs go where their pole goes
    poles = [n for n, (k, _) in enumerate(flat) if k in R]
    pt = cKDTree(xz[poles])
    base = np.arange(len(flat))
    for n in np.flatnonzero(here):
        if flat[n][0] in HANG:
            d, i = pt.query(xz[n])
            if d < .5:
                base[n] = poles[i]
    to = xz.copy()
    for n, q in moved.items():
        to[n] = q
    for n in np.flatnonzero(base != np.arange(len(flat))):
        b = base[n]
        if b in gone:
            gone.add(n)
        elif b in moved:
            to[n] = xz[n] + to[b] - xz[b]
    at = np.array(sorted(moved))
    if len(at):
        now[at] = surface(OUT, to[at])
    # ---- heights
    dy = (now - was)[base]
    far = np.abs(dy) > 12
    dy = np.where(np.isfinite(dy) & ~far, dy, 0)
    said["ground more than 12 m apart, left as it is", ""] += int(far.sum())
    for n in np.flatnonzero((np.abs(dy) > .004) | (to != xz).any(1)):
        k, r = flat[n]
        r[0], r[1], r[2] = float(to[n][0]), r[1] + float(dy[n]), float(to[n][1])
        said["on new heights" if n not in moved else "moved away from a wall", "tree" if k.startswith(("tree", "palm")) else k] += 1
    # ---- the ground at the foot of the trees
    trees = [n for n, (k, _) in enumerate(flat) if n not in gone and k.startswith(("tree_", "palm_"))]
    c = np.array([(flat[n][1][0], flat[n][1][2]) for n in trees]); a = np.arange(8) * np.pi / 4
    ring = np.r_[[[0, 0]], np.c_[np.sin(a), np.cos(a)] * .8]
    y = surface(OUT, (c[:, None] + ring).reshape(-1, 2)).reshape(-1, 9)
    known = np.isfinite(y[:, 0]); off = y[:, 0] - np.array([flat[n][1][1] for n in trees])
    print("trees: off the drawn ground", np.round(np.nanpercentile(off, [0, 1, 5, 25, 50, 75, 95, 99, 100]), 3).tolist(), "without ground", int((~known).sum()))
    meta = json.loads((OUT / "height.json").read_text())
    H = meta["base"] + meta["scale"] * np.fromfile(OUT / "height.bin", "<u2").reshape(meta["nz"], meta["nx"])

    def coarse(x, z):
        u, v = (x - meta["x0"]) / meta["step"], (z - meta["z0"]) / meta["step"]
        i, k = u.astype(int).clip(0, meta["nx"] - 2), v.astype(int).clip(0, meta["nz"] - 2); u, v = u - i, v - k
        return (H[k, i] * (1 - u) + H[k, i + 1] * u) * (1 - v) + (H[k + 1, i] * (1 - u) + H[k + 1, i + 1] * u) * v
    guess = np.c_[coarse(c[:, 0] + 1, c[:, 1]) - coarse(c[:, 0] - 1, c[:, 1]), coarse(c[:, 0], c[:, 1] + 1) - coarse(c[:, 0], c[:, 1] - 1)] / 2
    from PIL import Image
    kind = np.asarray(Image.open(OUT / "surface.png"))[(CORE[3] - c[:, 1]).astype(int).clip(0, int(CORE[3] - CORE[1]) - 1), (c[:, 0] - CORE[0]).astype(int).clip(0, int(CORE[2] - CORE[0]) - 1)]
    lift = coarse(c[:, 0], c[:, 1]) + .15 * ~np.isin(kind, (1, 6)) - y[:, 0]       # what the game would add to the height, for it takes the list's for the road's
    pts = shapely.points(c); free = np.full(len(c), 9.)
    i, j = tree.query_nearest(pts, max_distance=2.2, return_distance=False)
    free[i] = shapely.distance(body[j], pts[i])
    for n, q, o, ys, g, f, u, road in zip(trees, known, off, y, guess, free, lift, m.curb(*(c[:, None] + ring).reshape(-1, 2).T).reshape(-1, 9) > -.12):
        r = flat[n][1]
        if not q or abs(o) > 4:             # under a roof or deck that something else draws
            said["trees whose ground is not to be found", ""] += 1
            continue
        said["trees that stood more than 30 cm off the drawn ground", ""] += abs(o) > .3
        r[1] += float(o)
        ok = np.isfinite(ys) & ~road
        if ok.sum() < 6:
            continue
        A = np.c_[ring[ok], np.ones(ok.sum())]; s = np.linalg.lstsq(A, ys[ok], rcond=None)[0]
        step = np.abs(A @ s - ys[ok]).max()
        del r[6:]
        if step > .12:
            r += [0, 0, 0]; said["trees on uneven ground", ""] += 1
        elif np.hypot(*(s[:2] - g)) > .07 or f < 2 or .06 < u < .45:
            r += [round(float(s[0]), 2), round(float(s[1]), 2), round(float(min(f, 9)), 1)]; said["trees that say how their ground lies", ""] += 1
    # ---- cars stand on their wheels
    if cars:
        a, b = under, surface(OUT, wheels).reshape(4, -1)
        for i, n in enumerate(cars):
            y, r = b[:, i], flat[n][1]
            if not np.isfinite(y).all() or not np.isfinite(a[:, i]).all() or np.abs(y - a[:, i]).max() < .01:
                continue
            warp = abs(y[0] - y[1] - y[2] + y[3]) / 4
            pitch = -float(np.arctan2(y[:2].mean() - y[2:].mean(), S[i, 0] * .6)); roll = float(np.arctan2(y[[0, 2]].mean() - y[[1, 3]].mean(), S[i, 1] * .84))
            box = shapely.Polygon([mid[i] + F[i] * S[i, 0] / 2 * u + Q[i] * S[i, 1] / 2 * v for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            if warp > .08 or abs(pitch) > .24 or abs(roll) > .2 or len(tree.query(box, predicate="intersects")):
                gone.add(n); said["cars left out: a wall or steep now", ""] += 1
                continue
            r[1], r[7], r[8] = float(y.mean()), round(pitch, 4), round(roll, 4)
            said["cars on new heights", ""] += 1
    out_ids = {id(flat[n][1]) for n in gone}
    for k in rows:
        rows[k] = [r for r in rows[k] if id(r) not in out_ids]
    for what, n in sorted(said.items(), key=str):
        print(n, *what)
    if out != old:
        (out / "props").mkdir(parents=True, exist_ok=True)
        for (i, j), d in keep[0].items():                                     # the tiles as they were; `save` writes those that change
            f = out / "props" / f"{i}_{j}.json"
            if not f.exists() or json.loads(f.read_text()) != d:
                f.write_text((old / "props" / f.name).read_text())
    new = lots(rows["parked_car"], [(r[0], r[2]) for k, l in rows.items() if k != "parked_car" for r in l]).tiles()
    print(save(out, rows, keep), "tiles written")
    for t, d in new.items():
        f = out / "props" / f"{t}.json"
        have = json.loads(f.read_text()) if f.exists() else {}
        have.setdefault("parked_car", []).extend(d["parked_car"])
        n = f.with_suffix(".tmp"); n.write_text(json.dumps(have, separators=(",", ":"))); n.replace(f)
    return rows


if __name__ == "__main__":
    main()

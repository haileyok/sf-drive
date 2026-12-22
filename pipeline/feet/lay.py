"""lay.py <trees.<hash>.json> [--write]: lays the open beds of the trees in paving (kind treebed) on the pavement as it is drawn. The game knows its ground only every 2 m, so a bed's
plane was up to centimetres off and the pavement ran through its slabs. Each such tree gets the numbers from Props.foot (src/world/props.ts): how the plane rises to the east and to the
north, how many metres are free, how far the plane is raised over the tree's foot, the metres to the line of the kerb where the game's guess would lay slabs on the kerb stone (or 0),
and the room it has where a plane doesn't do (a ramp, a step, the end of a wall): there the bed gets smaller. Needs SF_RAW, SF_WORK, SF_OUT and node; two minutes. Run it after everything that moves trees or
changes how they look, before walks.py and woods.mjs."""
import json, os, subprocess, sys, tempfile
import numpy as np
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ground_height
from common import OUT, TILE
from streets_data import masks
EDGE, SKIRT, UP = .010, .10, .035                                     # the slabs' outer edge over the bed's plane and how far its skirt goes down (trees_bed.py), the most a bed is raised
os.environ["SF_GROUND"] = str(OUT / "ground")
root, looks = Path(__file__).resolve().parents[2], json.loads(Path(sys.argv[1]).read_text())["kinds"]
files = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "props").glob("*_*.json"))}
for d in files.values():
    for k, l in d.items():
        if k.startswith(("tree_", "palm_")):
            for r in l: del r[9:]                                      # laid before: anew
own = Path(tempfile.mkdtemp()); (own / "props").mkdir()
for f in ("height.bin", "height.json", "surface.png"): (own / f).symlink_to((OUT / f).resolve())
q = np.linspace(-1, 1, 9)
RIM = np.concatenate([np.c_[q, 0 * q + 1], np.c_[q, 0 * q - 1], np.c_[0 * q[1:-1] + 1, q[1:-1]], np.c_[0 * q[1:-1] - 1, q[1:-1]]])
curb = masks().curb


def lay():
    """the beds with these rows: (rows, outline (n, 32, 3), drawn ground there, matrix, half width)"""
    for t, d in files.items(): (own / "props" / f"{t}.json").write_text(json.dumps(d))
    subprocess.run(["node", "tools/woods.mjs", str(own), str(Path(sys.argv[1]).resolve()), str(own / "beds.json")], cwd=root, check=True)
    B = json.loads((own / "beds.json").read_text()); M = np.array([b[5:] for b in B], float).reshape(-1, 4, 4); b_ = np.array([looks[b[3]]["bed"] for b in B])
    X, Z = RIM[None, :, 0] * b_[:, 2:3], np.where(RIM[None, :, 1] > 0, RIM[None, :, 1] * b_[:, 3:4], RIM[None, :, 1] * b_[:, 4:5])
    P = X[..., None] * M[:, None, 0, :3] + Z[..., None] * M[:, None, 2, :3] + M[:, None, 3, :3]
    Y, o = np.full(P.shape[:2], np.nan), np.lexsort((np.floor(M[:, 3, 2] / TILE), np.floor(M[:, 3, 0] / TILE)))
    for a in np.array_split(o, 40): Y[a] = np.asarray(ground_height.ground_y(P[a][..., 0].ravel(), P[a][..., 2].ravel()), float).reshape(len(a), -1)
    return B, P, Y, M, b_[:, 1] * np.linalg.norm(M[:, 1, :3], axis=1)


def say(what, d):
    hi, lo = np.nanmax(d, 1), np.nanmin(d, 1)
    print(f"{what}: {len(d)} beds; pavement over the outer edge at {np.mean(hi > EDGE):.1%}, by more than 1 cm at {np.mean(hi > EDGE + .01):.1%}, 3 cm at {np.mean(hi > EDGE + .03):.1%}; "
          f"edge off the ground, half of them by less than {np.nanmedian(EDGE - lo) * 1e3:.0f} mm, more than the skirt covers at {np.mean(lo < EDGE - SKIRT):.1%}; half width {np.percentile(half, [5, 50, 95]).round(2)}")


if os.environ.get("DIAG"):
    side = np.r_[np.zeros(9), np.ones(9), np.full(7, 2), np.full(7, 3)].astype(int)
    say_ = say
    def say(what, d):
        say_(what, d); c = curb(P[..., 0].ravel(), P[..., 2].ravel()).reshape(d.shape)
        for k, n in enumerate(("front", "back", "right", "left")):
            v, e = d[:, side == k], c[:, side == k]; lo = np.nanmin(v, 1); print("  ", n, "hangs", round(float(np.mean(lo < EDGE - SKIRT)), 3), "of these over the kerb line", round(float(np.mean((e.max(1) > 0)[lo < EDGE - SKIRT])), 2), "within 16 cm", round(float(np.mean((e.max(1) > -.16)[lo < EDGE - SKIRT])), 2), "high", round(float(np.mean(np.nanmax(v, 1) > EDGE + .01)), 3), "nan", round(float(np.isnan(v).any(1).mean()), 3))
row = lambda b: files[b[0]][b[1]][b[2]]
B, P, Y, M, half = lay(); first = {tuple(b[:3]): h for b, h in zip(B, half)}; say("as they lay", Y - P[..., 1])
firm = set()
for n in range(7):
    small, old = 0, {tuple(b[:3]): row(b)[11:] for b in B}
    half0 = np.array([first[tuple(b[:3])] for b in B])
    # ---- the plane that fits the drawn ground round the bed; what stands higher counts more, a kerb's drop not at all
    T = np.array([[row(b)[0] + int(b[0].split("_")[0]) * TILE, row(b)[2] + int(b[0].split("_")[1]) * TILE] for b in B]); y0 = np.array([b[4] for b in B])
    A = np.concatenate([P[..., [0, 2]] - T[:, None], np.ones(P.shape[:2] + (1,))], 2); use = np.isfinite(Y) & (np.abs(Y - P[..., 1]) < (.09 if n else .14)); w = use.astype(float); H = np.where(use, Y, 0)
    for _ in range(12):
        S = np.linalg.solve(np.einsum("nki,nk,nkj->nij", A, w, A) + 1e-6 * np.eye(3), np.einsum("nki,nk,nk->ni", A, w, H)[..., None])[..., 0]
        r = np.where(use, H - np.einsum("nki,ni->nk", A, S), 0); w = use * np.where(r > 0, 5, 1)
    top = np.where(use, r, -9).max(1); up = np.clip(top - EDGE + .002, 0, UP); D = Y - np.einsum("nki,ni->nk", A, S) - up[:, None]; hi, lo = np.nanmax(D, 1), np.nanmin(D, 1)
    least = np.where((use.sum(1) < 20) | (hi > .04) | (lo < EDGE - SKIRT), .47, np.where(hi > EDGE + .008, half0 * .75, 9)); least = np.maximum(least, .47)      # a trunk's roots need their bed: smaller only for a reason
    far = -curb(T[:, 0], T[:, 1]); near = curb(P[..., 0].ravel(), P[..., 2].ravel()).reshape(Y.shape).max(1)
    for k, b in enumerate(B):
        t = row(b); free = t[8] if len(t) > 8 else 9; kerb, room = t[10] if len(t) > 10 else 0, t[11] if len(t) > 11 else 9
        if near[k] > -.16 and 0 < far[k] < 5: kerb = round(float(far[k]), 2)
        if n and half[k] > least[k] + .01 and tuple(b[:3]) not in firm: room = round(float(max(least[k], half[k] * .87)) + .1, 2); small += 1
        t[1] = round(b[4], 2); del t[6:]
        t += [round(float(S[k, 0]), 3), round(float(S[k, 1]), 3), free, round(float(S[k, 2] + up[k] - t[1]), 3), *([kerb, room] if room < 9 else [kerb] if kerb else [])]
        if use[k].sum() < 6 or abs(t[9]) > .5 or max(abs(t[6]), abs(t[7])) > 1.5: t[6:] = [0, 0, 0]          # no ground drawn round it (a hole, a deck's edge): no bed, or it would lie somewhere below
    was = B; B, P, Y, M, half = lay(); have = {tuple(b[:3]) for b in B}
    lost = [b for b in was if tuple(b[:3]) not in have and row(b)[8]]                 # smaller than its tree may have it: as before, then
    for b in lost: row(b)[11:] = old[tuple(b[:3])]; firm.add(tuple(b[:3]))
    if lost: B, P, Y, M, half = lay()
    say(f"laid anew, {small} of them smaller, {len(lost)} not", Y - P[..., 1])
    if n and not small: break
if os.environ.get("DIAG"): import pickle; pickle.dump((B, P, Y, M, half), open(os.environ["DIAG"], "wb"))
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink(); k = 0
    for t, d in files.items():
        f = OUT / "props" / f"{t}.json"; s = json.dumps(d, separators=(",", ":"))
        if json.loads(f.read_text()) != d: o = f.with_suffix(".tmp"); o.write_text(s); os.replace(o, f); k += 1
    print(k, "tiles written")

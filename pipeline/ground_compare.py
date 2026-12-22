"""What a new run of the ground has changed against an older one. To be read before anything is built on it: a step that was skipped shows here first.

  SF_WORK=<new/work> SF_OUT=<new/data> python ground_compare.py <folder of the older round, with data/ and work/> [file for the list of cells]

Prints the places by hand (pits filled beside landmarks, ramps, sunken squares) with what they are in both, then the largest changes of height, streets apart, then the tiles.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import sfm
from common import OUT, WORK
from heightfield import X0, Z0

LEAST = 0.05
CURB = 0.15


def cells(f):
    d = np.load(f)
    return (d["z"] - Z0).astype(int), (d["x"] - X0).astype(int), d["new"]


def main(old, table=None):
    old = Path(old)
    A, B = (np.asarray(np.load(w / "ground_h_final.npy", mmap_mode="r"), np.float32) for w in (old / "work", WORK))
    cls = np.load(WORK / "surface_class.npy", mmap_mode="r")
    d = np.nan_to_num(B - A)
    lab, n = nd.label(nd.binary_dilation(np.abs(d) > LEAST, iterations=4))
    bad = 0
    print("places by hand: cells, off by more than 5 cm from what they were set to, moved against the older round")
    for name in ("ground_fills", "ground_hand", "ground_sunk"):
        f, g = WORK / f"{name}.npz", old / "work" / f"{name}.npz"
        if not f.exists():
            print(f"  {name}: {'GONE' if g.exists() else 'none in both'}")
            bad += g.exists()
            continue
        k, i, new = cells(f)
        reg, m = nd.label(nd.binary_dilation(np.isin(np.arange(B.size), k * B.shape[1] + i).reshape(B.shape), iterations=6))
        at = reg[k, i]
        for q in np.unique(at):
            s = at == q
            off = np.abs(B[k[s], i[s]] + CURB - new[s]) > LEAST
            wrong = off.mean() > 0.2
            bad += wrong
            print(f"  {name} at ({np.median(i[s]) + X0:.0f}, {np.median(k[s]) + Z0:.0f}): {s.sum()}, {off.sum()} off, {(np.abs(d[k[s], i[s]]) > LEAST).sum()} moved{'   LOOK AT IT' if wrong else ''}")
    for what, m in (("roads and pavements", np.isin(cls, (1, 2, 3))), ("lots", ~np.isin(cls, (1, 2, 3)))):
        r, c = np.nonzero((np.abs(d) > LEAST) & m)
        l = lab[r, c]
        size = np.bincount(l, minlength=n + 1)
        print(f"{what}: {len(r)} cells of 1 m moved by more than 5 cm")
        for q in np.argsort(-size)[:15]:
            if size[q] >= 6:
                s = l == q
                print(f"  {size[q]:6d} at x {c[s].min() + X0:.0f}..{c[s].max() + X0:.0f}, z {r[s].min() + Z0:.0f}..{r[s].max() + Z0:.0f}: {d[r[s], c[s]].min():+.2f} .. {d[r[s], c[s]].max():+.2f}")
    if table:
        r, c = np.nonzero(np.abs(d) > LEAST)
        with open(table, "w") as o:
            w = csv.writer(o)
            w.writerow(["x", "z", "old", "new"])
            w.writerows([int(i + X0), int(k + Z0), round(float(A[k, i]) + CURB, 3), round(float(B[k, i]) + CURB, 3)] for k, i in zip(r, c))
    for far in (False, True):
        tot, n, differ = {}, 0, 0
        for f in sorted((OUT / "ground").glob("*.sfm")):
            if f.stem.endswith("_far") != far:
                continue
            g = old / "data/ground" / f.name
            n += 1
            differ += not g.exists() or g.read_bytes() != f.read_bytes()
            for k, p in ((0, g), (1, f)):
                for m in sfm.read(p) if p.exists() else ():
                    tot.setdefault(m["name"], [0, 0])[k] += len(m["index"])
        print(f"{'far' if far else 'near'}: {differ} of {n} tiles differ, triangles {sum(v[0] for v in tot.values())} -> {sum(v[1] for v in tot.values())}; by more than 3 %:",
              {k: v for k, v in sorted(tot.items()) if abs(v[1] - v[0]) > 0.03 * max(v)})
    print("nothing by hand is missing" if not bad else f"{bad} PLACES BY HAND ARE NOT AS THEY WERE SET")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:]) else 0)

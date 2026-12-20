"""Puts the coarse and far forms of the item library into a few packs, so that a visit asks for tens of files instead of hundreds.

  venv/bin/python blender/items/bundle.py [--dry]     after build.py and a run of pipeline/items_place.py; publish.sh runs it
lib/far.l2.sfm       the far forms of all kinds
lib/near_<n>.l1.sfm  the coarse forms of the kinds that a visitor meets nearly everywhere (near_0, near_1), and of those that come together (yards, shops, works ..)
A kind that is rare stays a file of its own; catalogue.json says in which pack a kind is: "near": "near_2". What a pack doesn't hold is read as a single file,
so packs and catalogue needn't be of the same day.
Little endian: "SFP1", uint32 jsonLength, JSON {"files": {"<kind>.l1": [offset, bytes]}} padded to 4 bytes, then the files as they are (itemlib.py), offsets from there.
"""
import collections
import gzip
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
ALWAYS, SELDOM, GROUPS = .5, .1, 4


def write(name, files):
    js, at, body = {}, 0, []
    for f in sorted(files):
        b = (OUT / f"lib/{f}.sfm").read_bytes()
        js[f] = [at, len(b)]
        body.append(b)
        at += len(b)
    head = json.dumps({"files": js}, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    b = b"SFP1" + struct.pack("<I", len(head)) + head + b"".join(body)
    t = OUT / f"lib/{name}.new"
    t.write_bytes(b)
    t.replace(OUT / f"lib/{name}.sfm")
    return len(b), len(gzip.compress(b, 5))


def met(kinds):
    """For 1500 places in the streets: which kinds are within the reach of the coarse forms."""
    cells, ix = collections.defaultdict(set), {k: i for i, k in enumerate(kinds)}
    for f in sorted(Path(os.environ.get("ITEMS_PLACED") or REPO / "public/data/items").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        d = json.loads(f.read_text())
        for r in d["rows"]:
            if d["kinds"][r[0]] in ix:
                cells[i * 4 + int(r[2] // 64), j * 4 + int(r[4] // 64)].add(ix[d["kinds"][r[0]]])
    keys = sorted(c for c in cells if len(cells[c]) > 25)
    M = np.zeros((1500, len(kinds)), bool)
    for n, c in enumerate(np.random.default_rng(1).integers(len(keys), size=1500)):
        a, b = keys[c]
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                M[n, list(cells.get((a + x, b + y), ()))] = True
    return M


if __name__ == "__main__":
    cat = json.loads((OUT / "catalogue.json").read_text())
    kinds = sorted(cat)
    M = met(kinds)
    p = M.mean(0)
    size = np.array([len(gzip.compress((OUT / f"lib/{k}.l1.sfm").read_bytes(), 5)) for k in kinds])
    packs, often = {}, np.flatnonzero(p > ALWAYS)
    half = np.cumsum(size[often]) > size[often].sum() / 2
    packs["near_0"], packs["near_1"] = [kinds[i] for i in often[~half]], [kinds[i] for i in often[half]]
    some = np.flatnonzero((p <= ALWAYS) & (p > SELDOM))
    c = fcluster(linkage(pdist(M[:, some].T, "jaccard"), "ward"), GROUPS, "maxclust")
    for n in range(GROUPS):
        packs[f"near_{n + 2}"] = [kinds[i] for i in some[c == n + 1]]
    packs = {k: v for k, v in packs.items() if v}
    of = {k: n for n, l in packs.items() for k in l}
    use = np.column_stack([M[:, [kinds.index(k) for k in l]].any(1) for l in packs.values()])
    kb = np.array([sum(size[kinds.index(k)] for k in l) for l in packs.values()]) / 1e3
    lone = np.array([k not in of for k in kinds])
    print("files for the coarse forms:", np.percentile(M.sum(1), [10, 50, 90]), "->", np.percentile(use.sum(1) + M[:, lone].sum(1), [10, 50, 90]),
          " kB:", np.percentile(M @ size / 1e3, [10, 50, 90]).round(), "->", np.percentile(use @ kb + M[:, lone] @ size[lone] / 1e3, [10, 50, 90]).round())
    for (n, l), k in zip(packs.items(), kb):
        print(n, len(l), "kinds", round(k), "kB, needed at", f"{use[:, list(packs).index(n)].mean():.0%}", " ".join(l[:9]))
    if "--dry" in sys.argv:
        sys.exit()
    for n, l in packs.items():
        write(f"{n}.l1", [f"{k}.l1" for k in l])
    print("far", write("far.l2", [f"{k}.l2" for k in kinds if p[kinds.index(k)] > 0]))
    for f in (OUT / "lib").glob("near_*.l1.sfm"):
        if f.name.split(".")[0] not in packs:
            f.unlink()
    for k, e in cat.items():
        e.pop("near", None)
        if k in of:
            e["near"] = of[k]
    t = OUT / ".catalogue.tmp"
    t.write_text(json.dumps(cat, separators=(",", ":")))
    os.replace(t, OUT / "catalogue.json")

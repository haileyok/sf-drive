"""Brings trees built by trees_looks.py (folder WORK/props/trees/stage) into the game. Every file gets a new name with a piece of its hash, so nothing
that a running page or another worktree reads is ever changed, and what is there already is not written again. The entries go into a list of their
own, `trees.<hash>.json`, which src/props-dev/trees.ts names (TREE_FILES) and lays over manifest.json: page and files change in one step, with the commit.

  venv/bin/python blender/props/trees_publish.py tree_plane [tree_ficus ...] [--to folder] [--from folder] [--fresh]

Kinds that are not named are taken over from the list that TREE_FILES names now, unless --fresh. The new name is printed; put it into TREE_FILES.
Models are packed on the way (glbpack.py).
"""
import argparse
import hashlib
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import glbpack
import trees_outer
import trees_seams

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "public/assets/props"
STAGE = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive")) / "work/props/trees/stage"


def put(job):
    """packs one file and lays it down under its new name: (old name, new name, bytes)"""
    f, src, to, leaves = job
    data = (src / f).read_bytes()
    if f.endswith(".glb"):
        if not f.startswith("treefoot"):
            if f.endswith(".far.glb"):                               # LOD1 of all looks
                data = trees_outer.finish(data, lambda look: trees_outer.split((src / f"{look}.glb").read_bytes()),
                                          trees_outer.holes(src / leaves["color"], leaves["cutoff"]) if leaves else None)
            elif re.search(r"\.v\d+\.glb$", f):                     # LOD0 of one look
                data = trees_outer.split(data)
        data = trees_seams.mend(glbpack.pack(data))                  # no gap where the bark of two limbs meets
    return f, lay(data, to, f), len(data)


def lay(data, to, f):
    stem, end = f.rsplit(".", 1)
    name = f"{stem}.{hashlib.sha256(data).hexdigest()[:8]}.{end}"
    dst = to / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        t = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        t.write_bytes(data)
        os.replace(t, dst)                                           # nobody reads half a file
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kinds", nargs="+")
    p.add_argument("--to", type=Path, default=LIVE)
    p.add_argument("--from", dest="src", type=Path, default=STAGE)
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    F = {k: json.loads((a.src / f"{k}.json").read_text()) for k in a.kinds}
    files, leaves, maps = set(), {}, ("color", "normal", "orm", "coat")
    for k, f in F.items():
        leaves[f"{k}.far.glb"] = f["materials"].get(f"leaves_{k}")
        for e in f["kinds"].values():
            files |= {e["glb"]} | ({e["near"]} if "near" in e else set())
        for m in f["materials"].values():
            files |= {v for k, v in m.items() if k in maps and isinstance(v, str) and not v.startswith("#")}
    lost = [f for f in files if not (a.src / f).is_file()]
    assert not lost, f"not built: {lost}"
    with Pool(8) as pool:
        done = pool.map(put, [(f, a.src, a.to, leaves.get(f)) for f in sorted(files)], 1)
    name = {f: n for f, n, _ in done}
    d = {"kinds": {}, "looks": {}, "materials": {}}
    now = re.search(r'TREE_FILES = "([^"]+)"', (ROOT / "src/props-dev/trees.ts").read_text())
    if now and not a.fresh:
        d = json.loads((a.to / now[1]).read_text())
    for kind, f in F.items():
        for e in f["kinds"].values():
            e.update({k: name[e[k]] for k in ("glb", "near") if k in e})
        for m in f["materials"].values():
            m.update({k: name[m[k]] for k in maps if isinstance(m.get(k), str) and m[k] in name})
        d["kinds"] = {k: v for k, v in d["kinds"].items() if v.get("family") != kind} | f["kinds"]
        d["looks"].update(f["looks"])
        d["materials"].update(f["materials"])
    d["kinds"] = dict(sorted(d["kinds"].items()))
    new = lay(json.dumps(d, separators=(",", ":")).encode(), a.to, "trees.json")
    print(f"{len(files)} files, {sum(n for _, _, n in done) / 1e6:.1f} MB, {sum(len(f['kinds']) for f in F.values())} looks -> {a.to}\nTREE_FILES = \"{new}\"")


if __name__ == "__main__":
    main()

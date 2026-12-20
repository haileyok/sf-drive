"""Brings trees built by trees_looks.py (folder WORK/props/trees/stage) into the game: files first, then the manifest in one step, changing only the
entries of these kinds.

  venv/bin/python blender/props/trees_publish.py tree_plane [tree_ficus ...] [--to folder] [--from folder]

Models are packed on the way (glbpack.py).
"""
import argparse
import fcntl
import json
import os
import re
import shutil
from pathlib import Path

import glbpack
import trees_outer

LIVE = Path(__file__).resolve().parents[2] / "public/assets/props"
STAGE = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive")) / "work/props/trees/stage"


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if src.suffix == ".glb":
        data = src.read_bytes()
        if not src.name.startswith("treefoot"):
            if src.name.endswith(".far.glb"):                        # LOD1 of all looks
                data = trees_outer.finish(data, lambda look: trees_outer.split((src.parent / f"{look}.glb").read_bytes()))
            elif re.search(r"\.v\d+\.glb$", src.name):               # LOD0 of one look
                data = trees_outer.split(data)
        t.write_bytes(glbpack.pack(data))
    else:
        shutil.copyfile(src, t)
    os.replace(t, dst)                                               # nobody reads half a file; a link in a test folder is replaced, not followed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kinds", nargs="+")
    p.add_argument("--to", type=Path, default=LIVE)
    p.add_argument("--from", dest="src", type=Path, default=STAGE)
    a = p.parse_args()
    F = {k: json.loads((a.src / f"{k}.json").read_text()) for k in a.kinds}
    files = set()
    for f in F.values():
        for e in f["kinds"].values():
            files |= {e["glb"]} | ({e["near"]} if "near" in e else set())
        for m in f["materials"].values():
            files |= {v for k, v in m.items() if k in ("color", "normal", "orm", "coat") and isinstance(v, str) and not v.startswith("#")}
    lost = [f for f in files if not (a.src / f).is_file()]
    assert not lost, f"not built: {lost}"
    for f in sorted(files):
        put(a.src / f, a.to / f)
    m = a.to / "manifest.json"
    with open(m.with_name(".manifest.kit.lock"), "w") as lock:       # the lock of kit.manifest()
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(m.read_text())
        for kind, f in F.items():
            d["kinds"] = {k: v for k, v in d["kinds"].items() if v.get("family") != kind} | f["kinds"]
            d.setdefault("looks", {}).update(f["looks"])
            d.setdefault("materials", {}).update(f["materials"])
        d["kinds"] = dict(sorted(d["kinds"].items()))
        t = m.with_name(f".manifest.{os.getpid()}.tmp")
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, m)
    print(f"{len(files)} files, {sum((a.to / f).stat().st_size for f in files) / 1e6:.1f} MB, {sum(len(f['kinds']) for f in F.values())} looks -> {a.to}")


main()

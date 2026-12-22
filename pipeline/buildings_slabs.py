"""Slabs of the large houses (src/buildings/index.ts `pieces`): where each is cut, so that no slab has many more than 100k vertices with all its joinery.

  python buildings_slabs.py [--from slabs.json] [--write]

Without --from the cuts come from src/buildings/dev/slabs.ts on the building tiles of OUT (it builds every house that may be large, 12 at a time), and go to
WORK/slabs.json. With --write they go into the houses of the tiles as `slabs`, and out of all others. Run it last: whatever changes the fronts changes the cuts.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from buildings_doors import bundle
from common import OUT, REPO, WORK

PROCS = 12


def cuts(tiles=OUT / "buildings", root=REPO):
    """{tile: {house id: [ax, az, cut, ...]}}"""
    names = sorted(t.stem for t in tiles.glob("*_*.json"))
    js = bundle("slabs", root)
    run = [subprocess.Popen(["node", "--max-old-space-size=8000", str(js), str(tiles), *names[k::PROCS]], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
           for k in range(min(PROCS, len(names)))]
    out = {}
    for r in run:
        o, _ = r.communicate()
        if r.returncode:
            raise SystemExit(f"slabs.ts stopped with {r.returncode}")
        out.update(json.loads(o))
    (WORK / "slabs.json").write_text(json.dumps(out, separators=(",", ":"), sort_keys=True))
    return out


def write(found, tiles=OUT / "buildings"):
    """`slabs` in the houses of `found`, gone from all others; only tiles that change are written"""
    n = 0
    for t in sorted(tiles.glob("*_*.json")):
        d = json.loads(t.read_text())
        mine, change = found.get(t.stem, {}), False
        for b in d["buildings"]:
            was, now = b.pop("slabs", None), mine.get(b.get("id"))
            if now:
                b["slabs"] = now
                n += 1
            change |= was != now
        if change:
            tmp = t.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
            tmp.rename(t)
    print("houses in slabs now:", n)


def main():
    a = sys.argv[1:]
    found = json.loads(Path(a[a.index("--from") + 1]).read_text()) if "--from" in a else cuts()
    houses = [v for t in found.values() for v in t.values()]
    print(f"{len(houses)} large houses in {sum(len(v) - 2 for v in houses)} slabs, in {len(found)} tiles")
    if "--write" in a:
        write(found)


if __name__ == "__main__":
    main()

"""What is fixed to walls and stands on roofs: runs src/buildings/dev/fixtures.ts over all building tiles.

  python items_fixtures.py [tile ...]      -> WORK/fixtures.json {tile: [[kind, look, x, y, z, heading, scale], ...]}

Run after the buildings and whenever the item catalogue has grown, then items_place.py, which adds the rows to public/data/items.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import OUT, REPO, WORK

SHARDS = 14


def run(only=()):
    b = REPO / "node_modules/.sf-fixtures"          # in node_modules, so that the bundle finds its packages
    subprocess.run(["npx", "vite", "build", "--configLoader", "native", "--ssr", "src/buildings/dev/fixtures.ts", "--outDir", str(b), "--emptyOutDir", "--logLevel", "error"],
                   cwd=REPO, check=True, env=dict(os.environ, NODE_ENV="production"))
    cat = OUT.parent / "assets/items/catalogue.json"
    with tempfile.TemporaryDirectory(dir=WORK) as t:
        src = OUT / "buildings"
        if only:
            src = Path(t) / "in"
            src.mkdir()
            for k in only:
                (src / f"{k}.json").symlink_to(OUT / f"buildings/{k}.json")
        n = min(SHARDS, len(only) or SHARDS)
        jobs = [subprocess.Popen(["node", str(b / "fixtures.js"), str(src), str(cat), f"{t}/{i}.json", str(i), str(n)]) for i in range(n)]
        assert not any([j.wait() for j in jobs]), "a shard failed"
        rows = {}
        for i in range(n):
            rows.update(json.loads(Path(f"{t}/{i}.json").read_text()))
    f = WORK / "fixtures.json"
    if only and f.exists():
        rows = json.loads(f.read_text()) | rows
    f.write_text(json.dumps(rows, separators=(",", ":")))
    print("fixtures", sum(map(len, rows.values())), "in", len(rows), "tiles")


if __name__ == "__main__":
    run(sys.argv[1:])

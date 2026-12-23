"""The outlines of what the map's sites put on the road (more.py: road works, the debris boxes of scaffolds), in one small file for the
cars, so that they change lanes before them instead of driving through:

  python engine/export/sites.py [out.json]        # default work/items/sites.json

Each site is {tile, what, street, pieces, area, polygon: [[x, z], ...] in world metres, counter-clockwise seen from above, the hull of the
pieces' footprints with 30 cm round}. The sites stand all the time: no dates. Only the site's own tile is made, from GROUND's ground
part of it (the fine one if there is one, as items.py takes it) and the city's data, so the file is the same whichever items were made."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import items  # noqa: E402
import more  # noqa: E402


class Box:
    """(min, max) of the finest form of a look, as Export.box has it, without an Export"""
    def __init__(self):
        self.z, self.b = {}, {}

    def __call__(self, kind, look):
        key = (kind, int(look))
        if key not in self.b:
            if kind not in self.z:
                f = items.NEW_FORMS / f"{kind}.npz"
                self.z[kind] = np.load(f if f.exists() else items.SF / f"work/items/built/{kind}.npz", allow_pickle=True)
            z = self.z[kind]
            ps = [z[f"{look}.0.{p}.position"] for p in ("item", "item_cut", "glow") if f"{look}.0.{p}.position" in z.files and len(z[f"{look}.0.{p}.position"])]
            P = np.concatenate(ps).astype(np.float64) if ps else np.zeros((1, 3))
            self.b[key] = (P.min(0), P.max(0))
        return self.b[key]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else items.SF / "work/items/sites.json"
    cat = json.loads((items.LIB_NOW / "catalogue.json").read_text())
    box = Box()
    sites, plan = [], more.site_plan()
    t0 = time.time()
    for tile, (what, _) in sorted(plan.items()):
        G0 = items.ground_cells(tile)
        mo = more.More(tile, "fine", cat, box, items.ground_part, G0, items.SET_IN)
        got = mo.sites_only()
        src = items.ground_part(tile, "ground.bin") or items.ground_part(tile, "ground.pak")
        made = next((k for k in mo.n if k.startswith("site: ") and k[6:].split(" ")[0] in ("crane", "scaffold", "road")), "none")
        print(f"{tile}: planned {what}, {made}; {'%d pieces on the road, %.0f m2' % (got['pieces'], got['area']) if got else 'nothing on the road'}"
              f" (ground: {src.parent.parent.name if src else 'none'})", flush=True)
        if got:
            got["ground"] = src.parent.parent.name if src else None
            sites.append(got)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(version=more.VERSION, made=time.strftime("%Y-%m-%d %H:%M"), frame="world x east, z north, metres",
                                   sites=sites), indent=1))
    os.replace(tmp, out)
    print(f"{len(sites)} sites on the road -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

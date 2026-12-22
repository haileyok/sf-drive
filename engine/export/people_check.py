"""Checks the written part `people` against the other parts as the engine draws them:  venv/bin/python engine/export/people_check.py [part folder]
For every person: triangles of the houses that pass through the body (slices at five heights), what of round7's props and items the body is in,
and how far the soles are from the ground (the ground part's own triangles, where it has been written, else round7's tiles)."""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import people_world as world  # noqa: E402

ROOT = Path.home() / "scratch-ref/sf-drive/engine/parts"
ORIGIN = np.array([830.0, 0.0, 2135.0])


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "people"
    j = json.loads((folder / "part.json").read_text())
    raw = (folder / j["bin"]).read_bytes()
    ground = world.Ground()
    things = world.Things(ground)
    built = world.Built(("houses",))
    bad = 0
    for inst in j["instances"]:
        me = j["meshes"][inst["mesh"]]
        M = np.array(inst["m"], float).reshape(3, 4)
        p = np.frombuffer(raw, "<f4", me["verts"] * 3, me["pos"]).reshape(-1, 3).astype(float) @ M[:, :3].T + M[:, 3] + ORIGIN
        if me["name"].startswith("coupe "):
            if me["name"].endswith(".l0") and ".wheel" not in me["name"] and ".door" not in me["name"] and ".steer" not in me["name"]:
                inside = sorted({h if isinstance(h, str) else h[0] for h in things.hits(p[::5], skip=("the coupe",))})
                houses = built.hits(p[::3], p[:, 1].min())
                print(f"{'ok ' if not inside and not houses else 'BAD'} the coupe{'':34s} houses {houses:3d}  in {','.join(inside) or '-'}")
                bad += bool(inside or houses)
            continue
        if me["name"].startswith(("the player's hair", "the café woman's hair")) or me["name"].endswith("'s head"):
            continue                                           # hair, and a near person's head, go with their body, which is checked
        feet = p[:, 1].min()
        low = p[p[:, 1] < feet + .02]
        g = ground.at(low[:, 0], low[:, 2])
        gap = low[:, 1] - g
        houses = built.hits(p[::2], feet)
        sitting = me["name"].startswith(("sitting", "the café woman"))       # on a chair, at a table: people_cafe.py checks her against their shapes
        inside = [] if sitting else sorted({h if isinstance(h, str) else h[0] for h in things.hits(p[::3][p[::3, 1] < feet + 2.2], skip=("her", "the coupe"))})
        ok = houses == 0 and not inside and (sitting or (np.nanmin(gap) > -.01 and np.nanmin(gap) < .01))
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {me['name'][:44]:44s} houses {houses:3d}  in {','.join(inside) or '-':24s} soles {np.nanmin(gap):+.3f} .. {np.nanmax(gap):+.3f} m")
    print(f"{sum(not j['meshes'][i['mesh']]['name'].startswith(('coupe ', "the player's hair", "the café woman's hair")) and not j['meshes'][i['mesh']]['name'].endswith("'s head") for i in j['instances'])} people and the coupe, {bad} with something wrong")


if __name__ == "__main__":
    main()

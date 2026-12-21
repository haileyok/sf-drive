"""floating.py [--write]: what stands more than half a metre above the drawn ground, with no deck under it, stands at the edge of a wall: it steps aside to where the
ground has its height (trees up to 5 m, others 3 m), or comes down if there is none. Its signs, the heads of
traffic lights and the light of lamps go with it (wires don't: wires.py). Before yards.py."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, shapely
from common import OUT, TILE
from streets_walls import surface
import ground_decks
fp, at, do, lift, lamp = ground_decks.footprint(), [], {}, [], []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_"))
    at += [(f, k, n, q, q[0] + i * TILE, q[2] + j * TILE) for k, rows in json.loads(f.read_text()).items() if k != "cable_car" for n, q in enumerate(rows)]
hang = [k for k, v in enumerate(at) if v[1] in ("sign", "street_blade")]
c = np.array([v[4:] for v in at]); up = np.array([v[3][1] for v in at]) - surface(OUT, c); H = c[hang]
box = np.array([(0, 0), (.45, 0), (-.45, 0), (0, .45), (0, -.45)])
for k in np.flatnonzero((up > .5) & ~shapely.intersects_xy(fp, c[:, 0], c[:, 1])):
    f, a, n, q = at[k][:4]
    if a in ("sign", "street_blade"): continue
    far = 5. if a.startswith(("tree_", "palm_")) else 3.
    r = np.arange(.25, far + .01, .25); w = np.arange(24) * np.pi / 12
    o = np.array([(d * np.cos(e), d * np.sin(e)) for d in r for e in w]); y = surface(OUT, (c[k] + o[:, None] + box).reshape(-1, 2)).reshape(-1, 5)
    ok = np.flatnonzero((np.abs(y[:, 0] - q[1]) < 1.4) & (np.ptp(y, axis=1) < .5)); ok = ok[np.argsort(np.hypot(*o[ok].T) + np.abs(y[ok, 0] - q[1]))]
    s, h = (o[ok[0]], float(y[ok[0], 0])) if len(ok) else (np.zeros(2), q[1] - float(up[k]))
    print(f"{a:20s}", c[k].round(1), f"{up[k]:.2f} m above the ground:", f"steps {np.hypot(*s):.2f} m aside, {h - q[1]:+.2f} m" if len(ok) else "comes down")
    if a.startswith("signal_"): lift.append((*c[k], float(s[0]), h - q[1], float(s[1]), .8))
    if a.startswith("lamp_"): lamp.append((*c[k], float(s[0]), h - q[1], float(s[1]), 3.6))
    for m in [k, *(hang[t] for t in np.flatnonzero(np.hypot(*(H - c[k]).T) < .7) if not a.startswith(("tree", "palm", "bin", "hyd")))]:
        g, b, n2, p = at[m][:4]; do.setdefault(g, []).append((b, n2, round(p[0] + float(s[0]), 2), round(p[1] + h - q[1], 2), round(p[2] + float(s[1]), 2)))
        if m != k: print("     and its", b)
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink()
    for f, v in do.items():
        T = json.loads(f.read_text())
        for a, n, x, y, z in v: T[a][n][:3] = [x, y, z]
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(T, separators=(",", ":"))); os.replace(t, f)
    # the lights on them: heads of the traffic lights, and where lamps.bin has the lenses (their light on the ground, nightlight.py, stays)
    f = OUT / "signals.json"; S = json.loads(f.read_text()); L = np.fromfile(OUT / "lamps.bin", "<f4").reshape(-1, 4)
    for x, z, dx, dy, dz, r in lift:
        for q in S["heads"]:
            if q["mount"] == "pole" and np.hypot(q["x"] - x, q["z"] - z) < r: q["x"], q["y"], q["z"] = round(q["x"] + dx, 2), round(q["y"] + dy, 2), round(q["z"] + dz, 2)
    for x, z, dx, dy, dz, r in lamp: L[np.hypot(L[:, 0] - x, L[:, 2] - z) < r, :3] += np.float32([dx, dy, dz])
    for f, b in ((f, json.dumps(S, separators=(",", ":")).encode()), (OUT / "lamps.bin", L.tobytes())): t = f.with_suffix(".tmp"); t.write_bytes(b); os.replace(t, f)

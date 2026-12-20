"""The far form of a plant: its own photographs."""
import json
import math
from pathlib import Path

import numpy as np

FAR = Path.home() / "scratch-ref/sf-drive/work/items/far"


def photos(name):
    f = FAR / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def distant(k, q):
    """q: what farpics.py says of this look. The photographs hang on eight sheets that stand in one another: two from the front, two from the side, one of each half way round, and two seen from
    above. The normals at the corners lie in the sheet and point away from its middle: between them they say how far out one is, and items.ts makes the round body from that, for the side
    that is looked at. The outline is ragged wherever one looks from. A plant one looks through needs only five"""
    from itemkit import TAU, Mat
    B, H, away = q["box"], q["h"], np.append(np.asarray(k.cache.get("shift", np.zeros(3)))[:2], 0)
    half, sheets, corners = [B[1][2] / 2, B[0][2] / 2], [], ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for v in (0, 1):
        x0, _, w, h = B[v]
        for turn, off, big in ((0, 0, 1), (TAU / 8, 0, 1)) if q["open"] else ((0, -.24, .96), (0, .24, .96), (TAU / 8, 0, .97)):
            a = turn + v * TAU / 4
            a, b = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]) * off * half[v]
            sheets.append((v, [a * s + np.array([0, 0, t]) for s, t in corners], [a * x0 * big + b, a * (x0 + w) * big + b, a * (x0 + w) * big + b + [0, 0, h * big], a * x0 * big + b + [0, 0, h * big]]))
    x0, y0, w, h = B[2]
    for z, big in ((.5, 1),) if q["open"] else ((.33, .94), (.66, .80)):
        sheets.append((2, [np.array([s, t, 0]) for s, t in corners], [np.array([x * big, y * big, H * z]) for x, y in ((x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h))]))
    for v in range(3):
        m = Mat(label=f"far_{k.name}_{k.n}_{v}", rough=.9, wear=0, dirt=0, var=.05, dust=0, cut=True)
        for i, out, V in sheets:
            if i == v:
                with k.rounded(lambda _, out=out: np.array(out, float), 1.0):
                    k.add(np.array(V) - away, np.array([[0, 1, 2, 3]]), m, np.array([(0, 0), (1, 0), (1, 1), (0, 1.0)]), sharp=180, solid=False)

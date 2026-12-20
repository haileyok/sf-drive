"""Paint on walls: paint.py draws it (tags, throw-ups, pieces, stencils, painted-over patches, murals), here it gets its place in space and its surface.

After a change in paint.py: venv/bin/python -I blender/items/paint.py, then build.py --pack paint.
The origin is the middle of the work, on the wall; `mount` is the height of the middle over the pavement. Placed by src/buildings/dev/fixtures.ts.
"""
import zlib

import numpy as np

from itemkit import LAYER, OUT, enc, kind, vnoise

F = OUT / "paint.npz"
D = np.load(F) if F.exists() else None
OFF = ((.004, .004), (.012, .007), (.03, .015))         # metres before the wall, front and rear plane, by form: farther away the depth buffer is coarser


def paint(name, looks, mount, rough, dirt, places, var=.1, fade=0.0):
    def fn(n, form):
        X, C, Z = (D[f"{name}.{n}.{form}.{k}"].astype(float) for k in "xcz")
        sd = zlib.crc32(f"{name}{n}".encode()) % 9973
        P = np.column_stack([X, np.zeros(len(X))])
        C = C * (1 + var * (vnoise(P, .7, sd, 3) - .5) * 2)[:, None]
        if fade:                                        # the sun has been at it
            f = fade * (.5 + vnoise(P + 40, 1.9, sd, 2))[:, None]
            C = C * (1 - f) + (C.mean(1, keepdims=True) * .6 + C * .4 + .05) * f
        soil = np.clip(dirt * (.35 + .9 * vnoise(P + 9, .5, sd, 3)) + .5 * dirt * np.exp(-(X[:, 1] - X[:, 1].min()) / .25), 0, .6)
        a = np.column_stack([np.rint(np.clip(enc(C), 0, 1) * 255), np.full(len(X), 255)]).astype(np.uint8)
        s = np.column_stack([np.full(len(X), LAYER["plastic_grain"]), np.zeros(len(X)), np.full(len(X), round(rough * 255)), np.rint(128 + soil * 127)]).astype(np.uint8)
        pos = np.column_stack([-X[:, 0], X[:, 1], np.where(Z > 0, OFF[form][1], OFF[form][0])])
        _, first, inv = np.unique(np.column_stack([np.rint(pos * 1e4), a, s]).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        t = inv.ravel().reshape(-1, 3)
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        nor = np.tile(np.array([0, 0, 127], np.int8), (len(first), 1))
        return [("item", dict(position=pos[first].astype(np.float32), normal=nor, uv=X[first].astype(np.float32), itint=a[first], isurf=s[first], index=t.astype(np.uint32)))]
    kind(name, looks=looks, places=places, group="paint", mount=mount, plain=True)(fn)


paint("tag_marker", 10, (1.15, 1.65), .45, .15, {"wall_low": 2})
paint("tag_spray", 12, (1.15, 1.6), .6, .2, {"wall_low": 2})
paint("throwup", 10, (1.2, 1.5), .55, .2, {"wall_low": 1})
paint("piece", 6, (1.55, 1.7), .55, .15, {"wall_low": .3})
paint("buff_patch", 12, (.95, 1.5), .75, .3, {"wall_low": 2})
paint("stencil", 10, (.7, 1.6), .6, .2, {"wall_low": 1})
paint("mural_wide", 11, (1.85, 2.2), .7, .15, {"wall_low": .3}, fade=.12)
paint("mural_small", 11, (1.5, 1.9), .7, .15, {"wall_low": .3}, fade=.12)
paint("mural_tall", 11, (2.7, 3.1), .7, .15, {"wall_low": .3}, fade=.12)

"""Blender, CPU: 101 California for the engine. The script's own tower (blender/landmarks/california_101.py): the stair of 72 teeth round the
cylinder with its notch, the aluminium bands and granite corners, here with grey glass from band to band and open office floors behind it on
every floor (lm_offices.py), the plate following the teeth of each set-back. The glass drum of the lobby under the tower the same way.

Floors: carpet just over the foot of each band (the band is the sill, 0.82 m), ceiling just under the next band."""
import math
import random
import zlib

import california_101 as CB
import landmarks_engine as LE
import lm_offices as OF

H = lambda *x: zlib.crc32(repr(x).encode())


def build(B):
    LE.engine_mode()
    M = OF.mats()
    G = OF.glass("lme_glass_101", (.42, .45, .47))
    CB.M = OF.Proxy(CB.M, ("tower_windows",), G)
    CB.HALL.mat = LE.pane
    with OF.blinds(G, .3, 101):
        CB.build(B)
    nf = round((CB.ROOF - CB.SOF) / CB.FL)
    zs = [CB.SOF + (CB.ROOF - CB.SOF) * i / nf for i in range(nf + 1)]
    core = (CB.CX - 8.5, CB.CY - 8.5, CB.CX + 8.5, CB.CY + 8.5)
    for (z0, R), (z1, _) in zip(CB.LEV, CB.LEV[1:]):
        ring = OF.inset(OF.clean(CB.outline(R), .25), .3)
        for f in range(nf):
            if not (z0 - 1 < zs[f] < z1 - 1):
                continue
            za, zb = max(zs[f], z0), zs[f + 1]
            OF.plate(B, M, ring, core, za + .02, zb - .04, random.Random(H("101", f)), ("101", f))
    ring = [(CB.CX + 21.9 * math.cos(2 * math.pi * (i + .5) / 36), CB.CY + 21.9 * math.sin(2 * math.pi * (i + .5) / 36)) for i in range(36)]
    OF.lobby(B, M, ring, core, .02, CB.SOF - .15, random.Random(101), "101")

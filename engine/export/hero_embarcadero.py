"""Blender, CPU: the towers of Embarcadero Center for the engine. The script's own block (blender/landmarks/embarcadero.py): the slabs side by
side with their grooved precast piers and bands, here with bronze-tinted glass in the windows and open office floors behind it on every floor
(lm_offices.py), the plate the outline of the slabs that still stand at that floor (embarcadero.section), with a core where the plate is deep
enough. The shops and lobbies of the podium keep the script's windows.

Floors: carpet just over the floor line of each storey (the band is the sill, 0.82 m), ceiling just over the head of the window."""
import random
import zlib

import embarcadero as E
import landmarks_engine as LE
import lm_offices as OF

H = lambda *x: zlib.crc32(repr(x).encode())


def core_of(ring):
    """a core in the middle of the plate where it is deep enough, else none"""
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    hx, hy = min(8.0, (max(xs) - min(xs)) / 2 - 8), min(4.5, (max(ys) - min(ys)) / 2 - 4.5)
    if hx < 2 or hy < 1.5 or not all(OF.inside(ring, x, y) for x in (cx - hx, cx + hx) for y in (cy - hy, cy + hy)):
        return None
    return cx - hx, cy - hy, cx + hx, cy + hy


def block(B, D):
    LE.engine_mode(windows=False)
    M = OF.mats()
    G = OF.glass("lme_glass_ec", (.36, .33, .29))
    E.M = OF.Proxy(E.M, ("tower_windows",), G)
    with OF.blinds(G, .35, D["seed"]):
        E.block(B, D)
    rows = D["rows"]
    for k in range(max(r[4] for r in rows)):
        P = E.section(rows, k)
        if len(P) < 3:
            continue
        ring = OF.inset(P, .55)
        z = E.Z0 + E.FL * k
        OF.plate(B, M, ring, core_of(ring), z + .03, z + E.FL - .45, random.Random(H(D["name"], k)), (D["name"], k), deep=4.6, zones=4)

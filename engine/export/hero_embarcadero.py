"""Blender, CPU: the towers of Embarcadero Center for the engine. The script's own block (blender/landmarks/embarcadero.py): the slabs side by
side with their grooved precast piers and bands, here with bronze-tinted glass in the windows and open office floors behind it on the four lowest floors
over the promenade (lm_offices.py), the plate the outline of the slabs that still stand at that floor (embarcadero.section), with a core where the
plate is deep enough. Higher up (nobody looks into an office that high from the street) an opaque skin 0.3 m behind the glass, its floors lit on
the hours of BUILDINGS' offices (lm_skin). The shops and lobbies of the podium keep the script's windows.

Floors: carpet just over the floor line of each storey (the band is the sill, 0.82 m), ceiling just over the head of the window."""
import random
import zlib

import embarcadero as E
import landmarks_engine as LE
import lm_offices as OF
import lm_skin as SK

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
    top = max(r[4] for r in rows)
    for k in range(min(LOW, top)):
        P = E.section(rows, k)
        if len(P) < 3:
            continue
        ring = OF.inset(P, .55)
        z = E.Z0 + E.FL * k
        OF.plate(B, M, ring, core_of(ring), z + .03, z + E.FL - .45, random.Random(H(D["name"], k)), (D["name"], k), deep=4.6, zones=4)
    skin(B, D["name"], rows, top)


LOW = 4                 # floors over the promenade with offices behind the glass, the skin above


def skin_ring(rows, k):
    """the skin's line at floor k: the slabs' outline without the slots between them (their walls are precast), 0.3 m behind the glass: the
    glass 0.40 m in from the faces, the long faces where one slab stands out past the next 0.34 m back from the line of the slabs' sides"""
    A = [r for r in rows if r[4] > k]
    if not A:
        return []
    P = OF.clean(E.section(rows, k, gap=0, deep=0))
    P = SK.ccw([tuple(p) for p in P])
    y0, y1 = min(r[0] for r in A), max(r[1] for r in A)
    n = len(P)
    ds = []
    for i in range(n):
        (xa, ya), (xb, yb) = P[i], P[(i + 1) % n]
        inner = abs(ya - yb) < .01 and min(abs(ya - y0), abs(ya - y1)) > .01
        ds.append(.40 + SK.GAP + (.34 if inner else 0))
    return SK.inset_edges(P, ds)


def skin(B, key, rows, top):
    floors = []
    for k in range(LOW, top):
        R = skin_ring(rows, k)
        if len(R) < 3:
            break
        z = E.Z0 + E.FL * k
        changed_below = k == LOW or not SK._same(SK.ccw(skin_ring(rows, k - 1)), SK.ccw(R))
        nxt = skin_ring(rows, k + 1)
        changed_above = len(nxt) < 3 or not SK._same(SK.ccw(nxt), SK.ccw(R))
        z0 = z if changed_below and k > LOW else z + .82
        z1 = z + E.FL - .05 if changed_above else z + E.FL + .82
        floors.append((z0, z + E.FL - .50, z1, lambda _z, R=R: R, None, k))
    SK.skin(B, key, floors)

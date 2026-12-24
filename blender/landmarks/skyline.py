"""Fronts and crowns of the downtown towers that make the skyline from Twin Peaks and Corona Heights, for blocks.py's scripts.

Each tower script: `D = block(name)` (blocks_data.json, from blocks_survey.py), `PARTS = layered(D, ...)` with names of its levels, a `front`
that picks one of the kinds below for each level, a `top`, then `tower_main(...)`. The kinds:
glass     a curtain wall: lites in an aluminium grid, an opaque band at each floor (tinted glass or frit)
frame     a grid of concrete (or precast) piers and spandrels standing out, the glass set back in it
piers     stone piers running up the whole height with the windows and dark spandrels between them (345 California, 50 Fremont)
ribbons   bands of cladding and of glass, floor by floor (the Marriott's)
xbrace    curtain wall behind a lattice of diagonal steel (One Maritime Plaza)
On the street every tower stands on a lobby floor of glass between stone piers with a canopy (blocks.store)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa

TOWER_HALL = OFFICE                                    # the blocks' offices behind the glass (one material for all)
RAIN = col("#55524c")


def is_plant(z0, z1):
    """a wall of the top's plant that stands on a lower roof (not the whole height of the tower)"""
    return z1 - z0 < 12.0


ENTRY = {}                                     # the tower's main door: model point and outward normal of its side, the number over it
DOORGLASS = lambda: plain("skyline_door_glass", "#ffffff", .05, 0, double=True)
STEEL = lambda: plain("skyline_steel", "#c2c5c6", .28, 1.0)
SHRUB = lambda: plain("skyline_shrub", "#4a5f3b", .95, 0)
SOIL = lambda: plain("skyline_soil", "#3b3027", 1.0, 0)


def entry(D, facing, text):
    """the main door in the middle of the side of the outline that looks most nearly `facing` (world x east, z north), longer sides preferred;
    `text` goes over it in steel letters (the building's number and street, never a firm's name)"""
    r = D.ring
    best = None
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L < 9:
            continue
        t = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        n = (t[1], -t[0])
        sc = (-n[0] * facing[0] - n[1] * facing[1]) * (1 + min(L, 40) / 40)
        if best is None or sc > best[0]:
            best = (sc, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), n)
    ENTRY.update(p=best[1], n=best[2], text=text)


def door(B, w, u, z0, text):
    """a revolving door in a glass drum standing out from the front, a steel canopy over it with the number on its edge"""
    c = w.P(u, z0, 1.55)
    r, seg = 1.4, 20 if B.fine else 10
    with B.paint((1, 1, 1), 0):
        B.cyl((c[0], c[1], z0 + .03), (c[0], c[1], z0 + 2.55), r, None, DOORGLASS(), seg)
        with B.put(c[0], c[1], angle=math.degrees(math.atan2(w.t.y, w.t.x)) + 20):
            for k in range(4):
                with B.put(angle=90 * k):
                    B.box((r / 2, 0, z0 + 1.3), (r - .12, .025, 2.45), DOORGLASS(), 0)
    with B.paint(col("#b9bcbd"), .02):
        B.cyl((c[0], c[1], z0 + 1.0), (c[0], c[1], z0 + 2.55), .05, None, STEEL(), 8)
        B.cyl((c[0], c[1], z0), (c[0], c[1], z0 + .04), r + .08, None, STEEL(), seg, cap1=True)
        B.cyl((c[0], c[1], z0 + 2.55), (c[0], c[1], z0 + 2.85), r + .08, None, STEEL(), seg, cap0=True, cap1=True)
        w.slab(u - 3.4, u + 3.4, z0 + 3.9, z0 + 4.25, 0.0, 3.3, STEEL(), "FTBLR")              # canopy
        for e in (-3.2, 3.2):
            B.cyl(w.P(u + e, z0 + 4.25, 3.15), w.P(u + e * .6, z0 + 6.0, .1), .03, None, STEEL(), 6)   # its tie rods
    if text:
        h = .32
        wd = min(6.2, len(text) * h * .78)
        with B.paint(col("#d6d8d8"), 0):
            letters(B, w, text, u - wd / 2, z0 + 3.96, h, 3.3, 3.34, STEEL(), STEEL(), width=wd, stroke=.16)


def planters(B, w, z0, skip=()):
    """granite planters with clipped shrubs along a long street side, clear of the door"""
    n = int((w.L - 4) // 9)
    for k in range(n):
        u = 2 + (w.L - 4) * (k + .5) / n
        if any(abs(u - q) < 4.5 for q in skip):
            continue
        with B.paint(col("#9c968e"), .04):
            w.slab(u - 1.2, u + 1.2, z0, z0 + .62, 1.0, 2.2, M.granite, "FTLR")
        with B.paint((1, 1, 1), .05):
            w.slab(u - 1.08, u + 1.08, z0 + .5, z0 + .58, 1.12, 2.08, SOIL(), "T")
        with B.paint((1, 1, 1), .12):
            for j, e in enumerate((-.6, 0, .6)):
                q = w.P(u + e, z0 + .9, 1.6)
                B.sphere(q, .48 - .06 * (j % 2), SHRUB(), 7 if B.fine else 5, 3, sz=.8, z0=-.2)


def lobby(B, w, z0, z1, street, shop, tint, bay=7.5):
    """the lobby floor on the street, with the main door on its side, planters along the long sides; returns where the tower's front begins"""
    if street and z1 - z0 > shop + 6 and w.L > 4:
        store(B, w, 0, w.L, z0, z0 + .25 + shop, bay=bay, tint=tint)
        doors = []
        if ENTRY:
            p, n = ENTRY["p"], ENTRY["n"]
            if w.n.x * n[0] + w.n.y * n[1] > .95 and abs((p[0] - w.a.x) * w.n.x + (p[1] - w.a.y) * w.n.y) < 2.5:
                u = (p[0] - w.a.x) * w.t.x + (p[1] - w.a.y) * w.t.y
                if 4 < u < w.L - 4:
                    door(B, w, u, z0 + .25, ENTRY["text"])
                    doors.append(u)
        if w.L > 14:
            planters(B, w, z0 + .25, doors)
        return z0 + .25 + shop
    return z0


def glass(B, w, z0, z1, street=False, mull=1.5, storey=4.0, frame=col("#b4b8ba"), band=raw("#3a4347"), span=1.0, deep=.16, shop=7.0, base=col("#77736d"), sub=1):
    z0 = lobby(B, w, z0, z1, street, shop, base)
    if w.L < 1.2 or z1 - z0 < 2:
        with B.paint(band, 0):
            w.rect(0, w.L, z0, z1, SPAN(), 0.0)
        return
    curtain(B, w, 0, w.L, z0, z1, mull=mull, storey=storey, tint=frame, hall=TOWER_HALL, span=span, deep=deep, glass_tint=band, sub=sub)


def frame(B, w, z0, z1, street=False, bay=1.6, storey=3.4, win=(1.25, 2.3), tint=col("#d8d6d0"), mat=None, shop=6.5, base=col("#77736d"), deep=.32):
    """a grid standing out: piers the whole height, a band at each floor a little behind their faces, the glass set back `deep` between them"""
    z0 = lobby(B, w, z0, z1, street, shop, base)
    mat = mat or M.smooth
    L = w.L
    if L < 2.2 or z1 - z0 < 3:
        with B.paint(tint, .03):
            w.rect(0, L, z0, z1, mat, 0.0)
        return
    n = max(1, round(L / bay))
    p = L / n
    pw = max(.12, p - win[0])
    zs = floors(z0 + .5, z1 - .6, storey)
    sh = max(.15, (zs[1] - zs[0]) - win[1])
    t, B.tint = B.tint, (1, 1, 1)
    for j in range(n):
        a, b = p * j + pw / 2, p * (j + 1) - pw / 2
        for c in zs[:-1]:
            TOWER_HALL.pane(B, w, a, b, c + sh, c + sh + win[1], -deep, (int(c), j // 3), (a + b) / 2, c + sh)
    B.tint = t
    with B.paint(raw("#4a4c4c"), 0):
        for c in zs[:-1]:                                # sills and the frames' heads, dark, at the glass
            w.slab(0, L, c + sh - .04, c + sh + .04, -deep, -deep + .06, M.metal, "FT")
    with B.paint(tint, .03):
        w.rect(0, L, z0, zs[0], mat, 0.0)
        w.rect(0, L, zs[-1], z1, mat, 0.0)
        for c in zs[:-1]:
            w.slab(0, L, c, c + sh, -deep, -.03, mat, "FTB")
        for j in range(n + 1):
            u = min(L - pw / 2, max(pw / 2, p * j))
            w.slab(u - pw / 2, u + pw / 2, z0, z1, -deep, 0.0, mat, "FLR")
        w.slab(0, L, z1 - .6, z1, 0.0, .12, mat, "FTB")
    with B.paint(RAIN, .1):                          # streaks down from the top's edge
        w.rect(0, L, z1 - min(9.0, (z1 - z0) * .2), z1, M.stucco_rain, .004)


def piers(B, w, z0, z1, street=False, pier=(1.0, .45), bay=3.0, storey=3.9, tint=col("#b9a9a0"), spandrel=raw("#2f3335"), mat=None, shop=7.5, base=col("#6f6862")):
    """piers standing out the whole height, between them glass and dark spandrels set back"""
    z0 = lobby(B, w, z0, z1, street, shop, base)
    mat = mat or M.granite
    L = w.L
    n = max(1, round(L / bay))
    p = L / n
    if L < pier[0] + .5 or z1 - z0 < 3:                 # too narrow for a window between two piers
        with B.paint(tint, .03):
            w.rect(0, L, z0, z1, mat, 0.0)
        return
    zs = floors(z0, z1 - .8, storey)
    t, B.tint = B.tint, (1, 1, 1)
    for j in range(n):
        a, b = p * j + pier[0] / 2, p * (j + 1) - pier[0] / 2
        for k, (c, d) in enumerate(zip(zs, zs[1:])):
            TOWER_HALL.pane(B, w, a, b, c + 1.0, d, -.25, (int(c), j // 3), (a + b) / 2, c + 1.0)
    B.tint = t
    with B.paint(spandrel, 0):
        for j in range(n):
            a, b = p * j + pier[0] / 2, p * (j + 1) - pier[0] / 2
            for c in zs[:-1]:
                w.rect(a, b, c, c + 1.0, SPAN(), -.25)
            w.reveal(a, b, z0, zs[-1], 0.0, -.25, mat, "LR")
    with B.paint(tint, .03):
        for j in range(n + 1):
            u = min(L - pier[0] / 2, max(pier[0] / 2, p * j))
            w.slab(u - pier[0] / 2, u + pier[0] / 2, z0, z1, 0.0, pier[1], mat, "FLRT")
        w.rect(0, L, zs[-1], z1, mat, 0.0)
        w.slab(0, L, z1 - .8, z1, 0.0, .2, mat, "FTB")
    with B.paint(RAIN, .1):
        for j in range(n + 1):
            u = min(L - pier[0] / 2, max(pier[0] / 2, p * j))
            w.rect(u - pier[0] / 2, u + pier[0] / 2, z1 - min(14.0, (z1 - z0) * .25), z1 - .8, M.stucco_rain, pier[1] + .004)


def ribbons(B, w, z0, z1, street=False, storey=3.6, glass_h=1.5, tint=col("#c9c9c4"), shop=7.0, base=col("#6f6a64"), du=3.0, pw=1.5):
    """a band of cladding and a ribbon of glass set back to each floor; with no glass (glass_h near 0) the louvres of a plant floor"""
    z0 = lobby(B, w, z0, z1, street, shop, base)
    L = w.L
    zs = floors(z0, z1, storey)
    if L < 2 or z1 - z0 < 1:
        return
    if glass_h < .05 or zs[1] - zs[0] < glass_h + .6:
        with B.paint(raw("#2c2e2f"), 0):
            w.rect(0, L, z0, z1, M.metal, -.12)
        with B.paint(tint, .03):
            for z in np.arange(z0 + .15, z1 - .1, .45):
                w.slab(0, L, z, z + .08, -.12, .02, M.alu, "FTB")
            w.slab(0, L, z1 - .3, z1, -.12, .06, M.alu, "FTB")
        return
    n = max(1, round(L / pw))
    p = L / n
    rib = [(c + (d - c - glass_h) * .55, c + (d - c - glass_h) * .55 + glass_h) for c, d in zip(zs, zs[1:])]
    t, B.tint = B.tint, (1, 1, 1)
    for g0, g1 in rib:
        for j in range(n):
            TOWER_HALL.pane(B, w, p * j, p * (j + 1), g0, g1, -.15, (int(g0), j // 4), p * (j + .5), g0)
    B.tint = t
    with B.paint(raw("#34383a"), 0):
        for g0, g1 in rib:
            for j in range(1, n):
                w.rect(p * j - .03, p * j + .03, g0, g1, M.metal, -.14)
    with B.paint(tint, .04):
        edges = [z0] + [v for r in rib for v in r] + [z1]
        for c, d in zip(edges[0::2], edges[1::2]):
            k = max(1, round(L / du))                       # the cladding in panels, a hairline joint between them
            for i in range(k):
                w.rect(L * i / k + (.006 if i else 0), L * (i + 1) / k - (.006 if i < k - 1 else 0), c, d, M.alu, 0.0)
        for g0, g1 in rib:
            w.reveal(0, L, g0, g1, 0.0, -.15, M.alu, "TB")
    with B.paint(raw("#2a2c2d"), 0):
        for c, d in zip(edges[0::2], edges[1::2]):
            w.rect(0, L, c, d, M.metal, -.03)               # behind the joints


def xbrace(B, w, z0, z1, street=False, cols=3, rise=11.6, steel=col("#4a4642"), **k):
    """the curtain wall and, a metre out, a lattice of diagonal members meeting at the corners and every `rise` metres"""
    zb = lobby(B, w, z0, z1, street, 7.0, col("#5f5a55"))
    glass(B, w, zb, z1, False, mull=1.5, storey=3.9, frame=col("#5b5752"), band=raw("#2b2d2e"), span=1.05)
    L = w.L
    if L < 8:
        return
    n = max(1, round((z1 - zb) / rise))
    h = (z1 - zb) / n
    p = L / cols
    with B.paint(steel, .03):
        for i in range(cols):
            for j in range(n):
                a, b, c, d = p * i, p * (i + 1), zb + h * j, zb + h * (j + 1)
                for (u0, v0), (u1, v1) in (((a, c), (b, d)), ((b, c), (a, d))):
                    beam(B, w, u0, v0, u1, v1, .55, .9, 1.25)
        for i in range(cols + 1):                    # the columns at the lattice's nodes
            u = min(L - .35, max(.35, p * i))
            w.slab(u - .35, u + .35, zb, z1, .9, 1.4, M.metal, "FLR")
        for j in range(n + 1):
            z = zb + h * j
            w.slab(0, L, z - .3, z + .3, .9, 1.35, M.metal, "FTB")


def beam(B, w, u0, v0, u1, v1, wd, d0, d1):
    """a straight member in front of the wall, from (u0, v0) to (u1, v1), `wd` wide, between depths d0 and d1"""
    du, dv = u1 - u0, v1 - v0
    L = math.hypot(du, dv)
    nu, nv = -dv / L * wd / 2, du / L * wd / 2
    q = [(u0 + nu, v0 + nv), (u1 + nu, v1 + nv), (u1 - nu, v1 - nv), (u0 - nu, v0 - nv)]
    F = [w.P(u, v, d1) for u, v in q]
    Bk = [w.P(u, v, d0) for u, v in q]
    B.raw(F, [[0, 1, 2, 3]], [[(0, 0), (L, 0), (L, wd), (0, wd)]], M.metal)
    for i in range(4):
        j = (i + 1) % 4
        B.raw([Bk[i], Bk[j], F[j], F[i]], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, .3), (0, .3)]], M.metal)


def crown_frame(B, ring, z, h, posts=4.5, rings=(.0, .5, 1.0), tint=col("#c7cacb"), inset=.0):
    """an open frame standing on the roof's edge, `h` high: posts and horizontal members (One Rincon Hill's top)"""
    from shapely.geometry import Polygon as SP
    r = list(SP(ring).buffer(-inset, join_style=2).exterior.coords)[:-1] if inset else ring
    with B.paint(tint, .02):
        for i in range(len(r)):
            a, b = r[i], r[(i + 1) % len(r)]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < .5:
                continue
            w = Wall(B, a, b)
            n = max(1, round(w.L / posts))
            for k in range(n + 1):
                u = min(w.L - .25, max(.25, w.L * k / n))
                w.slab(u - .25, u + .25, z, z + h, -.5, 0.0, M.alu, "FLRB")
            for f in rings:
                zz = z + h * f
                w.slab(0, w.L, zz - .35 if f else zz, zz + .35 if f < 1 else zz, -.6, .05, M.alu, "FTBLR")


def pyramid(B, ring, z, h, mat=None, tint=col("#6f7a7d")):
    """a pointed roof over a ring (glass in a dark frame on 345 California's two tops)"""
    cx = sum(p[0] for p in ring) / len(ring)
    cy = sum(p[1] for p in ring) / len(ring)
    with B.paint(tint, .02):
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            B.raw([(a[0], a[1], z), (b[0], b[1], z), (cx, cy, z + h)], [[0, 1, 2]], [[(0, 0), (1, 0), (.5, 1)]], mat or M.metal)


def street_eyes(D, far=60.0, high=None):
    """eyes on the street before the longest side and behind, one high up looking at the top"""
    r = D.ring
    i = max(range(len(r)), key=lambda i: math.hypot(r[(i + 1) % len(r)][0] - r[i][0], r[(i + 1) % len(r)][1] - r[i][1]))
    t = (r[(i + 1) % len(r)][0] - r[i][0], r[(i + 1) % len(r)][1] - r[i][1])
    L = math.hypot(*t)
    t = (t[0] / L, t[1] / L)
    n = (t[1], -t[0])
    top = max(z for z, _ in D.levels)
    mx, my = (r[i][0] + r[(i + 1) % len(r)][0]) / 2, (r[i][1] + r[(i + 1) % len(r)][1]) / 2
    hi = high or top
    return [((n[0] * far + t[0] * 25, n[1] * far + t[1] * 25, 1.7), (0.0, 0.0, 30.0), 70, 0),
            ((-n[0] * far - t[0] * 30, -n[1] * far - t[1] * 30, 1.7), (0.0, 0.0, 30.0), 70, 0),
            ((n[0] * hi * 1.6 - t[0] * hi * .8, n[1] * hi * 1.6 - t[1] * hi * .8, hi * .9), (0.0, 0.0, hi * .75), 40, 0),
            ((mx + n[0] * 16 - t[0] * 12, my + n[1] * 16 - t[1] * 12, 1.7), (mx, my, 14.0), 76, 0)] + \
        ([((ENTRY["p"][0] + ENTRY["n"][0] * 13 + ENTRY["n"][1] * 7, ENTRY["p"][1] + ENTRY["n"][1] * 13 - ENTRY["n"][0] * 7, 1.7),
           (ENTRY["p"][0], ENTRY["p"][1], 3.5), 70, 0)] if ENTRY else [])


def auto_names(D):
    """names of the levels: the last a plant floor when it stands less than 14 m over the one below, low wide ones the base, the rest tower"""
    zs = [z for z, _ in D.levels]
    ar = [sum(Polygon(r).area for r in rs) for _, rs in D.levels]
    top, out = max(zs), []
    for k, z in enumerate(zs):
        if k == len(zs) - 1 and k and z - zs[k - 1] < 14 and ar[k] < .7 * ar[k - 1]:
            out.append("top")
        elif k + 1 < len(zs) and z < .4 * top and ar[k] > 1.25 * ar[k + 1]:
            out.append("base")
        else:
            out.append("tower")
    return out


def plant_front(B, w, z0, z1, tint=col("#bfc1bf")):
    """the walls of the plant on top: metal louvres"""
    ribbons(B, w, z0, z1, False, storey=2.4, glass_h=.01, tint=tint)


def pinnacles(B, ring, z, every=4.2, h=2.8, tint=col("#cfc4b2"), mat=None):
    """a parapet with small tapering piers along a ring (the Gothic tops of the twenties)"""
    mat = mat or M.ashlar
    with B.paint(tint, .03):
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L < 1.5:
                continue
            w = Wall(B, a, b)
            w.slab(0, L, z, z + 1.0, -.45, 0.0, mat, "FTLR")
            n = max(1, round(L / every))
            for k in range(n + 1):
                u = min(L - .35, max(.35, L * k / n))
                c = w.P(u, z, -.2)
                B.box((c[0], c[1], z + 1.0 + h / 2), (.6, .6, h), mat, .02, taper=.35)


def tower(name, main, base=None, top=None, facing=(0, 1), text="", names=None, least=60.0, keep=None, crown=None, roof_tint=col("#c9c5bc"), base_roof=None):
    """everything a tower script needs: (D, S, PARTS, build, EYES). main/base(B, w, z0, z1, street) draw the fronts, top(B, w, z0, z1) the
    plant's walls; crown(B, kind, ring, z) adds to a roof; keep: which of the lidar's levels to use; base_roof(B, ring, z) the low parts' roofs"""
    D = block(name)
    if keep:
        D.levels = [D.levels[i] for i in keep]
    entry(D, facing, text)
    PARTS = layered(D, least=least, names=names or auto_names(D))

    def front(B, kind, w, z0, z1, street):
        if kind == "top" and is_plant(z0, z1):
            (top or plant_front)(B, w, z0, z1)
        elif kind == "base" and base:
            base(B, w, z0, z1, street)
        else:
            main(B, w, z0, z1, street)

    def roof_(B, kind, ring, z):
        if kind == "base" and base_roof:
            return base_roof(B, ring, z)
        roof(B, ring, z, parapet=1.1, tint=roof_tint, plant=kind != "top", seed=len(name))
        if crown:
            crown(B, kind, ring, z)

    def build(B):
        D.masses(B, PARTS, lambda *a: front(B, *a), lambda *a: roof_(B, *a))
    return D, D.site, PARTS, build, street_eyes(D)

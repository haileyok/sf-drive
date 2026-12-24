"""One Sansome, 1984: a granite tower with bands of tinted glass rising behind the old bank's hall at Sutter and Sansome.

  tools/b4.sh one_sansome.py [--look 0,4] [--fast] [--count]
Outline and steps of roof from blocks_data.json (OpenStreetMap, lidar 2023); the fronts from photographs.
The low part at the corner is the Anglo & London Paris National Bank of 1910 (Albert Pissis; widened in 1921): two storeys of granite, colossal
columns and pilasters between tall bronze windows, an entablature with modillions and a balustrade on top. Since 1984 its hall, under a glass
roof, is the tower's way in."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from skyline import *  # noqa

GRANITE = col("#c4beb2")
BRONZE = raw("#3b3127")
STONE_RAIN = raw("#4b4740")
SKYLIGHT = lambda: plain("one_sansome_skylight_glass", "#ffffff", .05, 0)
BANK_HALL = GLASS_HALL                  # the halls of blocks.py behind the windows


def column(B, w, u, zb, zt, r=.58, d=.62):
    """a colossal Ionic column of granite, unfluted, standing 3/4 out of the wall: attic base, a shaft with entasis, a capital with its volutes"""
    seg = 20 if B.fine else 12
    with B.paint(GRANITE, .03):
        w.slab(u - r - .16, u + r + .16, zb, zb + .3, 0.0, d + r + .16, M.granite, "FLRT")                   # plinth
        B.cyl(w.P(u, zb + .3, d), w.P(u, zb + .48, d), r + .12, r + .12, M.granite, seg, cap1=True)          # torus
        B.cyl(w.P(u, zb + .48, d), w.P(u, zb + .62, d), r + .05, r + .05, M.granite, seg, cap1=True)
        B.cyl(w.P(u, zb + .62, d), w.P(u, zt - .62, d), r, r * .86, M.granite, seg)                         # the shaft narrows a seventh
        B.cyl(w.P(u, zt - .62, d), w.P(u, zt - .5, d), r * .92, r * .92, M.granite, seg, cap1=True)         # astragal
        B.cyl(w.P(u, zt - .5, d), w.P(u, zt - .2, d), r * .86, r * 1.02, M.granite, seg, cap1=True)         # echinus
        for e in (-1, 1):                                                                                   # the volutes, scrolls seen from the front
            B.cyl(w.P(u + e * r * .95, zt - .42, d - .55), w.P(u + e * r * .95, zt - .42, d + r * .9), .26, .26, M.granite, 12, cap0=True, cap1=True)
        w.slab(u - r * 1.25, u + r * 1.25, zt - .3, zt - .14, d - .6, d + r * 1.02, M.granite, "FLRTB")       # the cushion between them
        w.slab(u - r - .2, u + r + .2, zt - .14, zt, 0.0, d + r + .2, M.granite, "FLRTB")                   # abacus


def bank(B, w, z0, z1, street):
    """the old bank's front: plinth, pilasters at the ends, Ionic columns between bays of two-storey bronze windows, entablature, balustrade"""
    L, g = w.L, z0 + .25
    if L < 4.5 or z1 - g < 9:
        with B.paint(GRANITE, .03):
            w.rect(0, L, z0, z1, M.granite, 0.0)
        return
    ze = z1 - 2.4                     # foot of the entablature
    zb = g + 1.05                     # top of the plinth: the columns stand on it
    pil = 1.4
    n = max(1, round((L - 2 * pil) / 5.2))
    p = (L - 2 * pil) / n
    axes = [pil + p * k for k in range(1, n)]
    door = n // 2 if street and facing(w)[0] > .7 and n >= 3 else None          # the door: in the middle bay of the side on Sansome
    with B.paint(GRANITE, .03):
        w.slab(0, L, z0 - .3, zb, 0.0, .22, M.granite, "FLRT")                                    # the plinth, a moulded top
        w.slab(-.05, L + .05, zb - .12, zb, .22, .3, M.granite, "FTB")
        for a in (0.0, L - pil):                                                                  # pilasters at the corners
            w.slab(a, a + pil, zb, ze, 0.0, .28, M.granite, "FLR")
            w.slab(a - .08, a + pil + .08, ze - .45, ze, .28, .38, M.granite, "FLRTB")           # their capitals
    for k in range(n):
        a, b = pil + p * k + .75, pil + p * (k + 1) - .75
        c, dz = zb + .45, ze - 1.1
        zm = c + (dz - c) * .46
        with B.paint(GRANITE, .03):
            w.rect(pil + p * k, a, zb, ze, M.granite, 0.0)                                         # the wall between the windows
            w.rect(b, pil + p * (k + 1), zb, ze, M.granite, 0.0)
            w.rect(a, b, zb, c, M.granite, 0.0)
            w.rect(a, b, dz + .55, ze, M.granite, 0.0)
            w.reveal(a, b, c, dz, 0.0, -.6, M.granite)
            w.slab(a - .2, b + .2, c - .16, c, 0.0, .12, M.granite, "FT")                          # sill
            w.slab(a - .25, b + .25, dz, dz + .55, 0.0, .08, M.granite, "FLRTB")                   # a panel over the window
        t, B.tint = B.tint, (1, 1, 1)
        for j, (q0, q1) in enumerate(((c + .1, zm - .1), (zm + .7, dz - .1))):
            if k == door and j == 0:
                continue
            BANK_HALL.pane(B, w, a + .1, b - .1, q0, q1, -.6, ("bank", k, j), (a + b) / 2, q0)
        B.tint = t
        with B.paint(BRONZE, .05):
            w.slab(a, b, zm - .1, zm + .7, -.6, -.48, M.metal, "FTB")                             # the bronze spandrel between the storeys
            for e in range(1, 3):
                u = a + (b - a) * e / 3
                w.slab(u - .05, u + .05, zm + .7 if k == door else c, dz, -.6, -.5, M.metal, "FLR")    # mullions
            for zz in (c + .05, dz - .05):
                w.slab(a, b, zz - .05, zz + .05, -.6, -.5, M.metal, "FTB")
        if k == door:                                                                              # bronze leaves and side lights under a transom
            with B.paint(BRONZE, .05):
                w.rect(a, b, c, zm - .1, M.metal, -.62)
                for e in (-1.25, 0.0, 1.25):
                    u = (a + b) / 2 + e
                    w.slab(u - .04, u + .04, c, zm - .1, -.62, -.56, M.metal, "FLR")
                for e in (-.55, .55):
                    u = (a + b) / 2 + e
                    w.slab(u - .2, u + .2, c + 1.0, c + 1.05, -.62, -.52, M.metal, "FTB")          # push bars
            with B.paint(GRANITE, .02):
                w.slab(a - .1, b + .1, g, c, -.62, .3, M.granite, "FT")                            # the threshold, up from the pavement
    for u in axes:
        column(B, w, u, zb, ze)
    with B.paint(GRANITE, .03):                                                                    # the entablature
        for k, (a, b, d) in enumerate(((ze, ze + .22, .30), (ze + .22, ze + .46, .36), (ze + .46, ze + .72, .42))):     # three fasciae
            w.slab(-.08, L + .08, a, b, 0.0, d, M.granite, "FLRB" if k == 0 else "FLR")
        w.slab(-.08, L + .08, ze + .72, ze + 1.55, 0.0, .36, M.granite, "FLR")                     # frieze
        w.slab(-.15, L + .15, ze + 1.55, ze + 1.7, 0.0, .5, M.granite, "FLRB")                     # bed moulding
        m = max(2, int(L / .62))
        for i in range(m + 1):                                                                     # modillions under the cornice
            u = L * i / m
            w.slab(u - .09, u + .09, ze + 1.7, ze + 1.92, .5, .98, M.granite, "FLRB")
        w.slab(-.3, L + .3, ze + 1.92, ze + 2.15, 0.0, 1.05, M.granite, "FLRTB")                   # corona
        w.slab(-.32, L + .32, ze + 2.15, z1, 0.0, 1.12, M.granite, "FLRT")                         # cymatium
        w.slab(0, L, z1, z1 + .26, .0, .5, M.granite, "FLRT")                                      # the balustrade: its plinth,
        dies = sorted({0.0, L, *axes})
        for u in dies:
            w.slab(max(0, u - .32), min(L, u + .32), z1 + .26, z1 + 1.12, .0, .55, M.granite, "FLR")
        w.slab(0, L, z1 + 1.12, z1 + 1.3, -.02, .52, M.granite, "FLRTB")                           # rail
        seg = 6 if B.fine else 4
        for u0, u1 in zip(dies, dies[1:]):
            k = max(1, int((u1 - u0 - .64) / .3))
            for i in range(k):
                u = u0 + .32 + (u1 - u0 - .64) * (i + .5) / k
                B.cyl(w.P(u, z1 + .26, .27), w.P(u, z1 + .8, .27), .1, .05, M.granite, seg)         # balusters: a pot below, a neck above
                B.cyl(w.P(u, z1 + .8, .27), w.P(u, z1 + 1.12, .27), .05, .08, M.granite, seg)
    with B.paint(STONE_RAIN, .1):                                                                  # what the rain leaves: under the cornice, beside the columns, the plinth splashed
        w.rect(0, L, ze - 3.5, ze, M.stucco_rain, .004)
        w.rect(0, L, z0, g + .6, M.stucco_rain, .225)
        for u in axes:
            w.rect(u - 1.3, u - .62, zb, zb + 2.0, M.stucco_rain, .004)
            w.rect(u + .62, u + 1.3, zb, zb + 2.0, M.stucco_rain, .004)


def hall_roof(B, ring, z):
    """the bank's roof: a deck, and over the hall the glass roof of 1984 on a steel frame"""
    from shapely.geometry import LineString, Polygon as SP
    from shapely.geometry.polygon import orient
    with B.paint(col("#8a8a86"), 0):
        B.flat([ring], z, M.roof)
    P = SP(ring).buffer(-2.2, join_style=2)
    if P.is_empty or P.area < 40:
        return
    P = max(getattr(P, "geoms", [P]), key=lambda q: q.area).simplify(.3)
    r = list(orient(P, 1).exterior.coords)[:-1]
    h = 1.6
    with B.paint((1, 1, 1), 0):
        B.flat([r], z + h, SKYLIGHT())
    with B.paint(col("#c9cbcb"), .02):
        for a, b in zip(r, r[1:] + r[:1]):
            w = Wall(B, a, b)
            if w.L < .3:
                continue
            w.slab(0, w.L, z, z + .45, -.2, 0.0, M.smooth, "FT")                  # the curb
            with B.paint((1, 1, 1), 0):
                w.rect(0, w.L, z + .45, z + h, SKYLIGHT(), 0.0)
            for i in range(int(w.L / 1.8) + 1):
                u = min(w.L, i * 1.8)
                w.slab(max(0, u - .04), min(w.L, u + .04), z + .45, z + h, -.06, .04, STEEL(), "FLR")
            w.slab(0, w.L, z + h - .06, z + h + .04, -.06, .06, STEEL(), "FTB")
        x0, y0, x1, y1 = P.bounds
        x = x0 + 1.8
        while x < x1:                                                                  # the roof's glazing bars
            seg = LineString([(x, y0 - 1), (x, y1 + 1)]).intersection(P)
            for s in getattr(seg, "geoms", [seg]):
                if s.length > .2:
                    (a0, b0), (a1, b1) = list(s.coords)[0], list(s.coords)[-1]
                    B.box(((a0 + a1) / 2, (b0 + b1) / 2, z + h + .05), (.08, s.length, .1), STEEL(), 0)
            x += 1.8


D, S, PARTS, build, EYES = tower("one_sansome", lambda B, w, z0, z1, st: piers(B, w, z0, z1, st, pier=(1.2, .3), bay=3.0, storey=3.9, tint=col("#c9b8a5"), spandrel=raw("#3a3631")),
                                 base=bank, base_roof=hall_roof, facing=(.7, .7), text="ONE SANSOME")
_bank = max((P for P, z, k in PARTS if k == "base"), key=lambda P: P.area)
_c = min(_bank.exterior.coords, key=lambda q: q[0] - q[1])           # its corner at Sutter and Sansome (model: east is -X, south +Y)
EYES = EYES + [((_c[0] - 15, _c[1] + 13, 1.7), (_c[0], _c[1], 8.0), 62, 0)]
if __name__ == "__main__":
    simple_main(S, D, build, PARTS, EYES, to=900)

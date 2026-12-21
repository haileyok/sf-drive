"""Salesforce Tower, 2018, 61 floors, 326 m.   blender -b -P blender/landmarks/salesforce.py -- [--sheet]

From the lidar: the plan is a superellipse |x/a|^n + |y/a|^n = 1 with the half width a and the exponent n of the tables below;
floors 4.5 m apart, each with a deep white sunshade; the crown (284 to 326 m) is an open cage of perforated panels with a slot in
the middle of every side.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa
from classic import Lobby, Store, glass_wall

S = Site("salesforce_tower", 1676.32, 1285.68, 315.5, 4.75, "lidar 2023: superellipse fitted to slices at 40..324 m; front = Mission Street")
AZ = [(-10, 26.97), (120, 26.97), (140, 26.89), (160, 26.74), (180, 26.40), (200, 26.0), (220, 25.36), (240, 24.52), (260, 23.44), (270, 22.65), (280, 21.73), (285, 21.17),
      (290, 20.59), (295, 19.95), (300, 19.38), (305, 18.70), (310, 17.95), (315, 17.1), (320, 16.05), (326, 14.4)]
NZ = [(-10, 4.0), (200, 4.1), (260, 4.4), (280, 4.4), (300, 3.8), (326, 3.1)]
N, FL, Z0, ZC, ZT = 64, 4.5, 14.0, 284.0, 326.0
half = lambda z: float(np.interp(z, *zip(*AZ)))
expo = lambda z: float(np.interp(z, *zip(*NZ)))
WHITE, SPAN, GLASS = col("#d5d9dc"), col("#aab6bf"), (.98, 1.0, 1.0)


def _angles():
    """bay lines at equal distances along the plan at the foot, the same angles all the way up; a line in the middle of each side"""
    t = np.linspace(0, 2 * math.pi, 20001)
    r = 1 / (abs(np.cos(t)) ** 4 + abs(np.sin(t)) ** 4) ** .25
    p = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.interp(np.arange(N) / N * s[-1], s, t)


TH = _angles()


def ring(z, d=0.0):
    """N points; d = distance outside of the glass line (radial)"""
    a, n = half(z), expo(z)
    out = []
    for t in TH:
        c, s = math.cos(t), math.sin(t)
        r = a / (abs(c) ** n + abs(s) ** n) ** (1 / n)
        gx, gy = abs(c) ** (n - 1) * math.copysign(1, c), abs(s) ** (n - 1) * math.copysign(1, s)
        g = math.hypot(gx, gy)
        out.append((r * c + gx / g * d, r * s + gy / g * d))
    return out


def strip(B, z0, d0, z1, d1, mat, uv=None, skip=()):
    """ring of N quads from (z0, d0) to (z1, d1), seen from outside or above"""
    a, b = ring(z0, d0), ring(z1, d1)
    run = 0
    for i in range(N):
        j = (i + 1) % N
        w = math.dist(a[i], a[j])
        if i not in skip:
            u = uv(i) if uv else [(run, z0), (run + w, z0), (run + w, z1 + abs(d1 - d0)), (run, z1 + abs(d1 - d0))]
            B.quad((*a[i], z0), (*a[j], z0), (*b[j], z1), (*b[i], z1), mat, u)
        run += w


def fin(B, i, zs, d0, d1, w, mat):
    """V-shaped mullion on bay line i along the heights zs"""
    L = []
    for z in zs:
        p, q = Vector(ring(z, d0)[i]), Vector(ring(z, d1)[i])
        n = (q - p).normalized()
        t = Vector((-n.y, n.x))
        L.append([(*(p - t * w / 2), z), (*(q - t * w * .22), z), (*(q + t * w * .22), z), (*(p + t * w / 2), z)])
    for a, b in zip(L, L[1:]):
        for k in range(3):
            B.quad(a[k], a[k + 1], b[k + 1], b[k], mat)


SLOT = {k * N // 4 + d for k in range(4) for d in (-1, 0)}
SLOT = {k % N for k in SLOT}


HALL = Lobby("salesforce_rooms_windows", (14, 13.4, 14), ("oak",), .62, .82)
TALL = lambda i: 196 < math.degrees((TH[i] + TH[i + 1] if i < N - 1 else TH[i] + 2 * math.pi) / 2) < 334      # the lobby's glass: all of Mission Street and round both of its corners
COAT = lambda: plain("lm_powder", "#ffffff", .36, 0)       # powder coated aluminium, as clean as it is up there


def build(B):
    cells = Cells(415, .5)
    A = COAT()
    nf = round((ZC - Z0) / FL)
    B.vary = .02
    for f in range(-2, nf):
        z = Z0 + f * FL
        low = {i for i in range(N) if TALL(i)} if f < 0 else ()     # above the ground floor of First Street and the park two storeys of offices, elsewhere the lobby's height
        row, c0 = cells.floor()
        B.tint = SPAN
        strip(B, z, 0, z + 1.15, 0, A, skip=low)
        B.tint = GLASS
        zg = z + 1.15
        strip(B, zg, -.02, z + FL, -.02, M.tower_windows, lambda i: cells.office(row, (c0 + i * 2) % 16, 1.6), skip=low)
        B.tint = WHITE  # sunshade: sloping top, thin edge, flat underside; and the thinner sill ledge
        strip(B, z - .12, .02, z - .12, .62, A, skip=low)
        strip(B, z - .12, .62, z + .06, .62, A, skip=low)
        strip(B, z + .06, .62, z + .3, 0, A, skip=low)
        strip(B, z + 1.0, 0, z + 1.12, .26, A, skip=low)
        strip(B, z + 1.12, .26, z + 1.2, -.02, A, skip=low)
    B.vary = 0
    B.tint = WHITE
    zs = [Z0 + FL * k for k in (0, 6, 12, 18, 24, 30, 34, 38, 42, 45, 48, 51, 54, 57, 60)]
    for i in range(N):
        fin(B, i, zs if TALL(i) and TALL((i - 1) % N) else [-.4, 5, *zs], 0, .3, .24, A)
    crown(B)
    lobby(B, cells)


def crown(B, far=False):
    C = sheet_mat("salesforce_tower_crown_glow", 1.0, True, base="salesforce_crown")
    nr = 9
    h = (ZT - ZC) / nr
    uv = lambda f: (lambda i: [(i / N, f / nr), ((i + 1) / N, f / nr), ((i + 1) / N, (f + 1) / nr), (i / N, (f + 1) / nr)])
    B.tint = (1, 1, 1)
    for f in range(nr):
        strip(B, ZC + f * h, .1, ZC + (f + 1) * h, .1, C, uv(f), skip=SLOT)
    if far:
        C2 = far_mat()
    B.tint = WHITE
    A = M.alu if not far else far_mat()
    if not far:
        for f in range(nr + 1):
            z = ZC + f * h
            strip(B, z - .15, .1, z - .15, .55, A, skip=SLOT)
            strip(B, z - .15, .55, z + .12, .55, A, skip=SLOT)
            strip(B, z + .12, .55, z + .3, .1, A, skip=SLOT)
        zs = [ZC + h * k for k in range(nr + 1)]
        for i in range(N):
            if (i in SLOT) and ((i - 1) % N in SLOT):
                continue
            fin(B, i, zs, .1, .38, .2, A)
    # the slot: glass back wall 1.6 m in, side walls
    zs = [ZC, ZC + h * 3, ZC + h * 6, ZT]
    for k in range(4):
        m = k * N // 4
        for z0, z1 in zip(zs, zs[1:]):
            I = [(m - 1) % N, m % N, (m + 1) % N]
            a, b, a2, b2 = ring(z0, .1), ring(z1, .1), ring(z0, -1.8), ring(z1, -1.8)
            B.tint = col("#59636b")
            for i, j in zip(I, I[1:]):
                w = math.dist(a2[i], a2[j])
                B.quad((*a2[i], z0), (*a2[j], z0), (*b2[j], z1), (*b2[i], z1), A)
            B.tint = WHITE
            i = I[0]
            B.quad((*a[i], z0), (*a2[i], z0), (*b2[i], z1), (*b[i], z1), A)
            i = I[2]
            B.quad((*a2[i], z0), (*a[i], z0), (*b[i], z1), (*b2[i], z1), A)
        B.tint = WHITE
        I = [(m - 1) % N, m % N, (m + 1) % N]
        a, a2 = ring(ZC, 0), ring(ZC, -1.8)
        B.poly([(*a2[i], ZC) for i in I] + [(*a[i], ZC) for i in I[::-1]], A) if False else B.poly([(*a[i], ZC) for i in I] + [(*a2[i], ZC) for i in I[::-1]], A)
    # open top: rim, inner side and the roof 7 m down
    B.tint = col("#a9aeb2")
    zr = ZT - 7
    outer, inner = ring(ZT, .1), ring(ZT, -.5)
    for i in range(N):
        j = (i + 1) % N
        if i in SLOT:
            continue
        B.quad((*outer[i], ZT), (*outer[j], ZT), (*inner[j], ZT), (*inner[i], ZT), A)
        lo = ring(zr, -.5)
        B.quad((*lo[j], zr), (*lo[i], zr), (*inner[i], ZT), (*inner[j], ZT), A)
    for m in range(0, N, N // 4):  # the back wall of the slot seen from inside
        I = [(m - 1) % N, m, (m + 1) % N]
        a, b = ring(ZT, -1.8), ring(zr, -1.8)
        for i, j in zip(I, I[1:]):
            B.quad((*b[j], zr), (*b[i], zr), (*a[i], ZT), (*a[j], ZT), A)
    B.tint = col("#83868a")
    B.flat([ring(zr, 0)], zr, M.roof if not far else A)
    if not far:
        B.tint = col("#9b9fa3")
        for c, s in (((0, 0, zr + 1.6), (9, 7, 3.2)), ((-7.5, 6, zr + 1), (4, 3, 2)), ((8, -6, zr + 1.2), (3.4, 5, 2.4))):
            B.box(c, s, M.metal, faces="xXyYZ")
        for i in range(0, N, 8):
            p = ring(ZT, -.2)[(i + 4) % N]
            red_light(B, *p, ZT - .3, .16, 1.0)


def lobby(B, cells):
    """Tall clear glass along Mission Street, only joints and thin rails in it, the lobby with its stepped wooden ceiling behind; on First Street and towards the park shops between
    the fins, which come down to the pavement there. After photos of the finished tower: no canopy, no columns outside."""
    A, dark = COAT(), plain("lm_bronze", "#ffffff", .45, .6)
    p, run = ring(0, -.12), 0
    L = sum(math.dist(p[i], p[(i + 1) % N]) for i in range(N) if TALL(i))
    first = next(i for i in range(N) if TALL(i))
    mid = [i for i in range(N) if TALL(i) and abs(math.degrees(TH[i]) - 270) < 9]
    for i in range(first, first + N):
        i %= N
        j = (i + 1) % N
        w = Wall(B, p[i], p[j])
        if TALL(i):
            glass_wall(B, w, HALL, 0, w.L, .06, Z0 - .32, 2, dark, col("#8f8a82"), doors=(0, 1) if i in mid else (), rails=[1.95 * k for k in range(1, 7) if k > 1 or i not in mid], L=L, off=run, bar=.028, deep=.03, dh=2.9)
            run += w.L
        else:
            k = (i - first) // 2
            c = w.L if (i - first) % 2 == 0 else 0        # one shop behind two bays
            Store(("s", k), c, .1).panes(B, w, .13, w.L - .13, .35, 3.95, 0)
            B.tint = WHITE
            for z0, z1, d in ((.06, .35, .06), (3.95, 4.88, .04)):
                w.slab(.0, w.L, z0, z1, 0, d, A, "FTB")
            for z in (4.18, 4.41, 4.64):
                w.slab(.14, w.L - .14, z - .02, z + .02, .04, .10, A, "FTB")
            w.slab(w.L / 2 - .03, w.L / 2 + .03, .35, 3.95, 0, .1, dark, "FLR")
        B.tint = col("#55524d")
        w.rect(0, w.L, -6, .06, M.granite, .02)
    B.tint = col("#b99b74")
    strip(B, Z0 - .32, -.12, Z0 - .32, .62, A, skip=[i for i in range(N) if not TALL(i)])      # the soffit in front of the glass, turned down
    B.tint = WHITE
    strip(B, Z0 - .32, .62, Z0 - .12, .62, A, skip=[i for i in range(N) if not TALL(i)])
    B.flat([ring(Z0 - .1, .02)], Z0 - .33, A, up=False)
    lamp = plain("salesforce_tower_lamp_glow", "#fff4e4", .4, 0, "#ffe6c4", 3.0)
    d = ring(0, .3)
    for i in range(N):
        if TALL(i):
            q = [(d[i][k] + d[(i + 1) % N][k]) / 2 for k in (0, 1)]
            B.poly([(q[0] + .07 * math.cos(-t * math.pi / 3), q[1] + .07 * math.sin(-t * math.pi / 3), Z0 - .335) for t in range(6)], lamp)


def far(B):
    C = far_mat()
    zs = [-4, 14, 120, 180, 220, 250, 270, 284]
    for a, b in zip(zs, zs[1:]):
        for i in range(0, N, 2):
            j = (i + 2) % N
            p, q = ring(a, 0), ring(b, 0)
            B.quad((*p[i], a), (*p[j], a), (*q[j], b), (*q[i], b), C)
    crown_far(B)


def crown_far(B):
    G = sheet_mat("salesforce_tower_crown_glow", 1.0, True, base="salesforce_crown")
    C = far_mat()
    zs = [ZC, 298, 312, ZT]
    B.tint = (1, 1, 1)
    for a, b in zip(zs, zs[1:]):
        p, q = ring(a, .1), ring(b, .1)
        va, vb = (a - ZC) / (ZT - ZC), (b - ZC) / (ZT - ZC)
        for i in range(1, N, 2):
            j = (i + 2) % N
            if i % 16 == 15:
                p2, q2 = ring(a, -1.5), ring(b, -1.5)
                B.quad((*p2[i], a), (*p2[j], a), (*q2[j], b), (*q2[i], b), C)
                B.quad((*p[i], a), (*p2[i], a), (*q2[i], b), (*q[i], b), C)
                B.quad((*p2[j], a), (*p[j], a), (*q[j], b), (*q2[j], b), C)
                continue
            B.quad((*p[i], a), (*p[j], a), (*q[j], b), (*q[i], b), G, [(i / N, va), ((i + 2) / N, va), ((i + 2) / N, vb), (i / N, vb)])
    zr = ZT - 7
    o, l = ring(ZT, .1), ring(zr, 0)
    for i in range(1, N, 2):
        j = (i + 2) % N
        B.quad((*l[j], zr), (*l[i], zr), (*o[i], ZT), (*o[j], ZT), C)
    B.flat([ring(zr, 0)[1::2]], zr, C)


V = [(25, 4, 620, (0, 0, 165), 32), (20, 2, 60, (0, -10, 14), 75), (35, 14, 130, (0, 0, 300), 42), (10, -20, 45, (0, -20, 60), 60), (25, 4, 620, (0, 0, 165), 32), (30, 6, 130, (0, 0, 295), 45)]
if __name__ == "__main__":
    reset()
    publish(S, build, far, V, night=(4, 5), footprint=ring(0)[::2], extrude=1.4, reach=5.0, to=800, far_size=2048)

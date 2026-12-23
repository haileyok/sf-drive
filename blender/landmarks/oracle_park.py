"""The ballpark at King and Third, just beyond the map's eastern edge: brick round the outside with its arcades, the bowl of green seats curving
round home plate up to the upper deck's rim at 40 m, the light standards on the rims, the scoreboard over the outfield, the low arcade on the cove.

  tools/b4.sh oracle_park.py [--look 0,2] [--fast] [--count]
The outline from OpenStreetMap (r7330762); the bowl, the decks and the field as the lidar (2023) has them on a grid of 2 m, the light standards and
the scoreboard where its highest returns stand; brick and window rows from photographs. No names, no advertising."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
import pickle
from shapely.geometry import Polygon as SP, Point as SPt, MultiPoint
from shapely.geometry.polygon import orient

WORK = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work_west"))
X0G, Z0G = -3884.0, -3628.0
OUT = orient([q for q in pickle.load(open(WORK / "bld_osm.pkl", "rb"))["buildings"] if str(q["id"]) == "r7330762"][0]["poly"], 1).simplify(.5)
FIELD_C = (2362.0, 30.0)                       # the middle of the grass (OSM pitch 500283910)
x0, z0, x1, z1 = [int(v) for v in OUT.bounds]
x0, z0, x1, z1 = x0 - 4, z0 - 4, x1 + 4, z1 + 4
_ds = np.load(WORK / "dsm05.npy", mmap_mode="r")
_gh = np.load(WORK / "ground_h.npy", mmap_mode="r")
_i0, _i1, _k0, _k1 = int(x0 - X0G), int(x1 - X0G), int(z0 - Z0G), int(z1 - Z0G)
RAW = np.nanmax(np.array(_ds[2 * _k0:2 * _k1, 2 * _i0:2 * _i1], np.float32).reshape(_k1 - _k0, 2, _i1 - _i0, 2), axis=(1, 3))     # 1 m, highest return
GRD = np.array(_gh[_k0:_k1, _i0:_i1], np.float32)
BASE = float(np.nanpercentile(GRD, 5))
CX, CZ = OUT.centroid.x, OUT.centroid.y
S = Site("oracle_park", CX, CZ, 0.0, BASE, "OpenStreetMap outline, lidar 2023, photographs")
BRICK, TRIM, SEAT, CONC, GRASS = col("#8f4f3b"), col("#cfc6b4"), raw("#23392b"), raw("#8b8880"), raw("#3e5d2b")
STEEL = lambda: plain("oracle_steel", "#ffffff", .5, .3)
SCREEN = lambda: plain("oracle_screen", "#ffffff", .25, 0)
HALL = Lobby("oracle_rooms_windows", (10.0, 6.0, 8.0), ("white", "granite"), .9, .5)


def M2(x, z):
    return (-(x - CX), -(z - CZ))


def smooth_h():
    from scipy import ndimage as nd
    h = np.where(np.isnan(RAW), np.nanmedian(GRD), RAW)
    return nd.median_filter(h, 5)                       # the bowl without its masts and rails


HS = smooth_h()


def hat(x, z, A=None):
    A = HS if A is None else A
    i, k = int(np.clip(x - x0, 0, A.shape[1] - 1)), int(np.clip(z - z0, 0, A.shape[0] - 1))
    return float(A[k, i]) - BASE


def bowl(B):
    """the field flat and green with its warning track; round it the stands as the lidar has them along lines out from the field's edge every
    3 m, cut into rows (a tread of concrete, a riser of green seats every 85 cm) where they climb, a wall of concrete down their backs"""
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    st = 2.0
    inner = OUT.buffer(-1.0)
    xs, zs = np.arange(x0 + 1, x1 - 1, st), np.arange(z0 + 1, z1 - 1, st)
    Hh = np.array([[hat(x, z) for x in xs] for z in zs])
    inside = np.array([[inner.contains(SPt(x, z)) for x in xs] for z in zs])
    fz = float(np.percentile(Hh[inside], 12))
    flat = inside & (Hh < fz + 1.8)
    cells = [sbox(xs[i] - 1, zs[k] - 1, xs[i] + 1, zs[k] + 1) for k, i in np.argwhere(flat)]
    F = max(polys(unary_union(cells).buffer(-3).buffer(3)), key=lambda p: p.area).simplify(1.0)
    F = orient(SP(F.exterior), 1)
    GM = plain("oracle_ground", "#ffffff", .85, 0)
    with B.paint(tuple(v * .9 for v in GRASS), .02):            # the outfield where the lidar's field ends short of the walls
        B.flat([[M2(*p) for p in list(orient(SP(OUT.buffer(-.5).exterior), 1).exterior.coords)[:-1]]], fz - .06, GM)
    track = F.buffer(-4.5)
    with B.paint(GRASS, .02):
        B.flat([[M2(*p) for p in list(orient(SP(track.exterior), 1).exterior.coords)[:-1]]], fz, GM)
    with B.paint(raw("#6f5338"), .03):
        r = [M2(*p) for p in list(orient(F, 1).exterior.coords)[:-1]]
        h = [M2(*p) for p in list(orient(SP(track.exterior), -1).exterior.coords)[:-1]]
        B.flat([r, h], fz - .02, GM)
    # the stands
    ring = F.exterior
    n = max(8, int(ring.length / 3.0))
    P = [ring.interpolate(ring.length * j / n) for j in range(n)]
    nrm = []
    for j in range(n):
        a, b = P[(j - 2) % n], P[(j + 2) % n]
        t = np.array([b.x - a.x, b.y - a.y])
        t /= np.linalg.norm(t) + 1e-9
        nrm.append(np.array([t[1], -t[0]]))                 # the ring goes counter-clockwise: outwards is to the right
    ds = np.arange(0.0, 90.0, .85)
    prof = []
    for j in range(n):
        o = np.array([P[j].x, P[j].y])
        out_fd = o[0] > FIELD_C[0] + 30                       # beyond the outfield: bleachers, not the decks (and not the scoreboard)
        cap = 13.0 if out_fd else 41.0
        hs, end = [], len(ds)
        for q, d in enumerate(ds):
            x, z = o + nrm[j] * d
            if not inner.contains(SPt(x, z)):
                end = q
                break
            hs.append(min(cap, hat(x, z)))
        hs = np.array(hs if hs else [fz])
        top = int(np.argmax(hs))
        up = np.maximum.accumulate(hs[:top + 1]) if top else hs[:1]
        prof.append((o, nrm[j], up, end))
    for j in range(n):
        (o0, n0, u0, e0), (o1, n1, u1, e1) = prof[j], prof[(j + 1) % n]
        m = min(len(u0), len(u1))
        if m < 2:
            continue
        p0 = lambda q, z: (*M2(*(o0 + n0 * ds[q])), z)
        p1 = lambda q, z: (*M2(*(o1 + n1 * ds[q])), z)
        for q in range(m - 1):
            za, zb = max(fz, (u0[q] + u1[q]) / 2), max(fz, (u0[q + 1] + u1[q + 1]) / 2)
            with B.paint(CONC, .03):
                B.raw([p0(q, za), p1(q, za), p1(q + 1, za), p0(q + 1, za)], [[0, 3, 2, 1]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GM)
            if zb - za > .02:
                with B.paint(SEAT, .05):
                    B.raw([p0(q + 1, za), p1(q + 1, za), p1(q + 1, zb), p0(q + 1, zb)], [[0, 3, 2, 1]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GM)
        zt = max(fz, (u0[m - 1] + u1[m - 1]) / 2)
        q = m - 1
        e = min(e0, e1)
        gb = hat(*(o0 + n0 * ds[min(q, len(ds) - 1)]), GRD)
        with B.paint(raw("#9a978f"), .03):                    # the back of the stands, down to the brick or the ground
            B.raw([p0(q, zt), p1(q, zt), p1(q, gb), p0(q, gb)], [[0, 3, 2, 1]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GM)
            if e > q + 1:                                      # and the deck behind, out to the brick
                B.raw([p0(q, zt * .0 + min(zt, gb + 21.0)), p1(q, min(zt, gb + 21.0)), p1(min(e, len(ds)) - 1, min(zt, gb + 21.0)),
                       p0(min(e, len(ds)) - 1, min(zt, gb + 21.0))], [[0, 3, 2, 1]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GM)
    return fz


def facade(B):
    """brick all round: an arcade of tall openings at the foot, rows of windows above, a cornice; up to the decks behind"""
    r = [M2(*p) for p in list(OUT.exterior.coords)[:-1]]
    a_ = sum(r[i][0] * r[(i + 1) % len(r)][1] - r[(i + 1) % len(r)][0] * r[i][1] for i in range(len(r)))
    r = r if a_ > 0 else r[::-1]
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L < .5:
            continue
        w = Wall(B, a, b)
        hs = []
        for s in np.linspace(.1, .9, 5):
            p = w.a + w.t * (L * s) - w.n * 3.0
            hs.append(hat(-p.x + CX, -p.y + CZ))
        g = hat(-(w.a + w.t * L / 2).x + CX, -(w.a + w.t * L / 2).y + CZ, GRD) + .2
        top = max(6.0, min(float(np.percentile(hs, 70)), g + (21.0 if L > 25 else 40.0)))        # brick to the club level; the corner towers higher
        z0_ = g - 1.0
        if L > 6 and top - g > 8:
            stone(B, w, 0, L, z0_, g + 9.5, bay=7.5, storey=10.5, win=(4.6, 7.0), mat=M.brick, tint=BRICK, base=1.2, cornice=False, deep=.6, hall=HALL)
            if top - g > 13:
                stone(B, w, 0, L, g + 9.5, top, bay=3.75, storey=4.4, win=(2.0, 2.6), mat=M.brick, tint=BRICK, base=.4, cornice=True, deep=.35, hall=HALL)
            else:
                with B.paint(BRICK, .03):
                    w.rect(0, L, g + 9.5, top, M.brick, 0.0)
            with B.paint(TRIM, .02):
                w.slab(-.05, L + .05, g + 9.3, g + 9.8, 0.0, .3, M.smooth, "FTB")
        else:
            with B.paint(BRICK, .03):
                w.rect(0, L, z0_, top, M.brick, 0.0)
            with B.paint(TRIM, .02):
                w.slab(-.05, L + .05, top - .5, top, 0.0, .3, M.smooth, "FTB")


def standards(B):
    """the light standards: where the lidar's highest returns stand above the rims, a mast and a bank of lamps turned to the field"""
    from scipy import ndimage as nd
    h = np.nan_to_num(RAW, nan=0) - BASE
    lab, n = nd.label(nd.binary_dilation(h > 48, iterations=3))
    out = []
    for k in range(1, n + 1):                           # the scoreboard: the long block beyond centre field
        ks, is_ = np.nonzero((lab == k) & (h > 48))
        if len(ks) < 8 or x0 + is_.mean() < FIELD_C[0] + 50:
            continue
        pts = MultiPoint([(x0 + i + .5, z0 + kk + .5) for kk, i in zip(ks, is_)])
        rr = pts.minimum_rotated_rectangle
        rr = rr if rr.geom_type == "Polygon" else rr.buffer(.8, cap_style=2)
        out.append((rr, float(h[ks, is_].max())))
    mx = nd.maximum_filter(h, size=9)                   # the light standards on the rims: one mast at each peak
    for kk, i in np.argwhere((h == mx) & (h > 50)):
        x, z = x0 + i + .5, z0 + kk + .5
        if x > FIELD_C[0] + 50 or not OUT.contains(SPt(x, z)):
            continue
        out.append((SPt(x, z).buffer(.5), float(h[kk, i])))
    for rr, top in out:
        c = rr.centroid
        e = rr.exterior.coords
        Lr = max(math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]), math.hypot(e[2][0] - e[1][0], e[2][1] - e[1][1]))
        if Lr > 12:                                     # the scoreboard: a long screen on legs, its face to the field
            bx = rr
            q = list(orient(SP(bx), 1).exterior.coords)[:4]
            foot = hat(c.x, c.y, GRD) + 12.0
            ring = [M2(*p) for p in q]
            ring = ring if sum(ring[j][0] * ring[(j + 1) % 4][1] - ring[(j + 1) % 4][0] * ring[j][1] for j in range(4)) > 0 else ring[::-1]
            ring = [tuple(v) for v in (SP(ring).buffer(1.0, join_style=2).exterior.coords)][:-1][:4]
            for j in range(len(ring)):
                a, b = ring[j], ring[(j + 1) % len(ring)]
                w = Wall(B, a, b)
                fc = w.a + w.t * (w.L / 2)
                to_f = (M2(*FIELD_C)[0] - fc.x, M2(*FIELD_C)[1] - fc.y)
                face = w.n.x * to_f[0] + w.n.y * to_f[1] > 0 and w.L > 20
                with B.paint((1, 1, 1) if face else raw("#3a3b3c"), 0):
                    w.rect(0, w.L, top - 12.0, top, SCREEN() if face else STEEL(), 0.0)
            with B.paint(raw("#3a3b3c"), 0):
                B.flat([ring], top, STEEL())
                B.flat([ring[::-1]], top - 12.0, STEEL())
                for s in (.15, .5, .85):
                    p = (ring[0][0] + (ring[1][0] - ring[0][0]) * s, ring[0][1] + (ring[1][1] - ring[0][1]) * s)
                    B.box((p[0], p[1], (foot + top - 12) / 2), (.8, .8, top - 12 - foot), STEEL(), faces="xXyY")
            continue
        x, y = M2(c.x, c.y)
        foot = min(hat(c.x, c.y), 40.0)
        fx, fy = M2(*FIELD_C)
        ang = math.degrees(math.atan2(fy - y, fx - x))
        with B.put(x, y, ang):
            with B.paint(raw("#9a9a96"), 0):
                B.tube([(0, 0, foot), (0, 0, top - 3.0)], .45, STEEL(), seg=8)
                B.box((.3, 0, top - 2.0), (.8, 9.0, 4.4), STEEL(), faces="xXyYzZ")
            with B.paint((1, 1, 1), 0):
                for row in range(4):
                    for col_ in range(8):
                        B.box((.75, -3.9 + col_ * 1.11, top - 3.8 + row * 1.1), (.12, .7, .7), plain("oracle_lamp", "#e8e6df", .2, 0), faces="X")


def build(B):
    bowl(B)
    facade(B)
    standards(B)


def far(B):
    build(B)


def eye(x, z, h, tx, tz, th, fov, night=0):
    return ((-(x - CX), -(z - CZ), h), (-(tx - CX), -(tz - CZ), th - BASE), fov, night)


# King Street from the west at Third; the plaza; over the cove from the south-east; above
EYES = [eye(2120.0, 120.0, 1.7, 2230.0, 40.0, 18.0, 60), eye(2160.0, -40.0, 1.7, 2215.0, 10.0, 20.0, 70), eye(2520.0, -160.0, 2.0, 2380.0, 20.0, 15.0, 55),
        eye(2150.0, -250.0, 160.0, 2340.0, 40.0, 5.0, 45)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=False, fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, [(-40, 20, 500, (0, 0, 20), 45)], footprint=None, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=400)

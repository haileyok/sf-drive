"""Palms: a trunk with leaf scars, a head of real fronds (bent V-shaped strips), cut leaf bases, fruit stalks."""
import math

import numpy as np

import kit
import trees_kit as K
import trees_leaves as L

unit = K.unit


# ------------------------------------------------------------------ trunk textures, drawn as height fields

def _wrapped_noise(shape, rng, base, octaves=5, stretch=(1, 1)):
    from scipy.ndimage import map_coordinates
    H, W = shape
    out, a = np.zeros(shape), 1.0
    for o in range(octaves):
        ny, nx = int(base * stretch[1] * 2 ** o), int(base * stretch[0] * 2 ** o)
        ny, nx = max(ny, 1), max(nx, 1)
        g = rng.normal(size=(ny, nx))
        yy = np.arange(H) / H * ny
        xx = np.arange(W) / W * nx
        c = np.array(np.meshgrid(yy, xx, indexing="ij"))
        out += a * map_coordinates(g, c, order=3, mode="grid-wrap")
        a *= .55
    return out / out.std()


def _save(name, alb, hgt, d, wide, high, strength):
    """height in metres -> normal map (OpenGL, seamless)"""
    import PIL.Image as PI
    H, W = hgt.shape
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) / (2 * wide / W)
    gy = (np.roll(hgt, 1, 0) - np.roll(hgt, -1, 0)) / (2 * high / H)
    n = unit(np.stack([-gx * strength, -gy * strength, np.ones_like(hgt)], -1))
    out = {"albedo": d / f"bark_{name}_albedo.png", "normal": d / f"bark_{name}_normal.png"}
    PI.fromarray((np.clip(L.lin2srgb(alb), 0, 1) * 255 + .5).astype(np.uint8)).save(out["albedo"])
    PI.fromarray(((n * .5 + .5) * 255 + .5).astype(np.uint8)).save(out["normal"])
    return out


def diamond_bark(name, sp, d):
    """Canary palm: rows of flat, wide diamonds, each the scar of a leaf"""
    W, H = sp.get("size", (512, 512))
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:H, 0:W]
    nx, ny = sp["scars"]                                           # scars round the tile, rows up the tile (even)
    u, v = (x + .5) / W * nx, (1 - (y + .5) / H) * ny
    n1 = _wrapped_noise((H, W), rng, 5)
    n2 = _wrapped_noise((H, W), rng, 9, 5, (.35, 2.6))             # fibres run across
    u = u + .05 * n1
    v = v + .07 * _wrapped_noise((H, W), rng, 4)
    a, b = u + v / 2, u - v / 2                                    # a diamond is one cell of this lattice: 1 wide, 2 rows high
    ia, ib = np.floor(a), np.floor(b)
    fa, fb = a - ia, b - ib
    e = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb))
    ly = (fa - fb)                                                 # -1 bottom corner .. 1 top corner
    cell = np.random.default_rng(8).random((64, 64))[(ia.astype(int) % (nx)) + 8, (ib.astype(int) % (nx)) + 8]
    face = K.smooth(e, .02, .13)
    hgt = .020 * face * (1.0 + .55 * ly) + .0022 * n2 * face + .0015 * n1
    scar = K.smooth(e, .16, .30) * K.smooth(-ly, -.35, .35)
    hgt -= .005 * scar
    base, dark, pale = (L.srgb2lin(L.hexc(c)) for c in sp["colors"])
    k = np.clip(face * (.62 + .22 * cell) + .16 * n2 * face + .10 * n1 + .12 * ly * face, 0, 1.3)[..., None]
    alb = dark * (1 - np.clip(k, 0, 1)) + base * np.clip(k, 0, 1)
    p = np.clip((K.smooth(ly, .1, .8) * face * .5 + scar * .12) * (1 + .3 * n1), 0, 1)[..., None]
    alb = alb * (1 - p) + pale * p
    return _save(name, alb, hgt, d, sp["wide"], sp["high"], 1.0)


# ------------------------------------------------------------------ parts

def trunk(prof, sp, tile, sides, phase, ao, rng, rings, lean=(0, 0), bump=0.0):
    """prof: [(z, r)]; the trunk follows a slight curve"""
    s = K.Soup()
    zz = np.array(sorted(set([-.3, 0.0] + list(rings))))
    pz, pr = np.array(prof, float).T
    R = np.interp(zz, pz, pr)
    top = pz.max()
    k = np.clip(zz / top, 0, 1)
    C = np.stack([lean[0] * k ** 1.6, lean[1] * k ** 1.6, zz], 1)
    a = np.arange(sides + 1) / sides * 2 * np.pi
    rep = max(1, round(2 * np.pi * np.median(R) / tile[0]))
    jit = 1 + bump * np.where((np.arange(len(zz))[:, None] + np.arange(sides + 1)[None]) % 2, 1, -1) * (zz[:, None] > .1)
    if bump:
        jit[:, -1] = jit[:, 0]
    rr = R[:, None] * jit
    rad = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    V = C[:, None] + rad[None] * rr[..., None]
    dr = np.gradient(R) / np.gradient(zz)
    N = unit(rad[None] - np.array([0, 0, 1.0]) * np.clip(dr, -1, 1)[:, None, None])
    UV = np.stack([np.repeat((a / (2 * np.pi) * rep)[None], len(zz), 0), np.repeat((zz / tile[1])[:, None], sides + 1, 1)], -1)
    col = np.zeros((len(zz), sides + 1, 4))
    col[..., 0] = (.22 * k ** 1.8)[:, None]
    col[..., 2] = phase
    col[..., 3] = ao(C)[:, None]
    F = []
    n = sides + 1
    i = np.arange(sides)
    for j in range(len(zz) - 1):
        F += [np.stack([j * n + i, j * n + i + 1, (j + 1) * n + i + 1], 1), np.stack([j * n + i, (j + 1) * n + i + 1, (j + 1) * n + i], 1)]
    s.add(V.reshape(-1, 3), np.repeat(N, 1, 0).reshape(-1, 3), UV.reshape(-1, 2), col.reshape(-1, 4), np.concatenate(F))
    return s, C[-1], zz, C


def cell_uv(cell, x, y):
    u0, v0, u1, v1 = cell["uv"]
    return np.stack([u0 + (u1 - u0) * (x - cell["x0"]) / (cell["x1"] - cell["x0"]), v0 + (v1 - v0) * (y - cell["y0"]) / (cell["y1"] - cell["y0"])], -1)


def frond_curve(p0, az, e0, ln, bend, seg, rng, side=0.0, power=1.5):
    """points and tangents of a rachis that leaves at elevation e0 (radians) and sinks by `bend` in total"""
    t = np.linspace(0, 1, seg + 1)
    e = e0 - bend * t ** power
    e = np.maximum(e, -1.45)
    a = az + side * t ** 2
    d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1)
    dm = unit((d[1:] + d[:-1]) / 2)
    P = np.concatenate([[p0], p0 + np.cumsum(dm * ln / seg, 0)])
    return P, d, t


def frond(soup, cell, P, D, t, scale, wings, roll, cc, crad, phase, ao, sway0, round_=.5, flut=.5):
    """wings: [(angle above the plane in degrees, width factor, sign)] each a strip from the rachis outwards"""
    n = len(P)
    side = unit(np.cross(D, [0, 0, 1.0]))
    up = np.cross(side, D)
    c, s = np.cos(roll * t)[:, None], np.sin(roll * t)[:, None]
    side, up = side * c + up * s, up * c - side * s
    L0 = cell["y1"] - .0
    y = t * L0
    for ang, wf, sg in wings:
        a = math.radians(ang)
        xm = (cell["x1"] if sg > 0 else cell["x0"])
        out = side * math.cos(a) * sg + up * math.sin(a)
        nn = unit(up * math.cos(a) - side * math.sin(a) * sg)
        V = np.stack([P, P + out * abs(xm) * scale * wf], 1)
        UV = np.stack([cell_uv(cell, np.zeros(n), y), cell_uv(cell, np.full(n, xm), y)], 1)
        nc = unit((V - cc) / crad)
        N = unit(np.repeat(nn[:, None], 2, 1) * (1 - round_) + nc * round_)
        col = np.zeros((n, 2, 4))
        col[..., 0] = np.clip(sway0 + (1 - sway0) * t[:, None] ** 1.5, 0, 1)
        col[:, 1, 1] = flut
        col[..., 2] = phase
        col[..., 3] = ao(V.reshape(-1, 3)).reshape(n, 2)
        i = np.arange(n - 1) * 2
        F = np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)])
        if sg < 0:
            F = F[:, ::-1]
        soup.add(V.reshape(-1, 3), N.reshape(-1, 3), UV.reshape(-1, 2), col.reshape(-1, 4), F)


def stub(soup, p, d, up, w, th, ln, cell, ao, phase, uvo, sway):
    """the sawn-off base of a leaf: a wedge with a flat cut"""
    d, up = unit(d), unit(up)
    s = unit(np.cross(d, up))
    up = np.cross(s, d)
    q = [p + s * sx * w * k + up * uz * th * k2 + d * l for l, k, k2 in ((0, .62, .6), (ln, .5, .5)) for sx, uz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    q = np.array(q)
    fs = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
    c = q.mean(0)
    for k, f in enumerate(fs):
        v = q[list(f)]
        n = unit(np.cross(v[1] - v[0], v[2] - v[0]))
        idx = [(0, 1, 2), (0, 2, 3)]
        if n @ (v.mean(0) - c) < 0:
            n = -n
            idx = [(0, 2, 1), (0, 3, 2)]
        x = np.array([-.10, .10, .10, -.10]) + uvo[0]
        y = (np.array([.08, .08, .40, .40]) if k < 4 else np.array([.46, .46, .60, .60])) + uvo[1]
        col = np.tile([sway, 0, phase, 1.0], (4, 1))
        col[:, 3] = ao(v) * (.55 if k < 4 else 1.0) * np.array([.7, .7, 1, 1])
        soup.add(v, np.tile(n, (4, 1)) * .75 + unit(v - c) * .25, cell_uv(cell, x, y), col, idx)


def build_feather(kind, sp, v, sheet):
    seed = sp.get("seed", 7) * 100 + v
    if sp.get("vary"):
        sp = {**sp, **sp["vary"][v]}
    rng = np.random.default_rng(seed)
    H, zc = sp["H"], sp["head"]                                    # head: height where the fronds leave
    tile = (sp["bark"]["wide"], sp["bark"]["high"])
    lean = rng.normal(0, sp.get("lean", .12), 2)
    top = np.array([lean[0], lean[1], zc])
    cells = sheet["cells"]
    good, old, bits = sp["cells"]["good"], sp["cells"].get("old", []), sp["cells"].get("bits")
    n = sp["fronds"]
    FL = sp["flen"]
    specs = []
    for i in range(n):
        f = i / (n - 1)                                            # 0 = the spear in the middle, 1 = the oldest
        az = i * 2.39996 + rng.normal(0, .12)
        e0 = math.radians(np.interp(f, *sp["elev"]) + rng.normal(0, 5))
        bend = math.radians(np.interp(f, *sp["bend"]) * rng.uniform(.8, 1.2))
        ln = FL * np.interp(f, [0, .12, .4, 1], [.72, .92, 1.0, .94]) * rng.uniform(.93, 1.05)
        rr, dz = np.interp(f, *sp["ringr"]), np.interp(f, *sp["ringz"])
        p0 = top + [math.cos(az) * rr, math.sin(az) * rr, dz]
        isold = len(old) and f > sp.get("oldfrom", .93) and rng.random() < .6
        specs.append(dict(p=p0, az=az, e=e0, b=bend, l=ln, c=int(rng.choice(old if isold else good)), side=rng.normal(0, .18), roll=rng.normal(0, .35), ph=rng.random(), f=f, jw=rng.uniform(-6, 6)))
    # height: scale the frond lengths of the upper half so that the tips end at H
    for _ in range(4):
        zt = max(frond_curve(s["p"], s["az"], s["e"], s["l"], s["b"], 8, rng, s["side"])[0][:, 2].max() for s in specs) + .12
        for s in specs:
            s["p"][2] += (H - zt)
        top[2] += H - zt
    mids, area = [], []
    for s in specs:
        P, D, t = frond_curve(s["p"], s["az"], s["e"], s["l"], s["b"], 8, rng, s["side"])
        mids.append((P[1:] + P[:-1]) / 2)
        area.append(np.full(8, cells[s["c"]]["area"] * (s["l"] / cells[s["c"]]["y1"]) ** 2 / 8))
    sh = K.Shade(np.concatenate(mids), np.concatenate(area), k=sp.get("ext", .5))
    ao = lambda q: np.clip(sh.open(q) * sp.get("aogain", 1.4), .06, 1)
    aow = lambda q: np.clip(sh.open(q) * 1.3 + .12, .06, 1)
    cc = top + [0, 0, sp.get("cz", -.3)]
    crad = np.array([FL, FL, FL * .8]) * .9
    lods = []
    prof = [(z if z <= 1.2 else z / sp["head"] * top[2], r) for z, r in sp["trunk"]]
    ztop = prof[-1][0]
    for lod in (0, 1):
        rings = np.unique(np.concatenate([[.0, .12, .3, .6, 1.0], np.linspace(1.0, ztop, sp.get("rings", 26) if lod == 0 else 5), [z for z, _ in prof]]))
        tk, tip, zz, C = trunk(prof, sp, tile, 18 if lod == 0 else 9, 0, aow, rng, rings, lean, sp.get("tbump", .0) if lod == 0 else 0)
        leaf = K.Soup()
        seg = sp.get("seg", (9, 5))[lod]
        use = specs if lod == 0 else [s for i, s in enumerate(specs) if i % sp.get("lod1skip", 4) != 3]
        for s in use:
            cell = cells[s["c"]]
            P, D, t = frond_curve(s["p"], s["az"], s["e"], s["l"], s["b"], seg, np.random.default_rng(1), s["side"])
            sc = s["l"] / cell["y1"]
            w = sp.get("wings", ((18, 1.0), (52, .85)))
            if lod == 0:
                wings = [(a + s["jw"] + (6 if sg > 0 else 0), f, sg) for a, f in w for sg in (-1, 1)]
            else:
                a = w[0][0] * .6 + w[-1][0] * .4
                wings = [(a + s["jw"], sp.get("lod1w", 1.12), sg) for sg in (-1, 1)]
            frond(leaf, cell, P, D, t, sc, wings, s["roll"], cc, crad, s["ph"], ao, .25, sp.get("round", .5), sp.get("flut", .5))
        if bits is not None:
            cb = cells[bits]
            r2 = np.random.default_rng(seed + 5)
            if lod == 0:
                m = sp.get("stubs", 70)
                z0, z1 = sp["shaft"]
                z0, z1 = z0 / sp["head"] * top[2], z1 / sp["head"] * top[2]
                pz, pr = np.array(prof).T
                for i in range(m):
                    f = i / (m - 1)
                    z = z0 + (z1 - z0) * f
                    az = i * 2.39996 + r2.normal(0, .08)
                    ax = np.array([np.interp(z, zz, C[:, 0]), np.interp(z, zz, C[:, 1]), z])
                    o = np.array([math.cos(az), math.sin(az), 0])
                    up = math.radians(np.interp(f, [0, 1], [38, 62]) + r2.normal(0, 5))
                    d = o * math.cos(up) + np.array([0, 0, math.sin(up)])
                    r = np.interp(z, pz, pr)
                    stub(leaf, ax + o * (r - .06), d, np.array([0, 0, 1.0]), sp.get("stubw", .085), sp.get("stubt", .045), r2.uniform(.16, .30) * sp.get("stubl", 1), cb, aow, 0, (r2.uniform(-.22, .22), r2.uniform(0, .2)), .22)
            # fruit stalks between the fronds
            for i in range(sp.get("fruit", 0)):
                az = i * 2.2 + r2.uniform(0, .8)
                y0, y1 = 1.1, cb["y1"]
                P, D, t = frond_curve(top + [math.cos(az) * .3, math.sin(az) * .3, r2.uniform(-.1, .25)], az, math.radians(r2.uniform(25, 60)), 1.75, math.radians(r2.uniform(80, 125)), 5 if lod == 0 else 2, r2, 0, 1.3)
                side = unit(np.cross(D, [0, 0, 1.0]))
                up = np.cross(side, D)
                for ro in ((.4, -1.1) if lod == 0 else (.4,)):
                    sd = side * math.cos(ro) + up * math.sin(ro)
                    hw = .38
                    k = len(P)
                    V = np.stack([P - sd * hw, P + sd * hw], 1)
                    y = y0 + (y1 - y0) * t
                    UV = np.stack([cell_uv(cb, np.full(k, -hw), y), cell_uv(cb, np.full(k, hw), y)], 1)
                    N = unit(np.repeat((up * math.cos(ro) - side * math.sin(ro))[:, None], 2, 1) * .5 + unit(V - cc) * .5)
                    col = np.zeros((k, 2, 4))
                    col[..., 0], col[..., 1], col[..., 2] = .25 + .2 * t[:, None], .1, .5
                    col[..., 3] = ao(V.reshape(-1, 3)).reshape(k, 2)
                    j = np.arange(k - 1) * 2
                    leaf.add(V.reshape(-1, 3), N.reshape(-1, 3), UV.reshape(-1, 2), col.reshape(-1, 4), np.concatenate([np.stack([j, j + 1, j + 3], 1), np.stack([j, j + 3, j + 2], 1)]))
        lods.append({f"bark_{kind}": tk.mesh(), f"leaves_{kind}": leaf.mesh()})
    return lods

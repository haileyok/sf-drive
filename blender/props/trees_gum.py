"""Bark of a blue gum, painted: smooth, in long plates that were shed at different times (cream, pale grey, blue-grey, mauve-brown), streaks along the
trunk, a rough brown stocking at the foot. The free scan of this bark is the foot of an old tree: its blotches run nowhere and look like stone on a trunk.

The picture is WIDE m round the trunk and HIGH m along it, from the bottom:
  0 .. STOCK                 rough bark at the foot, ragged at its upper end
  STOCK .. STOCK + LOOP      smooth bark; its end fits its beginning, trees_grow.fold() lets it run on for ever
  + SPARE                    the beginning of the loop again, for the texture filter
  the last RIBBON m          strips of dead bark, fibres along the picture's width: for the ribbons that hang from the trunk"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


WIDE, STOCK, LOOP, SPARE, RIBBON = 1.6, 1.6, 2.8, .05, .35
HIGH = STOCK + LOOP + SPARE + RIBBON
LINE = 1.12                                                          # the rough bark ends about here
PX = 640                                                             # per metre: 1024 x 3072


def srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lin2srgb(c):
    return np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def lin(h):
    return srgb2lin([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def field(rng, shape, sx, sy):
    """smooth noise that repeats both ways, mean 0, deviation 1; sx, sy = size of its grains in metres"""
    f = np.fft.rfft2(rng.normal(size=shape))
    y, x = np.fft.fftfreq(shape[0])[:, None] * PX * sy, np.fft.rfftfreq(shape[1])[None] * PX * sx
    a = np.fft.irfft2(f * np.exp(-2 * (x * x + y * y)), shape)
    return (a - a.mean()) / a.std()


def smooth_bark(rng):
    """the loop: albedo (linear), height in mm, roughness"""
    H, W = int(LOOP * PX), int(WIDE * PX)
    y, x = np.mgrid[0:H, 0:W] / PX
    sway = field(rng, (H, W), .30, .80) * .013 + field(rng, (H, W), .06, .35) * .003        # plates follow the grain, and the grain wanders
    edge = field(rng, (H, W), .012, .035) * .55 + field(rng, (H, W), .004, .009) * .30 + field(rng, (H, W), .03, .10) * .8
    tint = field(rng, (H, W), .07, .50)
    base = lin("#87817b")
    col = np.broadcast_to(base, (H, W, 3)).copy()
    h = np.zeros((H, W))
    age = np.ones((H, W))                                            # 1 = the oldest skin, 0 = shed this summer
    # colours by age, old to fresh
    skins = [("#64564b", .95), ("#776a5f", .85), ("#6f7172", .70), ("#838687", .60), ("#94908a", .45), ("#9a8c78", .35), ("#afa592", .20), ("#c0b49a", .08), ("#9c8466", .10)]
    share = np.array([.16, .16, .19, .16, .11, .09, .07, .03, .03])
    order = []
    for k in range(120):
        q = rng.choice(len(skins), p=share)
        l = float(np.exp(rng.uniform(np.log(.18), np.log(1.35))))
        order.append((q, l, l * rng.uniform(.045, .12) + .012, rng.uniform(0, WIDE), rng.uniform(0, LOOP)))
    order.sort(key=lambda o: -o[1] + rng.normal(0, .25))             # large plates first, small ones on top
    for q, l, w, x0, y0 in order:
        dx = (x + sway - x0 + WIDE / 2) % WIDE - WIDE / 2
        dy = (y - y0 + LOOP / 2) % LOOP - LOOP / 2
        t = np.clip(np.abs(dy) / l, 0, 1)
        lean = rng.uniform(-.03, .03)
        half = w * (1 - t ** 2.6) ** .55
        d = half - np.abs(dx - lean * dy) + edge * .011                 # metres inside the plate, ragged
        m = np.clip(d * PX * .8 + .5, 0, 1) * (t < 1)
        if m.max() <= 0:
            continue
        c, a = lin(skins[q][0]) * rng.uniform(.90, 1.10), skins[q][1]
        # the newest skin is brightest along one side, where the plate came off last
        side = np.clip(.5 + dx / (2 * w) * rng.choice([-1, 1]), 0, 1)[..., None]
        c = c * (.93 + .14 * side)
        soft = m[..., None] * rng.uniform(.75, 1.0)
        col = col * (1 - soft) + c * soft
        new = age * (1 - m) + a * m
        step = (a - .5) * 1.3
        h = h * (1 - m) + (h * .35 + step) * m
        rim = np.exp(-(d * PX / 2.2) ** 2) * (t < 1)                   # a dark seam where one skin ends
        col = col * (1 - (.34 * rim * rng.uniform(.3, 1.0))[..., None])
        age = new
    # streaks along the grain: fine fibres, rain that carried tannin down, a bloom of grey
    fib = field(rng, (H, W), .0016, .055) * .5 + field(rng, (H, W), .004, .16) * .6 + field(rng, (H, W), .016, .5) * .7
    fib = map_coordinates(fib, [y * PX, (x + sway * 1.0) * PX], order=1, mode="grid-wrap")
    col = col * np.exp(.13 * fib + .07 * tint)[..., None]
    rain = np.clip(field(rng, (H, W), .008, .42) - 1.25, 0, None)
    rain = map_coordinates(rain, [y * PX, (x + sway) * PX], order=1, mode="grid-wrap")
    k = np.clip(rain * .7, 0, .75)[..., None]
    col = col * (1 - k) + col * lin("#6e5340") / lin("#a39c92") * k
    run = np.clip(field(rng, (H, W), .022, .75) - .75, 0, 1)               # broad brown runs, where water comes down after every rain
    run = map_coordinates(run, [y * PX, (x + sway) * PX], order=1, mode="grid-wrap") * (.55 + .45 * np.clip(fib * .5 + .5, 0, 1))
    k = np.clip(run * .8, 0, .7)[..., None]
    col = col * (1 - k) + col * lin("#75614f") / lin("#a8a49c") * k
    bloom = np.clip(field(rng, (H, W), .10, .45) * .22 + .06, 0, .30)[..., None]
    col = col * (1 - bloom) + (lin("#908f8d") * .6 + .4 * (col @ [.2126, .7152, .0722])[..., None]) * bloom
    # pores: short dashes across the grain; few healed eyes
    pore = np.clip(field(rng, (H, W), .0045, .0012) - 2.3, 0, 1) * np.clip(field(rng, (H, W), .10, .20) + .6, 0, 1)
    col = col * (1 - .38 * np.clip(pore * 1.6, 0, 1))[..., None]
    h = h + .10 * fib - .35 * pore
    h = h + .5 * field(rng, (H, W), .05, .30)                          # soft muscles of the wood
    dust = field(rng, (H, W), .0012, .0022) * .6 + field(rng, (H, W), .003, .006) * .5 + field(rng, (H, W), .0008, .0010) * .4
    col = col * np.exp(.060 * dust)[..., None]
    h = h + .06 * dust
    # strips of dead bark that still cling, thin and dark, with their shadow
    for k in range(13):
        l, w = rng.uniform(.10, .45), rng.uniform(.004, .013)
        x0, y0, lean = rng.uniform(0, WIDE), rng.uniform(0, LOOP), rng.uniform(-.06, .06)
        dx = (x + 1.4 * sway - x0 + WIDE / 2) % WIDE - WIDE / 2
        dy = (y - y0 + LOOP / 2) % LOOP - LOOP / 2
        t = np.clip(np.abs(dy) / l, 0, 1)
        half = w * (1 - t ** 3) ** .6 * (1 + .35 * edge)
        d = (half - np.abs(dx - lean * dy)) * PX
        m = np.clip(d * .7 + .5, 0, 1) * (t < 1)
        sh = np.clip((half - np.abs(dx - lean * dy - .004)) * PX * .35 + .6, 0, 1) * (t < 1) * (1 - m)
        col = col * (1 - .55 * sh[..., None])
        col = col * (1 - m[..., None]) + lin("#5f4d42") * rng.uniform(.8, 1.35) * np.exp(.22 * fib)[..., None] * m[..., None]
        h = h + 2.2 * m
    crack = np.clip(field(rng, (H, W), .0022, .10) - 2.55, 0, 1) * 1.4
    col = col * (1 - .6 * np.clip(crack, 0, 1))[..., None]
    h = h - 1.2 * np.clip(crack, 0, 1)
    return col, h, .62 + .10 * age + .02 * fib


def rough_bark(rng, H, W, fibres=None):
    """persistent bark: flat fibrous ridges between long cracks; repeats round the trunk only as far as the noise does, which is all the way"""
    y, x = np.mgrid[0:H, 0:W] / PX
    sway = field(rng, (H, W), .12, .30) * .012
    warp = lambda a: map_coordinates(a, [y * PX, (x + sway) * PX], order=1, mode="grid-wrap")
    big = warp(field(rng, (H, W), .020, .24))
    mid = warp(field(rng, (H, W), .008, .12))
    fine = warp(field(rng, (H, W), .0014, .040)) * .7 + field(rng, (H, W), .0011, .006) * .55
    ridge = 1 - np.exp(-np.abs(big) * 2.4) * .95                      # cracks where the field changes its sign
    ridge = ridge * (1 - .38 * np.exp(-np.abs(mid) * 3.6))
    lay = field(rng, (H, W), .03, .05)
    h = 7.0 * ridge + .55 * fine + 1.0 * lay * ridge
    top, deep, red = lin("#6a5e54"), lin("#2d2620"), lin("#64493a")
    r = np.clip(ridge * 1.25 + .12, 0, 1)[..., None]
    col = deep * (1 - r) + top * r
    k = np.clip(field(rng, (H, W), .05, .12) * .3 + .22, 0, .6)[..., None]
    col = col * (1 - k) + col * (red / top) * k
    col = col * np.exp(.17 * fine + .12 * lay)[..., None]
    if fibres is not None:                                            # the grain of a scanned bark over it
        a = fibres((H, W))
        col, h = col * a[..., None], h + 2.0 * (a - 1)
    return col, h, np.full((H, W), .92)


def scan_fibres(file):
    """light and dark of a scanned, fibrous bark, mean 1, twice round the trunk"""
    import PIL.Image as PI
    a = srgb2lin(np.asarray(PI.open(file).convert("RGB").resize((int(WIDE * PX / 2),) * 2, PI.LANCZOS)) / 255.) @ [.2126, .7152, .0722]
    a = a / gaussian_filter(a, 40, mode="wrap")
    a = np.clip(a, .45, 1.30) ** .8
    return lambda shape: np.tile(a, (shape[0] // a.shape[0] + 1, shape[1] // a.shape[1] + 1))[:shape[0], :shape[1]]


def paint(seed=4, fibres=None):
    rng = np.random.default_rng(seed)
    c, h, r = smooth_bark(rng)
    n, W = len(c), c.shape[1]
    s, sp, rb = int(round(STOCK * PX)), int(round(SPARE * PX)), int(round(RIBBON * PX))
    take = np.arange(-s, n + sp) % n                                 # rows by height above the picture's bottom
    c, h, r = c[take], h[take], r[take]
    # stocking: over the smooth bark up to a ragged line, in tongues that run up
    C, Hh, R = rough_bark(rng, n, W, fibres)                                  # as large as the loop, so that nothing of it repeats
    y, x = np.mgrid[0:s, 0:W] / PX
    g = lambda sx, a: field(rng, (8, W), sx, 1.0)[0] * a
    line = LINE + g(.30, .16) + g(.06, .11) + g(.022, .13) + g(.009, .06)
    d = line[None] - y + field(rng, (n, W), .008, .05)[:s] * .035
    m = np.clip(d / .012, 0, 1) * (line[None] > 0)
    thin = np.clip(d / .55, 0, 1)                                      # tongues are thinner than the bark at the ground
    k = m[..., None]
    c[:s] = c[:s] * (1 - k) + C[:s] * (1.18 - .18 * thin)[..., None] * k
    h[:s] = h[:s] * (1 - m) + (1.6 + Hh[:s] * (.35 + .65 * thin)) * m
    r[:s] = r[:s] * (1 - m) + R[:s] * m
    seam = np.exp(-(d / .006) ** 2)
    c[:s] *= (1 - .45 * seam)[..., None]
    # dead strips: fibres along the picture's width
    H2 = int(WIDE * PX)
    f = field(rng, (H2, H2), .0016, .09)
    a = lin("#665040") * np.exp(.20 * f + .16 * field(rng, (H2, H2), .012, .25))[..., None]
    a = np.swapaxes(a, 0, 1)[:rb]
    c = np.concatenate([c, a])
    h = np.concatenate([h, .5 * np.swapaxes(f, 0, 1)[:rb]])
    r = np.concatenate([r, np.full((rb, W), .88)])
    return c[::-1], h[::-1], r[::-1]                                  # pictures begin at the top


def bark(name, sp, out, fibres=None):
    """files of the three maps, as trees_scan.bark() gives them"""
    import PIL.Image as PI
    c, h, r = paint(sp.get("seed", 4), scan_fibres(fibres) if fibres else None)
    g = (c @ [.2126, .7152, .0722])[..., None]
    c = (g + (c - g) * sp.get("sat", .88)) * sp.get("light", 1.08)
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2, np.gradient(h, axis=0)
    k = PX / 1000 * sp.get("bump", 1.0)                              # mm per pixel -> slope
    n = np.dstack([-gx * k, gy * k, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    cav = h - gaussian_filter(h, 9, mode=("nearest", "wrap"))
    ao = np.clip(1 + cav * .16, .35, 1)
    c = c * (.80 + .20 * ao)[..., None]
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    f = {}
    for m, a, s in (("c", lin2srgb(np.clip(c, 0, 1)), "albedo"), ("n", n * .5 + .5, "normal"), ("orm", np.dstack([ao, r, 0 * r]), "orm")):
        PI.fromarray(u8(a)).save(out / f"{name}_{s}.png")
        f[m] = str(out / f"{name}_{s}.png")
    return f


if __name__ == "__main__":                                           # a look at it without Blender: python trees_gum.py folder
    import sys
    from pathlib import Path
    o = Path(sys.argv[1])
    f = bark("gum", {}, o, Path.home() / "scratch-ref/sf-drive/raw/props/tex/metasequoia_bark/metasequoia_bark_diff_2k.jpg")
    import PIL.Image as PI
    a = np.asarray(PI.open(f["c"])) / 255.
    n = np.asarray(PI.open(f["n"])) / 255. * 2 - 1
    s = np.clip(n @ (np.array([-.55, .45, .70]) / np.linalg.norm([-.55, .45, .70])), 0, 1) / .70 * .75 + .30
    lit = lin2srgb(np.clip(srgb2lin(a) * s[..., None] * 1.5, 0, 1))
    PI.fromarray((lit * 255).astype(np.uint8)).save(o / "gum_lit.png")
    q = srgb2lin(a)
    print("albedo", q.reshape(-1, 3).mean(0).round(3), "smooth part", (q[450:2200] @ [.2126, .7152, .0722]).mean().round(3), np.percentile(q[450:2200] @ [.2126, .7152, .0722], [5, 50, 95]).round(3))

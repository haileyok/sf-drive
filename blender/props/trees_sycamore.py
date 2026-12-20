"""Bark of a London plane, painted: it comes off in scales. The oldest skin is grey-brown, under it lies an olive one, under that the cream of this year;
a scale has a rounded, ragged outline, lies a millimetre or two above the next skin and throws a small shadow on it. The free scan of this bark has its
light and dark baked flat and looks like scratched concrete up close. WIDE m round the trunk and HIGH m along it; the picture repeats both ways."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import trees_gum as TG

WIDE, HIGH, PX = 1.0, 2.0, 1024


def field(rng, sx, sy):
    """smooth noise that repeats both ways, mean 0, deviation 1; sx, sy = size of its grains in metres"""
    shape = int(HIGH * PX), int(WIDE * PX)
    f = np.fft.rfft2(rng.normal(size=shape))
    y, x = np.fft.fftfreq(shape[0])[:, None] * PX * sy, np.fft.rfftfreq(shape[1])[None] * PX * sx
    a = np.fft.irfft2(f * np.exp(-2 * (x * x + y * y)), shape)
    return (a - a.mean()) / a.std()


def pieces(rng, x, y, size, tall=1.3):
    """the bark split into pieces about `size` m wide: number of the piece per pixel, centres, metres to the nearest crack"""
    n = max(8, int(WIDE * HIGH / (size * size * tall)))
    c = np.stack([rng.uniform(0, WIDE, n), rng.uniform(0, HIGH / tall, n)], 1)
    for _ in range(2):                                               # apart from each other, but not evenly
        d, i = cKDTree(c, boxsize=(WIDE, HIGH / tall)).query(c, 2)
        v = c - c[i[:, 1]]
        v = (v + np.array([WIDE, HIGH / tall]) / 2) % [WIDE, HIGH / tall] - np.array([WIDE, HIGH / tall]) / 2
        c = (c + v * np.clip(.35 * size / np.maximum(d[:, 1:], 1e-6) - .3, 0, .5)) % [WIDE, HIGH / tall]
    q = np.stack([x.ravel() % WIDE, (y / tall).ravel() % (HIGH / tall)], 1)
    d, i = cKDTree(c, boxsize=(WIDE, HIGH / tall)).query(q, 2, workers=4)
    return i[:, 0].reshape(x.shape), c * [1, tall], ((d[:, 1] - d[:, 0]) / 2).reshape(x.shape), i[:, 1].reshape(x.shape)


def paint(seed=7):
    """albedo (linear), height in mm, roughness"""
    rng = np.random.default_rng(seed)
    H, W = int(HIGH * PX), int(WIDE * PX)
    y, x = (np.mgrid[0:H, 0:W] + .5) / PX
    at = lambda f, c: f[(c[:, 1] * PX).astype(int) % H, (c[:, 0] * PX).astype(int) % W]
    wx = field(rng, .055, .07) * .0095 + field(rng, .014, .017) * .0032 + field(rng, .0042, .005) * .0011
    wy = field(rng, .055, .07) * .0095 + field(rng, .014, .017) * .0032 + field(rng, .0042, .005) * .0011
    patch, slow = field(rng, .10, .19), field(rng, .16, .42)            # where much has come off
    big, cb, _, _ = pieces(rng, x + wx * 1.3, y + wy * 1.3, .105, 1.5)
    small, cs, crack, other = pieces(rng, x + wx, y + wy, .038, 1.25)
    under, cu, crack2, other2 = pieces(rng, x + wy * 1.1, y + wx * 1.1, .070, 1.4)
    # what is gone: whole pieces, small ones round the large ones
    gone = (.95 * at(patch, cs) + .45 * rng.normal(size=len(cs)))[small] + (.55 * rng.normal(size=len(cb)))[big]
    old = gone < np.quantile(gone, .47)                                 # the oldest skin is still there
    gone2 = (.75 * at(patch, cu) + .55 * at(slow, cu) + .60 * rng.normal(size=len(cu)))[under]
    mid = gone2 < np.quantile(gone2[~old], .60)                         # the olive one
    # nothing thinner than a few millimetres survives, no hole smaller than that either
    clean = lambda m, s: gaussian_filter(m.astype(float), s, mode="wrap") > .5
    old, mid = clean(old, 1.5), clean(mid, 1.7)
    inside = lambda m: distance_transform_edt(np.tile(m, (3, 3)))[H:2 * H, W:2 * W] / PX * 1000       # mm to the edge
    io, oo, im, om = inside(old), inside(~old), inside(mid), inside(~mid)
    fine = field(rng, .0011, .0018) * .55 + field(rng, .0028, .0045) * .6
    grain = field(rng, .0014, .030) * .5 + field(rng, .005, .09) * .5
    lin = TG.lin
    tone = lambda n, k, s: (np.exp(rng.normal(0, s, len(n)))[k])[..., None]
    # colours
    C = np.where(np.clip(.5 + .8 * field(rng, .05, .09), 0, 1)[..., None] > .5, lin("#b9b08b"), lin("#aba888"))
    C = gaussian_filter(C, (5, 5, 0), mode="wrap") * np.exp(.022 * grain + .040 * fine + .09 * slow + .05 * field(rng, .012, .018))[..., None]
    k = np.clip(.55 + .5 * field(rng, .04, .08), 0, 1)[..., None]
    M = (lin("#87866a") * k + lin("#978c70") * (1 - k)) * tone(cu, under, .11) * np.exp(.045 * grain + .07 * fine + .06 * field(rng, .010, .014))[..., None]
    O = lin("#746a55") * tone(cs, small, .13) * tone(cb, big, .09) * np.exp(.12 * fine + .07 * grain + .08 * field(rng, .012, .016))[..., None]
    k = np.clip(field(rng, .035, .05) - .7, 0, 1)[..., None] * .55       # grey-green bloom on the old skin
    O = O * (1 - k) + lin("#7d8070") * k
    col = np.where(mid[..., None], M, C)
    # each skin is darker and dirtier along the edge that came free first; the rim of a scale is worn pale
    col = np.where(old[..., None], O * (1 + .30 * np.exp(-(io / 1.3) ** 2) * np.clip(.6 + .6 * field(rng, .010, .010), 0, 1.4))[..., None], col)
    # height: a scale curls up along part of its edge
    curl = np.clip(.4 + .9 * field(rng, .022, .022), 0, 1.6)
    soft = lambda m: gaussian_filter(m.astype(float), .8, mode="wrap")
    ho = (1.7 + .5 * tone(cs, small, .25)[..., 0] + .9 * curl * np.exp(-(io / 4) ** 2)) * soft(old)
    hm = (1.1 + .5 * curl * np.exp(-(im / 4) ** 2)) * soft(mid)
    h = ho + hm + .10 * fine * (1 + old) + .05 * grain + .25 * field(rng, .03, .05)
    # cracks between scales that are both still there: some open, some only a line
    pair = np.sin(small * 12.9898 + other * 78.233 + np.minimum(small, other) * 3.1) * .5 + .5
    open_ = np.where(pair > .45, np.clip(1.25 - crack * 1000 / (.5 + 1.0 * pair), 0, 1), 0) * old
    pair2 = np.sin(under * 7.13 + other2 * 41.7 + np.minimum(under, other2) * 2.3) * .5 + .5
    line2 = np.where(pair2 > .60, np.clip(1.1 - crack2 * 1000 / .7, 0, 1), 0) * mid * ~old
    h = h - 1.5 * open_ - .45 * line2
    col = col * (1 - .62 * open_ - .34 * line2)[..., None]
    # shadow under the edges: all round a little, below a scale more, for the light comes from above (rows run upwards here)
    drop = lambda m, mm: np.clip(np.roll(gaussian_filter(m.astype(float), 1.4, mode="wrap"), -int(round(mm * PX / 1000)), 0) - m, 0, 1)
    low = ~old
    sh = low * (.50 * np.exp(-oo / 1.7) + .45 * drop(old, 2.6)) + low * ~mid * (.30 * np.exp(-om / 1.5) + .28 * drop(mid, 2.0))
    col = col * (1 - np.clip(sh, 0, .74))[..., None]
    warm = np.clip(low * np.exp(-oo / 5.0) * .22, 0, 1)[..., None]       # fresh wood next to the edge is a little warmer
    col = col * (1 - warm) + col * np.array([1.12, 1.0, .82]) * warm
    # pores in rows across, pits, a few green-grey crusts
    pore = np.clip(field(rng, .0036, .0011) - 2.35, 0, 1) * np.clip(field(rng, .05, .02) + .5, 0, 1.2)
    col = col * (1 - .40 * np.clip(pore * 1.5, 0, 1))[..., None]
    h = h - .30 * pore
    crust = np.clip((field(rng, .007, .007) + .8 * field(rng, .04, .05) - 2.5) * 2.2, 0, 1)[..., None] * .7
    col = col * (1 - crust) + lin("#a3a78d") * np.exp(.1 * fine)[..., None] * crust
    h = h + .35 * crust[..., 0]
    rough = np.where(old, .90, np.where(mid, .80, .70)) + .03 * fine + .05 * crust[..., 0]
    return col, h, rough


def bark(name, sp, out):
    """files of the three maps, as trees_scan.bark() gives them"""
    import PIL.Image as PI
    c, h, r = paint(sp.get("seed", 7))
    g = (c @ [.2126, .7152, .0722])[..., None]
    c = (g + (c - g) * sp.get("sat", 1.0)) * sp.get("light", 1.0)
    c, h, r = c[::-1], h[::-1], r[::-1]                                # pictures begin at the top
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    k = PX / 1000 * sp.get("bump", 1.0)                              # mm per pixel -> slope
    n = np.dstack([-gx * k, gy * k, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    cav = h - gaussian_filter(h, 7, mode="wrap")
    ao = np.clip(1 + cav * .30, .30, 1)
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    f = {}
    for m, a, s in (("c", TG.lin2srgb(np.clip(c, 0, 1)), "albedo"), ("n", n * .5 + .5, "normal"), ("orm", np.dstack([ao, np.clip(r, 0, 1), 0 * r]), "orm")):
        PI.fromarray(u8(a)).save(out / f"{name}_{s}.png")
        f[m] = str(out / f"{name}_{s}.png")
    return f


if __name__ == "__main__":                                           # a look at it without Blender: python trees_sycamore.py folder
    import sys
    from pathlib import Path
    import PIL.Image as PI
    o = Path(sys.argv[1])
    f = bark("plane", {}, o)
    a, n, q = (np.asarray(PI.open(f[k])) / 255. for k in ("c", "n", "orm"))
    n = n * 2 - 1
    A = TG.srgb2lin(a)
    print("albedo", A.reshape(-1, 3).mean(0).round(3), np.percentile(A @ [.2126, .7152, .0722], [5, 50, 95]).round(3))
    # a trunk 0.4 m thick in low sun from the left, 1.0 m of it at 1000 pixels per metre
    R, S = .2, 1000
    v = np.linspace(-.985, .985, int(2 * R * S))
    u = np.arcsin(v)
    yy, uu = np.meshgrid(np.arange(1000) / 1000 * PX, (u * R + .5) * PX, indexing="ij")
    get = lambda t: np.dstack([map_coordinates(t[..., i], [yy, uu], order=1, mode="grid-wrap") for i in range(3)])
    al, no, or_ = get(A), get(n), get(q)
    T, N = np.stack([np.cos(u), 0 * u, -np.sin(u)], 1)[None], np.stack([np.sin(u), 0 * u, np.cos(u)], 1)[None]
    wn = no[..., :1] * T + no[..., 1:2] * np.array([0, 1, 0]) + no[..., 2:] * N
    wn /= np.linalg.norm(wn, axis=2, keepdims=True)
    pics = []
    for sun, amb in (((-.75, .45, .48), .28), ((0, 1, .25), .75)):
        s = np.array(sun) / np.linalg.norm(sun)
        lit = al * (np.clip(wn @ s, 0, 1)[..., None] * (1.25 if amb < .5 else .35) + amb * (.6 + .4 * wn[..., 1:2]) * or_[..., :1])
        pics.append((np.clip(TG.lin2srgb(np.clip(lit * 1.25, 0, 1)), 0, 1) * 255).astype(np.uint8))
    flat = (np.asarray(PI.open(f["c"]).resize((500, 1000), PI.LANCZOS)))
    PI.fromarray(np.concatenate(pics + [flat], 1)).save(o / "plane_lit.png")

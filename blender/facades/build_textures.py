"""Facade texture layers -> public/assets/facades/{a,n}_{layer}.webp

a_*: albedo, sRGB. Tintable layers are neutralised to a mean of 0.5 linear (the shader multiplies by tint * gain).
n_*: R,G tangent-space normal xy (+y up), B roughness.
Rows are flipped so that v = 0 (first row) is the bottom of the wall. All layers tile, except the atlases.

  ~/scratch-ref/sf-drive/venv/bin/python blender/facades/build_textures.py [layer ...]

Sources: CC0 materials from ambientCG in ~/scratch-ref/sf-drive/raw/facades/acg (see docs/CREDITS.md) and numpy height fields.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

N = 1024
RAW = os.path.expanduser("~/scratch-ref/sf-drive/raw/facades/acg/")
# Open Font Licence fonts, used only to draw the lettering; the fonts are not shipped
FONTS = os.path.expanduser("~/scratch-ref/sf-drive/raw/facades/fonts/")
OUT = os.environ.get("SF_FACADES", os.path.join(os.path.dirname(__file__), "../../public/assets/facades/"))
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- helpers
def lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def lum(a):
    return a @ np.array([0.2126, 0.7152, 0.0722])


def acg(name, kind):
    f = glob.glob(f"{RAW}{name}/*_{kind}.jpg")
    if not f:
        return None
    im = Image.open(f[0]).convert("RGB")
    a = np.asarray(im, np.float32) / 255
    if a.shape[0] * 2 == a.shape[1]:
        a = np.concatenate([a, a])
    if a.shape[:2] != (N, N):
        a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((N, N), Image.LANCZOS), np.float32) / 255
    return a


def rng(seed):
    return np.random.default_rng(seed)


def noise(seed, beta=2.0, lo=1, hi=N, ax=1.0, ay=1.0):
    """Tiling noise with a 1/f^(beta/2) spectrum between the frequencies lo and hi (cycles per tile), mean 0, sd 1.
    ax > 1 stretches it along x, ay > 1 along y."""
    f = np.fft.fft2(rng(seed).standard_normal((N, N)))
    k = np.fft.fftfreq(N) * N
    r = np.sqrt((k[None, :] * ax) ** 2 + (k[:, None] * ay) ** 2)
    amp = np.where((r >= lo) & (r <= hi), np.maximum(r, 1e-6) ** (-beta / 2), 0)
    a = np.real(np.fft.ifft2(f * amp))
    return (a - a.mean()) / (a.std() + 1e-9)


def blur(a, s):
    return ndi.gaussian_filter(a, s, mode="wrap")


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# image coordinates: X right, Y UP in metres
def grid(size):
    x = (np.arange(N) + 0.5) / N * size
    y = (N - np.arange(N) - 0.5) / N * size
    return np.meshgrid(x, y)


def normal_from_height(h, size, wrap=True):
    px = size / N
    m = "wrap" if wrap else "nearest"
    hp = np.pad(h, 1, mode=m if wrap else "edge")
    dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2 * px)
    dy = (hp[:-2, 1:-1] - hp[2:, 1:-1]) / (2 * px)
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def cavity(h, size, radius_m, strength):
    """Ambient occlusion of a height field, from how far a point lies under its blurred surroundings."""
    s = radius_m / size * N
    d = np.zeros_like(h)
    for k in (0.35, 1.0):
        d += np.maximum(blur(h, s * k) - h, 0) / (radius_m * k)
    return np.clip(1 - strength * d, 0.05, 1)


def combine(n1, n2, k=1.0):
    n = np.stack([n1[..., 0] + k * n2[..., 0], n1[..., 1] + k * n2[..., 1], n1[..., 2] * n2[..., 2]], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def src_normal(name, k=1.0):
    n = acg(name, "NormalGL") * 2 - 1
    n[..., :2] *= k
    n[..., 2] = np.sqrt(np.clip(1 - n[..., 0] ** 2 - n[..., 1] ** 2, 0.05, 1))
    return n


def neutral(a, sat=0.35, target=0.5):
    """Linear albedo scaled to a mean of `target`, with most of its own hue removed."""
    m = a.reshape(-1, 3).mean(0)
    a = a / m
    g = lum(a)[..., None]
    a = g + (a - g) * sat
    return a / a.mean() * target


def grey(a):
    return np.repeat(a[..., None], 3, -1)


REPORT = {}


def save(name, albedo, n, rough):
    a = (srgb(albedo) * 255 + 0.5).astype(np.uint8)[::-1]
    nr = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, np.clip(rough, 0, 1)], -1)
    b = (np.clip(nr, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
    Image.fromarray(a).save(f"{OUT}a_{name}.webp", quality=82, method=6)
    Image.fromarray(b).save(f"{OUT}n_{name}.webp", quality=86, method=6)
    sz = [os.path.getsize(f"{OUT}{p}_{name}.webp") // 1024 for p in "an"]
    print(f"{name:12s} albedo {sz[0]:4d} KB  normal {sz[1]:4d} KB  mean linear {albedo.reshape(-1, 3).mean(0).round(3)}", flush=True)


# ---------------------------------------------------------------- painted wood
def paint_detail(seed, along="x"):
    """Brush marks, faint chalking and dirt of old exterior paint: (albedo factor, height in m)."""
    brush = noise(seed, 0.9, 30, 460, 0.07 if along == "x" else 1, 1 if along == "x" else 0.07)
    chalk = noise(seed + 1, 2.4, 1, 60)
    return 1 + 0.018 * brush + 0.035 * chalk, 0.00007 * brush + 0.00005 * noise(seed + 2, 1.2, 60, 500)


def boards(size, count, seed, profile, butt=True):
    """Horizontal boards. profile(f, e) gives the height for the fraction f of the exposure from the board's lower edge."""
    X, Y = grid(size)
    e = size / count
    idx = np.floor(Y / e).astype(int) % count
    f = Y / e - np.floor(Y / e)
    r = rng(seed)
    dh, tone = r.uniform(-0.0012, 0.0012, count), 1 + r.normal(0, 0.02, count)
    h = profile(f, e) + dh[idx]
    t = tone[idx]
    if butt:
        for i in range(count):
            two, x0 = r.random() >= 0.75, r.uniform(0, size)
            if (i * 5 + 2) % count % 3:   # boards are 4 to 5 m long, so two rows in three show none here, and paint has filled the joints of the others
                continue
            for _ in range(1):
                d = np.abs((X - x0 + size / 2) % size - size / 2)
                m = (idx == i)
                h = np.where(m, h - (0.0022 if two else 0.0014) * np.exp(-((d / 0.0012) ** 2)), h)
                side = ((X - x0) % size) < size * 0.45
                t = np.where(m & side, t * (1 + r.normal(0, 0.012)), t)
    return X, Y, f, idx, h, t


def siding(name, size, count, seed, profile, rough0):
    X, Y, f, idx, h, tone = boards(size, count, seed, profile)
    d, dh = paint_detail(seed)
    grain = noise(seed + 5, 1.3, 12, 300, 0.05, 1)
    h = h + dh + 0.00012 * grain
    ao = cavity(h, size, 0.012, 1.7)
    dirt = sstep(0.75, 1.0, f) * 0.10 + sstep(0.12, 0.0, f) * 0.05
    dirt *= 0.6 + 0.4 * np.clip(noise(seed + 7, 1.6, 2, 60, 0.4, 1), -1, 1.5)
    a = tone * d * ao * (1 - np.clip(dirt, 0, 1))
    # hairline cracks and nail heads
    a *= 1 - 0.10 * sstep(2.4, 3.2, noise(seed + 9, 0.6, 60, 500, 0.06, 1))
    alb = grey(a)
    alb[..., 2] *= 1 - 0.12 * np.clip(dirt * 4, 0, 1)
    save(name, neutral(alb, 1.0), normal_from_height(blur(h, 0.7), size), rough0 + 0.05 * noise(seed + 3, 1.5, 2, 200) * 0.5 + 0.1 * dirt * 5)


def l_lap():
    def prof(f, e):
        return 0.0135 * (1 - f) ** 1.0 * sstep(0, 0.035, f) + 0.0015
    siding("lap", 1.6, 14, 11, prof, 0.52)


def l_drop():
    def prof(f, e):
        w = 0.030 / e  # cove at the top of each board
        c = np.clip((f - (1 - w)) / w, 0, 1)
        return 0.011 - 0.0095 * np.sin(np.clip(c, 0, 1) * np.pi / 2) ** 0.8 - 0.004 * sstep(0.02, 0.0, f)
    siding("drop", 1.6, 9, 21, prof, 0.5)


def shingles(name, size, nx, ny, seed, shape, natural=False):
    X, Y = grid(size)
    w, e = size / nx, size / ny
    r = rng(seed)
    best = np.full((N, N), -1.0)
    tone = np.ones((N, N))
    toneT = 1 + r.normal(0, 0.05 if not natural else 0.13, (ny, nx))
    lift = r.uniform(0, 0.003, (ny, nx))
    for row in range(-1, ny + 2):
        off = 0.5 * (row % 2)
        ci = np.floor(X / w - off).astype(int)
        fx = X / w - off - ci - 0.5  # -.5...5
        y0 = row * e
        fy = (Y - y0) / e
        under = shape(fx)  # lower edge of the shingle in units of e above y0
        inside = (fy >= under) & (fy < 2.2) & (np.abs(fx) < 0.488)
        h = 0.010 + lift[row % ny, ci % nx] - 0.0052 * fy
        better = inside & (h > best)
        best = np.where(better, h, best)
        tone = np.where(better, toneT[row % ny, ci % nx], tone)
    h = np.maximum(best, -0.001)
    d, dh = paint_detail(seed, "y")
    grain = noise(seed + 5, 1.2, 14, 320, 1, 0.06)
    h = h + dh + (0.0005 if natural else 0.00012) * grain
    ao = cavity(h, size, 0.012, 1.6)
    a = tone * d * ao * (1 + (0.07 if natural else 0.012) * grain)
    save(name, neutral(grey(a), 1.0), normal_from_height(blur(h, 0.7), size), 0.58 + 0.04 * noise(seed + 3, 1.5, 2, 200))


def l_fish():
    shingles("fish", 1.2, 8, 9, 31, lambda fx: 0.55 - np.sqrt(np.clip(0.25 - fx**2, 0, 1)) * 1.1)


def l_shake():
    c = lin(acg("WoodSiding011", "Color"))
    a = neutral(c, 0.55)
    n = src_normal("WoodSiding011", 0.9)
    save("shake", a, n, 0.82 + 0.05 * noise(35, 1.5, 2, 200, 1, 0.1))


def l_slat():
    """Clear cedar or ipe cladding, natural colour."""
    size, cnt = 1.4, 10
    X, Y = grid(size)
    e = size / cnt
    f = Y / e - np.floor(Y / e)
    idx = np.floor(Y / e).astype(int) % cnt
    src = lin(acg("Wood049", "Color"))
    r = rng(5)
    out = np.zeros_like(src)
    for i in range(cnt):
        m = idx == i
        s = np.roll(src, (r.integers(0, N), r.integers(0, N)), (0, 1))
        out[m] = (s * r.uniform(0.75, 1.25))[m]
    gap = sstep(0.03, 0.05, f) * sstep(0.97, 0.95, f)
    h = 0.012 * gap + 0.0002 * noise(6, 1.2, 20, 400, 0.06, 1)
    out = out / out.reshape(-1, 3).mean(0) * np.array([0.30, 0.165, 0.085])
    out *= (0.12 + 0.88 * gap)[..., None]
    save("slat", out, normal_from_height(blur(h, 0.6), size), 0.55 + 0.05 * noise(8, 1.5, 4, 200, 0.2, 1) + 0.3 * (1 - gap))


def l_trim():
    d, dh = paint_detail(41, "x")
    a = d * (1 + 0.02 * noise(44, 2.2, 1, 12))
    a *= 1 - 0.05 * sstep(1.6, 2.6, noise(45, 1.3, 8, 300))
    save("trim", neutral(grey(a), 1.0), normal_from_height(dh * 1.4, 1.0), 0.46 + 0.05 * noise(43, 1.6, 2, 200))


# ---------------------------------------------------------------- mineral
def l_stucco():
    c = neutral(lin(acg("Plaster001", "Color")), 0.3)
    n = combine(src_normal("Plaster003", 0.75), src_normal("Plaster001", 0.8))
    m = 1 + 0.05 * noise(51, 2.4, 1, 24) + 0.02 * noise(52, 1.2, 20, 400)
    # hairline cracks along the zero line of a low-frequency noise
    z = noise(53, 2.2, 2, 80)
    crack = np.exp(-((z / (np.abs(np.gradient(z)[0]) + np.abs(np.gradient(z)[1]) + 1e-6) / 0.6) ** 2)) * sstep(0.6, 1.4, noise(54, 2, 1, 8))
    m *= 1 - 0.18 * crack
    save("stucco", neutral(c * m[..., None], 1.0), n, 0.82 + 0.04 * noise(55, 1.5, 2, 100))


def l_brick(name, src, k=1.0, mean=None, sat=1.0, tint=False):
    c = lin(acg(src, "Color"))
    ao = acg(src, "AmbientOcclusion")
    if ao is not None:
        c = c * (0.55 + 0.45 * ao)
    if tint:
        c = neutral(c, 0.25)
    else:
        g = lum(c)[..., None]
        c = g + (c - g) * sat
        if mean is not None:
            c = c / lum(c).mean() * mean
    r = acg(src, "Roughness")[..., 0]
    save(name, c, src_normal(src, k), np.clip(r * 0.6 + 0.35, 0.45, 0.95))


def l_brick_red():
    l_brick("brickred", "Bricks101", 1.0, 0.125, 0.82)


def l_brick_dark():
    l_brick("brickdark", "Bricks059", 0.9, 0.085, 0.85)


def l_brick_buff():
    l_brick("brickbuff", "Bricks105", 1.0, 0.27, 0.7)


def l_brick_paint():
    l_brick("brickpaint", "Bricks060", 1.0, tint=True)


def ashlar(name, size, courses, across, seed, joint, depth, bevel, base, rough0, tone_sd, stagger=0.5):
    X, Y = grid(size)
    ch, bw = size / courses, size / across
    row = np.floor(Y / ch).astype(int)
    off = stagger * (row % 2)
    col = np.floor(X / bw - off).astype(int)
    fx = (X / bw - off - col) * bw
    fy = (Y / ch - row) * ch
    d = np.minimum(np.minimum(fx, bw - fx), np.minimum(fy, ch - fy))
    r = rng(seed)
    tone = 1 + r.normal(0, tone_sd, (courses, across))
    hue = r.normal(0, tone_sd * 0.25, (courses, across))
    t, u = tone[row % courses, col % across], hue[row % courses, col % across]
    h = depth * sstep(joint / 2, joint / 2 + bevel, d)
    tilt = r.normal(0, 0.0012, (courses, across, 2))
    h = h + tilt[row % courses, col % across, 0] * (fx / bw - 0.5) + tilt[row % courses, col % across, 1] * (fy / ch - 0.5)
    ao = cavity(h, size, max(0.012, bevel), 1.3)
    a = base * (t * ao)[..., None]
    a[..., 0] *= 1 + u
    a[..., 2] *= 1 - u
    grime = sstep(joint / 2 + bevel + 0.03, joint / 2, d) * 0.12
    a *= (1 - grime * (0.7 + 0.5 * np.clip(noise(seed + 3, 1.8, 2, 60), -1, 1)))[..., None]
    return a, h


def l_ashlar():
    """Limestone, sandstone or terracotta blocks; tinted."""
    b = neutral(lin(acg("Concrete034", "Color")), 0.2) * 0.6 + 0.4 * neutral(lin(acg("Travertine009", "Color")), 0.4)
    b *= (1 + 0.04 * noise(61, 1.4, 6, 400) + 0.05 * noise(62, 2.2, 1, 12))[..., None]
    a, h = ashlar("ashlar", 2.4, 5, 3, 63, 0.006, 0.006, 0.005, b, 0.7, 0.045)
    n = combine(normal_from_height(blur(h, 0.7), 2.4), src_normal("Plaster001", 0.45))
    save("ashlar", neutral(a, 1.0), n, 0.68 + 0.04 * noise(64, 1.5, 2, 200))


def l_granite():
    """Rusticated granite base courses; tinted."""
    g = lin(acg("Granite005B", "Color"))
    b = neutral(np.roll(g, 300, 0), 0.5)
    b *= (1 + 0.05 * noise(71, 2.0, 1, 30))[..., None]
    a, h = ashlar("granite", 2.4, 4, 2, 73, 0.012, 0.024, 0.022, b, 0.6, 0.05)
    n = combine(normal_from_height(blur(h, 0.8), 2.4), normal_from_height(0.0009 * noise(74, 1.3, 20, 400), 2.4), 0.6)
    save("granite", neutral(a, 1.0), n, 0.6 + 0.05 * noise(75, 1.4, 4, 300))


def l_concrete():
    c = neutral(lin(acg("Concrete034", "Color")), 0.3)
    c = c * (1 + 0.05 * noise(81, 2.3, 1, 20))[..., None]
    save("concrete", neutral(c, 1.0), src_normal("Concrete034", 1.0), 0.72 + 0.05 * noise(82, 1.6, 2, 200))


def l_boardform():
    c = neutral(lin(acg("Concrete014", "Color")), 0.3)
    X, Y = grid(2.4)
    # panel joints and tie holes, 1.2 x 0.8 m panels
    d = np.minimum(np.abs((X + 0.6) % 1.2 - 0.6), np.abs((Y + 0.4) % 0.8 - 0.4))
    h = -0.006 * np.exp(-((d / 0.004) ** 2))
    rr = np.hypot((X % 0.6) - 0.3, (Y % 0.4) - 0.2)
    h -= 0.012 * sstep(0.017, 0.012, rr)
    ao = cavity(h, 2.4, 0.01, 1.2)
    n = combine(normal_from_height(blur(h, 0.7), 2.4), src_normal("Concrete014", 0.8))
    save("boardform", neutral(c * ao[..., None], 1.0), n, 0.7 + 0.05 * noise(83, 1.6, 2, 200))


# ---------------------------------------------------------------- roofs and metal
def l_tar():
    c = lin(acg("Gravel043", "Color"))
    m = 1 + 0.16 * noise(91, 2.4, 1, 16) + 0.05 * noise(92, 1.2, 10, 300)
    a = neutral(c * m[..., None], 0.6)
    save("tar", a, src_normal("Gravel043", 0.8), 0.86 + 0.04 * noise(93, 1.5, 2, 100))


def l_membrane():
    """Rolled roofing with a silver or white coat: seams every metre, patches, ponding stains. 4 m."""
    size = 4.0
    X, Y = grid(size)
    c = neutral(lin(acg("Asphalt031", "Color")), 0.2)
    seam = np.abs((X + 0.5) % 1.0 - 0.5)
    lap = ((np.abs((Y + 2 * (np.floor(X) % 2)) % 4.0 - 2)))
    h = 0.004 * sstep(0.0, 0.006, X % 1.0) * sstep(0.12, 0.09, X % 1.0) + 0.0006 * noise(101, 1.2, 40, 500)
    h += 0.003 * sstep(0.10, 0.07, lap)
    stain = np.clip(noise(102, 2.6, 1, 40), -1.6, 1.8)
    ring = np.exp(-((noise(103, 2.8, 1, 14) - 0.7) / 0.06) ** 2)
    m = 1 + 0.09 * stain - 0.12 * ring - 0.10 * np.exp(-((seam / 0.02) ** 2)) + 0.03 * noise(104, 1.1, 30, 500)
    a = neutral((0.25 + 0.75 * c / 0.5) * m[..., None], 0.5)
    a[..., 2] *= 1 - 0.05 * np.clip(stain, 0, 1)
    save("membrane", a, normal_from_height(blur(h, 0.7), size), 0.72 + 0.08 * stain * 0.5)


def l_asphshingle():
    """Three-tab and laminated asphalt shingles, 2.4 m: 17 courses of 141 mm."""
    size, ny = 2.4, 17
    X, Y = grid(size)
    e = size / ny
    row = np.floor(Y / e).astype(int) % ny
    f = Y / e - np.floor(Y / e)
    r = rng(111)
    h = 0.006 * (1 - f)
    t = np.ones((N, N))
    for i in range(ny):
        m = row == i
        x = r.uniform(0, 0.3)
        edges = []
        while x < size:
            edges.append(x)
            x += r.uniform(0.10, 0.26)
        edges = np.array(edges)
        k = np.searchsorted(edges, X[m]) % len(edges)
        t[m] = (1 + r.normal(0, 0.14, len(edges)))[k]
        h[m] += (r.uniform(0, 0.003, len(edges)))[k]
    gran = noise(112, 0.5, 120, 512)
    ao = cavity(h, size, 0.012, 1.6)
    a = t * ao * (1 + 0.16 * gran + 0.06 * noise(113, 2.2, 1, 20))
    save("asphshingle", neutral(grey(np.clip(a, 0.05, 2.5)), 1.0), normal_from_height(blur(h + 0.0004 * gran, 0.7), size), np.full((N, N), 0.9))


def l_clay():
    c = lin(acg("RoofingTiles014A", "Color"))
    ao = acg("RoofingTiles014A", "AmbientOcclusion")
    c = c * (0.3 + 0.7 * ao)
    c = c / lum(c).mean() * 0.135
    save("clay", c, src_normal("RoofingTiles014A", 1.0), np.full((N, N), 0.78))


def l_corr():
    size, waves = 1.216, 16
    X, Y = grid(size)
    h = 0.009 * np.sin(X / size * waves * 2 * np.pi)
    c = neutral(lin(acg("CorrugatedSteel005", "Color")), 0.4)
    streak = noise(121, 1.6, 3, 200, 1, 0.05)
    ao = 0.72 + 0.28 * sstep(-0.009, 0.005, h)
    lapy = np.exp(-(((Y - 0.02) / 0.004) ** 2))
    a = c * (ao * (1 + 0.05 * streak) * (1 - 0.5 * lapy))[..., None]
    save("corr", neutral(a, 0.7), normal_from_height(h, size), 0.42 + 0.08 * noise(122, 1.8, 2, 100))


# ---------------------------------------------------------------- atlases
class Relief:
    """A drawing board in metres that collects a height field, a tint mask and glass."""

    def __init__(self, w, h, px_w, px_h):
        self.w, self.h = w, h
        x = (np.arange(px_w) + 0.5) / px_w * w
        y = (px_h - np.arange(px_h) - 0.5) / px_h * h
        self.X, self.Y = np.meshgrid(x, y)
        self.H = np.zeros_like(self.X)
        self.glass = np.zeros_like(self.X)
        self.metal = np.zeros_like(self.X)
        self.tone = np.ones_like(self.X)
        self.px = w / px_w

    def rect_d(self, x0, y0, x1, y1):
        """Signed distance to a rectangle, positive inside."""
        return np.minimum(np.minimum(self.X - x0, x1 - self.X), np.minimum(self.Y - y0, y1 - self.Y))

    def arch_d(self, x0, y0, x1, y1):
        r = (x1 - x0) / 2
        cx, cy = (x0 + x1) / 2, y1 - r
        d = np.minimum(np.minimum(self.X - x0, x1 - self.X), self.Y - y0)
        return np.where(self.Y > cy, r - np.hypot(self.X - cx, self.Y - cy), d)

    def panel(self, d, depth=0.010, mould=0.022, raise_=0.007, field=0.045):
        """Recessed panel with a moulding around it and a raised field."""
        self.H -= np.where(d > 0, sstep(0, mould, d) * depth - 0.004 * np.sin(np.clip(d / mould, 0, 1) * np.pi), 0)
        self.H += np.where(d > mould, sstep(mould + 0.004, mould + field, d) * raise_, 0)

    def pane(self, d, depth=0.018, mould=0.012):
        self.H -= np.where(d > 0, sstep(0, mould, d) * depth, 0)
        self.glass = np.maximum(self.glass, sstep(mould * 0.7, mould, d))

    def groove(self, dist, w=0.004, depth=0.005):
        self.H -= depth * np.exp(-((dist / w) ** 2))

    def bump(self, d, height, bevel):
        self.H += height * sstep(0, bevel, d)

    def finish(self, seed, rough=0.45):
        s = self.px
        def g(a, k):
            return ndi.gaussian_filter(a, k / s, mode="nearest")
        ao = np.clip(1 - 1.5 * np.maximum(g(self.H, 0.006) - self.H, 0) / 0.006 - 1.1 * np.maximum(g(self.H, 0.02) - self.H, 0) / 0.02, 0.12, 1)
        hp = np.pad(ndi.gaussian_filter(self.H, 0.6), 1, mode="edge")
        n = np.stack([-(hp[1:-1, 2:] - hp[1:-1, :-2]) / (2 * s), -(hp[:-2, 1:-1] - hp[2:, 1:-1]) / (2 * s), np.ones_like(self.H)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        ph, pw = self.H.shape
        d = 1 + 0.03 * noise(seed, 1.6, 2, 200)[:ph, :pw] + 0.02 * noise(seed + 1, 1.0, 20, 400, 0.08, 1)[:ph, :pw]
        a = 0.5 * self.tone * d * ao
        a = a * (1 - self.glass) + 0.012 * self.glass
        r = rough + 0.05 * noise(seed + 2, 1.6, 2, 200)[:ph, :pw]
        r = r * (1 - self.glass) + 0.06 * self.glass
        r = r * (1 - self.metal) + 0.25 * self.metal
        n[..., :2] *= (1 - self.glass)[..., None]
        return grey(a), n, r


def paste(dst, src, x, y):
    for d, s in zip(dst, src):
        d[y:y + s.shape[0], x:x + s.shape[1]] = s


def l_doors():
    """4 x 2 doors of 0.95 x 2.2 m, 256 x 512 px each. Row 0 is the top row of the image."""
    dst = [np.zeros((N, N, 3)), np.zeros((N, N, 3)), np.zeros((N, N))]
    W, H = 0.95, 2.2
    def knob(r, x, y=1.0):
        d = 0.028 - np.hypot(r.X - x, r.Y - y)
        r.bump(d, 0.03, 0.02)
        r.metal = np.maximum(r.metal, sstep(0, 0.004, d)); r.tone = np.where(d > 0, 0.9, r.tone)
        e = r.rect_d(x - 0.02, y - 0.11, x + 0.02, y + 0.09)
        r.tone = np.where((e > 0) & (d <= 0), 0.7, r.tone); r.metal = np.maximum(r.metal, (e > 0) * 1.0)
    out = []
    for i in range(8):
        r = Relief(W, H, 256, 512)
        c = W / 2
        if i == 0:  # Italianate: tall arched light over two panels
            r.pane(r.arch_d(0.17, 1.02, W - 0.17, 2.05)); r.panel(r.rect_d(0.15, 0.58, W - 0.15, 0.92)); r.panel(r.rect_d(0.15, 0.14, W - 0.15, 0.50)); knob(r, 0.08)
        elif i == 1:  # pair of narrow doors with arched lights
            for x0, x1 in ((0.05, c - 0.02), (c + 0.02, W - 0.05)):
                r.pane(r.arch_d(x0 + 0.06, 0.95, x1 - 0.06, 2.02)); r.panel(r.rect_d(x0 + 0.05, 0.16, x1 - 0.05, 0.82))
            r.groove(r.X - c, 0.003, 0.012); knob(r, c + 0.07)
        elif i == 2:  # craftsman: three small lights, dentil shelf, long panels
            for k in range(3):
                x0 = 0.14 + k * (W - 0.28) / 3
                r.pane(r.rect_d(x0 + 0.012, 1.72, x0 + (W - 0.28) / 3 - 0.012, 2.04))
                r.panel(r.rect_d(x0 + 0.015, 0.2, x0 + (W - 0.28) / 3 - 0.015, 1.55), raise_=0)
            r.bump(r.rect_d(0.1, 1.61, W - 0.1, 1.66), 0.03, 0.006); knob(r, 0.075)
        elif i == 3:  # modern: horizontal grooves and a slot light
            for k in range(1, 9):
                r.groove(r.Y - k * 0.244, 0.003, 0.006)
            r.pane(r.rect_d(0.68, 0.25, 0.80, 1.95)); r.bump(r.rect_d(0.1, 0.7, 0.13, 1.5), 0.04, 0.008); r.metal = np.maximum(r.metal, r.rect_d(0.1, 0.7, 0.13, 1.5) > 0)
        elif i == 4:  # six panels
            for x0, x1 in ((0.12, c - 0.05), (c + 0.05, W - 0.12)):
                r.panel(r.rect_d(x0, 0.2, x1, 0.82)); r.panel(r.rect_d(x0, 0.95, x1, 1.62)); r.panel(r.rect_d(x0, 1.75, x1, 2.05))
            knob(r, 0.07)
        elif i == 5:  # apartment house: big light behind wrought iron
            r.pane(r.rect_d(0.13, 0.35, W - 0.13, 2.06)); r.panel(r.rect_d(0.15, 0.1, W - 0.15, 0.27), raise_=0)
            iron = np.zeros_like(r.X)
            for k in range(1, 6):
                iron = np.maximum(iron, sstep(0.011, 0.005, np.abs(r.X - (0.13 + k * (W - 0.26) / 6))))
            for y in (0.62, 1.2, 1.78):
                iron = np.maximum(iron, sstep(0.012, 0.006, np.abs(r.Y - y)))
            for y in (0.91, 1.49):
                iron = np.maximum(iron, sstep(0.011, 0.005, np.abs(np.hypot(r.X - c, r.Y - y) - 0.16)))
            iron *= r.rect_d(0.13, 0.35, W - 0.13, 2.06) > 0
            r.glass *= 1 - iron; r.H += iron * 0.02; r.tone = np.where(iron > 0.5, 0.12, r.tone); knob(r, 0.07)
        elif i == 6:  # steel service door
            r.pane(r.rect_d(0.32, 1.5, 0.63, 1.95)); r.panel(r.rect_d(0.02, 0.02, W - 0.02, 0.28), depth=-0.002, raise_=0)
            r.metal = np.maximum(r.metal, (r.rect_d(0.02, 0.02, W - 0.02, 0.28) > 0) * 0.8); knob(r, 0.08)
        else:  # aluminium shop door
            r.pane(r.rect_d(0.07, 0.14, W - 0.07, 2.08), depth=0.02, mould=0.006); b = r.rect_d(0.07, 1.0, W - 0.07, 1.05); r.glass *= b < 0; r.bump(b, 0.05, 0.01); r.metal = np.maximum(r.metal, b > 0)
        edge = r.rect_d(0, 0, W, H)
        r.H -= 0.006 * sstep(0.008, 0, edge)
        paste(dst, r.finish(130 + i, 0.42), (i % 4) * 256, (i // 4) * 512)
    save("doors", *dst)


def l_garage():
    """2 x 2 garage doors of 2.6 x 2.3 m, 512 px each."""
    dst = [np.zeros((N, N, 3)), np.zeros((N, N, 3)), np.zeros((N, N))]
    W, H = 2.6, 2.3
    for i in range(4):
        r = Relief(W, H, 512, 512)
        if i == 0:  # sectional, 4 x 4 raised panels, top row glazed
            for a in range(4):
                for b in range(4):
                    x0, y0 = 0.05 + a * (W - 0.1) / 4, b * H / 4
                    d = r.rect_d(x0 + 0.06, y0 + 0.08, x0 + (W - 0.1) / 4 - 0.06, y0 + H / 4 - 0.08)
                    if b == 3: r.pane(d, 0.015)
                    else: r.panel(d, 0.009, 0.03, 0.008, 0.06)
            for b in range(1, 4): r.groove(r.Y - b * H / 4, 0.005, 0.012)
        elif i == 1:  # carriage doors, V-grooved boards, small lights, strap hinges
            for k in range(1, 26): r.groove(r.X - k * W / 26, 0.004, 0.005)
            for x0, x1 in ((0.02, W / 2 - 0.01), (W / 2 + 0.01, W - 0.02)):
                fr = r.rect_d(x0, 0.02, x1, H - 0.02)
                m = (fr > 0) & (fr < 0.12); r.H = np.where(m, 0.022, r.H)
                bar = (np.abs(r.Y - 1.45) < 0.06) & (fr > 0); r.H = np.where(bar, 0.022, r.H)
                n = 4; ww = (x1 - x0 - 0.24) / n
                for k in range(n):
                    r.pane(r.rect_d(x0 + 0.12 + k * ww + 0.02, 1.54, x0 + 0.12 + (k + 1) * ww - 0.02, H - 0.17), 0.02)
            r.groove(r.X - W / 2, 0.005, 0.02)
            for y in (0.35, 1.45):
                for x0, x1 in ((0.03, 0.55), (W - 0.55, W - 0.03)):
                    d = r.rect_d(x0, y - 0.022, x1, y + 0.022); r.bump(d, 0.006, 0.003); r.tone = np.where(d > 0, 0.08, r.tone)
        elif i == 2:  # tilt-up plywood door with battens
            for k in range(1, 9): r.groove(r.X - k * W / 9, 0.006, 0.006)
            fr = r.rect_d(0.03, 0.03, W - 0.03, H - 0.03); r.H = np.where((fr > 0) & (fr < 0.10), 0.015, r.H)
            d = r.rect_d(W / 2 - 0.09, 0.42, W / 2 + 0.09, 0.47); r.bump(d, 0.03, 0.01); r.metal = np.maximum(r.metal, d > 0)
            r.H += 0.0004 * noise(150, 1.2, 10, 300, 1, 0.06)[:512, :512]
        else:  # roll-up steel slats
            s = 0.075
            r.H += 0.008 * np.abs(np.sin(r.Y / s * np.pi)) ** 0.7
            d = r.rect_d(0.0, 0.0, W, 0.09); r.H = np.where(d > 0, 0.012, r.H)
            r.metal[:] = 0.35
        r.H -= 0.008 * sstep(0.014, 0, r.rect_d(0, 0, W, H))
        paste(dst, r.finish(160 + i, 0.45), (i % 2) * 512, (i // 2) * 512)
    save("garage", *dst)


def l_ornament():
    """Four strips of cast and carved ornament, each 1024 x 256 px and 1.6 x 0.4 m; they tile along x.
    From the top of the image: swags, rosette panels, acanthus scroll, sunburst."""
    dst = [np.zeros((N, N, 3)), np.zeros((N, N, 3)), np.zeros((N, N))]
    W, H = 1.6, 0.4
    for i in range(4):
        r = Relief(W, H, 1024, 256)
        X, Y = r.X, r.Y
        r.bump(np.minimum(Y - 0.0, 0.03 - Y), 0.012, 0.010); r.bump(np.minimum(Y - 0.37, 0.4 - Y), 0.012, 0.010)
        if i == 0:
            p = 0.4; x = (X % p) - p / 2
            c = 0.29 - 0.17 * (1 - (x / (p / 2)) ** 2)
            t = 0.035 * (0.45 + 0.75 * (1 - (x / (p / 2)) ** 2))
            d = t - np.abs(Y - c)
            leaf = 0.5 + 0.5 * np.sin(x * 190 + np.sign(Y - c) * 1.4) * np.cos((Y - c) * 130)
            r.H += np.where(d > 0, np.sqrt(np.clip(d / t, 0, 1)) * (0.016 + 0.010 * leaf), 0)
            xx = (X + p / 2) % p - p / 2
            for rad, hh, yy in ((0.038, 0.022, 0.29), (0.020, 0.018, 0.225), (0.014, 0.015, 0.18), (0.010, 0.012, 0.145)):
                r.H = np.maximum(r.H, hh * np.sqrt(np.clip(1 - (np.hypot(xx, Y - yy) / rad) ** 2, 0, 1)))
        elif i == 1:
            p = 0.4; x = (X % p) - p / 2; y = Y - 0.2
            d = np.minimum(0.165 - np.abs(x), 0.14 - np.abs(y)); r.panel(d, 0.012, 0.022, 0)
            rr, th = np.hypot(x, y), np.arctan2(y, x)
            pet = 0.105 * (0.72 + 0.28 * np.abs(np.cos(th * 4)))
            r.H += np.where(rr < pet, 0.020 * np.sqrt(np.clip(1 - (rr / pet) ** 2, 0, 1)) * (0.65 + 0.35 * np.abs(np.cos(th * 4)) ** 0.5), 0)
            r.H += 0.012 * np.sqrt(np.clip(1 - (rr / 0.026) ** 2, 0, 1))
        elif i == 2:
            p = 0.8; x = X % p
            for s, x0 in ((1, 0.2), (-1, 0.6)):
                dx, dy = x - x0, (Y - 0.2) * s
                rr, th = np.hypot(dx, dy), np.arctan2(dy, dx)
                sp = (rr - 0.018 * ((th / (2 * np.pi)) % 1) * 2.6) % 0.047
                r.H += np.where(rr < 0.135, 0.016 * np.sqrt(np.clip(1 - ((sp - 0.0235) / 0.015) ** 2, 0, 1)), 0)
            stem = 0.2 + 0.125 * np.sin(X / p * 2 * np.pi + np.pi / 2)
            t = 0.018 + 0.012 * np.abs(np.sin(X * 24))
            d = t - np.abs(Y - stem); r.H = np.maximum(r.H, np.where(d > 0, 0.02 * np.sqrt(np.clip(d / t, 0, 1)) * (0.7 + 0.3 * np.sin(X * 150)), 0))
        else:
            x, y = X - 0.8, Y - 0.03
            rr, th = np.hypot(x * 0.5, y), np.arctan2(y, x * 0.5)
            ray = np.abs(np.sin(th * 9))
            r.H += np.where((rr > 0.07) & (rr < 0.34), 0.016 * ray**0.6, 0) + np.where(rr < 0.07, 0.02 * np.sqrt(np.clip(1 - (rr / 0.07) ** 2, 0, 1)), 0)
        paste(dst, r.finish(170 + i, 0.5), 0, i * 256)
    save("ornament", *dst)


# invented names by the room behind them (SHOP_ROOMS in src/buildings/layers.ts has the same order and numbers)
SIGNS = [
    "Spanner & Daughters Hardware|HERB & ROOT|The Button Drawer|PAINT & GLASS|LAMPS LAMPS LAMPS|KITCHEN WARES|The Paper Heron|TOYS|VITAMINS|HOUSEWARES|DRY GOODS|PHARMACY|Wobbly Wheel Variety|LOCKSMITH  KEYS|Wag & Whistle Pet Supply|Tall Order Shelving",  # shelves
    "Velvet Moth|Stitch & Bobbin|SHOES|Hat Trick Hats|Little Socks|BRIDAL|THRIFT|SECOND HAND CLOTHING|TAILOR & ALTERATIONS|STARCHED CLEANERS",  # clothes
    "COFFEE|Little Crumb Bakery|Slow Drip Society|MORNING LOAF|TEA ANNEX|Gelato Piccino|Donut Parliament|JUICE|BOBA BUREAU|Crepe Errant|Teacup & Saucer|PIE",  # cafe
    "Taqueria Ola Chica|Forno Nonna Pia|PHO LANTERN|Jade Kettle|SUSHI NAMIKO|Thai Basil Boat|NOODLE HOUSE|The Briny Pail|Patty Parade|El Comal Azul|SALT & EMBER|KIKU RAMEN|Mama Odile|TIN SPOON DINER|Saffron Cart|DUMPLINGS|Trattoria Zitta|SMOKE ALLEY BBQ|Curry Leaf Lane|Crab & Lemon",  # restaurant
    "SUDS & SPIN LAUNDROMAT|WASH DRY FOLD|Bubble Time Laundry|COIN LAUNDRY|LAUNDROMAT",  # laundromat
    "BARBER SHOP|NAILS & SPA|Shear Mischief Salon|Beard & Brothers|HAIR|INKWELL TATTOO|Skin & Lash",  # barber
    "Gallery Oblique|FLOWERS|OPTICIAN|FRAMES & PRINTS|Blue Door Ceramics|Small Hours Gallery|POSTERS & PRINTS|PLANTS|Room for Lamps",  # gallery
    "TIDEWRACK LIQUORS|ALCOVE MARKET|FRESH PRODUCE|LIQUOR & DELI|CORNER GROCERY|7 DAY MARKET|Mercado Girasol|TOBACCO  NEWS|Sunny Side Produce",  # corner store
    "WINE BAR|The Barnacle Tap|NIGHT HERON|COCKTAILS|Low Tide Lounge",  # bar
    "The Crooked Spine Books|USED BOOKS",  # books and records
    "FOR LEASE",  # empty
]


def l_signs():
    """96 names in three sheets of 2 x 16 (names0 to names2), each name 512 x 64 px. White letters on black; the shader colours them."""
    names = [s for g in SIGNS for s in g.split("|")]
    assert len(names) == 96, len(names)
    pick = sorted(glob.glob(FONTS + "*.ttf"))
    print("sign fonts:", [os.path.basename(p) for p in pick][:20], "names per room:", [g.count("|") + 1 for g in SIGNS])
    for c in range(3):
        im = Image.new("L", (N * 2, N * 2), 0)
        d = ImageDraw.Draw(im)
        for i, s in enumerate(names[c * 32:(c + 1) * 32]):
            f = pick[(i * 7 + c * 5) % len(pick)]
            if "Monoton" in f:   # letters made of hairlines: nobody can read them from across the street
                f = [q for q in pick if any(n in q for n in ("Righteous", "Limelight", "Abril"))][i % 3]
            if s.isupper() and any(q in f for q in ("Lobster", "Pacifico")):
                s = s.title().replace("Bbq", "BBQ")   # capitals only don't suit handwriting
            size = 92
            while True:
                ft = ImageFont.truetype(f, size)
                b = d.textbbox((0, 0), s, font=ft)
                if b[2] - b[0] < 900 and b[3] - b[1] < 84:
                    break
                size -= 3
            x, y = (i % 2) * 1024 + 512, (i // 2) * 128 + 64
            # hairlines get as thick as a sign painter would make them, or they are gone ten metres away
            m = Image.new("L", (1024, 128), 0); ImageDraw.Draw(m).text((512 - (b[0] + b[2]) / 2, 64 - (b[1] + b[3]) / 2), s, fill=255, font=ft)
            e = ndi.distance_transform_edt(np.asarray(m) > 127); t = 2 * np.percentile(e[(e > 0) & (e == ndi.maximum_filter(e, 5))], 60)
            d.text((x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2), s, fill=255, font=ft, stroke_width=max(0, min(2, int(np.ceil((8 - t) / 2)))), stroke_fill=255)
        flat = np.zeros((N, N, 3), np.uint8); flat[..., :2] = 128; flat[..., 2] = 102
        Image.fromarray((np.asarray(im.resize((N, N), Image.LANCZOS))[::-1])).convert("RGB").save(os.path.join(OUT, f"a_names{c}.webp"), lossless=True, exact=True)
        Image.fromarray(flat).save(os.path.join(OUT, f"n_names{c}.webp"), lossless=True)


LAYERS = dict(lap=l_lap, drop=l_drop, stucco=l_stucco, trim=l_trim, brickred=l_brick_red, brickdark=l_brick_dark, brickbuff=l_brick_buff,
              brickpaint=l_brick_paint, ashlar=l_ashlar, granite=l_granite, concrete=l_concrete, boardform=l_boardform, fish=l_fish, shake=l_shake,
              slat=l_slat, corr=l_corr, tar=l_tar, membrane=l_membrane, asphshingle=l_asphshingle, clay=l_clay, doors=l_doors, garage=l_garage,
              ornament=l_ornament, signs=l_signs)

if __name__ == "__main__":
    for k in sys.argv[1:] or LAYERS:
        LAYERS[k]()

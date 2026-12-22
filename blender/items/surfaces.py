"""The shared surfaces of all items: CC0 scans and a few drawn ones, packed like tools/pack_ground.py. At most 32.

  <n>_c.webp  colour divided by its mean and scaled to 0.3: albedo = c / 0.3 * tint, so the tint is the true average colour
  <n>_d.webp  normal x, normal y (OpenGL), roughness offset around 0.5
  <n>_h.webp  height, which also breaks up dirt and wear
layers.json holds the order (the layer number of `isurf`), sizes in metres, and what shows where a surface is worn or dirty.

  venv/bin/python -I blender/items/surfaces.py [name ...]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("SF_RAW", Path.home() / "scratch-ref/sf-drive/raw"))
OUT = Path(os.environ["SURF_OUT"]) if os.environ.get("SURF_OUT") else REPO / "public/assets/items/surf"
S, MEAN = 1024, 0.3
Z = int(os.environ.get("SURF_SIZE") or S)       # size of what is written: the scans give 2048 (the engine takes them whole), what is drawn is drawn at S and enlarged
STEEL, RUST, GREY = (.42, .41, .39), (.17, .065, .025), (.09, .078, .062)

# name: source (acg/ph/fn), metres, then options.
#   crop   part of the picture that is used (made to tile again)      nrm    strength of the normals
#   flat   how much of the slow brightness drift goes                 con    contrast of the colour
#   turn   quarter turn, so that the grain runs along v everywhere
#   under  (linear colour, metalness, roughness) where it is worn     dirt   linear colour of what settles on it
L = {
    "grime": ("acg:SurfaceImperfections015", .65, {}),
    "paint": ("ph:green_metal_rust", .8, dict(under=(STEEL, .8, .45), con=.6)),
    "steel": ("acg:Metal009", .3, dict(under=(RUST, .1, .85), con=.6, turn=1)),
    "galv": ("fn:galv", .35, dict(under=(RUST, .1, .85), dirt=(.215, .205, .19))),     # what settles on zinc is its own pale, dull oxide
    "rust": ("acg:Metal056C", .45, dict(under=(STEEL, .9, .4), con=.8)),
    "plastic": ("acg:Plastic010", .5, dict(under=((.55, .55, .53), 0, .75), scratch=.5)),
    "plastic_grain": ("acg:Plastic018A", .25, dict(under=((.5, .5, .48), 0, .8), nrm=.8)),
    "film": ("fn:film", .8, dict(under=((.5, .5, .5), 0, .5))),
    "rubber": ("acg:Rubber004", .5, dict(con=.22, under=((.12, .12, .115), 0, .95))),
    "plywood": ("ph:plywood", .5, dict(turn=1, under=((.33, .22, .12), 0, .85))),
    "wood": ("acg:Wood089", .6, dict(turn=1, under=((.36, .24, .13), 0, .85), con=1.1)),
    "wood_grey": ("ph:rough_wood", .5, dict(under=((.38, .27, .16), 0, .85))),
    "wood_finish": ("ph:walnut_veneer", .9, dict(under=((.4, .27, .15), 0, .8))),
    "wood_paint": ("acg:PaintedWood008A", .6, dict(turn=1, under=((.32, .23, .14), 0, .85))),
    "chipboard": ("acg:Chipboard005", .3, dict(under=((.5, .36, .2), 0, .9), con=1.2)),
    "cardboard": ("acg:Cardboard002", .4, dict(under=((.52, .37, .22), 0, .95), con=.8, blotch=.05)),
    "paper": ("acg:Paper005", .35, dict(under=((.6, .58, .54), 0, .95))),
    "canvas": ("ph:rough_linen", .27, dict(under=((.5, .48, .43), 0, 1), blotch=.06)),
    "fleece": ("ph:polar_fleece", .27, dict(nrm=1.6, con=1.4, under=((.5, .48, .45), 0, 1))),
    "quilt": ("acg:Fabric048", 1.0, dict(con=.45, nrm=1.2, under=((.6, .5, .3), 0, 1), blotch=.05, dirt=(.24, .17, .08))),
    "leather": ("ph:brown_leather", .4, dict(under=((.27, .18, .11), 0, .9))),
    "foam": ("fn:foam", .15, dict(under=((.6, .45, .15), 0, 1))),
    "ceramic": ("acg:GlazedTerracotta001", .4, dict(under=((.62, .58, .52), 0, .9), con=.25, nrm=.35)),
    "terracotta": ("ph:plastered_wall_04", .4, dict(crop=.25, con=.6, dirt=(.34, .31, .27), under=((.42, .19, .1), 0, .95), blotch=.18, nrm=.6)),
    "concrete": ("ph:granular_concrete", .6, dict(crop=.25, under=((.4, .39, .37), 0, .95))),
    "wicker": ("acg:Wicker010A", .3, dict(under=((.5, .36, .2), 0, .9))),
    "coir": ("fn:coir", .2, dict(under=((.2, .13, .07), 0, 1), dirt=(.06, .05, .04))),
    "soil": ("ph:farm_soil", .5, dict(crop=.25, under=((.05, .035, .02), 0, 1))),
    "leaf": ("fn:leaf", 1, dict(trans=.35, under=((.3, .2, .06), 0, .8), flat=0)),
    "blade": ("fn:blade", 1, dict(trans=.3, under=((.35, .25, .08), 0, .8), flat=0)),
    "straw": ("fn:straw", .15, dict(under=((.6, .45, .22), 0, .95))),
    "rug": ("fn:rug", 1, dict(flat=0, under=((.45, .38, .28), 0, 1))),
}
NAMES = list(L)
assert len(NAMES) <= 32


def up(a):
    """a picture of S, enlarged to Z"""
    a = np.asarray(a, np.float32)
    if a.shape[0] == Z:
        return a
    one = lambda x: np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((Z, Z), Image.BICUBIC), np.float32)
    return one(a) if a.ndim == 2 else np.dstack([one(a[..., i]) for i in range(a.shape[2])])


# ---------------------------------------------------------------- noise that tiles
def noise(seed, beta=1.6, lo=1, hi=S, ax=1.0, ay=1.0):
    """periodic noise with a power spectrum, 0 mean and unit deviation; ax, ay > 1 stretch along that axis"""
    r = np.random.default_rng(seed)
    f = np.fft.rfft2(r.standard_normal((S, S)))
    ky, kx = np.fft.fftfreq(S, 1 / S)[:, None] * ay, np.fft.rfftfreq(S, 1 / S)[None] * ax
    k = np.hypot(kx, ky)
    f *= np.where((k >= lo) & (k <= hi), np.maximum(k, 1e-6) ** -beta, 0)
    n = np.fft.irfft2(f, (S, S))
    return ((n - n.mean()) / n.std()).astype(np.float32)


def normal(h, k):
    """OpenGL normal from a height map that tiles; k = height range over texel size"""
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k / 2, (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * k / 2
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def grad(v, stops):
    xs, cs = zip(*stops)
    return np.dstack([np.interp(v, xs, [c[i] for c in cs]) for i in range(3)])


def blur(a, r):
    """gaussian that wraps"""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(a, np.float32), r, mode="wrap")


def stamp(n, seed, draw):
    """n strokes drawn on a sheet that wraps: draw(ImageDraw, rng, x, y)"""
    r = np.random.default_rng(seed)
    im = Image.new("F", (S, S), 0)
    d = ImageDraw.Draw(im)
    for _ in range(n):
        x, y = r.uniform(0, S), r.uniform(0, S)
        st = r.bit_generator.state
        for ox in ((0, S) if x < 240 else (0, -S) if x > S - 240 else (0,)):
            for oy in ((0, S) if y < 240 else (0, -S) if y > S - 240 else (0,)):
                r.bit_generator.state = st
                draw(d, r, x + ox, y + oy)
    return np.asarray(im, np.float32)


# each returns (linear colour, normal, roughness, height)
def fn_galv():
    from scipy.spatial import cKDTree
    r = np.random.default_rng(4)
    p = r.uniform(0, S, (900, 2))
    t = cKDTree(p, boxsize=S)
    yy, xx = np.mgrid[0:S, 0:S]
    w = np.stack([xx + noise(41, 2, 2) * 7, yy + noise(42, 2, 2) * 7], -1) % S
    i = t.query(w.reshape(-1, 2), 1)[1]
    lev = r.normal(0, 1, 900)[i].reshape(S, S)
    ang = r.uniform(0, 6.28, 900)[i].reshape(S, S)
    n = np.dstack([np.cos(ang), np.sin(ang), np.full_like(ang, 44)]).astype(np.float32)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    v = .33 + .022 * lev + .02 * noise(43, 1, 20) * .4 + .02 * noise(44, 1.6, 1)
    return np.dstack([v, v, v * 1.02]), n, .48 + .035 * lev + .05 * noise(45, 1.2), .5 + .1 * lev


def fn_film():
    """thin plastic: sharp creases that run across each other"""
    h = np.zeros((S, S), np.float32)
    for k, (lo, a) in enumerate(((3, 1), (6, .5), (12, .2), (24, .07))):
        h += a * (1 - np.abs(noise(50 + k, 2.2, lo, 200)))
    h = (h - h.min()) / (h.max() - h.min())
    v = np.full((S, S), .3) + .02 * noise(58, 1.4)
    return np.dstack([v] * 3), normal(h, 13), .3 + .05 * noise(59, 1.4), h


def fn_foam():
    def cell(d, r, x, y):
        q = r.uniform(2, 7)
        d.ellipse((x - q, y - q, x + q, y + q), fill=float(-r.uniform(.3, 1)))
    a = blur(stamp(26000, 3, cell), 1.1)
    h = np.clip(1 + a + .12 * noise(5, 1.7), 0, 1.2) / 1.2
    v = .3 * (.75 + .35 * h) + .012 * noise(6, 1.8)
    return np.dstack([v * 1.02, v, v * .92]), normal(h, 3.5), .95 + 0 * h, h


def fn_coir():
    """a brushed mat: the cut ends of stiff fibres, every tuft a little lighter or darker"""
    def tuft(d, r, x, y):
        t, q = r.uniform(0, 6.28), r.uniform(4, 15)
        d.line((x, y, x + np.cos(t) * q, y + np.sin(t) * q), fill=float(r.uniform(.25, 1)), width=int(r.integers(2, 4)))
    h = blur(stamp(52000, 7, tuft), .8)
    v = h * .7 + .3 * np.clip(.5 + .2 * noise(8, 1.0, 8), 0, 1)
    c = grad(v, [(0, (.045, .024, .010)), (.45, (.25, .15, .075)), (1, (.55, .37, .2))])
    return c, normal(h, 5), .95 + 0 * h, h


def fn_straw():
    """fibres along v: brooms, brushes, thatch, frayed rope"""
    def st(d, r, x, y):
        q, w = r.uniform(120, 420), r.uniform(-14, 14)
        d.line((x, y - q / 2, x + w, y + q / 2), fill=float(r.uniform(.2, 1)), width=int(r.integers(3, 9)))
    h = blur(stamp(5200, 9, st), 1.2)
    c = grad(h, [(0, (.05, .03, .012)), (.4, (.3, .2, .09)), (1, (.62, .46, .24))])
    return c, normal(h, 6), .8 + 0 * h, h


def fn_leaf():
    """one broad leaf across the whole picture: midrib at u = 0.5, side veins, tip at v = 1"""
    yy, xx = np.mgrid[0:S, 0:S] / S
    v, u = 1 - yy, xx * 2 - 1
    au = np.abs(u)
    q = v * 9 - au * 3.4 + .12 * noise(12, 2, 1)
    side = np.exp(-((q - np.rint(q)) / (.05 + .03 * (1 - au))) ** 2) * (1 - au * .6)
    mid = np.exp(-(u / (.018 + .03 * (1 - v))) ** 2)
    cells = np.abs(noise(13, 1, 24, 160))
    h = np.clip(.62 - .5 * mid - .34 * side + .11 * np.sin(2 * np.pi * (q - .25)) * (1 - side) + .05 * noise(14, 1.6, 4), 0, 1)
    vein = np.clip(mid + .55 * side, 0, 1)
    t = .5 + .16 * noise(15, 2, 1) + .05 * (cells - .8)
    c = grad(t, [(0, (.12, .22, .05)), (1, (.26, .42, .12))])
    c = c * (1 - vein[..., None] * .55) + np.array([.42, .52, .24]) * vein[..., None] * .55
    return c, normal(h, 34), .5 + .1 * vein + .04 * noise(16, 1.5), h


def fn_blade():
    """long leaves (iris, dracaena, grass, agave): fine parallel veins along v, a paler edge, a scarred tip"""
    yy, xx = np.mgrid[0:S, 0:S] / S
    v, au = 1 - yy, np.abs(xx * 2 - 1)
    fine = noise(17, .7, 8, 300, ay=30)
    h = np.clip(.5 + .1 * fine - .3 * np.exp(-(au / .05) ** 2), 0, 1)
    t = .5 + .12 * fine + .12 * noise(18, 2, 1, ay=2)
    c = grad(t, [(0, (.1, .2, .05)), (1, (.26, .4, .13))])
    e = np.clip((au - .86) / .1, 0, 1)[..., None]
    c = c * (1 - e * .6) + np.array([.5, .48, .2]) * e * .6
    dry = np.clip((v - .93 + .02 * noise(19, 1.8, 3)) / .05, 0, 1)[..., None]
    c = c * (1 - dry) + np.array([.3, .2, .1]) * dry
    return c, normal(h, 10), .45 + .03 * fine, h


def fn_rug():
    """a worn oriental rug, 0..1 over the whole rug: borders, medallion, knots"""
    Q = S // 4
    r = np.random.default_rng(21)
    navy, red, ivory, gold, sage = [np.array(c) for c in ((.03, .04, .10), (.25, .03, .025), (.52, .42, .28), (.38, .21, .06), (.1, .13, .08))]
    yy, xx = (np.mgrid[0:Q, 0:Q] + .5) / Q
    X, Y = np.abs(xx * 2 - 1), np.abs(yy * 2 - 1)
    a = np.zeros((Q, Q, 3)) + red
    b = np.maximum(X, Y)

    def fill(m, c):
        a[m] = c
    med = X * 1.5 + Y * .95 + .05 * np.sin(np.arctan2(Y, X) * 14)
    for lim, c in ((.72, navy), (.66, ivory), (.6, red), (.34, navy), (.29, gold), (.2, red), (.1, ivory)):
        fill(med < lim, c)
    for _ in range(170):  # small mirrored flowers
        x, y, s, c = r.uniform(.02, .74), r.uniform(.02, .74), r.uniform(.012, .03), [ivory, gold, sage, navy][r.integers(4)]
        d = np.hypot(X - x, Y - y)
        k = np.arctan2(Y - y, X - x) * r.integers(4, 7)
        fill(d < s * (1 + .4 * np.cos(k)), c)
        fill(d < s * .4, [red, gold][r.integers(2)])
    for x in np.linspace(.1, .7, 5):  # vines
        fill((np.abs(X - x - .035 * np.sin(Y * 24 + x * 40)) < .006) & (med > .75), sage)
    corner = (1 - X) * 1.1 + (1 - Y) * .8
    fill((corner < .62) & (corner > .6), ivory)
    fill(corner < .6, navy)
    for k in range(46):
        x, y, s = r.uniform(.45, .8), r.uniform(.45, .8), r.uniform(.012, .026)
        fill((np.hypot(X - x, Y - y) < s) & (corner < .57), [ivory, gold, red][k % 3])
    for lo, hi, c in ((.78, 1.1, ivory), (.795, .985, gold), (.81, .955, navy), (.825, .94, red), (.965, 1.1, navy)):
        fill((b >= lo) & (b < hi), c)
    t = np.where(X > Y, Y, X)
    m = (b >= .825) & (b < .94)
    z = np.abs((t * 9) % 1 - .5)
    fill(m & (np.abs(b - .8825) < .035 * (1 - z * 1.6)), ivory)
    fill(m & (np.abs(b - .8825) < .018 * (1 - z * 1.6)), navy)
    a = np.asarray(Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).resize((S, S), Image.NEAREST).filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255
    a = a ** 2.2
    row = .5 + .5 * np.sin(np.arange(S) * 2 * np.pi / 6.4)[:, None] * np.ones(S)
    h = .6 * row + .2 * noise(22, .8, 40)
    wear = np.clip(.2 + .25 * noise(23, 1.8, 1), 0, .8)[..., None]
    a = a * (1 + .16 * noise(24, .3, 60)[..., None]) * (.75 + .35 * row[..., None])
    a = a * (1 - wear * .5) + np.array([.3, .25, .18]) * wear * .5
    return np.clip(a, .004, 1), normal(h, 3), .95 + 0 * h, np.clip(h, 0, 1)


# ---------------------------------------------------------------- scans
def find(kind, name, key):
    ph = {"c": ("diff", "albedo", "col_01", "col1", "col"), "n": ("nor_gl",), "r": ("rough",), "h": ("disp",)}
    ac = {"c": "Color", "n": "NormalGL", "r": "Roughness", "h": "Displacement"}
    if kind == "ph":
        for k in ph[key]:
            for f in sorted((RAW / "ph" / name).glob(f"{name}_{k}_*k.*"), reverse=True):  # 4k before 2k
                return f
        return None
    return next(iter(sorted((RAW / "items/acg" / name).glob(f"*_{ac[key]}.*"))), None)


def load(f, mode, crop=1.0):
    if f is None:
        return None
    im = Image.open(f)
    a = np.asarray(im, np.float32) / 65535 if im.mode.startswith("I") else np.asarray(im.convert(mode), np.float32) / 255
    if crop < 1:  # a corner of the scan, with the cut edges faded into the other side
        q, m = int(a.shape[0] * crop), int(a.shape[0] * crop * .16)
        a = a[:q + m, :q + m].copy()
        t = np.linspace(0, 1, m, dtype=np.float32)
        t = t * t * (3 - 2 * t)
        w = t.reshape((1, m) + (1,) * (a.ndim - 2))
        a[:, :m] = a[:, :m] * w + a[:, q:q + m] * (1 - w)
        w = t.reshape((m, 1) + (1,) * (a.ndim - 2))
        a[:m] = a[:m] * w + a[q:q + m] * (1 - w)
        a = a[:q, :q]
    one = lambda x: np.asarray(Image.fromarray(x).resize((Z, Z), Image.LANCZOS), np.float32)
    return one(a) if a.ndim == 2 else np.dstack([one(a[..., i].copy()) for i in range(3)])


def pack(name):
    n = NAMES.index(name)
    src, metres, o = L[name]
    kind, sn = src.split(":")
    if kind == "fn":
        lin, nr, rough, h = globals()["fn_" + sn]()
        nxy = up(nr[..., :2] * .5 + .5)
        lin, rough, h = up(lin), up(rough), up(h)
    else:
        crop = o.get("crop", 1.0)
        fc = find(kind, sn, "c")
        assert fc, f"{name}: no colour map"
        lin = np.clip(load(fc, "RGB", crop), 0, 1) ** 2.2
        nxy = load(find(kind, sn, "n"), "RGB", crop)
        nxy = nxy[..., :2] if nxy is not None else np.full((Z, Z, 2), .5, np.float32)
        rough = load(find(kind, sn, "r"), "L", crop)
        rough = rough if rough is not None else np.full((Z, Z), .6, np.float32)
        h = load(find(kind, sn, "h"), "L", crop)
        h = h if h is not None else lin.mean(-1)
    if o.get("turn"):
        lin, rough, h, nxy = np.rot90(lin), np.rot90(rough), np.rot90(h), np.rot90(nxy)
        nxy = np.dstack([1 - nxy[..., 1], nxy[..., 0]])
    if o.get("nrm"):
        nxy = (nxy - .5) * o["nrm"] + .5
    if o.get("scratch"):
        s = load(find("acg", "Scratches003", "c"), "L")
        s = np.clip((s - np.median(s)) * 2, 0, 1) * o["scratch"]
        rough, lin, h = rough + s * .3, lin * (1 + s[..., None] * .5), h - s * .5
    mean = lin.mean((0, 1))
    k = o.get("flat", .7)
    slow = np.stack([np.asarray(Image.fromarray(lin[..., i].astype(np.float32)).resize((4, 4), Image.BOX).resize((Z, Z), Image.BICUBIC)) for i in range(3)], -1)
    c = lin / np.maximum(slow * k + mean * (1 - k), 1e-3)
    c = 1 + (c - 1) * o.get("con", 1.0)
    if o.get("blotch"):
        c = c * (1 + o["blotch"] * up(noise(100 + n, 2.0, 1, 40))[..., None])
    c = np.maximum(c, 0)
    c = c / c.mean((0, 1)) * MEAN
    Image.fromarray((np.clip(c, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)).save(OUT / f"{n}_c.webp", quality=86, method=6)
    rm = float(rough.mean())
    d = np.dstack([nxy, np.clip(rough - rm + .5, 0, 1)])
    Image.fromarray((np.clip(d, 0, 1) * 255 + .5).astype(np.uint8)).save(OUT / f"{n}_d.webp", quality=90, method=6)
    a, b = np.percentile(h, 1), np.percentile(h, 99)
    Image.fromarray((np.clip((h - a) / max(1e-4, b - a), 0, 1) * 255 + .5).astype(np.uint8)).save(OUT / f"{n}_h.webp", quality=84, method=6)
    return name, mean.astype(float).round(3).tolist(), round(rm, 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    want = [a for a in sys.argv[1:] if a in L] or NAMES
    old = OUT / "layers.json"
    stat = {l["name"]: (l["mean"], l["rough"]) for l in json.loads(old.read_text())["layers"]} if old.exists() else {}
    with ProcessPoolExecutor(int(os.environ.get("SURF_JOBS") or 10)) as ex:
        for nm, mean, rough in ex.map(pack, want):
            stat[nm] = (mean, rough)
            print(nm, mean, rough, flush=True)
    layers = []
    for nm, (src, metres, o) in L.items():
        u = o.get("under", ((.4, .4, .4), 0, .8))
        layers.append({"name": nm, "metres": metres, "mean": stat[nm][0], "rough": stat[nm][1], "under": list(u[0]), "underMetal": u[1], "underRough": u[2],
                       "dirt": list(o.get("dirt", GREY)), "trans": o.get("trans", 0), "source": src})
    old.write_text(json.dumps({"size": Z, "mean": MEAN, "grime": 0, "layers": layers}, indent=0))
    mb = {k: round(sum(f.stat().st_size for f in OUT.glob(f"*_{k}.webp")) / 1e6, 1) for k in "cdh"}
    print(len(layers), "layers", mb, "MB")
    if os.environ.get("SURF_OUT"):
        return
    q = 220
    im = Image.new("RGB", (8 * q, -(-len(NAMES) // 8) * q))
    dr = ImageDraw.Draw(im)
    for n, nm in enumerate(NAMES):
        a = (np.asarray(Image.open(OUT / f"{n}_c.webp"), np.float32) / 255) ** 2.2 / MEAN * np.array(stat[nm][0])
        t = Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).resize((q, q), Image.LANCZOS)
        im.paste(t, (n % 8 * q, n // 8 * q))
        dr.rectangle((n % 8 * q, n // 8 * q, n % 8 * q + 90, n // 8 * q + 11), fill=0)
        dr.text((n % 8 * q + 2, n // 8 * q), f"{n} {nm}", fill=(255, 255, 0))
    im.save(Path.home() / "scratch-ref/sf-drive/work/items/surfaces.jpg", quality=88)


if __name__ == "__main__":
    main()

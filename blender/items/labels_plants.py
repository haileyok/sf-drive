"""Plants for front yards and shops: textures of scanned plants (polyhaven.com, CC0), dense mats of leaves for hedges and walls, twigs and flowers. Read in by labels.py."""
import math

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
from labels import RAW, label, leafed, pieces, stalk, toned, whole

PH = RAW / "items/ph"
SCANS = ["fern_02", "flower_gazania", "periwinkle_plant", "weed_plant_02", "shrub_sorrel_01", "dandelion_01", "calathea_orbifolia_01", "pachira_aquatica_01", "potted_plant_02", "shrub_01"]
LEAVES = {"pachira_aquatica_01": "_leaves", "potted_plant_02": "_leaves", "potted_plant_01": "_leaves"}


def picture(name):
    """colour and opacity of a scanned plant in one picture"""
    d, s = PH / name / "textures", LEAVES.get(name, "")
    a = Image.open(d / f"{name}{s}_diff_1k.jpg").convert("RGB")
    f = [p for p in d.iterdir() if "alpha" in p.name or "opacity" in p.name]
    a.putalpha(Image.open(f[0]).convert("L").resize(a.size) if f else 255)
    return a


@label("scan", 560, 560, 1, len(SCANS), alpha=True)
def scan(c, i):
    """the whole texture of a scan; recipes_front.py brings its geometry"""
    c.im = picture(SCANS[i]).resize(c.im.size, Image.LANCZOS)


CUT = {}


def cut(name, x0, y0, x1, y1, turn=0):
    """one leaf or flower out of a scan (its place in percent), turned upright"""
    k = (name, x0, y0)
    if k not in CUT:
        a = picture(name)
        p = a.crop([int(v * a.width / 100) for v in (x0, y0, x1, y1)])
        if turn:
            p = p.rotate(turn, Image.BICUBIC, expand=True)
        l, _ = ndimage.label(np.asarray(p.getchannel("A")) > 90)  # only the leaf itself, not the scraps around it
        m = ndimage.binary_dilation(l == np.argmax(np.bincount(l.ravel())[1:]) + 1, iterations=2)
        p.putalpha(Image.fromarray((np.asarray(p.getchannel("A")) * m).astype(np.uint8)))
        CUT[k] = p.crop(p.getchannel("A").point(lambda v: 255 * (v > 60)).getbbox())
    return CUT[k]


def mat(c, leaves, n, size, tones, dark=.42, flowers=None, nf=0, fs=0, edge=.86, hang=0.0):
    """a dense patch of leaves with a ragged rim: the lower ones dark, the upper ones light"""
    w = c.w
    for i in range(n):
        t = i / n
        a = c.r.uniform(0, 2 * math.pi)
        q = w / 2 * edge * math.sqrt(c.r.uniform(0, 1)) * (1 - .12 * t)
        # square-ish patch: push the disc out towards the corners
        s = 1 / max(abs(math.cos(a)), abs(math.sin(a)))
        x, y = w / 2 + q * math.cos(a) * (1 + (s - 1) * .7), w / 2 + q * math.sin(a) * (1 + (s - 1) * .7)
        ang = math.degrees(math.atan2(x - w / 2, w / 2 - y)) * (1 - hang) + 180 * hang + c.r.normal(0, 60)
        L = size * c.r.uniform(.7, 1.2)
        p = leaves[int(c.r.integers(len(leaves)))]
        leafed(c, p, x - math.sin(math.radians(ang)) * L * .5, y + math.cos(math.radians(ang)) * L * .5, L, ang, (dark + (1 - dark) * t ** .7) * c.r.uniform(.85, 1.15), tones[int(c.r.integers(len(tones)))])
    for i in range(nf):
        a, q = c.r.uniform(0, 2 * math.pi), w * .42 * math.sqrt(c.r.uniform(0, 1))
        leafed(c, flowers[i % len(flowers)], w / 2 + q * math.cos(a), w / 2 + q * math.sin(a) + fs / 2, fs * c.r.uniform(.75, 1.15), c.r.uniform(-40, 40), c.r.uniform(.9, 1.1))


def star(c_, n, inner, col, eye):
    """a small drawn flower with n petals"""
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    y, x = np.mgrid[0:200, 0:200] / 100 - 1
    r, t = np.hypot(x, y), np.arctan2(y, x)
    R = .95 * (inner + (1 - inner) * np.abs(np.cos(n / 2 * t)) ** .5)
    v = (.78 + .22 * np.clip(r / .6, 0, 1)) * (.94 + .06 * np.cos(t * n * 7))
    rgb = np.array(col) * v[..., None]
    rgb = np.where((r < .13)[..., None], np.array(eye), rgb)
    return Image.fromarray((np.clip(np.dstack([rgb, np.clip((R - r) * 20, 0, 1)]), 0, 1) * 255).astype(np.uint8), "RGBA")


@label("mat_leaf", 400, 400, 1.5, 5, alpha=True)
def mat_leaf(c, i):
    """0 box hedge, 1 pittosporum, 2 ivy, 3 star jasmine with flowers, 4 ground cover of small leaves"""
    if i == 0:
        mat(c, pieces(2)[:4], 640, 46, [(1, 1, 1), (1.08, 1.05, .8), (.9, 1, .9)])
    elif i == 1:
        mat(c, pieces(22)[:3], 330, 62, [(1, 1.02, .9), (1.12, 1.1, .82), (.88, .98, .9)])
    elif i == 2:
        mat(c, pieces(17)[:4], 300, 58, [(1, 1, 1), (.85, .95, .9), (1.12, 1.1, .85)], hang=.8)
    elif i == 3:
        mat(c, pieces(22)[:3], 520, 42, [(.9, 1.0, .9), (1.05, 1.05, .8)], flowers=[star(c, 5, .35, (.99, .98, .94), (.93, .85, .5))], nf=58, fs=24, hang=.5)
    else:
        mat(c, [cut("periwinkle_plant", 34, 79, 60, 96, 62), cut("periwinkle_plant", 62, 79, 88, 97, 58)], 900, 28, [(1, 1, 1), (1.1, 1.08, .85), (.85, .95, .9)])


@label("twig_broad", 120, 200, 1.8, 2, alpha=True)
def twig_broad(c, i):
    L = [cut("shrub_01", 45, 1, 69, 34, 4), cut("shrub_01", 20, 41, 48, 76, 3), cut("shrub_01", 71, 40, 93, 72, -8), cut("shrub_01", 74, 12, 88, 36, 0)]
    P = [(60 + 5 * math.sin(t * 3 + i), 198 - 150 * t) for t in np.linspace(0, 1, 9)]
    stalk(c, P, 3, 1.4, "#5a5a34")
    for q, t in enumerate(np.linspace(.12, .9, 8)):
        x, y = P[int(t * 8)]
        s = 1 if q % 2 else -1
        leafed(c, L[q % 4], x, y, 74 - 34 * t, s * (74 - 30 * t) + c.r.normal(0, 8), .78 + .3 * t)
    leafed(c, L[3], *P[-1], 42, 4, 1.12), leafed(c, L[0], P[-1][0], P[-1][1] + 4, 34, -28, 1.08)


@label("twig_vinca", 100, 170, 2.1, 2, alpha=True)
def twig_vinca(c, i):
    L = [cut("periwinkle_plant", 34, 79, 60, 96, 62), cut("periwinkle_plant", 62, 79, 88, 97, 58)]
    P = [(50 + 7 * math.sin(t * 4 + i * 2), 168 - 128 * t) for t in np.linspace(0, 1, 9)]
    stalk(c, P, 2, 1.2, "#6a7040")
    for q, t in enumerate(np.linspace(.08, .95, 12)):
        x, y = P[int(t * 8)]
        leafed(c, L[q % 2], x, y, 44 - 14 * t, (1 if q % 2 else -1) * (70 - 26 * t) + c.r.normal(0, 9), .8 + .28 * t)
    f = [cut("periwinkle_plant", 29, 24, 53, 49), cut("periwinkle_plant", 79, 60, 98, 78)]
    leafed(c, f[i], P[-1][0], P[-1][1] + 14, 46 - 8 * i, 5, 1.0)
    if i:
        leafed(c, f[0], P[5][0] + 14, P[5][1] + 8, 34, 24, .95)


@label("bract", 180, 230, 1.9, 3, alpha=True)
def bract(c, i):
    """a spray of bougainvillea: magenta, coral, white"""
    col = [(.80, .10, .42), (.88, .34, .20), (.93, .90, .84)][i]
    L = pieces(22)[:3]
    P = [(90 + 14 * math.sin(t * 3), 226 - 180 * t) for t in np.linspace(0, 1, 12)]
    stalk(c, P, 2.6, 1.2, "#6a5a3a")
    y, x = np.mgrid[0:160, 0:120] / np.array([160, 120]).reshape(2, 1, 1)
    w = .5 * np.sin(np.clip(1 - y, 0, 1) ** .62 * math.pi) ** .7
    vein = np.exp(-(np.abs(x - .5) / .02) ** 2) + sum(.6 * np.exp(-((y - q - np.abs(x - .5) * .5) / .014) ** 2) for q in np.linspace(.1, .9, 7))
    v = np.clip(.9 + .16 * vein - .3 * np.abs(x - .5), 0, 1.2)
    leaf = Image.fromarray((np.clip(np.dstack([np.array(col) * v[..., None], np.clip((w - np.abs(x - .5)) * 30, 0, 1)]), 0, 1) * 255).astype(np.uint8), "RGBA")
    for q in range(16):
        t = c.r.uniform(.0, .9)
        px, py = P[int(t * 11)]
        leafed(c, L[q % 3], px, py, c.r.uniform(34, 52), c.r.uniform(-120, 120), c.r.uniform(.7, 1.05), (1.05, 1.1, .85))
    for q in range(26):  # three bracts round three tiny flowers
        t = c.r.uniform(.2, 1)
        px, py = P[int(t * 11)]
        px, py, s, a0 = px + c.r.normal(0, 26), py + c.r.normal(0, 14), c.r.uniform(24, 34), c.r.uniform(0, 120)
        for k in range(3):
            leafed(c, leaf, px, py, s, a0 + 120 * k + c.r.normal(0, 8), c.r.uniform(.78, 1.1))
        for k in range(3):
            c.oval(px + c.r.normal(0, 2), py + c.r.normal(0, 2), 1.7, 1.7, "#f6efd2")


@label("umbel", 120, 110, 2.4, 2, alpha=True)
def umbel(c, i):
    """agapanthus: a ball of trumpets on thin stalks; blue and white"""
    col = [(.42, .47, .84), (.95, .95, .93)][i]
    for q in range(46):
        a = c.r.uniform(-1.9, 1.9)
        d = 52 * math.sqrt(c.r.uniform(.12, 1))
        x, y = 60 + math.sin(a) * d, 62 - math.cos(a) * d * .92
        c.line([(60, 104), (60 + (x - 60) * .5, 88 + (y - 88) * .4), (x, y)], "#7c9a5a", 1.0)
        t = c.r.uniform(.75, 1.2)
        for k in range(5):  # petals of a trumpet seen from the side
            b = a + (k - 2) * .42
            e = (x + math.sin(b) * 9.5, y - math.cos(b) * 9.5)
            s = (math.cos(b) * 2.2, math.sin(b) * 2.2)
            v = tuple(int(np.clip(u * t * (1 - .12 * (k % 2)), 0, 1) * 255) for u in col) + (255,)
            c.poly([(x, y), ((x + e[0]) / 2 + s[0], (y + e[1]) / 2 + s[1]), e, ((x + e[0]) / 2 - s[0], (y + e[1]) / 2 - s[1])], v)


@label("spike", 70, 240, 2.1, 4, alpha=True)
def spike(c, i):
    """flower spikes: pride of Madeira, red-hot poker, foxglove, salvia"""
    c.line([(35, 238), (35, 14)], "#6f8a4a", 3)
    n, w0 = [(420, 27), (190, 17), (56, 22), (90, 17)][i]
    for q in range(n):
        t = q / n
        y = 206 - 192 * t if i != 1 else 130 - 116 * t
        w = w0 * (math.sin(min(1, (1 - t) * 2.6) * math.pi / 2)) + 2
        for _ in range(1 if i == 2 else 2):
            u = c.r.uniform(-1, 1)
            x, k = 35 + u * w, c.r.uniform(.75, 1.2) * (1 - .3 * abs(u))
            if i == 0:
                col, s = ((.36, .33, .72), (.52, .40, .74), (.75, .38, .55))[int(c.r.choice(3, p=(.6, .28, .12)))], 3.0
            elif i == 1:
                col, s = np.array([.86, .30, .10]) * t + np.array([.90, .74, .22]) * (1 - t), 3.2
            elif i == 2:
                col, s = ((.76, .42, .62), (.84, .56, .72))[q % 2], 7
            else:
                col, s = ((.33, .24, .66), (.26, .17, .50))[q % 2], 4.4
            v = tuple(int(np.clip(z * k, 0, 1) * 255) for z in col) + (255,)
            if i == 1:
                c.line([(35 + u * 4, y - 2), (x, y + 9)], v, 3)
            else:
                c.oval(x, y + c.r.normal(0, 2), s, s * (1.3 if i == 2 else .9), v)
            if i == 2:
                c.oval(x, y + 5, s * .5, s * .4, (120, 40, 80, 255))
    if i == 0:
        for q in range(16):
            leafed(c, pieces(13)[0], 35, 232 - q * 2.5, 34, (-1) ** q * c.r.uniform(40, 110), .9, (1, 1.05, 1.0), .5)


@label("twig_horsetail", 130, 1000, 1.5, 2, alpha=True)
def horsetail(c, i):
    """rods of horsetail as they stand side by side: dull green, jointed, a black and a pale ring at every joint, a dark cone at the tip"""
    W, H = c.im.size
    s, out, al = H / 1000, np.zeros((H, W, 3)), np.zeros((H, W))
    y, x = np.mgrid[0:H, 0:W] / s                                             # mm, from the top
    for q in range(11):
        r, top, x0, x1 = c.r.uniform(2.9, 4.3), 1000 * c.r.uniform(0, .34) ** 1.2, c.r.uniform(8, 122), 0
        x1 = np.clip(x0 + c.r.normal(0, 9), 6, 124)
        d = (x - (x0 + (x1 - x0) * (1 - y / 1000) + 2.5 * np.sin(y / 260 + q))) / (r * np.clip((y - top) / 16, .15, 1))
        on = (np.abs(d) < 1) & (y > top)
        joint = np.cumsum(c.r.uniform(48, 82, 24)) - 30
        z = y - top
        near = np.abs(z - joint[np.abs(z[:, :1] - joint).argmin(1)][:, None])
        ribs = 1 + .10 * np.sin(np.arcsin(np.clip(d, -1, 1)) * 14)
        col = np.array([.27, .37, .21]) * c.r.uniform(.80, 1.18) * [c.r.uniform(.94, 1.1), 1, c.r.uniform(.85, 1.1)] * (.62 + .5 * np.sqrt(np.clip(1 - d * d, 0, 1)) - .10 * d)[..., None] * ribs[..., None]
        col = col * (1.12 - .42 * np.clip(y / 1000, 0, 1) ** 2)[..., None]     # darker down where they stand close
        col = np.where((near < 5.5)[..., None], np.array([.58, .56, .42]) * (.7 + .3 * np.sqrt(np.clip(1 - d * d, 0, 1)))[..., None], col)
        col = np.where((near < 2.6)[..., None] | (z < 11)[..., None], [.10, .09, .06], col)
        out[on], al[on] = col[on], 1
    out[al == 0] = out[al > 0].mean(0)
    c.im = Image.fromarray((np.clip(np.dstack([out, al]), 0, 1) * 255).astype(np.uint8), "RGBA")


@label("bloom", 80, 80, 2.4, 4, alpha=True)
def bloom(c, i):
    """0 gazania, 1 dandelion, 2 vinca, 3 sorrel leaf, from the scans"""
    whole(c, [cut("flower_gazania", 1, 65, 34, 98), cut("dandelion_01", 58, 2, 79, 25), cut("periwinkle_plant", 29, 24, 53, 49), cut("shrub_sorrel_01", 45, 1, 87, 40)][i])


@label("bigleaf", 150, 200, 1.7, 4, alpha=True)
def bigleaf(c, i):
    """0 elephant ear, 1 striped calathea, 2 money tree hand, 3 geranium"""
    whole(c, [cut("potted_plant_02", 2, 1, 42, 61), cut("calathea_orbifolia_01", 46, 1, 88, 45), cut("pachira_aquatica_01", 48, 3, 90, 47), cut("potted_plant_01", 1, 0, 46, 41)][i])

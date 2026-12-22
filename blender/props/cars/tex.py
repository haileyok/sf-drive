"""Texture sheet shared by all cars: tyres, plate characters, cloth, grain, meshes, lens patterns and plain swatches.
Writes car_parts_{c,orm,n}.png (2048) and car_paint_{orm,n}.png. Run: python tex.py <folder>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
sys.path.append(str(Path(__file__).resolve().parents[1]))

S = 2048
# x, y, width, height in pixels from the top left
AREA = {
    "wall": (0, 0, 2048, 176), "tread": (0, 184, 1024, 320), "cloth": (1040, 184, 320, 320), "grain": (1376, 184, 320, 320), "mesh": (1712, 184, 320, 320),
    "chars": (0, 520, 1152, 480), "plate_top": (1168, 520, 864, 96), "plate_bot": (1168, 632, 864, 96), "plate_edge": (1168, 744, 864, 64),
    "fins": (1168, 824, 256, 256), "facet": (1440, 824, 256, 256), "ridge": (1712, 824, 256, 256), "dash": (0, 1016, 512, 256), "carpet": (528, 1016, 320, 320), "rust": (864, 1096, 320, 320), "stick": (1200, 1096, 512, 512),
    "ribs": (0, 1640, 256, 256), "foil": (272, 1640, 512, 384),
    # the coupe one drives: a flat tyre, a drilled brake disc (a quarter of it), dials, hide, a seam
    "wall2": (800, 1640, 1240, 136), "disc": (800, 1784, 512, 120), "dials": (800, 1912, 640, 128), "map": (1320, 1784, 400, 120), "hide": (1728, 1096, 256, 256), "seam": (1728, 1360, 256, 64), "holes": (1728, 1432, 256, 128),
    "hair": (504, 1352, 344, 272),  # strands from top to bottom, to be tinted
}
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CELL = 60
SW = {  # colour, roughness, metal
    "black": ("#0b0b0c", .55, 0), "gloss": ("#050506", .06, 0), "rubber": ("#121212", .8, 0), "dark": ("#060606", .95, 0), "chrome": ("#d8d9da", .06, 1), "alloy": ("#b4b6b8", .30, 1),
    "steel": ("#6d6b68", .45, 1), "iron": ("#3a322c", .6, .6), "bucket": ("#8f9193", .22, 1), "grey": ("#3b3d40", .7, 0), "beige": ("#8d8373", .85, 0), "headliner": ("#8f8d88", .95, 0),
    "white": ("#d9d9d6", .5, 0), "amber": ("#c05a08", .15, 0), "red": ("#7a0506", .12, 0), "mirror": ("#c9cdd0", .02, 1), "gunmetal": ("#4b4d50", .32, 1), "blackrim": ("#0c0c0d", .25, .2), "silverpaint": ("#9a9c9e", .35, .6),
    "screen": ("#050608", .12, 0), "tan": ("#6d5a45", .8, 0), "bulb": ("#e9e4d8", .2, 0), "undercoat": ("#151412", .92, 0), "redlens": ("#4a0406", .10, 0), "foil": ("#a9adb2", .38, .6), "primer": ("#5d5c59", .85, 0), "cream": ("#c9c0a6", .6, 0), "vinyl": ("#f4f4f2", .22, 0),
}
SWPOS = {k: (0 + (i % 24) * CELL, 1290 + (i // 24) * CELL) if False else (0 + (i % 8) * CELL, 1290 + (i // 8) * CELL) for i, k in enumerate(SW)}


def uv(name, u, v):
    """0..1 inside an area (v up) -> sheet coordinates (v up)"""
    x, y, w, h = AREA[name]
    m = 1.5
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + CELL / 2) / S, 1 - (y + CELL / 2) / S], (n, 1))


def lin(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def normal(h, k):
    """height in pixels -> tangent-space normal, +y up the picture"""
    gy, gx = np.gradient(h)
    n = np.stack([-gx * k, gy * k, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def noise(rng, h, w, s, wrap="wrap"):
    a = gaussian_filter(rng.standard_normal((h, w)), s, mode=wrap)
    return a / a.std()


def parts():
    rng = np.random.default_rng(4)
    C = np.zeros((S, S, 3)) + .02
    R = np.full((S, S), .8)
    M = np.zeros((S, S))
    O = np.ones((S, S))
    H = np.zeros((S, S))
    A = np.ones((S, S))

    def at(n):
        x, y, w, h = AREA[n]
        return (slice(y, y + h), slice(x, x + w)), w, h
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        sl = (slice(y, y + CELL), slice(x, x + CELL))
        C[sl], R[sl], M[sl] = lin(c), r, m
    # side wall: v = 0 at the rim, 1 at the shoulder; the strip is half a turn
    s, w, h = at("wall")
    y = (np.arange(h)[::-1] / h)[:, None] * np.ones(w)
    x = np.arange(w)[None] * np.ones((h, 1))
    H_ = np.zeros((h, w))
    for c, wd in ((.06, .012), (.10, .008), (.62, .006), (.90, .01)):
        H_ += np.exp(-((y - c) / wd) ** 2) * 1.5
    H_ += .5 * (np.sin(x * 2 * np.pi / 8) > 0) * ((y > .66) & (y < .86)) * (((x // 256) % 2) == 0)  # fine ribs in blocks
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    from glyphs import text_shapes

    def put(txt, cx, base, hh, stretch=1.0, stroke=.17, dr=d, fill=255):
        g, wd = text_shapes(txt, hh, stroke=stroke, stretch=stretch)
        for p in getattr(g, "geoms", [g]):
            dr.polygon([(cx - wd / 2 + a, base - b) for a, b in p.exterior.coords], fill=fill)
            for q in p.interiors:
                dr.polygon([(cx - wd / 2 + a, base - b) for a, b in q.coords], fill=0 if fill == 255 else fill)
    put("NORTH FORK", 420, h * .60, h * .26, 1.5)
    put("ALL SEASON 88", 1420, h * .56, h * .17, 1.4)
    put("P195/65R15 89H", 940, h * .82, h * .10, 1.3)
    put("TUBELESS STEEL BELTED RADIAL  MAX LOAD 580 KG", 1500, h * .84, h * .055, 1.3)
    H_ += np.asarray(im, float) / 255 * 1.6
    n1 = noise(rng, h, w, 1.0) * .06 + noise(rng, h, w, 14) * .15
    H[s] = gaussian_filter(H_, .7) + n1
    dust = np.clip(.5 + .25 * noise(rng, h, w, 30) + .3 * (1 - y), 0, 1)
    C[s] = lin("#1a1a1b") * (1 - .26 * dust[..., None]) + lin("#45423e") * .26 * dust[..., None]
    scuff = np.clip(noise(rng, h, w, (2, 40)) - 1.0, 0, 1) * np.exp(-((y - .80) / .10) ** 2)  # rubbed along kerbs
    C[s] = C[s] * (1 - .55 * scuff[..., None]) + lin("#6a6763") * .55 * scuff[..., None]
    mud = np.clip(y * 1.6 - .75 + .3 * noise(rng, h, w, 12), 0, 1)
    C[s] = C[s] * (1 - .16 * mud[..., None]) + lin("#4d4943") * .16 * mud[..., None]
    R[s] = .62 + .25 * dust + .1 * scuff
    # tread: u around (one eighth of a turn), v across
    s, w, h = at("tread")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    v, u = yy / h, xx / w
    T = np.ones((h, w)) * 7
    for c in (.17, .37, .63, .83):
        T = np.minimum(T, np.clip(np.abs(v - c) * h - 7, 0, 7))
    for i, (a, b) in enumerate(((0, .17), (.17, .37), (.37, .63), (.63, .83), (.83, 1))):
        nblk = 12
        sl = (np.where(i == 2, 0, 1) * (v - .5) * 1.2) * (1 if i < 2 else -1) * .12 + i * .031
        fr = ((u + sl) * nblk) % 1
        g = np.abs(fr - .5) * w / nblk
        g = np.where((v >= a) & (v < b), np.clip((w / nblk / 2 - g) - 3.2, 0, 7), 7)
        T = np.minimum(T, g if i in (0, 4) else np.maximum(g, 3))
        fr2 = ((u + sl) * nblk * 4 + 1.0 * np.sin(v * h / 9)) % 1  # sipes
        T = np.where((v >= a + .02) & (v < b - .02) & (np.abs(fr2 - .5) < .035), np.minimum(T, 4.5), T)
    H[s] = gaussian_filter(T, .8) + noise(rng, h, w, 1.2) * .1
    dust = np.clip(1 - T / 7 * .6 + .15 * noise(rng, h, w, 9), 0, 1)
    C[s] = lin("#1b1b1b") * (1 - .4 * dust[..., None]) + lin("#3b3835") * .4 * dust[..., None]
    R[s] = .85
    O[s] = .35 + .65 * np.clip(T / 7, 0, 1)
    # cloth, grain, carpet: they tile
    s, w, h = at("cloth")
    yy, xx = np.mgrid[0:h, 0:w]
    weave = np.sin(xx * 2 * np.pi / 5) * np.sin(yy * 2 * np.pi / 5 + (xx // 5 % 2) * np.pi)
    H[s] = weave * .5 + noise(rng, h, w, 2) * .1
    C[s] = lin("#34353a") * (1 + .14 * weave[..., None] + .05 * noise(rng, h, w, 3)[..., None])
    R[s] = .95
    s, w, h = at("grain")
    g = np.abs(noise(rng, h, w, 1.5))
    H[s] = -np.clip(1 - g * 1.6, 0, 1) * 1.2
    C[s] = lin("#141415") * (1 + .1 * noise(rng, h, w, 2)[..., None])
    R[s] = .62 + .08 * np.clip(noise(rng, h, w, 1.5), -1, 1)
    s, w, h = at("carpet")
    H[s] = noise(rng, h, w, .9) * .8
    C[s] = lin("#1b1b1d") * (1 + .25 * noise(rng, h, w, 1)[..., None])
    R[s] = 1
    # hexagonal mesh and radiator fins, seen in the intakes
    s, w, h = at("mesh")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    p = 32.0
    d_ = np.full((h, w), 1e9)
    for ox, oy in ((0, 0), (p / 2, p / 2)):
        cx, cy = (xx + ox) % p - p / 2, (yy + oy) % p - p / 2
        d_ = np.minimum(d_, np.maximum(np.abs(cx) * .5 + np.abs(cy) * .866, np.abs(cx)))
    bar = np.clip((d_ - 10.5) / 2, 0, 1)
    H[s], O[s] = bar * 5, .15 + .85 * bar
    C[s] = lin("#0d0d0e") * (.15 + .85 * bar[..., None])
    R[s] = .5
    s, w, h = at("fins")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    row = np.abs((yy % 24) - 12) < 3.5
    fin = np.abs((xx + (yy // 24 % 2) * 2) % 4 - 2) < 1
    b = np.where(row, 1, .25 + .5 * fin)
    H[s], O[s], C[s], R[s], M[s] = b * 3, b, lin("#5b5a57") * b[..., None] * .6, .6, .7
    # lamp insides
    s, w, h = at("facet")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cx, cy = (xx % 32) / 32 - .5, (yy % 64) / 64 - .5
    H[s] = -(cx ** 2 * 26 + cy ** 2 * 18)
    C[s], R[s], M[s] = lin("#d9dadc"), .07, 1
    s, w, h = at("ridge")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cx, cy = (xx % 16) / 16 - .5, (yy % 16) / 16 - .5
    H[s] = -(cx ** 2 + cy ** 2) * 16
    C[s], R[s], M[s] = lin("#8c0a0c"), .20, .85  # red reflector: dark until light falls straight in
    # dark ribbed trim between the lamps, and a folding sun shade: silver film over foam, pleated and crumpled
    s, w, h = at("ribs")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    fr = (yy % 25.6) / 25.6
    H[s] = 5 * np.clip(fr / .8, 0, 1) * np.clip((1 - fr) / .12, 0, 1)
    C[s], R[s], M[s] = lin("#3a3c3f") * (.55 + .45 * np.clip(fr / .5, 0, 1))[..., None], .28, .75
    s, w, h = at("foil")
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    pl = np.abs((xx / 85.33) % 2 - 1)
    cr = noise(rng, h, w, 5) + .6 * noise(rng, h, w, 14)
    H[s] = 14 * pl + 1.1 * cr
    C[s] = lin("#a4a8ac") * (.72 + .28 * pl + .03 * cr)[..., None]
    R[s], M[s] = .34 + .05 * cr, .75
    # number plate: characters 7 cells wide in the middle, state name above, small line below. White base, dark blue characters
    x0, y0, w, h = AREA["chars"]
    im = Image.new("RGB", (w, h), (226, 228, 226))
    d = ImageDraw.Draw(im)
    bl = Image.new("L", (w, h), 0)
    dl = ImageDraw.Draw(bl)
    cw, chh = w // 12, h // 3
    for i, c in enumerate(CHARS):
        X, Y = i % 12 * cw + cw / 2, i // 12 * chh + chh - 14
        g, wd = text_shapes(c, 132, stroke=.135, stretch=1.0)
        if c == "S":
            from shapely import affinity
            from glyphs import ess
            g = affinity.translate(ess(132, .135), wd / 2, 0)
        k = min(1.0, 74 / wd)
        for p in getattr(g, "geoms", [g]):
            dl.polygon([(X + (a - wd / 2) * k, Y - b) for a, b in p.exterior.coords], fill=255)
            for q in p.interiors:
                dl.polygon([(X + (a - wd / 2) * k, Y - b) for a, b in q.coords], fill=0)
    im.paste((22, 34, 88), (0, 0), bl)
    s, _, _ = at("chars")
    C[s] = np.asarray(im, float) / 255
    H[s] = gaussian_filter(np.asarray(bl, float) / 255 * 4, 2.2)
    R[s] = .42
    for nm, txt, col, hh in (("plate_top", "CALIFORNIA", (178, 26, 38), 52), ("plate_bot", "", (22, 34, 88), 40)):
        s, w, h = at(nm)
        im = Image.new("RGB", (w, h), (226, 228, 226))
        d = ImageDraw.Draw(im)
        if txt:
            g, wd = text_shapes(txt, hh, stroke=.15, stretch=1.15, spacing=.25)
            for p in getattr(g, "geoms", [g]):
                d.polygon([(w / 2 - wd / 2 + a, 76 - b) for a, b in p.exterior.coords], fill=col)
                for q in p.interiors:
                    d.polygon([(w / 2 - wd / 2 + a, 76 - b) for a, b in q.coords], fill=(226, 228, 226))
        for bx in (w * .21, w * .79):
            d.ellipse([bx - 13, h / 2 - 13, bx + 13, h / 2 + 13], fill=(96, 96, 96))
            d.line([bx - 8, h / 2, bx + 8, h / 2], fill=(40, 40, 40), width=3)
        if nm == "plate_bot":  # year sticker
            d.rectangle([w * .87, 14, w * .97, 74], fill=(196, 92, 18)); d.rectangle([w * .03, 14, w * .13, 74], fill=(214, 214, 210))
        C[s], R[s] = np.asarray(im, float) / 255, .42
    s, w, h = at("plate_edge")
    C[s], R[s] = lin("#dfe1df"), .42
    # instrument panel and screen: dark, a few marks
    s, w, h = at("dash")
    im = Image.new("RGB", (w, h), (8, 9, 11))
    d = ImageDraw.Draw(im)
    for i in range(5):
        d.rounded_rectangle([30 + i * 95, 180, 100 + i * 95, 225], 8, outline=(45, 47, 50), fill=(16, 17, 19), width=2)
    d.rounded_rectangle([60, 24, 452, 150], 12, fill=(12, 14, 18), outline=(38, 40, 44), width=3)
    C[s], R[s] = np.asarray(im, float) / 255, .25
    # bumper stickers, 4 x 4 of 128 px, all made up; 0 and 1 are parking permits
    s, w, h = at("stick")
    im = Image.new("RGB", (w, h), (236, 236, 232))
    d = ImageDraw.Draw(im)
    cards = [("#f1f1ec", "Q", "#1d6b3a"), ("#f1f1ec", "Z", "#8a2a7a"), ("#111111", "FOG CLUB", "#f2f2f0"), ("#f3d23a", "HONK SOFTLY", "#141414"), ("#ffffff", "26.2", "#111111"), ("#1f5f8b", "SURF COLD", "#f4ead0"), ("#d7432e", "MY OTHER CAR IS A BUS", "#ffffff"), ("#2e2e2e", "KQZX 91", "#ff9d3b"),
             ("#eceae2", "DOG ON BOARD", "#22333b"), ("#3a6b4a", "PLANT TREES", "#f1efdf"), ("#f2b8c6", "BE NICE", "#5a1735"), ("#f6f4ec", "OCEAN BEACH CHESS", "#1f2d57"), ("#101a3a", "SPACE CAT", "#e7e35a"), ("#e8e8e8", "VOTE", "#b11d2a"), ("#e98a2b", "BIKES", "#141414"), ("#ffffff", "BAKER 7", "#2b2b2b")]
    c = w // 4
    for i, (bg, t, fg) in enumerate(cards):
        x, y = i % 4 * c, i // 4 * c
        col = [tuple(int(q[j:j + 2], 16) for j in (1, 3, 5)) for q in (bg, fg)]
        d.rectangle([x, y, x + c, y + c], fill=col[0])
        ws = t.split(" ") if len(t) > 7 else [t]
        if i < 2:
            d.rectangle([x, y, x + c, y + 26], fill=col[1])
            d.rectangle([x, y + c - 22, x + c, y + c], fill=col[1])
        for j, wd_ in enumerate(ws):
            hh = min(70 if i < 2 else 50, c * .78 / len(ws))
            g, tw = text_shapes(wd_, hh, stroke=.18)
            k = min(1.0, c * .86 / tw)
            for p in getattr(g, "geoms", [g]):
                X, Y = x + c / 2 - tw * k / 2, y + c / 2 + hh / 2 + (j - (len(ws) - 1) / 2) * hh * 1.25
                d.polygon([(X + a * k, Y - b) for a, b in p.exterior.coords], fill=col[1])
                for q in p.interiors:
                    d.polygon([(X + a * k, Y - b) for a, b in q.coords], fill=col[0])
    a = np.asarray(im, float) / 255
    wear = np.clip(noise(rng, h, w, 2.0) - 1.6, 0, 1)
    C[s], R[s] = a * (.86 + .05 * noise(rng, h, w, 20)[..., None]) * (1 - wear[..., None]) + .45 * wear[..., None], .5
    s, w, h = at("rust")
    a = noise(rng, h, w, 5) + .6 * noise(rng, h, w, 1.5)
    C[s] = lin("#5a2c14") * (1 + .25 * a[..., None])
    H[s], R[s] = a * .6, .92
    sporty(at, C, R, M, O, H, put)
    N = normal(H, .55)
    return C, R, M, O, N


def dial_strip(w, h, needles=(0, 1, 2, 3, 4)):
    """five round dials side by side, drawn at twice the size: their faces, and the needles of those in `needles` (the coupe's game turns its own for the others)"""
    from glyphs import text_shapes
    im = Image.new("RGB", (w * 2, h * 2), (6, 6, 7))
    d = ImageDraw.Draw(im)
    for i, (n_, big, red) in enumerate(((8, 0, 0), (32, 1, 0), (9, 1, 7), (6, 0, 0), (8, 0, 0))):
        X, Y, r = (i + .5) * h * 2, h, h * .94
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=(11, 11, 12), outline=(120, 120, 122), width=5)
        m = 8 if n_ == 32 else n_
        for j in range(m * 4 + 1):
            a = np.radians(225 - 270 * j / (m * 4))
            e, l, wd = np.array([np.cos(a), -np.sin(a)]), (.20 if j % 4 == 0 else .10) * r, 5 if j % 4 == 0 else 3
            p, q = np.array([X, Y]) + e * r * .92, np.array([X, Y]) + e * (r * .92 - l)
            d.line([*p, *q], fill=(226, 224, 216) if not red or j < red * 4 else (208, 34, 20), width=wd)
            if j % 4 == 0 and big:
                g, tw = text_shapes(str(j // 4 * (4 if n_ == 32 else 1)), 28, stroke=.17)
                o = np.array([X, Y]) + e * r * .58
                for t in getattr(g, "geoms", [g]):
                    d.polygon([(o[0] - tw / 2 + u, o[1] + 14 - v) for u, v in t.exterior.coords], fill=(226, 224, 216))
                    for z in t.interiors:
                        d.polygon([(o[0] - tw / 2 + u, o[1] + 14 - v) for u, v in z.coords], fill=(11, 11, 12))
        if i not in needles:
            d.ellipse([X - r * .13, Y - r * .13, X + r * .13, Y + r * .13], fill=(30, 30, 32))
            continue
        a = np.radians((190, 214, 201, 150, 170)[i])
        e, g_ = np.array([np.cos(a), -np.sin(a)]), np.array([np.sin(a), np.cos(a)])
        o = np.array([X, Y])
        d.polygon([tuple(o - e * r * .18 + g_ * 5), tuple(o + e * r * .80 + g_ * 2), tuple(o + e * r * .80 - g_ * 2), tuple(o - e * r * .18 - g_ * 5)], fill=(224, 60, 22))
        d.ellipse([X - r * .13, Y - r * .13, X + r * .13, Y + r * .13], fill=(30, 30, 32))
    return im


def sporty(at, C, R, M, O, H, put):
    """what only the coupe has; drawn last, so that the rest of the sheet stays as it is"""
    from glyphs import text_shapes
    rng = np.random.default_rng(77)
    s, w, h = at("wall2")  # half a turn; v = 0 at the rim
    y = (np.arange(h)[::-1] / h)[:, None] * np.ones(w)
    x = np.arange(w)[None] * np.ones((h, 1))
    H_ = 2.6 * np.exp(-((y - .055) / .035) ** 4) + np.exp(-((y - .135) / .008) ** 2) + .9 * np.exp(-((y - .80) / .008) ** 2)  # the rib that keeps kerbs away from the rim
    H_ += .45 * (np.sin(x * 2 * np.pi / 6) > 0) * ((y > .82) & (y < .97))
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    put("NORTH FORK", 250, h * .55, h * .28, 1.32, dr=d)
    put("APEX SPORT", 965, h * .52, h * .22, 1.32, dr=d)
    put("255/35 ZR 20 97Y", 628, h * .50, h * .12, 1.2, dr=d)
    put("MAX LOAD 730 KG  MAX PRESS 340 KPA  RADIAL TUBELESS", 965, h * .77, h * .06, 1.2, dr=d)
    H_ += gaussian_filter(np.asarray(im, float) / 255, .5) * 1.8
    H[s] = gaussian_filter(H_, .5) + noise(rng, h, w, 1.0) * .05
    dust = np.clip(.4 + .25 * noise(rng, h, w, 26), 0, 1)
    C[s] = lin("#19191a") * (1 - .18 * dust[..., None]) + lin("#45423e") * .18 * dust[..., None]
    R[s] = .56 + .18 * dust
    s, w, h = at("disc")  # v = 0 inside; 28 holes in seven curved rows
    y = (np.arange(h)[::-1] / h)[:, None] * np.ones(w)
    x = np.arange(w)[None] * np.ones((h, 1))
    ring = noise(rng, h, 4, (1.1, 9))[:, :1] * np.ones((1, w))
    c = .36 + .022 * ring + .012 * noise(rng, h, w, (1, 60))
    c = np.where(y > .955, .24, c)
    C[s] = c[..., None] * np.array([1.0, .985, .97])
    R[s], M[s] = .40 + .05 * ring, .75
    hole = np.full((h, w), 9.0)
    n = 7
    for i in range(-1, n + 1):
        for k, q in enumerate((.17, .39, .61, .83)):
            cx, cy = (i + .5 + .30 * k * .8 - .30) * w / n, (1 - q) * h
            hole = np.minimum(hole, np.hypot((x - cx) / 7.4, (np.arange(h)[:, None] - cy) / 6.0))
    k = np.clip((1.12 - hole) * 6, 0, 1)
    C[s] *= (1 - .97 * k)[..., None]
    R[s], M[s], O[s] = R[s] * (1 - k) + .95 * k, M[s] * (1 - k), 1 - .8 * k
    H[s] = -3.0 * k + 1.2 * np.exp(-((hole - 1.25) / .15) ** 2) * 0
    s, w, h = at("dials")
    im = dial_strip(w, h)
    C[s], R[s] = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255, .22
    s, w, h = at("map")  # the screen in the middle of the dashboard
    im = Image.new("RGB", (w * 2, h * 2), (10, 13, 19))
    d = ImageDraw.Draw(im)
    a = np.radians(9)
    T = lambda u, v: (470 + u * np.cos(a) - v * np.sin(a), 120 + u * np.sin(a) + v * np.cos(a))
    d.polygon([T(-190, -260), T(-120, -260), T(-120, 260), T(-190, 260)], fill=(16, 32, 26))
    d.polygon([T(230, -260), T(700, -260), T(700, 260), T(300, 260), T(210, 40)], fill=(14, 26, 44))
    for i in range(-12, 13):
        d.line([*T(i * 34, -300), *T(i * 34, 300)], fill=(40, 46, 58), width=5 if i % 4 == 0 else 2)
        d.line([*T(-420, i * 26), *T(420, i * 26)], fill=(40, 46, 58), width=5 if i % 4 == 1 else 2)
    d.line([*T(34, 300), *T(34, 26), *T(136, 26), *T(136, -300)], fill=(58, 132, 222), width=9, joint="curve")
    d.polygon([T(34, 28), T(24, 56), T(34, 49), T(44, 56)], fill=(236, 240, 246))
    d.rectangle([0, 0, 176, h * 2], fill=(7, 8, 11))
    for i in range(4):
        d.rounded_rectangle([22, 22 + i * 52, 52, 48 + i * 52], 6, fill=((56, 122, 200), (190, 78, 52), (72, 152, 98), (120, 122, 130))[i])
        d.rectangle([66, 30 + i * 52, 66 + (80, 62, 92, 70)[i], 38 + i * 52], fill=(120, 124, 132))
    C[s], R[s] = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255 * 1.25, .10
    white = lin(SW["white"][0])
    s, w, h = at("hide")
    g = np.abs(noise(rng, h, w, 1.25))
    H[s] = -np.clip(1 - g * 1.9, 0, 1) * .34 + .08 * noise(rng, h, w, 6)
    C[s] = white * (1 - .05 * np.clip(1 - g * 1.9, 0, 1) + .02 * noise(rng, h, w, 12))[..., None]
    R[s] = .50 + .05 * np.clip(noise(rng, h, w, 2), -1, 1)
    s, w, h = at("seam")  # two rows of stitches beside a fold
    y = np.arange(h)[:, None] * np.ones(w)
    x = np.arange(w)[None] * np.ones((h, 1))
    fold = np.exp(-((y - h / 2) / 2.2) ** 2)
    st_ = sum(np.clip(1.3 - np.hypot(((x + 4 * (o > h / 2)) % 16 - 8) / 5.0, (y - o) / 1.9), 0, 1) for o in (h * .30, h * .70))
    st_ = np.clip(st_ * 2, 0, 1)
    H[s] = -4 * fold + 2.2 * st_ + .10 * noise(rng, h, w, 2)
    C[s] = white * (1 - .55 * fold)[..., None] * (1 + .30 * st_[..., None])
    R[s] = .55
    s, w, h = at("holes")  # perforated hide in the middle of the seats
    y, x = np.mgrid[0:h, 0:w].astype(float)
    dd = np.full((h, w), 9.0)
    for ox, oy in ((0, 0), (8, 8)):
        dd = np.minimum(dd, np.hypot((x + ox) % 16 - 8, (y + oy) % 16 - 8))
    k = np.clip(2.9 - dd, 0, 1)
    H[s], C[s], R[s], O[s] = -2.5 * k, white * (.93 - .72 * k)[..., None], .55, 1 - .5 * k
    s, w, h = at("hair")
    own = np.random.default_rng(77)
    fine, lock = noise(own, h, w, (26, .7)), noise(own, h, w, (60, 5))
    y = np.arange(h)[:, None] * np.ones(w)
    bend = (3.0 * np.sin(y * 2 * np.pi / h) + 0 * y).astype(int)
    x = (np.arange(w)[None] + bend) % w
    a = np.take_along_axis(fine * .75 + lock * .65, x, 1)
    H[s] = .34 * a
    C[s] = white * np.clip(.88 + .095 * a, .45, 1.3)[..., None]
    R[s], O[s] = np.clip(.42 - .05 * a, .3, .6), np.clip(.85 + .25 * a, .35, 1)


GRADES = 4  # of dirt: washed yesterday, a week, a month, never


def grade(dirt):
    return int(np.searchsorted((.42, .68, .88), dirt))


def paint_uv(uv, dirt):
    """the body's own u, v (v = height / 1.6 m) -> the row of the sheet for this much dirt"""
    return np.stack([uv[:, 0], (grade(dirt) + np.clip(uv[:, 1], .006, .985)) / GRADES], 1)


def paint():
    """dust and road film on the clear coat, one row per grade of dirt from the bottom up (u along the car, v up, tiles in u); 0 = polished, 1 = dull"""
    W, Hh = 1024, 256
    y = (np.arange(Hh)[::-1] / Hh)[:, None] * np.ones(W)  # 0 = ground, 1 = 1.6 m
    rows = []
    for g, (all_, low_, spot, tall) in enumerate(((.0, .30, .10, 5.0), (.035, .55, .25, 4.0), (.11, .80, .40, 3.2), (.34, .90, .45, 2.5))):
        rng = np.random.default_rng(9 + g)
        n = noise(rng, Hh, W, 40) * .35 + noise(rng, Hh, W, 10) * .15 + noise(rng, Hh, W, 2) * .25
        runs = noise(rng, 2, W, 2.5)[:1] * np.ones((Hh, 1))  # where rain has run down through the dust
        spots = np.clip(noise(rng, Hh, W, 1.0) - 2.1, 0, 1)
        low = np.clip(1.15 - y * tall + n * .18, 0, 1)
        rows.append(np.clip(all_ * (1 + .30 * n - .28 * np.clip(runs - .6, 0, 1.5) * (y < .62)) + low_ * low ** 1.5 + spots * spot, 0, 1))
    return np.concatenate(rows[::-1])


def save(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    C, R, M, O, N = parts()
    q = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(q(C)).save(folder / "car_parts_c.png")
    Image.fromarray(q(np.stack([O, R, M], -1))).save(folder / "car_parts_orm.png")
    Image.fromarray(q(N * .5 + .5)).save(folder / "car_parts_n.png")
    film = paint()
    Image.fromarray(q(np.stack([1 - .70 * film, .022 + .55 * film, 0 * film], -1))).save(folder / "car_film_coat.png")  # R = coat, G = coat roughness
    Image.fromarray(q(np.stack([0 * film + 1, .36 + .45 * film, .38 * (1 - film)], -1))).save(folder / "car_film_orm.png")
    w, h = AREA["dials"][2:]
    dial_strip(w, h, (0, 3, 4)).resize((w * 2, h * 2), Image.LANCZOS).save(folder / "coupe_dials_c.png")  # the coupe's own, at twice the size of the sheet's


if __name__ == "__main__":
    save(sys.argv[1])

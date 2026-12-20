"""Textures of the metal and concrete street poles, lamps and traffic lights. python steel_sheet.py <folder>
writes steel_skin_{c,orm,n}.png and steel_bits_{c,orm,n}.png

steel_skin: five pole skins side by side, each once round the pole in u. In v two bands: LOW, the first 2.3 m above the ground with dirt,
tags, tape and what stickers leave; TILE repeats above it. steel_bits: housings, lenses, doors, stickers, paper signs, swatches. All words are made up."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "street"))
import glyphs as G
from sheet_tools import lin, mix, noise, normals, polys

S = 2048
LOW, TILE = 2.30, 1.90
SKINS = ("galv0", "galv1", "conc", "brown", "green")
CW = 408  # a column
WT = int(round(S * TILE / (LOW + TILE)))
SKIN = {n: (i * CW + 2, 0, CW - 8, S) for i, n in enumerate(SKINS)}

AREA = {"black": (0, 0, 512, 512), "dgreen": (520, 0, 256, 512), "alu": (784, 0, 256, 256), "led": (784, 264, 256, 192), "lens_r": (1048, 0, 200, 200), "lens_y": (1256, 0, 200, 200), "lens_g": (1464, 0, 200, 200),
        "ped": (1048, 208, 512, 448), "louvre": (1672, 0, 200, 420), "edge": (1880, 0, 160, 64), "cab0": (0, 664, 380, 660), "cab1": (388, 664, 380, 660), "cab2": (776, 664, 380, 660), "art": (1164, 664, 720, 660),
        "stickers": (0, 1332, 504, 504), "paper": (512, 1332, 560, 370), "grout": (1080, 1332, 256, 256), "rust": (1344, 1332, 256, 256), "cast": (1608, 1332, 256, 256), "plate": (1572, 440, 300, 200), "tape": (512, 1712, 512, 60)}
CELL = 60
SW = {"zinc": ("#94979a", .45, .85), "steel": ("#7f8284", .38, .9), "rusty": ("#5b3a26", .85, .15), "black": ("#0d0d0e", .5, 0), "rubber": ("#0b0b0b", .75, 0), "grey": ("#7f8485", .5, 0), "dark": ("#060606", .95, 0), "yellow": ("#d9a516", .45, 0),
      "red": ("#7c1712", .5, 0), "clear": ("#3c4042", .12, 0), "white": ("#c9c8c2", .5, 0), "brass": ("#8d6d33", .4, .9), "brownp": ("#33231a", .5, 0), "greenp": ("#27382f", .5, 0), "led": ("#e7dca6", .3, 0), "cable": ("#121212", .6, 0)}
SWPOS = {k: (1080 + (i % 8) * CELL, 1600 + (i // 8) * CELL) for i, k in enumerate(SW)}


def _uv(r, u, v):
    x, y, w, h = r
    m = 1.5
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def uv(name, u, v):
    return _uv(AREA[name], u, v)


def skin_uv(name, u, z):
    """u once round, z in metres of the sheet: 0..LOW, then LOW..LOW + TILE"""
    x, y, w, h = SKIN[name]
    return np.stack([(x + np.clip(u, 0, 1) * w) / S, np.clip(z / (LOW + TILE), 0, 1) * (1 - 2 / S) + 1 / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + CELL / 2) / S, 1 - (y + CELL / 2) / S], (n, 1))


def tag(d, rng, x, y, w, h, col, width):
    """a hand-drawn tag: one fast line with loops"""
    from scipy.interpolate import CubicSpline
    n = rng.integers(5, 9)
    t, k = np.linspace(0, 1, 160), np.linspace(0, 1, n)
    cx, cy = np.linspace(0, w, n) + rng.normal(0, w * .10, n), rng.uniform(-.5, .5, n) * h
    a, b = CubicSpline(k, cx)(t) + np.sin(t * rng.uniform(18, 30)) * w * .06, CubicSpline(k, cy)(t) + np.cos(t * rng.uniform(18, 30)) * h * .18
    d.line([(x + p, y + q) for p, q in zip(a, b)], fill=col, width=width, joint="curve")


def lettering(d, t, x, y, hh, fill, bg, width, stroke=.18, space=.15):
    from shapely import affinity
    g, tw = G.text_shapes(t, hh, stroke, space)
    f = min(1, width / tw)
    polys(d, affinity.scale(g, f, 1, origin=(0, 0)), x - tw * f / 2, y + hh, 1, fill, bg)


def skins():
    rng = np.random.default_rng(31)
    C, R, M, H = np.zeros((S, S, 3)) + .4, np.full((S, S), .6), np.zeros((S, S)), np.zeros((S, S))
    z = (np.arange(S)[::-1] + .5) / S * (LOW + TILE)
    row = (np.arange(S) % WT)  # the low band goes on from the repeating one

    def per(s):
        return noise(rng, WT, SKIN["conc"][2], s, "wrap")[row]
    ppm = S / (LOW + TILE)
    for name in SKINS:
        x, _, w, _ = SKIN[name]
        sl = (slice(0, S), slice(x, x + w))
        Z = z[:, None] * np.ones(w)
        cl, mid, fi, run = per((70, 40)), per((16, 12)), per(1.3), per((130, 2.6))
        low = np.clip((LOW - Z) / .25, 0, 1)
        splash = np.clip(1 - Z / (.50 + .12 * per((30, 14))), 0, 1) ** 1.3
        if name.startswith("galv"):
            old = name == "galv1"
            from scipy.spatial import cKDTree
            n = 5200
            p = np.stack([rng.uniform(0, WT, n), rng.uniform(0, w, n)], 1)
            P = np.concatenate([p + [i * WT, j * w] for i in (-1, 0, 1) for j in (-1, 0, 1)])
            yy, xx = np.mgrid[0:WT, 0:w]
            q, i = cKDTree(P).query(np.stack([yy.ravel(), xx.ravel()], 1), 2)
            tone, line = rng.normal(0, 1, n)[i[:, 0] % n].reshape(WT, w)[row], np.clip(1 - (q[:, 1] - q[:, 0]).reshape(WT, w) / 1.1, 0, 1)[row]
            a = .85 if old else .45
            c = lin("#a3a6a7") * (1 + .05 * (1 - a * .6) * tone[..., None] + .05 * cl[..., None] + .02 * fi[..., None] - .04 * line[..., None])
            c = mix(c, lin("#85847f"), a * (.45 + .2 * cl))
            c = mix(c, lin("#5b5852"), .26 * np.clip(run - .6, 0, 2) * (.5 + a))
            rn = per((14, 7)) + .6 * per((4, 2))
            rust = np.clip(rn - (2.55 if old else 3.1) + 2.4 * np.exp(-Z / .07) * low, 0, 1)
            met, rou, h = .72 * (1 - .4 * a) * (1 - rust), .44 + .20 * a + .03 * cl + .4 * rust, -.12 * line + rust * (.7 + .5 * per(2))
        elif name == "conc":
            gr = per(.8)
            c = lin("#a29b8d") * (1 + .055 * cl[..., None] + .035 * mid[..., None] + .03 * fi[..., None])
            ston = np.clip(per(1.6) - 1.05, 0, 1)
            c = mix(c, lin("#6f675b"), .45 * ston); c = mix(c, lin("#d0c9ba"), .5 * np.clip(-per(1.8) - 1.35, 0, 1))
            c = mix(c, lin("#4c463d"), .34 * np.clip(run - .5, 0, 2))
            pore = np.clip(per(2.0) - 2.55, 0, 1) * 1.6
            c = mix(c, lin("#2d2924"), np.clip(pore, 0, .8))
            rust = np.clip(per((26, 3)) - 3.0, 0, 1)
            c = mix(c, lin("#7c4a28"), .7 * rust)
            crack = np.abs(per((60, 9)))
            crack = np.clip(1 - crack / .012, 0, 1) * (per((40, 40)) > .55)
            c = mix(c, lin("#39342d"), .75 * crack)
            met, rou, h = 0 * Z, .90 + 0 * Z, .16 * gr + .10 * fi - 2.0 * pore - 1.5 * crack + .3 * mid
        else:
            base, under = (lin("#3b2a20"), lin("#6d6f6a")) if name == "brown" else (lin("#4e5a52"), lin("#7d6a54"))
            c = base * (1 + .06 * cl[..., None] + .03 * mid[..., None])
            brush = per((40, .8))
            c = c * (1 + .025 * brush[..., None])
            c = mix(c, c * .6 + .4 * lin("#a79d90"), np.clip(.18 + .12 * cl, 0, .5))                    # chalked by the sun
            c = mix(c, lin("#8a8378"), .16 * np.clip(run - .6, 0, 2))
            chip_ = per((5, 4)) + .55 * per((1.6, 1.4)) + .25 * cl
            edge = 2.55 - .75 * np.exp(-((Z - 1.0) / .7) ** 2) * low - 1.0 * np.exp(-Z / .10) * low
            chip = np.clip((chip_ - edge) * 5, 0, 1)
            deep = np.clip((chip_ - edge - .35) * 5, 0, 1)
            c = mix(c, under * (1 + .05 * mid[..., None]), chip)
            rc = mix(np.ones((S, w, 3)) * lin("#6e3d20"), lin("#371f13"), .5 + .4 * per(2.5))
            c = mix(c, lin("#7a563a"), .35 * np.clip(gaussian_filter(deep, (22, 2.2)) * 1.6, 0, 1))
            c = mix(c, rc, deep)
            met, rou, h = 0 * Z, .52 + .05 * cl + .3 * deep + .1 * chip, -1.3 * chip - .4 * deep + .5 * deep * per(1.8)
        # ---- the low band: hands, dogs, tags, tape, glue
        c = mix(c, lin("#4b443c"), (.60 if name != "conc" else .45) * splash * low)
        met = met * (1 - .8 * splash * low)
        rou = np.clip(rou + .25 * splash * low, .2, .97)
        im = Image.new("RGBA", (w * 2, S * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        pal = [(16, 16, 18), (18, 24, 96), (150, 20, 26), (214, 214, 208), (12, 70, 46)]
        for i in range({"galv0": 2, "galv1": 5, "conc": 4, "brown": 3, "green": 5}[name]):
            zz = rng.uniform(.9, 2.0)
            hh = rng.uniform(.05, .13)
            x0 = rng.uniform(.04, .30) * w * 2
            tag(d, rng, x0, (S - zz * ppm) * 2, rng.uniform(.35, .60) * w * 2, hh * ppm * 2, (*pal[int(rng.integers(5))], int(rng.uniform(170, 235))), int(rng.integers(5, 14)))
        q = np.asarray(im.resize((w, S), Image.LANCZOS), float) / 255
        k = q[..., 3] * np.clip(.86 + .10 * per(3), 0, 1)
        c = mix(c, q[..., :3], k)
        met = met * (1 - k)
        im = Image.new("L", (w, S), 0)
        d = ImageDraw.Draw(im)
        for i in range({"galv0": 3, "galv1": 7, "conc": 3, "brown": 5, "green": 6}[name]):  # glue and torn paper
            zz, a, b = rng.uniform(.9, 2.1), rng.uniform(40, 130), rng.uniform(26, 80)
            x0 = rng.uniform(2, w - a - 2)
            d.rounded_rectangle([x0, S - zz * ppm, x0 + a, S - zz * ppm + b], 4, fill=int(rng.uniform(110, 235)))
        rs = np.asarray(im, float) / 255 * np.clip(.55 + .6 * per((3, 6)), 0, 1)
        c = mix(c, lin("#c4c0b3"), rs * .8)
        met, rou, h = met * (1 - rs), rou * (1 - rs * .5) + .8 * rs * .5, h + rs * .8
        im = Image.new("L", (w, S), 0)
        d = ImageDraw.Draw(im)
        for i in range(50):  # scratches from bicycles, keys, straps
            y0, x0, a, L = S - rng.uniform(.25, 1.7) * ppm, rng.integers(0, w), rng.normal(0, .5), rng.uniform(8, 70)
            d.line([x0, y0, x0 + np.cos(a) * L, y0 + np.sin(a) * L], fill=int(rng.uniform(50, 190)), width=1)
        sc = np.asarray(im, float) / 255 * low
        c = mix(c, lin("#cfd0cd") if name.startswith("galv") else lin("#a8a49b"), sc * .5)
        C[sl], R[sl], M[sl], H[sl] = c, rou, met, h
    for name in SKINS:  # a margin that repeats the other side
        x, _, w, _ = SKIN[name]
        for A in (C, R, M, H):
            A[:, x + w:x + w + 3], A[:, max(x - 2, 0):x] = A[:, x:x + 3], A[:, x + w - 2:x + w] if x >= 2 else A[:, x:x]
    return C, np.stack([np.ones((S, S)), R, M], -1), normals(H, .45)


def hand(cx, cy, s):
    """upraised hand, palm to the reader; s = its height"""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    f = [LineString([(x0 * s, .02 * s), (x1 * s, y * s)]).buffer(.052 * s) for x0, x1, y in ((-.135, -.175, .30), (-.045, -.060, .40), (.050, .055, .39), (.140, .165, .30))]
    f.append(LineString([(.16 * s, -.22 * s), (.33 * s, .02 * s)]).buffer(.055 * s))
    f.append(Polygon([(-.19 * s, .06 * s), (.19 * s, .06 * s), (.20 * s, -.22 * s), (.11 * s, -.42 * s), (-.11 * s, -.42 * s), (-.19 * s, -.22 * s)]).buffer(.03 * s))
    from shapely import affinity
    return affinity.translate(unary_union(f), cx, cy)


def man(cx, cy, s):
    """walking person"""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    from shapely import affinity
    L = lambda p, r: LineString([(a * s, b * s) for a, b in p]).buffer(r * s)
    g = [Point(.03 * s, .42 * s).buffer(.075 * s), L([(.02, .25), (-.02, -.02)], .085), L([(-.03, -.05), (.10, -.24), (.13, -.45)], .050), L([(-.03, -.05), (-.10, -.26), (-.24, -.42)], .050),
         L([(.03, .27), (.17, .10), (.27, .12)], .038), L([(-.01, .27), (-.16, .14), (-.20, -.02)], .038), L([(.13, -.46), (.19, -.46)], .036)]
    return affinity.translate(unary_union(g), cx, cy)


SEGS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def digit(ch, cx, cy, w, h):
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    a, b, g = w / 2, h / 2, .1 * w
    P = {"a": ((-a + g, b), (a - g, b)), "b": ((a, b - g), (a, g)), "c": ((a, -g), (a, -b + g)), "d": ((-a + g, -b), (a - g, -b)), "e": ((-a, -g), (-a, -b + g)), "f": ((-a, b - g), (-a, g)), "g": ((-a + g, 0), (a - g, 0))}
    return unary_union([LineString([(cx + x, cy + y) for x, y in P[s]]).buffer(.13 * w, cap_style="square") for s in SEGS[ch]])


def bits():
    rng = np.random.default_rng(32)
    C, R, M, O, H = np.zeros((S, S, 3)) + .3, np.full((S, S), .6), np.zeros((S, S)), np.ones((S, S)), np.zeros((S, S))

    def at(n):
        x, y, w, h = AREA[n]
        return (slice(y, y + h), slice(x, x + w)), w, h
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        sl = (slice(y, y + CELL), slice(x, x + CELL))
        C[sl], R[sl], M[sl] = lin(c), r, m
    # ---- painted housings: dust on top, chalky, runs
    for nm, col, dust in (("black", "#17181a", "#77736b"), ("dgreen", "#1f2d25", "#7d7a6c")):
        s, w, h = at(nm)
        yy = np.linspace(0, 1, h)[:, None] * np.ones(w)
        cl, fi, run = noise(rng, h, w, 40, "wrap"), noise(rng, h, w, 1.1, "wrap"), noise(rng, h, w, (50, 1.8), "wrap")
        c = lin(col) * (1 + .12 * cl[..., None] + .05 * fi[..., None])
        c = mix(c, lin(dust), np.clip(.13 + .05 * cl + .22 * np.clip(.12 - yy, 0, 1) / .12 + .10 * np.clip(run - .8, 0, 2), 0, .5))
        ch = np.clip(noise(rng, h, w, 2.2, "wrap") + .4 * cl - 3.0, 0, 1) * 2
        C[s], R[s], H[s] = mix(c, lin("#8c8d8c"), np.clip(ch, 0, .8)), .50 + .07 * cl + .10 * np.clip(run - .8, 0, 1), -np.clip(ch, 0, 1)
    s, w, h = at("alu")
    cl, fi, run = noise(rng, h, w, 30, "wrap"), noise(rng, h, w, 1.0, "wrap"), noise(rng, h, w, (40, 1.6), "wrap")
    c = lin("#8b8f91") * (1 + .05 * cl[..., None] + .04 * fi[..., None])
    C[s], R[s], M[s], H[s] = mix(c, lin("#4e4b45"), .22 * np.clip(run - .6, 0, 2)), .55 + .04 * cl, .25, 0
    # ---- LED panel of a street light: chips behind a clear cover
    s, w, h = at("led")
    yy, xx = np.mgrid[0:h, 0:w]
    nx, ny = 8, 6
    fx, fy = (xx / w * nx) % 1 - .5, (yy / h * ny) % 1 - .5
    q = np.maximum(np.abs(fx), np.abs(fy))
    c = mix(np.ones((h, w, 3)) * lin("#b9bbb8"), lin("#e9c95a"), np.clip((.20 - q) * 14, 0, 1))
    c = mix(c, lin("#7c7f7e"), np.clip((q - .40) * 12, 0, 1))
    C[s], R[s], H[s] = c * (1 - .25 * np.clip(1 - q / .5, 0, 1)[..., None] * (q > .2)[..., None]), .16, 2.0 * np.clip(.5 - np.hypot(fx, fy), 0, 1) ** .5
    # ---- lenses: a tinted cover with small cells, darker towards the rim; with the light off nearly black in the middle
    for nm, col in (("lens_r", "#3f0b09"), ("lens_y", "#4b3208"), ("lens_g", "#0c2f26")):
        s, w, h = at(nm)
        yy, xx = np.mgrid[0:h, 0:w]
        X, Y = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        r = np.hypot(X, Y)
        p = 7.
        cell = np.hypot((xx / p + (np.floor(yy / p) % 2) * .5) % 1 - .5, (yy / p) % 1 - .5)
        C[s] = np.clip(lin(col) * (.75 + .55 * np.clip(.5 - cell, 0, 1) - .25 * r)[..., None] * (1 + .5 * np.clip(-Y, 0, 1))[..., None], 0, 1)
        R[s], H[s] = .16 + .10 * np.clip(Y, 0, 1), 1.4 * np.clip(.5 - cell, 0, 1)
    # ---- dark window of the pedestrian light, its symbols just visible
    s, w, h = at("ped")
    im = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(im)
    sc = w * 2 / .44
    for g, v in ((hand(-.115, 0, .27), 60), (man(-.115, 0, .27), 60), (digit("8", .055, 0, .062, .17), 70), (digit("8", .155, 0, .062, .17), 70)):
        polys(d, g, w, h, sc, v, 0)
    k = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    yy, xx = np.mgrid[0:h, 0:w]
    dots = np.clip(.42 - np.hypot(xx / 9 % 1 - .5, yy / 9 % 1 - .5), 0, 1) * 3
    C[s] = mix(np.ones((h, w, 3)) * lin("#0a0a0b"), lin("#5d5850"), k * dots) * (1 + .1 * noise(rng, h, w, 40, "wrap")[..., None])
    R[s], H[s] = .28, .6 * dots * (k > .1)
    # ---- back plate with louvres, its reflecting edge
    s, w, h = at("louvre")
    yy, xx = np.mgrid[0:h, 0:w]
    ph = (yy % 21) / 21
    C[s], R[s], H[s] = lin("#161719") * (1 - .55 * np.clip((ph - .62) * 8, 0, 1) + .55 * np.clip((.12 - ph) * 9, 0, 1))[..., None] * (1 + .08 * noise(rng, h, w, 20, "wrap")[..., None]), .55, 3 * ph
    s, w, h = at("edge")
    yy, xx = np.mgrid[0:h, 0:w]
    hexa = np.clip(1 - np.abs((xx / 6 + yy / 10) % 1 - .5) / .08, 0, 1) + np.clip(1 - np.abs((xx / 6 - yy / 10) % 1 - .5) / .08, 0, 1)
    C[s], R[s] = mix(lin("#d8a30f") * (1 + .05 * noise(rng, h, w, 9, "wrap")[..., None]), lin("#a87c0a"), .25 * np.clip(hexa, 0, 1)), .35
    # ---- controller cabinets: door with louvres, lock, stickers and tags
    st = np.asarray(Image.open(Path.home() / "scratch-ref/sf-drive/work/props/street/tex/street_c.png").convert("RGB"), float)[1250:1754, 1544:2048] / 255
    s, w, h = at("stickers")
    C[s], R[s] = st, .5
    H[s] = 0
    for nm, base, met in (("cab0", "#9a9d9e", .45), ("cab1", "#2b3d33", 0), ("cab2", "#8f9491", .1)):
        s, w, h = at(nm)
        yy, xx = np.mgrid[0:h, 0:w]
        cl, fi, run = noise(rng, h, w, 60, "nearest"), noise(rng, h, w, (1, 30), "nearest"), noise(rng, h, w, (90, 1.8), "nearest")
        c = lin(base) * (1 + .05 * cl[..., None] + .008 * fi[..., None])
        c = mix(c, lin("#5a554c"), .24 * np.clip(run - .6, 0, 2) + .5 * np.clip((yy / h - .86) / .14, 0, 1) * np.clip(.6 + .3 * cl, 0, 1))
        im = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for i in range({"cab0": 5, "cab1": 6, "cab2": 3}[nm]):
            tag(d, rng, rng.uniform(.05, .35) * w * 2, rng.uniform(.2, .75) * h * 2, rng.uniform(.3, .6) * w * 2, rng.uniform(.05, .16) * h * 2, (*[(15, 15, 17), (180, 24, 30), (225, 225, 220), (25, 40, 120)][int(rng.integers(4))], 230), int(rng.integers(6, 20)))
        q = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
        c = mix(c, q[..., :3], q[..., 3])
        g = np.zeros((h, w))
        for y0, y1 in ((.07, .17), (.80, .90)):  # air slots
            k = (yy / h > y0) & (yy / h < y1) & (xx / w > .2) & (xx / w < .8)
            ph = (yy % 11) / 11
            c = np.where(k[..., None], c * (1 - .75 * np.clip((ph - .55) * 6, 0, 1))[..., None], c)
            g = np.where(k, 2 * ph, g)
        for i in range({"cab0": 9, "cab1": 5, "cab2": 2}[nm]):
            j, sz = int(rng.integers(16)), int(rng.uniform(34, 74))
            y0, x0 = int(rng.uniform(.2, .75) * h), int(rng.uniform(.06, .78) * w)
            p = Image.fromarray((st[j // 4 * 126:j // 4 * 126 + 126, j % 4 * 126:j % 4 * 126 + 126] * 255).astype(np.uint8)).resize((sz, sz), Image.LANCZOS)
            a = np.asarray(p, float) / 255
            c[y0:y0 + sz, x0:x0 + sz] = a[:c[y0:y0 + sz].shape[0], :c[:, x0:x0 + sz].shape[1]] * .9
        C[s], R[s], M[s], H[s] = c, .48 + .05 * cl, met * (1 - q[..., 3]), g
    # ---- a painted cabinet: hills, houses, fog, a very large flower. Round three sides
    s, w, h = at("art")
    im = Image.new("RGB", (w * 2, h * 2), "#f0b35c")
    d = ImageDraw.Draw(im)
    W2, H2 = w * 2, h * 2
    for i in range(9):
        d.rectangle([0, i * H2 * .05, W2, (i + 1) * H2 * .05], fill=tuple(int(a + (b - a) * i / 8) for a, b in zip((62, 88, 140), (244, 178, 92))))
    d.ellipse([W2 * .40, H2 * .13, W2 * .60, H2 * .13 + W2 * .20], fill="#f7e3a1")
    for k, (c, y0, a) in enumerate((("#8a4f7d", .42, .06), ("#50427a", .50, .05), ("#2c5a6b", .60, .06), ("#1f4a3a", .72, .04))):
        d.polygon([(x, H2 * (y0 - a * np.sin(x / W2 * (5 + 2 * k) + k * 2) - a * .4 * np.sin(x / W2 * 17 + k))) for x in range(0, W2 + 1, 12)] + [(W2, H2), (0, H2)], fill=c)
    hc = ["#e8a0a8", "#f2e2b0", "#8fc1c4", "#d9744f", "#c6b7dc", "#f3efe2", "#79a56a"]
    x = 0
    while x < W2:
        b, t = int(rng.uniform(60, 100)), int(H2 * rng.uniform(.60, .70))
        d.rectangle([x, t, x + b - 4, H2 * .92], fill=hc[int(rng.integers(7))]); d.polygon([(x, t), (x + b / 2, t - b * .55), (x + b - 4, t)], fill="#3a2f45")
        for r_ in range(3):
            d.rectangle([x + b * .2, t + 20 + r_ * 70, x + b * .45, t + 60 + r_ * 70], fill="#27304a"); d.rectangle([x + b * .55, t + 20 + r_ * 70, x + b * .8, t + 60 + r_ * 70], fill="#f7d774")
        x += b
    for cx, cy, r_ in ((W2 * .12, H2 * .50, 100), (W2 * .86, H2 * .56, 130)):
        d.line([cx, cy, cx + 20, H2], fill="#1b3a24", width=16)
        for i in range(12):
            a = i * np.pi / 6
            d.ellipse([cx + r_ * .62 * np.cos(a) - r_ * .30, cy + r_ * .62 * np.sin(a) - r_ * .30, cx + r_ * .62 * np.cos(a) + r_ * .30, cy + r_ * .62 * np.sin(a) + r_ * .30], fill="#e2542e" if i % 2 else "#f08a3a")
        d.ellipse([cx - r_ * .4, cy - r_ * .4, cx + r_ * .4, cy + r_ * .4], fill="#3a1f16")
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    cl = noise(rng, h, w, 50, "wrap")
    yy, xx = np.mgrid[0:h, 0:w]
    C[s] = mix(a * (.88 + .04 * cl[..., None]), lin("#5a554c"), .10 * np.clip(noise(rng, h, w, (90, 1.8), "wrap") - .6, 0, 2) + .45 * np.clip((yy / h - .9) / .1, 0, 1))
    R[s], H[s] = .5, 0
    # ---- paper: temporary parking signs, two each on the pole for the film crew and the moving truck
    s, w, h = at("paper")
    im = Image.new("RGB", (w * 3, h * 3), "#efeee9")
    d = ImageDraw.Draw(im)
    for i in range(2):
        X, W3, H3 = i * w * 3 // 2, w * 3 // 2, h * 3
        red = "#b3161c"
        d.rectangle([X, 0, X + W3, H3], fill="#efeee9" if i == 0 else "#f1e64a"); d.rectangle([X + 18, 18, X + W3 - 18, H3 - 18], outline=red if i == 0 else "#17150f", width=10)
        bg, fg = ("#efeee9", red) if i == 0 else ("#f1e64a", "#17150f")
        lettering(d, "TEMPORARY", X + W3 / 2, H3 * .07, H3 * .075, fg, bg, W3 * .8)
        lettering(d, "NO STOPPING", X + W3 / 2, H3 * .19, H3 * .13, fg, bg, W3 * .86)
        lettering(d, "TOW AWAY", X + W3 / 2, H3 * .36, H3 * .10, fg, bg, W3 * .7)
        lettering(d, ("THU 7 AM TO 6 PM", "SAT 8 AM TO 5 PM")[i], X + W3 / 2, H3 * .52, H3 * .075, "#17150f", bg, W3 * .84)
        lettering(d, ("FOG CITY PICTURES", "BAY LEAF MOVERS")[i], X + W3 / 2, H3 * .66, H3 * .055, "#17150f", bg, W3 * .8)
        for j in range(5):
            y0 = H3 * (.78 + .032 * j)
            d.rectangle([X + W3 * .1, y0, X + W3 * rng.uniform(.6, .9), y0 + 9], fill="#6a675f")
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    C[s] = mix(a, lin("#b6ad98"), np.clip(.22 + .14 * noise(rng, h, w, 30, "wrap"), 0, .6)); R[s], H[s] = .7, 1.6 * noise(rng, h, w, (30, 14), "wrap")
    s, w, h = at("tape")
    C[s], R[s] = mix(lin("#8f7a4c") * (1 + .05 * noise(rng, h, w, (2, 40), "wrap")[..., None]), lin("#6b5d3c"), .3 * np.clip(noise(rng, h, w, (6, 30), "wrap"), 0, 1)), .30
    # ---- number plate of the pole
    s, w, h = at("plate")
    im = Image.new("RGB", (w * 3, h * 3), "#c9b23a")
    d = ImageDraw.Draw(im)
    d.rectangle([8, 8, w * 3 - 8, h * 3 - 8], outline="#17150f", width=8)
    lettering(d, "SFL 28 417", w * 1.5, h * .4, h * .9, "#17150f", "#c9b23a", w * 2.6); lettering(d, "STREET LIGHT", w * 1.5, h * 1.8, h * .5, "#17150f", "#c9b23a", w * 2.4)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    C[s], R[s] = mix(a, lin("#857a4a"), np.clip(.2 + .2 * noise(rng, h, w, 12, "wrap"), 0, .7)), .5
    # ---- mortar, rust, cast iron
    s, w, h = at("grout")
    n = noise(rng, h, w, 1.1, "wrap") * .5 + noise(rng, h, w, 7, "wrap") * .5
    C[s], R[s], H[s] = mix(lin("#7d7a73") * (1 + .10 * n[..., None]), lin("#3f3b35"), np.clip(.25 + .3 * noise(rng, h, w, 26, "wrap"), 0, .8)), .95, n * .45
    s, w, h = at("rust")
    n = noise(rng, h, w, 5, "wrap") + .7 * noise(rng, h, w, 1.5, "wrap")
    C[s], R[s], H[s] = mix(np.ones((h, w, 3)) * lin("#6e3d20"), lin("#2f1b12"), .5 + .3 * n), .93, n * .45
    s, w, h = at("cast")
    n = noise(rng, h, w, 1.2, "wrap")
    C[s], R[s], M[s], H[s] = mix(lin("#7f8284") * (1 + .05 * n[..., None] + .08 * noise(rng, h, w, 30, "wrap")[..., None]), lin("#5c4433"), .5 * np.clip(noise(rng, h, w, 7, "wrap") - 1.0, 0, 1)), .62, .45, n * .08
    return C, np.stack([O, R, M], -1), normals(H, .45)


def save(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for nm, fn in (("steel_skin", skins), ("steel_bits", bits)):
        c, orm, n = fn()
        for k, a in (("c", c), ("orm", orm), ("n", n * .5 + .5)):
            Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(folder / f"{nm}_{k}.png")


if __name__ == "__main__":
    save(sys.argv[1])

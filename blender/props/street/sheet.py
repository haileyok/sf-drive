"""Texture sheet of the street hardware: four weathered post skins, stop sign, all-way plaque, bare aluminium, stickers, swatches.
Writes street_{c,orm,n}.png. python sheet.py <folder>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
sys.path.append(str(Path(__file__).resolve().parents[1]))
import glyphs as G

S = 2048
AREA = {"post0": (0, 0, 256, 2048), "post1": (256, 0, 256, 2048), "post2": (512, 0, 256, 2048), "post3": (768, 0, 256, 2048),
        "stop": (1024, 0, 1024, 1024), "allway": (1024, 1032, 640, 210), "back": (1024, 1250, 512, 512), "stickers": (1544, 1250, 504, 504),
        "grout": (1672, 1032, 210, 210), "rust": (1024, 1770, 256, 256), "cast": (1288, 1770, 256, 256)}
CELL = 60
SW = {"zinc": ("#9b9d9e", .42, .8), "stainless": ("#b9bbbc", .28, 1), "bolt": ("#8d8c88", .45, .9), "nylon": ("#cfcfc8", .5, 0), "dark": ("#0b0b0b", .9, 0), "alu": ("#a4a6a8", .45, .9), "blackcap": ("#141414", .5, 0), "green": ("#1c3b2c", .45, 0)}
SWPOS = {k: (1900 + (i % 2) * CELL, 1032 + (i // 2) * (CELL - 8)) for i, k in enumerate(SW)}
LEN = 3.66  # metres covered by a post skin


def uv(name, u, v):
    x, y, w, h = AREA[name]
    m = 1.0
    return np.stack([(x + m + np.clip(u, 0, 1) * (w - 2 * m)) / S, 1 - (y + h - m - np.clip(v, 0, 1) * (h - 2 * m)) / S], -1)


def swatch(name, n):
    x, y = SWPOS[name]
    return np.tile([(x + CELL / 2) / S, 1 - (y + (CELL - 8) / 2) / S], (n, 1))


def lin(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def noise(rng, h, w, s, mode=("nearest", "wrap")):
    p = int(3 * (s[0] if isinstance(s, tuple) else s)) + 1  # wider than needed: the border of a blurred field is livelier than its middle
    q = 0 if mode == "wrap" or mode[1] == "wrap" else int(3 * (s[1] if isinstance(s, tuple) else s)) + 1
    p = 0 if mode == "wrap" else p
    a = gaussian_filter(rng.standard_normal((h + 2 * p, w + 2 * q)), s, mode=("wrap", "wrap"))
    a = a[p:p + h, q:q + w]
    return a / a.std()


def mix(a, b, k):
    k = np.clip(k, 0, 1)
    return a * (1 - k[..., None]) + np.asarray(b) * k[..., None]


def zinc(rng, h, w, px):
    """spangled zinc, dulled by the weather; px = pixels per metre along both axes"""
    n = int(h * w / (px[0] * px[1]) / .00012)
    p = np.stack([rng.uniform(0, h / px[0], n), rng.uniform(0, w / px[1], n)], 1)
    p3 = np.concatenate([p, p + [0, w / px[1]], p - [0, w / px[1]]])
    yy, xx = np.mgrid[0:h, 0:w]
    q = np.stack([yy.ravel() / px[0], xx.ravel() / px[1]], 1)
    d, i = cKDTree(p3).query(q, 2)
    tone = rng.normal(0, 1, n)[i[:, 0] % n].reshape(h, w)
    line = np.clip(1 - (d[:, 1] - d[:, 0]).reshape(h, w) / .0006, 0, 1)
    return tone, line


def polys(d, g, ox, oy, sc, fill, bg):
    for p in getattr(g, "geoms", [g]):
        if p.is_empty:
            continue
        d.polygon([(ox + a * sc, oy - b * sc) for a, b in p.exterior.coords], fill=fill)
        for q in p.interiors:
            d.polygon([(ox + a * sc, oy - b * sc) for a, b in q.coords], fill=bg)


def scribble(d, rng, x, y, w, h, col, width):
    """a hand-drawn tag: one fast line with loops"""
    n = rng.integers(5, 9)
    t = np.linspace(0, 1, 160)
    k = np.linspace(0, 1, n)
    cx = np.linspace(0, w, n) + rng.normal(0, w * .10, n)
    cy = rng.uniform(-.5, .5, n) * h
    from scipy.interpolate import CubicSpline
    px, py = CubicSpline(k, cx)(t) + np.sin(t * rng.uniform(18, 30)) * w * .06, CubicSpline(k, cy)(t) + np.cos(t * rng.uniform(18, 30)) * h * .18
    d.line([(x + a, y + b) for a, b in zip(px, py)], fill=col, width=width, joint="curve")


def rounded(t, hh, stroke, spacing, r):
    """lettering with rounder bends in the S"""
    G._arc.__defaults__ = (48,)
    g, w = G.text_shapes(t, hh, stroke, spacing)
    ps = []
    for i, p in enumerate(sorted(getattr(g, "geoms", [g]), key=lambda p: p.bounds[0])):
        ps.append(p.buffer(r).buffer(-2 * r).buffer(r) if [c for c in t if c != " "][i] == "S" else p)
    from shapely.geometry import MultiPolygon
    return MultiPolygon([q for p in ps for q in getattr(p, "geoms", [p])]), w


def main(folder):
    rng = np.random.default_rng(21)
    C, R, M, O, H = np.zeros((S, S, 3)) + .3, np.full((S, S), .6), np.zeros((S, S)), np.ones((S, S)), np.zeros((S, S))

    def at(n):
        x, y, w, h = AREA[n]
        return (slice(y, y + h), slice(x, x + w)), w, h
    for k, (c, r, m) in SW.items():
        x, y = SWPOS[k]
        sl = (slice(y, y + CELL - 8), slice(x, x + CELL))
        C[sl], R[sl], M[sl] = lin(c), r, m
    # ---- posts: bottom of the picture = ground
    for k in range(4):
        s, w, h = at(f"post{k}")
        z = ((np.arange(h)[::-1] + .5) / h * LEN)[:, None] * np.ones(w)
        tone, line = zinc(rng, h, w, (h / LEN, w / .188))
        age = (.35, .75, .55, .95)[k]
        cloud = noise(rng, h, w, (60, 30))
        fine = noise(rng, h, w, (3, 1.2))
        base = lin("#a9abab") * (1 + .055 * (1 - age * .6) * tone[..., None] + .05 * cloud[..., None] + .018 * fine[..., None] - .05 * line[..., None] * (1 - age * .7))
        base = mix(base, lin("#8b8a85"), age * (.45 + .2 * cloud))
        run = noise(rng, h, w, (160, 1.6))  # rain streaks
        run = np.clip(run - .7, 0, 2) * (.5 + .5 * np.clip(cloud, -1, 1))
        base = mix(base, lin("#5f5c55"), .24 * run * (.5 + age))
        splash = np.clip(1 - z / (.42 + .10 * noise(rng, h, w, (30, 14))), 0, 1) ** 1.4  # street dirt
        base = mix(base, lin("#57504a"), .62 * splash)
        rn = noise(rng, h, w, (14, 7)) + .6 * noise(rng, h, w, (4, 2))
        rust = np.clip((rn - 2.7 + 2.6 * np.exp(-z / .055) * (.6 + age) + .9 * age * np.exp(-((z - .30) / .16) ** 2)) * 1.1, 0, 1)
        rc = mix(np.ones((h, w, 3)) * lin("#6b3a1f"), lin("#3a2015"), .5 + .4 * noise(rng, h, w, (3, 2)))
        base = mix(base, lin("#8c6a4a"), np.clip(gaussian_filter(rust, (26, 3), mode=("nearest", "wrap")) * .9, 0, .5))  # stain running down
        base = mix(base, rc, rust)
        met, rou = .72 * (1 - .45 * age) * (1 - splash * .8) * (1 - rust), .42 + .22 * age + .05 * cloud * .5 + .35 * splash
        rou = np.clip(rou + rust * .4, .2, .97)
        hgt = -.25 * line + .25 * fine + rust * (1.2 + .8 * noise(rng, h, w, (2, 1.4)))
        # scratches and what stickers leave behind
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        for _ in range(26):
            y0, x0 = int(h - rng.uniform(.3, 2.3) / LEN * h), rng.integers(0, w)
            a = rng.normal(0, .5)
            L = rng.uniform(6, 60)
            d.line([x0, y0, x0 + np.cos(a) * L, y0 + np.sin(a) * L], fill=int(rng.uniform(60, 200)), width=1)
        sc = np.asarray(im, float) / 255
        base = mix(base, lin("#d4d5d4"), sc * .5)
        im = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(im)
        for _ in range((1, 4, 2, 6)[k]):
            y0, x0, a, b = h - rng.uniform(1.0, 2.0) / LEN * h, rng.integers(0, w - 90), rng.uniform(50, 90), rng.uniform(26, 50)
            d.rounded_rectangle([x0, y0, x0 + a, y0 + b], 4, fill=int(rng.uniform(110, 230)))
        rs = np.asarray(im, float) / 255 * np.clip(.65 + .5 * noise(rng, h, w, (3, 5)), 0, 1)
        base = mix(base, lin("#c6c3b8"), rs * .75)
        rou = rou * (1 - rs * .5) + .8 * rs * .5
        C[s], R[s], M[s], H[s] = base, rou, met * (1 - rs), hgt
    # ---- stop sign, 762 mm in 1024 px, drawn four times larger
    k4 = 4
    for nm, wd in (("stop", .762), ("allway", .46)):
        s, w, h = at(nm)
        sc = w * k4 / wd
        red, white = lin("#a8121c"), lin("#eceeea")
        im = Image.new("L", (w * k4, h * k4), 0)
        d = ImageDraw.Draw(im)
        cx, cy = w * k4 / 2, h * k4 / 2
        if nm == "stop":
            a = .381
            b = a * np.tan(np.pi / 8)
            octo = lambda q: [(cx + x * sc, cy - y * sc) for x, y in ((a - q, -b * (a - q) / a), (a - q, b * (a - q) / a), (b * (a - q) / a, a - q), (-b * (a - q) / a, a - q), (-(a - q), b * (a - q) / a), (-(a - q), -b * (a - q) / a), (-b * (a - q) / a, -(a - q)), (b * (a - q) / a, -(a - q)))]
            d.rectangle([0, 0, w * k4, h * k4], fill=255)
            d.polygon(octo(.0190), fill=0)
            g, tw = rounded("STOP", .254, .155, .13, .016)
            f = min(1, .605 / tw)
            from shapely import affinity
            polys(d, affinity.scale(g, f, 1, origin=(0, 0)), cx - tw * f / 2 * sc, cy + .127 * sc, sc, 255, 0)
        else:
            d.rounded_rectangle([.007 * sc, .007 * sc, w * k4 - .007 * sc, h * k4 - .007 * sc], .017 * sc, outline=255, width=int(.007 * sc))
            g, tw = G.text_shapes("ALL WAY", .076, .16, .17)
            from shapely import affinity
            f = min(1, .375 / tw)
            polys(d, affinity.scale(g, f, 1, origin=(0, 0)), cx - tw * f / 2 * sc, cy + .038 * sc, sc, 255, 0)
        L = np.asarray(im.resize((w, h), Image.BOX), float) / 255
        yy, xx = np.mgrid[0:h, 0:w]
        px = w / wd
        # sheeting: small cells that only show close up, joints of the film, sun-bleached towards the top
        p = .0042 * px
        cell = np.minimum(np.abs((xx / p + (np.floor(yy / (p * .87)) % 2) * .5) % 1 - .5), np.abs((yy / (p * .87)) % 1 - .5) * 1.1)
        hexa = np.clip(1 - cell / .07, 0, 1)
        col = red * (1 - L[..., None]) + white * L[..., None]
        fade = np.clip(.30 - .30 * yy / h + .05 * noise(rng, h, w, 90, "nearest"), 0, .35)
        col = mix(col, col * .7 + .3 * lin("#d9705f"), fade * (1 - L) * .9)
        col = col * (1 + .035 * noise(rng, h, w, 60, "nearest")[..., None] - .045 * hexa[..., None])
        film = np.clip(noise(rng, h, w, (70, 1.8), "nearest") - .75, 0, 2) * .5  # runs of dirt
        col = mix(col, lin("#4c4038"), .16 * film)
        low = np.clip((yy / h - .72) / .28, 0, 1) * np.clip(.5 + .5 * noise(rng, h, w, 18, "nearest"), 0, 1)
        col = mix(col, lin("#5a4c42"), .16 * low)
        im = Image.new("L", (w * 2, h * 2), 0)
        d = ImageDraw.Draw(im)
        for _ in range(34 if nm == "stop" else 10):  # scratches
            x0, y0, a_, l_ = rng.uniform(0, w * 2), rng.uniform(0, h * 2), rng.normal(.3, .8), rng.uniform(10, 120)
            d.line([x0, y0, x0 + np.cos(a_) * l_, y0 + np.sin(a_) * l_], fill=int(rng.uniform(40, 170)), width=1)
        sc_ = np.asarray(im.resize((w, h), Image.BOX), float) / 255
        col = mix(col, lin("#e6d9d2"), sc_ * .7 * (1 - L)); col = mix(col, lin("#77706a"), sc_ * .6 * L)
        rou = .30 + .10 * film + .25 * low + .06 * hexa + .2 * sc_
        im = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if nm == "stop":
            scribble(d, rng, 2 * w * .60, 2 * h * .835, 2 * w * .13, 2 * h * .05, (18, 18, 20, 225), 7)
        q = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
        col = mix(col, lin("#17171a"), q[..., 3])
        C[s], R[s], M[s], H[s] = col, rou, 0, -.5 * hexa - 1.0 * sc_ + 1.2 * gaussian_filter(L, 1)
        for bz in ((.305, -.305) if nm == "stop" else (.0535, -.0535)):  # dirt and rust below the bolts
            by, bx = h / 2 - bz * px, w / 2
            d2 = np.exp(-((xx - bx) / (.006 * px)) ** 2) * np.clip((yy - by) / 6, 0, 1) * np.exp(-np.clip(yy - by, 0, None) / (.06 * px))
            C[s] = mix(C[s], lin("#6a4a34"), .5 * d2 * (.7 + .3 * noise(rng, h, w, (30, 1), "nearest")))
    # ---- bare back
    s, w, h = at("back")
    br = noise(rng, h, w, (.6, 40), "wrap")
    cl = noise(rng, h, w, 40, "wrap")
    b_ = lin("#a3a5a6") * (1 + .03 * br[..., None] + .05 * cl[..., None])
    run = np.clip(gaussian_filter(rng.standard_normal((h, w)), (60, 1.5), mode="wrap") / .03 - 1, 0, 2)
    C[s] = mix(b_, lin("#6d6a64"), .22 * run)
    R[s], M[s], H[s] = .42 + .06 * cl * .5 + .15 * np.clip(run, 0, 1), .75, .15 * br
    # ---- stickers, 4 x 4 of 126 px, all made up
    s, w, h = at("stickers")
    q = 4
    im = Image.new("RGB", (w * q, h * q), (235, 235, 230))
    d = ImageDraw.Draw(im)
    c = w * q // 4

    def txt(t, x, y, hh, fill, width=None):
        if not t:
            return
        g, tw = G.text_shapes(t, hh, .19, .16)
        from shapely import affinity
        f = min(1, width / tw) if width else 1
        polys(d, affinity.scale(g, f, 1, origin=(0, 0)), x - tw * f / 2, y + hh / 2, 1, fill, None)
    cards = [("#f2d21b", "SLOW FOG", "#151515"), ("#151515", "SEA CLIFF RADIO", "#f0f0ee"), ("#d8432f", "HELLO", "#f4f4f2"), ("#2b6ea8", "SKATE HILLS", "#f5e9c8"), ("#f1efe8", "LOST CAT", "#222222"), ("#5a3b8c", "NIGHT BUS", "#ffd9ef"), ("#e87722", "GOOD SOUP", "#1b1b1b"), ("#ededed", "RENT IS THEFT", "#b01722"),
             ("#0f5c4a", "TWIN PEAKS AM", "#f2ead0"), ("#111111", "NO", "#ffffff"), ("#f7b6c8", "PALM ST BAND", "#4b1430"), ("#ffffff", "TIRED", "#111111"), ("#c9c7bd", "", "#8a877d"), ("#3a3a3a", "VOID CLUB", "#e6ff3a"), ("#7ec8c1", "OCEAN SIDE", "#12333a"), ("#e9e2c6", "", "#9a937c")]
    for i, (bg, t, fg) in enumerate(cards):
        x, y = i % 4 * c, i // 4 * c
        hx = tuple(int(bg[j:j + 2], 16) for j in (1, 3, 5)); fx = tuple(int(fg[j:j + 2], 16) for j in (1, 3, 5))
        d.rectangle([x, y, x + c, y + c], fill=hx)
        if t == "HELLO":
            d.rectangle([x + 18, y + c * .38, x + c - 18, y + c * .86], fill=(244, 244, 242))
            txt("HELLO MY NAME IS", x + c / 2, y + c * .2, c * .12, fx, c * .85)
            scribble(d, rng, x + c * .16, y + c * .62, c * .66, c * .26, (20, 22, 90), 12)
        elif i % 3 == 0:
            d.ellipse([x + c * .22, y + c * .10, x + c * .78, y + c * .66], outline=fx, width=14)
            for j in range(3):
                yy_ = y + c * (.44 + .06 * j); d.line([x + c * .28, yy_, x + c * .72, yy_], fill=fx, width=8)
            txt(t, x + c / 2, y + c * .82, c * .13, fx, c * .88)
        else:
            wds = t.split(" ")
            for j, wd in enumerate(wds):
                txt(wd, x + c / 2, y + c * (.5 + (j - (len(wds) - 1) / 2) * .27), c * .20, fx, c * .84)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), float) / 255
    wear = np.clip(noise(rng, h, w, 6, "nearest") - 1.35, 0, 1) + np.clip(noise(rng, h, w, 1.2, "nearest") - 2.0, 0, 1)
    a = mix(a * (1 + .05 * noise(rng, h, w, 25, "nearest")[..., None]), lin("#c4c0b4"), np.clip(wear, 0, .9))
    C[s], R[s], M[s], H[s] = mix(a, lin("#8c867a"), np.full((h, w), .12)), .5, 0, gaussian_filter(-wear, 1)
    # ---- grout, rust, cast aluminium
    s, w, h = at("grout")
    n = noise(rng, h, w, 1.1, "nearest") * .5 + noise(rng, h, w, 6, "nearest") * .5
    C[s], R[s], H[s] = lin("#86837c") * (1 + .10 * n[..., None]), .95, n * 1.1
    s, w, h = at("rust")
    n = noise(rng, h, w, 5, "wrap") + .7 * noise(rng, h, w, 1.5, "wrap")
    C[s], R[s], H[s] = mix(np.ones((h, w, 3)) * lin("#6e3d20"), lin("#2f1b12"), .5 + .3 * n), .93, n * .8
    s, w, h = at("cast")
    n = noise(rng, h, w, 1.0, "wrap")
    C[s], R[s], M[s], H[s] = lin("#8f9192") * (1 + .05 * n[..., None] + .06 * noise(rng, h, w, 30, "wrap")[..., None]), .58, .7, n * .35
    gy, gx = np.gradient(H)
    N = np.stack([-gx * .5, gy * .5, np.ones_like(H)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    q8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(q8(C)).save(folder / "street_c.png")
    Image.fromarray(q8(np.stack([O, R, M], -1))).save(folder / "street_orm.png")
    Image.fromarray(q8(N * .5 + .5)).save(folder / "street_n.png")


if __name__ == "__main__":
    main(sys.argv[1])

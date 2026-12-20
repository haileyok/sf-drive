"""Stop signs that have been out there for years, six looks: python stop.py <folder of work files> <public/assets/props>
762 mm octagon, 1.6 mm aluminium, origin = middle of the plate, front = -Y (game +z), the post's axis 45 mm behind it. Faded sheeting, tags, stickers and what is left of
them, scrapes to the metal, runs of rust below the bolts, corners bent by lorries. Every sticker and name is made up."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
P = Path(__file__).resolve().parents[1]
sys.path += [str(P), str(P / "cars"), str(P / "poles"), str(P / "street")]
import glb
import sheet as old
import steel_sheet
from blade import Blade
from outline import rnd
from parts import lathe
from sheet_tools import lin, mix, noise, normals, polys

S, CELL, W = 2048, 682, .762
FONTS = Path.home() / "scratch-ref/sf-drive/raw/items/fonts"
CARDS = Path.home() / "scratch-ref/sf-drive/work/props/street/tex/street_c.png"  # sixteen stickers of 126 px, see sheet.py
FACE = "stop_face"
MATERIALS = {FACE: dict(color="tex/stop_c.webp", normal="tex/stop_n.webp", orm="tex/stop_orm.webp")}

# fade 0..1, dirt, tags (font, words, x, y, height, degrees, colour), stickers (design, x, y, width, degrees), ghosts = glue of stickers that are gone,
# fold (direction in degrees, distance from the middle, bend in degrees): the corner beyond that line leans back; scrape = metal shows along the fold
LOOKS = [
    dict(fade=.06, dirt=.25, stickers=[(1, .235, -.255, .075, 8)], back=0),
    dict(fade=.62, dirt=.75, tags=[("SedgwickAveDisplay", "moth", .03, -.262, .085, 4, "#151517")], ghosts=[(-.25, .19, .09, .06, -7)], fold=(214, .315, 13), scrape=.6, back=1),
    dict(fade=.22, dirt=.45, tags=[("PermanentMarker", "KELP", -.02, .262, .078, -3, "#c3c6ca"), ("SedgwickAveDisplay", "rust boy", .03, -.268, .070, 2, "#ecebe6")],
         stickers=[(3, -.268, .165, .082, -12), (7, .252, .205, .088, 6), (9, .275, -.150, .060, -4), (13, -.262, -.170, .075, 15)], back=2),
    dict(fade=.40, dirt=.55, tags=[("RockSalt", "nope", .20, -.255, .050, 9, "#1c2a7a")], fold=(38, .285, 24), scrape=1., back=0),
    dict(fade=.88, dirt=.95, craze=1., ghosts=[(.24, .22, .10, .07, 5), (.02, -.27, .13, .06, 0)], stickers=[(12, -.24, -.23, .085, -6)], back=1),
    dict(fade=.14, dirt=.35, tags=[("SedgwickAveDisplay", "OWL EYES", 0, .262, .080, 0, "#17171a")], stickers=[(5, .255, -.215, .08, -9)], drops=5, fold=(120, .33, -8), back=2),
]


def hexa(xx, yy, p):
    """cells of the sheeting: only seen from close up"""
    c = np.minimum(np.abs((xx / p + (np.floor(yy / (p * .87)) % 2) * .5) % 1 - .5), np.abs((yy / (p * .87)) % 1 - .5) * 1.1)
    return np.clip(1 - c / .09, 0, 1)


def paste(C, layer, col, k=1.):
    return mix(C, lin(col) if isinstance(col, str) else col, layer * k)


def scratches(rng, h, n, lo, hi, z=2):
    im = Image.new("L", (h * z, h * z), 0)
    d = ImageDraw.Draw(im)
    for _ in range(n):
        x, y, a, l = rng.uniform(0, h * z), rng.uniform(0, h * z), rng.normal(.3, .9), rng.uniform(lo, hi) * z
        d.line([x, y, x + np.cos(a) * l, y + np.sin(a) * l], fill=int(rng.uniform(40, 190)), width=1)
    return np.asarray(im.resize((h, h), Image.BOX), float) / 255


def marker(rng, h, font, words, x, y, ht, deg, drip=False):
    """a tag: letters of a hand-lettered font, thicker where the pen rests, thin where it dries out"""
    z, px = 3, h / W
    f = ImageFont.truetype(str(next(FONTS.glob(f"{font}*.ttf"))), int(ht * px * z * 1.25))
    im = Image.new("L", (h * z, h * z), 0)
    d = ImageDraw.Draw(im)
    b = d.textbbox((0, 0), words, font=f)
    d.text((h * z / 2 + x * px * z - (b[0] + b[2]) / 2, h * z / 2 - y * px * z - (b[1] + b[3]) / 2), words, 255, font=f, stroke_width=int(z * .8), stroke_fill=255)
    if drip:
        a = np.asarray(im)
        for u in rng.choice(np.where(a.any(0))[0], 5):
            r = np.where(a[:, u] > 0)[0]
            d.line([u, r[-1] - 4, u, r[-1] + rng.uniform(10, 60) * z * .5], fill=235, width=z * 2)
    im = im.rotate(deg, center=(h * z / 2 + x * px * z, h * z / 2 - y * px * z), resample=Image.BICUBIC).resize((h, h), Image.LANCZOS)
    a = np.asarray(im, float) / 255
    return a * np.clip(1.02 - .22 * np.clip(noise(rng, h, h, (2, 9), "nearest") - .4, 0, 2), 0, 1)


def front(rng, k, h=CELL):
    px = h / W
    yy, xx = np.mgrid[0:h, 0:h].astype(float)
    X, Z = (xx + .5) / px - W / 2, W / 2 - (yy + .5) / px
    z = 4
    im = Image.new("L", (h * z, h * z), 0)
    d = ImageDraw.Draw(im)
    a, c, s = W / 2, h * z / 2, h * z / W
    q = a - .0190
    b = q * np.tan(np.pi / 8)
    d.rectangle([0, 0, h * z, h * z], fill=255)
    d.polygon([(c + x * s, c - y * s) for x, y in ((q, -b), (q, b), (b, q), (-b, q), (-q, b), (-q, -b), (-b, -q), (b, -q))], fill=0)
    from shapely import affinity
    g, tw = old.rounded("STOP", .254, .155, .13)
    f = min(1, .605 / tw)
    polys(d, affinity.scale(g, f, 1, origin=(0, 0)), c - tw * f / 2 * s, c + .127 * s, s, 255, 0)
    L = np.asarray(im.resize((h, h), Image.BOX), float) / 255
    n = lambda s_: noise(rng, h, h, s_, "nearest")
    fade, dirt = k["fade"], k["dirt"]
    cell = hexa(xx, yy, .0042 * px)
    # red ink bleaches to a pale brick, unevenly: more towards the top, less where a sticker or the rain kept it
    fl = np.clip(fade * (1.05 - .45 * yy / h) + fade * .16 * n(60) + .05 * n(9) * fade + .10 * fade * np.clip(n((90, 5)), -1, 2), 0, 1)
    red = mix(np.ones((h, h, 3)) * lin("#a3101b"), lin("#c4594a"), np.clip(fl * 1.5, 0, 1))
    red = mix(red, lin("#d59a86"), np.clip(fl * 1.7 - .85, 0, 1))
    white = mix(np.ones((h, h, 3)) * lin("#eceeea"), lin("#dcd8c9"), np.full((h, h), min(1, .2 + dirt * .8)))
    C = red * (1 - L[..., None]) + white * L[..., None]
    C = C * (1 + .030 * n(50)[..., None] - .009 * cell[..., None])
    R, M, H = .27 + .16 * fl + .02 * cell, np.zeros((h, h)), -.03 * cell + .5 * gaussian_filter(L, .8)
    if k.get("craze"):  # old sheeting cracks into small fields, the ink flakes along the cracks
        t = np.abs(n(7) + .5 * n(3))
        cr = np.clip(1 - t / .07, 0, 1) * np.clip(.55 + .6 * n(45), 0, 1) * k["craze"]
        C, R, H = paste(C, cr * (1 - L * .6), "#e3cfc2", .75), R + .3 * cr, H - 1.1 * cr
    for x, y, w_, h_, deg in k.get("ghosts", []):  # glue, with dust in it
        r = np.radians(deg)
        u, v = (X - x) * np.cos(r) + (Z - y) * np.sin(r), -(X - x) * np.sin(r) + (Z - y) * np.cos(r)
        g = np.clip((np.minimum(w_ / 2 - np.abs(u), h_ / 2 - np.abs(v)) * px + .5), 0, 1) * np.clip(.62 + .5 * n((3, 6)), 0, 1)
        C, R = paste(C, g, "#cfcabb", .72), R * (1 - g) + .85 * g
    film = np.clip(n((80, 2.0)) - .6, 0, 2) * .5
    C = paste(C, film, "#463b33", .22 * dirt)
    low = np.clip((yy / h - .70) / .30, 0, 1) * np.clip(.5 + .5 * n(16), 0, 1)
    C = paste(C, low, "#5a4c42", .28 * dirt)
    speck = np.clip(n(1.2) - 2.6, 0, 1)
    C = paste(C, speck, "#3d332c", .7 * dirt)
    R = R + .16 * film * dirt + .3 * low * dirt
    sc = np.clip(scratches(rng, h, int(20 + 60 * dirt), 5, 60), 0, 1)
    C = paste(C, sc * (1 - L), "#e6d9d2", .75); C = paste(C, sc * L, "#77706a", .6)
    R, H = R + .2 * sc, H - .9 * sc
    for font, words, x, y, ht, deg, col in k.get("tags", []):
        t = marker(rng, h, font, words, x, y, ht, deg, drip=col != "#151517")
        metal = col.startswith("#c3")
        C, R = paste(C, t, col, .94), R * (1 - t) + (.38 if metal else .5) * t
        M = M * (1 - t) + (.45 if metal else 0) * t
    if k.get("stickers"):
        s_ = np.asarray(Image.open(CARDS).convert("RGB"))
        x0, y0, w, _ = old.AREA["stickers"]
        c_ = w // 4
        for i, x, y, wd, deg in k["stickers"]:
            im = Image.fromarray(s_[y0 + i // 4 * c_ + 1:y0 + (i // 4 + 1) * c_ - 1, x0 + i % 4 * c_ + 1:x0 + (i % 4 + 1) * c_ - 1])
            m = int(wd * px)
            im = im.resize((m, m), Image.LANCZOS).convert("RGBA").rotate(deg, expand=True, resample=Image.BICUBIC)
            full = Image.new("RGBA", (h, h), (0, 0, 0, 0))
            full.paste(im, (int((x + W / 2) * px - im.width / 2), int((W / 2 - y) * px - im.height / 2)))
            a_ = np.asarray(full, float) / 255
            al = a_[..., 3] * (1 - np.clip(n(5) - 1.7, 0, 1) * dirt)
            C, R, M, H = mix(C, a_[..., :3] / np.maximum(a_[..., 3:], 1e-3) * (1 - .1 * dirt), al), R * (1 - al) + .45 * al, M * (1 - al), H * (1 - al) + 1.3 * al
    if "fold" in k:  # metal and the grey under the ink along the bend
        o, off, _ = k["fold"]
        o = np.radians(o)
        dd = (X * np.cos(o) + Z * np.sin(o) - off) * px
        e = np.clip(1 - np.abs(dd + 3 * n(12)) / 3.2, 0, 1) * np.clip(.5 + .7 * n(9), 0, 1) * k.get("scrape", 0)
        r_ = np.clip(1 - np.abs(dd - 16 - 6 * n(20)) / 12, 0, 1) * np.clip(n((2, 14)) - .5, 0, 1) * k.get("scrape", 0)
        e = np.clip(e + r_, 0, 1)
        C, R, M, H = paste(C, e, "#a9abac", .95), R * (1 - e) + .38 * e, np.maximum(M, .85 * e), H - .8 * e
    for bz in (.305, -.305):  # round the bolts and below them
        r2 = np.hypot(X, Z - bz) * px
        C = paste(C, np.clip(1 - np.abs(r2 - .017 * px) / 2.5, 0, 1), "#4b2c1a", .55)
        run = np.exp(-((X + .0015 * n(20)) / .0055) ** 2) * np.clip((bz - Z) / .012, 0, 1) * np.exp(-np.clip(bz - Z, 0, None) / (.05 + .09 * dirt))
        C = paste(C, run * np.clip(.75 + .4 * n((30, 1)), 0, 1), "#6b4228", .35 + .55 * dirt)
        R = R + .3 * run
    for _ in range(k.get("drops", 0)):  # gulls
        x, y, r = rng.uniform(-.28, .28), rng.uniform(-.05, .34), rng.uniform(.004, .011)
        a_ = np.radians(np.degrees(np.arctan2(Z - y, X - x)))
        g = np.clip((r * (1 + .3 * np.sin(5 * a_ + x * 90)) - np.hypot(X - x, Z - y)) * px, 0, 1)
        l = rng.uniform(.03, .14)
        g = np.maximum(g, np.exp(-((X - x + .002 * np.sin(Z * 60)) / (.0022)) ** 2) * ((Z < y) & (Z > y - l)))
        C, R, H = paste(C, g, "#e4e2d8", .9), R * (1 - g) + .8 * g, H + .8 * g
    return C, np.clip(R, .1, .97), M, H


def back(rng, i, h=CELL):
    """bare metal: rolling marks, rain, the crayon number of the shop, stickers"""
    n = lambda s, m="nearest": noise(rng, h, h, s, m)
    C = lin("#a3a5a6") * (1 + .012 * n((.7, 40))[..., None] + .05 * n(40)[..., None])
    C = paste(C, np.clip(n((70, 1.6)) - .7, 0, 2), "#6a665f", .16)
    ox = np.clip(n(14) - 1.0, 0, 1)
    C = paste(C, ox, "#c9cac8", .3)
    R, M = .42 + .05 * n(30) + .2 * ox, np.full((h, h), .75) * (1 - .4 * ox)
    H = .03 * n((.7, 40))
    t = marker(rng, h, "RockSalt", ("30x30  '09", "R1  SHOP 4", "11/16")[i], .0, .20, .035, rng.uniform(-6, 6))
    C = paste(C, t, "#2b2f3a", .7); M = M * (1 - t * .8)
    if i:
        t = marker(rng, h, ("SedgwickAveDisplay", "PermanentMarker")[i - 1], ("moth", "KELP & CO")[i - 1], .02, -.20, .10, (-5, 4)[i - 1])
        C, M = paste(C, t, ("#141416", "#e9e7df")[i - 1], .93), M * (1 - t)
        s_ = np.asarray(Image.open(CARDS).convert("RGB"))
        x0, y0, w, _ = old.AREA["stickers"]
        c_, px = w // 4, h / W
        for j in range(3):
            q, m = int(rng.integers(16)), int(rng.uniform(.06, .10) * px)
            x, y = int(rng.uniform(.18, .75) * h), int(rng.uniform(.18, .72) * h)
            im = np.asarray(Image.fromarray(s_[y0 + q // 4 * c_ + 1:y0 + (q // 4 + 1) * c_ - 1, x0 + q % 4 * c_ + 1:x0 + (q % 4 + 1) * c_ - 1]).resize((m, int(m * .8)), Image.LANCZOS), float) / 255
            C[y:y + im.shape[0], x:x + m], M[y:y + im.shape[0], x:x + m], R[y:y + im.shape[0], x:x + m] = im * .92, 0, .5
    return C, np.clip(R, .1, .95), M, H


def paint(out):
    C, R, M, H = np.zeros((S, S, 3)) + .5, np.full((S, S), .5), np.zeros((S, S)), np.zeros((S, S))
    for i in range(9):
        rng = np.random.default_rng(90 + i)
        r, c = divmod(i, 3)
        s = slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL)
        C[s], R[s], M[s], H[s] = front(rng, LOOKS[i]) if i < 6 else back(rng, i - 6)
    N = normals(H, .5)
    out.mkdir(parents=True, exist_ok=True)
    q8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
    q8(C).save(out / "stop_c.webp", quality=92, method=6)
    q8(np.stack([np.ones_like(R), R, M], -1)).save(out / "stop_orm.webp", quality=90, method=6)
    q8(N * .5 + .5).save(out / "stop_n.webp", quality=94, method=6)
    for n in ("c", "orm", "n"):
        print(n, (out / f"stop_{n}.webp").stat().st_size)


def at(i, q):
    """points of the plate (x, z) -> the sheet; the bent parts keep their place"""
    r, c = divmod(i, 3)
    u, v = np.clip(q[:, 0] / W + .5, .001, .999), np.clip(q[:, 1] / W + .5, .001, .999)
    return np.stack([(c + u) * CELL / S, 1 - (r + 1 - v) * CELL / S], 1)


class Stop(Blade):
    """borrows boxes and screws from the street blades"""
    def __init__(self, i, lod):
        self.out, self.k, self.lod, self.i = [], LOOKS[i], lod, i
        self.rng = np.random.default_rng(300 + i)
        self.wave = self.rng.uniform(0, 6, 2)
        self.plate()
        if lod < 2:
            self.clamps()

    def out_of_true(self, q):
        """how far each point leans back"""
        x, z = q.T
        y = .0022 * np.sin(x * 5 + self.wave[0]) * np.cos(z * 4 + self.wave[1]) - .0022 * np.sin(self.wave[0]) * np.cos(self.wave[1])
        if "fold" in self.k:
            o, off, deg = self.k["fold"]
            o = np.radians(o)
            d = x * np.cos(o) + z * np.sin(o) - off
            s = .006
            y = y + np.tan(np.radians(deg)) * s * np.logaddexp(0, d / s)
        return y

    def plate(self):
        from scipy.spatial import Delaunay
        from shapely.geometry import Point, Polygon
        a, t = W / 2, .0016
        b, r, k = a * np.tan(np.pi / 8), .028, (6, 3, 2)[self.lod]
        o = rnd([(x, y, r) for x, y in ((a, -b), (a, b), (b, a), (-b, a), (-a, b), (-a, -b), (-b, -a), (b, -a))], k)
        pts = [o]
        if self.lod < 2:
            m = (11, 5)[self.lod]
            g = np.stack(np.meshgrid(np.linspace(-.33, .33, m), np.linspace(-.33, .33, m)), -1).reshape(-1, 2)
            if "fold" in self.k:  # rows along the bend
                w, off, _ = self.k["fold"]
                w = np.radians(w)
                e, f = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)])
                g = g[np.abs(g @ e - off) > .025]
                g = np.concatenate([g] + [e * (off + d) + f * np.linspace(-.3, .3, 13)[:, None] for d in ((-.018, -.010, -.004, 0, .004, .010, .018) if self.lod == 0 else (-.01, .01))])
            P_ = Polygon(o).buffer(-.012)
            pts.append(np.array([q for q in g if P_.contains(Point(q))]))
        q = np.concatenate(pts)
        F = Delaunay(q).simplices
        e = q[F]
        a_, b_ = e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]
        ar = a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]
        F = np.where((ar < 0)[:, None], F[:, ::-1], F)[np.abs(ar) > 1e-9]
        y, h = self.out_of_true(q), 1e-4
        n = np.stack([(self.out_of_true(q + [h, 0]) - y) / h, -np.ones(len(q)), (self.out_of_true(q + [0, h]) - y) / h], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        fr = np.stack([q[:, 0], y - t / 2, q[:, 1]], 1)
        self.add("face", FACE, fr, F, n, at(self.i, q))
        self.add("back", FACE, fr + [0, t, 0], F[:, ::-1], -n, at(6 + self.k["back"], q * [-1, 1]))
        if self.lod == 0:
            m = len(o)
            i = np.arange(m)
            j = (i + 1) % m
            V = np.concatenate([fr[:m], fr[:m] + [0, t, 0]])
            self.solid("edge", V, np.concatenate([np.stack([i, j, j + m], 1), np.stack([i, j + m, i + m], 1)]), "zinc")

    def clamps(self):
        r = .0304
        old_ = self.k["dirt"] > .5
        for z in (.305, -.305):
            y = float(self.out_of_true(np.array([[0, z]]))[0])
            c = .045 + y
            col = (.62, .55, .50) if old_ else (.9, .9, .9)
            v, f = lathe([(r, .015), (r + .0018, .0145), (r + .0018, -.0145), (r, -.015)], (24, 10)[self.lod])
            self.solid("band", np.stack([v[:, 1], v[:, 2], v[:, 0]], 1) + [0, .045, z], f, "zinc", 30, col)
            self.box("saddle", (0, (y + .001 + .045 - r) / 2, z), (.022, (.045 - r - y - .001) / 2, .013), "zinc", .0008, col)
            if self.lod:
                continue
            for s in (-1, 1):
                self.box("ear", (s * .0045, .045 + r + .009, z), (.0012, .010, .0135), "zinc", .0004, col)
            self.screw((.0057, .045 + r + .012, z), (1., 0, 0), .0065)
            self.screw((0, y - .0008, z), (0, -1., 0), .0085, "rusty" if old_ else "zinc")


if __name__ == "__main__":
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    if "--mesh" not in sys.argv:
        paint(out / "tex")
    nodes, ents = [], {}
    for i in range(len(LOOKS)):
        name, lods = f"sign.v0.v{i}", []
        for lod in (0, 1, 2):
            m = Stop(i, lod)
            m.save(work / f"{name}.l{lod}.npz")
            d = np.load(work / f"{name}.l{lod}.npz")
            lods.append((f"{name}.l{lod}", {s: tuple(d[f"{s}|{x}"] for x in "vfnqc") for s in dict.fromkeys(q.split("|")[0] for q in d.files)}))
        nodes += lods
        ents[name] = glb.entry("sign_stop.glb", lods)
        print(name, [x["tris"] for x in ents[name]["lods"]])
    size, gz = glb.write(out / "sign_stop.glb", nodes)
    glb.publish(out, "stops", ents, {"sign.v0": len(LOOKS)}, MATERIALS, drop=())
    print(f"{size / 1e3:.0f} kB, gzipped {gz / 1e3:.0f} kB")

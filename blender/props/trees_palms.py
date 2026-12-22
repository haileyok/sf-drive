"""Palms for trees_looks.py (species with palm="feather" or "fan"): the leaf atlas (sheet), and one tree of a look (tree) with a trunk, a head of bent
fronds or folded fans, cut leaf bases, dead leaves that hang down, fruit stalks. Vertex data as in trees_grow.py."""
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np

import kit
import trees_kit as K
import trees_leaves as L
import trees_scan as S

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
    h = (hgt - hgt.min()) / np.ptp(hgt)
    orm = np.dstack([np.clip(.35 + .8 * h, 0, 1), np.clip(.95 - .12 * h, 0, 1), 0 * h])
    out = {"c": d / f"{name}_albedo.png", "n": d / f"{name}_normal.png", "orm": d / f"{name}_orm.png"}
    for k, a in (("c", np.clip(L.lin2srgb(alb), 0, 1)), ("n", n * .5 + .5), ("orm", orm)):
        PI.fromarray((a * 255 + .5).astype(np.uint8)).save(out[k])
    return {k: str(v) for k, v in out.items()}


def diamond_bark(name, sp, d):
    """Canary palm: rows of flat, wide diamonds, each the scar of a leaf"""
    W, H = sp.get("size", (512, 512))
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:H, 0:W]
    nx, ny = sp["scars"]                                           # scars round the tile, rows up the tile (even)
    u, v = (x + .5) / W * nx, (1 - (y + .5) / H) * ny
    n1 = _wrapped_noise((H, W), rng, 5)
    n2 = _wrapped_noise((H, W), rng, 9, 5, (.35, 2.6))             # fibres run across
    u = u + .07 * n1
    v = v + .11 * _wrapped_noise((H, W), rng, 4) + .05 * n2
    a, b = u + v / 2, u - v / 2                                    # a diamond is one cell of this lattice: 1 wide, 2 rows high
    ia, ib = np.floor(a), np.floor(b)
    fa, fb = a - ia, b - ib
    e = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb))
    ly = (fa - fb)                                                 # -1 bottom corner .. 1 top corner
    cell = np.random.default_rng(8).random((64, 64))[(ia.astype(int) % (nx)) + 8, (ib.astype(int) % (nx)) + 8]
    n3 = _wrapped_noise((H, W), rng, 26, 4, (.5, 2.4))              # frayed: the rim is torn, not cut
    face = K.smooth(e + .035 * n3, .0, .20)
    hgt = .011 * face * (1.0 + .5 * ly) * (.7 + .6 * cell) + .0021 * n2 * (.4 + .6 * face) + .0016 * n1 + .0011 * n3
    scar = K.smooth(e, .16, .30) * K.smooth(-ly, -.35, .35)
    hgt -= .003 * scar
    base, dark, pale = (L.srgb2lin(L.hexc(c)) for c in sp["colors"])
    k = np.clip(.12 + face * (.42 + .34 * cell) + .15 * n2 * (.5 + .5 * face) + .10 * n1 + .10 * ly * face + .10 * n3, 0, 1.3)[..., None]
    alb = dark * (1 - np.clip(k, 0, 1)) + base * np.clip(k, 0, 1)
    p = np.clip((K.smooth(ly, .1, .8) * face * .30 + scar * .10) * (1 + .5 * n1 + .4 * n2), 0, 1)[..., None]
    alb = alb * (1 - p) + pale * p
    return _save(name, alb, hgt, d, sp["wide"], sp["high"], 1.0)


# ------------------------------------------------------------------ leaf atlas

def feather_leaf(tw, w, h, sp, rng, c):
    """a frond seen from above, its foot at the origin. Leaflets stand in twos and threes and not every one is there"""
    n = sp["pairs"]
    y = np.linspace(0, h * .985, 20)
    wob = np.cumsum(rng.normal(0, .004, 20))
    r0 = sp.get("rr", .03)
    tw.stem(np.stack([wob, y, 0 * y], 1), np.interp(y / h, [0, .08, .3, 1], [r0, r0 * .7, r0 * .5, .003]), 3.0, 6)
    t0 = sp.get("bare", .1)
    lost = [(rng.uniform(.15, .95), rng.uniform(.004, .02), rng.choice([-1, 1])) for _ in range(c.get("gaps", 6))]
    dead = c.get("tag") == "dead"
    for i in range(n):
        t = t0 + (1 - t0) * (i / (n - 1)) ** .95
        for sd in (-1, 1):
            tt = min(1, t + rng.uniform(-.45, .45) / n)
            if any(abs(tt - a) < b and s == sd for a, b, s in lost):
                continue
            ln = sp["len"] * np.interp((tt - t0) / (1 - t0), [0, .06, .2, .45, .75, .93, 1], sp.get("lprof", [.18, .45, .82, 1, .78, .50, .40])) * rng.uniform(.84, 1.08)
            if rng.random() < .05:
                ln *= rng.uniform(.45, .8)                          # snapped
            a = math.radians(np.interp(tt, [0, .5, 1], sp.get("fan", (62, 46, 14))) + rng.normal(0, sp.get("ajit", 5) * (2.2 if dead else 1)) - (16 if dead else 0))
            p = np.array([np.interp(tt * h, y, wob), tt * h * .985, .01 + rng.uniform(-.01, .01)])
            d = np.array([sd * math.sin(a), math.cos(a), rng.normal(0, .12)])
            nn = np.array([rng.normal(0, .35) - sd * .25, 0, 1.0])
            tw.leaf(p, d, nn, ln, None)
    for i in range(sp.get("thorns", 0)):                             # the lowest leaflets of a date palm are spines
        t = rng.uniform(.03, t0 + .05)
        sd = rng.choice([-1, 1])
        a = math.radians(rng.uniform(40, 75))
        p = np.array([0, t * h, .01])
        d = np.array([sd * math.sin(a), math.cos(a), .2])
        tw.stem([p, p + d * rng.uniform(.07, .17)], [.004, .0008], 3.0, 4)


def fan_leaf(tw, w, h, sp, rng, c):
    """the blade of a fan palm, laid flat, hastula at the origin: pleated segments, grown together in the inner half, their tips split and limp"""
    dead = c.get("tag") == "dead"
    R, n = sp["len"], sp.get("segs", 52)
    half = math.radians(sp.get("open", 158)) * (.34 if dead else 1)
    da = 2 * half / n
    split = sp.get("split", .52)
    for i in range(n):
        a = -half + da * (i + .5) + rng.normal(0, da * .06)
        k = abs(a) / half
        ln = R * (1 - .30 * k ** 2) * rng.uniform(.90, 1.04) * (rng.uniform(.65, .9) if rng.random() < .07 else 1)
        m = 9
        t = np.linspace(.025, 1, m)
        s = split * rng.uniform(.88, 1.1)
        wd = np.where(t < s, t * R * np.tan(da / 2) * 1.04, s * R * np.tan(da / 2) * np.clip((1 - t) / (1 - s), 0, 1) ** .72)
        wd = np.maximum(wd, .0012)
        limp = np.clip((t - s) / (1 - s), 0, 1)
        side = rng.normal(0, .10 if not dead else .3) * limp ** 2 * R + math.sin(a) * .06 * R * limp ** 2 * 0
        dr = np.array([math.sin(a), math.cos(a)])
        cr = np.array([math.cos(a), -math.sin(a)])
        P = dr[None] * (t * ln)[:, None] + cr[None] * np.broadcast_to(side, (m,))[:, None]
        P[:, 1] -= limp ** 2 * R * rng.uniform(.0, .07)
        z = wd * .55 * (1 if i % 2 else 1)
        V, U = [], []
        for j in range(m):
            for q, zz in ((-1, 0.0), (0, z[j]), (1, 0.0)):
                V.append([P[j, 0] + cr[0] * wd[j] * q, P[j, 1] + cr[1] * wd[j] * q, zz + .002 * (i % 3) + limp[j] * .01 * (i % 2)])
                U.append([.5 + .5 * q, t[j]])
        F = []
        for j in range(m - 1):
            for q in (0, 1):
                b = j * 3 + q
                F.append((b, b + 1, b + 4, b + 3))
        tw.add(np.array(V), F, np.array(U), (rng.normal(), rng.uniform(), 0), 1)
        if rng.random() < sp.get("threads", .5):                       # fibres between the tips
            q = dr * ln * rng.uniform(s, .8)
            e = q + rng.normal(0, .07, 2) + dr * .08
            tw.stem([(q[0], q[1], .02), ((q[0] + e[0]) / 2 + rng.normal(0, .02), (q[1] + e[1]) / 2, .02), (e[0], e[1], .02)], [.0012, .0012, .0009], 3.0, 3)
    tw.stem([(0, -.05 * R, .004), (0, .10 * R, .012), (0, .34 * R, .008)], [.016, .012, .003], 3.0, 5)


def pad(tw, w, h, sp, rng, c):
    """a field of cut leaf bases: fibres and orange-brown wood (sampled by the stubs of the crown shaft)"""
    for i in range(150):
        x = rng.uniform(-.36, .36)
        y0 = rng.uniform(-.02, .75)
        tw.stem([(x, max(y0, 0), rng.uniform(-.02, .0)), (x + rng.normal(0, .01), min(y0 + .4, .95), rng.uniform(-.02, .02))], [.03, .026], 3.6 + rng.uniform(0, .9), 5)


def fruit(tw, w, h, sp, rng, c):
    """a flat stem that splits into many strings of small fruit"""
    P, T = tw.shoot((0, 0, 0), (0, 1, 0), 1.0, .2, 8, .016, .008, col=5.0, wig=.03)
    for i in range(54):
        p, d = L.at(P, T, rng.uniform(.4, 1))
        a = rng.uniform(-.6, .6)
        Q, U = tw.shoot(p, np.array([math.sin(a), math.cos(a), rng.uniform(-.3, .3)]), rng.uniform(.4, .95), .35, 7, .0045, .003, col=5.0, wig=.12, grav=.3)
        for k in range(20):
            q, e = L.at(Q, U, rng.uniform(.3, 1))
            o = rng.normal(0, .012, 3)
            tw.stem([q + o - e * .008, q + o, q + o + e * .008], [.004, .008, .003], 5.6, 5)


def rachis(tw, w, h, sp, rng, c):
    """the skin of a leaf stalk, seen from below"""
    for i in range(26):
        x = -w / 2 + w * (i + .5) / 26
        tw.stem([(x, 0, 0), (x + rng.normal(0, .002), h / 2, rng.uniform(-.003, .003)), (x, h, 0)], [w / 40] * 3, 3.0, 5)


PARTS = {"feather": feather_leaf, "fan": fan_leaf, "pad": pad, "fruit": fruit, "rachis": rachis}


def sheet(name, sp):
    """like trees_scan.sheet, but the leaves are drawn"""
    key = hashlib.sha1((json.dumps(sp, sort_keys=True) + Path(__file__).read_text()).encode()).hexdigest()[:16]
    meta = L.DIR / f"{name}_sheet.json"
    if meta.exists():
        d = json.loads(meta.read_text())
        if d.get("key") == key or kit.flag("keep-leaves"):
            return d
    A, ss = 2048, 2
    rgb, al, nr, om = np.zeros((A, A, 3)), np.zeros((A, A)), np.zeros((A, A, 3)) + [.5, .5, 1], np.zeros((A, A, 3)) + [1, .6, 0]
    mats = {}
    for tag in {c.get("tag", "") for c in sp["cells"]}:
        lf = {**sp["leaf"], **sp.get(tag, {})}
        q = {**sp, "leaf": lf, **({"spread": (.006, .25, .25), "rachis": "#8b7350"} if tag == "dead" else {})}
        mats[tag] = (q, L.leaf_mats(f"{name}_{tag}", q, np.random.default_rng(4), sp.get("shade", .55), sp.get("shade_dist", .08)))
    cells = []
    for i, c in enumerate(sp["cells"]):
        x0, y0, cw, ch = c["box"]
        sl = np.s_[y0:y0 + ch, x0:x0 + cw]
        if c["type"] == "wood":                                     # trees_far.bark_strip paints it
            al[sl], om[sl], rgb[sl] = 1, [1, .85, 0], L.srgb2lin(L.hexc("#6b5a45"))
            cells.append({"type": "wood", "tag": "", "uv": [x0 / A, 1 - (y0 + ch) / A, (x0 + cw) / A, 1 - y0 / A], "x0": 0, "x1": 0, "y0": 0, "y1": 0, "area": 0.0})
            continue
        rng = np.random.default_rng(sp.get("seed", 1) * 1000 + i)
        q, mt = mats[c.get("tag", "")]
        tw = L.Twig(q, rng)
        PARTS[c["type"]](tw, *((.09, .75) if c["type"] == "rachis" else (q["w"], q["h"])), q, rng, c)
        ob = L.twig_object(tw, mt)
        s, cam = L.raw_scene((cw * ss, ch * ss), 16)
        V = np.concatenate(tw.V)
        xm, xM, ym, yM = V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()
        full = c["type"] in ("pad", "rachis")
        cx = (xm + xM) / 2
        ppm = max(cw / (xM - xm), ch / (yM - ym)) * 1.06 if full else min((cw - 8) / (xM - xm), (ch - 8) / (yM - ym))
        base = (ym + yM) / 2 - ch / ppm / 2 if full else ym - 4 / ppm
        cam.location = (cx, base + ch / ppm / 2, 5)
        cam.rotation_euler = (0, 0, 0)
        cam.data.ortho_scale = max(cw, ch) / ppm
        L.set_pass(mt, "em")
        a = L.down(L.render_float(L.DIR / f"_{name}_c.exr"), ss)
        L.set_pass(mt, "en")
        n = L.down(L.render_float(L.DIR / f"_{name}_n.exr"), ss)[..., :3] * 2 - 1
        n[..., 2] = np.abs(n[..., 2]) + .15
        n = unit(n) * .5 + .5
        bpy.data.objects.remove(ob)
        if full:
            a[..., :3] = L.dilate(a[..., :3], a[..., 3], .3, 60)
            a[..., 3] = 1
        else:
            a[:2, :, 3] = a[:, :2, 3] = a[:, -2:, 3] = 0
        rgb[sl], nr[sl], al[sl] = L.dilate(a[..., :3], a[..., 3]), L.dilate(n, a[..., 3]), a[..., 3]
        om[sl] = [1, .85 if c.get("tag") == "dead" or c["type"] in ("pad", "fruit") else sp.get("rough", .5), 0]
        ys, xs = np.nonzero(a[..., 3] > .3)
        px0, px1, py0, py1 = max(xs.min() - 3, 0), min(xs.max() + 3, cw - 1), max(ys.min() - 3, 0), ch - 1
        cells.append({"type": c["type"], "tag": c.get("tag", ""), "uv": [(x0 + px0) / A, 1 - (y0 + py1 + 1) / A, (x0 + px1 + 1) / A, 1 - (y0 + py0) / A],
                      "x0": (px0 - cw / 2) / ppm + cx, "x1": (px1 + 1 - cw / 2) / ppm + cx, "y0": base, "y1": base + (ch - py0) / ppm, "area": float(a[..., 3].sum() / ppm ** 2)})
    al = L.balance_alpha(al, .42, 6, log=name)
    L.save(name, rgb, al, nr)
    import PIL.Image as PI
    PI.fromarray((np.clip(om, 0, 1) * 255 + .5).astype(np.uint8)).save(L.DIR / f"{name}_orm.png")
    d = {"key": key, "cutoff": .42, "cells": cells, "files": {"c": str(L.DIR / f"{name}_albedo.png"), "n": str(L.DIR / f"{name}_normal.png"), "orm": str(L.DIR / f"{name}_orm.png")}}
    meta.write_text(json.dumps(d))
    kit.log(f"leaf sheet {name}: leaf m2 per cell", [round(c["area"], 2) for c in cells])
    return d


def bark(name, sp):
    return diamond_bark(name, sp, L.DIR) if sp.get("make") == "diamonds" else S.bark(name, sp)


# ------------------------------------------------------------------ parts

def cell_uv(cell, x, y):
    u0, v0, u1, v1 = cell["uv"]
    return np.stack([u0 + (u1 - u0) * (x - cell["x0"]) / (cell["x1"] - cell["x0"]), v0 + (v1 - v0) * (y - cell["y0"]) / (cell["y1"] - cell["y0"])], -1)


class Trunk:
    """a round trunk along a slight curve; prof: [(z, r)]"""

    def __init__(self, prof, lean, bow, top):
        self.pz, self.pr = np.array(prof, float).T
        self.lean, self.bow, self.top = np.asarray(lean, float), np.asarray(bow, float), top

    def at(self, z):
        k = np.clip(np.asarray(z, float) / self.top, 0, 1)
        c = self.lean * k[..., None] ** 1.5 + self.bow * np.sin(k * math.pi)[..., None]
        return np.concatenate([c, np.asarray(z, float)[..., None]], -1)

    def r(self, z):
        return np.interp(z, self.pz, self.pr)

    def mesh(self, zz, sides, ao, phase, uv, bump=0.0, rng=None, grow=0.0, foot=True):
        """uv(angle, z, r) -> u, v; the seam is doubled"""
        zz = np.asarray(zz, float)
        a = np.arange(sides + 1) / sides * 2 * np.pi
        R = np.repeat((self.r(zz) + grow)[:, None], sides + 1, 1)
        if bump:
            b = bump * np.where((np.arange(len(zz))[:, None] + np.arange(sides + 1)[None]) % 2, 1, -1) * (zz[:, None] > .1) + rng.normal(0, bump * .5, R.shape)
            b[:, -1] = b[:, 0]
            R = R * (1 + b)
        rad = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        V = self.at(zz)[:, None] + rad[None] * R[..., None]
        dr = np.gradient(self.r(zz), zz) if len(zz) > 2 else 0 * zz
        N = unit(rad[None] - np.array([0, 0, 1.0]) * np.clip(dr, -1, 1)[:, None, None])
        u, v = uv(a[None], zz[:, None], np.median(self.pr))
        col = np.zeros((len(zz), sides + 1, 4))
        k = np.clip(zz / self.top, 0, 1)
        col[..., 0], col[..., 2] = (.22 * k ** 1.8)[:, None], phase
        col[..., 3] = ao(self.at(zz))[:, None] * ((.45 + .55 * np.clip(zz / .5, 0, 1) ** .6) if foot else 1 + 0 * zz)[:, None]
        n, i = sides + 1, np.arange(sides)
        F = np.concatenate([np.stack([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, j * n + i, (j + 1) * n + i + 1, (j + 1) * n + i], 1).reshape(-1, 3) for j in range(len(zz) - 1)])
        return V.reshape(-1, 3), N.reshape(-1, 3), np.stack(np.broadcast_arrays(u, v), -1).reshape(-1, 2), col.reshape(-1, 4), F


def frond_curve(p0, az, e0, ln, bend, seg, side=0.0, power=1.5):
    """points and tangents of a rachis that leaves at elevation e0 (radians) and sinks by `bend` in total"""
    t = np.linspace(0, 1, seg + 1)
    e = np.maximum(e0 - bend * t ** power, -1.5)
    a = az + side * t ** 2
    d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1)
    P = np.concatenate([[p0], p0 + np.cumsum(unit((d[1:] + d[:-1]) / 2) * ln / seg, 0)])
    return P, d, t


def strip(soup, rows, uvs, N, col, flip=False):
    """a band of quads: rows (n, m, 3)"""
    n, m = rows.shape[:2]
    i = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)[None]).ravel()
    F = np.concatenate([np.stack([i, i + 1, i + m + 1], 1), np.stack([i, i + m + 1, i + m], 1)])
    soup.add(rows.reshape(-1, 3), N.reshape(-1, 3), uvs.reshape(-1, 2), col.reshape(-1, 4), F[:, ::-1] if flip else F)


def basis(D, roll):
    s = np.cross(D, [0, 0, 1.0])
    s = unit(np.where(np.linalg.norm(s, axis=1, keepdims=True) < .02, [[1.0, 0, 0]], s))
    up = np.cross(s, D)
    c, q = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return s * c + up * q, up * c - s * q


def frond(soup, cell, P, D, t, scale, wings, roll, cc, crad, phase, ao, sway0, round_=.5, flut=.5, droop=.2):
    """wings: [(angle above the plane in degrees, width factor, sign)], each a band from the rachis outwards; its outer half hangs by `droop`"""
    n = len(P)
    side, up = basis(D, roll * t)
    y = t * cell["y1"]
    for ang, wf, sg in wings:
        a = math.radians(ang)
        xm = cell["x1"] if sg > 0 else cell["x0"]
        out = side * math.cos(a) * sg + up * math.sin(a)
        nn = unit(up * math.cos(a) - side * math.sin(a) * sg)
        w = abs(xm) * scale * wf
        q = [P, P + out * w * .5, P + out * w * .5 + unit(out - np.array([0, 0, droop])) * w * .5] if droop is not None else [P, P + out * w]
        m = len(q)
        V = np.stack(q, 1)
        UV = np.stack([cell_uv(cell, np.full(n, xm * k / (m - 1)), y) for k in range(m)], 1)
        N = unit(np.repeat(nn[:, None], m, 1) * (1 - round_) + unit((V - cc) / crad) * round_)
        col = np.zeros((n, m, 4))
        col[..., 0] = np.clip(sway0 + (1 - sway0) * t[:, None] ** 1.5, 0, 1)
        col[..., 1] = .04 + flut * np.linspace(0, 1, m)[None]
        col[..., 2] = phase
        col[..., 3] = ao(V.reshape(-1, 3)).reshape(n, m)
        strip(soup, V, UV, N, col, sg < 0)


def stalk(soup, cell, P, D, R, ao, phase, sway, sides=3, roll=0.0, wood=True):
    """a leaf stalk with some thickness: flat above, keeled below"""
    side, up = basis(D, np.full(len(P), roll))
    a = np.radians([90 + 62, 90 - 62, -90, 90 + 62]) if sides == 3 else np.linspace(0, 2 * np.pi, sides + 1)
    k = np.stack([np.cos(a), np.sin(a) * .75], 1)
    V = P[:, None] + (side[:, None] * k[None, :, :1] + up[:, None] * k[None, :, 1:]) * np.asarray(R)[:, None, None]
    N = unit(side[:, None] * k[None, :, :1] + up[:, None] * k[None, :, 1:])
    ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    x = cell["x0"] + (cell["x1"] - cell["x0"]) * np.linspace(.05, .95, len(a))
    y = cell["y0"] + (cell["y1"] - cell["y0"]) * np.clip(ln / max(ln[-1], .01), .02, .98)
    UV = np.stack([cell_uv(cell, np.full(len(P), v), y) for v in x], 1)
    col = np.zeros((len(P), len(a), 4))
    col[..., 0], col[..., 1], col[..., 2] = np.asarray(sway)[:, None], 0 if wood else .04, phase
    col[..., 3] = ao(P)[:, None]
    strip(soup, V, UV, N, col)


def fan(soup, cell, p, d, n, R, na, nr, cup, droop, cc, crad, phase, ao, sway, open_=158, round_=.45):
    """a blade as a polar grid: folded along the middle, its tips limp. p = hastula, d = the way the stalk points, n = upper side"""
    d = unit(d)
    n = unit(n - d * (n @ d))
    x = np.cross(d, n)
    s = R / cell["R"]
    a = np.radians(np.linspace(-open_, open_, na))
    r = np.linspace(0, 1, nr) ** .85
    X, Y = np.sin(a)[None] * r[:, None], np.cos(a)[None] * r[:, None]
    e = 1.03 * cell["R"]
    UV = cell_uv(cell, np.clip(X * e, cell["x0"], cell["x1"]), np.clip(Y * e, cell["y0"], cell["y1"]))
    X, Y = np.clip(X * e, cell["x0"], cell["x1"]) * s, np.clip(Y * e, cell["y0"], cell["y1"]) * s
    Z = cup * np.abs(X) - .30 * np.maximum(Y, 0) ** 2 / R + .02 * R * np.where(np.arange(na) % 2, 1, -1)[None] * r[:, None]
    V = p + x * X[..., None] + d * Y[..., None] + n * Z[..., None]
    sag = droop * R * np.clip((r - .45) / .55, 0, 1)[:, None] ** 1.8 * (.7 + .3 * np.cos(np.linspace(0, 9, na) + phase * 7))[None]
    V = V + np.array([0, 0, -1.0]) * sag[..., None] - (V - p) * (sag / R * .45)[..., None]
    gx, gy = np.gradient(V, axis=1), np.gradient(V, axis=0)
    N = np.cross(gx, gy)
    N[0] = n
    N = unit(N)
    N = np.where((N @ n)[..., None] < 0, -N, N)
    N = unit(N * (1 - round_) + unit((V - cc) / crad) * round_)
    col = np.zeros((nr, na, 4))
    col[..., 0], col[..., 1], col[..., 2] = np.clip(sway + .1 * r[:, None], 0, 1), .05 + .75 * r[:, None] ** 2, phase
    col[..., 3] = ao(V.reshape(-1, 3)).reshape(nr, na)
    strip(soup, V, UV, N, col)


def stub(soup, p, d, up, w, th, ln, cell, ao, phase, uvo, sway):
    """the sawn-off base of a leaf: a wedge with a flat cut"""
    d, up = unit(d), unit(up)
    s = unit(np.cross(d, up))
    up = np.cross(s, d)
    q = np.array([p + s * sx * w * k + up * uz * th * k2 + d * l for l, k, k2 in ((0, .62, .6), (ln, .5, .5)) for sx, uz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    c = q.mean(0)
    wd, hg = cell["x1"] - cell["x0"], cell["y1"] - cell["y0"]
    for k, f in enumerate([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]):
        v = q[list(f)]
        n = unit(np.cross(v[1] - v[0], v[2] - v[0]))
        idx = [(0, 1, 2), (0, 2, 3)]
        if n @ (v.mean(0) - c) < 0:
            n, idx = -n, [(0, 2, 1), (0, 3, 2)]
        x = cell["x0"] + wd * np.clip(np.array([.38, .62, .62, .38]) + uvo[0], .02, .98)
        y = cell["y0"] + hg * np.clip((np.array([.08, .08, .40, .40]) if k < 4 else np.array([.46, .46, .60, .60])) + uvo[1], .02, .98)
        col = np.tile([sway, 0, phase, 1.0], (4, 1))
        col[:, 3] = ao(v) * (.55 if k < 4 else 1.0) * np.array([.7, .7, 1, 1])
        soup.add(v, np.tile(n, (4, 1)) * .75 + unit(v - c) * .25, cell_uv(cell, x, y), col, idx)


def boots(old, new, tk, sp, z0, z1, m, tile, pad, ao, rng, coarse=False):
    """What is left of cut leaves, the way it sits on a trunk: every base clasps the trunk, broad and flat, and covers the feet of those above it, one turn of the golden angle
    after the other. Low down they are weathered to the colour of the bark (`old`, its material) and lie close, the last ones under the head are longer, stand off and are
    still brown (`new`, from the atlas). `split`: a fan palm's bases tear open at the foot, so that what stays is a criss-cross.
    `coarse`: only the brown ones, two triangles each, at the very same places; the others are in the bark's picture."""
    dz, split, tw = (z1 - z0) / m, sp.get("split_base", False), 2 * math.pi
    nx, ny = sp.get("scars", (0, 0))
    for i in range(m):
        f = (i + .5) / m
        z, az = z0 + (z1 - z0) * f, i * 2.39996 + rng.normal(0, .05)
        a = math.sqrt(tw * tk.r(z) * dz)                             # each has so much of the trunk to itself
        young = np.clip((f - sp.get("fresh", .62)) / (1 - sp.get("fresh", .62)), 0, 1)
        w = a * sp.get("bootw", 1.25) * rng.uniform(.9, 1.1)
        L = a * (sp.get("bootl", 1.35) + sp.get("bootn", .9) * young) * rng.uniform(.8, 1.15)
        out = (sp.get("booto", .030) * rng.uniform(.6, 1.3) + sp.get("bootf", .075) * young ** 1.5 * rng.uniform(.7, 1.2))
        th = sp.get("boott", .030) * rng.uniform(.8, 1.2)
        tilt = rng.normal(0, .05)

        def at(x, y, d):
            """x across, y up from the foot, d off the trunk"""
            y = y + tilt * x
            r = tk.r(z + y)
            q = az + x / max(r, .05)
            return tk.at(z + y) + np.array([math.cos(q), math.sin(q), 0]) * (r + d)
        # the front: foot, belly, cut; left edge, keel, right edge
        k, cut = .5 + .12 * rng.random(), sp.get("bootc", .52) * rng.uniform(.9, 1.1)
        rows = [(-.10 * L, .40 if split else .34, -.012, -.012 if split else .004), (k * L, .5, .001, .55 * out + .006), (L, .5 * cut, .60 * out + .002, out + .006)]
        V = np.array([at(x * w, y, d) for y, h, e, c in rows for x, d in ((-h, e), (0, c), (h, e))])
        ln = math.hypot(out, L * (1 - k))
        back = [at(x * w * .5 * cut * .92, L + th * out / ln * .8, max(.6 * out - th * L * (1 - k) / ln, -.01)) for x in (-1, 1)]
        F = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (3, 4, 7), (3, 7, 6), (4, 5, 8), (4, 8, 7)]
        N = np.zeros_like(V)
        for t in F:
            n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
            for j in t:
                N[j] += n
        o = np.array([math.cos(az), math.sin(az), 0])
        N = unit(unit(N) + .25 * o)
        light = ao(V) * np.array([.40, .30 if split else .45, .40, .62, .95, .62, .92, 1.0, .92])
        sway = .22 * np.clip(V[:, 2] / tk.top, 0, 1) ** 1.8          # as the trunk's own
        col = np.stack([sway, 0 * sway, 0 * sway, light], 1)
        fresh = rng.random() < young * 1.6
        gx, gy = np.tile([-1, 0, 1], 3) * np.repeat([r_[1] * 2 for r_ in rows], 3), np.repeat([0, k, 1.0], 3)
        cu = (pad["x0"] + (pad["x1"] - pad["x0"]) * (.5 + rng.uniform(-.34, .34)), pad["y0"] + (pad["y1"] - pad["y0"]) * rng.uniform(.10, .50))
        wd, hg = pad["x1"] - pad["x0"], pad["y1"] - pad["y0"]
        inpad = lambda x, y: cell_uv(pad, np.clip(cu[0] + wd * x, pad["x0"] + .02 * wd, pad["x1"] - .02 * wd), np.clip(cu[1] + hg * y, pad["y0"] + .02 * hg, pad["y1"] - .02 * hg))
        if fresh:
            uv = inpad(gx * .06, gy * .17)
        elif nx:                                                     # the bark's own diamonds: a base fills one of them
            r0, c0 = int(rng.integers(0, ny)), int(rng.integers(0, nx))
            uv = np.stack([(c0 + .5 + (r0 % 2) * .5 + gx * .44) / nx, (r0 + (gy * 2 - 1) * .92) / ny], 1)
        else:                                                        # fibres run along it, not round the trunk
            u0, v0 = rng.random(2)
            uv = np.stack([u0 + (gy * L) / tile[0], v0 + gx * w * .5 / tile[1]], 1)
        if coarse:
            q = [0, 2, 8, 6]
            if fresh:
                new.add(V[q], N[q], uv[q], col[q], [(0, 1, 2), (0, 2, 3)])
            continue
        soup = new if fresh else old
        soup.add(V, N, uv, col, F)
        # the cut itself, and its two flanks down to the trunk
        c = np.concatenate([V[6:9], back])
        nc = unit(np.cross(c[2] - c[0], c[3] - c[0]))
        nc = nc if nc[2] > 0 else -nc
        cc = np.zeros((5, 4)); cc[:, 0], cc[:, 3] = sway[6:9].mean(), ao(c) * np.array([1, 1, 1, .7, .7])
        T = [(0, 1, 3), (1, 4, 3), (1, 2, 4)]
        fl = lambda T, P, n: [t if np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]) @ n > 0 else (t[0], t[2], t[1]) for t in T]
        new.add(c, np.tile(nc, (5, 1)) * .8 + .2 * o, inpad(np.array([-.07, 0, .07, -.06, .06]), np.array([.40, .40, .40, .47, .47])), cc, fl(T, c, nc))
        for e, b, g in ((3, 6, 0), (5, 8, 1)):
            q = np.stack([V[e], V[b], back[g]])
            n = unit(np.cross(q[1] - q[0], q[2] - q[0]))
            s = unit(np.cross([0, 0, 1.0], o)) * (1 if g else -1)
            n = n if n @ s > 0 else -n
            qc = np.zeros((3, 4)); qc[:, 0], qc[:, 3] = sway[[e, b, b]], ao(q) * np.array([.5, .7, .5])
            soup.add(q, np.tile(n, (3, 1)), uv[[e, b, b]] + np.array([[0, 0], [0, 0], [.02, 0]]), qc, fl([(0, 1, 2)], q, n))


# ------------------------------------------------------------------ a whole palm

def tree(sp, seed, sheet, tile, budget=0):
    """all of one look: LOD0 and LOD1 as {slot: mesh}, like trees_grow.tree"""
    rng = np.random.default_rng(seed)
    H, isfan = sp["H"], sp["palm"] == "fan"
    cells = [dict(c) for c in sheet["cells"]]
    for c in cells:
        c["R"] = max(c["y1"], 1e-3)
    of = lambda ty, *tags: [c for c in cells if c["type"] == ty and c["tag"] in tags]
    leaf_t = "fan" if isfan else "feather"
    good, old, dead = of(leaf_t, ""), of(leaf_t, "old") or of(leaf_t, ""), of(leaf_t, "dead")
    one = lambda ty: next(c for c in cells if c["type"] == ty)
    FL = sp["flen"]
    n, nd = sp["fronds"], sp.get("dead", 0)
    r1 = sp["r"]                                                     # radius of the trunk at half height
    lean, bow = np.array(sp.get("lean", (.1, .05)), float), np.array(sp.get("bow", (0, 0)), float)
    zt = H - .7 * FL

    def build_specs(zt):
        prof = [(-.3, r1 * sp.get("foot", 1.45)), (0, r1 * sp.get("foot", 1.45)), (.18, r1 * (1 + (sp.get("foot", 1.45) - 1) * .62)), (.6, r1 * 1.10), (1.4, r1 * 1.02), (max(1.5, zt * .55), r1), (max(1.6, zt - 1.6), r1 * sp.get("neck", .92))]
        hd = sp.get("shaft", 1.2)
        prof += [(max(1.7, zt - hd), r1 * sp.get("neck", .92)), (max(1.8, zt - hd * .45), r1 * sp.get("crownr", 1.25)), (zt, r1 * sp.get("crownr", 1.25) * .85), (zt + .3, r1 * .45)]
        prof = [p for i, p in enumerate(prof) if i < 2 or p[0] > prof[i - 1][0] - 1e-6]
        return Trunk(prof, lean, bow, zt), hd
    rs = np.random.default_rng(seed + 1)
    specs = []
    for i in range(n + nd):
        isd = i >= n
        f = i / max(n - 1, 1) if not isd else 1.0                      # 0 = the spear in the middle, 1 = the oldest
        g = (i - n) / max(nd - 1, 1) if isd else 0
        el = np.interp(f, *sp["elev"]) if not isd else np.interp(g, [0, 1], sp.get("deadelev", (-35, -72)))
        be = np.interp(f, *sp["bend"]) if not isd else 28
        specs.append(dict(az=i * 2.39996 + rs.normal(0, .14), e=math.radians(el + rs.normal(0, 6)), b=math.radians(be * rs.uniform(.75, 1.25)),
                          l=FL * (np.interp(f, [0, .12, .4, 1], [.70, .92, 1.0, .94]) if not isd else .86) * rs.uniform(.90, 1.06),
                          c=(dead if isd else old if f > .9 and rs.random() < .5 else good), pick=rs.random(), side=rs.normal(0, .20), roll=rs.normal(0, .40), ph=rs.random(), f=f, jw=rs.uniform(-7, 7), dead=isd, g=g,
                          dz=(np.interp(f, [0, .4, 1], [.22, .05, -sp.get("spreadz", .5)]) if not isd else -sp.get("spreadz", .5) - g * sp.get("deadz", .4)), rr=np.interp(f, [0, .3, 1], [.05, .55, 1.0])))

    def place(zt):
        tk, hd = build_specs(zt)
        for s in specs:
            z = zt + s["dz"]
            s["p"] = tk.at(z) + np.array([math.cos(s["az"]), math.sin(s["az"]), 0]) * tk.r(z) * s["rr"] * .9
            s["cell"] = s["c"][int(s["pick"] * len(s["c"])) % len(s["c"])]
            pet = sp.get("pet", 0)
            s["P"], s["D"], s["t"] = frond_curve(s["p"], s["az"], s["e"], s["l"] * (pet if isfan else 1), s["b"], 6 if isfan else sp.get("seg", 13), s["side"])
        return tk, hd

    def tip(s):
        return s["P"][:, 2].max() + (s["l"] * .55 * max(0, math.sin(s["e"] - s["b"] * .8)) if isfan else .1)
    for _ in range(5):                                               # the tips end at H
        tk, hd = place(zt)
        zt += H - max(tip(s) for s in specs)
    zt = max(zt, .35)
    tk, hd = place(zt)
    cc = tk.at(zt) + [0, 0, sp.get("cz", -.2)]
    crad = np.array([FL, FL, FL * .85]) * (1.0 if isfan else .9)
    # light: leaf surface along each frond
    if isfan:
        pts = np.concatenate([s["P"][-1][None] + s["D"][-1] * s["l"] * k * .6 for s in specs for k in (.0, .5, 1.0)]).reshape(-1, 3)
        ar = np.concatenate([np.full(3, s["cell"]["area"] * (s["l"] / s["cell"]["R"]) ** 2 / 3) for s in specs])
    else:
        pts = np.concatenate([(s["P"][1:] + s["P"][:-1]) / 2 for s in specs])
        ar = np.concatenate([np.full(len(s["P"]) - 1, s["cell"]["area"] * (s["l"] / s["cell"]["y1"]) ** 2 / (len(s["P"]) - 1)) for s in specs])
    if sp.get("skirt"):
        m = 40
        a = rng.uniform(0, 6.28, m)
        z = zt - sp["skirt"] * rng.random(m)
        pts = np.concatenate([pts, tk.at(z) + np.stack([np.cos(a), np.sin(a), 0 * a], 1) * (r1 + .25)])
        ar = np.concatenate([ar, np.full(m, sp["skirt"] * .5)])
    sh = K.Shade(pts, ar, k=sp.get("ext", .5))
    ref = np.percentile(sh.open(pts), 92)
    lit = lambda q: .16 + .84 * np.clip(sh.open(np.atleast_2d(q)) / ref, 0, 1) ** .9
    ao = lambda q: np.clip(lit(q), .06, 1)
    aow = lambda q: np.clip(lit(q) * .9 + .08, .06, 1)
    lods, info = [], {}
    box = sheet["grown"]
    for lod in (0, 1):
        leaf, wood, bits = K.Soup(), K.Soup(), K.Soup()
        # trunk
        top = tk.pz[-1]
        if lod == 0:
            zz = np.unique(np.round(np.concatenate([[-.3, 0, .06, .12, .2, .35, .6, 1.0], np.linspace(1.0, top, max(6, int((top - 1) / sp.get("ring", .22)))), tk.pz]), 3))
            rep = max(1, round(2 * np.pi * r1 / tile[0]))
            wood.add(*tk.mesh(zz, sp.get("sides", 22), aow, 0, lambda a, z, r: (a / (2 * np.pi) * rep, z / tile[1]), sp.get("bump", 0), np.random.default_rng(seed + 2)))
            zs = np.array([-.05, .0, .05, .12, .2, .33])
            bits.add(*tk.mesh(zs, sp.get("sides", 22), aow, 0, lambda a, z, r: (a / (2 * np.pi) * max(1, round(2 * np.pi * r1 * 1.4 / .9)), .5 + .5 * np.clip((z + .02) / .36, .004, .97)), 0, None, .008))
        else:
            zz = np.unique(np.round(np.concatenate([[-.3, .15, .6], np.linspace(.6, top, 6), tk.pz[-4:]]), 3))
            long, wide = (box[3] - box[1]) * 2048 / 40, (box[2] - box[0]) * 2048 / 40
            for k in range(int(np.ceil((top + .3) / long))):          # the strip of bark can't repeat: one piece after another
                a0, a1 = -.3 + k * long, min(-.3 + (k + 1) * long, top)
                z = np.unique(np.concatenate([[a0], zz[(zz > a0) & (zz < a1)], [a1]]))
                if len(z) < 2 or a1 - a0 < .05:
                    continue
                leaf.add(*tk.mesh(z, 10, aow, 0, lambda a, zq, r: (box[0] + (box[2] - box[0]) * np.clip(np.minimum(a, 2 * np.pi - a) * r / wide, 0, 1), box[1] + (box[3] - box[1]) * np.clip((zq - a0) / long, 0, 1))))
        # leaves
        for s in specs:
            c, P, D, t = s["cell"], s["P"], s["D"], s["t"]
            a = (lambda q: ao(q) * .85) if s["dead"] else ao
            if isfan:
                if s["dead"]:                                        # folded, hangs
                    if lod and rs.random() < .3:
                        continue
                    d = unit(D[-1] * .35 + np.array([0, 0, -1.0]))
                    o = np.array([math.cos(s["az"]), math.sin(s["az"]), .15])
                    fan(leaf, c, P[-1], d, o, s["l"] * 1.05, 5 if lod == 0 else 3, 5 if lod == 0 else 3, .22, .05, cc, crad, s["ph"], a, .35, 60, .25)
                else:
                    up = basis(D[-1:], np.array([s["roll"]]))[1][0]
                    fan(leaf, c, P[-1], D[-1], up, s["l"], 15 if lod == 0 else 7, 6 if lod == 0 else 4, sp.get("cup", .35) * (1 - .3 * s["f"]), sp.get("limp", .28) * (.5 + s["f"]), cc, crad, s["ph"], a, .4)
                q = slice(None) if lod == 0 else slice(None, None, 3)
                R = np.interp(t, [0, .2, 1], [.045, .022, .014]) * sp.get("petr", 1) * (1 if lod == 0 else 1.2)
                stalk(leaf, one("rachis"), P[q], D[q], R[q], aow, s["ph"], (.25 + .15 * t)[q], 3)
                continue
            sc = s["l"] / c["y1"]
            w = sp.get("wings", ((14, 1.0), (50, .9)))
            if lod == 0:
                frond(leaf, c, P, D, t, sc, [(x + s["jw"] + (6 if sg > 0 else 0), f, sg) for x, f in w for sg in (-1, 1)], s["roll"], cc, crad, s["ph"], a, .25, sp.get("round", .45), .5, sp.get("droop", .22) * (2 if s["dead"] else 1))
                m = 7
                stalk(leaf, one("rachis"), P[:m], D[:m], np.interp(t[:m], [0, .06, .2, .55], [.075, .042, .026, .010]) * sp.get("petr", 1), aow, s["ph"], (.25 + .75 * t ** 1.5)[:m], 3, 0)
            else:
                i = np.unique(np.linspace(0, len(P) - 1, 6).astype(int))
                x = w[0][0] * .55 + w[-1][0] * .45
                frond(leaf, c, P[i], D[i], t[i], sc, [(x + s["jw"], sp.get("wide1", 1.12), sg) for sg in (-1, 1)], s["roll"], cc, crad, s["ph"], a, .25, sp.get("round", .45), .5, None)
        # what is left of old leaves: sawn stubs under the head, or boots all the way down
        r2 = np.random.default_rng(seed + 5)
        m, z1 = sp.get("stubs", 0), zt - .05
        if sp.get("boots") and m:
            z0 = max(.25, z1 - sp.get("stubz", hd))
            boots(wood, leaf, tk, sp, z0, z1, max(1, round(m * (z1 - z0) / sp.get("stubz", hd))), tile, one("pad"), aow, np.random.default_rng(seed + 6), lod > 0)
            m = 0
        if lod == 0:
            for i in range(m):
                f = i / max(m - 1, 1)
                z = z1 - sp.get("stubz", hd) * (1 - f)
                if z < .25:
                    continue
                az = i * 2.39996 + r2.normal(0, .09)
                o = np.array([math.cos(az), math.sin(az), 0])
                up = math.radians(np.interp(f, [0, 1], sp.get("stubup", (38, 62))) + r2.normal(0, 6))
                stub(leaf, tk.at(z) + o * (tk.r(z) - .05), o * math.cos(up) + np.array([0, 0, math.sin(up)]), np.array([0, 0, 1.0]), sp.get("stubw", .085) * r2.uniform(.85, 1.15), sp.get("stubt", .045), r2.uniform(.14, .30) * sp.get("stubl", 1), one("pad"), aow, 0,
                     (r2.uniform(-.34, .34), r2.uniform(-.04, .36)), .22)
        # a skirt of dead leaves that nobody took down
        if sp.get("skirt"):
            rows = max(2, int(sp["skirt"] / (.34 if lod == 0 else .55)))
            for j in range(rows):
                z = zt - .5 - (sp["skirt"] - .4) * (j + .5) / rows
                m = sp.get("skirtn", 11) if lod == 0 else max(5, int(sp.get("skirtn", 11) * .7))
                for i in range(m):
                    az = (i + (j % 2) * .5 + r2.uniform(-.3, .3)) / m * 6.283
                    o = np.array([math.cos(az), math.sin(az), 0])
                    p = tk.at(z + r2.uniform(-.15, .15)) + o * (tk.r(z) + r2.uniform(.10, .30))
                    d = unit(np.array([0, 0, -1.0]) + o * r2.uniform(.02, .30) + r2.normal(0, .10, 3))
                    fan(leaf, dead[int(r2.integers(len(dead)))], p, d, o + r2.normal(0, .2, 3), FL * r2.uniform(.75, 1.1), 5 if lod == 0 else 3, 4 if lod == 0 else 2, .25, 0, tk.at(z), np.array([1, 1, 2.0]), r2.random(), lambda q: ao(q) * .8, .2, 60, .35)
        # fruit stalks between the leaves
        cb = one("fruit")
        for i in range(sp.get("fruit", 0)):
            az = i * 2.2 + r2.uniform(0, .8)
            ln = cb["y1"] * sp.get("fruitl", 1.0)
            P, D, t = frond_curve(tk.at(zt - .1) + np.array([math.cos(az), math.sin(az), 0]) * r1, az, math.radians(r2.uniform(15, 50)), ln, math.radians(r2.uniform(80, 130)), 6 if lod == 0 else 2, 0, 1.2)
            for ro in ((.4, -1.1) if lod == 0 else (.4,)):
                sd, up = basis(D, np.full(len(P), ro))
                hw = .40
                V = np.stack([P - sd * hw, P + sd * hw], 1)
                UV = np.stack([cell_uv(cb, np.full(len(P), x), t * cb["y1"]) for x in (-hw, hw)], 1)
                N = unit(np.repeat(up[:, None], 2, 1) * .5 + unit(V - cc) * .5)
                col = np.zeros((len(P), 2, 4))
                col[..., 0], col[..., 1], col[..., 2] = .25 + .2 * t[:, None], .1, .5
                col[..., 3] = ao(V.reshape(-1, 3)).reshape(len(P), 2)
                strip(leaf, V, UV, N, col)
        l = {"leaves": leaf.mesh()}
        if lod == 0:
            l |= {"bark": wood.mesh(), "bits": bits.mesh()}
        lods.append(l)
    info = dict(head=round(float(zt), 2), fronds=n, dead=nd, open=[round(float(x), 2) for x in np.percentile(lit(pts), [5, 50, 95])])
    return lods[0], lods[1], None, info

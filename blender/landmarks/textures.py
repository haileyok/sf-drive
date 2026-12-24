"""Shared texture sheets of the landmarks, all neutral in colour: vertex colours tint them (mean albedo 0.75 linear).

  ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/textures.py [name ...]
  -> public/assets/landmarks/tex/<name>_{c,m,n,e}.webp     c albedo, m occlusion/roughness/metallic, n normal (GL), e emission

Tiles: stone 3.6 m (ashlar, 0.6 m courses, 1.2 m blocks), smooth 3 m, granite 2 m, brick 1.6 m, metal 4 m, alu 2 m, roof 6 m.
Window sheets: tower_windows 16 x 16 cells (a row is one continuous office floor, 16 windows of 1.5 m; rows 0-5 fully lit,
6-8 half, 9-11 one or two rooms, 12-15 dark), sash_windows 16 x 8 cells, see SASH below.
Rock and concrete detail: Granite002B, Granite005B, Concrete034 of ambientCG (CC0).
"""
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

SCRATCH = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive"))
OUT = Path(__file__).resolve().parents[2] / "public/assets/landmarks/tex"
OUT.mkdir(parents=True, exist_ok=True)
ACG = SCRATCH / "raw/facades/acg"
ROOMS = SCRATCH / "work/props/landmarks/rooms"
R = np.random.default_rng(7)


def acg(name, kind="Color", size=1024):
    f = ACG / name / f"{name}_1K-JPG_{kind}.jpg"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.request.Request(f"https://ambientcg.com/get?file={name}_1K-JPG.zip", headers={"User-Agent": "Mozilla/5.0"})
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(q, timeout=120).read()))
        for n in z.namelist():
            if n.endswith(".jpg") and "/" not in n and ".." not in n:
                (f.parent / n).write_bytes(z.read(n))
    im = Image.open(f).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
enc = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 0, 1) ** (1 / 2.4) - .055)


def noise(n, beta=2.0, lo=1, sx=1.0, sy=1.0, m=None):
    """tileable 1/f^beta noise, 0..1 in the 2-98 percentile range; sx, sy > 1 stretch along that axis"""
    m = m or n
    fy, fx = np.fft.fftfreq(m)[:, None] * m, np.fft.rfftfreq(n)[None] * n
    f = np.hypot(fx * sx, fy * sy)
    a = np.where(f >= lo, 1 / np.maximum(f, 1e-6) ** (beta / 2), 0)
    x = np.fft.irfft2(np.fft.rfft2(R.standard_normal((m, n))) * a, s=(m, n))
    p, q = np.percentile(x, (2, 98))
    return np.clip((x - p) / (q - p), 0, 1)


def blur(a, s):
    return nd.gaussian_filter(a, s, mode="wrap")


def normal(h, strength):
    """height (any unit) -> GL normal map"""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * .5 + .5


def neutral(c, mean=.75, chroma=.25, contrast=1.0):
    """linear colour -> grey-ish with the wanted mean, some of the hue variation kept"""
    g = c @ np.array([.2126, .7152, .0722])
    k = 1 + (g / g.mean() - 1) * contrast
    t = c / np.maximum(g, 1e-4)[..., None]
    t = 1 + (t / t.mean((0, 1)) - 1) * chroma
    return mean * k[..., None] * t


def save(name, c=None, ao=1.0, rough=.7, metal=0.0, n=None, e=None, q=84, nq=88):
    kb = 0

    def put(a, s, quality, lossless=False):
        nonlocal kb
        f = OUT / f"{name}_{s}.webp"
        Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(f, quality=quality, method=6, lossless=lossless)
        kb += f.stat().st_size / 1024
    if c is not None:
        put(enc(np.clip(c, 0, 1)), "c", q)
        sh = c.shape[:2]
        put(np.stack([np.broadcast_to(np.asarray(v, np.float32), sh) for v in (ao, rough, metal)], -1), "m", 80)
    if n is not None:
        put(n, "n", nq)
    if e is not None:
        put(enc(np.clip(e, 0, 1)), "e", q)
    print(f"{name}: {kb:.0f} kB  mean albedo {np.asarray(c).mean():.2f}", flush=True)


# ------------------------------------------------------------------ tiling surfaces

def stone(n=1024):
    g = lin(acg("Granite005B"))
    t = lin(acg("Concrete034"))
    c = .6 * neutral(g, contrast=.35) + .4 * neutral(t, contrast=.9)
    y, x = np.mgrid[0:n, 0:n] / n
    row = np.floor(y * 6).astype(int)
    xs = (x * 3 + (row % 2) * .5) % 3
    col = np.floor(xs).astype(int)
    v = R.random((6, 3, 3))
    c *= (.9 + .2 * v[row, col, 0])[..., None] * (1 + .05 * (v[row, col, 1] - .5)[..., None] * np.array([1, .2, -1]))
    fy, fx = (y * 6) % 1 * .6, xs % 1 * 1.2
    d = np.minimum(np.minimum(fy, .6 - fy), np.minimum(fx, 1.2 - fx))  # metres to the joint
    joint = np.clip((d - .003) / .004, 0, 1)
    edge = np.clip(d / .014, 0, 1) ** .5
    streak = noise(n, 2.2, 2, 1, 14)
    dirt = np.clip(noise(n, 2.4) * .6 + streak * .6 - .35, 0, 1)
    c *= 1 - .2 * dirt[..., None] * np.array([.9, 1, 1.15])
    c *= (.45 + .55 * joint)[..., None]
    h = blur(noise(n, 1.4, 6), .7) * .0009 + edge * .004 + v[row, col, 2] * .001
    save("stone", c, .55 + .45 * joint, np.clip(.78 + .1 * dirt, 0, 1), 0, normal(h, n / 3.6 / 2 * 1.4))


def smooth(n=1024):
    t = lin(acg("Concrete034"))
    g = lin(acg("Granite005B"))
    c = .65 * neutral(t, contrast=1.1) + .35 * neutral(g, contrast=.5)
    streak = noise(n, 2.0, 1, 1, 18)
    blot = noise(n, 2.6)
    dirt = np.clip(streak * .8 + blot * .5 - .45, 0, 1)
    c *= 1 - .2 * dirt[..., None] * np.array([.9, 1, 1.12])
    pores = (noise(n, .6, 40) > .97).astype(float)
    c *= (1 - .18 * blur(pores, .6))[..., None]
    h = blur(noise(n, 1.3, 8), .6) * .0010 - blur(pores, .7) * .0012
    save("smooth", c, 1 - .2 * blur(pores, .8), .72 + .12 * dirt, 0, normal(h, n / 3 / 2 * 1.3))


def granite(n=1024):
    c = neutral(lin(acg("Granite002B")), contrast=.75, chroma=.4)
    b = noise(n, 2.4)
    c *= (.92 + .16 * b)[..., None]
    sp = np.clip(c.mean(-1), 0, 1)
    save("granite", c, 1, .2 + .14 * noise(n, 1.8) + .06 * (1 - sp), 0, normal(blur(noise(n, 2.6, 2), 3), 1.0))


def brick(n=1024):
    y, x = np.mgrid[0:n, 0:n] / n
    C, W = 24, 8
    row = np.floor(y * C).astype(int)
    xs = (x * W + (row % 2) * .5) % W
    col = np.floor(xs).astype(int)
    v = R.random((C, W, 4))
    base = neutral(lin(acg("Concrete034")), contrast=.8)
    tone = .8 + .36 * v[row, col, 0]
    hue = (v[row, col, 1] - .5)[..., None] * np.array([.12, 0, -.14]) + 1
    c = base * tone[..., None] * hue
    wob = (noise(n, 1.6, 6) - .5) * .003
    fy, fx = (y * C) % 1 * 1.6 / C, xs % 1 * .2
    d = np.minimum(np.minimum(fy, 1.6 / C - fy), np.minimum(fx, .2 - fx)) + wob
    j = np.clip((d - .0042) / .003, 0, 1)
    mortar = .62 * (.85 + .3 * noise(n, 1.2, 10))[..., None] * np.array([1, .97, .9])
    c = c * j[..., None] + mortar * (1 - j[..., None])
    c *= (1 - .15 * np.clip(noise(n, 2.3, 1, 1, 5) - .4, 0, 1))[..., None]
    h = j * .004 + noise(n, 1.0, 20) * .0009
    save("brick", c * .75 / c.mean(), .6 + .4 * j, .86, 0, normal(h, n / 1.6 / 2 * 1.1))


def metal(n=1024):
    """weathered paint on steel, with rust-tinted runs"""
    b, s = noise(n, 2.4), noise(n, 1.9, 1, 1, 30)
    c = np.ones((n, n, 3)) * .78
    c *= (.9 + .16 * b)[..., None]
    run = np.clip(s * 1.3 - .75, 0, 1) * np.clip(noise(n, 2.2) * 1.6 - .5, 0, 1)
    c *= 1 - run[..., None] * np.array([.25, .5, .68])
    grime = np.clip(noise(n, 2.0, 1, 1, 8) - .45, 0, 1)
    c *= (1 - .3 * grime)[..., None]
    save("metal", c, 1, .5 + .2 * grime + .2 * run, 0, normal(blur(noise(n, 1.8, 3), 2) + .4 * run, 1.3))


def alu(n=512):
    b, s = noise(n, 2.2), noise(n, 1.4, 2, 1, 25)
    c = np.ones((n, n, 3)) * (.7 + .08 * b + .05 * s)[..., None]
    save("alu", c, 1, .3 + .16 * b + .08 * s, 1.0, normal(blur(noise(n, 2.4, 1), 4), .8))


def roof(n=1024):
    c = neutral(lin(acg("Concrete034")), contrast=1.4)
    y, x = np.mgrid[0:n, 0:n] / n
    b = noise(n, 2.6)
    seam = np.minimum((x * 3) % 1, 1 - (x * 3) % 1) * 2
    s2 = np.minimum((y * 1) % 1, 1 - (y * 1) % 1) * 6
    j = np.clip(np.minimum(seam, s2) / .012, 0, 1)
    c *= ((.72 + .5 * b) * (.7 + .3 * j))[..., None]
    pud = np.clip(noise(n, 2.8) * 2 - 1.3, 0, 1)
    c *= (1 - .3 * pud)[..., None]
    save("roof", c * .75 / c.mean(), 1, .88 - .2 * pud, 0, normal(noise(n, 1.0, 16) * .002 + j * .004, n / 6 / 2))


# ------------------------------------------------------------------ windows

def resize(a, w, h):
    return np.stack([np.asarray(Image.fromarray(a[..., k].astype(np.float32)).resize((w, h), Image.LANCZOS)) for k in range(3)], -1).clip(0)


def expose(a, k):
    """scene light -> emission texture; lamps clip softly"""
    a = a * k
    m = a.max(-1, keepdims=True)
    return a * (1 - np.exp(-m)) / np.maximum(m, 1e-5)


def tower(N=2048, C=16, RW=16):
    cw, ch = N // C, N // RW
    c, e = np.zeros((N, N, 3), np.float32), np.zeros((N, N, 3), np.float32)
    rough, metal, ao = np.full((N, N), .06, np.float32), np.full((N, N), .65, np.float32), np.ones((N, N), np.float32)
    nx, ny = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    yy, xx = np.mgrid[0:ch, 0:cw]
    v = (yy + .5) / ch  # 0 at the top of the window
    u = (xx + .5) / cw
    for r in range(RW):
        a = resize(np.load(ROOMS / f"office_{r:02d}.npy"), N, ch)
        blind_all = R.random() < .3
        for k in range(C):
            s = np.s_[r * ch:(r + 1) * ch, k * cw:(k + 1) * cw]
            room = a[:, k * cw:(k + 1) * cw]
            tint = 1 + R.uniform(-.07, .07)
            # F0 of coated glass comes from the metallic part of the colour
            day = np.ones((ch, cw, 3)) * np.array([.2, .23, .24]) * tint * (1.06 - .22 * v)[..., None]
            day += .07 * np.clip(room, 0, 1.2)
            em = expose(room, 1.2)
            m = np.full((ch, cw), .65)
            rg = np.full((ch, cw), .05)
            q = R.random()
            if blind_all or q < .36:
                drop = R.choice((.18, .3, .45, .62, 1.0), p=(.36, .26, .2, .12, .06)) + R.uniform(-.03, .03)
                on = np.clip((drop - v) * ch / 1.5, 0, 1)
                slat = .9 + .1 * np.sin(v * ch * 2 * np.pi / 6.5)
                bc = np.array([.38, .38, .37]) * R.uniform(.7, 1.0) * slat[..., None]
                day = day * (1 - on[..., None]) + bc * on[..., None]
                m = m * (1 - on * .6)
                back = em.mean((0, 1)) * 1.05 * slat[..., None] * (.75 + .5 * v)[..., None]
                em = em * (1 - on[..., None]) + back * on[..., None]
            fr = np.minimum(np.minimum(u, 1 - u) * cw, np.minimum(v, 1 - v) * ch)
            g = np.clip(fr / 2.2, 0, 1)  # gasket
            c[s] = day * (.12 + .88 * g[..., None])
            e[s] = em * g[..., None]
            metal[s], rough[s] = m * g, rg + (1 - g) * .4
            ao[s] = .6 + .4 * np.clip(fr / 8, 0, 1)
            tx, ty = R.normal(0, 1.1, 2)
            nx[s], ny[s] = np.round(np.clip(tx, -3, 3)), np.round(np.clip(ty, -3, 3))
    nn = np.stack([(128 + nx) / 255, (128 + ny) / 255, np.ones_like(nx)], -1)
    save("tower_windows", c, ao, rough, metal, None, e)
    Image.fromarray((nn * 255 + .5).astype(np.uint8)).resize((512, 512), Image.NEAREST).save(OUT / "tower_windows_n.webp", lossless=True)


# rows of the sash sheet (cells 128 x 256 px): 0, 1 double-hung sash windows with rooms, lit; 2, 3 the same kind, dark;
# 4 "hall": clear glass before a lit hall, no bars, 24 m x 6 m continuous; 5 steel or bronze multi-pane windows, tileable;
# 6 stained glass: columns 0-7 deep blue/red figures for lancets, 8-15 abstract bands; 7 doors in double cells: 0 bronze, 1 oak, 2, 3 shop
# fronts, 4 glass doors, 5 louvre, 6 grille, 7 dark opening
def sash(N=2048, C=16, RW=8):
    cw, ch = N // C, N // RW
    c, e = np.zeros((N, N, 3), np.float32), np.zeros((N, N, 3), np.float32)
    rough, metal, ao = np.full((N, N), .06, np.float32), np.full((N, N), .3, np.float32), np.ones((N, N), np.float32)
    h = np.zeros((N, N), np.float32)
    nx, ny = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    yy, xx = np.mgrid[0:ch, 0:cw]
    v, u = (yy + .5) / ch, (xx + .5) / cw
    glass = np.array([.12, .135, .14])

    def sl(r, k, w=1):
        return np.s_[r * ch:(r + 1) * ch, k * cw:(k + w) * cw]
    for r in range(4):
        for k in range(C):
            s = sl(r, k)
            lit = r < 2
            em = expose(resize(np.load(ROOMS / f"room_{r * 16 + k if r < 2 else (r - 2) * 16 + k:02d}.npy"), cw, ch), 1.0)
            day = np.ones((ch, cw, 3)) * glass * (1.15 - .4 * v)[..., None] + .12 * em
            em = em if lit else em * 0
            m, rg = np.full((ch, cw), .3), np.full((ch, cw), .05)
            avg = em.mean((0, 1))
            q = R.random()

            def layer(on, col, through):
                nonlocal day, em, m
                o = on[..., None]
                day = day * (1 - o) + col * o
                em = em * (1 - o) + avg * through * o
                m = m * (1 - on * .6)
            if q < .62:  # curtains, gathered at both sides
                wd = R.uniform(.12, .34)
                cc = np.array([(.5, .48, .42), (.42, .36, .28), (.5, .5, .5), (.3, .14, .11), (.36, .37, .3)][R.integers(5)])
                f = .75 + .25 * np.sin(u * cw * 2 * np.pi / R.uniform(7, 11) + 3 * v)
                edge = wd * (1 - .3 * np.sin(v * np.pi) * R.uniform(0, 1))
                layer(np.clip((edge - np.minimum(u, 1 - u)) * cw / 1.5, 0, 1), cc * f[..., None], cc[None, None] / .5 * 1.1 * f[..., None])
            if q > .45:  # roller shade or blind from the top
                drop = R.choice((.2, .35, .5, .75, .97), p=(.3, .25, .25, .12, .08)) + R.uniform(-.03, .03)
                sh = np.ones_like(v) * R.uniform(.8, 1)
                if R.random() < .4:
                    sh = .85 + .15 * np.sin(v * ch * 2 * np.pi / 5.5)
                layer(np.clip((drop - v) * ch / 1.5, 0, 1), np.array([.56, .53, .46]) * sh[..., None], np.array([1.15, 1.05, .9]) * sh[..., None])
            # frame: box, two sashes with a meeting rail; the upper sash stands in front
            X, Y = np.minimum(u, 1 - u) * 1.2, v * 2.4
            fr = (X < .075) | (Y < .08) | (Y > 2.28) | (abs(Y - 1.2) < .035)
            inner = np.minimum(np.minimum(X - .075, np.abs(Y - 1.2) - .035), np.minimum(Y - .08, 2.28 - Y))
            step = np.where(Y < 1.2, .03, 0)
            paint = np.array([.6, .59, .55])
            day = np.where(fr[..., None], paint * (.88 + .12 * (X > .04))[..., None], day * (.55 + .45 * np.clip(inner / .05, 0, 1))[..., None])
            em = np.where(fr[..., None], 0, em * (.7 + .3 * np.clip(inner / .05, 0, 1))[..., None])
            c[s], e[s], metal[s], rough[s] = day, em, np.where(fr, 0, m), np.where(fr, .5, rg)
            h[s] = np.where(fr, .045 + step, 0)
            tx, ty = R.normal(0, 1.4, 2), R.normal(0, 1.2, 2)
            up = Y < 1.2
            nx[s], ny[s] = np.where(fr, 0, np.where(up, tx[0], tx[1])), np.where(fr, 0, np.where(up, ty[0], ty[1]))
    # hall
    H = expose(resize(np.load(ROOMS / "hall.npy"), N, ch), 1.0)
    s = np.s_[4 * ch:5 * ch, :]
    c[s] = glass * 1.05 + .1 * H
    e[s] = H
    metal[s] = .3
    # multi-pane: 3 x 5 lights per cell, bars 5 cm
    for k in range(C):
        s = sl(5, k)
        fx, fy = (u * 3) % 1, (v * 5) % 1
        bar = np.minimum(np.minimum(fx, 1 - fx) * .5, np.minimum(fy, 1 - fy) * .55) < .032
        pane = np.floor(u * 3).astype(int), np.floor(v * 5).astype(int)
        t = R.random((3, 5))[pane]
        room = H[:, k * cw:(k + 1) * cw]
        c[s] = np.where(bar[..., None], np.array([.07, .075, .07]), glass * (.75 + .6 * t[..., None]) + .1 * room)
        e[s] = np.where(bar[..., None], 0, room * (.75 + .35 * t[..., None]))
        metal[s], rough[s] = np.where(bar, 0, .3), np.where(bar, .5, .05)
        h[s] = np.where(bar, .03, 0)
        a, b = R.normal(0, 1.6, (3, 5)), R.normal(0, 1.6, (3, 5))
        nx[s], ny[s] = np.where(bar, 0, a[pane]), np.where(bar, 0, b[pane])
    # stained glass: cells of leaded glass; seen from outside by day it is nearly black, lit from inside at night
    for a, b, pal in ((0, 8, [(.05, .1, .6), (.04, .2, .55), (.55, .04, .05), (.1, .35, .5), (.7, .45, .08), (.08, .35, .12)]),
                      (8, 16, [(.75, .3, .05), (.6, .08, .04), (.05, .25, .6), (.1, .45, .3), (.75, .6, .15), (.2, .1, .45)])):
        w = (b - a) * cw
        P = R.random((900, 2)) * (w, ch)
        P3 = np.concatenate([P + (o, 0) for o in (-w, 0, w)])
        from scipy.spatial import cKDTree
        Y2, X2 = np.mgrid[0:ch, 0:w]
        d, i = cKDTree(P3 * (1, .7)).query(np.stack([X2, Y2 * .7], -1).reshape(-1, 2), k=2)
        d, i = d.reshape(ch, w, 2), i.reshape(ch, w, 2)[..., 0] % len(P)
        lead = np.clip((d[..., 1] - d[..., 0] - .7) / 1.2, 0, 1)
        col = np.array(pal)[R.integers(len(pal), size=len(P))] * R.uniform(.5, 1.2, (len(P), 1))
        # medallions
        z = (np.hypot(((X2 / 64) % 1 - .5) * 1, ((Y2 / 64) % 1 - .5)) < .36)
        col2 = np.array(pal)[R.integers(2, len(pal), size=len(P))] * R.uniform(.6, 1.3, (len(P), 1))
        g = np.where(z[..., None], col2[i], col[i])
        s = np.s_[6 * ch:7 * ch, a * cw:b * cw]
        c[s] = np.where(lead[..., None] > .5, g * .1 + .02, .035)
        e[s] = g * lead[..., None] * .8
        metal[s], rough[s] = .12 * lead, .5 - .35 * lead
        h[s] = (1 - lead) * .012
        t = R.normal(0, 3, (len(P), 2))
        nx[s], ny[s] = t[i, 0], t[i, 1]
    # doors and shop fronts, double cells: 2.4 m wide, 3 m high
    U, V = np.meshgrid((np.arange(cw * 2) + .5) / (cw * 2), (np.arange(ch) + .5) / ch)
    bx = lambda x0, x1, y0, y1: (U > x0) & (U < x1) & (V > y0) & (V < y1)
    for k in range(8):
        s = sl(7, k * 2, 2)
        room = H[:, (k * 300) % 1500:(k * 300) % 1500 + 2 * cw]
        day, em, hh = np.zeros((ch, 2 * cw, 3)), np.zeros((ch, 2 * cw, 3)), np.zeros((ch, 2 * cw))
        mt, rg = np.zeros((ch, 2 * cw)), np.full((ch, 2 * cw), .5)
        if k in (0, 1):
            col = np.array([.1, .065, .035]) if k == 0 else np.array([.16, .085, .04])
            day[:] = col
            if k == 1:
                day *= (.8 + .4 * noise(2 * cw, 1.6, 1, 8, 1, ch))[..., None]
            mt[:], rg[:] = (.75 if k == 0 else 0), (.42 if k == 0 else .5)
            for a in (0, .5):
                for y0, y1 in ((.05, .42), (.46, .62), (.66, .95)):
                    p = bx(a + .05, a + .45, y0, y1)
                    q = bx(a + .08, a + .42, y0 + .025, y1 - .025)
                    hh += np.where(p & ~q, -.02, 0) + np.where(q, -.008, 0)
                    if y0 < .1:
                        day = np.where(q[..., None], glass, day)
                        em = np.where(q[..., None], room * .8, em)
                        mt, rg = np.where(q, .3, mt), np.where(q, .05, rg)
            seam = abs(U - .5) < .004
            day = np.where(seam[..., None], .01, day)
        elif k in (2, 3, 4):
            day[:] = glass * 1.1
            day += .16 * room
            em = room * (1.5 if k < 4 else 1.1) + .05
            mt[:], rg[:] = .3, .05
            fr = np.zeros_like(U, bool)
            xs = {2: (0, 1), 3: (0, .33, .67, 1), 4: (0, .25, .5, .75, 1)}[k]
            for x in xs:
                fr |= abs(U - x) < .014
            for y in ({2: (0, .22, 1), 3: (0, .24, 1), 4: (0, .27, 1)}[k]):
                fr |= abs(V - y) < .013
            if k < 4:
                fr |= V > .86
            day = np.where(fr[..., None], np.array([.09, .09, .085]), day)
            em = np.where(fr[..., None], 0, em)
            mt, rg, hh = np.where(fr, .6, mt), np.where(fr, .4, rg), np.where(fr, .04, 0)
            if k == 4:
                for x in (.24, .26, .74, .76):
                    b = (abs(U - x) < .006) & (abs(V - .65) < .12)
                    day, mt = np.where(b[..., None], .6, day), np.where(b, 1, mt)
        elif k == 5:
            t = (V * 28) % 1
            day[:] = (.12 + .25 * t)[..., None]
            hh = t * .03
        elif k == 6:
            b = (np.minimum((U * 16) % 1, 1 - (U * 16) % 1) < .16) | (np.minimum((V * 20) % 1, 1 - (V * 20) % 1) < .16)
            day = np.where(b[..., None], np.array([.2, .16, .1]), .02)
            mt, hh = np.where(b, .7, 0), b * .03
        else:
            day[:] = .018
            rg[:] = .9
        c[s], e[s], metal[s], rough[s], h[s] = day, em, mt, rg, hh
    ao = 1 - .5 * np.clip((nd.maximum_filter(h, 9) - h) / .04, 0, 1)
    n = normal(blur(h, .6), 128 / 1.2 / 2 * .8)
    n[..., 0] += np.round(np.clip(nx, -4, 4)) / 255
    n[..., 1] += np.round(np.clip(ny, -4, 4)) / 255
    save("sash_windows", c, ao, rough, metal, n, e, nq=92)


def crown():
    """crown of the Salesforce Tower, wrapped once round it: perforated white panels; at night soft patches of light that move round it"""
    W, H = 1024, 256
    a = np.full((H, W, 3), .78, np.float32) * (1 - .1 * noise(W, 1.4, m=H)[..., None])
    rows, cs = 9, 128
    v, u = np.mgrid[0:H, 0:W]
    fv, fu = (v / H * rows) % 1, (u / W * cs) % 1
    seam = (fv < .07) | (fu < .1)
    hole = .72 + .28 * (((u + v) % 2) == 0)  # perforation: about half see-through, reads as grey
    a = np.where(seam[..., None], a, a * hole[..., None] * np.array([.80, .83, .86]))
    pick = R.uniform(.92, 1.06, (rows, cs))[(v * rows // H), (u * cs // W)]
    a *= pick[..., None]
    # picture: the LED work behind the panels shows slow low-resolution films; from the hills it reads as a few large soft patches of light
    # drifting round the crown (the engine moves the map along u), never as lines: big blurred shapes of warm white, pale blue, faint amber
    # over a dim ground, no seams and no perforation in the light, its brightest about 3 x its mean
    g = np.random.default_rng(11)
    e = np.zeros((H, W, 3), np.float32) + np.array([.035, .045, .07])
    du = lambda c: np.minimum(np.abs(u - c), W - np.abs(u - c))            # round the crown: the map is wrapped once
    pal = np.array([[1.0, .93, .82], [.72, .83, 1.0], [1.0, .78, .52], [.66, .9, .88], [.9, .9, .95]])
    for k in range(6):                                                     # broad clouds of light
        cu, cv = g.uniform(0, W), g.uniform(.25 * H, .8 * H)
        su, sv, am = g.uniform(40, 75), g.uniform(35, 65), g.uniform(.4, .8)
        e += am * pal[k % len(pal)] * np.exp(-.5 * ((du(cu) / su) ** 2 + ((v - cv) / sv) ** 2))[..., None]
    for k in range(7):                                                     # tall soft figures, as of people walking by close to the camera
        cu, cv = g.uniform(0, W), g.uniform(.4 * H, .62 * H)
        su, sv, am = g.uniform(14, 24), g.uniform(48, 70), g.uniform(.3, .55)
        e += am * pal[(k + 2) % len(pal)] * np.exp(-.5 * ((du(cu) / su) ** 2 + ((v - cv) / sv) ** 2))[..., None]
    e = nd.gaussian_filter(e, (6, 6, 0), mode=("nearest", "wrap", "nearest"))
    e *= (.55 + .45 * np.clip(np.sin(np.pi * v / H), 0, 1))[..., None]          # less near the crown's top and foot
    e = (e / e.max()) ** 1.5
    save("salesforce_crown", a, 1.0, np.where(seam, .35, .5), np.where(seam, .7, .35), normal(blur(np.where(seam, .03, 0), .7), 8), e)


ALL = dict(crown=crown, stone=stone, smooth=smooth, granite=granite, brick=brick, metal=metal, alu=alu, roof=roof, tower_windows=tower, sash_windows=sash)
if __name__ == "__main__":
    for k in sys.argv[1:] or ALL:
        ALL[k]()

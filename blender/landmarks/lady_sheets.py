"""Painted wood of the seven houses on Steiner Street, all of it drawn by the program.

  venv/bin/python blender/landmarks/lady_sheets.py [--look]
  -> tex/lady_{c,m,n}.webp   3.2 m wide, four strips that run on to the side: drop siding, fish-scale shingles, roof shingles, and carving (cells); tex/lady0_* the same, small
     tex/ladywood_{c,m,n}    painted wood, 1.6 m, for mouldings and posts
     tex/ladyglass_{c,m,n,e} curtains, blinds and leaded glass behind panes: the upper half lit, the lower half dark
  and $SF_SCRATCH/work/landmarks/lady.npz: the meshes of the carved cells, as reliefs.py makes them
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).parent))
from reliefs import Pad, mesh, WORK
import textures as TX
from textures import blur, enc, noise, normal, OUT

N, S = 2048, 640            # pixels, pixels per metre
STRIPS = dict(siding=(0, 512), scale=(512, 448), roof=(960, 448), carve=(1408, 640))      # first row and height
R = np.random.default_rng(23)
cos, sin = (lambda a: math.cos(math.radians(a))), (lambda a: math.sin(math.radians(a)))


def siding():
    """four boards of 0.2 m, a groove between them; paint that has been put on many times"""
    h = 512
    y, x = np.mgrid[0:h, 0:N].astype(np.float32)
    b = (y // 128).astype(int)
    t = (y % 128) / 128                         # 0 = top of the board
    H = .010 - .004 * np.clip((t - .82) / .18, 0, 1)
    H = np.where(t > .905, .010 - .009 * np.sin(np.clip((t - .905) / .075, 0, 1) * np.pi / 2) ** .6, H)    # the cove at the foot
    H = np.where(t < .022, .002 + .008 * t / .022, H)
    k, but = np.ones((h, N), np.float32), np.zeros((h, N), np.float32)
    for i in range(4):
        for q in sorted(R.uniform(0, N, 2)):    # butt joints
            d = np.abs((x - q + N / 2) % N - N / 2)
            m = (b == i) & (t > .02) & (t < .93)
            H = np.where(m & (d < 1.6), H - .0022, H)
            but = np.where(m, np.maximum(but, np.exp(-(d / 5) ** 2)), but)
            for z in (.2, .72):                 # nails under the paint
                for s in (-14, 14):
                    r2 = ((x - q - s + N / 2) % N - N / 2) ** 2 + (y - (i + z) * 128) ** 2
                    H += np.where(b == i, .0006 * np.exp(-r2 / 9), 0)
        k = np.where(b == i, 1 + R.uniform(-.035, .035), k)
    g = noise(N, 1.6, 4, .16, 1.6, h)           # grain runs along the board
    H += (g - .5) * .0004 + (noise(N, 2.8, 2, .5, 1, h) - .5) * .0012
    crack = np.clip((noise(N, 1.3, 8, .08, 2.2, h) - .93) / .07, 0, 1) * np.clip(noise(N, 2.4, 2, m=h) * 2.2 - 1.2, 0, 1)
    peel = np.clip((noise(N, 1.5, 6, .7, 1, h) + .5 * but + .30 * (t > .84) + .42 * (noise(N, 2.6, 1, 1, .7, h) - .5) - 1.13) / .05, 0, 1)
    H -= crack * .0012 + peel * .0007
    dust = np.clip(noise(N, 2.6, 1, 1, .4, h) - .35, 0, 1)
    ao = np.where(t > .9, 1 - .72 * np.sin(np.clip((t - .9) / .1, 0, 1) * np.pi) ** .8, 1) * np.where(t < .03, .72 + .28 * t / .03, 1)
    c = .775 * k * (1 + .05 * (g - .5)) * (1 - .10 * dust) * (1 - .35 * crack) * (.45 + .55 * ao)
    c = np.stack([c, c * (1 - .02 * dust), c * (1 - .06 * dust)], -1)
    wood = np.array([.46, .40, .33]) * (.7 + .6 * g)[..., None]
    c = c * (1 - .8 * peel[..., None]) + wood * .8 * peel[..., None]
    return H, c, ao, .52 + .12 * dust + .25 * peel + .05 * g


def scales():
    """fish-scale shingles, six rows"""
    h = 448
    rows, n = 6, 26
    w, e = N / n, h / rows
    y, x = np.mgrid[0:h, 0:N].astype(np.float32)
    H, c, ao = np.zeros((h, N), np.float32), np.ones((h, N), np.float32), np.ones((h, N), np.float32)
    for r in range(rows, -3, -1):               # row r hangs from its top over the one below it; its foot is round
        for i in range(-1, n + 1):
            cx, foot = (i + (.5 if r % 2 else 0) + .5) * w, (r + 1) * e + e * .55
            R_ = w * .485
            jx, jy, tone = (np.random.default_rng((r % rows) * 100 + i % n).uniform(-1, 1, 3))
            cx, foot = cx + jx * 1.2, foot + jy * 2.0
            x0, x1 = int(cx - w), int(cx + w)
            ix = np.arange(x0, x1) % N
            yy = np.arange(max(0, int(foot - 2.2 * e)), min(h, int(foot) + 2))
            if not len(yy):
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) - cx, yy - (foot - R_))
            ins = np.where(Y > 0, R_ - np.hypot(X, Y), R_ - np.abs(X))
            m = (ins > 0) & (Y > -1.6 * e)
            z = .0045 + .0075 * (1 + Y / (1.6 * e)).clip(0, 1.7) / 1.6
            z = z - .003 * np.clip(1 - ins / 4, 0, 1) ** 2
            sub = np.ix_(yy, ix)
            H[sub] = np.where(m, z, H[sub])     # the lowest row first, the next one over it
            c[sub] = np.where(m, 1 + .045 * tone, c[sub])
            ao[sub] = np.where(m, 1 - .30 * np.clip(1 - ins / 5, 0, 1), ao[sub])
    q = np.zeros_like(H)
    for s in (3, 7, 14):
        q += np.clip(blur(H, s) - H, 0, 1) * S / s
    ao = ao * np.clip(1 - .8 * q, .25, 1)
    g = noise(N, 1.6, 4, 1.4, .3, h)
    d = np.clip(noise(N, 2.4, 1, m=h) - .4, 0, 1)
    H += (g - .5) * .0010
    v = .80 * c * (1 + .05 * (g - .5)) * (1 - .12 * d) * (.38 + .62 * ao)
    return H, np.stack([v, v * (1 - .015 * d), v * (1 - .05 * d)], -1), ao, .55 + .12 * d + .04 * g


def shingles():
    """asphalt shingles with tabs of uneven width, five rows of 0.14 m"""
    h = 448
    rows = 5
    e = h / rows
    y, x = np.mgrid[0:h, 0:N].astype(np.float32)
    H, c, ao = np.zeros((h, N), np.float32), np.ones((h, N), np.float32), np.ones((h, N), np.float32)
    for r in range(rows):
        cuts, q = [], R.uniform(0, 40)
        while q < N - 60:
            cuts.append(q)
            q += R.uniform(70, 215)
        cuts = np.array(cuts)
        y0, y1 = int(round(r * e)), int(round((r + 1) * e))
        t = (np.arange(y0, y1) - r * e)[:, None] / e
        X = np.arange(N)
        i = (np.searchsorted(cuts, X, side="right") - 1) % len(cuts)
        up = (R.uniform(size=len(cuts)) < .52)[i]
        tone = R.normal(1, .13, len(cuts))[i]
        edge = np.min(np.abs((X[:, None] - cuts[None] + N / 2) % N - N / 2), 1)
        low = np.where(up, 1.0, .80)
        z = .003 + .007 * t + .003 * up
        z = np.where(t > low, .003, z)
        H[y0:y1] = z - .003 * np.clip(1 - edge / 2.5, 0, 1)
        c[y0:y1] = tone * (1 - .12 * np.clip(1 - t / .18, 0, 1))
        ao[y0:y1] = np.where(t > low, .72, 1) * (1 - .35 * np.clip(1 - edge / 3, 0, 1)) * (1 - .55 * np.exp(-(t / .07) ** 2))
    g = noise(N, .5, 60, m=h)
    b = noise(N, 2.5, 1, m=h)
    H += (g - .5) * .0016
    v = .72 * c * (.72 + .56 * g) * (.86 + .28 * b) * ao
    return H, np.stack([v * 1.01, v, v * .985], -1), ao, .90 - .04 * g


def cells():
    """carving, in metres; name -> (pad, triangles wanted, how dark the ground between it is)"""
    C = {}
    # 722: running scroll with a flower in each turn
    p = Pad(.46, .42, S)
    p.ring(.23, .20, .135, .135, .021, z=.004)
    p.rosette(.23, .20, .092, 6, .42, z=.004)
    p.stroke([(.0, .355), (.10, .352), (.20, .345), (.30, .30), (.36, .22)], .017, .022, z=.004)
    p.stroke([(.46, .355), (.40, .345), (.36, .30), (.355, .22)], .017, .016, z=.004)
    p.stroke([(.0, .045), (.08, .05), (.12, .09)], .013, .009, z=.003)
    p.stroke([(.46, .045), (.37, .05), (.33, .09)], .013, .009, z=.003)
    for x, y, a, L in ((.40, .33, 250, .13), (.06, .34, 292, .13), (.03, .05, 62, .11), (.43, .05, 118, .11)):
        p.leaf(x, y, a, L, .065, rz=.4, lobes=3, z=.003)
    C["la_scroll"] = (p.soft(.7), 100, .16)
    # 722: garland tied up at both ends with ribbons
    p = Pad(.95, .34, S)
    for i in range(27):
        t = i / 26
        x, y = .10 + .75 * t, .245 - .150 * math.sin(math.pi * t) ** .85
        r = .022 + .018 * math.sin(math.pi * t)
        for s, q in ((0, 1), (-1, .75), (1, .75)):
            p.ell(x + R.uniform(-.004, .004), y + s * r * .75, r * .72 * q, r * .62 * q, r * .95 * q, R.uniform(0, 180), z=.004)
    for x0, d in ((.085, -1), (.865, 1)):
        p.rosette(x0, .26, .040, 6, .5, z=.006)
        for a, L in ((270, .20), (270 + 22 * d, .17)):
            p.leaf(x0, .235, a, L, .045, rz=.4, lobes=4, z=.003, curl=-14 * d)
        for a in (55, 125): p.leaf(x0, .27, a, .075, .045, rz=.4, lobes=2, z=.003)
    C["la_swag"] = (p.soft(.7), 230, .16)
    # fan in the corner under a cornice: rays from the upper left corner, a scalloped edge
    p = Pad(.62, .50, S)
    n = 7
    Y, X = (np.mgrid[0:p.H, 0:p.W] + .5) / S
    dx, dy = X / .60, (.50 - Y) / .47
    a, rr = np.degrees(np.arctan2(dy, dx)), np.hypot(dx, dy)
    f = (a / 90 * n) % 1
    edge = 1.0 - .055 * (1 - np.sin(f * np.pi)) - .02
    ray = .010 + .020 * np.sin(np.clip(f, 0, 1) * np.pi) ** .7 * np.clip(rr / .5, .3, 1)
    p.a = np.where((rr < edge) & (rr > .17), ray, 0).astype(np.float32)
    p.a = np.where((rr < edge) & (rr > edge - .05), .034, p.a)
    p.a = np.where(rr <= .17, .040 * np.sqrt(np.clip(1 - (rr / .19) ** 2, 0, 1)) + .008, p.a).astype(np.float32)
    C["la_fan"] = (p.soft(.6), 260, .55)
    # 718: arcs that hang from beads
    p = Pad(.80, .26, S)
    for i in range(4):
        x = .10 + .20 * i
        p.ring(x, .20, .082, .115, .010, z=.004, a0=180, a1=360)
        p.ring(x, .20, .050, .070, .007, z=.004, a0=180, a1=360)
        p.ell(x, .175, .018, .022, .018, z=.004)
        p.ell(x - .10, .205, .017, .017, .016, z=.004); p.ell(x - .10, .06, .011, .024, .012, z=.004)
    p.ell(.80, .205, .017, .017, .016, z=.004); p.ell(.80, .06, .011, .024, .012, z=.004)
    p.stroke([(0, .235), (.80, .235)], .010, z=.004)
    C["la_arc"] = (p.soft(.6), 300, .30)
    # 714: a thin garland with a bow
    p = Pad(.90, .26, S)
    for q in (0, 1):
        g = lambda x: x if not q else .90 - x
        P = [(g(.45 - .43 * t), .19 - .10 * math.sin(math.pi * t) + .02 * t) for t in np.linspace(0, 1, 14)]
        p.stroke(P, .009, .007, z=.004)
        for j, (x, y) in enumerate(P[1:-1]):
            p.leaf(x, y, (200 if not q else 340) + (38 if j % 2 else -38), .058, .034, rz=.4, lobes=2, z=.003)
        p.stroke([(g(.45), .20), (g(.40), .235), (g(.375), .205), (g(.45), .19)], .010, .006, z=.005)
        p.stroke([(g(.44), .19), (g(.415), .13), (g(.42), .08)], .009, .005, z=.004)
        p.rosette(g(.015), .20, .030, 6, .5, z=.005)
    p.ell(.45, .20, .018, .020, .020, z=.006)
    C["la_gar"] = (p.soft(.6), 380, .55)
    # 712 and 720: a wave of leaves
    p = Pad(.45, .22, S)
    P = [(.45 * t, .11 + .050 * math.sin(2 * math.pi * t)) for t in np.linspace(0, 1, 23)]
    p.stroke(P, .010, .010, z=.004)
    for x, g in ((.115, 1), (.335, -1)):
        p.spiral(x, .11 - g * .018, .046, 1.25, 90 * g, 1, .012, .007, z=.004)
        for t, a, L in ((-.10, 70, .075), (.02, 78, .060), (.10, 100, .055)):
            y = .11 + .050 * math.sin(2 * math.pi * (x + t) / .45)
            p.leaf(x + t, y, g * a, L * .85, .042, rz=.4, lobes=3, z=.003)
    C["la_vine"] = (p.soft(.6), 340, .35)
    # 712: scrolls in the triangles beside the window of the gable
    p = Pad(.56, .52, S)
    p.spiral(.17, .15, .115, 1.7, 40, 1, .020, .009, z=.004)
    p.spiral(.385, .125, .085, 1.5, 120, -1, .017, .008, z=.004)
    p.spiral(.145, .335, .070, 1.4, 300, 1, .014, .007, z=.004)
    for x, y, a, L in ((.28, .10, 95, .17), (.26, .24, 120, .14), (.10, .26, 80, .12), (.13, .40, 88, .10), (.46, .08, 20, .08), (.05, .06, 200, .05), (.28, .05, 270, .04)):
        p.leaf(x, y, a, L, .075, rz=.4, lobes=4, z=.003)
    Y, X = (np.mgrid[0:p.H, 0:p.W] + .5) / S
    p.a = np.where(X / .55 + Y / .51 < 1.0, p.a, 0).astype(np.float32)
    C["la_tri"] = (p.soft(.6), 420, .30)
    # leaves of a capital
    p = Pad(.32, .26, S)
    for x, L in ((.045, .19), (.16, .22), (.275, .19)): p.leaf(x, .015, 90, L, .10, rz=.5, lobes=5, z=.006)
    for x in (.10, .22): p.leaf(x, .015, 90, .13, .075, rz=.5, lobes=4, z=.012)
    for q in (0, 1):
        g = lambda x: x if not q else .32 - x
        p.spiral(g(.055), .205, .040, 1.3, 90, 1 - 2 * q, .011, .006, z=.012)
    C["la_cap"] = (p.soft(.6), 72, .45)
    p = Pad(.17, .17, S)
    p.rosette(.085, .085, .078, 8, .32, z=.004)
    C["la_ros"] = (p.soft(.5), 90, .5)
    # half a sun, 710
    p = Pad(.92, .46, S)
    Y, X = (np.mgrid[0:p.H, 0:p.W] + .5) / S
    a, rr = np.degrees(np.arctan2(Y, X - .46)), np.hypot(X - .46, Y) / .455
    f = (a / 180 * 11) % 1
    p.a = np.where((rr < .98 - .05 * (1 - np.sin(f * np.pi))) & (rr > .24), .008 + .018 * np.sin(f * np.pi) ** .7 * np.clip(rr / .6, .3, 1), 0).astype(np.float32)
    p.a = np.where(rr <= .24, .03 * np.sqrt(np.clip(1 - (rr / .26) ** 2, 0, 1)) + .008, p.a).astype(np.float32)
    C["la_sun"] = (p.soft(.6), 300, .5)
    return C


def lady():
    H = np.zeros((N, N), np.float32)
    c, ao, ro = np.ones((N, N, 3), np.float32) * .7, np.ones((N, N), np.float32), np.full((N, N), .6, np.float32)
    nr = np.zeros((N, N, 3), np.float32)
    nr[..., 2] = 1
    for k, f in (("siding", siding), ("scale", scales), ("roof", shingles)):
        y, h = STRIPS[k]
        q = f()
        c[y:y + h], ao[y:y + h], ro[y:y + h] = q[1], q[2], q[3]
        nr[y:y + h] = normal(q[0], S / 2) * 2 - 1
        print(k, "mean", q[1].mean().round(3))
    C, data = cells(), {}
    x, y, hh = 0, STRIPS["carve"][0] + 4, 0
    order = ("la_tri", "la_fan", "la_sun", "la_scroll", "la_cap", "la_ros", "la_swag", "la_arc", "la_gar", "la_vine")       # shelves that fit
    assert set(order) == set(C)
    for n in order:
        p, want, dark = C[n]
        if x + p.W + 6 > N or n == "la_swag":
            x, y, hh = 0, y + hh + 6, 0
        assert y + p.H <= N, (n, y, p.H)
        q = np.pad(p.a, 3) * S
        dx, dy = nd.sobel(q, 1) / 8, nd.sobel(q, 0) / 8
        k = np.stack([-dx, -dy, np.ones_like(q)], -1)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        o = np.ones_like(q)
        for s in (2, 5, 12):
            o -= np.clip((nd.gaussian_filter(q, s) - q) / (s * 1.5), 0, 1) * .45
        o = np.clip(o, .15, 1)[3:-3, 3:-3][::-1]
        body = nd.gaussian_filter((p.a > .003).astype(np.float32), .8)[::-1]
        v = .76 * (.35 + .65 * o ** 1.3) * (dark + (1 - dark) * body)
        s = np.s_[y:y + p.H, x:x + p.W]
        nr[s], ao[s], c[s] = k[3:-3, 3:-3][::-1], o, np.stack([v, v * .99, v * .965], -1)
        g, f = mesh(p, want)
        vy = N - y - p.H
        data[n + "_v"], data[n + "_f"] = g, f
        data[n + "_u"] = np.column_stack([(x + g[:, 0] * S) / N, (vy + g[:, 1] * S) / N]).astype(np.float32)
        data[n + "_s"] = np.array([p.w, p.h, 0], np.float32)
        print(n, len(f), "triangles at", x, y)
        x += p.W + 6
        hh = max(hh, p.H)
    np.savez(WORK / "lady.npz", **data)
    TX.save("lady", c, ao, ro, 0, nr * .5 + .5, q=80, nq=84)
    for k, n, q in (("c", 768, 58), ("m", 256, 60), ("n", 512, 60)):
        im = Image.open(OUT / f"lady_{k}.webp").convert("RGB").resize((n, n), Image.BOX)
        im.save(OUT / f"lady0_{k}.webp", quality=q, method=6)
        print("lady0", k, (OUT / f"lady0_{k}.webp").stat().st_size // 1024, "kB")


def wood(n=1024):
    """oil paint on wood, the grain along u"""
    g = noise(n, 1.7, 5, .10, 1.8)
    b = noise(n, 1.4, 30, .06, 1.2)                             # the brush
    d = np.clip(noise(n, 2.6, 1) - .4, 0, 1)
    crack = np.clip((noise(n, 1.2, 10, .06, 2.4) - .94) / .06, 0, 1) * np.clip(noise(n, 2.4, 2) * 2 - 1.1, 0, 1)
    peel = np.clip((noise(n, 1.5, 8, .6, 1) + .30 * (noise(n, 2.6, 1) - .5) - 1.06) / .03, 0, 1)
    H = (g - .5) * .0007 + (b - .5) * .0005 - crack * .0010 - peel * .0006
    v = .77 * (1 + .05 * (g - .5)) * (1 - .11 * d) * (1 - .35 * crack)
    c = np.stack([v, v * (1 - .015 * d), v * (1 - .055 * d)], -1) * (1 - .55 * peel[..., None]) + np.array([.45, .39, .32]) * .55 * peel[..., None]
    TX.save("ladywood", c, 1 - .4 * crack, .47 + .10 * d + .06 * (1 - b) + .3 * peel, 0, normal(H, n / 1.6 / 2), q=76, nq=82)


def glass():
    """what hangs behind the panes. Cells of 204 x 430 px (0.95 x 2.0 m), ten in a row. Upper row, lit in different ways: lace with a lamp behind one side, with a dim one at the back, with the
    light of the hall only; voile with a lamp, from the hall; a half curtain; brown louvres; off-white slats; slats half up; a roller blind. Lower row, dark: lace, voile, a half curtain, brown
    louvres, walnut louvres, off-white slats, slats half up, a roller blind, cream lace, linen drawn shut. Between them six leaded lights 341 x 72, three lit and three dark"""
    A = np.zeros((1024, 2048, 3), np.float32)
    E, W = np.zeros_like(A), np.zeros((1024, 2048), np.float32)
    w, h = 204, 430
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / w, y / h                                          # v = 0 at the top
    folds = lambda n, k=.5, s=0: .5 + .5 * np.sin((u * n + .25 * np.sin(v * 2.4 + s) + s) * 2 * np.pi + k * np.sin(u * n * 7 + s))
    dark = np.array([.020, .019, .020])
    white = np.array([.78, .76, .70])
    warm, dim, cool = np.array([1.0, .66, .34]), np.array([1.0, .60, .28]), np.array([1.0, .74, .48])
    glow = lambda cx, cy, r: np.exp(-(((u - cx) * .95) ** 2 + ((v - cy) * 2.0) ** 2) / (2 * r * r))
    lamp = lambda cx=.12, cy=.56: .07 + .80 * glow(cx, cy, .34) + .16 * glow(cx, cy, .9)      # a shaded lamp close behind the cloth
    back = .11 + .12 * glow(.6, .35, .8)                                                      # one far back in the room
    hall = .035 + .10 * np.clip(1 - np.abs(u - .74) / .22, 0, 1) ** .6 * (.6 + .4 * v)        # an open door behind

    def put(i, col, em=None, row=0):
        s = np.s_[row * 512 + 4:row * 512 + 4 + h, i * w + 2:(i + 1) * w - 2]
        for T, q in ((A, col), (E, em)):
            if q is not None:
                T[s] = np.broadcast_to(q, (h, w, 3))[:, 2:-2]
    # lace
    f = folds(9)
    pat = np.zeros((h, w), np.float32)
    for q in range(3):
        for j in range(12):
            cx, cy = w * (.18 + .32 * q) + 9 * math.sin(j * 1.3), 20 + j * 36
            r = np.hypot((x - cx) / 13, (y - cy) / 15)
            a = np.arctan2(y - cy, x - cx)
            pat = np.maximum(pat, (r < .55 + .4 * np.abs(np.cos(2.5 * a + j))) * 1.0)
            pat = np.maximum(pat, (np.abs(x - cx - 6 * np.sin((y - cy) / 6)) < 1.6) * .8)
    pat = np.maximum(pat, (v > .93) * (.5 + .5 * np.sin(u * 60 * np.pi) > .3))
    net = .60 + .10 * ((x % 4 < 2) ^ (y % 4 < 2))
    o = np.clip(net + .35 * nd.gaussian_filter(pat, .8), 0, 1)
    k = (.62 + .38 * f) * o
    c = white * k[..., None] * .82
    thru = (.30 + .70 * f ** 1.5) * (1.30 - .62 * o)              # the folds stand one behind the other: dark where the cloth is double
    for i, (l, t) in enumerate(((lamp(), warm), (back, dim), (hall, cool))):
        put(i, c, t * (l * thru)[..., None])
    put(0, c, None, 1)
    put(8, c * np.array([.96, .84, .64]), None, 1)
    # voile, drawn aside to the left and right
    q = .5 - np.abs(u - .5)
    op = q > .16 + .20 * np.sin(np.clip(v * 1.15, 0, 1) * np.pi / 2) ** 2
    f = folds(13, .3, 1.7)
    c = np.where(op[..., None], dark, white * (.55 + .45 * f)[..., None] * .86)
    room = .10 + .34 * glow(.42, .60, .30) + .12 * (v < .18)      # what one sees between them: a lamp on a table, the wall over it
    put(3, c, np.where(op[..., None], warm * room[..., None], warm * (lamp(.5, .6) * .55 * (.25 + .75 * f))[..., None]))
    put(4, c, np.where(op[..., None], cool * (hall * 1.3)[..., None], cool * (hall * .8 * (.4 + .6 * f))[..., None]))
    put(1, c, None, 1)
    # half curtain
    f = folds(11, .5, .4)
    t = v < .46
    rod = np.abs(v - .462) < .006
    c = np.where(rod[..., None], np.array([.35, .26, .12]), np.where(t[..., None], dark, white * ((.6 + .4 * f))[..., None] * .88))
    put(5, c, np.where(rod[..., None], 0, np.where(t[..., None], warm * (.16 + .42 * glow(.7, .12, .4))[..., None], warm * ((.10 + .22 * glow(.7, .3, .5)) * (.35 + .65 * f))[..., None])))
    put(2, c, None, 1)

    def slats(colour, n, lit, up=1.0, frame=True):
        """a blind of slats, or louvres in a frame; up: how far down it hangs"""
        s = (y % n) / n
        st = ((np.abs(u - .5) < .035) | (u < .05) | (u > .95) | (v < .03) | (v > .97) | (np.abs(v - .52) < .02)) if frame else (v < .035) | (np.abs(v - up) < .012) | (np.abs(np.abs(u - .5) - .3) < .006)
        kk = np.where(st, .9, .35 + .65 * np.clip(1.25 - s, 0, 1)) * (.88 + .24 * noise(w, 1.6, 2, .3, 1, h))
        open_ = v > up + .012
        c = np.where(open_[..., None], dark, np.array(colour) * kk[..., None])
        room = .07 + .30 * glow(.3, .85, .4)
        e = np.where(open_[..., None], warm * room[..., None], np.where(st[..., None], 0, warm * (lit * (.10 * (s <= .80) + (s > .80) * .9))[..., None]))
        return c, e
    c, e = slats([.245, .175, .10], 14, .16 + .40 * glow(.8, .5, .5))
    put(6, c, e)
    put(3, c, None, 1)
    put(4, slats([.125, .082, .048], 14, back)[0], None, 1)
    c, e = slats([.70, .67, .58], 9, back * 1.4, 1.1, False)
    put(7, c, e * np.array([1, .95, .85]))
    put(5, c, None, 1)
    c, e = slats([.30, .225, .14], 9, back * 1.6, .50, False)
    put(8, c, e)
    put(6, c, None, 1)
    # roller blind
    t = v < .58
    kk = .86 + .06 * noise(w, 2.2, 1, m=h) - .5 * (np.abs(v - .575) < .010)
    c = np.where(t[..., None], np.array([.74, .69, .56]) * kk[..., None], dark)
    put(9, c, np.where(t[..., None], dim * (back * .8)[..., None], warm * (.10 + .40 * glow(.65, .8, .3))[..., None]))
    put(7, c, None, 1)
    # linen, shut
    f = folds(6, .25, .9)
    put(9, np.array([.47, .42, .33]) * (.45 + .55 * f)[..., None], None, 1)
    # leaded lights
    k = 4
    for i in range(3):
        ww, hh = 341, 72
        Y, X = np.mgrid[0:hh * k, 0:ww * k].astype(np.float32) / k
        cx, cy = ww / 2, hh / 2
        col = np.ones((hh * k, ww * k, 3), np.float32) * (np.array([.60, .56, .42]) if i != 1 else np.array([.34, .46, .40]))
        lead = np.zeros((hh * k, ww * k), bool)
        dX = np.abs(X - cx)
        for r0, r1, cc in ((0, 15, (.75, .20, .10)), (15, 25, (.20, .32, .62))):
            r = np.hypot((X - cx) / 1.25, Y - cy)
            m = (r >= r0) & (r < r1)
            col[m] = cc
            lead |= np.abs(r - r1) < 1.1
        th = np.arctan2(Y - cy, (X - cx) / 1.25)
        lead |= (np.hypot((X - cx) / 1.25, Y - cy) < 25) & (np.abs(np.sin(th * (4 if i else 3))) * np.hypot(X - cx, Y - cy) < 1.0)
        for n_, (ax, rad, cc) in enumerate(((62, 21, (.24, .46, .22)), (108, 17, (.70, .52, .14)), (142, 12, (.55, .16, .14)))):
            r = np.hypot(dX - ax, (Y - cy) * (1 + .15 * n_))
            m = r < rad
            col[m] = cc
            lead |= np.abs(r - rad) < 1.1
            r2 = np.hypot(dX - ax + rad * .35, Y - cy + (rad * .35 if i else 0))
            lead |= np.abs(r2 - rad * .5) < .9
        wave = cy + (15 if i != 2 else 8) * np.sin(dX / 19 + i)
        lead |= (np.abs(Y - wave) < 1.0) & (dX > 26)
        lead |= (np.abs(Y - (hh - wave)) < 1.0) & (dX > 26)
        lead |= (np.minimum(X, ww - X) < 5) & (np.minimum(X, ww - X) > 3.6) | (np.abs(np.minimum(Y, hh - Y) - 7) < .8)
        col *= (.85 + .3 * noise(ww * k, 1.4, 3, m=hh * k))[..., None]
        col[lead] = .035
        a = np.stack([np.asarray(Image.fromarray(col[..., j]).resize((ww, hh), Image.BOX)) for j in range(3)], -1)
        le = np.asarray(Image.fromarray(lead.astype(np.float32)).resize((ww, hh), Image.BOX))
        for j in (0, 3):
            s_ = np.s_[438:438 + hh, (i + j) * ww:(i + j + 1) * ww]
            A[s_] = a * .55
            E[s_] = 0 if j else a * (1 - le)[..., None] * np.array([1.0, .74, .46]) * .55
            W[s_] = le
    TX.save("ladyglass", A, 1, .06 + .3 * W, 0, np.broadcast_to(np.array([.5, .5, 1.0], np.float32), (64, 64, 3)), E, q=66, nq=60)
    im = Image.open(OUT / "ladyglass_m.webp").resize((512, 256), Image.BOX)
    im.save(OUT / "ladyglass_m.webp", quality=60)
    for k, q in (("c", 62), ("m", 60), ("n", 60), ("e", 62)):      # for the middle form, which the first picture loads
        im = Image.open(OUT / f"ladyglass_{k}.webp")
        im.resize((max(64, im.width // 2), max(64, im.height // 2)), Image.BOX).save(OUT / f"ladyglass0_{k}.webp", quality=q, method=6)
    print("ladyglass", [(k, (OUT / f"ladyglass_{k}.webp").stat().st_size // 1024) for k in "cmne"])


if __name__ == "__main__":
    lady()
    wood()
    glass()
    if "--look" in sys.argv:
        ims = []
        for s in ("lady", "ladywood"):
            n = np.asarray(Image.open(OUT / f"{s}_n.webp"), float) / 127.5 - 1
            c = np.asarray(Image.open(OUT / f"{s}_c.webp"), float) / 255
            l = np.array([-.45, .66, .6])
            ims.append(Image.fromarray((np.clip(c * (np.clip((n * l).sum(-1), 0, 1)[..., None] * .95 + .12), 0, 1) * 255).astype(np.uint8)).resize((1300, 1300) if s == "lady" else (650, 650), Image.LANCZOS))
        t = Image.new("RGB", (1950, 1300))
        t.paste(ims[0], (0, 0))
        t.paste(ims[1], (1300, 0))
        t.paste(Image.open(OUT / "ladyglass_c.webp").crop((0, 0, 2048, 512)).resize((1300, 325)), (0, 650))
        t.paste(Image.open(OUT / "ladyglass_e.webp").crop((0, 0, 2048, 512)).resize((1300, 325)), (0, 975))
        t.save(WORK / "sheets/lady.png")

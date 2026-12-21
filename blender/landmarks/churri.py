"""Cast ornament of the Mission Dolores Basilica (1918, after the churches of Mexico): shields in rolled frames, foliage, shells, strips of blocks and masks.
Drawn like the carving in reliefs.py, which puts the cells on its sheet `mission` (reliefs.py --mission). Metres, 0 = the wall."""
import math

import numpy as np

LR = (-1, 1)


def shell(p, x, y, w, h, z=.02, n=9, k=1.0):
    for i in range(n):
        a = math.radians(90 + (i - (n - 1) / 2) * 164 / (n - 1))
        p.stroke([(x, y), (x + math.cos(a) * w / 2, y + math.sin(a) * h)], w * .02, w * .066 * k, z=z, z1=z + .03)
    p.ell(x, y, w * .13, w * .10, .08, z=z)


def shield(p, x, y, w, h, z=.05):
    """field in a rolled frame, curled at its corners"""
    p.ell(x, y + h * .06, w * .30, h * .30, z * 1.5, p=2.6)
    p.ell(x, y - h * .16, w * .22, h * .26, z * 1.4)
    for q in LR:
        p.stroke([(x, y + h * .40), (x + q * w * .20, y + h * .36), (x + q * w * .36, y + h * .30), (x + q * w * .32, y + h * .05), (x + q * w * .34, y - h * .12), (x + q * w * .20, y - h * .32), (x, y - h * .45)], w * .040, w * .034, z=z)
        p.spiral(x + q * w * .40, y + h * .30, w * .105, 1.35, 90 + q * 10, -q, w * .040, w * .018, z=z)
        p.spiral(x + q * w * .38, y - h * .22, w * .090, 1.3, 270 - q * 10, q, w * .036, w * .016, z=z * .9)
        p.spiral(x + q * w * .15, y + h * .45, w * .080, 1.25, 180 if q < 0 else 0, q, w * .034, w * .016, z=z)
        p.leaf(x + q * w * .30, y - h * .02, 90 - q * 78, w * .20, w * .10, z=z * .5)


def foliage(p, r, x, y, a, L, w, d=1, z=.01, n=3):
    """a branch that winds: scrolls to both sides with leaves in them"""
    t = math.radians(a)
    px, py = x, y
    pts = [(px, py)]
    for i in range(n):
        s = d * (1 if i % 2 == 0 else -1)
        k = L / n
        t2 = t + s * .5
        qx, qy = px + math.cos(t2) * k, py + math.sin(t2) * k
        pts += [((px + qx) / 2 + math.cos(t + s * 1.57) * w * .10, (py + qy) / 2 + math.sin(t + s * 1.57) * w * .10), (qx, qy)]
        cx, cy = (px + qx) / 2 - math.cos(t + s * 1.57) * w * .20, (py + qy) / 2 - math.sin(t + s * 1.57) * w * .20
        q = w * (.24 - .03 * i)
        p.spiral(cx, cy, q, 1.25, math.degrees(t) + s * 60, -s, q * .24, q * .10, z=z + .015)
        p.rosette(cx, cy, q * .42, 6, .5, z=z + .01)
        p.leaf(qx, qy, math.degrees(t) + s * 95, w * .36, w * .17, z=z, curl=-s * 40)
        p.leaf(px + math.cos(t) * k * .4, py + math.sin(t) * k * .4, math.degrees(t) - s * 80, w * .26, w * .13, z=z, curl=s * 30)
        px, py = qx, qy
    p.stroke(pts, w * .055, w * .03, z=z + .02)


def saint(p, x, y, s):
    """a friar: habit in long folds, cord, hood, a book held to the breast"""
    r = np.random.default_rng(4)
    p.ell(x, y + .36 * s, .150 * s, .38 * s, .12 * s, p=2.6)
    p.ell(x, y + .62 * s, .135 * s, .20 * s, .125 * s, p=2.4)
    p.ell(x, y + .745 * s, .125 * s, .055 * s, .11 * s)
    for i in range(13):
        u = (i - 6) / 6
        b = r.uniform(-.008, .008)
        p.stroke([(x + u * .100 * s, y + .52 * s), (x + (u * .125 + b) * s, y + .26 * s), (x + (u * .160 + b) * s, y + .02 * s)], .010 * s, .016 * s, z=(.085 - .045 * u * u) * s, z1=(.078 - .05 * u * u) * s)
    for q in LR:                                 # sleeves, wide at the wrist
        for k in range(5):
            t = k / 4
            p.stroke([(x + q * (.105 + .025 * t) * s, y + .735 * s), (x + q * (.135 + .035 * t) * s, y + (.62 - .03 * t) * s), (x + q * (.055 + .03 * t) * s, y + (.590 - .085 * t) * s)], .026 * s, .022 * s, z=(.075 - .015 * t) * s, z1=(.125 - .02 * (k % 2)) * s)
        p.ell(x + q * .035 * s, y + .580 * s, .026 * s, .020 * s, .03 * s, 0, .155 * s)
        p.ell(x + q * .050 * s, y + .015 * s, .036 * s, .020 * s, .05 * s, 0, .07 * s)
    p.rect(x - .050 * s, y + .560 * s, x + .045 * s, y + .655 * s, .150 * s, .012 * s)
    p.stroke([(x - .120 * s, y + .505 * s), (x, y + .490 * s), (x + .120 * s, y + .505 * s)], .013 * s, z=.115 * s)
    p.stroke([(x + .03 * s, y + .49 * s), (x + .04 * s, y + .33 * s), (x + .035 * s, y + .22 * s)], .009 * s, z=.120 * s, z1=.10 * s)
    p.ring(x, y + .775 * s, .085 * s, .038 * s, .024 * s, z=.075 * s)
    return y + .875 * s


def cells(Pad, face):
    r = np.random.default_rng(8)
    C = {}

    def done(name, p, soft, want):
        C[name] = (p.soft(soft), want, "mission")

    # shield under the balconies of the towers, over the window, in the gable
    p, m = Pad(2.0, 2.0, 268), 1.0
    shield(p, m, 1.04, 1.36, 1.50, .075)
    for q in LR:
        p.leaf(m + q * .52, .62, 270 + q * 48, .50, .24, z=.02)
        p.leaf(m + q * .60, 1.56, 90 - q * 62, .40, .20, z=.02)
        p.leaf(m + q * .22, .34, 270 + q * 30, .32, .16, z=.03)
    shell(p, m, 1.68, .56, .28, z=.05)
    p.leaf(m, .40, 270, .38, .20, z=.05)
    p.rosette(m, 1.10, .17, 8, .5, z=.10)
    done("md_cart", p, 1.04, 480)

    # strip of blocks, masks and leaves on the pilasters; one repeat
    p, m = Pad(.56, 2.30, 295), .28
    for y0, k in ((0, 0), (1.15, 1)):
        p.rect(m - .16, y0 + .03, m + .16, y0 + .16, .055, .02)
        p.rect(m - .22, y0 + .16, m + .22, y0 + .215, .075, .015)
        if k:
            face(p, m, y0 + .44, .27)
            for q in LR:
                p.leaf(m + q * .13, y0 + .30, 90 - q * 60, .20, .11, z=.02)
                p.leaf(m + q * .12, y0 + .54, 90 - q * 40, .20, .10, z=.02)
        else:
            p.ell(m, y0 + .44, .12, .17, .075, p=2.4)
            p.ring(m, y0 + .44, .155, .21, .024, z=.03)
            for q in LR:
                p.spiral(m + q * .165, y0 + .28, .06, 1.2, 270, q, .022, .010, z=.03)
                p.spiral(m + q * .165, y0 + .60, .06, 1.2, 90, -q, .022, .010, z=.03)
        p.rect(m - .22, y0 + .68, m + .22, y0 + .735, .070, .015)
        p.rect(m - .13, y0 + .735, m + .13, y0 + .80, .05, .015)
        for q in LR:
            p.leaf(m + q * .03, y0 + .82, 90 - q * 38, .30, .15, z=.02, curl=-q * 50)
        p.leaf(m, y0 + .80, 90, .34, .15, z=.035)
    done("md_strip", p, 0.91, 230)

    # over the side doors: a cherub in a shield between branches, rolls along the slope of the hood
    p, m = Pad(3.0, 2.0, 268), 1.5
    shield(p, m, .86, 1.02, 1.36, .075)
    face(p, m, 1.02, .36)
    for q in LR:
        p.leaf(m + q * .13, .82, 90 - q * 62, .26, .15, z=.09, curl=q * 40)
        p.stroke([(m + q * 1.44, .12), (m + q * 1.40, .50), (m + q * 1.05, .74), (m + q * .82, 1.02), (m + q * .66, 1.42)], .075, .085, z=.05)
        p.spiral(m + q * .60, 1.42, .16, 1.4, 270, -q, .065, .03, z=.07)
        foliage(p, r, m + q * 1.30, .16, 90 + q * 38, .85, .52, q, n=2)
        p.leaf(m + q * .62, .14, 90 - q * 40, .42, .22, z=.02)
    p.rect(m - .30, 1.60, m + .30, 1.72, .12, .03)
    p.rect(m - .24, 1.38, m + .24, 1.60, .09, .03)
    shell(p, m, 1.70, .62, .24, z=.09, n=7)
    done("md_side", p, 1.04, 760)

    # upright panel with an oval, between the strips of the gable
    p, m = Pad(.80, 1.60, 295), .40
    p.ring(m, .84, .15, .24, .026, z=.02)
    p.ell(m, .84, .12, .20, .035, p=2.6)
    for q in LR:
        for s in LR:
            p.spiral(m + q * .19, .84 + s * .40, .125, 1.35, 90 if s < 0 else 270, q * s, .034, .015, z=.015)
            p.leaf(m + q * .06, .84 + s * .52, 90 * s - q * s * 40, .30, .15)
            p.leaf(m + q * .30, .84 + s * .16, 90 - q * 70 if s > 0 else 270 + q * 70, .22, .12)
    p.leaf(m, 1.26, 90, .30, .15, z=.02)
    p.leaf(m, .42, 270, .32, .15, z=.02)
    done("md_panel", p, 0.91, 280)

    # bowl of the balcony under a niche, a shield on it
    p, m = Pad(1.30, 1.40, 295), .65
    p.rect(.03, 1.26, 1.27, 1.40, .15, .02)
    for i in range(15):
        p.ell(.08 + i * .0815, 1.20, .036, .050, .12)
    p.ell(m, 1.02, .60, .62, .13, p=2.6)
    p.a[:int(.42 * p.s)] = 0
    shield(p, m, .72, .74, .84, .10)
    for q in LR:
        p.leaf(m + q * .38, .60, 270 + q * 40, .44, .22, z=.03, curl=-q * 50)
        p.leaf(m + q * .16, .34, 270 + q * 24, .26, .14, z=.03)
        p.spiral(m + q * .50, .92, .12, 1.3, 90, -q, .034, .015, z=.10)
    p.leaf(m, .34, 270, .30, .16, z=.05)
    done("md_apron", p, 1.04, 480)

    # panel with a shield under a lower niche
    p, m = Pad(1.05, 1.05, 295), .525
    shield(p, m, .56, .70, .84, .05)
    for q in LR:
        p.leaf(m + q * .30, .30, 90 - q * 66, .30, .15)
        p.leaf(m + q * .32, .86, 270 + q * 66, .28, .14)
    done("md_low", p, 0.91, 280)

    # open crest over the first storey: a pierced wheel between scrolls
    p, m = Pad(1.80, 1.60, 268), .90
    p.rect(.02, 0, 1.78, .12, .12, .02)
    p.ring(m, .84, .43, .43, .075, z=.05)
    p.ring(m, .84, .55, .55, .040, z=.03)
    for i in range(4):
        a = math.radians(45 + 90 * i)
        p.ring(m + math.cos(a) * .20, .84 + math.sin(a) * .20, .135, .135, .045, z=.05)
    p.rosette(m, .84, .13, 8, .5, z=.05)
    for q in LR:
        p.spiral(m + q * .66, .34, .20, 1.5, 90, -q, .060, .026, z=.04)
        p.leaf(m + q * .60, .62, 90 - q * 24, .42, .22, z=.02, curl=-q * 40)
        p.stroke([(m + q * .86, .10), (m + q * .84, .40), (m + q * .62, .92), (m + q * .42, 1.30), (m, 1.42)], .06, .06, z=.04)
        p.leaf(m + q * .30, .24, 90 - q * 70, .26, .14, z=.03)
    p.ell(m, .84, .30, .30, .015, p=4)
    shell(p, m, 1.36, .40, .22, z=.05, n=7)
    done("md_crest", p, 1.04, 480)

    p = Pad(1.05, .56, 295)
    shell(p, .525, .05, 1.0, .46, z=.0, n=11, k=.92)
    done("md_shell", p, 0.91, 150)

    # running frieze; one repeat
    p = Pad(1.20, .36, 295)
    for i, q in enumerate(LR):
        x = .30 + .60 * i
        p.stroke([(x - .31, .18), (x - .15, .18 - q * .11), (x, .18 - q * .13), (x + .15, .18 - q * .09), (x + .31, .18)], .022, z=.02)
        p.spiral(x, .18 + q * .02, .115, 1.4, 270 if q > 0 else 90, q, .028, .013, z=.02)
        p.rosette(x, .18 + q * .02, .05, 6, .6, z=.03)
        for s in LR:
            p.leaf(x + s * .16, .18 + q * .02, 90 * q - s * q * 44, .19, .10, z=.005)
    done("md_frieze", p, 0.78, 130)

    p, m = Pad(.70, .70, 295), .35
    p.ring(m, m, .28, .28, .045, z=.02)
    p.ell(m, m, .23, .23, .015, p=4)
    for i in range(4):
        a = 90 * i
        p.leaf(m, m, a, .21, .12, z=.02)
        p.leaf(m, m, a + 45, .17, .08, z=.01)
    p.ell(m, m, .05, .05, .06, z=.03)
    done("md_med", p, 0.78, 150)

    # volute with a leaf
    p, m = Pad(1.0, 1.0, 295), .5
    p.spiral(m, m, .36, 1.9, 180, -1, .085, .035, z=.06, eye=2.0)
    p.leaf(.16, .56, 70, .42, .22, z=.02, curl=-60)
    p.leaf(.62, .16, 0, .36, .20, z=.02, curl=50)
    done("md_vol", p, 1.04, 200)

    # branches filling a corner: foot and left side straight
    p = Pad(1.30, 1.30, 295)
    foliage(p, r, .12, .14, 14, 1.12, .62, 1, n=3)
    foliage(p, r, .14, .22, 84, 1.00, .56, -1, n=3)
    p.leaf(.16, .16, 45, .62, .30, z=.03)
    X, Y = np.meshgrid((np.arange(p.W) + .5) / p.s, (np.arange(p.H) + .5) / p.s)
    p.a *= np.clip((1.36 - X - Y) * 12, 0, 1)
    done("md_corner", p, 0.91, 300)

    # lower part of the columns, goes round
    p = Pad(1.26, .90, 268)
    for i in range(4):
        x = .1575 + .315 * i
        p.ring(x, .45, .10, .20, .020, z=.01)
        p.rosette(x, .45, .085, 6, .5, z=.01)
        for s in LR:
            p.leaf(x, .45 + s * .24, 90 * s, .20, .12, z=.005)
            p.leaf(x + .1575, .45 + s * .06, 90 * s, .30, .13, z=.005)
    p.leaf(0, .39, 270, .30, .13, z=.005)
    p.leaf(0, .51, 90, .30, .13, z=.005)
    p.rect(0, 0, 1.26, .05, .03, .008)
    p.rect(0, .85, 1.26, .90, .03, .008)
    done("md_dia", p, 0.78, 260)

    p, m = Pad(.40, .90, 295), .20
    p.leaf(m, .80, 270, .72, .30, z=.03, lobes=5)
    for q in LR:
        p.spiral(m + q * .10, .78, .075, 1.2, 90, -q, .028, .012, z=.04)
    done("md_drop", p, 0.91, 110)

    # block at the top of the gable
    p, m = Pad(1.10, 1.30, 268), .55
    p.rect(m - .22, 0, m + .22, 1.02, .10, .03)
    p.rect(m - .32, .98, m + .32, 1.10, .15, .02)
    face(p, m, .60, .36)
    for q in LR:
        p.spiral(m + q * .33, .22, .18, 1.4, 90, -q, .055, .024, z=.06)
        p.leaf(m + q * .24, .46, 90 - q * 24, .46, .22, z=.03, curl=-q * 40)
    p.leaf(m, .06, 90, .34, .22, z=.10)
    done("md_crown", p, 1.04, 330)

    p = Pad(.95, 2.40, 295)
    p.rect(.18, 0, .77, .09, .22, .02)
    y = saint(p, .475, .08, 2.18)
    face(p, .475, y, .30, beard=True)
    done("md_saint", p, 0.91, 620)
    return C


LOW = dict(md_cart=90, md_side=130, md_strip=46, md_apron=70, md_crest=80, md_saint=110, md_vol=40, md_crown=60, md_panel=40, md_low=40, md_corner=40)

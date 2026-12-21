"""Cast ornament of the Castro Theatre, drawn like the carving in reliefs.py: fruit, shells, scrolls, all thick and soft. reliefs.py puts the cells on its sheet `castro`."""
import math

import numpy as np

LR = (-1, 1)
# fields painted tan: o = ellipse, r = rectangle, middle and half sizes in the cell's metres
TAN = {"cs_band": [("o", .725, 0, .36, .30), ("o", .725, 4.55, .36, .30), ("r", .725, 2.95, .41, .64)], "cs_oval": [("o", 1.15, .72, .35, .51)], "cs_aed": [("o", 1.6, .58, .20, .31)],
       "cs_frieze": [("r", 2.2, .39, 1.02, .29)]}


def shell(p, x, y, w, h, z=.02, n=9):
    """scallop, hinge at the foot"""
    for i in range(n):
        k = math.radians(90 + (i - (n - 1) / 2) * 156 / (n - 1))
        p.stroke([(x, y), (x + math.cos(k) * w / 1.7, y + math.sin(k) * h)], w * .018, w * .078, z=z, z1=z + .02)
    p.ell(x, y, w * .10, w * .08, .07, z=z)


def fruit(p, r, x, y, w, h, n, z=.03, size=.05, point=1.0):
    """heap of round fruit within a drop, thinner towards the bottom"""
    for _ in range(n):
        t = r.random()
        q = size * r.uniform(.7, 1.15)
        hw = w / 2 * (1 - t ** point * .86)
        p.ell(x + r.uniform(-1, 1) * max(0, hw - q * .6), y - t * h, q, q * r.uniform(.85, 1.1), q * 1.05, r.uniform(0, 180), z + r.random() * .035)


def oval(p, x, y, rx, ry):
    """plain field in a rolled frame with scrolls at its corners"""
    p.ell(x, y, rx, ry, .012, p=3)
    p.ring(x, y, rx, ry, .032, z=.015)
    p.ring(x, y, rx * 1.16, ry * 1.17, .020)
    for q in LR:
        p.spiral(x + q * rx * 1.05, y + ry * .95, .085, 1.2, 90 + q * 60, -q, .032, .016, z=.03)
        p.spiral(x + q * rx * 1.05, y - ry * .95, .085, 1.2, 270 - q * 60, q, .032, .016, z=.03)


def cells(Pad, face):
    r = np.random.default_rng(5)
    C = {}

    def done(name, p, soft, want):
        C[name] = (p.soft(soft), want, "castro")

    # the long upright band: one repeat, from the middle of an oval to the middle of the next
    p, m = Pad(1.45, 4.55, 250), .725
    for y0 in (0, 4.55):
        oval(p, m, y0, .37, .31)
    for q in LR:
        for i in range(29):  # strings of husks along both edges
            y = .52 + i * .125
            p.ell(m + q * .655, y, .045, .058, .055)
            p.ell(m + q * .60, y + .055, .05, .024, .04, q * 38)
            p.ell(m + q * .605, y - .055, .05, .024, .04, -q * 38)
        p.stroke([(m + q * .43, 2.30), (m + q * .43, 3.62)], .022, z=.02)
        p.spiral(m + q * .40, 3.84, .13, 1.4, 200 if q < 0 else -20, q, .038, .018, z=.03)
        p.spiral(m + q * .33, 4.12, .10, 1.2, 20 if q < 0 else 160, -q, .034, .016, z=.03)
        p.leaf(m + q * .15, 4.02, 90 - q * 70, .42, .17)
        p.leaf(m, 3.12, 270 + q * 42, .26, .12)
        p.spiral(m + q * .43, 1.80, .17, 1.6, 90, q, .05, .02, z=.03)
        p.leaf(m + q * .22, 1.72, 90 - q * 105, .42, .20, z=.02)
        p.leaf(m + q * .10, 1.06, 90 - q * 120, .5, .22, z=.01)
        p.spiral(m + q * .42, .98, .16, 1.5, 270, -q, .046, .02, z=.03)
        p.leaf(m + q * .40, .62, 90 + q * 30, .36, .15)
        p.leaf(m + q * .22, .46, 90 - q * 65, .32, .14)
    p.stroke([(m - .43, 3.62), (m + .43, 3.62)], .030, z=.03)
    p.stroke([(m - .43, 2.30), (m + .43, 2.30)], .020, z=.02)
    shell(p, m, 3.16, .60, .34)
    fruit(p, r, m, 3.06, .20, .52, 34, size=.036)
    p.stroke([(m - .46, 2.20), (m + .46, 2.20)], .045, z=.05)  # bowl, a heap of fruit under it
    p.ell(m, 2.16, .42, .24, .16, p=2.4)
    for i in range(9):
        a = math.radians((i - 4) * 19)
        p.stroke([(m + math.sin(a) * .40, 2.13), (m + math.sin(a * .4) * .1, 1.93)], .02, .012, z=.13, z1=.10)
    fruit(p, r, m, 1.72, .58, .74, 60, size=.075, point=1.5)
    p.leaf(m, .98, 270, .40, .26, z=.03)
    done("cs_band", p, .9, 560)

    # what fills the shoulder of the gable (left half; the right one is mirrored): great scrolls, roses, a small winged head
    p = Pad(3.0, 3.6, 170)
    for pts, r0, r1, z in (([(2.55, .20), (1.75, .35), (1.15, .85), (1.05, 1.45), (1.45, 1.85), (1.95, 1.65), (1.98, 1.25), (1.65, 1.12)], .10, .06, .05),
                           ([(1.75, .35), (.95, .32), (.42, .62), (.42, 1.02), (.75, 1.12), (.92, .88)], .085, .045, .04),
                           ([(1.30, 1.80), (1.55, 2.35), (2.05, 2.62), (2.45, 2.42), (2.42, 2.06), (2.12, 2.04)], .085, .045, .04),
                           ([(2.02, 2.62), (2.10, 3.02), (2.42, 3.25), (2.70, 3.08), (2.62, 2.86)], .07, .04, .04)):
        p.stroke(pts, r0, r1, z=z)
    for x, y, q, n in ((1.66, 1.38, .30, 7), (.70, .82, .17, 6), (2.20, 2.24, .16, 6)):
        p.rosette(x, y, q, n, .34, z=.05)
    for x, y, a, L in ((1.75, .38, 200, .7), (1.08, 1.2, 160, .55), (1.05, 1.45, 115, .6), (1.6, 1.85, 60, .6), (1.98, 1.4, 20, .55), (1.45, 1.1, 250, .5), (2.05, 2.62, 130, .5), (2.45, 2.4, 25, .42),
                       (1.5, 2.3, 170, .45), (.45, .62, 215, .42), (.42, 1.0, 130, .45), (2.45, 3.2, 70, .36), (2.3, .3, 80, .6), (2.55, .8, 100, .7), (2.62, 1.6, 95, .6), (2.7, 2.7, 85, .4), (1.3, .35, 300, .3)):
        p.leaf(x, y, a, L, L * .42, z=.02, curl=40 if (x * 10) % 2 < 1 else -40)
    face(p, 1.62, 2.98, .42, hair=1.2)
    for q in LR:
        for i in range(4):
            p.ell(1.62 + q * (.24 + i * .055), 2.86 - i * .05, .17, .045, .06, q * (38 - i * 16), .02)
    done("cs_orn", p, .8, 640)

    # bracket with grapes that hangs under the capitals
    p, m = Pad(1.2, 2.6, 220), .6
    for i, (y, w) in enumerate(((2.55, .56), (2.46, .50), (2.38, .44))):
        p.rect(m - w, y - .05, m + w, y + .05, .20 - i * .03, .02)
    p.ell(m, 2.20, .36, .16, .17, p=2.6)
    p.rect(m - .22, 1.36, m + .22, 1.44, .15, .02)
    p.rect(m - .17, 1.86, m + .17, 2.05, .13, .03)
    p.leaf(m, 1.98, 270, .5, .24, z=.08)
    for q in LR:
        p.spiral(m + q * .28, 2.02, .16, 1.5, 90, q, .05, .02, z=.05)
        p.leaf(m + q * .10, 1.78, 90 - q * 80, .34, .18, z=.04)
        p.spiral(m + q * .24, 1.58, .11, 1.3, 270, -q, .036, .016, z=.04)
        p.leaf(m, 1.34, 270 + q * 48, .42, .20, z=.03)
    fruit(p, r, m, 1.30, .56, 1.18, 130, size=.058, point=1.25)
    done("cs_drop", p, .9, 260)

    # coat over the arch: head, broken scrolls, leaves
    p, m = Pad(2.6, 1.55, 230), 1.3
    p.ell(m, .72, .44, .54, .10, p=3.2)
    p.ring(m, .72, .44, .54, .04, z=.08)
    face(p, m, 1.02, .46)
    p.leaf(m, .66, 270, .52, .34, z=.09)
    for q in LR:
        p.stroke([(m + q * .42, 1.28), (m + q * .80, 1.36), (m + q * 1.05, 1.12), (m + q * .92, .90)], .07, .035, z=.05)
        p.spiral(m + q * .62, .92, .17, 1.4, 60 if q > 0 else 120, q, .05, .02, z=.05)
        p.stroke([(m + q * .46, .62), (m + q * .82, .58), (m + q * 1.12, .22)], .06, .03, z=.05)
        for x, y, a, L, w, z in ((.48, .40, 118, .58, .26, .03), (.75, .62, 70, .46, .22, .02), (.30, .20, 150, .40, .2, .03), (.5, 1.3, 30, .3, .14, .02)):
            p.leaf(m + q * x, y, 90 - q * a, L, w, z=z)
    p.leaf(m, .36, 270, .32, .24, z=.05)
    done("cs_cart", p, .8, 330)

    # oval in the gable under a broken pediment
    p, m = Pad(2.3, 1.9, 220), 1.15
    p.ell(m, .72, .34, .50, .012, p=2.4)
    p.ring(m, .72, .36, .52, .035, z=.03)
    for i in range(30):
        a = 2 * math.pi * i / 30
        p.ell(m + math.cos(a) * .44, .72 + math.sin(a) * .61, .030, .030, .045, z=.01)
    for q in LR:
        p.stroke([(m + q * 1.05, 1.18), (m + q * .80, 1.44), (m + q * .52, 1.55), (m + q * .28, 1.44)], .075, .06, z=.07)
        p.spiral(m + q * .28, 1.60, .15, 1.4, 270, q, .05, .02, z=.08)
        p.leaf(m + q * .60, .30, 90 - q * 20, .60, .22)
        p.leaf(m + q * .72, .92, 90 - q * 45, .32, .15)
        p.spiral(m + q * .74, .24, .17, 1.4, 90, q, .046, .02, z=.03)
    p.ell(m, 1.60, .12, .16, .16, z=.05)
    p.leaf(m, 1.62, 90, .26, .2, z=.1)
    done("cs_oval", p, .8, 320)

    # crown of the small windows
    p, m = Pad(3.2, 1.7, 230), 1.6
    p.rect(.18, 0, 3.02, .10, .10, .02)
    p.rect(.10, .10, 3.10, .17, .16, .02)
    for q in LR:
        x = m + q * 1.22
        p.rect(x - .24, .17, x + .24, .42, .12, .02)  # blocks over the pilasters, vases on them
        p.rect(x - .30, .40, x + .30, .48, .19, .02)
        for y, a, b, z in ((.54, .12, .06, .10), (.68, .11, .13, .13), (.84, .05, .05, .06)):
            p.ell(x, y, a, b, z, z=.02)
        p.stroke([(x, .82), (x, 1.02)], .035, .010, z=.03)
        p.stroke([(m + q * 1.00, .46), (m + q * .86, .74), (m + q * .60, .92), (m + q * .40, .88)], .08, .055, z=.09)
        p.spiral(m + q * .33, .98, .15, 1.4, 250, q, .05, .02, z=.09)
        p.leaf(m + q * .42, .30, 90 - q * 25, .48, .22, z=.02)
        p.spiral(m + q * .62, .32, .13, 1.3, 90, q, .04, .018, z=.04)
        p.leaf(m + q * .22, .22, 90 - q * 80, .34, .15, z=.02)
    p.ell(m, .58, .19, .30, .015, p=2.4)
    p.ring(m, .58, .20, .31, .035, z=.04)
    face(p, m, 1.05, .30)
    p.rect(m - .17, 1.22, m + .17, 1.28, .14, .02)
    p.ell(m, 1.36, .11, .10, .11, z=.02)
    p.ell(m, 1.48, .045, .045, .06, z=.02)
    p.stroke([(m, 1.46), (m, 1.68)], .03, .008, z=.03)
    done("cs_aed", p, .8, 420)

    # panel of the frieze
    p, m = Pad(4.4, .78, 200), 2.2
    for q in LR:
        p.stroke([(m + q * a, b) for a, b in ((.02, .10), (1.02, .10), (1.10, .22), (1.02, .34), (1.10, .46), (1.02, .66), (.55, .70))], .030, z=.03)
        for x, d in ((1.42, 1), (1.88, -1)):
            p.spiral(m + q * x, .38, .20, 1.6, 90 * d, q * d, .045, .018, z=.03)
            p.rosette(m + q * x, .38, .09, 6, .4, z=.03)
            p.leaf(m + q * (x + .14), .46, 90 - q * 40, .28, .13)
            p.leaf(m + q * (x - .10), .22, 270 + q * 60, .24, .12)
        p.leaf(m + q * .12, .28, 90 - q * 84, .62, .22, z=.02, curl=-q * 30)
        p.leaf(m + q * .10, .40, 90 - q * 52, .42, .20, z=.03)
        p.spiral(m + q * .66, .30, .11, 1.3, 180 if q > 0 else 0, -q, .032, .014, z=.03)
    shell(p, m, .30, .52, .34, z=.05)
    done("cs_frieze", p, .7, 300)

    # running wave of the panel frames: one repeat, seamless in y
    p = Pad(.30, 1.0, 300)
    p.stroke([(.15 + .055 * math.sin(4 * math.pi * i / 60), -.1 + 1.2 * i / 60) for i in range(61)], .030, z=.012)
    for x in (.03, .27):
        p.stroke([(x, -.1), (x, 1.1)], .017, z=.004)
    done("cs_wave", p, .6, 90)

    # scrolled bracket beside the arch
    p = Pad(.95, 1.25, 240)
    p.stroke([(.10, 1.12), (.42, 1.08), (.66, .86), (.70, .55), (.50, .32)], .10, .085, z=.10)
    p.spiral(.44, .34, .20, 1.7, 300, -1, .075, .025, z=.10)
    p.spiral(.22, 1.02, .13, 1.4, 60, 1, .05, .02, z=.09)
    for x, y, a, L, w, z in ((.62, .72, 300, .52, .26, .05), (.40, .20, 230, .30, .2, .03), (.30, .92, 260, .55, .24, .03)):
        p.leaf(x, y, a, L, w, z=z)
    done("cs_vol", p, .8, 130)

    # leaves in the corner of the hood
    p = Pad(.90, 1.40, 230)
    p.stroke([(.16, .06), (.20, .52), (.42, .92), (.78, 1.18)], .045, .03, z=.02)
    p.spiral(.60, 1.10, .16, 1.4, 60, 1, .044, .018, z=.03)
    p.spiral(.26, .62, .15, 1.4, 120, -1, .044, .018, z=.03)
    for x, y, a, L in ((.18, .20, 60, .38), (.24, .6, 30, .46), (.44, .92, 5, .4), (.3, .8, 100, .42), (.5, 1.0, 95, .32), (.17, .1, 110, .3)):
        p.leaf(x, y, a, L, L * .42, z=.01)
    done("cs_leaf", p, .7, 130)

    # face of the slender pilasters: an ear of corn
    p = Pad(.36, 2.7, 300)
    for x, z in ((.03, .006), (.33, .006), (.18, .02)):
        p.stroke([(x, .06), (x, 2.64)], .014, z=z)
    for i in range(23):
        for q in LR:
            p.ell(.18 + q * .058, .19 + i * .105, .066, .026, .036, 90 - q * 38, .012)
    done("cs_corn", p, .5, 130)

    # front of the wreathed columns in the gable
    p, m = Pad(.80, 3.45, 240), .4
    for x0, y0, x1, y1, z in ((.06, 0, .74, .12, .16), (.10, .12, .70, .56, .10), (.06, .56, .74, .64, .17), (.14, 1.10, .66, 1.20, .20), (.14, 2.02, .66, 2.12, .20), (.12, 2.62, .68, 2.70, .20), (.06, 3.14, .74, 3.24, .22), (.02, 3.24, .78, 3.36, .26)):
        p.rect(x0, y0, x1, y1, z, .02)
    p.rosette(m, .34, .15, 8, .4, z=.09)
    p.ell(m, .86, .24, .24, .20, p=2.6)
    p.leaf(m, .68, 90, .36, .30, z=.12)
    p.stroke([(m, 1.2), (m, 2.02)], .20, .17)
    for i in range(6):
        y = 1.28 + i * .12
        p.stroke([(m - .19, y), (m, y + .09), (m + .19, y + .16)], .028, z=.17)
    p.ell(m, 2.36, .23, .24, .05, p=3)
    face(p, m, 2.37, .40, hair=.8)
    for q in (-1, 0, 1):
        p.leaf(m + q * .12, 2.70, 90 - q * 24, .40, .20, z=.10)
    for q in LR:
        p.leaf(m + q * .1, .68, 90 - q * 28, .36, .18, z=.08)
        p.spiral(m + q * .20, 3.04, .10, 1.4, 90, q, .036, .016, z=.14)
    done("cs_col", p, .7, 300)
    return C

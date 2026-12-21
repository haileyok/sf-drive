"""People on bicycles for the traffic: python rider.py <folder> [v ...]  writes cyclist.v<n>.l<k>.npz and the parts that move, cyclist.v<n>.<part>.l<k>.npz
python rider.py <folder> --fit  writes where hands, feet and seat go, and the bicycles alone, for whoever poses other bodies on them (fit())
python rider.py <folder> --pack <folder>  joins them to the one file that src/world/traffic/riders.ts names and ridersShade.ts draws from (pack()).
Built in the bicycle's frame (front +x) and turned at the end (front -Y). Wheels and the pieces of the legs (LIMBS) are parts of their own, which the graphics card turns:
they pedal, coast and put a foot down."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from kerb import Kerb, ell  # first: it sets the paths
from bicycle import KINDS, bars, bicycle, grips, seat, wheel
from parts import rbox, rot
from surf import smax, smin

A = lambda *q: np.array(q, float)
LOOKS = [
    dict(bike=dict(kind="road", seed=11, col=(.62, .62, .63), rim="dark", crank=.45), build=1.0, top=(.045, .16, .30), band=(.55, .56, .55), legs=(.012, .013, .016), tight=1, shoe=(.55, .55, .53), helmet=(.80, .80, .78), skin=(.50, .31, .22), hair=(.05, .03, .02), glasses=1),
    dict(bike=dict(kind="city", seed=12, up=0.025, col=(.05, .16, .13), rim="steel", crank=5.6, crate=0), build=.97, top=(.50, .30, .05), legs=(.030, .045, .085), shoe=(.09, .05, .03), helmet=(.02, .02, .022), skin=(.30, .17, .10), hair=(.012, .010, .009), bag=(.05, .055, .06)),
    dict(bike=dict(kind="share", seed=13, col=(.045, .13, .36), rim="dark", crank=.05), build=.93, top=(.10, .10, .11), hood=1, legs=(.16, .14, .11), shoe=(.60, .58, .54), helmet=None, skin=(.46, .28, .19), hair=(.10, .055, .025), long=1, bag=(.22, .05, .04)),
    dict(bike=dict(kind="mtb", seed=14, up=0.06, col=(.03, .03, .035), rim="dark", crank=3.5), build=1.03, top=(.035, .037, .040), band=(.62, .70, .05), legs=(.050, .050, .052), shoe=(.02, .02, .022), helmet=(.45, .04, .035), skin=(.16, .085, .05), hair=(.012, .010, .009), box=(.05, .26, .20)),
    dict(bike=dict(kind="cargo", seed=15, col=(.46, .30, .04), rim="dark", crank=2.2, board=(.60, .52, .42)), build=.96, top=(.10, .10, .11), legs=(.035, .05, .09), shoe=(.55, .52, .47), helmet=(.62, .64, .62), skin=(.48, .30, .21), hair=(.16, .075, .025), long=1),
    dict(bike=dict(kind="fold", seed=16, col=(.50, .10, .03), rim="steel", crank=1.1), build=.98, top=(.10, .10, .11), legs=(.055, .058, .065), shoe=(.07, .035, .018), helmet=None, skin=(.36, .21, .13), hair=(.035, .030, .028), sling=(.09, .05, .025)),
    dict(bike=dict(kind="ebike", seed=17, col=(.52, .53, .50), rim="dark", crank=4.4, panniers=(.05, .075, .06)), build=.95, top=(.10, .10, .11), hood=1, legs=(.018, .019, .022), tight=0, shoe=(.50, .50, .48), helmet=(.04, .16, .22), skin=(.42, .26, .17), hair=(.022, .014, .010), long=1),
    dict(bike=dict(kind="road", seed=18, up=-0.07, col=(.03, .16, .22), rim="dark", crank=2.9), build=.94, top=(.10, .10, .11), legs=(.013, .014, .020), tight=1, shoe=(.50, .06, .05), helmet=(.60, .15, .04), skin=(.52, .33, .24), hair=(.20, .10, .035), long=1, glasses=1),
    dict(bike=dict(kind="ebike", seed=19, up=0.07, col=(.028, .028, .032), rim="dark", crank=.9), build=1.02, top=(.10, .10, .11), hood=1, legs=(.075, .070, .060), shoe=(.03, .03, .032), helmet=None, cap=(.10, .035, .02), skin=(.25, .14, .085), hair=(.012, .010, .009), box=(.42, .10, .03)),
    dict(bike=dict(kind="city", seed=20, up=0.06, col=(.48, .46, .38), rim="steel", crank=5.0, crate=1), build=1.01, top=(.10, .10, .11), legs=(.13, .10, .065), shoe=(.05, .05, .055), helmet=(.12, .13, .14), skin=(.55, .36, .27), hair=(.30, .29, .27)),
]


def cap(P, a, b, ra, rb):
    h = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(P - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def bend(a, b, l1, l2, pole):
    """the joint between two bones that reach from a to b, on the side of `pole`"""
    d = b - a; L = min(np.linalg.norm(d), (l1 + l2) * .995); d = d / np.linalg.norm(d)
    x = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L)
    p = pole - d * (pole @ d); p /= np.linalg.norm(p)
    return a + d * x + p * np.sqrt(max(l1 ** 2 - x ** 2, 0)), a + d * L


class Pose:
    def __init__(self, k):
        b, u = KINDS[k["bike"]["kind"]], k["build"]
        bb, st, ht, hb = (A(q[0], 0, q[1]) for q in (b["bb"], b["seat"], *b["head"]))
        w = (st - bb) / np.linalg.norm(st - bb)
        top = st + w * (b["post"] + k["bike"].get("up", 0))
        self.hips = top + [-.035, 0, .125]
        c = grips(b)[1]
        self.hand = [c + dict(drop=A(.105, s * .212, .030), flat=A(-.015 - bars(b)[0] * .75, s * .265, .032), swept=A(-.145, s * .262, .040))[b["bar"]] for s in (-1, 1)]
        T, l1, l2 = .475 * u, .290 * u, .255 * u
        want = .93 * (l1 + l2)
        best = min(np.radians(np.arange(4, 62, 1.)), key=lambda a: abs(np.linalg.norm(self.hips + T * A(np.sin(a), 0, np.cos(a)) + [0, .185 * u, 0] - self.hand[1]) - want))
        self.lean, self.u = best, u
        self.dir = A(np.sin(best), 0, np.cos(best))
        self.back = A(-np.cos(best), 0, np.sin(best))
        self.sh = self.hips + T * self.dir
        self.arms, self.legs = [], []
        for i, s in enumerate((-1, 1)):
            a = self.sh + [0, s * .185 * u, 0]
            e, h = bend(a, self.hand[i], l1, l2, A(-.35, s * .75, -.55))
            self.arms.append((a, e, h))
            t = k["bike"]["crank"]
            ped = bb + [np.cos(t) * .170 * s, s * .116, np.sin(t) * .170 * s]
            tilt = .10 + .30 * max(0, -np.sin(t) * s)
            ankle = ped + A(-.105 * np.cos(tilt), -.004 * s, .075 + .105 * np.sin(tilt) + .012)
            hj = self.hips + [0.01, s * .088 * u, -.02]
            kn, an = bend(hj, ankle, .440 * u, .430 * u, A(1, s * .10, .2))
            self.legs.append((hj, kn, an, ped, tilt))
        n = .10 if best > .5 else .085
        self.neck = self.sh + self.dir * .045 * u
        self.head = self.neck + A(.045 + .05 * np.sin(best), 0, .160 * u)


def rider(m, k):
    p = Pose(k); u, D, B = p.u, p.dir, p.back
    H, S = p.hips, p.sh
    loose = 0 if k.get("tight") else 1
    fold = lambda P, a, q=1.: a * np.sin(q * (44 * P[..., 2] + 34 * P[..., 0]) + 3.1 * np.sin(17 * P[..., 1] + 11 * P[..., 0])) * (.5 + .5 * np.sin(9 * P[..., 2] - 13 * P[..., 1] + 1.7))
    white = lambda c: np.asarray(c, float) / .75
    q = k["bike"]["seed"]

    def top_(P):
        mid = H + (S - H) * .5 + B * .035
        d = cap(P, H + D * .05, mid, .125 * u + .008 * loose, .132 * u + .010 * loose)
        for s in (-1, 1):  # chest and shoulder blades
            d = smin(d, cap(P, mid + [0, s * .035, 0], S - D * .10 + [0, s * .060 * u, 0], .105 * u, .098 * u), .06)
        d = smin(d, cap(P, S + [0, -.150 * u, 0] - D * .015, S + [0, .150 * u, 0] - D * .015, .062 * u, .062 * u), .07)
        d = smin(d, cap(P, S, p.neck + D * .02, .068 * u, .058 * u), .04)
        for a, e, h in p.arms:
            w = e + (h - e) * .80
            d = smin(d, cap(P, a, e, .056 * u + .006 * loose, .044 * u + .006 * loose), .045)
            d = smin(d, cap(P, e, w, .044 * u + .005 * loose, .032 * u + .005 * loose), .020)
        r = np.linalg.norm(P - (H + D * .10 + D * .05), axis=-1)
        d = d + fold(P, .0045 if loose else .0014) + fold(P + .7, .0022 if loose else .0006, 2.1)
        hem = (P - H) @ D - (-.045 if loose else -.02)
        d = smax(d, -hem, .012)
        if k.get("hood"):
            d = smin(d, ell(P, p.neck + B * .085 + D * .015, (.085, .105, .070)), .035)
        return d

    def legs_(P):
        d = cap(P, H + [0, -.055 * u, -.005], H + [0, .055 * u, -.005], .118 * u, .118 * u)
        for s in (-1, 1):  # the seat reaches a little down both thighs, which move in it
            hj = p.legs[0 if s < 0 else 1][0]
            d = smin(d, cap(P, hj + [.0, 0, 0], hj + A(.075, 0, -.035) * u, .092 * u + .005 * loose, .088 * u + .005 * loose), .03)
        return d + fold(P + 2.3, .0040 if loose else .0010)
    hd, F = p.head, u

    def skin_(P):
        Q = (P - hd) / F
        d = ell(Q, (-.004, 0, .020), (.098, .076, .100))
        d = smin(d, ell(Q, (.018, 0, -.058), (.066, .054, .060)), .040)            # jaw
        d = smin(d, ell(Q, (.066, 0, -.094), (.018, .022, .014)), .025)             # chin
        d = smin(d, ell(Q, (.076, 0, .034), (.020, .050, .012)), .020)              # brow
        d = smin(d, cap(Q, A(.086, 0, .016), A(.103, 0, -.020), .0065, .0105), .014)  # nose
        for s in (-1, 1):
            d = smin(d, ell(Q, (.097, s * .009, -.024), (.008, .006, .006)), .006)
            d = smax(d, -ell(Q, (.101, s * .031, .010), (.016, .018, .011)), .016)
            d = smin(d, ell(Q, (.076, s * .030, .008), (.011, .012, .010)), .003)   # the eye behind its lids
            d = smin(d, ell(Q, (.056, s * .043, -.026), (.020, .018, .018)), .030)  # cheek
            d = smin(d, ell(Q, (-.012, s * .079, -.012), (.016, .007, .029)), .006)
        d = smin(d, ell(Q, (.079, 0, -.053), (.0085, .022, .0048)), .008); d = smin(d, ell(Q, (.077, 0, -.064), (.0090, .020, .0055)), .008)  # lips
        d = d * F
        d = smin(d, cap(P, p.neck - D * .02, hd + A(-.018, 0, -.055), .053 * F, .050 * F), .025)
        for i, (a, e, h) in enumerate(p.arms):
            s = (-1, 1)[i]
            w = e + (h - e) * .78
            d = np.minimum(d, cap(P, w, h - (h - e) * .16, .028 * F, .027 * F))
            d = smin(d, ell(P, h + [0, 0, .006], (.048, .040, .026)), .018)
            for j in range(4):
                o = h + A(.030 - .020 * j if p.lean < .55 else .030, s * (.018 - 0 * j), -.004)
            d = smin(d, cap(P, h + A(.034, -s * .030, .000), h + A(.036, s * .030, -.002), .015, .013), .012)  # fingers round the grip
            d = smin(d, cap(P, h + A(.036, -s * .028, -.004), h + A(.012, s * .026, -.030), .013, .011), .010)
        return d

    # from the forehead back over the ears, and down behind them
    strand = lambda Q: np.sin(300 * Q[..., 2] + 150 * Q[..., 0] + 5 * np.sin(31 * Q[..., 1] + 17 * Q[..., 0])) * (.6 + .4 * np.sin(90 * Q[..., 2] - 40 * Q[..., 1] + 1))
    tuft = lambda v: white(k["hair"]) * (1 + .38 * strand((v - hd) / F))[:, None]

    def hair(P):
        Q = (P - hd) / F
        d = ell(Q, (-.014, 0, .026), (.106, .086, .106))
        d = smax(d, (Q[..., 0] - .050) + .75 * np.clip(.055 - Q[..., 2], -.1, .3), .02)
        d = d + .0025 * np.sin(120 * Q[..., 1] + 30 * Q[..., 2]) * np.sin(23 * Q[..., 0] + 5) + .0016 * strand(Q)
        if k.get("long"):
            d = smin(d, cap(Q, A(-.075, 0, -.02), A(-.120, 0, -.200), .062, .030), .05)
            d = smin(d, cap(Q, A(-.050, 0, -.06), A(-.080, 0, -.15), .070, .040), .04)
        return smax(d, -(Q[..., 2] + (.24 if k.get("long") else .062)), .015) * F

    def lid(P):
        Q = (P - hd - A(-.006, 0, .046) * F) / F
        z = Q[..., 2] + .10 * Q[..., 0]
        d = ell(Q, (-.008, 0, .010), (.130, .098, .097))
        d = smax(d, -(z + .022 + .30 * np.clip(-Q[..., 0] - .03, 0, .1) * -1), .012)
        for y in (-.062, -.032, 0, .032, .062):  # openings from front to back
            for x0, x1 in ((.012, .088 - abs(y) * .3), (-.098 + abs(y) * .4, -.022)):
                e = np.abs(Q[..., 1] - y * (1 - 2.2 * np.abs(Q[..., 0]) ** 1.5 * 4)) - (.0085 if y else .0070)
                d = smax(d, -smax(smax(e, np.abs(Q[..., 0] - (x0 + x1) / 2) - (x1 - x0) / 2, .010), .035 - Q[..., 2], .004), .005)
        return smax(d, -ell(Q, (-.008, 0, .002), (.112, .086, .086)), .004) * F
    lo, hi = np.minimum(H, S) - [.30, .42, .25], np.maximum(H, S) + [.62, .42, .28]
    m.solid("top", None, top_, lo, hi, .0125, .0011, sw="cloth", col=(1, 1, 1), nw=.02)
    L = np.array([l[0] for l in p.legs] + [H])
    m.solid("legs", None, legs_, L.min(0) - [.16, .16, .16], L.max(0) + [.24, .16, .16], .0125, .0011, sw="cloth", col=white(k["legs"]), nw=.02)
    K = np.array([hd, p.neck, *p.hand])
    m.solid("skin", None, skin_, K.min(0) - [.24, .10, .10], K.max(0) + [.16, .10, .17], .0075 if m.lod == 0 else .0085, .0007, sw="skin", col=white(k["skin"]), nw=.03)
    m.solid("hair", None, hair, hd - [.22, .12, .30], hd + [.14, .12, .16], .0065 if k["helmet"] or m.lod else .0050, .0007 if k["helmet"] else .0005, sw="cloth", col=tuft, nw=.02)
    face(m, k, hd, F, skin_)
    if k["helmet"]:
        m.solid("helmet", None, lid, hd - [.17, .13, .05], hd + [.16, .13, .19], .0046, .0005, sw="white", col=white(k["helmet"]), nw=.03)
        if m.lod == 0:
            for s in (-1, 1):
                m.tube("strap", [hd + A(.02, s * .090, .055) * F, hd + A(.018, s * .078, -.05) * F, hd + A(.045, s * .030, -.112) * F], .0035, (4, 3, 3), sw="black")
    if k.get("cap"):  # a knitted one
        def knit(P):
            Q = (P - hd) / F
            d = smin(ell(Q, (-.018, 0, .046), (.112, .092, .100)), ell(Q, (-.040, 0, .118), (.070, .064, .050)), .05)
            d = smax(d, -(Q[..., 2] + .10 * Q[..., 0] - .020), .012) - .007 * np.exp(-((Q[..., 2] + .10 * Q[..., 0] - .042) / .020) ** 2)
            return (d + .0016 * np.sin(np.arctan2(Q[..., 1], Q[..., 0] + .02) * 42)) * F
        m.solid("cap", None, knit, hd - [.17, .13, .02], hd + [.15, .13, .24], .0062, .0006, sw="cloth", col=white(k["cap"]), nw=.02)
    if k.get("glasses") and m.lod < 2:
        for s in (-1, 1):
            m.solid("glasses", None, lambda P: smax(np.abs(ell((P - hd) / F, (-.004, 0, .004), (.112, .078, .110))) - .0016, smax(np.abs((P - hd)[..., 1] - s * .034) - .029, np.abs((P - hd)[..., 2] - .008) - .019, .012), .002), hd + [.03, min(0, s * .08), -.03], hd + [.13, max(0, s * .08), .05], .0045, .0004, sw="lens", nw=.02)
    if k.get("bag"):
        o = H + (S - H) * .56 + B * .235
        m.solid("bag", None, lambda P: smax(smax(np.abs((P - o) @ D) - .225, np.abs(P[..., 1]) - .150, .06), np.abs((P - o) @ B) - .085 + .05 * np.clip((P - o) @ D, 0, .3), .05) + fold(P, .003), o - .36, o + .36, .012, .0011, sw="cloth", col=white(k["bag"]), nw=.02)
        if m.lod < 2:
            for s in (-1, 1):
                t = [o + D * .17 + A(0, s * .09, 0) - B * .05, S + A(0, s * .095 * u, 0) + B * .07, S + A(.03, s * .098 * u, .0) + D * .055, S - D * .12 + A(0, s * .10 * u, 0) - B * .115, H + D * .13 + A(0, s * .125 * u, 0) - B * .09, o - D * .16 + A(0, s * .11, 0) - B * .05]
                m.tube("strap", smooth(t, m.seg(18, 9, 5)), .012, (6, 4, 3), sw="black")
    if k.get("sling"):  # a bag that hangs across the back
        o = H + (S - H) * .40 + B * .165
        R1 = np.stack([D * np.cos(.30) + A(0, np.sin(.30), 0), A(0, np.cos(.30), 0) - D * np.sin(.30), B])
        m.solid("bag", None, lambda P: rbox((P - o) @ R1.T, (0, 0, 0), (.125, .185, .048), .030) + fold(P, .0016), o - .30, o + .30, .011, .0010, sw="cloth", col=white(k["sling"]), nw=.02)
        m.solid("bag", None, lambda P: rbox((P - o) @ R1.T, (.050, 0, .030), (.090, .188, .030), .018) + fold(P, .0012), o - .30, o + .30, .011, .0010, sw="cloth", col=white(k["sling"]) * .85, nw=.02)
        if m.lod < 2:
            t = [o + R1[1] * .16 + D * .06, S + A(0, .105 * u, 0) + B * .078, S + A(.03, .085 * u, .0) + D * .058, S - D * .16 - B * .118, H + D * .20 + A(0, -.115 * u, 0) - B * .085, H + D * .14 + A(0, -.150 * u, 0) + B * .03, o - R1[1] * .16 - D * .04]
            m.tube("strap", smooth(t, m.seg(20, 10, 5)), .013, (6, 4, 3), sw="cloth", col=white(k["sling"]) * .7)
    if k.get("box"):  # somebody who brings dinner
        o = H + (S - H) * .57 + B * .315
        Rm = np.stack([-B, A(0, 1, 0), D])
        m.solid("box", None, lambda P: rbox((P - o) @ Rm.T, (0, 0, .03), (.185, .205, .215), .022) + .0016 * (np.abs(((P - o) @ Rm.T)[..., 2] - .17) < .004), o - .45, o + .45, .015, .0008, sw="white", col=white(k["box"]), nw=.04)
        for s in (-1, 1):
            t = [o + D * .15 + A(0, s * .10, 0) - B * .15, S + A(0, s * .095 * u, 0) + B * .07, S + A(.03, s * .098 * u, 0) + D * .055, S - D * .12 + A(0, s * .10 * u, 0) - B * .115, H + D * .15 + A(0, s * .125 * u, 0) - B * .09, o - D * .12 + A(0, s * .11, 0) - B * .15]
            m.tube("strap", smooth(t, m.seg(18, 9, 5)), .012, (6, 4, 3), sw="black")
    if k.get("band") and m.lod == 0:  # a reflecting stripe round the chest
        z0 = .62
        m.solid("band", None, lambda P: smax(top_(P) - .0022, np.abs((P - H) @ D - .475 * u * z0) - .024, .001), lo, hi, .0065, .0007, sw="mirror", col=white(k["band"]) * .8, nw=.02)


def face(m, k, hd, F, skin_):
    """what is told apart at five metres: eyes with lids, brows, a mouth"""
    white = lambda c: np.asarray(c, float) / .75
    skin, dark = np.asarray(k["skin"], float), np.minimum(np.asarray(k["hair"], float), .10) * .75
    if m.lod > 1:
        return
    for s in (-1, 1):
        y0, near = s * .030, m.lod == 0
        almond = lambda Q: np.abs(Q[..., 2] - .0080) - .0058 * (1 - ((Q[..., 1] - y0) / .0138) ** 2)
        box = (hd + A(.066, y0 - .017, -.006) * F, hd + A(.094, y0 + .017, .022) * F)
        if near and not k.get("glasses"):
            m.solid("eye", None, lambda P: np.maximum(ell((P - hd) / F, (.0752, y0, .0080), (.0126, .0134, .0108)), almond((P - hd) / F)) * F, *box, .0017, .00018, sw="white", col=white((.50, .46, .43)), nw=0.)
            disc = lambda Q: np.hypot(Q[..., 1] - y0 * .985, Q[..., 2] - .0084) - .0057
            m.solid("eye", None, lambda P: np.maximum(np.maximum(ell((P - hd) / F, (.0757, y0, .0080), (.0127, .0136, .0110)), almond((P - hd) / F) + .0002), disc((P - hd) / F)) * F, *box, .0015, .00018, sw="white", col=white(k.get("iris", (.045, .024, .013))), nw=0.)
            y = np.linspace(-.0128, .0128, 7); z = .0058 * (1 - (y / .0138) ** 2)
            x = .0752 + .0126 * np.sqrt(np.clip(1 - (y / .0134) ** 2 - (z / .0108) ** 2, 0, 1))
            m.tube("lash", hd + np.stack([x + .0004, y0 + y, .0080 + z + .0003], 1) * F, .0011, (4, 3, 3), sw="black")
        if k.get("cap"):
            continue                                             # it covers them
        brow = lambda Q: np.abs(Q[..., 2] - .0322 - .0032 * np.sin(np.clip((np.abs(Q[..., 1]) - .012) / .040, 0, 1) * 2.7)) - .0036 * np.clip(1.15 - (np.abs(Q[..., 1]) - .012) / .042, .1, 1)
        m.solid("brow", None, lambda P: np.maximum(np.maximum(skin_(P) - .0016, brow((P - hd) / F) * F), (np.abs(np.abs((P - hd)[..., 1]) / F - .031) - .020) * F),
                hd + A(.055, min(s * .008, s * .056), .015) * F, hd + A(.110, max(s * .008, s * .056), .050) * F, .0024 if near else .0030, .0003, sw="cloth", col=white(dark), nw=0.)
    if m.lod == 0:
        lip = lambda Q: np.abs(Q[..., 2] + .0585) - .0088 * (1 - (Q[..., 1] / .0225) ** 2) - .0016 * np.cos(Q[..., 1] * 300) * (Q[..., 2] > -.0585)
        m.solid("lips", None, lambda P: np.maximum(skin_(P) - .0006, lip((P - hd) / F) * F), hd + A(.060, -.028, -.075) * F, hd + A(.100, .028, -.042) * F, .0024, .0002, sw="skin", col=white(skin * (.94, .68, .66)), nw=0.)


LIMBS = ("thigh", "shin", "shoe", "crank", "pedal")


def limb(m, k, what):
    """A piece of a leg, for whoever pedals: thigh and shin hang from the origin, the shoe stands on the pedal in the origin, the cranks lie level round their axle.
    One does for both sides. traffic/riders.ts puts them together."""
    u, loose = k["build"], 0 if k.get("tight") else 1
    white = lambda c: np.asarray(c, float) / .75
    fold = lambda P, a, q=1.: a * np.sin(q * (44 * P[..., 2] + 34 * P[..., 0]) + 3.1 * np.sin(17 * P[..., 1] + 11 * P[..., 0])) * (.5 + .5 * np.sin(9 * P[..., 2] - 13 * P[..., 1] + 1.7))
    g, l1, l2 = .008 * loose, .440 * u, .430 * u
    if what == "thigh":
        fn = lambda P: smin(cap(P, A(0, 0, 0), A(0, 0, -l1), .088 * u + g * .6, .058 * u + g), ell(P, A(.014, 0, -l1 * .42), (.062 * u, .064 * u, .16 * u)), .05) + fold(P + 2.3, .0050 if loose else .0010) + fold(P + .4, .0025 if loose else .0004, 2.3)
        m.solid(what, None, fn, A(-.13, -.13, -l1 - .10), A(.13, .13, .12), .0115, .0011, sw="cloth", col=white(k["legs"]), nw=.02)
    elif what == "shin":
        def fn(P):
            d = cap(P, A(0, 0, 0), A(0, 0, -l2 * .90), .054 * u + g, .036 * u + g * 1.6)
            d = smin(d, ell(P, A(-.022, 0, -l2 * .30), (.050 * u, .050 * u, .105 * u)), .04)
            return d + fold(P + 2.3, .0050 if loose else .0010) + fold(P + .4, .0025 if loose else .0004, 2.3)
        m.solid(what, None, fn, A(-.12, -.11, -l2 - .06), A(.11, .11, .10), .0105, .0010, sw="cloth", col=white(k["legs"]), nw=.02)
    elif what == "shoe":
        o = A(-.045, 0, .012)

        def fn(P):
            x, y, z = (P - o)[..., 0], P[..., 1], (P - o)[..., 2]
            w = np.interp(x, (-.13, -.05, .06, .13), (.032, .034, .046, .030))
            h = np.interp(x, (-.13, -.07, -.02, .06, .13), (.075, .080, .062, .042, .024))
            d = smax(smax(np.abs(y) - w, np.abs(x) - .132, .035), smax(z - h, -z, .016), .018)
            return smin(d, cap(np.stack([x, y, z], -1), A(-.085, 0, .06), A(-.080, 0, .105), .036, .036), .02)
        m.solid(what, None, fn, o - [.17, .07, .03], o + [.17, .07, .16], .0075, .0008, sw="cloth", col=white(k["shoe"]), nw=.02)
        if m.lod == 0:
            m.solid("sole", None, lambda P: smax(fn(P) - .003, (P - o)[..., 2] - .010, .002), o - [.18, .07, .03], o + [.18, .07, .04], .006, .0008, sw="white", col=(.75, .75, .72) if sum(k["shoe"]) < 1 else (.9, .9, .88), nw=.02)
    elif what == "pedal":
        m.box("pedal", "black", (0, 0, 0), (.045, .042, .010), .003)
    else:
        for s in (-1, 1):
            m.tube("crank", [A(0, s * .050, 0), A(.170 * s, s * .064, 0)], .0085, (6, 4, 3), sw="steel")


def lamps(m, k):
    """what burns at night: a white lamp in front, a red one behind"""
    b = KINDS[k["bike"]["kind"]]
    bb, st = (A(q[0], 0, q[1]) for q in (b["bb"], b["seat"]))
    u = (st - bb) / np.linalg.norm(st - bb)
    c = grips(b)[1] + [.057, .045, .025]
    if b.get("basket"):
        c += [.247, 0, -.10]                       # in front of the basket
    if b.get("load"):
        c = A(1.175 + .055, 0, .660)               # on the head tube of the small wheel
    if b.get("motor"):
        c = grips(b)[1] + [.075, 0, -.055]
        m.solid("frame", None, lambda P: smax(np.linalg.norm((P - c)[..., 1:], axis=-1) - .031, np.abs(P[..., 0] - c[0] + .022) - .026, .012), c - .07, c + .05, .006, .0005, sw="black", nw=.03)
    m.box("head", "white", tuple(c + ([.006, 0, 0] if b.get("motor") else [0, 0, 0])), (.004, .022, .022) if b.get("motor") else (.004, .017, .017), .003)
    e = st + u * .075 + [-.032, 0, 0]
    if b.get("rack"):
        e = A(b["rear"] - .212, 0, 2 * b["R"] + .035)
        m.box("frame", "black", tuple(e + [.010, 0, 0]), (.008, .040, .022), .004)
        m.box("tail", "white", tuple(e), (.004, .036, .017), .003)
    else:
        m.box("tail", "white", tuple(e), (.005, .016, .024), .003)


def rig(k, x0):
    """what riders.ts has to know, in the game's frame: x right, y up, z ahead. `hubs`: height, place and radius of the front wheel, then of the rear one"""
    p, b = Pose(k), KINDS[k["bike"]["kind"]]
    hj = p.legs[0][0]  # the right one
    q = lambda *v: [round(float(x), 4) for x in v]
    f = b.get("Rf", b["R"]); post = np.subtract((b["seat"][0], 0, b["seat"][1]), (b["bb"][0], 0, b["bb"][1])); post /= np.linalg.norm(post)
    return dict(axle=q(b["bb"][1], b["bb"][0] - x0), hip=q(-hj[1], hj[2], hj[0] - x0), thigh=round(.440 * p.u, 4), shin=round(.430 * p.u, 4), crank=.170, foot=.116,
                post=[round(float(x), 4) for x in post[[2, 0]]], hubs=[q(f, b["front"] - x0, f), q(b["R"], b["rear"] - x0, b["R"])], top=round(float(p.head[2] + .15), 2))


def fit(dst):
    """What somebody who poses other bodies on these bicycles has to know (track PLAYER): contacts.json in the game's frame, and each bicycle alone, cranks level with the right one
    behind, as an .obj in Blender's frame (front -Y, z up, their right at -X)."""
    from kerb_export import part
    q = lambda v, x0: [round(float(x), 4) for x in (-v[1], v[2], v[0] - x0)]
    out = {}
    for i, k in enumerate(LOOKS):
        b, B = KINDS[k["bike"]["kind"]], k["bike"]; x0 = (b["rear"] + b["front"]) / 2
        bb, st = (A(q_[0], 0, q_[1]) for q_ in (b["bb"], b["seat"]))
        w = (st - bb) / np.linalg.norm(st - bb); top = st + w * (b["post"] + B.get("up", 0)); c = grips(b)[1]
        hands = []
        for s in (-1, 1):  # the right one first
            if b["bar"] == "drop":
                at, along, r = c + [.105, s * .212, .030], A(1, 0, 0), .012
            else:
                sweep, half = bars(b)
                q2, q3 = c + [-sweep * .35, s * (half - .09), .020], c + [-sweep, s * half, .008]
                along = (q3 - q2) / np.linalg.norm(q3 - q2); at, r = q3 - along * .045, .0165
            hands.append(dict(at=q(at, x0), along=q(along, 0), radius=r))
        out[f"cyclist.v{i}"] = dict(kind=B["kind"], sit=q(top + [-.075, 0, .040], x0), saddle=dict(front=q(top + [.140, 0, .034], x0), rear=q(top + [-.135, 0, .044], x0), wide=.14 if b["bar"] == "drop" else .184, post=q(w, 0), room=[-.08, .10]),
                                    hands=hands, bar=b["bar"], axle=q(bb, x0), crank=.170, pedal=dict(side=.116, half=[.042, .010, .045], sole=.012), hubs=rig(k, x0)["hubs"],
                                    box=[q(A(.455, .30, .335), x0), q(A(1.16, -.30, .735), x0)] if b.get("load") else None)
        m = Kerb(dict(seed=600 + i, h=2., lean=0), 0)
        bicycle(m, dict(B, crank=0)); m.out = [(*z[:2], rot(np.asarray(z[2], float) - A(x0, 0, 0), "z", -90), *z[3:]) for z in m.out]
        m.save(dst / f"bike.v{i}.npz")
        with open(dst / f"bike.v{i}.obj", "w") as f:
            n = 1
            for v, t, *_ in part(dst / f"bike.v{i}.npz").values():
                f.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in v); f.writelines("f %d %d %d\n" % tuple(p + n) for p in np.asarray(t)); n += len(v)
        (dst / f"bike.v{i}.npz").unlink()
    (dst / "contacts.json").write_text(json.dumps(out, indent=1))


def smooth(p, n):
    """a soft curve through points"""
    p = np.array(p, float)
    e = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for t in np.linspace(0, len(p) - 1 - 1e-6, n):
        i = int(t); f = t - i
        a, b, c, d = e[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(out)


def turned(m, x0):
    """front from +x to -Y, the middle between the axles to the origin; what they wear on top gets its colour in the game"""
    m.out = [(q[0], {"top": "rider_top", "head": "rider_head", "tail": "rider_tail"}.get(q[0], "rider"), *q[2:]) for q in m.out]
    for i, q in enumerate(m.out):
        v, n = (rot(np.asarray(z, float), "z", -90) for z in (q[2] - A(x0, 0, 0), q[4]))
        m.out[i] = (*q[:2], v, q[3], n, *q[5:])


BONES = ("body", "front", "rear", "thigh", "thigh", "shin", "shin", "shoe", "shoe", "crank", "pedal", "pedal", "seat")  # of two the right one first
OF_PERSON = ("thigh", "shin", "shoe")
KIND = dict(rider=0, rider_top=1, rider_head=2, rider_tail=3)  # 4: other cloth, 5: skin
SCALE = 2.2


def shade_of(v, n, V, F, rays=48, far=.55):
    """how much of the sky each point sees past the rest of the thing"""
    from embreex import rtcore_scene as rs
    from embreex.mesh_construction import TriangleMesh
    sc = rs.EmbreeScene(); TriangleMesh(sc, V[F].astype(np.float32))
    g = np.random.default_rng(3); out = np.zeros(len(v))
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    for _ in range(rays):
        d = n + (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))(g.normal(size=v.shape)) * .99
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        t = sc.run((v + n * .004).astype(np.float32), d.astype(np.float32), dists=np.full(len(v), far, np.float32), query="DISTANCE")
        out += np.clip(np.where(t < far * .999, t / far, 1), 0, 1) ** .6
    return out / rays


def pack(src, dst):
    """One file for all: the length of a JSON text (uint32), the text, then for each look its corners and its triangles (uint16).
    A corner takes 20 bytes: place (3 x int16, / 32767 * SCALE), bone, kind (2 x uint8), direction (3 x int8), light from the sky (uint8), place on the sheet (2 x uint16), colour (3 x uint8), 0."""
    import glb
    import kerb_sheet
    from kerb_export import part
    cloth, skin = (kerb_sheet.swatch(w, 1)[0] for w in ("cloth", "skin"))
    looks, blob = [], bytearray()
    for i in range(len(LOOKS)):
        n, verts, tris, forms, at = f"cyclist.v{i}", [], [], [], 0
        J = json.loads((src / f"{n}.json").read_text())
        for lod in (0, 1, 2):
            cols, idx, base = [], [], 0
            # the bicycle first, then who sits on it: somebody else can sit there
            parts = [("lamps", 0), *((w, b) for b, w in enumerate(BONES) if w not in OF_PERSON), ("person", 0), *((w, b) for b, w in enumerate(BONES) if w in OF_PERSON)]
            for w, bone in parts:
                if w == "person":
                    alone = sum(len(t) for t in idx) * 3
                P = part(src / (f"{n}.l{lod}.npz" if w == "body" else f"{n}.{w}.l{lod}.npz"))
                V, F, k = [], [], 0
                for v, t, *_ in P.values():
                    V.append(v); F.append(np.asarray(t) + k); k += len(v)
                V, F = np.concatenate(V), np.concatenate(F)
                if w == "body":  # it stands in the shade of the person and the other way round
                    Q = part(src / f"{n}.person.l{lod}.npz"); whole, k = [[V], [F]], len(V)
                    for v, t, *_ in Q.values():
                        whole[0].append(v); whole[1].append(np.asarray(t) + k); k += len(v)
                    whole = [np.concatenate(z) for z in whole]
                for slot, (v, t, nn, uv, c) in P.items():
                    kind = np.full(len(v), KIND[slot])
                    if slot == "rider":
                        kind[np.abs(uv - cloth).max(1) < 1e-4] = 4
                        kind[np.abs(uv - skin).max(1) < 1e-4] = 5
                    ao = shade_of(v, nn, *whole) if w in ("body", "person") and lod < 2 else np.ones(len(v))
                    if w == "thigh":
                        ao = np.interp(v[:, 2], (-.22, -.02), (1, .72))
                    g = lambda q: np.stack([-q[:, 0], q[:, 2], -q[:, 1]], 1)  # to the game's frame
                    m = g(np.nan_to_num(nn)); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
                    a = np.zeros(len(v), [("p", "<i2", 3), ("b", "u1", 2), ("n", "i1", 3), ("o", "u1"), ("t", "<u2", 2), ("c", "u1", 4)])
                    a["p"] = np.round(g(v) / SCALE * 32767); a["b"][:, 0] = bone; a["b"][:, 1] = kind
                    a["n"] = np.round(m * 127); a["o"] = np.round(np.clip(ao, 0, 1) * 255)
                    a["t"] = np.round(np.stack([uv[:, 0], 1 - uv[:, 1]], 1).clip(0, 1) * 65535); a["c"][:, :3] = np.round(np.clip(c, 0, 1) * 255)
                    (a,), f2 = glb.weld([a], np.asarray(t))
                    cols.append(a); idx.append(f2 + base); base += len(a)
            f = np.concatenate(idx)
            forms.append([sum(len(t) for t in tris) * 3, len(f) * 3, alone])
            verts.append(np.concatenate(cols)); tris.append(f + at); at += base
        assert at < 65536
        v, t = np.concatenate(verts).tobytes(), np.concatenate(tris).astype("<u2").tobytes()
        looks.append(dict(key=n, **J["rig"], length=J["length"], corners=[len(blob), at], tris=[len(blob) + len(v), len(t) // 2], forms=forms))
        blob += v + t + b"\0" * (-len(t) % 4)
        print(n, [f[1] // 3 for f in forms], at, flush=True)
    head = json.dumps(dict(scale=SCALE, looks=looks), separators=(",", ":")).encode(); head += b" " * (-len(head) % 4)
    data = len(head).to_bytes(4, "little") + head + blob
    dst = dst / f"riders.{hashlib.sha256(data).hexdigest()[:8]}.bin"
    t = dst.with_name(f".{dst.name}.tmp"); t.write_bytes(data); t.replace(dst)
    print(dst, f"{len(data) / 1e6:.2f} MB")


if __name__ == "__main__":
    if "--pack" in sys.argv:
        sys.exit(pack(Path(sys.argv[1]), Path(sys.argv[3])))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    if "--fit" in sys.argv:
        sys.exit(fit(out))
    for i, k in enumerate(LOOKS):
        if len(sys.argv) > 2 and str(i) not in sys.argv[2:]:
            continue
        b = KINDS[k["bike"]["kind"]]; x0 = (b["rear"] + b["front"]) / 2; Rf = b.get("Rf", b["R"])
        n = []
        for lod in (0, 1, 2):
            new = lambda: Kerb(dict(seed=600 + i, h=2., lean=0), lod)
            save = lambda m, w: sum(a for a, _ in m.save(out / f"cyclist.v{i}{w}.l{lod}.npz").values())
            m = new(); bicycle(m, dict(k["bike"], nowheels=1, nocrank=1, noseat=1)); turned(m, x0); n.append(save(m, ""))
            m = new(); seat(m, b, k["bike"], *(A(q[0], 0, q[1]) for q in (b["seat"], b["bb"])), np.random.default_rng(k["bike"]["seed"] + 40)); turned(m, x0); n.append(save(m, ".seat"))
            m = new(); rider(m, k); turned(m, x0); n.append(save(m, ".person"))
            m = new(); lamps(m, k); turned(m, x0); save(m, ".lamps")
            for w, R, hub, motor in (("front", Rf, .028, 0), ("rear", b["R"], .032, b.get("motor", 0))):
                m = new(); wheel(m, 0, R, b["tyre"], k["bike"]["rim"], hub, 0, motor)
                m.out = [(*q[:2], np.asarray(q[2], float) - A(0, 0, R), *q[3:]) for q in m.out]
                turned(m, 0); n.append(save(m, "." + w))
            for w in LIMBS:
                m = new(); limb(m, k, w); turned(m, 0); n.append(save(m, "." + w))
        (out / f"cyclist.v{i}.json").write_text(json.dumps(dict(rig=rig(k, x0), length=round(b["front"] - b["rear"] + Rf + b["R"], 3))))
        print(f"cyclist.v{i}", n, flush=True)

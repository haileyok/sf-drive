"""Blender, CPU: the towers of Russian Hill for the engine (blender/landmarks/russian_hill.py), with tinted glass where photos show it. On the four
floors over the ground floor a flat behind every stretch of windows: a floor of boards, a painted ceiling and back wall 4.2 m in, a lamp on the
ceiling that burns on the hours of whoever lives there (a fifth of the flats dark at any hour, some only early in the morning), one point light
inside for each flat. From the fifth floor up (nobody looks into a flat that high from the street) an opaque skin 0.3 m behind the glass, each
stretch of a flat lit on its hours, warm (lm_skin)."""
import random

import landmarks_engine as LE
import lkit
import lm_offices as LO
import lm_skin as SK
import russian_hill as RH

FLAT = 11.0          # metres of window to a flat
LOW = 4              # floors over the ground floor with flats behind the glass, the skin above


def home_hours(r):
    x = r.random()
    if x < .2:
        return None
    if x < .24:
        return (0, 24)
    if x < .33:
        return (r.choice((5.5, 6, 6.5)), r.choice((7.5, 8, 8.5)))
    return (r.choice((16.5, 17, 17.5, 18, 18, 18.5, 19, 19.5, 20, 21)), r.choice((21.5, 22, 22.5, 23, 23, 23.5, 23.75)))


def mats():
    return dict(floor=LE.wood(), wall=LE.paint(), ceiling=LE.paint(), lamp=LE.lamp_mat("lme_home_lamp", 2500))


def flats(B, M, T, r):
    depth = {"punch": T.get("depth", .25) + .1, "ribbon": T.get("rec", 1.2) + .1, "piers": 1.4}[T["style"]]
    inner, back = RH.inset(T["ring"], depth), RH.inset(T["ring"], depth + 4.2)
    paints = ((.80, .78, .72), (.86, .84, .80), (.74, .70, .62), (.70, .74, .72), (.82, .76, .66), (.62, .60, .58))
    for k, (z0, z1) in enumerate(RH.floors(T)[:LOW]):
        zc = z1 - .32
        with B.paint((.42, .30, .20), .05):
            B.flat([inner, back], z0 + .02, M["floor"])
        with B.paint((.86, .85, .82), 0):
            B.flat([inner, back], zc, M["ceiling"], up=False)
        for a, b in RH.edges(back):
            w = lkit.Wall(B, a, b)
            n = max(1, round(w.L / FLAT))
            for i in range(n):
                u0, u1 = w.L * i / n, w.L * (i + 1) / n
                with B.paint(r.choice(paints), .03):
                    w.rect(u0, u1, z0, zc, M["wall"])
                h = home_hours(r)
                u = (u0 + u1) / 2
                B.word = LE.word(h)
                with B.paint((1, 1, 1), 0):
                    p = [w.P(u + du, zc - .01, dd) for du, dd in ((-.2, 1.9), (.2, 1.9), (.2, 2.3), (-.2, 2.3))]
                    B.raw(p[::-1], [[0, 1, 2, 3]], [[(0, 0)] * 4], M["lamp"])
                B.word = 0
                LE.light("point", w.P(u, zc - .25, 2.1), 1100, h, f"lamp of a flat in {T['name']}", kelvin=2700, inside=True, radius=.12)


def build(B):
    LE.engine_mode(windows=True)
    RH.GLASS.update(summit=LO.glass("lme_glass_summit", (.30, .30, .28)), royal=LO.glass("lme_glass_royal", (.34, .36, .36)),
                    green_hill=LO.glass("lme_glass_green_hill", (.42, .44, .44)))
    RH.build(B)
    M = mats()
    for T in RH.TOWERS:
        flats(B, M, T, random.Random(T["key"]))
        skin(B, T)


def skin(B, T):
    """the skin 0.3 m behind the glass of each side (punched windows: the frame's depth; ribbons and balconies: set back by `rec`)"""
    ring = SK.ccw(T["ring"])
    n = len(ring)
    ds = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        if T["style"] == "punch":
            d = T.get("depth", .25) + .05
        elif T["style"] == "ribbon":
            d = T.get("rec", 1.2)
        else:
            bal = T.get("balcony")
            d = 1.3 if bal and bal(a, b) else T["rec"]
        ds.append(d + SK.GAP)
    R = SK.inset_edges(ring, ds)
    floors = [(z0, z1 - .3, z1, lambda z: R, "home", k) for k, (z0, z1) in enumerate(RH.floors(T)) if k >= LOW]
    SK.skin(B, T["key"], floors, kind="home")

"""More printed things: price tags, awnings, hanging signs, building sites, menus, coffee, records, paintings. Read in by labels.py."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from labels import aged, chalk, chalkbase, eaten, ink_on, label, noise

W, K = "#f4f1e8", "#17181a"


def ring(cx, cy, r, n=40, a0=0.0, a1=360.0, ry=None):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + (ry or r) * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


@label("tag", 90, 56, 2.2, 14)
def tag(c, i):
    bg = ["#f2ecdc", "#ffffff", "#e8dcc0", "#f6e34a", "#f2ecdc", "#26292c", "#ffffff", "#d8452e", "#f6e34a", "#e8dcc0", "#26292c", "#f2ecdc", "#ffffff", "#f3c9c0"][i]
    fg = W if i in (5, 7, 10) else "#1c1b19"
    a, b = [("$28", "stoneware mug"), ("$145", "wool · one size"), ("$64", "hand-dyed"), ("2 for $9", "any cookie"), ("$4.50", "each"), ("$12", "a slice"), ("$320", "it is a very good lamp"), ("40% OFF", "everything on this shelf"), ("NEW", "just came in"),
            ("$36", "made upstairs"), ("$18", "per bag, whole bean"), ("$85", "sizes 36 to 45"), ("$7", "please touch"), ("$52", "one left")][i]
    c.rect(0, 0, 90, 56, bg)
    if i % 3 == 0:
        c.hand(45, 22, a, "PermanentMarker", 23, fg, -1.5, fit=80), c.hand(45, 43, b, "CaveatBrush", 12, fg, 1, fit=80)
    else:
        c.text(45, 23, a, "DMSerifDisplay" if i % 3 == 1 else "ArchivoBlack", 26 if i % 3 == 1 else 21, fg, "mm", 80), c.text(45, 44, b, "Inter", 6.4, fg, "mm", 80)
        c.rect(3, 3, 84, 50, None, fg, .5, 2)
    aged(c, .1, .08)


@label("aw", 2400, 190, .6, 8, alpha=True)
def aw(c, i):
    """what stands on the valance of an awning, white so that a tint can colour it"""
    t, f, s = [("THE QUIET OVEN  ·  BREAD & PASTRY", "PlayfairDisplay", 104), ("HALYARD HARDWARE", "AlfaSlabOne", 118), ("Lucky Fern Florist", "Pacifico", 112), ("SUNSET FISH CO.", "BebasNeue", 150), ("DELI  ·  SANDWICHES  ·  COLD BEER", "Oswald", 112),
               ("NO. 7 DRY CLEANING  ·  ALTERATIONS", "BarlowCondensed-Bold", 116), ("Pearl Alley Books", "DMSerifDisplay", 122), ("OSTRICH & DAUGHTERS, TAILORS", "Limelight", 100)][i]
    c.text(1200, 95, t, f, s, "#f6f3ea", "mm", 2200)
    eaten(c, .22, 160, .12)


def steam(c, x, y, h, col, w):
    for q in (-1, 0, 1):
        c.line([(x + q * h * .34 + math.sin(t * 5 + q) * h * .09, y - h * t) for t in np.linspace(0, 1, 14)], col, w)


@label("blade", 600, 600, .85, 10)
def blade(c, i):
    """hanging signs; the outer 30 mm may be cut away by a round board"""
    bg, fg, x = [("#1f3b33", "#e9d9ae", None), ("#f1ead9", "#a8281e", None), ("#1d2f52", "#f2ead6", None), ("#14161a", "#d9a441", None), ("#e9e2cf", "#1f4f6b", None), ("#7a1f1c", "#f0e2bf", None), ("#f4d24a", "#1a1a1a", None), ("#e8e6df", "#20242a", None), ("#0f4a4d", "#f3e7c9", None),
                 ("#c8452c", "#fbf0dc", None)][i]
    c.rect(0, 0, 600, 600, bg)
    if i == 0:  # coffee
        c.poly([(190, 250), (410, 250), (385, 400), (350, 430), (250, 430), (215, 400)], fg), c.line(ring(415, 315, 42, 24, -80, 95), fg, 18), c.oval(300, 452, 150, 14, fg), steam(c, 300, 230, 90, fg, 9)
        c.text(300, 515, "FOG LAMP", "DMSerifDisplay", 62, fg, "mm")
    elif i == 1:  # scissors
        for s in (-1, 1):
            c.poly([(300 + s * 14, 300), (300 - s * 78, 90), (300 - s * 52, 96), (300 + s * 34, 290)], fg), c.line(ring(300 + s * 66, 392, 46, 40, ry=58), fg, 19), c.line([(300 + s * 14, 290), (300 + s * 50, 345)], fg, 22)
        c.oval(300, 292, 9, 9, bg), c.text(300, 512, "MARGUERITE CUTS", "Oswald", 44, fg, "mm", 400)
    elif i == 2:  # tooth
        P = [(210, 150), (260, 128), (300, 146), (340, 128), (390, 150), (408, 220), (392, 300), (372, 410), (346, 420), (328, 320), (300, 290), (272, 320), (254, 420), (228, 410), (208, 300), (192, 220)]
        c.poly(P, fg), c.text(300, 500, "MOLAR & MOLAR", "PlayfairDisplay", 50, fg, "mm", 420)
    elif i == 3:  # key
        c.line(ring(210, 260, 66), fg, 30), c.rect(272, 246, 210, 30, fg), c.rect(410, 270, 26, 54, fg), c.rect(454, 270, 26, 40, fg)
        c.text(300, 440, "KEYS", "AlfaSlabOne", 96, fg, "mm"), c.text(300, 515, "locks · worries", "Inter", 28, fg, "mm")
    elif i == 4:  # fish
        c.poly(ring(275, 270, 150, 40, ry=78) + [], fg), c.poly([(395, 270), (500, 195), (478, 270), (500, 345)], fg), c.oval(190, 250, 13, 13, bg), c.line(ring(150, 270, 90, 16, -36, 36), bg, 7)
        for q in range(3):
            c.line(ring(235 + q * 48, 270, 40, 12, -50, 50), bg, 5)
        c.text(300, 450, "SUNSET FISH", "BebasNeue", 82, fg, "mm", 400)
    elif i == 5:  # book
        for s in (-1, 1):
            c.poly([(300, 190), (300 + s * 150, 160), (300 + s * 150, 370), (300, 400)], fg)
            for q in range(5):
                c.line([(300 + s * 22, 222 + q * 32), (300 + s * 128, 200 + q * 32)], bg, 6)
        c.text(300, 480, "PEARL ALLEY", "DMSerifDisplay", 60, fg, "mm", 420)
    elif i == 6:  # noodles
        c.poly([(150, 290), (450, 290), (420, 390), (360, 430), (240, 430), (180, 390)], fg)
        for q in range(8):
            c.line([(200 + q * 28 + math.sin(t * 6 + q) * 9, 288 - 80 * t) for t in np.linspace(0, 1, 10)], fg, 9)
        c.line([(330, 260), (470, 90)], "#a8281e", 11), c.line([(352, 262), (500, 110)], "#a8281e", 11), c.text(300, 505, "NOODLE NOODLE", "Bungee", 40, fg, "mm", 430)
    elif i == 7:  # spectacles
        for s in (-1, 1):
            c.line(ring(300 + s * 95, 270, 74), fg, 17), c.line([(300 + s * 168, 262), (300 + s * 220, 236)], fg, 15)
        c.line(ring(300, 268, 24, 12, 180, 360), fg, 14), c.text(300, 430, "SQUINT", "Syne", 84, fg, "mm", 420), c.text(300, 495, "eyes examined kindly", "Inter", 24, fg, "mm")
    elif i == 8:  # anchor
        c.rect(290, 190, 20, 230, fg), c.line(ring(300, 165, 26), fg, 14), c.rect(235, 222, 130, 18, fg), c.line(ring(300, 300, 122, 30, 20, 160), fg, 20)
        for s in (-1, 1):
            c.poly([(300 + s * 132, 300), (300 + s * 92, 352), (300 + s * 140, 368)], fg)
        c.text(300, 500, "THE LEE SHORE", "Rye", 48, fg, "mm", 400)
    else:  # pretzel and beer
        c.rect(215, 190, 130, 220, fg, r=10), c.line(ring(352, 300, 56, 24, -80, 80), fg, 20)
        for q in range(5):
            c.oval(225 + q * 28, 186, 26, 24, fg)
        for q in range(3):
            c.rect(238 + q * 32, 240, 14, 140, bg, r=5)
        c.text(300, 482, "DOG'S BREAKFAST", "Righteous", 46, fg, "mm", 420), c.text(300, 530, "taproom", "Inter", 26, fg, "mm")
    aged(c, .2, .3)


@label("site", 600, 450, .85, 9)
def site(c, i):
    """signs of a building site"""
    if i == 0:
        c.rect(0, 0, 600, 450, "#f4f2ea"), c.rect(0, 0, 600, 122, "#d2551e"), c.text(300, 62, "SIDEWALK CLOSED", "BarlowCondensed-Bold", 92, "#111", "mm", 560)
        c.text(300, 210, "USE OTHER SIDE", "BarlowCondensed-Bold", 84, "#111", "mm", 540), c.poly([(130, 330), (380, 330), (380, 285), (490, 350), (380, 415), (380, 370), (130, 370)], "#111")
    elif i == 1:
        c.rect(0, 0, 600, 450, "#f4f2ea"), c.rect(0, 0, 600, 150, "#111"), c.oval(300, 75, 200, 58, "#c4201a", "#f4f2ea", 6), c.text(300, 74, "DANGER", "ArchivoBlack", 78, W, "mm")
        c.text(300, 225, "CONSTRUCTION AREA", "Oswald", 62, "#111", "mm", 540), c.text(300, 310, "KEEP OUT", "Oswald", 92, "#111", "mm"), c.text(300, 398, "PELIGRO · ÁREA DE CONSTRUCCIÓN", "Oswald", 32, "#111", "mm", 540)
    elif i == 2:
        c.rect(0, 0, 600, 450, "#1c4f94"), c.oval(110, 160, 72, 62, W), c.rect(20, 176, 180, 24, W, r=8), c.text(390, 105, "HARD HATS", "ArchivoBlack", 56, W, "mm", 340), c.text(390, 175, "VESTS · BOOTS", "ArchivoBlack", 40, W, "mm", 340)
        c.text(300, 290, "MUST BE WORN BEYOND THIS POINT", "Oswald", 42, W, "mm", 560), c.text(300, 370, "(yes, also for photos)", "Inter", 30, W, "mm")
    elif i == 3:
        c.rect(0, 0, 600, 450, W), c.text(300, 70, "NO PARKING", "ArchivoBlack", 74, "#c4201a", "mm", 560), c.text(300, 140, "TOW-AWAY", "ArchivoBlack", 60, "#c4201a", "mm")
        c.rect(40, 188, 520, 4, "#c4201a"), c.text(300, 235, "MON TO FRI   7AM – 6PM", "BarlowCondensed-Bold", 56, "#111", "mm", 520), c.hand(300, 310, "1/6  thru  3/28", "PermanentMarker", 56, "#1b2f7a", -1.5), c.text(300, 392, "PERMIT 26-TC-04417 · 555-0171", "IBMPlexMono-Medium", 25, "#111", "mm")
    elif i == 4:
        c.rect(0, 0, 600, 450, "#f3c81f"), c.text(300, 90, "CAUTION", "ArchivoBlack", 92, "#111", "mm"), c.rect(30, 150, 540, 6, "#111"), c.text(300, 235, "OVERHEAD WORK", "Oswald", 70, "#111", "mm", 540), c.text(300, 335, "TRUCKS TURNING", "Oswald", 70, "#111", "mm", 540), c.text(300, 410, "crane operator is new", "Inter", 26, "#111", "mm")
    elif i == 5:  # permit sheets in a plastic sleeve
        c.rect(0, 0, 600, 450, "#8f7c58")
        for x, y, w, h, t in ((30, 26, 250, 330, "BUILDING PERMIT"), (302, 40, 262, 190, "JOB CARD"), (310, 252, 250, 170, "TREE NOTICE")):
            c.rect(x + 4, y + 5, w, h, "#4a4030"), c.rect(x, y, w, h, ("#f6f3ea", "#f0dd8a", "#dfe9e0")[(x > 100) + (y > 200)]), c.text(x + w / 2, y + 26, t, "RobotoCondensed", 24, "#111", "mm"), c.paras(x + 14, y + 52, w - 28, int((h - 70) / 11), 4.4, 10)
    elif i == 6:
        c.rect(0, 0, 600, 450, "#0f1720"), c.text(40, 60, "HALYARD & ROE", "Syne", 60, W, "lm", 520), c.text(40, 118, "BUILDERS SINCE TUESDAY", "Inter", 26, "#e09a3a", "lm"), c.text(40, 215, "Questions about the noise?", "Inter", 34, W, "lm"), c.text(40, 285, "555-0144", "ArchivoBlack", 84, "#e09a3a", "lm")
        c.text(40, 370, "Our model answers in under a second.", "Inter", 24, W, "lm"), c.text(40, 404, "Our people answer on Thursdays.", "Inter", 24, W, "lm")
    elif i == 7:
        c.rect(0, 0, 600, 450, "#1f7a3f"), c.poly([(110, 120), (240, 120), (240, 80), (330, 150), (240, 220), (240, 180), (110, 180)], W), c.text(300, 300, "PEDESTRIANS", "ArchivoBlack", 66, W, "mm", 540), c.text(300, 380, "covered walkway", "Inter", 42, W, "mm")
    else:
        c.rect(0, 0, 600, 450, W), c.text(300, 80, "POST NO BILLS", "AlfaSlabOne", 62, "#111", "mm", 560)
        for q in range(3):
            c.text(300, 190 + q * 92, "POST NO BILLS", "AlfaSlabOne", 62, ("#111", "#3a3a3a", "#6a6a68")[q], "mm", 560)
    if i != 8:
        for x in (16, 584):
            for y in (16, 434):
                c.oval(x, y, 5, 5, "#8b8880")
    aged(c, .28, .4)


def towers(c, sky0, sky1, seed, ground):
    """a developer's picture of the future"""
    h, w = c.im.size[1], c.im.size[0]
    t = np.linspace(0, 1, h)[:, None, None]
    a = np.array([int(sky0[i:i + 2], 16) for i in (1, 3, 5)]) * (1 - t) + np.array([int(sky1[i:i + 2], 16) for i in (1, 3, 5)]) * t
    n = noise((h, w), seed, 4)[..., None]
    a = np.broadcast_to(a, (h, w, 3)) + (n - .5) * 46
    c.im = Image.fromarray(np.dstack([np.clip(a, 0, 255), np.full((h, w), 255)]).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)
    r = np.random.default_rng(seed)
    for q in range(16):
        x, b, ht = r.uniform(900, 2350), r.uniform(70, 190), r.uniform(180, 520)
        c.rect(x, 1000 - ht, b, ht, tuple(int(v) for v in np.array([150, 160, 172]) + r.uniform(-14, 14)))
    for x, b, ht, col in ((1300, 300, 760, "#dfe3e2"), (1560, 250, 560, "#c9b79a"), (1790, 330, 660, "#e9ebe8")):
        c.rect(x, 1000 - ht, b, ht, col), c.rect(x + b * .72, 1000 - ht, b * .28, ht, (30, 40, 60, 60))
        for v in range(int(ht / 34) - 1):
            c.rect(x + 8, 1000 - ht + 14 + v * 34, b - 16, 20, "#5d7f95" if (v * 7 + x) % 5 else "#f3d58c")
            c.rect(x - 8, 1000 - ht + 36 + v * 34, b * .5, 4, "#ffffff")
    for q in range(26):
        x, s = r.uniform(880, 2380), r.uniform(26, 62)
        for _ in range(7):
            c.oval(x + r.normal(0, s * .5), 985 - s + r.normal(0, s * .3), s * .55, s * .5, tuple(int(v) for v in np.array([86, 128, 62]) * r.uniform(.75, 1.35)) + (225,))
    c.rect(0, 1000, 2400, 200, ground)
    for q in range(22):  # very happy people
        x, s = r.uniform(900, 2350), r.uniform(46, 64)
        c.rect(x, 1080 - s, s * .3, s * .8, tuple(int(v) for v in r.uniform(60, 230, 3)), r=5), c.oval(x + s * .15, 1080 - s * 1.12, s * .13, s * .15, "#c49a7c")


@label("hoard", 2400, 1200, .48, 3)
def hoard(c, i):
    """prints on the plywood round a site"""
    if i == 0:
        towers(c, "#7fb2d6", "#f3e3c6", 11, "#b9b4a6"), c.rect(0, 0, 800, 1200, "#12313a"), c.text(70, 200, "THE", "PlayfairDisplay", 110, "#e9cf9c", "lm"), c.text(70, 330, "HALYARD", "PlayfairDisplay", 150, "#e9cf9c", "lm", 680)
        c.text(70, 520, "214 residences.", "Inter", 62, W, "lm"), c.text(70, 600, "One tree.", "Inter", 62, W, "lm"), c.text(70, 860, "LEASING FALL 2027", "Oswald", 64, "#e9cf9c", "lm"), c.text(70, 950, "studios from a deep breath", "Inter", 36, W, "lm"), c.text(70, 1090, "555-0190", "Inter", 60, W, "lm")
    elif i == 1:
        towers(c, "#e58f6a", "#f6dcae", 23, "#cfc4ae"), c.rect(0, 0, 2400, 170, "#f4f1e8"), c.text(80, 88, "Imagine living here.  (We generated the people.)", "DMSerifDisplay", 104, "#1b1b1b", "lm", 2240), c.rect(80, 800, 700, 300, "#f4f1e8"), c.text(120, 880, "MARSH & MERIDIAN", "Syne", 58, "#c8452c", "lm", 620), c.text(120, 980, "homes · offices · a podcast room", "Inter", 36, "#222", "lm", 620)
        c.text(120, 1050, "marshmeridian.example", "Inter", 34, "#222", "lm")
    else:
        c.rect(0, 0, 2400, 1200, "#e8b93a")
        for q, col in enumerate(("#c8452c", "#17465a", "#f4f1e8", "#2f7a5c", "#17465a", "#c8452c", "#f4f1e8")):
            x = 260 + q * 320
            c.poly(ring(x, 640 + (q % 3) * 120, 250, 50, 180 * (q % 2), 180 + 180 * (q % 2)), col), c.oval(x + 60, 330 + (q * 97 % 300), 60 + q * 9 % 50, 60 + q * 9 % 50, ("#17465a", "#f4f1e8", "#c8452c")[q % 3])
        c.text(1200, 1090, "WALL BY THE SIXTH GRADE OF LARKSPUR SCHOOL", "BebasNeue", 96, "#17465a", "mm", 2200)
    aged(c, .25, .3)


MENU = [("COFFEE", [("drip", "4.00"), ("espresso", "3.75"), ("cortado", "4.75"), ("cappuccino", "5.25"), ("oat flat white", "5.75"), ("pour over", "6.50"), ("cold brew", "5.50")]), ("NOT COFFEE", [("matcha", "6.25"), ("chai, slow", "5.75"), ("lemon ginger", "4.50"), ("steamer", "3.50")]),
        ("EAT", [("morning bun", "5.50"), ("miso egg toast", "11"), ("almond croissant", "6.25"), ("banana bread", "4.75"), ("yesterday's scone", "2"), ("granola, yogurt", "9")])]


@label("mboard", 1000, 640, .85, 4)
def mboard(c, i):
    if i == 0:
        chalkbase(c, "#1c201f")
        for j, (h, l) in enumerate(MENU):
            chalk(c, 175 + j * 325, 60, h, "PermanentMarker", 46, "#e6c35a", fit=290)
            for q, (a, b) in enumerate(l):
                c.hand(40 + j * 325, 140 + q * 66, a, "GochiHand", 38, "#ecebe4", a="lm", fit=196), c.hand(318 + j * 325, 140 + q * 66, b, "GochiHand", 40, "#8fc7d8", a="rm")
    elif i == 1:
        c.rect(0, 0, 1000, 640, "#efe9dc"), c.text(500, 70, "THE QUIET OVEN", "DMSerifDisplay", 74, "#1f3b33", "mm")
        for j, (h, l) in enumerate(MENU):
            c.text(40 + j * 325, 150, h, "Oswald", 32, "#c8452c", "lm")
            for q, (a, b) in enumerate(l):
                c.text(40 + j * 325, 205 + q * 54, a, "Inter", 27, "#222", "lm", 186), c.text(300 + j * 325, 205 + q * 54, b, "Inter", 27, "#222", "rm")
    elif i == 2:
        c.rect(0, 0, 1000, 640, "#a8281e"), c.rect(18, 18, 964, 604, None, "#f0d48a", 5), c.text(500, 80, "NOODLE NOODLE", "Bungee", 62, "#f0d48a", "mm")
        for q, (a, b) in enumerate((("1  hand-pulled, beef", "15"), ("2  hand-pulled, no beef", "14"), ("3  cold sesame", "12"), ("4  dumplings (8)", "11"), ("5  scallion pancake", "8"), ("6  soup only", "6"), ("7  whatever Mei says", "13"))):
            c.text(70, 165 + q * 62, a, "Oswald", 38, W, "lm"), c.text(930, 165 + q * 62, b, "Oswald", 38, "#f0d48a", "rm")
    else:
        c.rect(0, 0, 1000, 640, "#0c0e12"), c.rect(0, 0, 1000, 110, "#1c6e5e"), c.text(40, 55, "ORDER HERE  ·  or ask a person", "Inter", 44, W, "lm")
        for q in range(6):
            x, y = 40 + q % 3 * 315, 140 + q // 3 * 245
            c.rect(x, y, 290, 220, "#1b2027", r=14), c.oval(x + 145, y + 84, 62, 62, ("#c98b4a", "#7a9a4a", "#b5563a", "#d9b36a", "#6b4a34", "#c9ced2")[q]), c.oval(x + 145, y + 80, 46, 46, ("#e2ba82", "#a9c37a", "#d98a6a", "#efd6a2", "#8f6a4c", "#eceff1")[q])
            c.text(x + 18, y + 184, ("bowl", "greens", "wrap", "bagel", "mocha", "oat")[q], "Inter", 30, W, "lm"), c.text(x + 272, y + 184, ("14", "12", "13", "6", "6.5", "5.5")[q], "Inter", 30, "#7fd8c2", "rm")
    aged(c, .1, .1)


@label("cbag", 130, 210, 1.8, 6)
def cbag(c, i):
    """the face of a bag of coffee beans"""
    bg = ["#e8dfcc", "#1d2024", "#c8452c", "#2f5f6b", "#e0a93c", "#d8c9d2"][i]
    fg = ink_on(bg)
    c.rect(0, 0, 130, 210, bg)
    n, o, t = [("FOG LAMP", "Huila, Colombia", "plum · cocoa · rain"), ("NIGHT BUS", "dark blend no. 38", "smoke · molasses"), ("SOFT LAUNCH", "Yirgacheffe", "peach · bergamot"), ("LEE SHORE", "Chiapas, Mexico", "walnut · orange"), ("SUNDAY", "decaf, honestly", "toast · honey"), ("MARGUERITE", "Gedeb, Ethiopia", "rose · lychee")][i]
    if i % 2:
        for q in range(9):
            c.line([(130 * u, 62 + q * 7 + 7 * math.sin(u * 7 + q * .7)) for u in np.linspace(0, 1, 30)], ("#e09a3a", "#f1ead9", "#ef7a2c")[i // 2], 1.6)
    else:
        for q in range(5):
            c.oval(65, 84, 44 - q * 9, 44 - q * 9, ("#c8452c", "#f3d9a8", "#fff4dc")[i // 2] if q % 2 == 0 else bg)
    c.text(65, 22, n, ("DMSerifDisplay", "BebasNeue", "Syne", "AlfaSlabOne", "Pacifico", "PlayfairDisplay")[i], 19, fg, "mm", 116)
    c.rect(18, 146, 94, 44, "#f4f1e8"), c.text(65, 156, o, "Inter", 8, "#1a1a1a", "mm", 88), c.text(65, 168, t, "Inter", 6, "#5a4a3a", "mm", 88), c.text(65, 181, "roasted 12/14 · 12 oz", "IBMPlexMono-Medium", 5, "#1a1a1a", "mm", 88)
    aged(c, .08, .06)


@label("jar", 110, 52, 2.4, 8)
def jar(c, i):
    bg = ["#f3ecda", "#ffffff", "#dfe8d8", "#f3e0b8", "#26292c", "#f3ecda", "#e9d3cc", "#ffffff"][i]
    fg = W if i == 4 else "#26231e"
    a, b = [("HONEY", "Twin Peaks hives"), ("SEA SALT", "Ocean Beach, probably"), ("PICKLES", "dill, very"), ("MARMALADE", "Meyer lemon"), ("CHILI OIL", "respect it"), ("LAVENDER", "for sleep, soap, tea"), ("JAM", "fig + black pepper"), ("BATH", "salts no. 4")][i]
    c.rect(0, 0, 110, 52, bg), c.rect(3, 3, 104, 46, None, fg, .6), c.text(55, 21, a, ("DMSerifDisplay", "ArchivoBlack", "Limelight", "PlayfairDisplay")[i % 4], 18, fg, "mm", 98), c.text(55, 39, b, "Inter", 7, fg, "mm", 98)
    aged(c, .1, .08)


@label("record", 310, 310, .9, 10)
def record(c, i):
    r = c.r
    bg = ["#e0552d", "#101418", "#e9dfc7", "#2c5d63", "#f0c64a", "#d8d5ce", "#3b1f3f", "#c9a0a8", "#0f2b46", "#efe9dc"][i]
    fg = ink_on(bg)
    c.rect(0, 0, 310, 310, bg)
    a, b = [("THE FERRY PEOPLE", "low tide"), ("Vasquez Quartet", "fourteen rooms"), ("Oda Lund", "small machines"), ("HILL 88", "ascender"), ("SOFT SERVE", "sunday, all day"), ("M. Okafor", "piano for the 38 bus"), ("night gardeners", "greenhouse"), ("PLUM TELEVISION", "reruns"), ("Halyard Choir", "fog signals"), ("dot dot dot", "loading")][i]
    if i in (0, 4):
        for q in range(7):
            c.oval(155, 190, 130 - q * 18, 130 - q * 18, ("#f3d9a8", "#c8452c", "#1f2a3a")[q % 3])
    elif i in (1, 8):
        for q in range(26):
            c.line([(12 * k, 80 + q * 8 - 34 * max(0, math.exp(-((k - 13) / 5) ** 2) * r.uniform(.2, 1))) for k in range(26)], fg, 1.3)
    elif i in (2, 9):
        for q in range(30):
            x, y = 40 + q % 6 * 46, 70 + q // 6 * 42
            c.rect(x, y, 34, 30, ("#c8452c", "#1f3b33", "#e0a93c", "#26292c", bg)[int(r.integers(5))], r=int(r.integers(0, 3)) * 7)
    elif i in (3, 7):
        c.im = Image.fromarray((np.dstack([np.clip(noise(c.im.size[::-1], 90 + i, 3)[..., None] * np.array((190, 120, 128) if i == 7 else (52, 118, 124)) + noise(c.im.size[::-1], 95 + i, 5)[..., None] * np.array((60, 44, 34) if i == 7 else (120, 84, 52)), 0, 255), np.full(c.im.size[::-1], 255)])).astype(np.uint8), "RGBA")
        c.d = ImageDraw.Draw(c.im)
    elif i == 5:
        for q in range(26):
            c.rect(20 + q * 10.4, 150, 9, 120, "#f7f5ef" if q % 7 not in (1, 3, 6) else "#1a1a1a")
    else:
        for q in range(60):
            x, y, s = r.uniform(0, 310), r.uniform(80, 310), r.uniform(12, 40)
            c.oval(x, y, s * .4, s, ("#4f7a4a", "#2f5a3f", "#7a9a5a", "#c25a7a")[q % 4])
    c.text(16, 26, a, ("AlfaSlabOne", "Inter", "Syne", "BebasNeue", "Shrikhand", "PlayfairDisplay", "Fredoka", "Monoton", "Limelight", "IBMPlexMono-Medium")[i], 30, fg, "lm", 278), c.text(16, 54, b, "Inter", 15, fg, "lm", 278)
    aged(c, .14, .22)


@label("art", 500, 640, .75, 8)
def art(c, i):
    """paintings and prints for walls, windows and the kerb"""
    h, w = c.im.size[1], c.im.size[0]
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w]).reshape(2, 1, 1)
    n, f = noise((h, w), 300 + i, 3), noise((h, w), 340 + i, 26)
    if i in (0, 3, 6):  # hills in fog
        P = [[(.93, .80, .62), (.86, .60, .42), (.50, .42, .42), (.25, .30, .33), (.13, .18, .18)], None, None, [(.72, .82, .88), (.62, .73, .78), (.40, .55, .56), (.25, .40, .36), (.18, .27, .20)], None, None, [(.96, .90, .80), (.93, .72, .66), (.72, .52, .60), (.42, .36, .52), (.20, .20, .34)]][i]
        a = np.zeros((h, w, 3)) + P[0]
        for k in range(1, 5):
            e = .25 + .16 * k + .07 * np.sin(x * (5 + k * 2) + k * 2 + i) + .03 * np.sin(x * 17 + k)
            a = np.where((y > e)[..., None], np.array(P[k]) * (.85 + .3 * np.clip((y - e) * 2.5, 0, 1))[..., None], a)
    elif i in (1, 4):  # colour fields
        C_ = [(.80, .24, .15), (.90, .62, .22), (.12, .18, .30)] if i == 1 else [(.15, .33, .32), (.86, .80, .68), (.74, .42, .34)]
        a = np.zeros((h, w, 3)) + C_[0]
        a = np.where(((y > .12 + .02 * n) & (y < .5 + .03 * f) & (x > .1) & (x < .9))[..., None], C_[1], a)
        a = np.where(((y > .55) & (y < .9 + .02 * n) & (x > .1 + .02 * f) & (x < .9))[..., None], C_[2], a)
    else:
        a = np.zeros((h, w, 3)) + ([.93, .90, .83] if i != 5 else [.16, .20, .24])
    a = a * (.88 + .18 * f + .08 * n)[..., None]
    c.im = Image.fromarray((np.clip(np.dstack([a, np.ones((h, w))]), 0, 1) * 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)
    if i == 2:  # a vase
        c.poly([(200, 330), (300, 330), (330, 430), (300, 560), (200, 560), (170, 430)], "#2f5f6b"), c.rect(0, 540, 500, 100, "#c9a06a"), c.poly([(200, 330), (300, 330), (330, 430), (300, 560), (200, 560), (170, 430)], "#2f5f6b")
        for q in range(16):
            t = c.r.uniform(-1.2, 1.2)
            L = c.r.uniform(110, 240)
            c.line([(250, 330), (250 + math.sin(t) * L * .5, 330 - math.cos(t) * L * .6), (250 + math.sin(t) * L, 330 - math.cos(t) * L)], "#4d6b3c", 5), c.oval(250 + math.sin(t) * L, 330 - math.cos(t) * L, 28, 26, ("#d9643c", "#e8b04a", "#d98aa0")[q % 3])
    elif i == 5:  # night street
        for q in range(40):
            c.oval(c.r.uniform(0, 500), c.r.uniform(160, 640), c.r.uniform(6, 26), c.r.uniform(6, 26), ("#f0b85a", "#d9643c", "#8fc7d8", "#f4e3b0")[q % 4] + "78")
        c.poly([(150, 640), (240, 260), (260, 260), (350, 640)], "#2b3138")
    elif i == 7:  # a poster
        c.rect(0, 0, 500, 640, "#e9e0cc"), c.oval(250, 250, 150, 150, "#c8452c")
        for q in range(9):
            c.rect(90, 260 + q * 18, 320, 7 + q * .6, "#e9e0cc")
        c.text(250, 480, "WAVELAND", "AlfaSlabOne", 74, "#1f3b52", "mm", 420), c.text(250, 550, "at the edge of the map", "DMSerifDisplay", 34, "#1f3b52", "mm")
    c.im = c.im.filter(ImageFilter.GaussianBlur(1.2))
    c.d = ImageDraw.Draw(c.im)
    aged(c, .1, .05)


@label("clock", 400, 400, 1.15, 2)
def clock(c, i):
    bg, fg = (W, "#1a1a1a") if i == 0 else ("#ece3cb", "#33271c")
    c.rect(0, 0, 400, 400, bg)
    for q in range(60):
        a, s = math.radians(q * 6), 16 if q % 5 == 0 else 7
        c.line([(200 + 180 * math.sin(a), 200 - 180 * math.cos(a)), (200 + (180 - s) * math.sin(a), 200 - (180 - s) * math.cos(a))], fg, 5 if q % 5 == 0 else 2)
    for q in range(12):
        a = math.radians(q * 30)
        c.text(200 + 140 * math.sin(a), 200 - 140 * math.cos(a), "XII I II III IIII V VI VII VIII IX X XI".split()[q] if i else str(q or 12), "PlayfairDisplay" if i else "Oswald", 34 if i else 42, fg, "mm")
    c.text(200, 262, "FERRYMAN & CO" if i else "MERIDIAN", "Inter", 12, fg, "mm")
    aged(c, .16, .05, yellow=.5 * i)


@label("screen", 900, 510, .75, 4)
def screen(c, i):
    if i == 0:
        c.rect(0, 0, 900, 510, "#0d1b2a"), c.rect(0, 400, 900, 110, "#b3261e"), c.text(30, 455, "FOG EXPECTED, THEN MORE FOG", "Oswald", 58, W, "lm", 840)
        for q in range(5):
            c.oval(150 + q * 150, 210, 60, 60, "#e8c35a" if q == 3 else "#8795a3"), c.text(150 + q * 150, 330, f"{54 + q}°", "Inter", 42, W, "mm")
    elif i == 1:
        for q in range(9):
            c.rect(q % 3 * 300, q // 3 * 170, 300, 170, ("#2f6f7d", "#d99a2b", "#7a2f2a", "#1b3a2f", "#d8d2c2", "#40305a", "#c8452c", "#26415f", "#4f7a4a")[q]), c.poly(ring(150 + q % 3 * 300, 95 + q // 3 * 170, 46, 3 + q % 4, 90, 450), "#f1ead9")
    elif i == 2:
        c.rect(0, 0, 900, 510, "#3f7d3a")
        for q in range(9):
            c.rect(q * 100, 0, 50, 510, "#4a8c44")
        c.line([(450, 0), (450, 510)], W, 5), c.line(ring(450, 255, 90), W, 5)
        for q in range(18):
            c.oval(c.r.uniform(60, 840), c.r.uniform(60, 450), 9, 16, ("#c8452c", "#e9ebe8")[q % 2])
        c.rect(30, 24, 210, 50, "#101418"), c.text(135, 49, "SEA 2  FOG 1", "Oswald", 32, W, "mm")
    else:
        c.rect(0, 0, 900, 510, "#e9e6df"), c.text(450, 170, "now serving", "Inter", 54, "#5a5a55", "mm"), c.text(450, 320, "A 114", "ArchivoBlack", 190, "#c8452c", "mm")


@label("realty", 600, 440, .95, 3)
def realty(c, i):
    bg, fg = [("#12313a", "#f0dfb8"), ("#f4f1e8", "#a8281e"), ("#e0a93c", "#1a1a1a")][i]
    c.rect(0, 0, 600, 440, bg)
    a, b, d = [("FOR SALE", "LANTERN & VALE", "charming · 2 bed · 0 parking"), ("FOR RENT", "OSPREY PROPERTY", "1 bed, bright, no dogs named Kevin"), ("SOLD", "SWIFT & SWIFTER", "in nine minutes")][i]
    c.text(300, 110, a, "PlayfairDisplay" if i == 0 else "ArchivoBlack", 108, fg, "mm", 540), c.rect(50, 190, 500, 5, fg), c.text(300, 250, b, "Oswald", 60, fg, "mm", 520), c.text(300, 318, d, "Inter", 28, fg, "mm", 520), c.text(300, 385, ("555-0162", "555-0139", "555-0117")[i], "Inter", 54, fg, "mm")
    aged(c, .15, .2)


@label("cement", 330, 480, .62, 3)
def cement(c, i):
    n, sub, bg, fg = [("ANVIL", "PORTLAND CEMENT  94 LB", "#c9bda4", "#2a4a6b"), ("HARDPAN", "STUCCO BASE  80 LB", "#d9d4c6", "#a8281e"), ("QUICK BEAR", "MORTAR MIX  60 LB", "#c4b494", "#2b2a27")][i]
    c.rect(0, 0, 330, 480, bg), c.rect(0, 40, 330, 118, fg), c.rect(0, 166, 330, 5, fg)
    c.text(165, 99, n, ("AlfaSlabOne", "Anton", "ArchivoBlack")[i], 74, bg, "mm", 296), c.text(165, 205, sub, "BarlowCondensed-Bold", 32, fg, "mm", 296)
    if i == 0:
        c.poly([(85, 262), (245, 262), (245, 284), (205, 300), (190, 330), (215, 352), (115, 352), (140, 330), (125, 300), (60, 284), (60, 270)], fg)
    elif i == 1:
        for q in range(5):
            c.line([(70 + 38 * q, 340), (108 + 38 * q, 270)], fg, 9)
    else:
        c.oval(165, 312, 56, 46, fg), c.oval(118, 270, 18, 18, fg), c.oval(212, 270, 18, 18, fg), c.oval(165, 328, 20, 14, bg), c.oval(146, 300, 5, 6, bg), c.oval(184, 300, 5, 6, bg)
    c.paras(24, 385, 282, 11, 3, 5, fg)
    aged(c, .22, .25, 4)


@label("mplate", 178, 102, 1.0, 5)
def mplate(c, i):
    """number plates of motorbikes"""
    bg, fg = [("#f3f1e8", "#22314f"), ("#f3f1e8", "#22314f"), ("#1b1c1e", "#d9a72e"), ("#f3f1e8", "#22314f"), ("#e9e6da", "#2a4a3a")][i]
    c.rect(0, 0, 178, 102, bg), c.rect(3, 3, 172, 96, None, fg, 1.6, 8)
    c.text(89, 17, ("GOLDEN COAST", "GOLDEN COAST", "MOTORCYCLE", "GOLDEN COAST", "FOG COUNTY")[i], "BarlowCondensed-Bold", 15, fg, "mm"), c.text(89, 60, ("24F 0913", "19K 4470", "7X 206", "23R 5581", "OTTER 9")[i], "BarlowCondensed-Bold", 54, fg, "mm", 156)
    for x in (22, 156):
        c.oval(x, 17, 4, 4, "#6d6a62")
    aged(c, .15, .25)


@label("badge", 180, 52, 1.3, 3, alpha=True)
def badge(c, i):
    """names on the tanks of motorbikes and the flanks of mopeds"""
    t, f, z = [("Kestrel", "Pacifico", 40), ("MARLOW", "Limelight", 38), ("ORSO 650", "BebasNeue", 46), ("Vespertine", "Pacifico", 32)][i]
    c.text(90, 26, t, f, z, "#f4ecd2", "mm", 170)


@label("fixit", 90, 140, 1.4, 1)
def fixit(c, i):
    c.rect(0, 0, 90, 140, "#f1efe6"), c.rect(0, 0, 90, 26, "#1d5f7a"), c.text(45, 13, "FIX IT HERE", "ArchivoBlack", 11, "#ffffff", "mm", 82)
    for q, t in enumerate(["hang it by the seat", "tools stay on their wires", "pump: pull the lever up", "be nice to the next one"]):
        c.oval(11, 41 + q * 24, 6, 6, "#1d5f7a"), c.text(11, 41 + q * 24, str(q + 1), "Inter", 7, "#ffffff", "mm"), c.text(21, 41 + q * 24, t, "Inter", 6, "#22262a", "lm", 66)
    aged(c, .2, .3)


@label("mourn", 120, 160, 1.0, 3)
def mourn(c, i):
    """cards at a shrine in the street"""
    c.rect(0, 0, 120, 160, ("#f3ede0", "#e9e4f0", "#f6efd2")[i])
    for x, y, r in ((60, 34, 13), (49, 46, 9), (71, 46, 9)) if i != 1 else ((60, 38, 15),):
        c.oval(x, y, r, r, ("#c8455a", "#7a6aa8", "#d99a2e")[i])
    if i == 1:
        c.oval(66, 34, 13, 13, "#e9e4f0")
    for j, l in enumerate([("we miss you", "Walt", "- everyone on", "the block"), ("sleep well", "Dolores", "your porch light", "is still on"), ("Mr. Beans", "best cat of", "24th street", "2009 - 2026")][i]):
        c.hand(60, 74 + j * 22, l, ("CaveatBrush", "Kalam-Bold", "GochiHand")[i], 22 if j != 1 else 27, "#1f2a4a", c.r.uniform(-1.5, 1.5), fit=106)
    aged(c, .15, .1, 1)

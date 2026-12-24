"""When the lamps behind a tower's windows burn, for the skins (lm_skin.py, Blender) and the lit floors of the towers with painted windows
(landmarks_core.py): BUILDINGS' rule for an office's floor (houses.ts officeLight) and the hours of whoever lives in a flat. Plain Python."""
import zlib

KELVIN = {2700: (46, 30, 16), 3000: (46, 32, 19), 3700: (46, 36, 26), 4300: (46, 39, 31)}   # BUILDINGS' strips (KELVIN_EMIT), 2700 for homes


def fh(*x):
    return zlib.crc32(repr(x).encode()) / 4294967296.0


def office(key, fl, side):
    """houses.ts officeLight for floor `fl` and side `side` (quarters of its facing) of the tower `key`: (kelvin, (on, off), dim, late). On most
    floors from the morning till between half past five and half past seven; on some the whole floor round (the cleaners) or one side (a late
    team) till ten or later: at nine some 15 to 35 % of the floors burn, in whole runs. One floor in ten warm, one late floor in seven dim."""
    L = .15 + .2 * fh(key, "share")
    f, s, g = fh(key, fl, "f"), fh(key, fl, side, "s"), fh(key, fl, "g")
    whole = f < .6 * L
    team = not whole and s < .5 * L
    kelvin = 3000 if fh(key, fl, "k") < .1 else 3700 if fh(key, fl, "k2") < .5 else 4300
    when = (7.5, 22 + 1.5 * g) if whole else (8, 21.4 + 2 * g) if team else (7 + g, 17.5 + 2 * s)
    late = whole or team
    return kelvin, (round(when[0], 2), round(when[1], 2)), late and fh(key, fl, "d") < .15, late


def home(key, fl, i):
    """when the lamps of one flat burn: (on, off), or None (a fifth of the flats dark at any hour, some only early in the morning)"""
    x = fh(key, fl, i, "h")
    if x < .2:
        return None
    if x < .24:
        return (0, 24)
    a, b = fh(key, fl, i, "a"), fh(key, fl, i, "b")
    if x < .33:
        return ((5.5, 6, 6.5)[int(a * 3)], (7.5, 8, 8.5)[int(b * 3)])
    return ((16.5, 17, 17.5, 18, 18, 18.5, 19, 19.5, 20, 21)[int(a * 10)], (21.5, 22, 22.5, 23, 23, 23.5, 23.75)[int(b * 7)])


def late_home(h):
    """a flat lit late enough to count among the town's lights far off: on all night, or till eleven or later"""
    return bool(h) and (h == (0, 24) or (h[0] > 12 and h[1] >= 23))


def emit(cd, kelvin):
    """linear rgb of a glow of `cd` cd/m2 in the colour of a lamp of so many kelvin"""
    rgb = KELVIN[kelvin]
    k = cd / (.2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2])
    return [round(c * k, 1) for c in rgb]


def word(h):
    """a face's word: on | off << 16 in hundredths of an hour (landmarks_engine.word)"""
    return int(round(h[0] * 100)) | int(round(h[1] * 100)) << 16

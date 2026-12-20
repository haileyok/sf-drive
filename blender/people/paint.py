"""What everything looks like, as functions of a place on it. paint(piece, x, n, A, more) -> colour (n, 3), tint (n), roughness (n), height in metres (n).
Where tint is 1 the colour is a plain factor round 1 (stored at half): the look's palettes give the colour itself. Where it is 0 it is the reflectance."""
import numpy as np
from scipy.spatial import cKDTree
from forms import smooth
from mh import BI, base, norm, target

ALL = np.ones(3)


def hash3(i, j, k, s=0):
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663) ^ (k.astype(np.int64) * 83492791) ^ (s * 2654435761); h = (h ^ (h >> 13)) * 1274126177 & 0xffffffff; h = (h ^ (h >> 16)) * 668265263 & 0xffffffff; return ((h ^ (h >> 15)) & 0xffffff) / 0xffffff


def noise(p, f=1., s=0):
    """soft noise 0..1 of places in space, f: per metre (one number or three)"""
    q = p * f; i = np.floor(q).astype(np.int64); t = q - i; t = t * t * (3 - 2 * t); o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): o = o + hash3(i[:, 0] + a, i[:, 1] + b, i[:, 2] + c, s) * (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2])
    return o


def fbm(p, f, n=4, s=0):
    o, w = 0, 0
    for k in range(n): o = o + noise(p, np.asarray(f) * 2.03 ** k, s + k) * .55 ** k; w += .55 ** k
    return o / w


def line(d, w): return np.exp(-(d / w) ** 2)


def stitches(d, along, w=.0009, step=.0032): return line(d, w) * smooth(.15, .35, np.abs((along / step) % 1 - .5) * 2)


# ---------------------------------------------------------------- cloth

def sides(A): """metres from the side seam (behind: positive)"""; return np.abs(A[:, 0]) - .5 * np.pi * np.where(A[:, 2] >= 3, .08, .165)


def denim(q, wash=.5, worn=.6, **k):
    x, n, A, p = q["x"], q["n"], q["A"], q["A"][:, 4:7]; v = A[:, 1]; w = q["w"]; J = w.J; leg = (A[:, 2] == 3) | (A[:, 2] == 4); sg = np.where(A[:, 2] == 3, -1, 1); waist = q["piece"]["top"]; kn = J["shinL"][1]; cr = w.crotch; front = np.clip(np.cos(A[:, 0] / .08), 0, 1); back = np.clip(-np.cos(A[:, 0] / .08), 0, 1)
    slub = fbm(p * [1, .12, 1], 900, 2, 3) - .5; tw = noise(np.stack([A[:, 0] * 1.0 + v * .55, v * 0, A[:, 2]], 1), [620, 1, 9], 5) - .5; wear = front * smooth(cr + .02, cr - .12, v) * smooth(kn - .16, kn + .02, v) + .7 * back * smooth(cr - .02, cr + .05, v) * smooth(cr + .19, cr + .11, v) + .35 * front * smooth(kn + .1, kn - .02, v) * smooth(.1, .3, v); wear *= .6 + .8 * fbm(p, 14, 3, 7); c = 1 + .22 * slub + .16 * tw + (.55 * worn) * (wear - .25)
    # creases at the hip that wash out lighter
    h = np.zeros(len(x)); fan = front * smooth(cr - .09, cr - .02, v) * smooth(cr + .10, cr + .02, v); c += .16 * worn * fan * np.sin((v - np.abs(p[:, 0]) * .5) * 260 + 3 * fbm(p, 9, 2, 9)) ** 3; col = c[:, None] * ALL; stitch = np.zeros(len(x))
    def seam(d, along, raised=.0010, two=True):
        nonlocal h, col, stitch
        h = h + raised * smooth(.0075, .0055, d) * smooth(-.0015, .0005, d); col = col * (1 - .22 * line(d, .0016))[:, None] * (1 + .16 * worn * line(d - .004, .004) * (.4 + 1.2 * noise(np.c_[along, d * 0, d * 0], 160, 4)))[:, None]; stitch = np.maximum(stitch, stitches(d - .0022, along)); stitch = np.maximum(stitch, stitches(d - .0065, along)) if two else stitch
    out = A[:, 0] * sg; s_out = np.abs(out - np.pi / 2 * .08); s_in = np.abs(out + np.pi / 2 * .08); seam(np.where(leg, (out - np.pi / 2 * .08) * -1, 9), v, .0008, False); seam(np.where(leg & (v < cr), (out + np.pi / 2 * .08), 9), v)
    seam(np.where(p[:, 2] < J["thighL"][2], np.where(v > cr - .02, np.abs(p[:, 0]), 9), 9), v); mid = np.where((p[:, 2] > J["thighL"][2]) & (v > cr + .01), np.abs(p[:, 0]), 9); seam(mid, v, .0005, False); fly = np.where((p[:, 2] > J["thighL"][2]) & (v > cr + .05) & (v < waist - .035), np.abs(p[:, 0] + .034 * smooth(cr + .05, cr + .085, v)), 9); stitch = np.maximum(stitch, stitches(fly, v)); h += .0008 * smooth(.036, .033, np.abs(p[:, 0] + .017) * 2) * (fly < 8)
    band = waist - .036; h += .0014 * smooth(band - .001, band + .001, v); stitch = np.maximum(stitch, np.maximum(stitches(v - band - .003, p[:, 0]), stitches(v - waist + .005, p[:, 0]))); col = col * (1 - .3 * line(v - band, .0018))[:, None]
    hem = q["piece"]["low"]; h += .0010 * smooth(hem + .017, hem + .015, v); stitch = np.maximum(stitch, stitches(v - hem - .014, A[:, 0])); col = col * (1 + .25 * worn * line(v - hem - .003, .004) - .2 * line(v - hem - .017, .0016))[:, None]
    # pockets: two behind, two slanted in front
    bx, by = np.abs(p[:, 0]) - .080, v - (waist - .135); on = (p[:, 2] < J["thighL"][2] - .02); low = .072 - .014 * np.abs(bx) / .066; d = np.maximum(np.abs(bx) - .066 + .006 * smooth(.02, -.07, by), np.maximum(by - .062, -by - low)); d = np.where(on, d, 9); h += .0011 * smooth(.001, -.001, d); stitch = np.maximum(stitch, np.maximum(stitches(d + .003, by + bx), stitches(d + .009, by + bx) * (by < .05))); col = col * (1 - .3 * line(d, .0016))[:, None] * (1 + .10 * worn * smooth(0, -.01, d) * line(d + .004, .004))[:, None]
    fx, fy = np.abs(p[:, 0]), v - band; e = np.where((p[:, 2] > J["thighL"][2]) & (fy < 0) & (fy > -.115), fx - (.085 + .055 * smooth(0, -.10, fy) ** 1.4), 9); h += .0012 * smooth(-.001, .001, e) * (e < .1); stitch = np.maximum(stitch, np.maximum(stitches(e + .004, fy), stitches(e + .010, fy))); col = col * (1 - .4 * line(e, .0018))[:, None]
    # loops for the belt and the button
    for a in (-.10, .10, -.045 * 4, .045 * 4): b = np.where((v > band - .006) & (v < waist - .001), np.abs(np.arctan2(p[:, 0], p[:, 2] - .0) * .14 - a * 1.6), 9); h += .0016 * smooth(.0062, .0050, b); col = col * (1 - .3 * line(b - .0062, .0012))[:, None]
    b = np.where(p[:, 2] > 0, np.hypot(p[:, 0], v - waist + .019), 9); h += .003 * smooth(.0085, .007, b); t = 1 - .95 * stitch; col = col * (1 - stitch[:, None]) + np.array(k.get("thread", (.42, .22, .07))) * stitch[:, None]; met = smooth(.0085, .0078, b); col = np.where(met[:, None] > .5, [.30, .22, .13], col); t = t * (1 - met); inside = A[:, 2] == 8; col[inside] = 1.5; h += .0002 * tw; return col, t, np.full(len(x), .86) - .4 * met, h


def knit(q, rib=.0072, cable=False, gauge=.0052, band=.055, **k):
    A, p = q["A"], q["A"][:, 4:7]; u, v = A[:, 0], A[:, 1]; r = q["rim"]; ribs = smooth(band + .003, band - .003, r) * (r < 9); a = np.abs((u / gauge) % 1 - .5) * 2; vee = np.abs(((v + a * gauge * .55) / (gauge * .72)) % 1 - .5) * 2; h0 = .0007 * (1 - a ** 2) + .00045 * vee; rr = np.abs((u / rib) % 1 - .5) * 2; h1 = .0022 * smooth(.25, .75, rr); neck = A[:, 2] == 5; ribs = np.maximum(ribs, neck); h = h0 * (1 - ribs) + (h1 + h0 * .5) * ribs; c = 1 + .10 * (fbm(p, 60, 3, 2) - .5) + .10 * (noise(p, 700, 3) - .5) - .16 * (1 - vee) * (1 - ribs) - .30 * (1 - smooth(.2, .6, rr)) * ribs
    if cable: s = np.abs(p[:, 0]); on = (A[:, 2] == 0) & (s < .12); w = ((s + .015) / .038) % 1; tw = np.sin((v / .045) * 6.283 + np.pi * (w > .5)); h += on * .0045 * np.clip(np.sin(w * 6.283 * 1.0 + tw * .9), 0, 1) * (1 - ribs)
    c = c * (1 - .25 * line(np.where(neck | (A[:, 2] == 8), 9, A[:, 3]), .0022) * (A[:, 3] > -.02)); return c[:, None] * ALL, np.ones(len(u)), np.full(len(u), .93), h


def jersey(q, print_=None, **k):
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; c = 1 + .06 * (fbm(p, 40, 3, 2) - .5) + .07 * (noise(p, 900, 3) - .5); h = .0008 * smooth(.022, .020, r) * (r < 9); st = np.maximum(stitches(r - .017, A[:, 0] + A[:, 1], .0007), stitches(r - .0205, A[:, 0] + A[:, 1], .0007)); c = c * (1 - .14 * st) * (1 - .2 * line(r - .0225, .0012)); s = np.where(A[:, 2] == 0, A[:, 3], 9); c = c * (1 - .20 * line(A[:, 3], .0018) * (A[:, 2] < 3)); neck = A[:, 2] == 5; h += neck * .0009 * (np.abs((A[:, 0] / .003) % 1 - .5) * 2); col = c[:, None] * ALL
    if k.get("stripes"): a, b, tone = k["stripes"]; m = smooth(.48, .52, np.abs((A[:, 1] / a) % 1 - .5) * 2 - b + .5) * ~neck; col = col * (1 - m[:, None]) + (c * tone)[:, None] * m[:, None]
    return col, np.ones(len(c)), np.full(len(c), .90), h


def wool(q, fleck=.10, herring=0., coat=True, open_=True, **k):
    """felted coat cloth with seams, pocket flaps, a line of stitching along the edges"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; f = fbm(p * [1, .45, 1], 420, 3, 2) - .5; c = 1 + fleck * 2 * f + .12 * (fbm(p, 9, 3, 5) - .5); h = .00030 * f * 2
    if herring: a = (A[:, 0] / .012) % 2; b = np.where(a < 1, a, 2 - a); z = np.abs(((A[:, 1] + b * .010) / .0042) % 1 - .5) * 2; c += herring * (z - .5); h += .0002 * z
    if coat:
        body = A[:, 2] == 0; c = c * (1 - .28 * line(A[:, 3], .0022) * (A[:, 2] < 3)); h -= .0010 * line(A[:, 3], .0024) * (A[:, 2] < 3); back = body & (p[:, 2] < 0); d = np.where(back, np.abs(p[:, 0]), 9); h -= .0008 * line(d, .002); c = c * (1 - .22 * line(d, .0016)); d = np.where(body, sides(A), 9); h -= .0008 * line(d, .002); c = c * (1 - .20 * line(d, .0016)); st = stitches(r - .0075, A[:, 0] + A[:, 1], .0008, .005); h -= .0006 * line(r - .0075, .0014); c = c * (1 - .14 * st); J = q["w"].J; py = J["thighL"][1] + .02; a, b = np.abs(A[:, 0]) - .172, p[:, 1] - py + .03; tilt = b - a * .12; d = np.maximum(np.abs(a) - .056, np.abs(tilt) - .024); d = np.where(body & (p[:, 2] > 0), d, 9); h += .0026 * smooth(.0012, -.0012, d); c = c * (1 - .42 * line(np.where(tilt < 0, d, 9), .0026)) * (1 - .15 * line(d, .002)); sl = (A[:, 2] == 1) | (A[:, 2] == 2); d = np.where(sl, np.abs(np.abs(A[:, 0]) - .13), 9); h -= .0006 * line(d, .002)
    return c[:, None] * ALL, np.ones(len(c)), np.full(len(c), .94), h


def twill(q, worn=.35, patch=True, flap=True, **k):
    """heavy cotton: chinos, work jackets, overshirts. Seams stitched in the colour of the cloth, pale along the edges where it wears"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; J = q["w"].J; wh = A[:, 2]; v = p[:, 1]; body = wh == 0; leg = (wh == 3) | (wh == 4); f = fbm(p, 380, 3, 2) - .5; tw = noise(np.stack([A[:, 0] + A[:, 1] * .8, A[:, 1] * .1, wh], 1), [900, 60, 9], 5) - .5; c = 1 + .10 * f + .10 * tw + .10 * (fbm(p, 11, 3, 5) - .5); h = .00018 * tw; st = np.zeros(len(c))
    def seam(d, along, two=True, deep=.0009):
        nonlocal c, h, st
        h = h - deep * line(d, .0016); c = c * (1 - .26 * line(d, .0015)) * (1 + .22 * worn * line(d - .0035, .003) * noise(np.c_[along, d * 0, d * 0], 150, 4)); st = np.maximum(st, stitches(d - .004, along)); st = np.maximum(st, stitches(d - .0085, along)) if two else st
    if leg.any():
        cr = q["w"].crotch; waist = q["piece"]["top"]; sg = np.where(wh == 3, -1, 1); out = A[:, 0] * sg; seam(np.where(leg, np.abs(out - np.pi / 2 * .08), 9), v, False); seam(np.where(leg & (v < cr), np.abs(out + np.pi / 2 * .08), 9), v, False); front = p[:, 2] > J["thighL"][2]; seam(np.where(v > cr, np.abs(p[:, 0]), 9), v, False); band = waist - .036; h += .0012 * smooth(band - .001, band + .001, v); c = c * (1 - .3 * line(v - band, .0017)); fx, fy = np.abs(p[:, 0]), v - band; e = np.where(front & (fy < 0) & (fy > -.15), fx - (.115 + .05 * np.clip(-fy / .15, 0, 1)), 9); h += .0010 * smooth(-.001, .001, e) * (e < .1); c = c * (1 - .4 * line(e, .0018)); st = np.maximum(st, stitches(e + .005, fy)); b = np.where(~front & leg, np.maximum(np.abs(np.abs(p[:, 0]) - .080) - .062, np.abs(v - waist + .085) - .0035), 9); c = c * (1 - .45 * smooth(.0012, -.0006, b)); h -= .001 * smooth(.001, -.001, b); fly = np.where(front & (v > cr + .05) & (v < band), np.abs(p[:, 0] + .034), 9); st = np.maximum(st, stitches(fly, v)); crease = np.exp(-(A[:, 0] / .0035) ** 2) * leg * (v < cr - .05) * k.get("crease", 0); h += .0016 * crease; bu = np.where(front, np.hypot(p[:, 0], v - waist + .018), 9); c = c * (1 - .5 * smooth(.0085, .0075, bu)); h += .002 * smooth(.0085, .007, bu)
    else:
        seam(np.where(wh < 3, np.abs(A[:, 3]), 9), A[:, 0] + A[:, 1]); seam(np.where(body, np.abs(sides(A)), 9), v); seam(np.where(body & (p[:, 2] < 0), np.abs(v - J["uarmL"][1] + .045), 9), p[:, 0]); st = np.maximum(st, stitches(r - .030, A[:, 0] + A[:, 1], .0008) * (body & (v < J["neck"][1] - .08))); c = c * (1 - .2 * line(r - .001, .002)); c = c * (1 + .25 * worn * line(r - .003, .003)); sl = (wh == 1) | (wh == 2); h += .0010 * sl * smooth(.052, .050, r) * (r < 9); c = c * (1 - .28 * sl * line(r - .051, .0016)); st = np.maximum(st, stitches(r - .046, A[:, 0]) * sl)
        if patch:                                                              # on the chest, with flaps; below, large ones
            for px, py, w_, h_ in ((.098, J["uarmL"][1] - .165, .056, .066), (.112, J["thighL"][1] + .035, .076, .088)):
                a, b = np.abs(p[:, 0]) - px, v - py; d = np.where(body & (p[:, 2] > J["chest"][2]), np.maximum(np.abs(a) - w_, np.abs(b + .10 * np.abs(a)) - h_), 9); h += .0013 * smooth(.001, -.001, d); c = c * (1 - .36 * line(d, .0017)) * (1 + .15 * worn * line(d + .004, .003)); st = np.maximum(st, stitches(d + .0035, a + b))
                if flap: g = np.where(d < .02, np.maximum(np.abs(a) - w_ - .002, np.abs(b - h_ + .016 + .10 * np.abs(a)) - .020), 9); h += .0013 * smooth(.001, -.001, g); c = c * (1 - .40 * line(np.where(b < h_ - .02, g, 9), .0020)); u = np.where(g < 0, np.hypot(a, b - h_ + .024), 9); c = c * (1 - .55 * smooth(.0065, .0055, u)); h += .0018 * smooth(.0065, .005, u)
    c = c * (1 - .16 * st); h -= .0003 * st; ins = (wh == 8) | (wh == 9); c = np.where(ins, c * .92, c); return c[:, None] * ALL, np.ones(len(c)), np.full(len(c), .90), h


def leather(q, grain=1., **k):
    A, p = q["A"], q["A"][:, 4:7]; f = fbm(p, 420, 3, 2) - .5; g = fbm(p, 60, 3, 5) - .5; r = q["rim"]; st = stitches(r - .004, A[:, 0] + A[:, 1], .0007, .0035); c = 1 + .10 * f + .22 * g; return (c * (1 + .25 * st))[:, None] * ALL, np.ones(len(c)), .46 - .16 * g + .1 * f, .00035 * grain * f - .0004 * st


# ---------------------------------------------------------------- shoes

def shoe(q, **k):
    A, p = q["A"], q["A"][:, 4:7]; kd = q["piece"]["kind"]; up, so, la = A[:, 2] == 0, A[:, 2] == 1, A[:, 2] == 2; x, y, z = p.T; z1 = z[up].max() if up.any() else .2; ax = np.abs(x + .004); h = np.zeros(len(x)); c = 1 + .08 * (fbm(p, 90, 3, 1) - .5); col = c[:, None] * ALL; t = np.ones(len(x)); ro = np.full(len(x), .52)
    if kd in ("sneaker", "canvas", "runner"):
        cap = z - (z1 - .058 - 9 * x * x); stay = np.maximum(ax - (.020 + .010 * smooth(.12, .05, z)), z - .128); heel = -.012 + .35 * (y - .03) - z; foxing = y - (.036 + .012 * smooth(.02, -.03, z) + .010 * smooth(z1 - .06, z1, z)); lines = [cap, np.where(stay > -.02, stay, 9), heel] + ([foxing] if kd != "canvas" else [])
        for d in lines: h += .0011 * smooth(-.001, .001, d) * (d < 1) - .0007 * line(d, .0012); col = col * (1 - .30 * line(d, .0014))[:, None]; s = stitches(d - .0025, x + y + z, .0006, .0028) + stitches(d - .0050, x + y + z, .0006, .0028); h -= .0003 * s
        ho = up & (np.abs(ax - .013) < .003) & (z > .045) & (z < .118); col[ho & (np.abs((z / .012) % 1 - .5) < .2)] *= .15
        if kd == "canvas": h += .0002 * np.sin(x * 4000) * np.sin((y + z) * 4000); ro[:] = .85; col = np.where((cap > 0)[:, None], [.62, .60, .55], col); t = np.where(cap > 0, 0, t)
        if kd == "runner": mesh = (np.abs((x + z) / .004 % 1 - .5) + np.abs((x - z) / .004 % 1 - .5)); m = (cap < 0) & (stay > 0) & (heel < 0); h += m * .0005 * mesh; col = col * (1 - .22 * m * (1 - mesh))[:, None]; ro[:] = .8
        rub = np.array([.66, .645, .60]) * (1 + .10 * (fbm(p, 40, 3, 6)[:, None] - .5)); e = line(y - .0215, .0012); rub = rub * (1 - .28 * e)[:, None]; h -= so * .0008 * e; dirt = smooth(.012, .0, y) * (.35 + .5 * fbm(p, 60, 2, 8)); rub = rub * (1 - .55 * dirt)[:, None]; col = np.where(so[:, None], rub, col); t = np.where(so, 0, t); ro = np.where(so, .75, ro); h += so * .0006 * (np.abs((z / .006) % 1 - .5) * 2) * smooth(.012, .010, y)
        lace = np.array([.62, .61, .57]); col = np.where(la[:, None], lace * (1 - .25 * (np.abs((A[:, 1] / .0022) % 1 - .5) * 2))[:, None], col); t = np.where(la, 0, t); ro = np.where(la, .9, ro)
    else:
        cap = z - (z1 - .062 - 6 * x * x); ln = [cap] if kd in ("boot", "dress") else []; ln += [np.where(ax < .05, np.maximum(ax - .024, z - .115), 9)] if kd in ("boot", "dress") else []
        if kd == "chelsea": g = np.abs(z - .008 - .1 * (y - .07)) - .018 * smooth(.06, .13, y); el = up & (g < 0) & (y > .07) & (np.abs(x) > .018); h -= .001 * smooth(.001, -.001, g) * (y > .07); h += el * .0006 * (np.abs((z / .0025) % 1 - .5) * 2); col[el] *= .75; ro[el] = .9
        for d in ln: h += .0009 * smooth(-.001, .001, d) * (d < 1); col = col * (1 - .3 * line(d, .0013))[:, None]; h -= .0003 * stitches(d - .0022, x + y + z, .0006)
        cr = up & (z > .06) & (z < .13); h -= cr * .0009 * np.clip(np.sin(z * 420 + 5 * fbm(p, 30, 2, 9)), 0, 1) ** 4 * smooth(.03, .06, y); scuff = smooth(.62, .8, fbm(p, 70, 3, 12)) * smooth(.06, .02, y); col = col * (1 + .5 * scuff)[:, None]; ro = np.where(up, (.34 if kd in ("dress", "loafer") else .50) + .25 * scuff + .1 * (fbm(p, 200, 2, 3) - .5), ro); dark = np.array([.030, .024, .020]) * (1 + 1.2 * smooth(.010, 0, y) * fbm(p, 50, 2, 4))[:, None]; col = np.where(so[:, None], dark, col); t = np.where(so, 0, t); ro = np.where(so, .6, ro); col = np.where(la[:, None], np.array([.05, .04, .032]), col); t = np.where(la, 0, t)
    ins = A[:, 2] == 8; col[ins] = np.array([.10, .09, .08]); t = np.where(ins, 0, t); return col, t, ro, h


# ---------------------------------------------------------------- skin

def lips():
    """how much a corner of the base mesh belongs to the lips, from what the targets for full lips move"""
    o = np.zeros(len(base()["v"]))
    for n in ("mouth/mouth-lowerlip-volume-incr", "mouth/mouth-upperlip-volume-incr"): i, d = target(n); m = np.linalg.norm(d, axis=1); o[i] = np.maximum(o[i], m / np.percentile(m, 97))
    return np.clip(o, 0, 1)


def skin(q, age=30, man=False, beard=0., brow=1., blush=1., lip=(.88, .56, .56), freckles=0., **k):
    """x: places in the resting pose; the landmarks come from the corners of the base mesh"""
    x, n = q["x"], q["n"]; w = q["w"]; H = q["face"]; hd = q["W"][:, BI["head"]] > .4; hand = q["W"][:, BI["handL"]] + q["W"][:, BI["handR"]] > .5; lx = np.abs(x[:, 0]); y = (x[:, 1] - H["ey"]) / H["k"]; ex = lx - H["ex"]; f = hd & (n[:, 2] > -.2); m = fbm(x, 60, 4, 1) - .5; c = np.ones((len(x), 3)); red = np.zeros(len(x)); po = smooth(.60, .86, noise(x, 1150, 3)); h = (-.00016 * po + .00010 * (fbm(x, 700, 2, 13) - .5)) * (.45 + .55 * hd); c = c * (1 - .07 * po * hd)[:, None]
    def ball(p, r): return np.exp(-(((np.stack([lx, x[:, 1], x[:, 2]], 1) - p) / r) ** 2).sum(1))
    red += blush * .30 * ball([H["ex"] + .014, H["ey"] - .034 * H["k"], H["ez"]], [.019, .015, .03]) * hd + .50 * ball(H["tip"], [.012, .012, .014]) * hd + .35 * ball(H["chin"], [.014, .012, .02]) * hd + .45 * smooth(H["xe"] - .004, H["xe"] + .004, lx) * hd
    red += hand * (.35 + .5 * smooth(.45, .62, fbm(x, 70, 2, 6))); red *= .7 + .6 * fbm(x, 45, 3, 4); c *= 1 + .16 * m[:, None] * [.5, 1, 1.1]; c *= 1 + red[:, None] * [.05, -.20, -.17]
    # shaved beard: cooler and darker
    jaw = smooth(H["tip"][1] - .012, H["tip"][1] - .024, x[:, 1]) * smooth(H["ez"] - .115, H["ez"] - .07, x[:, 2]) * hd; jaw = jaw * smooth(H["chin"][1] - .045, H["chin"][1] - .02, x[:, 1])
    if man: st = .55 + .45 * smooth(.45, .75, noise(x, 1300, 9)); c *= 1 - (.16 + .5 * beard) * (jaw * st)[:, None] * [1.05, .95, .80]
    # round the eyes
    d = np.sqrt((ex / .021) ** 2 + ((y + .008) / .013) ** 2); c *= 1 - .13 * (np.exp(-d ** 2) * f)[:, None] * [.95, 1.02, .98] * (1 + age / 80); e = np.linalg.norm(np.stack([lx - H["ex"], x[:, 1] - H["ey"], x[:, 2] - H["ez"]], 1), axis=1) - H["er"]; rim = smooth(.0050, .0022, e) * hd; upper = smooth(-.004, .002, x[:, 1] - H["ey"]); c *= 1 - rim[:, None] * (.35 + .60 * upper)[:, None] * [1, 1, .98]
    # brows: hairs that lean outwards
    a = (lx - (H["ex"] - .019)) / .047; mid = .0235 + .0042 * np.sin(np.clip(a, 0, 1) * 2.35) - .004 * smooth(.6, 1.05, a); th = .0046 * smooth(-.04, .12, a) * (1 - .72 * smooth(.45, 1.05, a)) * (1.25 if man else .85) * brow; d = np.abs(y - mid) / np.maximum(th, 1e-5); hr = noise(np.stack([lx * 1.0 - y * .9, y * 1.0, x[:, 2] * 0], 1), [1500, 260, 1], 21); b = smooth(1.25, .55, d + .5 * (hr - .5)) * smooth(-.05, .03, a) * smooth(1.06, .92, a) * f * (.62 + .5 * hr); c *= 1 - np.clip(b * 1.15, 0, .95)[:, None] * [.86, .88, .90]
    # lips
    L = np.clip(q["lips"], 0, 1); L = smooth(.30, .62, L + .10 * m); c = c * (1 - L[:, None]) + c * L[:, None] * np.array(lip) * (1 + .15 * (noise(x, [900, 60, 900], 5) - .5))[:, None]; slit = q["lips"]; h -= L * .0002 * noise(x, [1100, 60, 60], 7)
    if freckles: s = smooth(.70, .80, noise(x, 420, 31)) * smooth(.35, .6, fbm(x, 40, 2, 33)) * (ball([H["ex"] * .8, H["ey"] - .03, H["ez"]], [.04, .03, .06]) + .15); c *= 1 - freckles * s[:, None] * [.25, .42, .52]
    if age > 45: s = smooth(.74, .80, noise(x, 190, 41)) * (.5 + hand); a_ = (age - 45) / 35; c *= 1 - .30 * a_ * s[:, None] * [.6, 1, 1.1]; fo = f * smooth(.030, .040, y) * smooth(.075, .06, y) * smooth(.045, .03, lx); h -= fo * .0011 * a_ * np.clip(np.sin((y + .004 * np.sin(lx * 60)) * 760), 0, 1) ** 3; cf = f * smooth(.014, .022, ex) * smooth(.045, .03, ex) * smooth(.022, .010, np.abs(y)); h -= cf * .0008 * a_ * np.clip(np.sin(np.arctan2(y, ex) * 26), 0, 1) ** 2
    # nails
    tz = f * np.clip(smooth(.034, .012, lx) * smooth(H["tip"][1] - .02, H["tip"][1], x[:, 1]) + smooth(.050, .030, lx) * smooth(.028, .045, y), 0, 1); ro = .65 - .15 * tz - .18 * L + .10 * m + .06 * po
    far = k.get("far")
    if far is not None:                                                        # at 40 m a face is skin with two darker spots and a hint of a mouth
        fa = far & hd; u = .82 * np.exp(-((ex / .017) ** 2 + ((y - .006) / .015) ** 2)) * f; mo = .34 * np.clip(q["lips"], 0, 1) * f; b_ = np.ones((len(x), 3)) * (1 - .10 * smooth(H["tip"][1] - .02, H["chin"][1] - .02, x[:, 1]))[:, None]; b_ = b_ * (1 - u[:, None] * [.55, .62, .66]) * (1 - mo[:, None] * [.35, .75, .75]); 
        if man: b_ = b_ * (1 - (.12 + .4 * beard) * jaw[:, None])
        c[fa] = b_[fa]; ro[fa] = .62; h[fa] = 0
    return c, np.ones(len(x)), ro, h


def eye(q, iris=(.09, .05, .025), far=None, **k):
    """A: where on the ball: 4..6 = direction from its middle"""
    d = norm(q["A"][:, 4:7]); a = np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))); an = np.arctan2(d[:, 1], d[:, 0]); c = np.array([.60, .57, .54]) * (1 - .25 * smooth(35, 75, a))[:, None] * (1 - np.array([.0, .10, .10]) * smooth(25, 60, a)[:, None]); f = .7 + .6 * noise(np.stack([np.cos(an), np.sin(an), a * .02], 1), 9, 3); ir = np.array(iris) * f[:, None] * (1 + .9 * smooth(16, 9, a))[:, None]; m = smooth(23.0, 21.4, a)[:, None]; ir = ir * (1 - .65 * smooth(18.5, 22, a))[:, None]; c = c * (1 - m) + ir * m; c = c * (1 - smooth(9.2, 8.2, a))[:, None] + .004; up = smooth(.05, .42, d[:, 1]); c = c * (1 - .55 * up)[:, None]; c = c if far is None else np.where(far[:, None], [.10, .068, .052], c); return c, np.zeros(len(a)), np.where(far, .6, .10) if far is not None else np.full(len(a), .10), np.zeros(len(a))


def hair_(q, root=.0, tips=.30, **k):
    """single hairs along the locks, every lock with its own tone, dark where it comes out of the head, lighter where it ends"""
    from hair import strands
    h = q["piece"]; h = h.get("base", h); s, sl, rn, tg, end, ac = strands(h, q["x"], q["n"]); s = smooth(.12, .88, s); c = (.42 + 1.00 * s + .75 * (rn - .5)) * (1 - .42 * np.clip(ac, 0, 1.3) ** 2) * (.66 + .34 * smooth(0, .30, end) + tips * smooth(.45, 1, end)) + root * 0; c = np.maximum(c, .10); g = np.stack([c * 1.0, c * (.985 + .03 * rn), c * (.96 + .06 * rn)], 1); return g, np.ones(len(c)), .36 + .14 * (1 - s), .0012 * s


def plain(q, colour=(.02, .02, .02), rough=.5, tint=0., **k): return np.tile(np.array(colour, float), (len(q["x"]), 1)), np.full(len(q["x"]), float(tint)), np.full(len(q["x"]), rough), np.zeros(len(q["x"]))


KIND = dict(denim=denim, knit=knit, jersey=jersey, wool=wool, twill=twill, leather=leather, shoe=shoe, skin=skin, eye=eye, hair=hair_, wisps=hair_, plain=plain)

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
    e_ = np.where(v < waist - .3, q["rim"], 9); h += .0010 * smooth(.017, .015, e_); stitch = np.maximum(stitch, stitches(e_ - .014, A[:, 0])); col = col * (1 + .25 * worn * line(e_ - .003, .004) - .2 * line(e_ - .017, .0016))[:, None]
    # pockets: two behind, two slanted in front
    bx, by = np.abs(p[:, 0]) - .080, v - (waist - .135); on = (p[:, 2] < J["thighL"][2] - .02); low = .072 - .014 * np.abs(bx) / .066; d = np.maximum(np.abs(bx) - .066 + .006 * smooth(.02, -.07, by), np.maximum(by - .062, -by - low)); d = np.where(on, d, 9); h += .0011 * smooth(.001, -.001, d); stitch = np.maximum(stitch, np.maximum(stitches(d + .003, by + bx), stitches(d + .009, by + bx) * (by < .05))); col = col * (1 - .3 * line(d, .0016))[:, None] * (1 + .10 * worn * smooth(0, -.01, d) * line(d + .004, .004))[:, None]
    fx, fy = np.abs(p[:, 0]), v - band; e = np.where((p[:, 2] > J["thighL"][2]) & (fy < 0) & (fy > -.115), fx - (.085 + .055 * smooth(0, -.10, fy) ** 1.4), 9); h += .0012 * smooth(-.001, .001, e) * (e < .1); stitch = np.maximum(stitch, np.maximum(stitches(e + .004, fy), stitches(e + .010, fy))); col = col * (1 - .4 * line(e, .0018))[:, None]
    # loops for the belt and the button
    for a in (-.10, .10, -.045 * 4, .045 * 4): b = np.where((v > band - .006) & (v < waist - .001), np.abs(np.arctan2(p[:, 0], p[:, 2] - .0) * .14 - a * 1.6), 9); h += .0016 * smooth(.0062, .0050, b); col = col * (1 - .3 * line(b - .0062, .0012))[:, None]
    b = np.where(p[:, 2] > 0, np.hypot(p[:, 0], v - waist + .019), 9); h += .003 * smooth(.0085, .007, b); t = 1 - .95 * stitch; col = col * (1 - stitch[:, None]) + np.array(k.get("thread", (.42, .22, .07))) * stitch[:, None]; met = smooth(.0085, .0078, b); col = np.where(met[:, None] > .5, [.30, .22, .13], col); t = t * (1 - met); inside = A[:, 2] == 8; col[inside] = 1.5; h += .0002 * tw; return col, t, np.full(len(x), .86) - .4 * met, h


def knit(q, rib=.0072, cable=False, gauge=.0052, band=.055, **k):
    A, p = q["A"], q["A"][:, 4:7]; u, v = A[:, 0], A[:, 1]; r = q["rim"]; ribs = smooth(band + .003, band - .003, r) * (r < 9); a = np.abs((u / gauge) % 1 - .5) * 2; vee = np.abs(((v + a * gauge * .55) / (gauge * .72)) % 1 - .5) * 2; h0 = .00022 * (1 - a ** 2) + .00014 * vee; rr = np.abs((u / rib) % 1 - .5) * 2; h1 = .0022 * smooth(.25, .75, rr); neck = A[:, 2] == 5; ribs = np.maximum(ribs, neck); h = h0 * (1 - ribs) + (h1 + h0 * .5) * ribs; c = 1 + .10 * (fbm(p, 60, 3, 2) - .5) + .10 * (noise(p, 700, 3) - .5) - .05 * (1 - vee) * (1 - ribs) - .30 * (1 - smooth(.2, .6, rr)) * ribs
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
        body = A[:, 2] == 0; c = c * (1 - .28 * line(A[:, 3], .0022) * (A[:, 2] < 3)); h -= .0010 * line(A[:, 3], .0024) * (A[:, 2] < 3); back = body & (p[:, 2] < 0); d = np.where(back, np.abs(p[:, 0]), 9); h -= .0008 * line(d, .002); c = c * (1 - .22 * line(d, .0016)); d = np.where(body, sides(A), 9); h -= .0008 * line(d, .002); c = c * (1 - .20 * line(d, .0016)); st = stitches(r - .0075, A[:, 0] + A[:, 1], .0008, .005); h -= .0006 * line(r - .0075, .0014); c = c * (1 - .14 * st); J = q["w"].J; py = J["thighL"][1] + .02 + k.get("pocket", 0); a, b = np.abs(A[:, 0]) - .172, p[:, 1] - py + .03; tilt = b - a * .12; d = np.maximum(np.abs(a) - .056, np.abs(tilt) - .024); d = np.where(body & (p[:, 2] > 0), d, 9); h += .0026 * smooth(.0012, -.0012, d); c = c * (1 - .42 * line(np.where(tilt < 0, d, 9), .0026)) * (1 - .15 * line(d, .002)); sl = (A[:, 2] == 1) | (A[:, 2] == 2); d = np.where(sl, np.abs(np.abs(A[:, 0]) - .13), 9); h -= .0006 * line(d, .002)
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


def fleece(q, pocket=True, zip_=False, print_=None, **k):
    """sweatshirts: smooth outside, ribs at the hem and the cuffs, a pocket in front"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; wh = A[:, 2]; v = p[:, 1]; J = q["w"].J; low = q["piece"]["low"]; body = wh == 0; c = 1 + .07 * (fbm(p, 45, 3, 2) - .5) + .08 * (noise(p, 800, 3) - .5) + .05 * (fbm(p, 8, 2, 8) - .5); h = .00012 * (noise(p, 800, 3) - .5); st = np.zeros(len(c)); ribs = smooth(.056, .052, r) * (((wh == 1) | (wh == 2)) | body & (v < low + .09)); rr = np.abs((A[:, 0] / .0052) % 1 - .5) * 2; h += ribs * (.0012 * smooth(.3, .7, rr) - .0004); c = c * (1 - .16 * ribs * (1 - smooth(.2, .6, rr))) * (1 - .3 * line(np.where(ribs > 0, r - .054, 9), .0018)); s = np.where(wh < 3, np.abs(A[:, 3]), 9); c = c * (1 - .24 * line(s, .0016)); st = np.maximum(st, stitches(s - .0035, A[:, 0] + A[:, 1])); front = body & (p[:, 2] > J["chest"][2])
    if pocket: y0, y1 = low + .058, low + .235; w_ = .150 - .058 * smooth(y0 + .05, y1 - .015, v); d = np.where(front, np.maximum(np.abs(p[:, 0]) - w_, np.maximum(y0 - v, v - y1)), 9); h += .0016 * smooth(.001, -.001, d); c = c * (1 - .34 * line(d, .0020)); st = np.maximum(st, stitches(d + .0045, v + p[:, 0]))
    if zip_: d = np.where(front, np.abs(p[:, 0]), 9); h += .0016 * smooth(.007, .005, d); c = c * (1 - .35 * line(d - .0075, .0014)); st = np.maximum(st, stitches(d - .012, v)); z = smooth(.0032, .0026, d)
    col = (c * (1 - .16 * st))[:, None] * ALL; t = np.ones(len(c)); ro = np.full(len(c), .92)
    if zip_: teeth = .5 + .5 * smooth(.3, .6, np.abs((v / .0028) % 1 - .5) * 2); col = np.where(z[:, None] > .5, (np.array([.34, .33, .31]) * teeth[:, None]), col); t = t * (1 - (z > .5)); ro = np.where(z > .5, .35, ro)
    if print_: col, t = motif(q, col, t, **print_)
    return col, t, ro, h - .0002 * st


def motif(q, col, t, kind="bar", colour=(.55, .53, .48), y=-.10, size=.10, **k):
    """a plain printed shape on the chest: no words, no marks of anybody"""
    A, p = q["A"], q["A"][:, 4:7]; J = q["w"].J; u, v = p[:, 0] / size, (p[:, 1] - J["uarmL"][1] - y) / size; on = (A[:, 2] == 0) & (p[:, 2] > J["chest"][2]); r = np.hypot(u, v)
    if kind == "sun": a = np.arctan2(v, u); m = smooth(.02, -.02, r - .55) + smooth(.02, -.02, np.abs(r - .80) - .14) * (np.cos(a * 14) > .1)
    elif kind == "hills": m = smooth(.02, -.02, r - 1) * (((v < .15 + .35 * np.sin(u * 4 + 1)) & (v > -.12 + .30 * np.sin(u * 4 + 1))) | (v < -.35 + .22 * np.sin(u * 5 - .5)) | (np.hypot(u - .35, v - .55) < .16))
    elif kind == "waves": m = smooth(.02, -.02, r - 1) * (np.abs(((v + .10 * np.sin(u * 7)) * 3.2) % 1 - .5) < .22)
    else: m = (np.abs(u) < 1.1) * (np.abs(v) < .10)
    m = np.clip(m * on * (.82 + .3 * noise(p, 700, 6)), 0, 1); return col * (1 - m)[:, None] + np.array(colour) * m[:, None], t * (1 - m)


def shirting(q, check=0., stripe=0., buttons=(.55, .53, .49), **k):
    """thin cotton: placket with buttons, yoke, cuffs"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; wh = A[:, 2]; v = p[:, 1]; J = q["w"].J; body = wh == 0; c = 1 + .05 * (fbm(p, 60, 3, 2) - .5) + .05 * (noise(p, 1000, 3) - .5); h = np.zeros(len(c)); st = np.zeros(len(c)); fr = body & (p[:, 2] > J["chest"][2]); d = np.where(fr, np.abs(p[:, 0]), 9); h += .0008 * smooth(.0165, .0155, d); c = c * (1 - .22 * line(d - .0162, .0012)); st = np.maximum(st, stitches(d - .0125, v)); s = np.where(wh < 3, np.abs(A[:, 3]), 9); c = c * (1 - .16 * line(s, .0014)); st = np.maximum(st, stitches(s - .004, A[:, 0] + A[:, 1])); s = np.where(body, np.abs(sides(A)), 9); c = c * (1 - .16 * line(s, .0014)); s = np.where(body & (p[:, 2] < 0), np.abs(v - J["uarmL"][1] + .02), 9); c = c * (1 - .18 * line(s, .0014)); st = np.maximum(st, stitches(s - .003, p[:, 0])); st = np.maximum(st, stitches(r - .006, A[:, 0] + A[:, 1])); sl = (wh == 1) | (wh == 2); h += .0009 * sl * smooth(.062, .060, r); c = c * (1 - .22 * line(np.where(sl, r - .061, 9), .0014)); a, b = p[:, 0] + .085, v - J["uarmL"][1] + .15; d2 = np.where(fr, np.maximum(np.abs(a) - .050, np.abs(b) - .060), 9); h += .0006 * smooth(.001, -.001, d2); c = c * (1 - .2 * line(d2, .0012)); st = np.maximum(st, stitches(d2 + .003, a + b))
    if check: X = np.where(sl, A[:, 0], p[:, 0] + np.where(p[:, 2] < 0, .5, 0)); m1, m2 = smooth(.45, .55, np.abs((X / .034) % 1 - .5) * 2), smooth(.45, .55, np.abs((A[:, 1] / .034) % 1 - .5) * 2); c = c * (1 - check * .5 * (m1 + m2))
    if stripe: X = np.where(sl, A[:, 0], np.where((np.abs(A[:, 0]) > .165) & (np.abs(A[:, 0]) < .353), p[:, 2], p[:, 0])); c = c * (1 - stripe * smooth(.55, .7, np.abs((X / .009) % 1 - .5) * 2))
    col = (c * (1 - .10 * st))[:, None] * ALL; t = np.ones(len(c)); y = ((v - J["neck"][1] + .075) / .088); w_ = np.hypot(d, (y - np.round(y)) * .088); bu = fr & (w_ < .0056) & (y < .3); col[bu] = np.array(buttons) * (1 - .5 * line(w_[bu] - .002, .0008))[:, None]; t = np.where(bu, 0, t); h += .0022 * smooth(.0056, .0046, w_) * fr * (y < .3); return col, t, np.where(bu, .3, .84), h


def lycra(q, shorts=False, **k):
    """leggings, tights, sports cloth: smooth, a little shine, flat seams"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; wh = A[:, 2]; leg = wh >= 3; c = 1 + .05 * (fbm(p, 30, 3, 2) - .5) + .05 * (noise(p, 900, 3) - .5); s = np.where(leg, np.abs(np.abs(A[:, 0]) - np.pi / 2 * .08), 9) if k.get("seams", True) else np.full(len(c), 9.); c = c * (1 - .18 * line(s, .0014)); top = q["piece"]["top"]; h = .0008 * smooth(top - .046, top - .044, p[:, 1]) * leg; c = c * (1 - .2 * line(np.where(leg, p[:, 1] - top + .045, 9), .0016)) * (1 - .12 * line(r - .012, .0012)); s = np.where(~leg & (wh < 3), np.abs(A[:, 3]), 9); c = c * (1 - .2 * line(s, .0014)); col, t = c[:, None] * ALL, np.ones(len(c))
    if k.get("print_"): col, t = motif(q, col, t, **k["print_"])
    if k.get("band"): m = leg & (np.abs(A[:, 0] * np.where(wh == 3, -1, 1) - np.pi / 2 * .08) < .012); col[m] = np.array(k["band"]) * c[m][:, None]; t = np.where(m, 0, t)
    return col, t, np.full(len(c), .62 + .08 * (not shorts)), h


def nylon(q, step=.068, zip_=True, rough=.54, **k):
    """down jackets: lines of stitching, small creases that run away from them, a zip"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; wh = A[:, 2]; v = A[:, 1] + .004 * np.sin(A[:, 0] * 21 + 3) * (wh == 0); d = np.where(wh < 3, np.abs(v / step - np.round(v / step)) * step, 9); d = d if step < 1 else d * 0 + 9; cr = fbm(np.stack([A[:, 0], v * .22, wh], 1), 130, 3, 4) - .5; near = np.exp(-(d / .014) ** 2) * (wh < 3); c = 1 + .10 * (fbm(p, 14, 3, 2) - .5) + .20 * cr * near; c = c * (1 - .30 * line(d, .0014)); h = .0016 * cr * near - .0008 * line(d, .0016); J = q["w"].J; f = ((wh == 0) | (wh == 5)) & (p[:, 2] > np.where(p[:, 1] > J["neck"][1] - .06, J["neck"][2], J["chest"][2])); z = np.where(f, np.abs(p[:, 0]), 9); h += .0018 * smooth(.012, .009, z); c = c * (1 - .35 * line(z - .012, .0016)); a = np.where(f & (p[:, 1] < J["spine"][1] + .03) & (p[:, 1] > J["spine"][1] - .12), np.abs(np.abs(p[:, 0]) - .125 - .25 * (p[:, 1] - J["spine"][1])), 9); c = c * (1 - .45 * line(a, .0026)); h -= .001 * line(a, .003); s = np.where(wh < 3, np.abs(A[:, 3]), 9); c = c * (1 - .25 * line(s, .0018)); col = c[:, None] * ALL; t = np.ones(len(c)); ro = rough + .10 * (fbm(p, 60, 2, 5) - .5)
    if zip_: m = z < .0030; col[m] = np.array([.05, .05, .05]) * (.6 + .8 * smooth(.3, .6, np.abs((np.where(wh == 5, A[:, 1], p[:, 1])[m] / .003) % 1 - .5) * 2))[:, None]; t = np.where(m, 0, t); ro = np.where(m, .4, ro)
    return col, t, ro, h


def hivis(q, orange=True, **k):
    """the vest of those who work beside the traffic: bright cloth, two silver bands round it and two over the shoulders, each on a border of the other colour"""
    A, p = q["A"], q["A"][:, 4:7]; r = q["rim"]; v = p[:, 1]; J = q["w"].J; f = p[:, 2] > J["chest"][2] * .5; low = q["piece"]["low"]; mesh = .5 + .25 * (np.sin(A[:, 0] * 2600) + np.sin(v * 2600)); c = 1 + .08 * (fbm(p, 30, 3, 2) - .5) - .10 * (1 - mesh); h = .00025 * mesh; d = np.minimum(np.abs(v - low - .095), np.abs(v - low - .235)); e = np.where(v > low + .235, np.abs(np.abs(p[:, 0]) - .108 - .10 * np.maximum(J["uarmL"][1] - v - .12, 0)), 9); d = np.minimum(d, e); other = d < .038; silver = d < .025; col = c[:, None] * ALL; t = np.ones(len(c)); bord = np.array([.80, .16, .02]) if orange else np.array([.42, .62, .02]); col = np.where(other[:, None], bord * c[:, None], col); t = np.where(other, 0, t); g = .50 + .05 * (((A[:, 0] + v) / .004 % 1 > .5) ^ ((A[:, 0] - v) / .004 % 1 > .5)); g = g * (1 - .25 * smooth(.55, .75, fbm(p, 25, 3, 9))); col = np.where(silver[:, None], g[:, None] * [1, 1.01, 1.03], col); ro = np.where(silver, .38, .80); h += .0008 * smooth(.039, .037, d) + .0006 * smooth(.026, .024, d); col = col * (1 - .3 * line(d - .025, .0012) - .25 * line(d - .038, .0012))[:, None]; b = smooth(.013, .011, r) * (r < 9); col = np.where((b > .5)[:, None], [.05, .05, .052], col); t = np.where(b > .5, 0, t); z = np.where(f, np.abs(p[:, 0]), 9); m = z < .011; col = np.where(m[:, None], [.045, .045, .048], col); t = np.where(m, 0, t); h += .0012 * b + .001 * m; dirt = smooth(.55, .8, fbm(p, 12, 4, 11)); col = col * (1 - .22 * dirt)[:, None]; return col, t, ro, h


def flowers(q, step=.046, colours=((.62, .55, .46), (.55, .20, .14), (.50, .36, .10)), share=.75, **k):
    """a printed dress: small flowers strewn over a plain ground"""
    A, p = q["A"], q["A"][:, 4:7]; wh = A[:, 2]; r = q["rim"]; back = p[:, 2] < 0; sl = (wh == 1) | (wh == 2); U = np.stack([np.where(sl, A[:, 0] + 3, np.where((np.abs(A[:, 0]) > .165) & (np.abs(A[:, 0]) < .353), p[:, 2] + 7, p[:, 0] + 5 * back)), np.where(sl, A[:, 1], p[:, 1])], 1) / step; I = np.floor(U).astype(int); c = 1 + .06 * (fbm(p, 40, 3, 2) - .5) + .06 * (noise(p, 900, 3) - .5); col = c[:, None] * ALL; t = np.ones(len(c)); leaf = np.array([.12, .17, .07])
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            i, j = I[:, 0] + a, I[:, 1] + b; z = i * 0; q1, q2, q3, q4, q5 = (hash3(i, j, z + n, 7) for n in range(5)); o = U - np.stack([i + .2 + .6 * q1, j + .2 + .6 * q2], 1); R = np.hypot(o[:, 0], o[:, 1]); an = np.arctan2(o[:, 1], o[:, 0]) + q3 * 6.28; sz = .24 + .16 * q4; pe = sz * (.62 + .38 * np.abs(np.cos(an * 2.5))); on = q5 < share; m = on & (R < pe); l = on & ~m & (np.abs(np.sin(an * 1.0)) < .24 * smooth(sz * 1.7, sz * .9, R)) & (R < sz * 1.7); K = np.array(colours)[(q3 * 997).astype(int) % len(colours)] * (1.05 - .45 * (R / sz))[:, None]; K = np.where((R < sz * .24)[:, None], [.48, .33, .07], K); col = np.where(m[:, None], K * c[:, None], np.where(l[:, None], leaf * c[:, None], col)); t = np.where(m | l, 0, t)
    s = np.where(wh < 3, np.abs(A[:, 3]), 9); col = col * (1 - .2 * line(s, .0015) - .12 * line(r - .012, .001))[:, None]; h = np.zeros(len(c)); return col, t, np.full(len(c), .86), h


def leather(q, grain=1., **k):
    A, p = q["A"], q["A"][:, 4:7]; f = fbm(p, 420, 3, 2) - .5; g = fbm(p, 60, 3, 5) - .5; r = q["rim"]; st = stitches(r - .004, A[:, 0] + A[:, 1], .0007, .0035); c = 1 + .10 * f + .22 * g; return (c * (1 + .25 * st))[:, None] * ALL, np.ones(len(c)), .46 - .16 * g + .1 * f, .00035 * grain * f - .0004 * st


# ---------------------------------------------------------------- shoes

def shoe(q, **k):
    A, p, n = q["A"], q["A"][:, 4:7], q["n"]; kd = q["piece"]["kind"]; la, so = np.abs(A[:, 2] - 2) < .5, (A[:, 3] < 0) & (A[:, 2] < 1.5); up = ~la & ~so & (A[:, 2] < 4); x, y, z = p.T; z1 = z[up].max() if up.any() else .2; ax = np.abs(x + .004); h = np.zeros(len(x)); c = 1 + .08 * (fbm(p, 90, 3, 1) - .5); col = c[:, None] * ALL; t = np.ones(len(x)); ro = np.full(len(x), .52)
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
        cr = up & (z > .06) & (z < .13); h -= cr * .0009 * np.clip(np.sin(z * 420 + 5 * fbm(p, 30, 2, 9)), 0, 1) ** 4 * smooth(.03, .06, y); scuff = smooth(.62, .8, fbm(p, 70, 3, 12)) * smooth(.06, .02, y); col = col * (1 + .5 * scuff)[:, None]; ro = np.where(up, (.34 if kd in ("dress", "loafer") else .50) + .25 * scuff + .1 * (fbm(p, 200, 2, 3) - .5), ro); dark = (.40 * (1 + .9 * smooth(.010, 0, y) * fbm(p, 50, 2, 4)))[:, None]; col = np.where(so[:, None], dark, col); ro = np.where(so, .6, ro); col = np.where(la[:, None], .62 - .2 * (np.abs((A[:, 1:2] / .0022) % 1 - .5) * 2), col)          # sole and laces too have their colour from the palette: between a place that does and a dark one that does not lies a pale line
    seam = line(A[:, 3], .0011) * ~la * (A[:, 2] < 4); col = col * (1 - .55 * seam)[:, None]; h -= .0006 * seam
    if kd in ("boot", "dress"): s = stitches(A[:, 3] + (.0022 if kd == "boot" else .0016), z + x, .0007, .0042) * so * (np.abs(n[:, 1]) > .3); col = col * (1 - s[:, None]) + s[:, None] * ([.30, .24, .13] if kd == "boot" else [.10, .085, .06])
    if kd == "loafer":                                                         # the raised seam round the vamp, and the strap over it
        zt = z1 - .040; v = np.where(z > zt, np.hypot(x * 1.05, (z - zt) * .92), ax) - .026; ap = up & (z > .062) & (y > .03); h += ap * .0011 * line(v, .0022) - ap * .0004 * line(np.abs(v) - .0030, .0009); col = col * (1 - .28 * ap * line(np.abs(v) - .0028, .0010))[:, None]; b = np.abs(z - .083 + .10 * ax) - .0105; h += up * .0016 * smooth(.0008, -.0008, b); col = col * (1 - .35 * up * line(b, .0012))[:, None]; slot = up & (np.abs(z - .083 + .1 * ax) < .0022) & (ax < .011); col[slot] *= .35; h -= slot * .0012
    ins = A[:, 2] == 8; col[ins] = .3; return col, t, ro, h


# ---------------------------------------------------------------- skin

def lips():
    """how much a corner of the base mesh belongs to the lips, from what the targets for full lips move"""
    o = np.zeros(len(base()["v"]))
    for n in ("mouth/mouth-lowerlip-volume-incr", "mouth/mouth-upperlip-volume-incr"): i, d = target(n); m = np.linalg.norm(d, axis=1); o[i] = np.maximum(o[i], m / np.percentile(m, 97))
    return np.clip(o, 0, 1)


def skin(q, age=30, dusk=.9, man=False, beard=0., brow=1., browtone=None, blush=1., lip=None, freckles=0., vary=1, root=.45, sock=None, **k):
    """x: places in the resting pose; the landmarks come from the corners of the base mesh"""
    x, n = q["x"], q["n"]; w = q["w"]; H = q["face"]; hd = q["W"][:, BI["head"]] > .4; hand = q["W"][:, BI["handL"]] + q["W"][:, BI["handR"]] > .5; lx = np.abs(x[:, 0]); y = (x[:, 1] - H["ey"]) / H["k"]; ex = lx - H["ex"]; f = hd & (n[:, 2] > -.2); m = fbm(x, 60, 4, 1) - .5; c = np.ones((len(x), 3)); red = np.zeros(len(x)); po = smooth(.60, .86, noise(x, 1150, 3)); h = (-.00010 * po + .00007 * (fbm(x, 700, 2, 13) - .5)) * (.45 + .55 * hd); c = c * (1 - .07 * po * hd)[:, None]
    def ball(p, r): return np.exp(-(((np.stack([lx, x[:, 1], x[:, 2]], 1) - p) / r) ** 2).sum(1))
    red += blush * .55 * ball([H["ex"] + .014, H["ey"] - .034 * H["k"], H["ez"]], [.021, .017, .03]) * hd + .50 * ball(H["tip"], [.013, .013, .016]) * hd + .40 * ball(H["chin"], [.014, .012, .02]) * hd + .75 * smooth(H["xe"] - .004, H["xe"] + .004, lx) * hd
    red += hand * (.24 + .42 * smooth(.45, .62, fbm(x, 70, 2, 6))); red += hd * .22 * smooth(.42, .70, fbm(x, 85, 3, 15)); red *= .55 + .9 * fbm(x, 55, 4, 4); c *= 1 + .20 * m[:, None] * [.5, 1, 1.1]; c *= 1 + (.05 * f * smooth(.028, .050, y))[:, None] * [.2, .1, -1.2]
    # no face is of one tone: blotches near a centimetre wide (a texel is two millimetres, finer would be lost), redder ones on cheeks and nose, here and there a mole
    sh = np.random.default_rng(vary + 7).uniform(-9, 9, 3); bl = fbm(x + sh, 120, 3, 51) - .5; c *= 1 + (.13 * bl * (.45 + .55 * hd))[:, None] * [.8, 1, 1.15]; red += hd * .34 * smooth(.55, .80, fbm(x + sh, 140, 3, 52)) * (.4 + .6 * ball([H["ex"], H["ey"] - .03 * H["k"], H["ez"]], [.035, .03, .05]) + .5 * ball(H["tip"], [.016, .016, .02]))
    mole = smooth(.950, .975, noise(x + sh, 330, 53)) * (hd | (x[:, 1] > H["ey"] - .25)); c *= 1 - .34 * mole[:, None] * [.70, .80, .88]; h -= mole * .00003
    # the fold from the nose to the corner of the mouth, and the shade beside the nostrils: from thirty on it shows
    fold = f * smooth(.006, .002, np.abs(lx - (.0175 + .30 * (H["tip"][1] - x[:, 1])))) * smooth(H["tip"][1] + .004, H["tip"][1] - .008, x[:, 1]) * smooth(H["chin"][1] + .018, H["chin"][1] + .032, x[:, 1]) * smooth(.012, .016, lx)
    c *= 1 - (fold * (.05 + .10 * smooth(25, 60, age)))[:, None] * [.85, 1, 1]; h -= fold * .0004 * smooth(22, 60, age); c *= 1 - (.09 * ball([.012, H["tip"][1] + .004, H["tip"][2] - .012], [.006, .006, .008]) * hd)[:, None] * [.8, 1, 1]
    c *= 1 + np.minimum(red, 1.1)[:, None] * [.06, -.23, -.205]
    # shaved beard: cooler and darker
    # its upper edge is no line across the face at the height of the nose: it runs from under the nose to the corners of the mouth and up the cheek to the sideburns, frayed, and the lips are bare
    top = H["tip"][1] - .016 + smooth(.026, .068, lx) * (H["ey"] - .035 - H["tip"][1] + .016) + .005 * (noise(x, 150, 19) - .5)
    jaw = smooth(top + .003, top - .011, x[:, 1]) * smooth(H["ez"] - .115, H["ez"] - .07, x[:, 2]) * hd * (1 - smooth(.25, .6, q["lips"])); jaw = jaw * smooth(H["chin"][1] - .045, H["chin"][1] - .02, x[:, 1])
    if man: st = .55 + .45 * smooth(.45, .75, noise(x, 1300, 9)); c *= 1 - (.10 + .40 * beard) * (jaw * st)[:, None] * [1.05, .95, .80]
    # round the eyes
    d = np.sqrt((ex / .021) ** 2 + ((y + .008) / .013) ** 2); c *= 1 - .13 * (np.exp(-d ** 2) * f)[:, None] * [.95, 1.02, .98] * (1 + age / 80); e = np.linalg.norm(np.stack([lx - H["ex"], x[:, 1] - H["ey"], x[:, 2] - H["ez"]], 1), axis=1) - H["er"]; rim = smooth(.0050, .0022, e) * hd; upper = smooth(-.004, .002, x[:, 1] - H["ey"]); c *= 1 - rim[:, None] * (.35 + .60 * upper)[:, None] * [1, 1, .98]
    # brows: hairs that lean outwards, thin where they begin and end, no two people the same
    own = np.random.default_rng(vary); v0, v1, v2, v3, v4 = own.uniform(-1, 1, 5); a = (lx - (H["ex"] - .0185 - .0015 * v0)) / (.0465 + .002 * v1); mid = .0232 + (.0040 + .0012 * v2) * np.sin(np.clip(a, 0, 1) * 2.35) - (.0045 + .0010 * v3) * smooth(.58, 1.05, a); th = (.0056 if man else .0043) * brow * (1 + .18 * v4) * (.55 + .45 * smooth(-.05, .22, a)) * (1 - .62 * smooth(.45, 1.05, a)); d = (y - mid) / np.maximum(th, 1e-5); lean = np.where(a < .3, .5, -.7); hr = .6 * noise(np.stack([lx + lean * y, y * .22, 0 * y], 1), 1050, 21) + .4 * noise(np.stack([lx + lean * y, y * .4, 0 * y], 1), 520, 22)
    b = np.where(d > 0, smooth(1.45, .05, d + .7 * (hr - .5)), smooth(1.25, .30, -d + .5 * (hr - .5))) * smooth(-.12, .26, a + .25 * (hr - .5)) * smooth(1.10, .72, a) * f * (.40 + 1.0 * smooth(.25, .75, hr)); c *= 1 - np.clip(b * (1.02 if man else .92), 0, .88)[:, None] * np.array([.82, .87, .91]) * (browtone or (1. if age < 62 else .5)); h += b * .00010
    # roots of the hair in the skin, before the hair itself begins
    if q.get("scalp") is not None: sc = q["scalp"]; g = smooth(-.0045, .0095, sc + .0030 * (noise(x, [420, 160, 420], 17) - .5) + .0025 * (noise(x, 1100, 18) - .5)); deep = smooth(.006, .017, sc); c *= 1 - (root * g + np.maximum(dusk - root, 0) * deep)[:, None] * (np.array([.90, .96, 1.]) + deep[:, None] * [.075, .03, 0.]); red = red * (1 - g)          # under the hair the head is dark: what shines through a parting is not bare skin
    # lips: soft edges, the upper one darker, the line between them
    lp = q["lips"]; li = np.flatnonzero(lp > .5); L = smooth(.34, .74, lp + .16 * m); wide = lx[li].max() if len(li) else .02; mouth = x[li, 1].mean() if len(li) else 0; cy = x[li[lx[li] > wide * .82], 1].mean() if len(li) else 0; L = np.maximum(L, .8 * smooth(wide * 1.30, wide * .96, lx) * smooth(wide * .7, wide * .9, lx) * smooth(.0036, .0014, np.abs(x[:, 1] - cy)) * f); tone = np.array(lip if lip is not None else (.90, .72, .72) if man else (.72, .42, .46) if own.random() < .16 else (.86, .63, .64)) * (1 + .05 * own.uniform(-1, 1, 3)); upper = smooth(-.0015, .0015, x[:, 1] - mouth); c = c * (1 - L[:, None]) + c * L[:, None] * tone * (1 - .10 * upper + .13 * (noise(x, [900, 60, 900], 5) - .5))[:, None]; h -= L * .0002 * noise(x, [1100, 60, 60], 7)
    if len(li) > 5:                                                            # behind the lips it is dark
        mo = np.flatnonzero(hd & (q["lips"] < .45) & (lx < wide * .84) & (np.abs(x[:, 1] - mouth) < .0045)); T_ = cKDTree(x[li][:, :2]); dd, j = T_.query(x[mo][:, :2]); back_ = smooth(.0025, .0065, x[li][j, 2] - x[mo, 2]) * smooth(.008, .004, dd); c[mo] = c[mo] * (1 - back_[:, None] * [.80, .90, .90])
    if freckles: s = smooth(.70, .80, noise(x, 420, 31)) * smooth(.35, .6, fbm(x, 40, 2, 33)) * (ball([H["ex"] * .8, H["ey"] - .03, H["ez"]], [.04, .03, .06]) + .15); c *= 1 - freckles * s[:, None] * [.25, .42, .52]
    if age > 30 and age <= 45: a_ = (age - 30) / 60; fo = f * smooth(.030, .040, y) * smooth(.075, .06, y) * smooth(.045, .03, lx); h -= fo * .0008 * a_ * np.clip(np.sin((y + .004 * np.sin(lx * 60)) * 760), 0, 1) ** 3; cf = f * smooth(.014, .022, ex) * smooth(.045, .03, ex) * smooth(.022, .010, np.abs(y)); h -= cf * .0007 * a_ * np.clip(np.sin(np.arctan2(y, ex) * 26), 0, 1) ** 2     # the first lines at the eyes and on the forehead
    if age > 45: s = smooth(.74, .80, noise(x, 190, 41)) * (.5 + hand); a_ = (age - 45) / 35; c *= 1 - .30 * a_ * s[:, None] * [.6, 1, 1.1]; fo = f * smooth(.030, .040, y) * smooth(.075, .06, y) * smooth(.045, .03, lx); h -= fo * .0011 * a_ * np.clip(np.sin((y + .004 * np.sin(lx * 60)) * 760), 0, 1) ** 3; cf = f * smooth(.014, .022, ex) * smooth(.045, .03, ex) * smooth(.022, .010, np.abs(y)); h -= cf * .0008 * a_ * np.clip(np.sin(np.arctan2(y, ex) * 26), 0, 1) ** 2
    # nails
    tz = f * np.clip(smooth(.034, .012, lx) * smooth(H["tip"][1] - .02, H["tip"][1], x[:, 1]) + smooth(.050, .030, lx) * smooth(.028, .045, y), 0, 1); ro = .64 - .21 * tz - .04 * L + .12 * m + .08 * po + .10 * bl; ro = np.where(hd, ro, ro + .06)
    far = k.get("far")
    if far is not None:                                                        # at 40 m a face is skin with two darker spots and a hint of a mouth
        fa = far & hd; u = .82 * np.exp(-((ex / .017) ** 2 + ((y - .006) / .015) ** 2)) * f; mo = .34 * np.clip(q["lips"], 0, 1) * f; b_ = np.ones((len(x), 3)) * (1 - .10 * smooth(H["tip"][1] - .02, H["chin"][1] - .02, x[:, 1]))[:, None]; b_ = b_ * (1 - u[:, None] * [.55, .62, .66]) * (1 - mo[:, None] * [.35, .75, .75]); 
        if man: b_ = b_ * (1 - (.12 + .4 * beard) * jaw[:, None])
        c[fa] = b_[fa]; ro[fa] = .62; h[fa] = 0
    t = np.ones(len(x))
    if sock is not None:                                                       # knitted, ribbed lengthwise, with a hem
        d = sock[1] - x[:, 1] + .0015 * np.sin(lx * 90); on = (d > 0) & ~hd & (q["W"][:, [BI[a + S] for a in ("shin", "foot", "toe") for S in "LR"]].sum(1) > .5); g = np.sin(np.arctan2(lx - .1, x[:, 2] + .02) * 70); k_ = (1 + .10 * g + .16 * (fbm(x, 90, 3, 5) - .5)) * (1 - .30 * line(d - .018, .0012)); c[on] = np.array(sock[0]) * k_[on][:, None]; t[on] = 0; ro[on] = .93; h[on] = (.0010 * smooth(0, .0012, d) + .00025 * g)[on]
    return c, t, ro, h


def eye(q, iris=(.09, .05, .025), far=None, **k):
    """A: where on the ball: 4..6 = direction from its middle"""
    d = norm(q["A"][:, 4:7]); a = np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))); an = np.arctan2(d[:, 1], d[:, 0]); c = np.array([.50, .47, .445]) * (1 - .25 * smooth(35, 75, a))[:, None] * (1 - np.array([.0, .10, .10]) * smooth(25, 60, a)[:, None]); f = .7 + .6 * noise(np.stack([np.cos(an), np.sin(an), a * .02], 1), 9, 3); ir = np.array(iris) * f[:, None] * (1 + .9 * smooth(16, 9, a))[:, None]; m = smooth(23.0, 21.4, a)[:, None]; ir = ir * (1 - .65 * smooth(18.5, 22, a))[:, None]; c = c * (1 - m) + ir * m; c = c * (1 - smooth(9.2, 8.2, a))[:, None] + .004; up = smooth(.05, .42, d[:, 1]); c = c * (1 - .55 * up)[:, None]; c = c if far is None else np.where(far[:, None], [.10, .068, .052], c); return c, np.zeros(len(a)), np.where(far, .6, .10) if far is not None else np.full(len(a), .10), np.zeros(len(a))


def hair_(q, root=.0, tips=.30, even=0., **k):
    """single hairs along the locks, every lock with its own tone, dark where it comes out of the head, lighter where it ends"""
    from hair import strands
    h = q["piece"]; h = h.get("base", h); s, sl, rn, tg, end, ac = strands(h, q["x"], q["n"]); s = smooth(.12, .88, s); c = (.75 + .40 * s + .27 * (rn - .5)) * (1 - .10 * np.clip(ac, 0, 1.3) ** 2) * (.72 + .28 * smooth(0, .30, end) + tips * smooth(.45, 1, end)) + root * 0; c = np.maximum(c, .10); c = c * (1 - even) + even * (.86 + .22 * (c - .9)); g = np.stack([c * 1.0, c * (.985 + .03 * rn), c * (.96 + .06 * rn)], 1); curly = h.get("style") in ("afro", "curly"); ro = (.90 if curly else .66) + .08 * (1 - s); high = .00035 * s
    if curly and q["piece"]["kind"] != "wisps": z, deep = coils(q["x"], q["n"], *((.0088, .0036) if h["style"] == "afro" else (.0118, .0043))); z = z if h["style"] == "afro" else .28 + .5 * z + .22 * s; g = (.52 + .62 * z)[:, None] * (.62 + .38 * deep)[:, None] * (.90 + .20 * rn)[:, None] * [1., .985, .965]; s = z; high = .0011 * z * deep
    # how much of the hair is there: thin ends come apart into strands, and at the hairline the skin shows between the roots
    if q["piece"]["kind"] == "wisps": return g, strand(q["A"][:, 0], q["A"][:, 1], q["A"][:, 3], q["piece"].get("base", {}).get("style")), ro, 0 * s
    A = q["A"]; k = smooth(.0090, .0015, A[:, 3]) * (.35 + .65 * smooth(.35, .95, end)); loose = dict(long=.10, wavy=.09, lob=.07, bob=.040, bangs=.035, mid=.045).get(h.get("style")); loose = loose if loose is None else min(loose, .9 * h.get("ragged", 1.)); k = k if loose is None else np.maximum(k * (.25 + .75 * smooth(loose * 1.5, loose * .7, above(q["piece"]["x"], q["x"]))), .92 * smooth(.81, .995, end) * smooth(loose, loose * .5, above(q["piece"]["x"], q["x"]))); o = smooth(-.14, .14, s - (1.20 * k - .30)); l = np.clip(A[:, 1] / .0115, -.3, 1); o = np.minimum(o, np.where(A[:, 0] < .0085, smooth(-.16, .16, s + 1.25 * l - .66), 1))
    if q["piece"]["kind"] == "beard":                                          # it thins out over the last centimetre into single hairs, and the skin shows through it here and there
        p_ = fbm(q["x"], 260, 3, 61); o = smooth(-.24, .24, .45 * s + .55 * p_ + 1.55 * l - 1.02); g = g * (.86 + .28 * p_)[:, None]
    return g, o, ro, high


def above(a, x, n=36):
    """how high places lie above the lower edge of the hair `a` on their side of the head"""
    m = np.array([np.median(a[:, 0]), np.median(a[:, 2])]); az = lambda p: np.floor((np.arctan2(p[:, 0] - m[0], p[:, 2] - m[1]) / 2 / np.pi + .5) * n).astype(int) % n; low = np.full(n, a[:, 1].max()); np.minimum.at(low, az(a), a[:, 1]); low = np.median(np.stack([np.roll(low, i) for i in (-1, 0, 1)]), 0); return x[:, 1] - low[az(x)]


def coils(x, n, cell, turn):
    """small curls over a surface: each is a spiral about `cell` across whose hairs are `turn` apart, one lying over the next. Gives how high the hair is (0..1) and how deep the place between them"""
    k = np.floor(x / (cell * .62)).astype(np.int64); _, i = np.unique(k @ [73856093, 19349663, 83492791], return_index=True); c, m = x[i], n[i]; rg = np.random.default_rng(5); r = rg.random((len(c), 5)); a = norm(np.cross(m, norm(r[:, :3] - .5))); b = np.cross(m, a); d, j = cKDTree(c).query(x, 7, workers=8); e = x[:, None] - c[j]; u, v = (e * a[j]).sum(-1), (e * b[j]).sum(-1) * (1 + .5 * r[j, 4]); l = np.hypot(u, v); w_ = .9 * r[j, 3] - 1.3 * (l / cell) ** 2 - .6 * (np.abs((e * m[j]).sum(-1)) / cell); q = w_.argmax(1); t = np.arange(len(x)); l, u, v, h = l[t, q], u[t, q], v[t, q], r[j[t, q]]; ring = .5 + .5 * np.sin(6.283 * (l / turn + h[:, 0]) + np.sign(h[:, 1] - .5) * np.arctan2(v, u)); top = np.sort(w_, 1); return np.clip(ring * (1 - .35 * smooth(cell * .35, cell * .8, l)) + .16 * (h[:, 2] - .5), 0, 1), smooth(.0, .22, top[:, -1] - top[:, -2]) * smooth(cell * 1.1, cell * .5, l)


def strand(u, v, i, style=None):
    """a lock (across -1..1, along 0..1) that comes apart into single strands towards its end"""
    from hair import rnd
    i = np.floor(i) % 14; k = u * 2.6 + rnd(i, 3) * 9 + .5 * np.sin(v * 5 + rnd(i, 5) * 6); c = np.floor(k); f = k - c; a, b = rnd(c + 13 * i, 7), rnd(c + 1 + 13 * i, 7); n = a + (b - a) * f * f * (3 - 2 * f); fine = noise(np.stack([u * 9 + i * 7, v * 2.2 + i, i], 1), [1, 1, 1], 5); e = smooth(.0, .22, v); return smooth(-.10, .10, .62 * n + .38 * fine - (.05 + .80 * smooth(.25, 1.02, v)) + .12 - .45 * smooth(.62, 1., np.abs(u))) * e


def curls(q, **k):
    """small coils on a card, seen from the side: turns in front lighter than those behind. A: across, along, 5, which picture"""
    A = q["A"]; c, o, ao = np.full(len(A), .5), np.zeros(len(A)), np.ones(len(A)); style = q["piece"].get("style", "curly"); afro = style == "afro"
    for i in np.unique(np.round(A[:, 3])):
        m = np.flatnonzero(np.round(A[:, 3]) == i); rg = np.random.default_rng(int(i) + 11); P, Z, S, R = [], [], [], []
        for j in range(9 if afro else 6):
            s = np.linspace(0, 1, 420); r = rg.uniform(.10, .17) if afro else rg.uniform(.15, .25); turns = rg.uniform(3.2, 5.2) if afro else rg.uniform(1.8, 3.2); f = 2 * np.pi * (turns * s + rg.random()); x0 = rg.uniform(-.72, .72); y1 = rg.uniform(.25, .82); x1 = x0 * 1.05 + rg.uniform(-.28, .28); r = r * (1 - .35 * s); P.append(np.stack([x0 + (x1 - x0) * s + r * np.cos(f), -1.05 + (y1 + 1.05) * s + .62 * r * np.sin(f)], 1)); Z.append(np.sin(f) + rg.uniform(-.8, .8)); S.append(s); R.append(np.full(len(s), rg.uniform(.045, .075)) * (1 - .55 * s ** 3))
        P, Z, S, R = np.vstack(P), np.concatenate(Z), np.concatenate(S), np.concatenate(R); d, j = cKDTree(P).query(A[m, :2], 14, workers=8); cov = smooth(1.25, .55, d / R[j]); z = np.where(cov > .3, Z[j], -9); b = z.argmax(1); a = np.arange(len(m)); o[m] = cov.max(1); jj = j[a, b]; c[m] = (.50 + .20 * np.clip(Z[jj], -1.4, 1.4)) * (.80 + .30 * S[jj]); root = smooth(-.35, -.95, A[m, 1]); o[m] = np.maximum(o[m], root * smooth(1., .75, np.abs(A[m, 0]))); ao[m] = .50 + .50 * smooth(-1., .1, A[m, 1])
    q["ao"] = ao; c = np.maximum(c * 1.25, .18); return np.stack([c] * 3, 1), o, np.full(len(c), .92), 0 * c


def plain(q, colour=(.02, .02, .02), rough=.5, tint=0., **k): return np.tile(np.array(colour, float), (len(q["x"]), 1)), np.full(len(q["x"]), float(tint)), np.full(len(q["x"]), rough), np.zeros(len(q["x"]))


def hat(q, kind="cap", colour=(.05, .055, .07), **k):
    A, p, x = q["A"], q["A"][:, 4:7], q["x"]; az, h_ = A[:, 0] / .09, A[:, 1]; peak = A[:, 2] == 1; ins = A[:, 2] == 8; c = 1 + .10 * (fbm(p, 60, 3, 2) - .5) + .08 * (noise(p, 900, 3) - .5); h = np.zeros(len(c)); ro = np.full(len(c), .90)
    if kind == "beanie":
        d = k.get("fold", .056); u = np.where(h_ < d, A[:, 0], A[:, 0] * .5); rr = np.abs((A[:, 0] / .0068) % 1 - .5) * 2; row = np.abs(((h_ + rr * .0016) / .0036) % 1 - .5) * 2; h = .0019 * smooth(.2, .8, rr) + .0003 * row; c = c * (1 - .34 * (1 - smooth(.15, .6, rr))) * (1 - .08 * (1 - row)) * (1 - .42 * line(h_ - d - .001, .0022)); fz = noise(p, 420, 8); c = c * (1 + .10 * (fz - .5)); ro[:] = .95
    elif kind == "hard": c = 1 + .06 * (fbm(p, 30, 3, 2) - .5) - .22 * smooth(.62, .74, fbm(p, 55, 4, 5)); ro = .34 + .30 * smooth(.5, .7, fbm(p, 40, 3, 6)); h = .0001 * noise(p, 300, 1)
    else:
        a = np.abs((az / np.radians(60)) % 1 - .5) * 2; r = .086 * np.sqrt(np.maximum(1 - (h_ / .135) ** 2, .02)); s = np.where(peak | ins, 9, (1 - a) * np.radians(30) * r); c = c * (1 - .30 * line(s, .0012)); st = np.maximum(stitches(s - .003, h_), stitches(s - .0062, h_)); e = np.hypot(np.where(peak | ins, 9, a * np.radians(30) * r), h_ - .082); c = c * (1 - .7 * smooth(.0024, .0016, e)); h -= .0008 * line(s, .0014); h += .0010 * (line(e - .0032, .0012)); rows_ = np.where(peak, np.abs((A[:, 3] * .066 / .0085) % 1 - .5) * 2, 0); st = np.where(peak, stitches((1 - rows_) * .00425, A[:, 0] * .08), st); h -= peak * .0006 * line((1 - rows_) * .00425, .0010); tw = noise(np.stack([p[:, 0] + p[:, 1], p[:, 1] * .1, p[:, 2]], 1), [900, 60, 900], 5) - .5; c = (c + .10 * tw) * (1 - .15 * st) * (1 + .12 * line(np.where(peak, A[:, 3] - 1, 9), .05)); h += .0001 * tw
    col = np.array(colour) * c[:, None]; col = np.where(ins[:, None], col * .8, col); return col, np.zeros(len(c)), ro, h


def bag(q, colour=(.04, .045, .055), trim=(.02, .02, .022), strap=False, flap=False, leather=False, **k):
    """packs and purses: x of the piece is where it is worn, A[4:7] its own axes"""
    x, n, p = q["x"], q["n"], q["A"][:, 4:7]; col = np.tile(np.array(colour, float), (len(x), 1)); h = np.zeros(len(x)); m = p if not strap else x; c = 1 + .12 * (fbm(m, 45, 3, 2) - .5); weave = np.sin(m[:, 0] * 3900) * np.sin((m[:, 1] + m[:, 2]) * 3900); h += .00010 * weave * (not leather); c = c * (1 + .06 * weave * (not leather)); ro = np.full(len(x), .50 if leather else .78)
    if leather: g = fbm(m, 420, 3, 4) - .5; c = c * (1 + .14 * g) * (1 + .25 * (smooth(.55, .8, fbm(m, 26, 3, 6)))); h += .0003 * g; ro = ro + .10 * g
    if not strap:
        w, hi, d = q["piece"]["size"]; T = np.array(trim, float)
        if flap: e = p[:, 1] - hi * .20 + hi * .30; f = p[:, 2] > d * .3; c = c * (1 - .45 * line(np.where(f, e, 9), .0018)); st = stitches(np.where(f, np.minimum(np.abs(e - .005), np.abs(np.abs(p[:, 0]) - w / 2 + .006)), 9), p[:, 0] + p[:, 1], .0009, .0045); c = c * (1 + .35 * st); b = np.hypot(p[:, 0], e - .012); met = f & (b < .008); col[met] = [.42, .36, .24]; ro = np.where(met, .3, ro)
        else:
            back = p[:, 2] < 0; side = np.where((p[:, 1] > -hi * .30) & (np.abs(p[:, 2] + d * .02) < .03), np.abs(p[:, 2] + d * .02), 9); y0 = -hi * .19 + hi * .16; pk = np.where((p[:, 2] < -d * .5) & (np.abs(p[:, 0]) < w * .34), np.abs(p[:, 1] - y0), 9); z = np.minimum(side, pk); m_ = z < .0042; col[m_] = T * .6; tee = z < .0016; al = np.where(side < pk, p[:, 1] + p[:, 0], p[:, 0]); col[tee] = np.array([.16, .16, .16]) * (.5 + .8 * smooth(.3, .6, np.abs((al[tee] / .003) % 1 - .5) * 2))[:, None]; h += .0010 * smooth(.0045, .0035, z); c = c * (1 - .35 * line(z - .0052, .0012)); st = stitches(z - .0085, al, .0008, .0036); c = c * (1 - .2 * st); s = np.abs(np.abs(p[:, 0]) - w * .455 * (1 - .16 * smooth(-.1, .5, p[:, 1] / hi))); s = np.where(back & (p[:, 2] < -d * .25), s, 9); c = c * (1 - .28 * line(s, .0018)); bo = p[:, 1] < -hi * .40; col[bo] = T; c = c * (1 - .3 * line(p[:, 1] + hi * .40, .0016))
        dirt = smooth(.55, .8, fbm(p, 14, 3, 9)); c = c * (1 + .12 * dirt)
    return col * c[:, None], np.zeros(len(x)), ro, h


def sack(q, colour=(.36, .22, .12), paper=True, **k):
    """a shopping bag of brown paper, creased, with folds at its sides; or one of plain canvas with seams"""
    p, n = q["A"][:, 4:7], q["n"]; w, hi, d = q["piece"]["size"]; f = fbm(p, 30, 4, 2); r = 1 - np.abs(f - .5) * 2; c = 1 + .16 * (fbm(p, 12, 3, 7) - .5); top = hi / 2 - p[:, 1]
    if paper: cr = smooth(.93, .995, r); c = c * (1 - .22 * cr) * (1 - .25 * line(np.where(np.abs(p[:, 0]) < d * .45, p[:, 2] * 0 + np.abs(p[:, 0]), 9) * (np.abs(n[:, 2]) > .6) + 9 * (np.abs(n[:, 2]) <= .6), .002)) * (1 - .18 * line(top - .036, .0016)); h = -.0009 * cr; ro = np.full(len(c), .82)
    else: weave = np.sin(p[:, 2] * 2600) * np.sin(p[:, 1] * 2600); c = c * (1 + .07 * weave) * (1 - .25 * line(top - .030, .0016)); st = stitches(top - .026, p[:, 2] + p[:, 0]); c = c * (1 - .2 * st); h = .00012 * weave; ro = np.full(len(c), .93)
    return np.array(colour) * c[:, None], np.zeros(len(c)), ro, h


def wrap(q, colour=(.30, .07, .06), second=None, stripe=.018, wool=False, silk=False, wound=False, end=False, seed=1, **k):
    """scarves, headscarves, turbans, ties: thin cloth with its own colour, a second one in checks or slanting stripes"""
    A, p = q["A"], q["A"][:, 4:7]; col = np.tile(np.array(colour, float), (len(p), 1)); u, v = A[:, 0], A[:, 1]; c = 1 + .10 * (fbm(p, 14, 3, seed) - .5); h = np.zeros(len(p)); ro = np.full(len(p), .92)
    if silk:
        if second is not None: a = ((u * .8 + v) / stripe) % 1; m = smooth(.06, .0, np.abs(a - .5) - .16) ; col = col * (1 - m[:, None]) + np.array(second) * m[:, None]
        rib = np.sin((u * .8 + v) * 2 * np.pi / .0011); h += .00005 * rib; c = c * (1 + .05 * rib); ro[:] = .46
    elif wool:
        if second is not None: a, b = np.abs((u / .046) % 1 - .5) * 2, np.abs((v / .046) % 1 - .5) * 2; m = .5 * smooth(.42, .52, a) + .5 * smooth(.42, .52, b); col = col * (1 - m[:, None]) + np.array(second) * m[:, None]
        f = fbm(p, 520, 3, 2) - .5; tw = np.sin((u + v) * 2 * np.pi / .0032); c = c * (1 + .30 * f + .08 * tw); h += .00022 * tw + .00035 * f; ro[:] = .95
    else:
        g = np.sin(u * 5200) * np.sin(v * 5200); c = c * (1 + .04 * g); h += .00005 * g; ro[:] = .86 if not wound else .90
        if second is not None: j = np.floor(v / .017); a, b = ((u / .019 + .5 * (j % 2)) % 1 - .5) * .019, ((v / .017) % 1 - .5) * .017; d = np.hypot(a, b); e = np.arctan2(b, a); m = smooth(.0009, -.0002, d - .0034 * (1 + .30 * np.cos(5 * e + j))) * smooth(.0004, .0013, d); col = col * (1 - m[:, None]) + np.array(second) * m[:, None]
    return col * c[:, None], np.zeros(len(p)), ro, h


KIND = dict(wrap=wrap, sack=sack, hat=hat, bag=bag, fleece=fleece, shirting=shirting, lycra=lycra, nylon=nylon, hivis=hivis, flowers=flowers, denim=denim, knit=knit, jersey=jersey, wool=wool, twill=twill, leather=leather, shoe=shoe, skin=skin, eye=eye, hair=hair_, wisps=hair_, curls=curls, plain=plain)

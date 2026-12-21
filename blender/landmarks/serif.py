"""Roman capitals for carved and cast lettering: thick and thin strokes, bracketed serifs. text_shapes(text, height) -> (polygon, width), like glyphs.py."""
import math
from shapely import affinity
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

S, H, F = .145, .062, .030     # stem, hairline, thickness of a serif


def ser(x, y, w, up, l=.075, r=None):
    """serif on the end of a stroke that is w wide round x; up: +1 it stands on y, -1 it hangs from y"""
    r = l if r is None else r
    a, b = x - w / 2, x + w / 2
    k = .075
    left = [(a - l, y), (a - l, y + up * F * .7), (a - l * .45, y + up * F * 1.1), (a - .008, y + up * k)] if l else [(a, y)]
    right = [(b + .008, y + up * k), (b + r * .45, y + up * F * 1.1), (b + r, y + up * F * .7), (b + r, y)] if r else [(b, y)]
    return Polygon(left + right).buffer(0) if l or r else Polygon()


def stem(x, w=S, y0=0.0, y1=1.0, foot=True, head=True):
    out = [box(x - w / 2, y0, x + w / 2, y1)]
    if foot:
        out.append(ser(x, y0, w, 1))
    if head:
        out.append(ser(x, y1, w, -1))
    return unary_union(out)


def stroke(x0, y0, x1, y1, w):
    """slanting stroke, w measured level"""
    return Polygon([(x0 - w / 2, y0), (x0 + w / 2, y0), (x1 + w / 2, y1), (x1 - w / 2, y1)]).buffer(0)


def arm(x0, x1, y, side, tall=.17):
    """level hairline with a beak at its right end; side +1: the beak hangs down, -1: it stands up, 0: both"""
    out = [box(x0, y - H / 2, x1, y + H / 2)]
    for s in ((1, -1) if side == 0 else (side,)):
        e = y + s * H / 2
        out.append(Polygon([(x1 - .10, e - s * H), (x1, e - s * H * .5), (x1 + .012, e - s * (tall + (0 if side else -.05))), (x1 - .018, e - s * (tall + (0 if side else -.05)))]).buffer(0) if side else Polygon([(x1 - .05, y), (x1, y + s * .10), (x1 - .02, y + s * .10)]))
    if side:
        s = side
        e = y + s * H / 2
        out.append(Polygon([(x1 - .13, e), (x1, e), (x1 + .012, e - s * tall), (x1 - .02, e - s * tall), (x1 - .05, e - s * H * 1.1), (x1 - .13, e - s * H)]).buffer(0))
    return unary_union(out)


def ell(cx, cy, rx, ry, n=16):
    return affinity.scale(Point(cx, cy).buffer(1, n), rx, ry)


def bowl(x, y0, y1, w, t=S * 1.03):
    """half round from the stem at x to the right, between the levels, w wide"""
    r = (y1 - y0) / 2
    q = ell(x, (y0 + y1) / 2, w, r).difference(ell(x, (y0 + y1) / 2, w - t, r - H))
    return unary_union([q.intersection(box(x, y0 - 1, x + 3, y1 + 1)), box(x - .02, y1 - H, x + .01, y1), box(x - .02, y0, x + .01, y0 + H)])


def ring(cx, rx, t=S * 1.08):
    return ell(cx, .5, rx, .515, 24).difference(ell(cx, .5, rx - t, .515 - H * .85, 24))


def glyph(c):
    x = .075 + S / 2
    U = unary_union
    if c == "I":
        return stem(x), S + .15
    if c == "L":
        return U([stem(x), arm(x, .60, H / 2, -1, .21)]), .62
    if c in "EF":
        return U([stem(x), arm(x, .565, 1 - H / 2, 1), arm(x, .47, .52, 0)] + ([arm(x, .60, H / 2, -1, .20)] if c == "E" else [])), .62 if c == "E" else .58
    if c == "T":
        w = .74
        m = w / 2
        return U([stem(m, head=False), arm(m, w, 1 - H / 2, 1, .19), affinity.scale(arm(m, w, 1 - H / 2, 1, .19), -1, 1, origin=(m, 0))]), w
    if c == "H":
        return U([stem(x), stem(.80 - x), box(x, .50, .80 - x, .50 + H)]), .80
    if c == "N":
        a, b = .075 + H / 2, .84 - .075 - H / 2
        return U([stem(a, H, foot=True, head=False), stem(b, H, foot=False), ser(a, 1, H, -1, .075, 0), stroke(a + S * .35, 1, b - S * .30, 0, S * 1.12)]), .84
    if c == "M":
        a, b = .075 + H / 2, 1.0 - .075 - S / 2
        m = (a + b) / 2 - .01
        return U([stem(a, H, head=False), stem(b, S, head=False), ser(b, 1, S, -1, 0), ser(a, 1, H, -1, .075, 0), stroke(a + S * .40, 1, m, 0, S * 1.05), stroke(m, 0, b - S * .2, 1, H * 1.15)]), 1.0
    if c == "A":
        w = .82
        return U([stroke(.13, 0, w / 2 + .005, 1, H * 1.1), stroke(w - .15, 0, w / 2 - .02, 1, S * 1.1), box(.24, .31, .60, .31 + H), ser(.13, 0, H * 1.1, 1), ser(w - .15, 0, S * 1.1, 1, .06)]), w
    if c == "V":
        w = .80
        return U([stroke(w / 2 + .01, 0, .15, 1, S * 1.1), stroke(w / 2, 0, w - .13, 1, H * 1.1), ser(.15, 1, S * 1.1, -1, .06), ser(w - .13, 1, H * 1.1, -1)]), w
    if c == "W":
        w = 1.10
        return U([stroke(.36, 0, .15, 1, S), stroke(.35, 0, .55, 1, H * 1.1), stroke(.76, 0, .55, 1, S), stroke(.75, 0, w - .12, 1, H * 1.1), ser(.15, 1, S, -1, .06), ser(w - .12, 1, H * 1.1, -1), ser(.55, 1, S, -1, .05)]), w
    if c == "X":
        w = .80
        return U([stroke(w - .15, 0, .15, 1, S * 1.1), stroke(.13, 0, w - .14, 1, H * 1.1), ser(.15, 1, S * 1.1, -1, .06), ser(w - .15, 0, S * 1.1, 1, .06), ser(.13, 0, H * 1.1, 1), ser(w - .14, 1, H * 1.1, -1)]), w
    if c == "K":
        w = .78
        return U([stem(x), stroke(x + S * .3, .36, w - .13, 1, H * 1.15), stroke(w - .13, 0, .36, .60, S * 1.1), ser(w - .13, 1, H * 1.1, -1), ser(w - .13, 0, S * 1.1, 1, .06)]), w
    if c == "c":            # as in McKINLEY: small, its foot off the line
        g, w = glyph("C")
        return affinity.translate(affinity.scale(g, .72, .72, origin=(0, 0)), 0, .10), w * .72
    if c == "Y":
        w = .76
        m = w / 2
        return U([stem(m, y1=.46, head=False), stroke(m, .42, .14, 1, S * 1.05), stroke(m + S * .28, .42, w - .12, 1, H * 1.1), ser(.14, 1, S * 1.05, -1, .055), ser(w - .12, 1, H * 1.1, -1)]), w
    if c == "U":
        a, b, y = x, .77 - .075 - H / 2, .33
        r = (b + H / 2 - (a - S / 2)) / 2
        m = a - S / 2 + r
        k = ell(m, y, r, y + .015).difference(ell(m + .032, y, r - (S + H) / 2, y - H * .9)).intersection(box(-1, -1, 3, y))
        return U([stem(a, y0=y, foot=False), stem(b, H, y0=y, foot=False), k]), .77
    if c in "OQ":
        g = ring(.43, .41)
        return (g if c == "O" else U([g, stroke(.80, -.16, .46, .13, S * .9)])), .86
    if c in "CG":
        g = ring(.43, .41).difference(Polygon([(.45, .5), (1.4, .80), (1.4, .20)]))
        g = g.difference(box(.70, .27, 1.2, .73))
        tip = lambda s: Polygon([(.70, .5 + s * .46), (.735, .5 + s * .49), (.735, .5 + s * .22), (.705, .5 + s * .22), (.655, .5 + s * .40)]).buffer(0)
        if c == "C":
            return U([g, tip(1), affinity.scale(tip(-1), .9, 1, origin=(.735, .5))]), .78
        return U([g, tip(1), stem(.70, y0=.05, y1=.45, foot=False)]), .84
    if c == "D":
        return U([stem(x), bowl(x, 0, 1, .56)]), .80
    if c == "P":
        return U([stem(x), bowl(x, .43, 1, .42)]), .64
    if c == "R":
        return U([stem(x), bowl(x, .45, 1, .40), stroke(.68, 0, .37, .48, S * 1.08), ser(.70, 0, S, 1, 0, .06)]), .78
    if c == "B":
        return U([stem(x), bowl(x, .49, 1, .37), bowl(x, 0, .49 + H, .43)]), .68
    if c == "S":
        up, lo = ell(.30, .735, .235, .28), ell(.31, .265, .255, .28)
        a = up.difference(ell(.305, .735, .135, .215)).intersection(U([box(-1, .735, 2, 2), box(-1, .4, .30, .74)]))
        b = lo.difference(ell(.305, .265, .150, .215)).intersection(U([box(-1, -1, 2, .265), box(.31, .26, 2, .7)]))
        spine = Polygon([(.10, .66), (.19, .555), (.42, .44), (.47, .35), (.555, .30), (.52, .43), (.42, .535), (.20, .64), (.15, .73), (.075, .72)]).buffer(.012)
        tip = Polygon([(.475, .97), (.505, .985), (.515, .72), (.49, .72), (.42, .92)])
        return U([a, b, spine, tip, affinity.scale(tip, -1, -1, origin=(.302, .5))]).buffer(0), .60
    if c == "&":
        return glyph("8")
    if c in ".,":
        return ell(.09, .06, .07, .07, 8), .18
    return None, .34


def text_shapes(txt, height, gap=.10, stroke=None):
    fine = .004 if height > .45 or height < .21 else .014  # City Hall is read from two metres, a shop sign from the sidewalk
    out, x = [], 0.0
    for c in txt:
        g, w = glyph(c)
        if g is not None:
            out.append(affinity.translate(g, x, 0))
            x += w + gap
        else:
            x += w
    g = unary_union(out).simplify(fine)
    return affinity.scale(g, height, height, origin=(0, 0)), (x - gap) * height

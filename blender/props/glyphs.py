"""A small traffic-sign alphabet drawn from scratch (uniform strokes, flat ends, after the public-domain FHWA
"Standard Alphabets" drawings), so that signs need no licensed font. Capitals, digits and some punctuation.

text_shapes(s, height, ...) -> (shapely geometry with y up and baseline 0, width)
"""
import math
import sys
from pathlib import Path
sys.path.append(str(Path.home() / "scratch-ref/sf-drive/tools/bpy-site"))
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union


def _arc(cx, cy, rx, ry, a0, a1, n=14):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _glyph(ch, s):
    """list of centre lines for cap height 1, stroke s; returns (lines, width)"""
    h = s / 2
    B, T = h, 1 - h

    def O(w, b=B, t=T):
        r = (w - s) / 2
        c = w / 2
        ry = min(r * 1.15, (t - b) / 2)
        return _arc(c, t - ry, r, ry, 0, 180) + _arc(c, b + ry, r, ry, 180, 360) + [(c + r, t - ry)]
    W = {"I": s, "1": .34, "M": .82, "W": .92, "J": .55, "L": .52, "F": .54, "E": .56, "T": .56, "-": .36, ".": s, " ": .34, "/": .5, ":": s, "'": s, "&": .72,
         "A": .74, "V": .72, "Y": .7, "X": .68, "N": .66, "O": .66, "Q": .66, "G": .64, "C": .62, "D": .63, "H": .64, "U": .63, "K": .64, "R": .63, "P": .6, "B": .62, "S": .6, "Z": .58}
    w = W.get(ch, .6)
    c, L, R = w / 2, h, w - h
    r = (w - s) / 2
    ry = r * 1.15
    g = {
        "A": [[(h * .55 - .06, -.13), (c, 1.13 - .13 + .02)], [(w - h * .55 + .06, -.13), (c, 1.02)], [(.12, .27), (w - .12, .27)]],
        "B": [[(L, 0), (L, 1)], [(L, T), (c, T)] + _arc(c + .02, (T + .53) / 2, R - c - .04, (T - .53) / 2, 90, -90) + [(L, .53)], [(L, .53), (c, .53)] + _arc(c + .02, (B + .53) / 2, R - c - .02, (.53 - B) / 2, 90, -90) + [(L, B)]],
        "C": [_arc(c, T - ry, r, ry, 12, 180) + _arc(c, B + ry, r, ry, 180, 348)],
        "D": [[(L, 0), (L, 1)], [(L, T), (c - .04, T)] + _arc(c - .04, T - ry, R - c + .04, ry, 90, 0) + _arc(c - .04, B + ry, R - c + .04, ry, 0, -90) + [(L, B)]],
        "E": [[(w, B), (L, B), (L, T), (w, T)], [(L, .52), (w * .88, .52)]],
        "F": [[(L, 0), (L, T), (w, T)], [(L, .5), (w * .86, .5)]],
        "G": [_arc(c, T - ry, r, ry, 14, 180) + _arc(c, B + ry, r, ry, 180, 360) + [(R, .46), (c, .46)]],
        "H": [[(L, 0), (L, 1)], [(R, 0), (R, 1)], [(L, .52), (R, .52)]],
        "I": [[(c, 0), (c, 1)]],
        "J": [_arc(c, B + ry, r, ry, 180, 360) + [(R, 1)]],
        "K": [[(L, 0), (L, 1)], [(L, .28), (R + .08, 1.12)], [(L + .16, .5), (R + .1, -.12)]],
        "L": [[(L, 1), (L, B), (w, B)]],
        "M": [[(L, 0), (L, 1)], [(R, 0), (R, 1)], [(L, 1.05), (c, .18), (R, 1.05)]],
        "N": [[(L, 0), (L, 1)], [(R, 0), (R, 1)], [(L - .02, 1.06), (R + .02, -.06)]],
        "O": [O(w)], "0": [O(w)],
        "P": [[(L, 0), (L, 1)], [(L, T), (c, T)] + _arc(c, (T + .42) / 2, R - c, (T - .42) / 2, 90, -90) + [(L, .42)]],
        "Q": [O(w), [(c + .04, .32), (w + .02, -.04)]],
        "R": [[(L, 0), (L, 1)], [(L, T), (c, T)] + _arc(c, (T + .46) / 2, R - c, (T - .46) / 2, 90, -90) + [(L, .46)], [(c - .02, .46), (R + .05, -.12)]],
        "S": [_arc(c, T - .215, r, .215, 20, 180) + _arc(c, .5 + .0, r, .2, 180, 270)[0:0] + [(c - r * .72, .58), (c + r * .72, .43)] + _arc(c, B + .215, r, .215, 0, -160)],
        "T": [[(0, T), (w, T)], [(c, 0), (c, 1)]],
        "U": [[(L, 1)] + _arc(c, B + ry, r, ry, 180, 360) + [(R, 1)]],
        "V": [[(h * .55 - .05, 1.12), (c, 0 - .02 + .02), (w - h * .55 + .05, 1.12)]],
        "W": [[(h * .5 - .03, 1.12), (w * .27, .06), (c, .98), (w * .73, .06), (w - h * .5 + .03, 1.12)]],
        "X": [[(h * .5, -.03), (w - h * .5, 1.03)], [(h * .5, 1.03), (w - h * .5, -.03)]],
        "Y": [[(h * .5 - .06, 1.12), (c, .44), (w - h * .5 + .06, 1.12)], [(c, 0), (c, .5)]],
        "Z": [[(0, T), (R - .02, T), (L + .02, B), (w, B)]],
        "1": [[(R, 0), (R, 1)], [(R, T + .04), (0, .76)]],
        "2": [_arc(c, T - .25, r, .25, 165, -25) + [(L + .02, B), (w, B)]],
        "3": [_arc(c, T - .205, r, .205, 160, -80) + [(c - .06, .53)], [(c - .06, .53)] + _arc(c, B + .225, r, .225, 80, -160)],
        "4": [[(R - .1, 0), (R - .1, 1.0)], [(R - .06, 1.04), (L - .02, .27), (w + .04, .27)]],
        "5": [[(w - .03, T), (L + .05, T), (L + .02, .5)] + _arc(c - .01, B + .235, r, .235, 130, -155)],
        "6": [_arc(c, T - .25, r, .25, 25, 180) + _arc(c, B + .22, r, .22, 180, 540)],
        "7": [[(0, T), (R - .01, T), (c - .1, -.05)]],
        "8": [_arc(c, T - .2, r - .03, .2, 0, 372, 28), _arc(c, B + .22, r, .22, 0, 372, 28)],
        "9": [_arc(c, T - .22, r, .22, -5, 368, 28), _arc(c, B + .25, r, .25, 0, -155), [(R, B + .25), (R, T - .22)]],
        "-": [[(0, .47), (w, .47)]],
        ".": [[(c, 0), (c, s)]], ":": [[(c, .12), (c, .12 + s)], [(c, .6), (c, .6 + s)]], "'": [[(c, .68), (c, 1)]],
        "/": [[(.02, -.05), (w - .02, 1.05)]],
        "&": [[(w, -.03), (.2, .62)] + _arc(.3, .78, .14, .14, 210, -30) + [(.16, .42)] + _arc(.27, .27, .19, .19, 130, 330) + [(w - .02, .48)]],
        " ": [],
    }
    return g.get(ch, [O(w)]), w


def text_shapes(text, height, stroke=0.165, spacing=0.17, stretch=1.0):
    out, x = [], 0.0
    for i, ch in enumerate(text.upper()):
        lines, w = _glyph(ch, stroke)
        if lines:
            sh = unary_union([LineString(p).buffer(stroke / 2, cap_style="flat", join_style="mitre", mitre_limit=3) for p in lines if len(p) > 1])
            sh = sh.intersection(box(-.06, 0, w + .06, 1))
            out.append(affinity.translate(sh, x, 0))
        x += w + spacing
    g = unary_union(out) if out else Polygon()
    return affinity.scale(g, height * stretch, height, origin=(0, 0)), max(0, x - spacing) * height * stretch


def ess(hh, stroke):
    """the S as one smooth stroke: two bowls joined by a spline, centred on x = 0"""
    from scipy.interpolate import CubicSpline
    from shapely.geometry import LineString
    r = hh * stroke / 2
    a = hh * .213
    t, b = hh * .5 - r, hh * .5
    p = [(a * .98, b + t * .47), (a * .80, b + t * .80), (0, b + t), (-a * .84, b + t * .79), (-a * .98, b + t * .43), (-a * .60, b + t * .13), (0, b - t * .06),
         (a * .68, b - t * .25), (a * 1.04, b - t * .55), (a * .82, b - t * .85), (0, b - t), (-a * .84, b - t * .81), (-a * 1.04, b - t * .46)]
    p = np.array(p)
    k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .5)]
    q = CubicSpline(k, p)(np.linspace(0, k[-1], 160))
    return LineString(q).buffer(r, cap_style=2, join_style=1, quad_segs=24)


def centered(text, height, cx, y, **k):
    g, w = text_shapes(text, height, **k)
    return affinity.translate(g, cx - w / 2, y)

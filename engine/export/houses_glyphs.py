"""Outlines of the letters of the shop signs, for engine/export/houses.ts: the twelve fonts the game's sign boards were drawn with (raw/facades/fonts, OFL), the printable ASCII
characters, every curve flattened to a polyline. Units: the em is 1, y up, the baseline at 0.

  python engine/export/houses_glyphs.py        writes ~/scratch-ref/sf-drive/engine/cache/houses_tex/glyphs.json
  python -I engine/export/houses_glyphs.py --fonts DIR --out FILE
                                               the same for other fonts (the signs' own: glyphs_signs.json, from OFL and Apache fonts of Google Fonts); a variable
                                               font is drawn at the weight WEIGHTS gives it and named for that weight
"""
import glob
import json
import os
import sys

from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

FONTS = os.path.expanduser("~/scratch-ref/sf-drive/raw/facades/fonts/")
OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/glyphs.json")
STEP = 0.012   # the longest a flattened piece of a curve may be, in em
if "--fonts" in sys.argv:
    FONTS = os.path.join(sys.argv[sys.argv.index("--fonts") + 1], "")
if "--out" in sys.argv:
    OUT = sys.argv[sys.argv.index("--out") + 1]
# variable fonts: the weight a sign is set in, and the name it goes by then
WEIGHTS = {"Cinzel": (700, "Cinzel-Bold.ttf"), "PlayfairDisplay": (700, "PlayfairDisplay-Bold.ttf"), "Oswald": (600, "Oswald-SemiBold.ttf"), "Montserrat": (700, "Montserrat-Bold.ttf")}


class Flat(BasePen):
    """Collects contours as flat lists x0, y0, x1, y1, ... in em."""

    def __init__(self, gs, em):
        super().__init__(gs)
        self.em, self.contours, self.cur = em, [], []

    def _moveTo(self, p):
        self.cur = [p[0] / self.em, p[1] / self.em]

    def _lineTo(self, p):
        self.cur += [p[0] / self.em, p[1] / self.em]

    def _curveToOne(self, p1, p2, p3):
        x0, y0 = self.cur[-2] * self.em, self.cur[-1] * self.em
        n = max(2, int(((abs(p3[0] - x0) + abs(p3[1] - y0) + abs(p1[0] - x0) + abs(p2[1] - y0)) / self.em) / STEP))
        for i in range(1, n + 1):
            t = i / n
            a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
            self.cur += [(a * x0 + b * p1[0] + c * p2[0] + d * p3[0]) / self.em, (a * y0 + b * p1[1] + c * p2[1] + d * p3[1]) / self.em]

    def _qCurveToOne(self, p1, p2):
        x0, y0 = self.cur[-2] * self.em, self.cur[-1] * self.em
        n = max(2, int(((abs(p2[0] - x0) + abs(p2[1] - y0)) / self.em) / STEP))
        for i in range(1, n + 1):
            t = i / n
            a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
            self.cur += [(a * x0 + b * p1[0] + c * p2[0]) / self.em, (a * y0 + b * p1[1] + c * p2[1]) / self.em]

    def _closePath(self):
        if len(self.cur) >= 6:
            if abs(self.cur[0] - self.cur[-2]) < 1e-6 and abs(self.cur[1] - self.cur[-1]) < 1e-6:
                self.cur = self.cur[:-2]
            self.contours.append([round(v, 4) for v in self.cur])
        self.cur = []

    _endPath = _closePath


out = {}
for f in sorted(glob.glob(FONTS + "*.ttf")):
    font = TTFont(f)
    base, label = os.path.basename(f).split("[")[0].split("-")[0], os.path.basename(f)
    if "fvar" in font and base in WEIGHTS:
        # pinned at the weight, and the outlines that overlap in a variable font merged (else the tubes of neon cross inside the letters)
        from fontTools.varLib.instancer import instantiateVariableFont
        from fontTools.ttLib.removeOverlaps import removeOverlaps
        font = instantiateVariableFont(font, {"wght": WEIGHTS[base][0]})
        removeOverlaps(font)
        label = WEIGHTS[base][1]
    loc = None
    em, gs, cmap, hmtx = font["head"].unitsPerEm, font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    os2 = font["OS/2"]
    glyphs = {}
    for code in range(32, 127):
        name = cmap.get(code)
        if not name:
            continue
        pen = Flat(gs, em)
        gs[name].draw(pen)
        glyphs[chr(code)] = {"adv": round((gs[name].width if loc else hmtx[name][0]) / em, 4), "c": pen.contours}
    out[label] = {"asc": round(os2.sTypoAscender / em, 4), "desc": round(os2.sTypoDescender / em, 4), "cap": round(getattr(os2, "sCapHeight", 0) / em or 0.7, 4), "g": glyphs}
    print(label, len(glyphs), "glyphs, points", sum(len(c) // 2 for g in glyphs.values() for c in g["c"]))
json.dump(out, open(OUT, "w"))
print("->", OUT, os.path.getsize(OUT) // 1024, "kB")

"""Outlines of the Chinese characters on Chinatown's signs, for engine/export/houses.ts: the characters of CJK (below) from three OFL fonts of traditional
Chinese as Hong Kong and Chinatown write it, at the weights signs are painted in, every curve flattened to a polyline. Units: the em is 1, y up, the
baseline at 0, as houses_glyphs.py has them.

  uv run --no-project --with fonttools python -I engine/export/houses_glyphs_cjk.py <fonts dir>
      reads <fonts dir>/notoserifhk/NotoSerifHK[wght].ttf, notosanshk/NotoSansHK[wght].ttf, lxgwwenkaitc/LXGWWenKaiTC-Bold.ttf (google/fonts, ofl/)
      writes ~/scratch-ref/sf-drive/engine/cache/houses_tex/glyphs_cjk.json
"""
import json
import os
import sys

from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex/glyphs_cjk.json")
STEP = 0.02   # the longest a flattened piece of a curve may be, in em (characters are drawn larger than a letter of a name)

# the words of the invented names (houses.ts CHINA_NAMES): lucky beginnings, trades, and what follows a name
CJK = """
金龍鳳凰福星永利大華新亞東方天和萬興和記同昌廣合南美嶺隆遠長城太平山泰安德好運祿茂源寶珍彩雲海樓閣香港中國人民百年老字號
茶酒家餐廳麵燒臘味藥材參茸珠禮品貨餅洗衣銀行書局雜果菜魚肉食古玩傢俬旅店會館公所堂理髮醫律師電器花莊點心粥甜冰室影鐘錶眼鏡鞋時裝
有限司分總部二三四五六七八九十街道口西北上下記號舖市場園林光明正義勝發財旺盛順豐榮昇祥瑞喜樂壽康寧吉慶華僑商聯合協信用社報館
"""
CHARS = sorted(set(c for c in CJK if not c.isspace()))
FONTS = [("notoserifhk/NotoSerifHK[wght].ttf", 900, "NotoSerifHK-Black"), ("notosanshk/NotoSansHK[wght].ttf", 700, "NotoSansHK-Bold"),
         ("lxgwwenkaitc/LXGWWenKaiTC-Bold.ttf", None, "LXGWWenKaiTC-Bold")]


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
for path, wght, key in FONTS:
    font = TTFont(os.path.join(sys.argv[1], path))
    if wght is not None and "fvar" in font:
        font = instancer.instantiateVariableFont(font, {"wght": wght})
    em, gs, cmap, hmtx = font["head"].unitsPerEm, font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    os2 = font["OS/2"]
    glyphs, missing = {}, []
    for ch in CHARS:
        name = cmap.get(ord(ch))
        if not name:
            missing.append(ch)
            continue
        pen = Flat(gs, em)
        gs[name].draw(pen)
        glyphs[ch] = {"adv": round(hmtx[name][0] / em, 4), "c": pen.contours}
    out[key] = {"asc": round(os2.sTypoAscender / em, 4), "desc": round(os2.sTypoDescender / em, 4), "cap": 0.88, "g": glyphs}
    print(key, len(glyphs), "characters, points", sum(len(c) // 2 for g in glyphs.values() for c in g["c"]), "missing", "".join(missing) or "none")
json.dump(out, open(OUT, "w"))
print("->", OUT, os.path.getsize(OUT) // 1024, "kB")

"""Look at the STREETS outputs on top of the aerial image: district crops for checking by eye.

  python streets_view.py castro vanness ...      # writes WORK/streets/view/<name>.png
"""
from __future__ import annotations

import functools

import numpy as np
from PIL import Image

from common import CORE, WORK

DISTRICTS = {  # name: (x, z) centre
    "castro": (-1795, -1945), "corona": (-1990, -1560), "duboce": (-1330, -1010), "alamo": (-1590, -245),
    "hayes": (-560, -120), "vanness": (-150, -315), "cityhall": (-296, 111), "soma": (740, -60), "soma2": (1180, 480),
    "union": (950, 1035), "market5": (640, 560), "fidi": (1430, 1500), "chinatown": (880, 1700),
    "embarcadero": (1950, 1850), "nobhill": (350, 1500), "mission": (-600, -1500), "castro17": (-1700, -1700),
    "haight": (-2200, -900), "pacheights": (-1300, 1500), "northbeach": (850, 2300), "dolores": (-1050, -1700),
    "octavia": (-700, -560), "folsom3": (1500, 700), "transbay": (1850, 1200),
}


@functools.cache
def _core():
    return np.load(WORK / "aerial_core.npy", mmap_mode="r")


def aerial(x0, z0, size, px):
    """The square with its south-west corner at (x0, z0), cut out of GROUND's NAIP mosaic (0.3 m, row 0 = south)."""
    a = _core()
    r = (CORE[2] - CORE[0]) / a.shape[1]
    i, j, n = int(round((x0 - CORE[0]) / r)), int(round((z0 - CORE[1]) / r)), int(round(size / r))
    out = np.zeros((n, n, 3), np.uint8)
    i0, j0, i1, j1 = max(i, 0), max(j, 0), min(i + n, a.shape[1]), min(j + n, a.shape[0])
    out[j0 - j:j1 - j, i0 - i:i1 - i] = a[j0:j1, i0:i1]
    return Image.fromarray(out[::-1]).resize((px, px), Image.BICUBIC)


class View:
    """Aerial crop with drawing helpers in world coordinates."""

    def __init__(self, x, z, size=160, px=1600, dim=1.0):
        from PIL import ImageDraw
        self.x0, self.z0, self.size, self.px, self.k = x - size / 2, z - size / 2, size, px, px / size
        im = aerial(self.x0, self.z0, size, px)
        if dim != 1:
            im = im.point(lambda v: int(v * dim))
        self.im = im
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def q(self, p):
        return [((x - self.x0) * self.k, self.px - (z - self.z0) * self.k) for x, z in p]

    def line(self, p, c, w=2):
        self.d.line(self.q(p), fill=c, width=w)

    def poly(self, p, c, o=None):
        if len(p) > 2:
            self.d.polygon(self.q(p), fill=c, outline=o)

    def dot(self, x, z, c, r=4):
        (u, v), = self.q([(x, z)])
        self.d.ellipse([u - r, v - r, u + r, v + r], fill=c)

    def arrow(self, x, z, h, c, n=3.0, w=2):
        import math
        e = (x + math.sin(h) * n, z + math.cos(h) * n)
        self.line([(x, z), e], c, w)
        self.dot(*e, c, 2 + w // 2)

    def text(self, x, z, s, c=(255, 255, 255)):
        (u, v), = self.q([(x, z)])
        self.d.text((u, v), s, fill=c)

    def has(self, x, z, m=5):
        return self.x0 - m < x < self.x0 + self.size + m and self.z0 - m < z < self.z0 + self.size + m


KIND = {"drive": (90, 160, 255, 90), "bus": (255, 40, 40, 110), "bike": (40, 255, 90, 120), "parking": (255, 200, 60, 90), "both": (200, 90, 255, 90)}


def draw_graph(v: View, lanes=True):
    import numpy as np
    import shapely
    from streets_data import road_polys
    from streets_graph import build, cross_width
    g = build()
    for p in road_polys():
        for r in [p.exterior, *p.interiors]:
            a = np.asarray(r.coords)
            if ((a[:, 0] > v.x0 - 50) & (a[:, 0] < v.x0 + v.size + 50) & (a[:, 1] > v.z0 - 50) & (a[:, 1] < v.z0 + v.size + 50)).any():
                v.line(a, (255, 0, 255, 255), 2)
    for e in g.edges:
        if not (v.has(*e.p[0], 200) or v.has(*e.p[-1], 200)):
            continue
        a, b = e.trim[0], e.line.len - e.trim[1]
        if lanes and b > a + 1 and e.level == 0:
            s = np.linspace(a, b, max(2, int((b - a) / 4)))
            for ln in e.lanes:
                l, r = e.at(s, ln.offset - ln.width / 2 + .08), e.at(s, ln.offset + ln.width / 2 - .08)
                v.poly(np.vstack([l, r[::-1]]), KIND[ln.kind])
        v.line(e.p, (255, 255, 255, 160), 1)
    for c in g.crosswalks:
        v.line(c["p"], {"zebra": (0, 255, 255, 255), "ladder": (0, 255, 255, 255), "no": (120, 120, 120, 255)}.get(c["mark"], (255, 255, 0, 255)), 2)
    for a in g.approaches:
        if not a.inbound:
            continue
        l, r = a.half
        v.line([a.pos(0, -l if a.edge.oneway else 0), a.pos(0, r)], (255, 255, 255, 255), 3)
        v.arrow(*a.pos(4), a.heading, (255, 255, 255, 255), 3.5)
    return g


if __name__ == "__main__":
    import sys
    size = 160
    for n in sys.argv[1:] or DISTRICTS:
        if n.isdigit():
            size = int(n)
            continue
        c = DISTRICTS[n] if n in DISTRICTS else tuple(float(t) for t in n.split(":"))
        v = View(*c, size)
        draw_graph(v)
        f = WORK / "streets/view" / f"graph_{n.replace(':', '_')}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        v.im.save(f)
        print(f)

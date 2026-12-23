"""The Transit Center's skin: white perforated aluminium panels laid as a Penrose tiling of rhombs, each rhomb with its own share of holes.

  ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/transit_sheets.py
  -> public/assets/landmarks/tex/transit_skin_{c,m,n}.webp

One picture is one bay of the skin from crease to crease (26 m wide, 13 m high; u across the bay, v up): the rhombs are cut at the creases,
where the ribs are. Colour neutral with a mean of 0.75 (the vertex colour tints it white). The holes are too small to draw one by one at
13 mm a pixel: a fine dither of dark dots whose density is the rhomb's share (thick rhombs more open than thin ones, every rhomb a little
different), the joints between panels sunk 4 mm.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from textures import OUT, blur, enc, noise, normal, save  # noqa: F401

W, H = 26.0, 13.0                   # metres in the picture
NX, NY = 2048, 1024
EDGE = 1.35                         # rhomb edge, metres
R = np.random.default_rng(1306)


def penrose(w, h, edge):
    """rhombs of a P3 tiling (de Bruijn's pentagrid) covering [0, w] x [0, h]: list of (4 corners, thick)"""
    e = [np.array([math.cos(2 * math.pi * j / 5), math.sin(2 * math.pi * j / 5)]) for j in range(5)]
    g = np.array([0.1213, 0.3517, -0.2731, 0.0619, -0.2618])      # sum 0, nothing on three lines at once
    g -= g.mean()
    n = int(max(w, h) / edge / 2.2) + 4
    out = []
    mid = np.array([w, h]) / 2
    for j in range(5):
        for k in range(j + 1, 5):
            A = np.array([e[j], e[k]])
            for nj in range(-n, n + 1):
                for nk in range(-n, n + 1):
                    p = np.linalg.solve(A, [nj - g[j], nk - g[k]])
                    K = np.array([math.ceil(p @ e[i] + g[i]) for i in range(5)], float)
                    vs = []
                    for dj, dk in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        K[j], K[k] = nj + dj, nk + dk
                        vs.append(sum(K[i] * e[i] for i in range(5)) * edge + mid)
                    vs = np.array(vs)
                    c = vs.mean(0)
                    if -edge < c[0] < w + edge and -edge < c[1] < h + edge:
                        out.append((vs, (k - j) in (1, 4)))
    return out


def main():
    rh = penrose(W, H, EDGE)
    px = lambda v: [(float(x / W * NX), float((H - y) / H * NY)) for x, y in v]       # row 0 at the top of the bay
    ids = Image.new("I", (NX, NY), 0)
    d = ImageDraw.Draw(ids)
    for i, (v, _) in enumerate(rh):
        d.polygon(px(v), fill=i + 1)
    joints = Image.new("L", (NX, NY), 0)
    dj = ImageDraw.Draw(joints)
    for v, _ in rh:
        q = px(v)
        dj.line(q + q[:1], fill=255, width=2)
    I = np.asarray(ids, np.int64)
    J = np.asarray(joints, np.float32) / 255
    # each rhomb's share of holes: thick ones open, thin ones nearly closed, in slow waves over the bay so the pattern reads from afar
    share = np.zeros(len(rh) + 1)
    for i, (v, thick) in enumerate(rh):
        c = v.mean(0)
        wave = .5 + .5 * math.sin(c[0] / W * 2 * math.pi * 1.5 + c[1] / H * 2.1)
        share[i + 1] = np.clip((.34 if thick else .10) + .10 * wave + R.normal(0, .035), .04, .5)
    f = share[I]
    # dither of holes on a triangular lattice of 3 px (39 mm): a hole where the lattice's own random number is under the share
    yy, xx = np.mgrid[0:NY, 0:NX]
    row = yy // 3
    cell = (row * 4099 + ((xx + (row % 2) * 1) // 3) * 7919) % 1000003
    rnd = (np.sin(cell * 12.9898) * 43758.5453) % 1.0
    centre = ((yy % 3) == 1) & (((xx + (row % 2)) % 3) == 1)
    hole = centre & (rnd < f * 1.9)
    hole = blur(hole.astype(np.float32), .55) * 2.2
    hole = np.clip(hole, 0, 1)
    alb = 1.0 - .82 * hole - .10 * J                               # holes look into the dark, joints shade a little
    alb *= 1 + .03 * (R.random(len(rh) + 1)[I] - .5)               # panels not quite alike
    alb = alb / alb.mean() * .75
    c = np.repeat(alb[..., None], 3, -1)
    h = -.004 * blur(J, .7) - .0015 * hole                         # metres, scaled to pixels below
    n = normal(h, NX / W)
    rough = .42 + .4 * hole + .1 * J
    save("transit_skin", c, 1.0 - .25 * hole, rough, 0.0, n)
    print(f"{len(rh)} rhombs, mean share of holes {f.mean():.2f}")


if __name__ == "__main__":
    main()

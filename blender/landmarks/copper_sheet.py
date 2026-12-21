"""Two sheets for the Sentinel Building, own work.   venv/bin/python blender/landmarks/copper_sheet.py [--look]
  -> tex/patina_{c,m,n}.webp      sheet copper gone green, 2.4 m wide: pale where the rain runs, brown-black where it never does, soldered seams
     tex/whitebrick_{c,m,n}.webp  brick under many coats of cream paint, 1.28 m wide, 16 courses"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).parent))
import textures as TX
from textures import blur, noise, normal, OUT

smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * t[..., None]


def patina(n=1024):
    run = noise(n, 1.7, 2, .06, 1.0)                              # streaks down the wall
    fine = noise(n, 1.4, 12, .08, 1.0)
    cloud, spot, grain = noise(n, 2.4, 1), noise(n, 1.6, 10), noise(n, .9, 40)
    pale, mid, dark, brown = (np.array(v, float) for v in ((.62, .80, .70), (.36, .60, .48), (.13, .30, .23), (.20, .17, .11)))
    k = .55 * run + .25 * cloud + .20 * fine
    c = mix(np.broadcast_to(dark, (n, n, 3)), mid, smooth(k, .27, .50))
    c = mix(c, pale, smooth(k, .50, .74) * (.75 + .25 * spot))
    c = mix(c, brown, .60 * smooth(.6 * fine + .4 * spot, .74, .98) + .35 * smooth(1 - k, .66, .92))
    c = c * (1 + .10 * (grain - .5))[..., None]
    y = np.arange(n)[:, None] / n
    seam = np.zeros((n, n))
    for s, a, b in ((.02, 0, 1), (.52, 0, 1)):                     # lying seams, 1.2 m apart
        seam = np.maximum(seam, np.exp(-((y - s) * n / 2.2) ** 2))
    x = np.arange(n)[None] / n
    for s in (.13, .63):
        seam = np.maximum(seam, np.exp(-((x - s) * n / 1.8) ** 2) * ((y > .02) & (y < .52)))
    for s in (.38, .88):
        seam = np.maximum(seam, np.exp(-((x - s) * n / 1.8) ** 2) * ((y < .02) | (y > .52)))
    c = c * (1 - .28 * seam)[..., None]
    H = (cloud - .5) * .0030 + (spot - .5) * .0007 + (fine - .5) * .0004 - seam * .0006
    c = np.clip(c, 0, 1) ** 2.2 * 1.12
    TX.save("patina", c, 1 - .25 * seam, np.clip(.62 - .16 * smooth(k, .5, .9) + .10 * grain, .3, .95), 0, normal(H, n / 2.4 / 2), q=78, nq=80)


def bricks(n=1024):
    m = 1.28
    X, Y = np.meshgrid((np.arange(n) + .5) / n * m, (np.arange(n) + .5) / n * m)
    row = np.floor(Y / .08).astype(int)
    L = m / 6
    u = X / L + .5 * (row % 2)
    col = np.floor(u).astype(int) % 6
    fx, fy = (u - np.floor(u)) * L, Y - row * .08
    e = np.minimum(np.minimum(fx, L - fx), np.minimum(fy, .08 - fy))
    wob = (noise(n, 1.8, 12) - .5) * .003
    face = smooth(e + wob, .0035, .0085)
    r = np.random.default_rng(5)
    tilt, tone = r.normal(0, .0006, (16, 6)), r.normal(0, 1, (16, 6))
    cloud, grain, drip = noise(n, 2.4, 1), noise(n, 1.2, 30), noise(n, 1.6, 4, .10, 1.0)
    H = face * (.0032 + tilt[row % 16, col]) + (noise(n, 1.7, 14) - .5) * .0010
    v = (.80 + .012 * tone[row % 16, col] + .05 * (cloud - .5) + .03 * (grain - .5)) * (1 - .13 * (1 - face)) * (1 - .10 * smooth(drip, .7, 1))
    c = np.stack([v, v * .975, v * .915], -1)
    chip = smooth(noise(n, 1.5, 9) + .25 * (cloud - .5), 1.0, 1.06) * face
    c = mix(c, np.array([.45, .27, .20]), .75 * chip)
    TX.save("whitebrick", c, .72 + .28 * face, .58 + .08 * grain + .2 * chip, 0, normal(H - .0008 * chip, n / m / 2), q=74, nq=78)


if __name__ == "__main__":
    patina()
    bricks()
    if "--look" in sys.argv:
        t = Image.new("RGB", (1800, 900))
        for i, s in enumerate(("patina", "whitebrick")):
            q = np.asarray(Image.open(OUT / f"{s}_n.webp").convert("RGB"), float) / 127.5 - 1
            c = np.asarray(Image.open(OUT / f"{s}_c.webp").convert("RGB"), float) / 255
            l = np.array([-.45, .66, .6])
            t.paste(Image.fromarray((np.clip(c * (np.clip((q * l).sum(-1), 0, 1)[..., None] * .95 + .15), 0, 1) * 255).astype(np.uint8)).resize((900, 900), Image.LANCZOS), (900 * i, 0))
        t.save(Path.home() / "scratch-ref/sf-drive/work/landmarks/sheets/copper.png")
    print({f.name: f.stat().st_size // 1024 for s in ("patina", "whitebrick") for f in sorted(OUT.glob(f"{s}_*.webp"))})

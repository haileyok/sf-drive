"""Sheets for the two churches of Mission Dolores, own work.   venv/bin/python blender/landmarks/mission_sheets.py [--look | plaster]
  -> tex/clay_{c,m,n}.webp   u 0 to .5: eight rows of old clay tiles, 2.08 m wide, 4.16 m up the slope (ten tiles), in their own colours; u .5 to 1: four weathered boards of 0.25 m, grain along v, 2.6 m, grey, mean 0.75"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import textures as TX
from textures import OUT, blur, noise, normal

smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * t[..., None]


def clay(n=1024):
    m = n // 2
    r = np.random.default_rng(3)
    X, Y = np.meshgrid((np.arange(m) + .5) / m * 8, (n - np.arange(n) - .5) / n * 10)     # v = 0 at the foot
    col = X.astype(int)
    off = r.uniform(-.12, .12, 8)
    Yo = (Y + off[col]) % 10
    row = Yo.astype(int)
    fy = Yo - row                                                                          # 0: the open end of a tile, below
    fx = X - col - .5
    tone, hue = r.normal(0, 1, (10, 8))[row, col], r.random((10, 8))[row, col]
    cloud, spot, grain = noise(n, 2.2, 2)[:, :m], noise(n, 1.5, 12)[:, :m], noise(n, .9, 60)[:, :m]
    c = mix(np.broadcast_to(np.array([.56, .345, .255]), (n, m, 3)), np.array([.64, .455, .35]), smooth(hue, .55, .95))
    c = mix(c, np.array([.41, .255, .205]), smooth(1 - hue, .72, .98))
    c = c * (1 + .075 * tone + .14 * (cloud - .5) + .10 * (grain - .5))[..., None]
    pan = smooth(np.abs(fx), .30, .42)
    c = mix(c, np.array([.27, .22, .185]), .55 * pan * (.5 + .7 * cloud))                  # leaves and soot in the channels
    c = mix(c, np.array([.50, .50, .42]), .55 * smooth(spot + .3 * cloud, .92, 1.08))      # lichen
    lip = np.exp(-(fy / .035) ** 2)
    under = np.exp(-((1 - fy) / .05) ** 2)
    c = c * (1 - .55 * under)[..., None] * (1 + .10 * lip)[..., None]
    H = .010 * (1 - fy) + .0016 * (spot - .5) + .0010 * (cloud - .5)
    # boards
    Xb = X / 2
    b = Xb.astype(int)
    fb = Xb - b
    g1, g2 = noise(n, 1.8, 2, 1, 14)[:, :m], noise(n, 1.1, 8, 1, 22)[:, :m]
    e = np.minimum(fb, 1 - fb)
    gap = smooth(e, .006, .022)
    crack = smooth(noise(n, 1.7, 3, 1, 30)[:, :m], .80, .93)
    v = (.74 + .16 * (g1 - .5) + .16 * (g2 - .5) + .05 * r.normal(0, 1, 4)[b]) * (1 - .55 * crack) * (.25 + .75 * gap)
    w = np.stack([v, v * .985, v * .955], -1)
    Hb = .0030 * gap + .0014 * (g2 - .5) - .0016 * crack
    C = np.concatenate([np.clip(c, 0, 1), np.clip(w, 0, 1)], 1) ** 2.2
    ao = np.concatenate([1 - .45 * under - .25 * pan, .5 + .5 * gap], 1)
    ro = np.concatenate([.82 + .10 * (grain - .5), .72 + .16 * (g1 - .5)], 1)
    N = np.concatenate([normal(H, n / 4.16 / 2), normal(Hb, n / 2.6 / 2)], 1)
    TX.save("clay", C, np.clip(ao, 0, 1), np.clip(ro, 0, 1), 0, N, q=80, nq=82)


def plaster(n=1024):
    """3 m square: lime plaster over adobe, by hand: waves of the wall under it, trowel marks, sand, crazing and a few long cracks, patches of newer
    plaster with a raised edge, small spalls down to the clay. Tinted by the vertex colour; mean albedo about 0.75"""
    r = np.random.default_rng(11)
    px = n / 3.0                                                                           # pixels per metre
    sand = blur(r.standard_normal((n, n)), .7)
    sand /= sand.std()
    wave, trowel, slow = noise(n, 4.4, 1), noise(n, 4.0, 3, 1.0, 1.8), noise(n, 2.2, 2)     # steep spectra: the slopes must come from the large forms
    patch = smooth(noise(n, 3.8, 2) + .015 * noise(n, 2.4, 30), .74, .755)                                            # newer plaster, about a tenth of the wall
    rim = np.clip(blur(patch, 2.0) - blur(patch, 6.0), 0, None) * 3
    def iso(beta, lo, w):                                                                  # a line of about w px along the half level of smooth noise, wiggled
        a = noise(n, beta, lo) + .02 * (noise(n, 1.8, 40) - .5)
        g = np.hypot(*np.gradient(a)) + 1e-6
        return np.clip(1 - np.abs(a - .5) / g / w, 0, 1)
    craze = iso(3.0, 3, .8) * smooth(noise(n, 2.0, 2), .66, .76)
    long = iso(3.4, 2, 1.1) * smooth(noise(n, 2.4, 1, 1, 3), .70, .78)
    crack = np.maximum(craze * .6, long) * (1 - patch)
    spall = smooth(blur(noise(n, 2.4, 5), 1.6), .990, .997) * (1 - patch)
    H = (.010 * (wave - .5) + .0016 * (trowel - .5) + .00008 * sand * (1 - .7 * patch) + .0010 * patch + .0005 * rim
         - .0024 * blur(crack, .6) - .0035 * blur(spall, 1.5))
    t = .755 * (1 + .05 * (slow - .5) + .008 * sand + .07 * patch - .03 * (trowel - .5))
    c = np.stack([t, t * .992, t * .975], -1)
    c = mix(c, np.array([.50, .40, .31]), .85 * spall)                                    # the clay under it
    c = c * (1 - .65 * blur(crack, .7))[..., None]
    ao = 1 - .35 * blur(crack, .8) - .25 * spall
    ro = .88 + .04 * (sand / 3) - .08 * patch
    TX.save("plaster", np.clip(c, 0, 1), np.clip(ao, 0, 1), np.clip(ro, 0, 1), 0, normal(H, px * 1.3), q=80, nq=82)


if __name__ == "__main__":
    if "plaster" in sys.argv:
        plaster()
        sys.exit()
    clay()
    if "--look" in sys.argv:
        q = np.asarray(Image.open(OUT / "clay_n.webp").convert("RGB"), float) / 127.5 - 1
        c = np.asarray(Image.open(OUT / "clay_c.webp").convert("RGB"), float) / 255
        l = np.array([-.45, .66, .6])
        Image.fromarray((np.clip(c * (np.clip((q * l).sum(-1), 0, 1)[..., None] * .95 + .15) * 1.3, 0, 1) * 255).astype(np.uint8)).save(Path.home() / "scratch-ref/sf-drive/work/landmarks/sheets/clay.png")
    print({f.name: f.stat().st_size // 1024 for f in sorted(OUT.glob("clay_*.webp"))})

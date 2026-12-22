"""Two sheets for the Sentinel Building, own work.   venv/bin/python blender/landmarks/copper_sheet.py [--look]
  -> tex/patina_{c,m,n}.webp      sheet copper gone green, 2.4 m wide in 2048 px: crust, chalky washes and runs from the seams, oxide where no rain comes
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


def patina(n=2048):
    """2.4 m of copper sheet gone green, 1.2 mm a pixel (row 0 at the top): blotches of verdigris crust over the dark oxide, chalky where rain washes
    down from the seams, brown-black where it never reaches, runs that start at the seams and edges, granular crust in relief, soldered seams"""
    r = np.random.default_rng(1907)
    y, x = np.mgrid[0:n, 0:n] / n
    blot = noise(n, 2.3, 2)                                         # clouds of crust, 5..40 cm
    blot2 = noise(n, 1.9, 8)
    wash = noise(n, 2.0, 2, .12, 1.0)                               # broad washes down the wall
    grain = noise(n, .6, 300)                                       # the crust's grains, 1..3 mm
    pits = noise(n, 1.0, 120)
    # seams: lying ones 1.2 m apart, standing ones 0.5 m apart from course to course
    seam_h = np.zeros((n, n))
    for s_ in (.02, .52):
        seam_h = np.maximum(seam_h, np.exp(-((y - s_) * n / 2.4) ** 2))
    seam_v = np.zeros((n, n))
    for s_ in (.13, .63):
        seam_v = np.maximum(seam_v, np.exp(-((x - s_) * n / 2.0) ** 2) * ((y > .02) & (y < .52)))
    for s_ in (.38, .88):
        seam_v = np.maximum(seam_v, np.exp(-((x - s_) * n / 2.0) ** 2) * ((y < .02) | (y > .52)))
    seam = np.maximum(seam_h, seam_v)
    below = np.zeros((n, n))                                        # how far under a lying seam (rain comes off it)
    for s_ in (.02, .52, 1.02):
        d = (y - s_) % 1.0
        below = np.maximum(below, np.exp(-d / .18) * (d < .5))
    # runs: thin streaks that start under a seam or anywhere, pale (washed) or dark (stained), fading as they go down
    runs = np.zeros((n, n))
    for k in range(1400):
        x0 = r.integers(n)
        y0 = int((r.choice((.02, .52)) + r.uniform(0, .02)) * n) if r.random() < .45 else r.integers(n)
        L = int(r.uniform(.03, .35) * n)
        w = r.uniform(.6, 3.0)
        a = r.choice((-1.0, 1.0), p=(.3, .7)) * r.uniform(.5, 1.4)
        ys = (y0 + np.arange(L)) % n
        xs = (x0 + np.cumsum(r.normal(0, .25, L))).astype(int)
        f = (1 - np.arange(L) / L) ** 1.5
        for dx in range(-3, 4):
            g = np.exp(-(dx / w) ** 2)
            np.add.at(runs, (ys, (xs + dx) % n), a * f * g)
    runs = blur(runs, .7)
    # how green: crust where the rain reaches, washed paler under seams and in runs; the oxide shows where it is sheltered
    k = .45 * blot + .25 * blot2 + .30 * wash + .25 * below + .30 * np.clip(runs, -1, 1)
    crust = smooth(k + .10 * (grain - .5), .26, .56)
    chalk = smooth(k + .25 * (pits - .5), .58, .86)
    oxide = .7 * smooth(.42 - k + .12 * (blot2 - .5), .10, .30)
    dark, green, pale, white, brown = (np.array(v, float) for v in ((.30, .40, .35), (.42, .62, .54), (.58, .76, .68), (.72, .82, .76), (.26, .21, .16)))
    turq = np.array((.30, .60, .56))
    c = mix(np.broadcast_to(dark, (n, n, 3)), green, crust)
    c = mix(c, pale, chalk * (.7 + .3 * grain))
    c = mix(c, white, .55 * smooth(chalk * grain, .55, .9))
    c = mix(c, brown, oxide)
    c = mix(c, turq, .5 * smooth(pits * crust, .78, .95))
    c = c * (1 + .14 * (grain - .5))[..., None]
    c = c * (1 - .30 * seam)[..., None]
    c = np.clip(c, 0, 1) ** 2.2
    H = (crust * .00025 + (grain - .5) * crust * .00030 + (pits - .5) * .00006 + (blot - .5) * .0012 + seam_v * .0015 + seam_h * .0012)
    rough = np.clip(.58 + .30 * crust + .08 * (grain - .5) - .12 * oxide, .35, .95)
    TX.save("patina", c, 1 - .2 * seam, rough, 0, normal(H, n / 2.4), q=82, nq=84)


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

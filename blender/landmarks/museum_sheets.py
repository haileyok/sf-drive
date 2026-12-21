"""Carved ornament of the Asian Art Museum (the old Main Library): cresting with palmettes, candelabra panels, meander, lotus band, coffers. Drawn by the program as in reliefs.py.

  venv/bin/python blender/landmarks/museum_sheets.py [--look]   -> tex/mrelief_{c,m,n}.webp and $SF_SCRATCH/work/landmarks/reliefs_museum.npz"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import reliefs as RL
from reliefs import Pad, lay, mesh, math, np, nd, Image, TEX, WORK

RL.R = R = np.random.default_rng(29)
S = 420


def around(p, w, fn):
    """drawn three times, a period apart, so that the ends meet"""
    for k in (-1, 0, 1):
        fn(k * w)
    return p


def palmette(p, x, y, s, n=7, z=.03):
    for i in range(n):
        a = 90 + (i - (n - 1) / 2) * 150 / n
        L = s * (1 - .28 * abs(i - (n - 1) / 2) / ((n - 1) / 2))
        t = math.radians(a)
        p.ell(x + math.cos(t) * L * .52, y + math.sin(t) * L * .52, L * .48, L * .115, L * .16, a, z)
        p.ell(x + math.cos(t) * L * .92, y + math.sin(t) * L * .92, L * .11, L * .11, L * .20, a, z)
    p.ell(x, y, s * .17, s * .15, s * .24, z=z)


def cells():
    C = {}
    # cresting: scrolls between two rails, a palmette in the middle, buds between; 1.35 m
    w = 1.35
    p = Pad(w, .95, S)
    p.rect(-.1, 0, w + .1, .05, .10, .012)
    p.rect(-.1, .49, w + .1, .53, .09, .012)
    p.rect(-.1, .04, w + .1, .50, .035, .004)

    def one(o):
        for q in (-1, 1):
            p.spiral(o + w / 2 + q * .33, .27, .155, 1.5, 90, q, .030, .016, z=.055)
            p.leaf(o + w / 2 + q * .15, .10, 90 - q * 52, .24, .15, z=.05, curl=q * 40)
            p.leaf(o + w / 2 + q * .52, .42, -90 + q * 40, .22, .13, z=.05)
            p.rosette(o + w / 2 + q * .33, .27, .062, 6, z=.07)
        p.stroke([(o + w / 2, .08), (o + w / 2, .50)], .035, .05, z=.05)
        palmette(p, o + w / 2, .56, .36)
        p.ell(o, .58, .075, .085, .09, z=.02)             # bud
        p.ell(o, .66, .04, .05, .06, z=.03)
        for q in (-1, 1):
            p.spiral(o + q * .13, .56, .05, 1.2, 270, q, .018, .010, z=.03)
            p.spiral(o + w / 2 + q * .22, .57, .06, 1.2, 270, -q, .020, .010, z=.03)
    C["aa_crest"] = (around(p, w, one).soft(.7), 96, "mrelief")
    # candelabrum in a frame, for the attic
    p = Pad(.74, 1.62, S)
    p.rect(0, 0, .74, 1.62, .045, .008)
    p.a[int(.06 * S):int(1.56 * S), int(.06 * S):int(.68 * S)] = .008
    c = .37
    p.ell(c, .14, .20, .05, .06, z=.01)
    p.ell(c, .25, .11, .09, .08, z=.01)
    p.stroke([(c, .30), (c, 1.42)], .028, .016, z=.02)
    for y, r in ((.52, .13), (.92, .10), (1.24, .075)):
        p.ell(c, y, r, r * .42, .08, z=.015)
        p.ell(c, y + r * .4, r * .7, r * .3, .07, z=.02)
    for q in (-1, 1):
        for y, r, d in ((.42, .105, 1), (.74, .115, -1), (1.10, .095, 1), (1.36, .07, -1)):
            p.spiral(c + q * .17, y, r, 1.5, 270 * d, q * d, .026, .012, z=.02)
            p.leaf(c + q * .04, y - .08, 90 - q * 62, .22, .12, z=.015, curl=q * 50)
        p.leaf(c, .30, 90 - q * 40, .26, .13, z=.02, curl=q * 50)
    palmette(p, c, 1.42, .13, 5, z=.02)
    C["aa_panel"] = (p.soft(.7), 90, "mrelief")
    # lotus band under the string course, .27 m from flower to flower
    w = 1.08
    p = Pad(w, .30, S)
    p.rect(-.1, 0, w + .1, .025, .03, .006)
    p.rect(-.1, .275, w + .1, .30, .03, .006)

    def lotus(o):
        for i in range(4):
            x = o + .135 + .27 * i
            for a, L in ((90, .19), (60, .17), (120, .17), (36, .13), (144, .13)):
                t = math.radians(a)
                p.ell(x + math.cos(t) * L * .5, .05 + math.sin(t) * L * .5, L * .5, L * .16, .035, a, .008)
            p.ell(x, .055, .035, .03, .05)
            p.ring(x + .135, .05, .10, .13, .010, z=.008, a0=20, a1=160)
            p.ell(x + .135, .20, .022, .04, .04, z=.005)
    C["aa_lotus"] = (around(p, w, lotus).soft(.6), 60, "mrelief")
    # meander, .45 m a turn
    w = .90
    p = Pad(w, .40, S)
    p.rect(-.1, 0, w + .1, .03, .035, .004)
    p.rect(-.1, .37, w + .1, .40, .035, .004)
    t = .034
    for k in range(-1, 3):
        x = .45 * k
        for a, b, c_, d in ((.02, .06, .02 + t, .34), (.02, .34 - t, .37, .34), (.37 - t, .13, .37, .34), (.13, .13, .37, .13 + t), (.13, .13, .13 + t, .25), (.13, .25 - t, .27, .25), (.02, .06, .47, .06 + t)):
            p.rect(x + a, b, x + c_, d, .030, .004)
    C["aa_meander"] = (p.soft(.5), 60, "mrelief")
    # coffer with a flower
    p = Pad(.44, .44, S)
    p.rect(0, 0, .44, .44, .06, .006)
    p.a[int(.05 * S):int(.39 * S), int(.05 * S):int(.39 * S)] = .03
    p.a[int(.09 * S):int(.35 * S), int(.09 * S):int(.35 * S)] = 0
    p.rosette(.22, .22, .115, 8, z=.0)
    C["aa_coffer"] = (p.soft(.6), 40, "mrelief")
    # roundel beside the arches
    p = Pad(.56, .56, S)
    p.ring(.28, .28, .23, .23, .035, z=.0)
    p.ell(.28, .28, .20, .20, .03)
    p.ring(.28, .28, .13, .13, .012, z=.03)
    p.ell(.28, .28, .06, .06, .07, z=.02)
    C["aa_disc"] = (p.soft(.7), 60, "mrelief")
    # capital on which the arches stand
    p = Pad(.52, .46, S)
    p.rect(0, .38, .52, .46, .10, .010)
    p.rect(.03, .32, .49, .39, .07, .010)
    p.rect(.07, 0, .45, .05, .05, .010)
    p.rect(.09, .04, .43, .33, .03, .010)
    for q in (-1, 1):
        p.spiral(.26 + q * .13, .24, .075, 1.4, 90, q, .020, .010, z=.04)
        p.leaf(.26 + q * .05, .06, 90 - q * 30, .18, .10, z=.035, curl=q * 40)
    p.leaf(.26, .06, 90, .22, .12, z=.045)
    C["aa_impost"] = (p.soft(.6), 70, "mrelief")
    # frieze over the doors: a running scroll
    w = 1.0
    p = Pad(w, .40, S)
    p.rect(-.1, 0, w + .1, .025, .03, .005)
    p.rect(-.1, .375, w + .1, .40, .03, .005)

    def scroll(o):
        for i, d in ((0, 1), (1, -1)):
            x, y = o + .25 + .5 * i, .20
            p.spiral(x, y, .145, 1.6, 180 if d > 0 else 0, -d, .022, .010, z=.012)
            p.rosette(x, y, .050, 6, z=.02)
            p.leaf(x + .13, .20 + d * .05, 40 * d, .22, .11, z=.012, curl=60 * d)
            p.leaf(x - .13, .20 - d * .05, 180 + 40 * d, .20, .10, z=.012, curl=60 * d)
    C["aa_scroll"] = (around(p, w, scroll).soft(.6), 80, "mrelief")
    # egg and dart, .15 m apart
    w = .90
    p = Pad(w, .17, S)

    def egg(o):
        for i in range(6):
            x = o + .075 + .15 * i
            p.ring(x, .085, .055, .078, .010, z=.0)
            p.ell(x, .080, .042, .062, .040)
            p.ell(x + .075, .07, .010, .065, .025)
    p.rect(-.1, .150, w + .1, .17, .035, .004)
    C["aa_egg"] = (around(p, w, egg).soft(.5), 40, "mrelief")
    return C


LOW = dict(aa_crest=26)


def main():
    C, N, data = cells(), 1280, {}
    at = lay(C, "mrelief", N)
    nrm = np.zeros((N, N, 3), np.float32)
    nrm[..., 2] = 1
    ao = np.ones((N, N), np.float32)
    for n, (x, y) in at.items():
        p = C[n][0]
        q = np.pad(p.a, 3, mode="edge") * p.s
        dx, dy = nd.sobel(q, 1) / 8, nd.sobel(q, 0) / 8
        k = np.stack([-dx, -dy, np.ones_like(q)], -1)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        o = np.ones_like(q)
        for s in (2, 5, 12, 26):
            o -= np.clip((nd.gaussian_filter(q, s, mode="nearest") - q) / (s * 1.5), 0, 1) * .42
        y0 = N - y - p.H
        nrm[y0:y0 + p.H, x:x + p.W] = k[3:-3, 3:-3][::-1]
        ao[y0:y0 + p.H, x:x + p.W] = np.clip(o, .15, 1)[3:-3, 3:-3][::-1]
        for k, want in ((n, C[n][1]), (n + "_lo", LOW.get(n))):
            if want:
                v, f = mesh(p, want)
                data[k + "_v"], data[k + "_f"] = v, f
                data[k + "_u"] = np.column_stack([(x + v[:, 0] * p.s) / N, (y + v[:, 1] * p.s) / N]).astype(np.float32)
                data[k + "_s"] = np.array([p.w, p.h, 0], np.float32)
        print(f"{n}: {p.W}x{p.H} px at {x},{y}, {len(data[n + '_f'])} triangles")
    grain = nd.gaussian_filter(R.standard_normal((N, N)), .8, mode="wrap")
    grain /= grain.std()
    blot = nd.gaussian_filter(R.standard_normal((N, N)), 24, mode="wrap")
    blot /= blot.std()
    to = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    enc = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 0, 1) ** (1 / 2.4) - .055)
    c = .75 * (1 + .05 * grain + .05 * blot) * (.35 + .65 * ao ** 1.3)
    c = np.stack([c, c * (.985 + .015 * ao), c * (.95 + .05 * ao)], -1)
    m = np.stack([ao, .80 + .02 * grain, 0 * ao], -1)
    for k, a, ql in (("c", enc(c), 80), ("m", m, 80), ("n", nrm * .5 + .5, 88)):
        f = TEX / f"mrelief_{k}.webp"
        Image.fromarray(to(a)).resize((1024, 1024), Image.LANCZOS).save(f, quality=ql, method=6)
        print(f.name, f.stat().st_size // 1024, "kB")
    np.savez(WORK / "reliefs_museum.npz", **data)
    if "--look" in sys.argv:
        s = np.clip((nrm * np.array([-.5, .62, .6])).sum(-1), 0, 1)[..., None] * .85 + .12
        Image.fromarray(to(enc(c) * s * 1.25)).resize((1100, 1100), Image.LANCZOS).save(WORK / "sheets/mrelief.png")


if __name__ == "__main__":
    main()

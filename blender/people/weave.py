"""The fine structure of cloth, one tiling picture for each kind, 96 mm wide: slope (r, g), light and dark (b), and beside it roughness. The game lays it over the
people within 38 m, whose own pictures are too coarse for threads.   py weave.py [out.png]"""
import sys
import numpy as np

N, WIDE = 512, .096
KINDS = ("denim", "wool", "knit", "jersey", "fleece", "nylon", "twill", "leather", "skin")
#: which of them a cloth of the wardrobe takes
OF = dict(denim="denim", wool="wool", knit="knit", jersey="jersey", lycra="jersey", fleece="fleece", nylon="nylon", hivis="nylon", twill="twill", shirting="twill", flowers="twill", leather="leather")
Y, X = np.mgrid[0:N, 0:N] / N                                                   # x to the side, y upwards, 0..1 over the tile
F = np.fft.fftfreq(N, 1 / N); FX, FY = np.meshgrid(F, F)


def soft(seed, a, b=None, turn=0.):
    """noise that tiles: spots about a (mm) wide and b high, mean 0, spread 1"""
    b = b or a; c, s = np.cos(turn), np.sin(turn); u, v = FX * c + FY * s, FY * c - FX * s; k = WIDE * 1e3; g = np.exp(-.5 * ((u * a / k * 2.2) ** 2 + (v * b / k * 2.2) ** 2)); r = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).normal(size=(N, N))) * g).real; r -= r.mean(); return r / r.std()


def wave(n, m=0, w=0.): return np.sin(2 * np.pi * (n * X + m * Y) + w)


def denim():
    slub = soft(1, .5, 14) * .6 + soft(2, .8, 5) * .4; w = .5 + .5 * wave(84, 62, .9 * soft(3, 2.)); weft = np.clip(soft(4, .45, .45) * .7 + soft(5, 3., .5) * .5, -1, 3); h = .11 * w + .05 * slub + .02 * soft(6, .4); return h, 1 + .13 * slub + .12 * (w - .5) + .14 * np.clip(weft - .4, 0, 2) - .06 * soft(7, 9, 20), .02 * slub


def wool():
    fib = sum(soft(10 + i, .25, 2.6, i * np.pi / 7 + .3) for i in range(7)) / 7 ** .5; lump = soft(20, 2.2); h = .075 * fib + .09 * lump + .03 * soft(21, .4); return h, 1 + .12 * fib + .10 * lump + .06 * soft(22, .6), .02 * lump


def knit():
    c, r = 24, 30; u = X * c + .05 * soft(30, 3); v = Y * r + .10 * soft(31, 4); a = (u % 1) * 2 - 1; leg = np.abs(a); y = (v + .55 * leg) % 1; st = np.sin(np.pi * np.clip(y, 0, 1)) ** .7 * np.sin(np.pi * np.clip(leg * .92 + .04, 0, 1)) ** .6; h = .55 * st + .05 * soft(32, .3, 1.) ; return h, .80 + .34 * st + .05 * soft(33, .3), .03 * (1 - st)


def jersey():
    c = np.abs(wave(48, 0, .35 * soft(40, 3, 9))) ** .8; h = .07 * c + .05 * soft(41, .5, .8) + .04 * soft(42, 2.5); return h, .97 + .05 * c + .035 * soft(43, .8, 3) + .02 * soft(44, 4), 0 * c


def fleece():
    h = .045 * soft(50, .7) + .022 * soft(56, .32) + .035 * soft(51, 2.6) + .012 * wave(40, 0, soft(52, 4)); return h, 1 + .055 * soft(53, .8) + .045 * soft(54, 2.6) + .03 * soft(55, .35), 0 * h


def nylon():
    g = np.maximum(np.abs(wave(12, 0)) < .10, np.abs(wave(0, 12)) < .10) * 1.; cr = np.hypot(soft(60, 11, 24, .5), .3) + np.hypot(soft(61, 22, 12, -.6), .3); h = .22 * 1.8 * np.tanh(cr / 1.8) + .05 * g + .02 * wave(120) * wave(0, 120); return h, 1 + .04 * g + .02 * soft(62, .5) - .03 * np.exp(-(cr / .18) ** 2), -.06 * np.clip(cr - .8, -1, 1)


def twill():
    w = .5 + .5 * wave(96, 96, .5 * soft(70, 2)); sl = soft(71, .4, 9) * .5 + soft(72, 9, .4) * .5; h = .06 * w + .05 * sl + .05 * soft(73, .6); return h, 1 + .08 * (w - .5) + .075 * sl + .035 * soft(74, 5), .02 * sl


def leather():
    from scipy.spatial import cKDTree
    rg = np.random.default_rng(80); p = rg.random((1500, 2)); q = np.vstack([p + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); d = cKDTree(q).query(np.c_[X.ravel() + .004 * soft(81, 3).ravel(), Y.ravel() + .004 * soft(82, 3).ravel()], 2)[0]; e = ((d[:, 1] - d[:, 0]) * WIDE * 1e3).reshape(N, N); b = np.clip(e / .8, 0, 1) ** .6; h = .20 * b + .10 * soft(83, 5); return h, .93 + .09 * b + .03 * soft(84, 6), .05 * (1 - b) - .02 * soft(85, 6)


def skin():
    """fine lines that cross, a pore where they meet here and there: what breaks the shine of a forehead up into many small ones"""
    from scipy.spatial import cKDTree
    rg = np.random.default_rng(90); round_ = lambda p: np.vstack([p + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); g = 88; p = (np.stack(np.meshgrid(np.arange(g), np.arange(g)), -1).reshape(-1, 2) + .5 + rg.uniform(-.46, .46, (g * g, 2))) / g; at = np.c_[X.ravel() + .0025 * soft(91, 2.5).ravel(), Y.ravel() + .0025 * soft(92, 2.5).ravel()]
    d = cKDTree(round_(p)).query(at, 2, workers=8)[0]; e = ((d[:, 1] - d[:, 0]) * WIDE * 1e3).reshape(N, N); line = 1 - np.clip(e / .42, 0, 1) ** .8; q = rg.random((2600, 2)); s = np.tile(rg.uniform(.16, .36, len(q)), 9); d, i = cKDTree(round_(q)).query(at, workers=8); pore = np.exp(-(d * WIDE * 1e3 / s[i]) ** 2).reshape(N, N)
    h = -.034 * line - .060 * pore + .045 * soft(93, 1.6) + .05 * soft(94, 5); return h, 1 - .05 * line - .13 * pore + .020 * soft(95, 4) + .012 * soft(96, 1.2), .05 * line + .09 * pore - .035 * soft(97, 1.4) - .03 * soft(98, 6)


def pictures(k):
    """(N, N, 3) and (N, N), 0..1; rows from below, as the coordinate runs"""
    h, c, r = globals()[k](); s = WIDE * 1e3 / N; gx, gy = ((np.roll(h, -1, a) - np.roll(h, 1, a)) / 2 / s for a in (1, 0)); m = np.maximum(1, np.hypot(gx, gy) / .9); return np.stack([.5 - .5 * gx / m, .5 - .5 * gy / m, np.clip(c / c.mean() * .5, 0, 1)], -1), np.clip(.5 + r, 0, 1)


if __name__ == "__main__":
    from PIL import Image
    L = np.array([.5, .6, .62]); o = []
    for k in KINDS:
        a, r = pictures(k); n = np.stack([a[..., 0] * 2 - 1, a[..., 1] * 2 - 1, np.ones((N, N))], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); o.append(np.clip((n @ L).clip(0) * a[..., 2] * 2 * .42, 0, 1) ** (1 / 2.2)); print(k, "slope %.2f" % np.hypot(a[..., 0] * 2 - 1, a[..., 1] * 2 - 1).mean(), "shade %.3f" % a[..., 2].std())
    Image.fromarray((np.vstack([np.hstack(o[k:k + 3]) for k in (0, 3, 6)])[::-1] * 255).astype(np.uint8)).save(sys.argv[1])

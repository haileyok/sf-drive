"""Threads for the last metre, tiling: weave.py <folder> -> weave0.webp (twill of denim, 4.2 cm wide), weave1.webp (jersey, 2.5 cm).
   Red, green: slope; blue: brightness, .5 = as in the picture of the clothes."""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as blur

N, K = 512, 4; S = N * K; g = np.random.default_rng(4)


def save(to, h, b, steep):
    h, b = (blur(a, K * .45, mode="wrap") for a in (h, b)); q = lambda a: a.reshape(N, K, N, K).mean((1, 3)); dx, dy = ((np.roll(h, -1, i) - np.roll(h, 1, i)) * steep for i in (1, 0)); z = 1 / np.sqrt(1 + dx * dx + dy * dy); b = q(b); b = np.clip(b * .5 / b.mean(), 0, 1)
    Image.fromarray(np.round(np.clip(np.stack([q(-dx * z) * .5 + .5, q(dy * z) * .5 + .5, b], -1), 0, 1) * 255).astype(np.uint8)).save(to, quality=92, method=6)


def slow(n, k, amp):                                                 # threads are thicker and darker in places
    a = blur(g.normal(0, 1, (S, n)), (k, 0), mode="wrap"); return a / a.std() * amp


def twill(to, warps=108, wefts=72):
    y, x = np.mgrid[:S, :S]; u, v = x * warps / S, y * wefts / S; i, j = u.astype(int), v.astype(int); a, b = u - i - .5, v - j - .5
    up = (i + j) % 4 != 0                                            # the long threads lie on top for three, then go below one
    thick = slow(warps, 90, .16)[y, i]; round_ = lambda t: np.sqrt(np.clip(1 - (t * 1.95) ** 2, 0, 1)); along = lambda k, t: .5 + .5 * np.cos(np.pi * np.clip(t, -1, 1))
    d = ((i + j) % 4 + b) - 2; top = np.where(up, round_(a / (1 + thick)) * (.62 + .38 * np.sqrt(np.clip(1 - (d / 1.75) ** 2, 0, 1))), 0); low = np.where(up, 0, round_(b) * .52)
    fine = blur(g.normal(0, 1, (S, S)), (K * 1.6, K * .3), mode="wrap"); fine /= fine.std(); h = np.maximum(top, low); shade = slow(warps, 200, .10)[y, i] + g.normal(0, .08, warps)[i]; pale = np.where(up, .40 + .10 * top + shade * .4, .95) + fine * .045
    save(to, h * 5 + fine * .18, pale * (.55 + .45 * np.clip(h * 1.3, 0, 1)), .30)


def jersey(to, wales=36, courses=48):
    y, x = np.mgrid[:S, :S]; u, v = x * wales / S, y * courses / S; a = u - np.floor(u) - .5; t = v + abs(a) * 1.15; b = t - np.floor(t) - .5; leg = np.sqrt(np.clip(1 - (b * 2.0) ** 2, 0, 1)) * np.clip(1 - (abs(abs(a) - .25) * 3.4) ** 2, 0, 1) ** .5
    fine = blur(g.normal(0, 1, (S, S)), (K * .5, K * .5), mode="wrap"); fine /= fine.std(); wob = blur(g.normal(0, 1, (S, S)), K * 9, mode="wrap"); wob /= wob.std(); save(to, leg * 6 + fine * .25, .55 + .45 * leg + wob * .03 + fine * .02, .16)


twill(sys.argv[1] + "/weave0.webp"); jersey(sys.argv[1] + "/weave1.webp")

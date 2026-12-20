"""Eye as a round map: eye.py <person> [size] -> WORK/<person>_eye.png (colour of iris and white, sRGB; alpha: height of the iris).
   Middle of the picture = pole of the eye; radius r = angle from the pole / 90 degrees * .5. The iris ends at IRIS."""
import sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
import texel as T
from texel import smooth

IRIS = .138                                                     # radius in the picture: 24.8 degrees, 5.95 mm of 14.2


def make(name, S=1024):
    k = np.array(PEOPLE[name]["iris"]); y, x = np.mgrid[0:S, 0:S]; x = (x + .5) / S - .5; y = .5 - (y + .5) / S; r = np.hypot(x, y); a = np.arctan2(y, x)
    M = np.ones((S, S), bool); q = np.clip(r / IRIS, 0, 1.3)
    ring = lambda n, f, z=0, s=3: T.fbm(np.stack([np.cos(a) * n, np.sin(a) * n, q * f + z], -1).astype(np.float32), M, 1, 4, s, .62)
    wob = ring(3, 1.2, 0, 1) * .10; fib = ring(17, .9 + 0, 3, 2); fib2 = ring(34, 1.6, 7, 4); pup = .335 + .012 * ring(5, 0, 1, 9)
    col = .43 + wob * .9                                               # where the inner frill meets the outer fibres
    inner = 1 - smooth(col - .05, col + .06, q); h = .5 + .28 * fib + .16 * fib2
    crypt = smooth(.10, .32, -ring(7, 2.2, 11, 6)) * smooth(col, col + .12, q) * (1 - smooth(.72, .9, q))
    furrow = np.exp(-((q - .80 - wob * .4) / .018) ** 2) + np.exp(-((q - .88 - wob * .4) / .016) ** 2) * .7; h = h - .30 * crypt - .12 * furrow + .16 * np.exp(-((q - col) / .05) ** 2)
    out = k * (.62 + 1.05 * np.clip(h, 0, 1.2))[..., None]
    warm = np.array([.30, .165, .055]) * (.55 + 1.1 * np.clip(h, 0, 1.2))[..., None]; w = np.clip(inner * .85 + .25 * smooth(.2, .5, ring(4, 1.5, 21, 7)) * (1 - smooth(.5, .8, q)), 0, 1)[..., None]
    out = out * (1 - w) + warm * w; out *= (1 - .72 * smooth(.80, 1.0, q + .02 * fib))[..., None]; out *= (1 - .5 * crypt)[..., None]
    p = smooth(pup - .018, pup + .012, q)[..., None]; out = out * p + .004 * (1 - p)
    # the white: not white. Veins from the corners, yellower and pinker to the sides
    P = np.stack([x * 60, y * 60, x * 0 + 5], -1).astype(np.float32); m1 = T.fbm(P, M, 9, 3, 31)
    white = np.array([.66, .605, .555]) * (1 + .05 * m1[..., None]); side = smooth(.10, .42, np.abs(x)) * (1 - .5 * smooth(.05, .3, np.abs(y)))
    white = white * (1 - side[..., None] * np.array([.03, .20, .24]))
    w1 = np.stack([x * 22 + 3 * T.fbm(P, M, 5, 3, 33) * .25, y * 60 + 6 * T.fbm(P, M, 6, 3, 34), x * 0], -1).astype(np.float32)
    v = np.exp(-(T.fbm(w1, M, 4.5, 3, 35, .55) / .035) ** 2) * side * .26 + np.exp(-(T.fbm(w1 * 2.1, M, 4.5, 2, 36, .5) / .05) ** 2) * side * .12
    white = white * (1 - np.clip(v, 0, 1)[..., None] * np.array([.18, .62, .60]))
    lim = smooth(IRIS * .93, IRIS * 1.09, r + .0012 * fib)[..., None]; c = out * (1 - lim) + white * lim
    c = np.clip(c, 0, 1); c = np.where(c < .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
    Image.fromarray(np.round(np.concatenate([c, np.clip(h * p[..., 0], 0, 1)[..., None]], -1) * 255).astype(np.uint8)).save(f"{WORK}/{name}_eye.png")


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "girl", int(sys.argv[2]) if len(sys.argv) > 2 else 1024)

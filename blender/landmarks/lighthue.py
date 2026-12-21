"""Has the floodlight of a building one hue? Then its sheet only says how bright it is, and the hue stands in the manifest: a small picture packed twice (WebP, BC7) keeps no hue in the dark,
it makes red and green blotches there."""
import numpy as np

EYE = np.array([.30, .59, .11])         # as in landmarkWear.ts, on the roots


def one_hue(a, cell=16):
    """a: linear light (y, x, 3), white = 1. spread: how far the hues of its cells lie apart, by light"""
    h, w = (s // cell * cell for s in a.shape[:2])
    b = a[:h, :w].reshape(h // cell, cell, w // cell, cell, 3).mean((1, 3)).reshape(-1, 3)
    m = b.max(1)
    k = m > .03
    if not k.any():
        return dict(one=False, spread=0.0, color="#ffffff", scale=1.0)
    t, g = b[k] / m[k][:, None], np.sqrt(m[k])
    mid = (t * g[:, None]).sum(0) / g.sum()
    mid /= mid.max()
    spread = float(np.quantile(np.abs(t - mid).max(1), .97))
    s = np.where(mid <= .0031308, mid * 12.92, 1.055 * mid ** (1 / 2.4) - .055)
    return dict(one=spread < .2, spread=spread, color="#%02x%02x%02x" % tuple(int(round(v * 255)) for v in s), scale=float(1 / (EYE @ np.sqrt(mid)) ** 2))

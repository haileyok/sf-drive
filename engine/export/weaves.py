"""The threads of the walkers' clothes: tiling pictures for the family `cloth` (wgsl/surfaces/cloth.wgsl), one small set for everybody.

    venv/bin/python engine/export/weaves.py <folder>         -> weave_<kind>.webp in it (walkers.py writes them into its stage itself)

r, g: slope (x along +u, y along +v, that is down the picture, as the engine counts v), b: brightness of the thread (0.5 = the sheet's own colour),
a: share of pale weft on top (0.5 = as in the sheet; above it the colour goes paler and greyer, below it deeper: denim's white weft between its
blue warp). The crowd's kinds are blender/people/weave.py's (96 mm a tile); her denim is one of its own, finer (DENIM_WIDE a tile), with slubs: the
warp thicker and paler here and there for some millimetres, as yarn spun unevenly is. Every kind's mean brightness and weft are 0.5, so where the
mipmaps average the threads away only the sheet's colour is left."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as blur

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "blender/people"))
import weave as crowd_weave  # noqa: E402

CROWD_WIDE = crowd_weave.WIDE                    # metres a tile of the crowd's kinds
KINDS = ("denim", "wool", "knit", "jersey", "fleece", "nylon", "twill", "leather")
# what a cloth of the wardrobe (blender/people/looks.py) or a pair of shoes is woven of
OF = dict(crowd_weave.OF, canvas="twill", sneaker="nylon", runner="nylon", boot="leather", chelsea="leather", loafer="leather", dress="leather")
DENIM_WIDE, DENIM_N, K = .064, 512, 4            # her denim: metres a tile, pixels, finer pixels a pixel while it is made
WARPS, WEFTS = 164, 108                          # 2.56 warps and 1.69 wefts a millimetre; 3/1 twill: both a multiple of 4, so that it tiles


def slopes(h, metres):
    """slope (x along +u, y along +v) of heights h (mm; rows down the picture), as normal x and y over 0..1, steepest kept below 0.9"""
    s = metres * 1e3 / h.shape[0]
    gx, gy = ((np.roll(h, -1, a) - np.roll(h, 1, a)) / 2 / s for a in (1, 0))
    m = np.maximum(1, np.hypot(gx, gy) / .9)
    return .5 - .5 * gx / m, .5 - .5 * gy / m


def even(b):
    """brightness with its mean at 0.5"""
    return np.clip(b * .5 / b.mean(), 0, 1)


def crowd_kind(k):
    """one of blender/people/weave.py's kinds as (N, N, 4) 0..1, rows down the picture"""
    h, c, _ = getattr(crowd_weave, k)()
    h, c = h[::-1], c[::-1]                                                   # weave.py has its rows from below
    gx, gy = slopes(h * 1.0, CROWD_WIDE)
    a = np.full(h.shape, .5)
    if k == "denim":                                                          # its weft, as weave.denim lightens with it
        w = np.clip(crowd_weave.soft(4, .45, .45) * .7 + crowd_weave.soft(5, 3., .5) * .5, -1, 3)[::-1]
        q = np.clip(w - .4, 0, 2); a = np.clip(.5 + .55 * (q - q.mean()) / max(q.std(), 1e-6) * .5, 0, 1)
    return np.stack([gx, gy, even(c), a], -1)


def her_denim(seed=4):
    """3/1 twill of a mid-weight denim: the indigo warp lies on top for three wefts and goes under the fourth, the lines rising to the right; the
    warp's yarn thicker and paler in slubs, darker and lighter along its length; the white weft shows in the fourth place and is lighter and greyer"""
    g = np.random.default_rng(seed); S = DENIM_N * K
    y, x = np.mgrid[:S, :S]; u, v = x * WARPS / S, y * WEFTS / S; i, j = u.astype(int), v.astype(int); a, b = u - i - .5, v - j - .5
    def along(n, mm, amp):                                                    # per thread, smooth along its length (the y axis), tiling
        r = blur(g.normal(0, 1, (S, n)), (mm / (DENIM_WIDE * 1e3) * S, 0), mode="wrap"); return r / r.std() * amp
    up = (i + j) % 4 != 0                                                     # rows run down the picture: the lines rise to the right
    thick = along(WARPS, 1.2, .14)[y, i]
    slub = np.clip(along(WARPS, 2.5, 1.0)[y, i] - 1.6, 0, None)              # now and then a thick soft bit of yarn, some millimetres long
    roundness = lambda t: np.sqrt(np.clip(1 - (t * 1.95) ** 2, 0, 1))
    d = ((i + j) % 4 + b) - 2                                                 # where along its float of three the warp is
    top = np.where(up, roundness(a / (1 + thick + .5 * slub)) * (.62 + .38 * np.sqrt(np.clip(1 - (d / 1.75) ** 2, 0, 1))), 0)
    low = np.where(up, 0, roundness(b) * .52)
    fine = blur(g.normal(0, 1, (S, S)), (K * 1.6, K * .3), mode="wrap"); fine /= fine.std()
    h = np.maximum(top, low) * .30 + fine * .012 + slub * .05                 # mm
    tone = along(WARPS, 6., .10)[y, i] + g.normal(0, .045, WARPS)[i]          # each warp a little darker or lighter, in streaks along it
    warp = np.clip(.42 + .14 * top + tone + .35 * slub + fine * .035, .05, 1)
    weft = np.clip(.92 + fine * .03, 0, 1)
    bright = np.where(up, warp, weft) * (.55 + .45 * np.clip(np.maximum(top, low) * 1.3, 0, 1))
    pale = np.where(up, np.clip(.25 * slub, 0, .6), np.clip(low * 1.6, 0, 1)) + 0 * fine
    q = lambda t: blur(t, K * .45, mode="wrap").reshape(DENIM_N, K, DENIM_N, K).mean((1, 3))
    h, bright, pale = q(h), q(bright), q(pale)
    gx, gy = slopes(h, DENIM_WIDE)
    pale = np.clip(.5 + (pale - pale.mean()) * .9, 0, 1)
    return np.stack([gx, gy, even(bright), pale], -1)


def save(a, f):
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), "RGBA").save(f, quality=94, alpha_quality=100, method=6, exact=True)


def write(out, kinds=KINDS):
    """the set into folder out: {kind: (file, metres a tile)}, her denim as `her_denim`"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = {}
    for k in kinds:
        f = f"weave_{k}.webp"; save(crowd_kind(k), out / f); files[k] = (f, CROWD_WIDE)
    save(her_denim(), out / "weave_her_denim.webp"); files["her_denim"] = ("weave_her_denim.webp", DENIM_WIDE)
    return files


if __name__ == "__main__":
    for k, (f, w) in write(sys.argv[1]).items():
        a = np.asarray(Image.open(Path(sys.argv[1]) / f)).astype(float) / 255
        print(f"{k:10s} {f:24s} {w * 1e3:.0f} mm  slope {np.hypot(a[..., 0] * 2 - 1, a[..., 1] * 2 - 1).mean():.2f}  bright {a[..., 2].mean():.3f}±{a[..., 2].std():.3f}"
              f"  weft {a[..., 3].mean():.3f}±{a[..., 3].std():.3f}  {(Path(sys.argv[1]) / f).stat().st_size / 1e3:.0f} KB")

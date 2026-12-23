"""The ground's pictures for the engine: colour as it is (sRGB) and detail (r, g = normal x, y along +u, +v; b = roughness; a = height, 0..1 over the
scan's own range, for the `ground` family's mixing) from the scans in raw/ph (Poly Haven, CC0) and raw/tex (ambientCG, CC0), at full size (4K) or
the size asked, each with its size on the ground and the mean reflectance of its colour. A scan of 2 to 3 m in 2048 px gives 1 to 1.5 mm a pixel,
what a picture 1440 lines high asks of the ground at one's feet; in 4K it would be twice as fine as anybody sees it.

  python ground_tex.py <out dir> [size]      (the engine's: 2048)  -> <out>/<name>_c.webp, <name>_d.png, <out>/scans.json {name: {metres, mean, file}}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
RAW = Path.home() / "scratch-ref/sf-drive/raw"
PH = json.loads((RAW / "ph/textures.json").read_text())

# name: (colour, GL normal, roughness, height or None, metres on the ground)
SCANS = {}
for n in ("asphalt_02", "aerial_asphalt_01", "clean_asphalt", "dirty_concrete", "granular_concrete", "gravel_concrete", "concrete_floor_02",
          "floor_pavement", "park_dirt", "concrete_wall_008", "rusty_metal_02",
          # the squares' and parks' ground (fine/squares.py): decomposed granite, bark mulch, a front yard's gravel
          "gravelly_sand", "wood_chips", "gravel_floor_02"):
    d = RAW / "ph" / n
    k = "2k" if n == "rusty_metal_02" else "4k"
    disp = d / f"{n}_disp_{k}.png"
    SCANS[n] = (d / f"{n}_diff_{k}.jpg", d / f"{n}_nor_gl_{k}.jpg", d / f"{n}_rough_{k}.jpg", disp if disp.exists() else disp.with_suffix(".jpg"),
                PH[n]["dimensions"][0] / 1000)
for n, m in (("Grass004", 2.0),):
    d = RAW / "tex" / n
    SCANS[n] = (d / f"{n}_2K-JPG_Color.jpg", d / f"{n}_2K-JPG_NormalGL.jpg", d / f"{n}_2K-JPG_Roughness.jpg", d / f"{n}_2K-JPG_Displacement.jpg", m)


UNCRACK = ("asphalt_02",)
# light stones that stand out like snow from eye height: their lightness against the binder round them (some 3.5 cm) is taken to a power,
# the light ones' more than the dark ones' (asphalt_02: the spread of log lightness 0.64 -> 0.42, the brightest percent 3.6 -> 2.1 times
# the mean round it), so that near by one still sees stones and from 6 m on an even, slightly mottled surface. name: (light, dark, metres
# of the neighbourhood); the road's 30 m scan only lays tone, its own stones are taken down most
CALM = {"asphalt_02": (0.5, 0.75, 0.035), "asphalt_02c": (0.5, 0.75, 0.035), "clean_asphalt": (0.7, 0.85, 0.035),
        "aerial_asphalt_01": (0.45, 0.6, 0.04)}
# the road's 30 m scan is mauve on the whole (r and b 7 % over its lightness, g 1.5 % under): it only lays tone, so its mean colour is made grey
GREY = {"aerial_asphalt_01"}


def lin(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(l):
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(np.clip(l, 0, None), 1 / 2.4) - 0.055) * 255


def calm(out, n, file, metres):
    """CALM on a written colour picture: its new mean reflectance."""
    from scipy import ndimage
    hi, lo, near = CALM[n]
    c = lin(np.asarray(Image.open(out / file).convert("RGB"), np.float32))
    L = c @ np.array([0.2126, 0.7152, 0.0722])
    m = ndimage.gaussian_filter(L, near / metres * L.shape[0], mode="wrap")
    r = np.clip(L / np.maximum(m, 1e-6), 1e-4, None)
    c *= (np.where(r > 1, r ** hi, r ** lo) / r)[..., None]
    if n in GREY:
        c *= (c @ np.array([0.2126, 0.7152, 0.0722])).mean() / c.reshape(-1, 3).mean(0)
    Image.fromarray(np.clip(srgb(c), 0, 255).round().astype(np.uint8)).save(out / file, quality=92, method=4)
    return round(float((c @ np.array([0.2126, 0.7152, 0.0722])).mean()), 4)


def _fill(c, d, m, band):
    """Where m is set, the colour and detail of columns from the clean band (a share of the width, start and length) instead, softly at the rim."""
    from scipy import ndimage
    w = c.shape[1]
    src = int(band[0] * w) + ((np.arange(w) + 517) % int(band[1] * w))
    f = np.clip(ndimage.gaussian_filter(m.astype(np.float32), 3.5) * 1.7, 0, 1)[..., None]
    return c * (1 - f) + c[:, src] * f, d * (1 - f) + d[:, src] * f


def uncrack(out, n, band=(0.21, 0.28)):
    """<n>c: the scan without its cracks. A scan's cracks repeat with it and give it away; the program lays its own, where the road has them.
    Two passes: the wide, sealed ones (dark, large), then the thin ones (dark and deep, long along v)."""
    from scipy import ndimage
    c = np.asarray(Image.open(out / f"{n}_c.webp").convert("RGB"), np.float32)
    d = np.asarray(Image.open(out / f"{n}_d.png"), np.float32)
    small = c.mean(-1)[::4, ::4]
    dark = np.kron(ndimage.gaussian_filter(ndimage.median_filter(small, size=25) - small, 1.5), np.ones((4, 4)))
    lab, k = ndimage.label(dark > 9)
    m = np.isin(lab, np.flatnonzero(ndimage.sum(dark > 9, lab, range(1, k + 1)) > 3000) + 1)
    c, d = _fill(c, d, ndimage.binary_dilation(m, iterations=10), band)
    small, hs = c.mean(-1)[::2, ::2], d[::2, ::2, 3]
    a, b = ndimage.median_filter(small, size=21) - small, ndimage.median_filter(hs, size=21) - hs
    sc = ndimage.gaussian_filter(a / a.std() + b / b.std(), (14, 1.2), mode="wrap")
    lab, k = ndimage.label(sc > np.percentile(sc, 98.5))
    keep = np.zeros(k + 1, bool)
    for i, o in enumerate(ndimage.find_objects(lab)):
        keep[i + 1] = o[0].stop - o[0].start > 70
    c, d = _fill(c, d, ndimage.binary_dilation(np.kron(keep[lab], np.ones((2, 2), bool)), iterations=6), band)
    Image.fromarray(np.clip(c, 0, 255).round().astype(np.uint8)).save(out / f"{n}c_c.webp", quality=92, method=4)
    Image.fromarray(np.clip(d, 0, 255).round().astype(np.uint8), "RGBA").save(out / f"{n}c_d.png", compress_level=6)
    mean = float((lin(np.clip(c, 0, 255)) @ np.array([0.2126, 0.7152, 0.0722])).mean())
    return dict(metres=round(SCANS[n][4], 3), mean=round(mean, 4), color=f"{n}c_c.webp", detail=f"{n}c_d.png")


BIG = 10.0      # scans that cover this many metres or more (the road's own 30 m) keep 4K whatever the size asked


def main(out, size=4096, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "scans.json"
    info = json.loads(f.read_text()) if f.exists() and only else {}
    for n, (c, nm, r, hf, metres) in SCANS.items():
        if only and n not in only:
            continue
        col = Image.open(c).convert("RGB")
        s = min(size if metres < BIG else 4096, col.width)
        col = col.resize((s, s), Image.LANCZOS)
        col.save(out / f"{n}_c.webp", quality=92, method=4)
        a = np.asarray(col, np.float32)
        mean = float((lin(a) @ np.array([0.2126, 0.7152, 0.0722])).mean())
        nrm = np.asarray(Image.open(nm).convert("RGB").resize((s, s), Image.LANCZOS), np.uint8)
        rough = np.asarray(Image.open(r).convert("L").resize((s, s), Image.LANCZOS), np.uint8)
        d = np.empty((s, s, 4), np.uint8)
        d[..., 0] = nrm[..., 0]                    # x along +u (columns)
        d[..., 1] = 255 - nrm[..., 1]              # GL's green points up the picture, that is towards -v
        d[..., 2] = rough
        if hf.exists():
            im = Image.open(hf)
            im = im if im.mode in ("I", "I;16", "F") else im.convert("L")
            h = np.asarray(im.convert("F").resize((s, s), Image.BILINEAR), np.float64)
            lo, hi = np.percentile(h, [0.5, 99.5])
            d[..., 3] = np.clip((h - lo) / max(hi - lo, 1e-9) * 255, 0, 255).round().astype(np.uint8)
        else:
            d[..., 3] = 128
        Image.fromarray(d, "RGBA").save(out / f"{n}_d.png", optimize=False, compress_level=6)
        info[n] = dict(metres=round(metres, 3), mean=round(mean, 4), color=f"{n}_c.webp", detail=f"{n}_d.png")
        print(n, info[n], flush=True)
        if n in UNCRACK:
            info[n + "c"] = uncrack(out, n)
            print(n + "c", info[n + "c"], flush=True)
        for k in (n, n + "c"):                     # after uncrack, which finds the cracks by their darkness
            if k in CALM and k in info:
                info[k]["mean"] = calm(out, k, info[k]["color"], info[k]["metres"])
                print(k, "calmed", info[k], flush=True)
    f.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--only=")]
    only = next((a[7:].split(",") for a in sys.argv[1:] if a.startswith("--only=")), None)
    main(args[0], int(args[1]) if len(args) > 1 else 4096, only)

"""Flat pictures for the things along the kerb: python kerb_flat.py <folder>
kerb_ad: four posters side by side (from public/assets/billboards, all companies made up), flags: three flags on top of each other (United States, rainbow, California), as cloth."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
BEAR = Path.home() / "scratch-ref/sf-drive/raw/props/flags/california.png"  # Wikimedia Commons, public domain
POSTERS = (5, 4, 3, 8)
W, H = 1536, 1024


def posters():
    out = Image.new("RGB", (2816, 1024))
    for i, k in enumerate(POSTERS):
        out.paste(Image.open(ROOT / f"public/assets/billboards/poster_{k}.png").convert("RGB").resize((704, 1024), Image.LANCZOS), (i * 704, 0))
    a = np.asarray(out, float) / 255
    y = np.linspace(-1, 1, 1024)[:, None, None]
    return a * (.93 - .07 * y ** 4) + .012  # paper behind scratched plastic, a bit darker at the ends


def states():
    z = 2
    im = Image.new("RGB", (W * z, H * z), "#ece9e2")
    d = ImageDraw.Draw(im)
    s = H * z / 13
    for i in range(0, 13, 2):
        d.rectangle([0, i * s, W * z, (i + 1) * s - 1], fill="#a81f34")
    cw, ch = .40 * W * z * 1.0, 7 * s
    d.rectangle([0, 0, cw, ch - 1], fill="#2a2c5a")
    for r in range(9):
        for c in range(6 if r % 2 == 0 else 5):
            x, y = cw * ((c * 2 + 1 + r % 2) / 12), ch * (r + 1) / 10
            R = s * .39
            p = [(x + (R if q % 2 == 0 else R * .382) * np.sin(q * np.pi / 5), y - (R if q % 2 == 0 else R * .382) * np.cos(q * np.pi / 5)) for q in range(10)]
            d.polygon(p, fill="#ece9e2")
    return im.resize((W, H), Image.LANCZOS)


def rainbow():
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(("#d5202a", "#e8781f", "#efcf2b", "#1f7a3a", "#25479c", "#6b2a80")):
        d.rectangle([0, round(i * H / 6), W, round((i + 1) * H / 6)], fill=c)
    return im


def cloth(im, seed):
    a = np.asarray(im.convert("RGB").resize((W, H), Image.LANCZOS), float) / 255
    a = a ** 2.2 * .86 + .012
    rng = np.random.default_rng(seed)
    n = gaussian_filter(rng.normal(size=(H, W)), (1, 14)) * 3 + gaussian_filter(rng.normal(size=(H, W)), (14, 1)) * 3
    a *= (1 + .05 * n)[..., None]
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    for e in (x < 26, x > W - 22, y < 12, y > H - 12):
        a[e] *= .84  # hems
    for e in (np.abs(x - 26) < 2, np.abs(x - W + 22) < 2, np.abs(y - 12) < 1.5, np.abs(y - H + 12) < 1.5):
        a[e] *= .72
    fray = gaussian_filter(rng.random((H, W)), (2, 40)) - .5
    a = np.where((x > W - 60)[..., None], a * (1 + 2.5 * fray[..., None]), a)  # the free end gets grey
    return np.clip(a, 0, 1) ** (1 / 2.2)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    s = lambda a, n: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(out / n)
    s(posters(), "kerb_ad_c.png")
    # v = 0 is at the bottom, where the United States' is
    s(np.concatenate([cloth(f, i) for i, f in enumerate((Image.open(BEAR), rainbow(), states()))]), "flags_c.png")

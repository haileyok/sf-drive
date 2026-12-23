"""Street name blades for part props: one picture per name, as src/world/bladeText.ts draws them, at twice its size.

San Francisco's blades are white with black capitals and a thin black rim, the block's first number small at the end. The face is stretched over a blade
of the length BladeText.length gives, so the letters are drawn narrow by the same factor and come out in shape.
stdin: [{"text", "block", "big", "out", "small"}]; writes each `out` (PNG) that does not exist yet, half as large where `small` (the plain finish: 512 x 128); stdout:
the list of files.
"""
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, K = 1024, 256, 2  # K: this picture against bladeText.ts's 512 x 128
FONT = str(Path.home() / "scratch-ref/sf-drive/round7/assets/fonts/overpass-700.woff2")


def length(text, big):
    n = len(text) + 2.5
    return min(1.83, max(1.07, n * 0.118)) if big else min(0.92, max(0.61, n * 0.075))


def squeezed(text, size, k, ink):
    """the text drawn at `size` px, then made k times as wide"""
    f = ImageFont.truetype(FONT, size)
    x0, y0, x1, y1 = f.getbbox(text)
    img = Image.new("RGBA", (x1 + 4, size + size // 2), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((0, 0), text, font=f, fill=ink)
    w = max(1, round(img.width * k))
    return img.resize((w, img.height), Image.LANCZOS), f.getmetrics()[0]


def draw(text, block, big, out, small=False):
    metres, tall = length(text, big), 0.3 if big else 0.2
    sx = (W / metres) * (tall / H)                 # letters keep their shape on the stretched face
    room = W / sx                                  # the face's width in unstretched pixels
    face = Image.new("RGBA", (round(room), H), (233, 233, 228, 255))
    ink = (16, 18, 20, 255)
    num = str(block) if block else ""
    nw = 0
    if num:
        f = ImageFont.truetype(FONT, 34 * K)
        nw = f.getlength(num) * 0.86 + 14 * K
    f = ImageFont.truetype(FONT, 92 * K)
    free, w = room - 36 * K - nw, f.getlength(text)
    k = min(0.84, free / w)
    t, ascent = squeezed(text, 92 * K, k, ink)
    face.alpha_composite(t, (round(18 * K + (free - w * k) / 2), round(97 * K - ascent)))
    if num:
        n, a = squeezed(num, 34 * K, 0.86, ink)
        face.alpha_composite(n, (round(room - 18 * K - nw + 14 * K), round(97 * K - a)))
    img = face.resize((W, H), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([6 * K, 6 * K, W - 1 - 6 * K, H - 1 - 6 * K], outline=(22, 24, 26), width=3 * K)
    if small:
        img = img.resize((W // 2, H // 2), Image.LANCZOS)
    tmp = Path(out).with_name(f".{Path(out).name}.{os.getpid()}")
    img.save(tmp, format="PNG")
    os.replace(tmp, out)


def main():
    jobs = json.load(sys.stdin)
    for j in jobs:
        if not Path(j["out"]).exists():
            Path(j["out"]).parent.mkdir(parents=True, exist_ok=True)
            draw(j["text"], j["block"], j["big"], j["out"], j.get("small", False))
    json.dump([j["out"] for j in jobs], sys.stdout)


if __name__ == "__main__":
    main()

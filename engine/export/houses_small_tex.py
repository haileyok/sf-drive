"""Smaller copies of the houses' pictures that no eye in the street needs at 2048 or 4096: the insides of rooms and shops, seen only through glass, curtains
and blinds behind the panes (jacquard was 3106 high, a 4096 layer), and Chinatown's roof tiles, 5 m and more over the street. Each to at most 1024 on its
longer side (the packer takes a picture larger than 0.76 of a class into the next one up, so 1536 would have become 2048). What one stands before keeps its
size: the tiles of entrances, granite, fretwork (its holes are its outline), murals and the scanned walls. Written to houses_tex/small/ under the same names;
houses.ts pic() takes them from there. Run: uv run --with pillow python -I houses_small_tex.py"""
import os
from PIL import Image

TEX = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex")
OUT = os.path.join(TEX, "small")
os.makedirs(OUT, exist_ok=True)
names = [f for f in os.listdir(TEX) if os.path.isfile(os.path.join(TEX, f)) and (
    f.startswith(("in_", "jacquard_", "linen_", "china_tile_")) and f.endswith((".png", ".webp")))]
for f in sorted(names):
    im = Image.open(os.path.join(TEX, f))
    w, h = im.size
    k = 1024 / max(w, h)
    if k >= 1:
        continue
    size = (max(1, round(w * k)), max(1, round(h * k)))
    # band by band: Pillow weights colour by alpha when it scales RGBA, and a detail map's alpha is its metal (mostly 0), not cover
    small = Image.merge(im.mode, [band.resize(size, Image.LANCZOS) for band in im.split()]) if im.mode in ("RGBA", "LA") else im.resize(size, Image.LANCZOS)
    if f.endswith(".webp"):
        small.save(os.path.join(OUT, f), quality=92)
    else:
        small.save(os.path.join(OUT, f), optimize=True)
    print(f, (w, h), "->", small.size)

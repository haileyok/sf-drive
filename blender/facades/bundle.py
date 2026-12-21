"""The facade pictures in files of many, because a hundred requests take their time even when they bring next to nothing: python bundle.py <folder of the pictures> [out]

rooms.bin   the 118 pictures of rooms, w_{i}.webp as they are
first.bin   every picture of the walls and rooms with 256 pixels a side: what the first look at the start needs, where no wall is nearer than 48 m (src/buildings/dev/near.ts
            tells how near, and how much of the view would need more). The large ones take their place once somebody plays (material.ts, core/finer.ts).

Each file: u32 length of the list, the list {name: [from, bytes]} as JSON, the pictures one after the other. src/core/textures.ts (openBundle) takes them out of it; a picture
that isn't in it is fetched by itself. Run this whenever one of the pictures has changed.
"""
import io
import json
import struct
import sys
from pathlib import Path

from PIL import Image

SIDE = 256
folder = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else folder


def write(name, files):
    of, data = {}, bytearray()
    for k, b in files:
        of[k] = [len(data), len(b)]
        data += b
    head = json.dumps(of, separators=(",", ":")).encode()
    new = out / f"{name}.new"
    new.write_bytes(struct.pack("<I", len(head)) + head + data)
    new.rename(out / name)
    print(name, len(of), "pictures", 4 + len(head) + len(data), "bytes")


def small(f):
    im, b = Image.open(f), io.BytesIO()
    im.resize((SIDE, SIDE), Image.LANCZOS if im.mode == "RGB" else Image.BOX).save(b, "WEBP", quality=80 if f.name[0] == "w" else 86, method=6, exact=True)
    return b.getvalue()


rooms = sorted(folder.glob("w_*.webp"), key=lambda f: int(f.stem[2:]))
write("rooms.bin", [(f.name, f.read_bytes()) for f in rooms])
write("first.bin", [(f.name, small(f)) for f in [*sorted(folder.glob("a_*.webp")), *sorted(folder.glob("n_*.webp")), *rooms]])

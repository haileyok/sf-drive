"""The maps of the whole city as a visit begins with them, in one file of two megabytes instead of ten: python tools/first_maps.py <data folder>   (tools/play.sh runs it on every copy)

data/first_maps.bin   u32 length of the list, the list {box, parts: {name: [from, bytes]}} as JSON, then the parts

A visit begins at START. Everything in BOX around it is there as exactly as in the maps themselves; the rest is coarse, and the kinds of ground are only there in the box.
Once the first picture can be seen, the maps themselves come and take over (src/core/firstMaps.ts, heights.ts): nothing that is placed outside the box may be placed before.

  height.low   every fourth value (8 m) in steps of 3.5 cm; height.box   the values of height.z in the box, both packed as height.z is (squeeze.py)
  surface.box  the part of surface.png
  sky.low, sky.box   skyvis.bin with cells of 8 m, and as skyvis.webp has it
  road.low, road.box   roadmap.png with cells of 16 m, and as roadplanes.webp has it"""
import io, json, struct, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from squeeze import guess, zigzag, road_values                      # noqa: E402

Image.MAX_IMAGE_PIXELS = None
X0, Z0, X1, Z1 = -3584, -3328, 2304, 2560                            # extent.ts
START = (-1560, -250)                                                # main.ts
# the tiles that lie within 700 m of anything 200 m from the start (props.ts), and 32 m more for whoever looks around from their edges
BOX = (-2560 - 32, -1280 - 32, -512 + 32, 768 + 32)


def webp(a, **how):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "WEBP", method=6, **how)
    return f.getvalue()


def stack(a):
    """several values of a place as grey pictures one below the other"""
    return np.concatenate([a[..., c] for c in range(a.shape[2])])


def mean(a, n):
    h, w = a.shape[0] // n, a.shape[1] // n
    return a.reshape(h, n, w, n, -1).mean((1, 3)).round().astype(np.uint8)


def main(data):
    m = json.loads((data / "height.json").read_text())
    h = np.fromfile(data / "height.bin", "<u2").reshape(m["nz"], m["nx"])
    parts = {}
    # rows of the heights go north, both edges of the box have a row and a column of their own
    i0, k0, i1, k1 = ((BOX[0] - m["x0"]) / 2, (BOX[1] - m["z0"]) / 2, (BOX[2] - m["x0"]) / 2 + 1, (BOX[3] - m["z0"]) / 2 + 1)
    parts["height.low"] = zigzag(guess(np.minimum((h[::4, ::4].astype(np.uint32) + 4) // 8 * 8, 65528)))
    parts["height.box"] = zigzag(guess(np.minimum((h[int(k0):int(k1), int(i0):int(i1)].astype(np.uint32) + 1) // 2 * 2, 65534)))
    # rows of the pictures go south from the north edge
    west, north, east, south = BOX[0] - X0, Z1 - BOX[3], BOX[2] - X0, Z1 - BOX[1]
    parts["surface.box"] = webp(np.asarray(Image.open(data / "surface.png"))[north:south, west:east], lossless=True, quality=100)
    r = road_values(data / "roadmap.png")
    parts["road.box"] = webp(stack(r[north // 2:south // 2, west // 2:east // 2]), lossless=True, quality=100)
    low = mean(r, 8); low[..., 3] = r[4::8, 4::8, 3]
    parts["road.low"] = webp(stack(low), lossless=True, quality=100)
    # those of the sky go north again
    s = np.fromfile(data / "skyvis.bin", np.uint8).reshape((Z1 - Z0) // 2, (X1 - X0) // 2, 2)
    parts["sky.box"] = webp(stack(s[(BOX[1] - Z0) // 2:(BOX[3] - Z0) // 2, west // 2:east // 2]), quality=90)
    parts["sky.low"] = webp(stack(mean(s, 4)), quality=85)
    of, body = {}, b""
    for name, b in parts.items():
        of[name] = [len(body), len(b)]
        body += b
    head = json.dumps({"box": BOX, "parts": of}, separators=(",", ":")).encode()
    new = data / ".first_maps.bin"
    new.write_bytes(struct.pack("<I", len(head)) + head + body)
    new.rename(data / "first_maps.bin")
    print("first_maps.bin:", ", ".join(f"{n} {len(b) / 1e6:.2f}" for n, b in parts.items()), "MB before packing")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""The 112 pictures of rooms in one file, for the first look at a street: python bundle.py <folder of the facade pictures>   -> rooms.bin in it

u32 length of the list, the list {name: [from, bytes]} as JSON, the pictures w_{i}.webp as they are, one after the other. src/core/textures.ts (openBundle) takes them out
of it; a picture that isn't in it is fetched by itself. Run it whenever a w_{i}.webp has changed.
"""
import json
import struct
import sys
from pathlib import Path

folder = Path(sys.argv[1])
of, data = {}, bytearray()
for f in sorted(folder.glob("w_*.webp"), key=lambda f: int(f.stem[2:])):
    b = f.read_bytes()
    of[f.name] = [len(data), len(b)]
    data += b
head = json.dumps(of, separators=(",", ":")).encode()
new = folder / "rooms.bin.new"
new.write_bytes(struct.pack("<I", len(head)) + head + data)
new.rename(folder / "rooms.bin")
print(len(of), "pictures", 4 + len(head) + len(data), "bytes")

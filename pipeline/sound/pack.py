"""Puts the finished sounds into one file for each occasion.   pack.py <made folder> <staging folder> <src/sound/packs.ts> [pack ...]

Ogg Opus behind one another, with a list in front: u32 length of the list, the list (JSON), the pieces. A loop is stored with a little of its end before its beginning
and of its beginning after its end, because the coder needs a run-up; the page loops between the two marks. The file's name holds its hash; packs.ts says which are in use."""
import glob, hashlib, json, os, re, struct, subprocess, sys, tempfile, zlib
import numpy as np
from lab import *

MADE, STAGE, TS = sys.argv[1] + "/", sys.argv[2] + "/", sys.argv[3]; os.makedirs(STAGE, exist_ok=True)
MARGIN = int(.06 * SR)
# name of a piece (pattern) -> kbit/s, is it a loop
RATES = {"coupe": [("ex_", 88, True), ("bay_", 52, True), ("gears", 48, True), ("roll", 88, True), ("air", 72, True), ("squeal", 72, True), ("slide", 56, True), ("start|stop", 72, False), ("crash", 56, False), ("", 60, False)], "steps": [("wet|cloth", 56, False), ("", 60, False)],
         "town": [("bed_", 56, True), ("loop_", 48, True), ("ir_", 96, False), ("", 60, False)], "events": [("bed_", 56, True), ("loop_", 40, True), ("", 48, False)],
         "cars": [("^(car|bus|ev|trolley|tyre)_", 48, True), ("", 52, False)]}
names = dict(re.findall(r'(\w+): "([^"]+)"', open(TS).read())) if os.path.exists(TS) else {}

for pack in sys.argv[4:] or [os.path.basename(d) for d in sorted(glob.glob(MADE + "*"))]:
    items, blobs, at = [], [], 0
    for p in sorted(glob.glob(f"{MADE}{pack}/*.npy")):
        name = os.path.basename(p)[:-4]; x = np.load(p); more = json.load(open(p[:-4] + ".json")); rate, loop = next((r, l) for q, r, l in RATES[pack] if re.search(q, name)); loop = more.pop("loop", loop); rate = more.pop("rate", rate)
        y = np.concatenate([x[-MARGIN:], x, x[:MARGIN]]) if loop else x; f = tempfile.mktemp(suffix=".ogg")
        write(f, y, SR, "libopus", "-b:a", f"{rate}k", "-vbr", "on", "-application", "audio", "-frame_duration", "20", "-map_metadata", "-1", "-fflags", "+bitexact"); b = open(f, "rb").read(); os.unlink(f)
        it = {"name": name, "at": at, "size": len(b), "n": len(x), **more}
        if loop: it["pre"] = MARGIN
        items.append(it); blobs.append(b); at += len(b)
    for p in sorted(glob.glob(f"{MADE}{pack}/*.raw")): b = zlib.compress(open(p, "rb").read(), 9); items.append({"name": os.path.basename(p)[:-4], "at": at, "size": len(b), "n": 0, "raw": 1}); blobs.append(b); at += len(b)      # not a sound: packed bytes
    head = json.dumps(items, separators=(",", ":")).encode(); head += b" " * (-(len(head) + 4) % 4); body = struct.pack("<I", len(head)) + head + b"".join(blobs); file = f"{pack}.{hashlib.sha256(body).hexdigest()[:10]}.bin"
    for old in glob.glob(f"{STAGE}{pack}.*.bin"): os.unlink(old)
    open(STAGE + file, "wb").write(body); names[pack] = file; big = {}
    for i in items: k = re.sub(r"[_\d].*", "", i["name"]); big[k] = big.get(k, 0) + i["size"]
    print(f"{file}: {len(body) / 1024:.0f} KB, {len(items)} pieces, {sum(i['n'] for i in items) / SR:.0f} s   " + " ".join(f"{k} {v / 1024:.0f}" for k, v in sorted(big.items(), key=lambda v: -v[1])))
open(TS, "w").write("/** Files of sounds in use (written by pipeline/sound/pack.py). */\nexport const PACKS = {\n" + "".join(f'  {k}: "{v}",\n' for k, v in sorted(names.items())) + "} as const;\n")

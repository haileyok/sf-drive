"""Puts the coarse and far forms of the item library into packs, so that a place asks for some tens of files instead of hundreds and gets little that it has no use for.

  venv/bin/python blender/items/bundle.py [--dry]     after build.py and a run of pipeline/items_place.py; publish.sh runs it
lib/near_<n>.l1.sfm  coarse forms of kinds that stand in the same places
lib/far_<n>.l2.sfm   far forms of such kinds
lib/start_<n>.l1.sfm what the first picture shows where a visit starts when the address says nothing about where (src/main.ts): the coarse forms of the looks that stand there and the rows
                     of the placement themselves ("<kind>.v<n>.l1", "rows/<tile>.json"), so that nothing else is asked for before the picture is there
first.sfm            the pictures of the first moment in one file: all of 1k/ and surf/1k/, by their names without the 1k ("labels_1.webp", "surf/0_c.webp")
packs.json           what the game reads: {"sheets": how many labels*.webp there are, "start": [{"x", "z", "pack": "start_0"}], "kinds": {kind: looks, size, near, far of the catalogue}}
1k/, surf/1k/        the same pictures one by one, labels with 1024 pixels a side and surfaces with 256; the large ones follow
A large file stays by itself, as does one of a kind that nobody has placed; catalogue.json says where a form is: "near": "near_2", "far": "far_7". What a pack doesn't hold is
read as a single file, so packs and catalogue needn't be of the same day.
Little endian: "SFP1", uint32 jsonLength, JSON {"files": {"<kind>.l1": [offset, bytes]}} padded to 4 bytes, then the files as they are (itemlib.py), offsets from there.
"""
import collections
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
PLACES, TILE = 400, 256
GROUPS, ALONE = 60, {"l1": 35e3, "l2": 20e3}                    # packs of each form, and bytes on the line from which a file stays by itself
STARTS = [(-1560, -250)]                                        # before the Painted Ladies
RING, SLACK, GLANCE = 60, 8, .012                               # as in src/world/items.ts and itemBuild.ts: metres around the camera, how far it may be from STARTS, radians


def write(path, files):
    """`files`: {name: bytes}"""
    js, at, body = {}, 0, []
    for f, b in sorted(files.items()):
        js[f] = [at, len(b)]
        body.append(b)
        at += len(b)
    head = json.dumps({"files": js}, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    t = OUT / f"{path}.new"
    t.write_bytes(b"SFP1" + struct.pack("<I", len(head)) + head + b"".join(body))
    t.replace(OUT / f"{path}.sfm")


def lib(names):
    return {n: (OUT / f"lib/{n}.sfm").read_bytes() for n in names}


def cut(kind, looks):
    """the coarse forms of some looks as files of their own, out of the file with all looks (itemlib.py)"""
    f = OUT / f"lib/{kind}.l1.sfm"
    if not f.exists():
        return {}
    b = f.read_bytes()
    n = struct.unpack_from("<I", b, 4)[0]
    head, at, got = json.loads(b[8:8 + n]), 8 + n, {}
    for m in head["meshes"]:
        size = 19 * m["v"] + 6 * m["i"]
        got.setdefault(m["name"], []).append((m, b[at:at + size]))
        at += size
    assert at == len(b), kind
    out = {}
    for name in {f"{kind}.v{v}.l1" for v in looks} & set(got):
        js = json.dumps({**head, "meshes": [m for m, _ in got[name]]}, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        out[name] = b[:4] + struct.pack("<I", len(js)) + js + b"".join(d for _, d in got[name])
    return out


def seen(s):
    """as in src/world/itemBuild.ts"""
    w, h, d = s
    return .12 * max(w, d) if h < .03 else max(h, .35 * w, .35 * d)


def small(folder, files, size):
    """copies for the first picture, in a folder 1k beside them (src/core/textures.ts knows it by that name); they are looked at for some seconds"""
    out, n = folder / "1k", 0
    out.mkdir(exist_ok=True)
    for f in files:
        t = out / f.name
        if not t.exists() or t.stat().st_mtime < max(f.stat().st_mtime, Path(__file__).stat().st_mtime):
            Image.open(f).resize((size, size), Image.LANCZOS).save(t.with_suffix(".tmp"), "WEBP", quality=75, alpha_quality=60, method=5, exact=True)
            t.with_suffix(".tmp").replace(t)
        n += t.stat().st_size
    print(f"{out}: {len(files)} pictures, {n / 1e6:.1f} MB instead of {sum(f.stat().st_size for f in files) / 1e6:.1f}")


def placed():
    return {tuple(map(int, f.stem.split("_"))): json.loads(f.read_text()) for f in sorted(Path(os.environ.get("ITEMS_PLACED") or REPO / "public/data/items").glob("*_*.json"))}


def start(x, z, tiles, cat):
    """What the first picture shows from there, as src/world/itemBuild.ts chooses it for any other place, with some metres to spare: {name: bytes}"""
    def near(size, X, Z):
        a, b = X // size * size, Z // size * size
        return math.hypot(max(0, a - x, x - a - size), max(0, b - z, z - b - size)) <= RING + SLACK
    out, looks = {}, collections.defaultdict(set)
    for (i, j), d in tiles.items():
        if not near(TILE, i * TILE, j * TILE):
            continue
        rows, names = [], {}
        for r in d["rows"]:
            k, X, Z = d["kinds"][r[0]], i * TILE + r[2], j * TILE + r[4]
            far = max(0, math.hypot(X - x, Z - z) - SLACK)
            if k not in cat or not near(64, X, Z) or seen(cat[k]["size"]) * r[6] < max(.05, GLANCE * far) or (len(r) > 9 and far > 30):
                continue
            look = r[1] if r[1] < cat[k]["looks"] else 0
            looks[k].add(look)
            rows.append([names.setdefault(k, len(names)), look, *r[2:]])
        out[f"rows/{i}_{j}.json"] = json.dumps({"kinds": list(names), "rows": rows}, separators=(",", ":")).encode()
    for k, l in looks.items():
        out |= cut(k, l)
    return out


def met(tiles, cat, ix):
    """For places where somebody may stand: the kinds whose coarse form is wanted there, whose far form is wanted within 64 m, and whose far form is wanted at all."""
    big = {k: max(c["size"]) >= .95 and c["size"][1] >= .03 for k, c in cat.items()}
    near, small, large = (collections.defaultdict(set) for _ in range(3))
    for (i, j), d in tiles.items():
        for r in d["rows"]:
            k = d["kinds"][r[0]]
            if k not in ix:
                continue
            s, a, b = seen(cat[k]["size"]), i * 4 + int(r[2] // 64), j * 4 + int(r[4] // 64)
            if s >= .05:
                near[a, b].add(ix[k])
            if len(r) < 10 and (big[k] or s >= .14):
                (large if big[k] else small)[(a >> 1, b >> 1) if big[k] else (a, b)].add(ix[k])
    rng, full = np.random.default_rng(1), sorted(t for t in tiles if len(tiles[t]["rows"]) > 300)
    M = np.zeros((3, PLACES, len(ix)), bool)
    for n in range(PLACES):
        i, j = full[rng.integers(len(full))]
        r = tiles[i, j]["rows"][rng.integers(len(tiles[i, j]["rows"]))]
        x, z = i * TILE + r[2] + rng.uniform(-8, 8), j * TILE + r[4] + rng.uniform(-8, 8)
        for m, cells, size, reach in ((0, near, 64, 45), (1, small, 64, 64), (1, large, 128, 64), (2, small, 64, 95), (2, large, 128, 330)):
            for a in range(int((x - reach) // size), int((x + reach) // size) + 1):
                for b in range(int((z - reach) // size), int((z + reach) // size) + 1):
                    if (a, b) in cells and math.hypot(max(0, a * size - x, x - (a + 1) * size), max(0, b * size - z, z - (b + 1) * size)) <= reach:
                        M[m, n, list(cells[a, b])] = True
    return M


def split(form, M, together, kinds):
    """{pack: kinds}. `M`: where they are wanted at first; `together`: the rows by which they are put together"""
    size = np.array([len(zlib.compress(f.read_bytes(), 6)) if (f := OUT / f"lib/{k}.{form}.sfm").exists() else 0 for k in kinds])
    some = np.flatnonzero((size > 0) & (size < ALONE[form]) & together.any(0))
    c = fcluster(linkage(pdist(together[:, some].T, "jaccard"), "ward"), GROUPS, "maxclust")
    name = {"l1": "near", "l2": "far"}[form]
    packs = {f"{name}_{n}": [kinds[i] for i in some[c == g]] for n, g in enumerate(np.unique(c)) if (c == g).sum() > 1}
    of = {kinds.index(k): n for n, l in packs.items() for k in l}
    whole = {n: sum(size[kinds.index(k)] for k in l) for n, l in packs.items()}
    files, kb = [], []
    for row in M:
        w = [i for i in np.flatnonzero(row) if size[i]]
        p, lone = {of[i] for i in w if i in of}, [i for i in w if i not in of]
        files.append((len(w), len(p) + len(lone)))
        kb.append((size[w].sum() / 1e3, (sum(whole[n] for n in p) + size[lone].sum()) / 1e3))
    print(f"{name}: {len(packs)} packs with {len(of)} kinds, {int((size > 0).sum()) - len(of)} by themselves; at a place (10, 50, 90 %) files",
          *np.percentile(files, [10, 50, 90], 0).T.round().astype(int).tolist(), "kB", *np.percentile(kb, [10, 50, 90], 0).T.round().astype(int).tolist())
    return packs


if __name__ == "__main__":
    cat = json.loads((OUT / "catalogue.json").read_text())
    kinds = sorted(cat)
    tiles = placed()
    M = met(tiles, cat, {k: i for i, k in enumerate(kinds)})
    near, far = split("l1", M[0], M[0], kinds), split("l2", M[1], np.concatenate([M[1], M[2]]), kinds)
    first = [start(x, z, tiles, cat) for x, z in STARTS]
    for a, l in zip(STARTS, first):
        print("start", a, len(l), "files", round(sum(len(zlib.compress(b, 6)) for b in l.values()) / 1e3), "kB")
    if "--dry" in sys.argv:
        sys.exit()
    for packs, form, key in ((near, "l1", "near"), (far, "l2", "far")):
        for n, l in packs.items():
            write(f"lib/{n}.{form}", lib(f"{k}.{form}" for k in l))
        of = {k: n for n, l in packs.items() for k in l}
        for k, e in cat.items():
            e.pop(key, None)
            if k in of:
                e[key] = of[k]
        for f in (OUT / "lib").glob(f"{key}*.{form}.sfm"):
            if f.name.split(".")[0] not in packs and f.name.split(".")[0] not in cat:
                f.unlink()
    labels, surf = sorted(OUT.glob("labels*.webp")), sorted((OUT / "surf").glob("*_[cdh].webp"))
    small(OUT, labels, 1024)
    small(OUT / "surf", surf, 256)
    write("first", {str(f.relative_to(OUT)): (f.parent / "1k" / f.name).read_bytes() for f in labels + surf})
    for n, l in enumerate(first):
        write(f"lib/start_{n}.l1", l)
    for name, js in (("packs", {"sheets": json.loads((OUT / "labels.json").read_text())["sheets"], "start": [{"x": x, "z": z, "pack": f"start_{n}"} for n, (x, z) in enumerate(STARTS)],
                                "kinds": {k: {a: e[a] for a in ("looks", "size", "near", "far") if a in e} | ({"bush": 1} if e["group"] == "scrub" and e["size"][1] > .4 else {}) for k, e in cat.items()}}), ("catalogue", cat)):
        t = OUT / f".{name}.tmp"
        t.write_text(json.dumps(js, separators=(",", ":")))
        os.replace(t, OUT / f"{name}.json")

"""The item library as the game reads it: small files, one per look for the fine models and one per kind for the coarse ones (docs/ITEMS.md).

  lib/<kind>.v<n>.l0.sfm      one look, fine: only for cells that the camera stands in or next to
  lib/<kind>.l1.sfm           all looks, coarse: 14 to about 45 m away
  lib/<kind>.l2.sfm           all looks, far: a few dozen triangles

  venv/bin/python blender/items/itemlib.py [--live]      split the packs of the staging folder (or of the game) into these files, and compare them
Little endian: "SFI1", uint32 jsonLength, JSON padded to 4 bytes {"step": metres, "meshes": [{name, material, v, i, min: [x,y,z], pal: [[layer, metal,
rough, u0, v0, su, sv], ..]}]}, then for each mesh v vertices and i triangles as planes of bytes, each a difference to the vertex (triangle) before it:
  position  6 planes: x y z low bytes, x y z high bytes       uint16, zigzag;  value * step + min
  normal    3 planes                                           int8
  uv        4 planes: u v low, u v high                        uint16, zigzag;  value * su + u0 of the vertex's palette entry
  tint      3 planes: g, r-g, b-g                              7 bits of sRGB
  ao, wear  2 planes                                           6 bits (wear: below 32 worn edge, above 32 dirt)
  palette   1 plane                                            entry of `pal`: surface layer, metal, roughness
  index     6 planes: a b c low bytes, a b c high bytes        uint16, zigzag
Written like this gzip halves it. Reader in the game: src/world/itemFile.ts.
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
import sfm  # noqa: E402

STEP = (1e-4, 2e-4, 1e-3)     # metres per step, fine, coarse and far; prints lie 0.4 mm in front of what they are on


def _wide(a):
    d = np.diff(a.astype(np.int64), axis=0, prepend=0) & 65535
    d = np.where(d > 32767, d - 65536, d)
    z = np.where(d < 0, -2 * d - 1, 2 * d)
    return (z & 255).astype(np.uint8).T.tobytes() + (z >> 8).astype(np.uint8).T.tobytes()


def _byte(a):
    return (np.diff(a.astype(np.int64), axis=0, prepend=0) & 255).astype(np.uint8).T.tobytes()


def pack(m, step):
    """-> header entry, bytes"""
    p, s, t, uv = m["position"].astype(float), m["isurf"], m["itint"].astype(int), m["uv"].astype(float)
    lo, nor = p.min(0), m["normal"][:, :3]
    nor = np.rint(nor * 127).astype(int) if nor.dtype.kind == "f" else nor
    pal, e = np.unique(s[:, :3], axis=0, return_inverse=True)
    e = e.ravel()
    assert len(pal) < 256, m["name"]
    q, rows = np.zeros((len(p), 2)), []
    for k, (l, metal, rough) in enumerate(pal.tolist()):
        w = e == k
        a, b = uv[w].min(0), uv[w].max(0)
        st = np.maximum((b - a) / 65535, 1 / 32768 if l > 200 else 1 / 8192)
        q[w] = np.rint((uv[w] - a) / st)
        rows.append([l, metal, rough, *(float(f"{x:.7g}") for x in (*a, *st))])
    pos = np.rint((p - lo) / step)
    # corners that have become the same
    key = np.column_stack([pos, nor, q, t, s[:, 3], e]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    f, idx = first[order], rank[inv.ravel()][m["index"].reshape(-1, 3)]
    idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
    assert len(f) < 65536 and pos.max() < 65536, m["name"]
    t, c = t[f], np.rint(t[f, :3] * 127 / 255).astype(int)
    fine = np.column_stack([np.rint(t[:, 3] * 63 / 255), s[f, 3] >> 2, e[f]])
    body = b"".join([_wide(pos[f]), _byte(nor[f]), _wide(q[f]), _byte(np.column_stack([c[:, 1], c[:, 0] - c[:, 1], c[:, 2] - c[:, 1]])), _byte(fine), _wide(idx)])
    return {"name": m["name"], "material": m["material"], "v": len(f), "i": len(idx), "min": [round(float(x), 5) for x in lo], "pal": rows}, body


def write(path, meshes, lod):
    big = max(float(np.ptp(m["position"], axis=0).max()) for m in meshes)
    step = max(STEP[lod], big / 65000)
    done = [pack(m, step) for m in meshes]
    js = json.dumps({"step": step, "meshes": [h for h, _ in done]}, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    b = b"SFI1" + struct.pack("<I", len(js)) + js + b"".join(b for _, b in done)
    path = Path(path)
    if not path.exists() or path.read_bytes() != b:
        tmp = path.with_name(path.name + ".new")
        tmp.write_bytes(b)
        os.replace(tmp, path)
    return len(b)


def read(path):
    """as sfm.read gives them"""
    raw = Path(path).read_bytes()
    assert raw[:4] == b"SFI1", path
    n = struct.unpack_from("<I", raw, 4)[0]
    js, at, out = json.loads(raw[8:8 + n]), 8 + n, []

    def planes(count, k):
        nonlocal at
        a = np.frombuffer(raw, np.uint8, count * k, at).reshape(k, count).T
        at += count * k
        return a

    def wide(count, k):
        a = planes(count, 2 * k).astype(np.int64)
        z = a[:, :k] | a[:, k:] << 8
        return np.cumsum(np.where(z & 1, -((z + 1) >> 1), z >> 1), 0) & 65535

    def byte(count, k):
        return np.cumsum(planes(count, k).astype(np.int64), 0) & 255

    for m in js["meshes"]:
        v = m["v"]
        pos, nor, q, c, f, idx = wide(v, 3), byte(v, 3), wide(v, 2), byte(v, 3), byte(v, 3), wide(m["i"], 3)
        pal = np.array(m["pal"], float)
        e = f[:, 2]
        g = np.column_stack([c[:, 0] + c[:, 1], c[:, 0], c[:, 0] + c[:, 2]]) & 255
        ao = f[:, 0]
        out.append({"name": m["name"], "material": m["material"],
                    "position": (pos * js["step"] + np.array(m["min"])).astype(np.float32),
                    "normal": np.column_stack([nor, np.zeros(v)]).astype(np.uint8).view(np.int8),
                    "uv": (q * pal[e, 5:7] + pal[e, 3:5]).astype(np.float32),
                    "itint": np.column_stack([g << 1 | g >> 6, ao << 2 | ao >> 4]).astype(np.uint8),
                    "isurf": np.column_stack([pal[e, :3], f[:, 1] << 2]).astype(np.uint8),
                    "index": idx.astype(np.uint32)})
    assert at == len(raw), path
    return out


def split(lib, meshes, part=False):
    """every mesh of the library -> the small files; what is no longer in it goes (not if it is only a part of the library). -> bytes, files"""
    files = {}
    for m in meshes:
        kind, look, lod = m["name"].rsplit(".", 2)
        files.setdefault(f"{kind}.{look}.l0.sfm" if lod == "l0" else f"{kind}.{lod}.sfm", []).append(m)
    for f in lib.glob("*.l[012].sfm"):
        if f.name not in files and not part:
            f.unlink()
    return sum(write(lib / f, ms, int(f[-5])) for f, ms in files.items()), len(files)


def compare(lib, meshes):
    """the small files against the meshes they were made of -> list of complaints"""
    bad, held = [], {}
    for m in meshes:
        kind, look, lod = m["name"].rsplit(".", 2)
        f = lib / (f"{kind}.{look}.l0.sfm" if lod == "l0" else f"{kind}.{lod}.sfm")
        if f not in held:
            held.clear()
            held[f] = {(q["name"], q["material"]): q for q in read(f)}
        q = held[f].get((m["name"], m["material"]))
        if q is None:
            bad.append(f"{f.name}: no {m['name']} {m['material']}")
            continue
        a, b = m["index"].reshape(-1), q["index"].reshape(-1)
        if len(a) != len(b):        # triangles that have shrunk to a line
            if len(b) < len(a) * (.97 if lod != "l2" else .85):
                bad.append(f"{m['name']} {m['material']}: {len(a) // 3} triangles have become {len(b) // 3}")
            continue
        far = {k: np.abs(m[k][a].astype(float) - q[k][b]).max() for k in ("position", "normal", "uv", "itint", "isurf")}
        lim = {"position": STEP[int(lod[1])] * 1.25, "normal": 0, "uv": 4e-4, "itint": 2.6, "isurf": 3}
        lim["position"] = max(lim["position"], np.ptp(m["position"], axis=0).max() / 30000, 2.5e-4)
        bad += [f"{m['name']} {m['material']}: {k} is off by {far[k]:.3g}" for k in far if far[k] > lim[k]]
    return bad


if __name__ == "__main__":
    A = REPO / "public/assets/items" if "--live" in sys.argv else Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
    cat = json.loads((A / "catalogue.json").read_text())
    every = [m for pk in sorted({c["pack"] for c in cat.values()}) for m in sfm.read(A / f"lib/{pk}.sfm") if m["name"].rsplit(".", 2)[0] in cat]
    n, k = split(A / "lib", every)
    bad = compare(A / "lib", every)
    print(f"{k} files, {n / 1e6:.1f} MB")
    print("\n".join(bad[:40]) or "the same as the packs")
    sys.exit(bool(bad))

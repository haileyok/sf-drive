"""trees_seams.py <file.glb>... [--out folder] [--least .001]
trees_seams.py --list <folder>/trees.<hash>.json --to <folder>: where the bark of two limbs meets, both sides sway as one.
Each limb has its own phase in the wind (blue of the vertex colours) and its own share of it (red). A trunk and its limbs are one skin, but its corners are double where one limb's
picture of the bark ends and the next one's begins, and the two halves of such a corner went different ways: a gap of up to some millimetres opened and closed, and one saw the sky
through it. Here all corners at one place get the same red and blue: the mean share, the phase of the thicker limb. Same triangles, same size of file.
trees_publish.py does it for every new look; --list does it for all looks of a list that is there: new files under new names, and a new list, whose name goes into TREE_FILES.
Without --out it only says how wide the gaps get: file, widest gap, how many corners open by more than `--least` metres. The first form alone counts: the others begin at 45 m."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import meshoptimizer as mo
import glbpack
from glbpack import EXT

WIND = float(np.hypot(.09, .03))                                      # metres at the crown's edge: Props in src/world/props.ts


def column(J, B, i):
    e = J["bufferViews"][J["accessors"][i]["bufferView"]]["extensions"][EXT]
    q = np.asarray(mo.decode_vertex_buffer(e["count"], e["byteStride"], B[e["byteOffset"]:e["byteOffset"] + e["byteLength"]]))
    return np.ascontiguousarray(q).view(np.uint8).reshape(e["count"], e["byteStride"]).copy()


def barks(J):
    """primitives of bark, with their nodes"""
    for n in J["nodes"]:
        if "mesh" in n:
            for p in J["meshes"][n["mesh"]]["primitives"]:
                if J["materials"][p["material"]]["name"].startswith("bark_") and "COLOR_0" in p["attributes"]:
                    yield n, p


def places(q):
    v = q.view(np.int16)[:, :3]
    _, at = np.unique(v, axis=0, return_inverse=True)
    return at.ravel()


def gaps(c, at):
    """how far apart the corners of one place get at the worst moment, in metres, per place"""
    t = np.linspace(0, 200, 700)[:, None]
    r, b = c[:, 0] / 255, c[:, 2] / 255
    n = at.max() + 1
    lo, hi = np.full(n, 9), np.full(n, -9)
    twice = np.bincount(at, minlength=n)[at] > 1
    k = np.flatnonzero(twice)
    out = np.zeros(n)
    for s in np.array_split(t, 14):
        d = r[k] * (.55 + .45 * np.sin(s * 1.1) + .25 * np.sin(s * 2.3 + b[k] * 6.28))
        for row in d:
            lo, hi = np.full(n, 9.), np.full(n, -9.)
            np.minimum.at(lo, at[k], row); np.maximum.at(hi, at[k], row)
            out = np.maximum(out, hi - lo)
    return np.maximum(out, 0) * WIND


def one(c, at):
    """the same red and blue for all corners of a place"""
    n = at.max() + 1; m = np.bincount(at, minlength=n)
    r = np.round(np.bincount(at, c[:, 0].astype(float)) / m).astype(np.uint8)
    o = np.lexsort((c[:, 2], c[:, 0], at)); first = np.r_[True, at[o][1:] != at[o][:-1]]          # the thicker limb is the one that sways less
    b = np.empty(n, np.uint8); b[at[o][first]] = c[o[first], 2]
    k = m[at] > 1
    c = c.copy(); c[k, 0], c[k, 2] = r[at][k], b[at][k]
    return c


def mend(data):
    """-> the bytes with every seam closed, or the same bytes if there is none"""
    J, B = glbpack.split(data)
    fresh = {}
    for n, p in barks(J):
        a = p["attributes"]; at = places(column(J, B, a["POSITION"])); c = column(J, B, a["COLOR_0"]); q = one(c, at)
        if (q != c).any():
            fresh[a["COLOR_0"]] = q
    if not fresh:
        return data
    V, A, out, used = J["bufferViews"], J["accessors"], bytearray(), {}
    for i, a in enumerate(A):
        e = V[a["bufferView"]]["extensions"][EXT]
        b = mo.encode_vertex_buffer(fresh[i], len(fresh[i]), fresh[i].shape[1]) if i in fresh else B[e["byteOffset"]:e["byteOffset"] + e["byteLength"]]
        out += b"\0" * (-len(out) % 4)
        used[a["bufferView"]] = (len(out), len(b)); out.extend(b)
    assert len(used) == len(V), "a view that several accessors read"
    for i, (o, n) in used.items():
        V[i]["extensions"][EXT].update(byteOffset=o, byteLength=n)
    out += b"\0" * (-len(out) % 4)
    J["buffers"][0]["byteLength"] = len(out)
    return glbpack.join(J, bytes(out))


def say(data):
    """-> the widest gap in metres, how many places open by more than LEAST"""
    J, B = glbpack.split(data); w, k = 0., 0
    for n, p in barks(J):
        a = p["attributes"]; q = column(J, B, a["POSITION"]); at = places(q); g = gaps(column(J, B, a["COLOR_0"]), at)
        w, k = max(w, float(g.max())), k + int((g > LEAST).sum())
    return w, k


if __name__ == "__main__":
    args = sys.argv[1:]
    out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else None
    if "--list" in args:
        from trees_publish import lay
        f, to = Path(args[args.index("--list") + 1]), Path(args[args.index("--to") + 1])
        d, new = json.loads(f.read_text()), {}
        for e in d["kinds"].values():
            if "near" in e:
                if e["near"] not in new:
                    b = (f.parent / e["near"]).read_bytes(); q = mend(b)
                    new[e["near"]] = e["near"] if q == b else lay(q, to, re.sub(r"\.[0-9a-f]{8}(?=\.glb$)", "", e["near"]))
                e["near"] = new[e["near"]]
        print(sum(a != b for a, b in new.items()), "of", len(new), "files are new")
        print(f'TREE_FILES = "{lay(json.dumps(d, separators=(",", ":")).encode(), to, "trees.json")}"')
        sys.exit()
    LEAST = float(args.pop(args.index("--least") + 1)) if "--least" in args else .001
    for f in [Path(a) for a in args if not a.startswith("--")]:
        d = f.read_bytes(); w, k = say(d)
        line = f"{f.name} widest {w * 1e3:.1f} mm, {k} places over {LEAST * 1e3:g} mm"
        if out:
            q = mend(d); w2, k2 = say(q); (out / f.name).write_bytes(q)
            line += f" -> {w2 * 1e3:.1f} mm, {k2}; {len(d)} -> {len(q)} bytes"
        print(line, flush=True)

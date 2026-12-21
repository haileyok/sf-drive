"""All hulls as one mesh with one material: python atlas.py <folder with manifest.json>   (plain Python with Pillow, numpy and meshoptimizer, no Blender)

Far off every landmark is drawn as its hull, a dozen of them in most pictures. One material each meant a dozen times 40 millionths of a second of script for things
some hundred pixels large. This lays their pictures into one sheet for colour, normal, orm and glow, puts the hulls where they stand in the city, one after the
other in one index list, and writes `hulls` into the manifest: the file, and for each building its first index, its number of indices and its box in the world.
src/world/landmarks.ts draws from that list what is far, in sight and not hidden. Run it after publish()."""
import json, os, struct, sys
from math import cos, sin
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "props"))
import glbpack as G

# side of a cell in texels, some 3 per metre where the hull takes over. What isn't here has no picture of its own and gets a patch of one colour.
SIZE = dict(city_hall=1024, ferry_building=768, grace_cathedral=768, st_marys_cathedral=640, palace_hotel=640, flood_building=640,
            war_memorial_opera_house=640, davies_symphony_hall=640, old_mint=512, sfmoma=512, castro_theatre=384, coit_tower=384, hallidie_building=384, emporium_dome=256,
            painted_ladies=512, peace_pagoda=384, dewey_monument=256, veterans_building=640, sentinel_building=384, asian_art_museum=640, bill_graham=640, hyatt_regency=640, mission_dolores=512, fairmont=640)
# towers of 200 to 300 m, and the St. Francis with its thousand rooms: at night all that is to be seen of them is their windows, and rows of those have to be told apart from 800 m, where a pixel is 0.8 m high
SIZE |= dict.fromkeys(("transamerica_pyramid", "salesforce_tower", "555_california", "101_california", "millennium_tower", "181_fremont", "st_francis"), 1024)
WIDE, EDGE = 4096, 8
SHEET, FIRST = "hulls_far_windows", "hulls_first_windows"
MAPS = dict(color=(1, 75), normal=(2, 82), orm=(4, 80), glow=(1, 74))   # how much smaller than the colour, and webp quality
LESS, OFF = 4, 1.0      # for the first picture: every sheet once more in a quarter of its size, and hulls that are up to 1 m off
# windows whose light comes out whiter in the bake than through the rooms of the near form, measured in the game at t=21 just outside of `to`
WARM = {"embarcadero_": (.985, .95, .885), "st_francis": (.97, .92, .83), "hyatt_regency": (.99, .98, .96)}
FLAT = dict(color=(255, 255, 255), normal=(128, 128, 255), orm=(255, 204, 0), glow=(0, 0, 0))
GLOW = .75 / .3                                                         # landmarks.ts: lamps burn at 0.75, windows at 0.3 of their strength


def lay(cells):
    """skyline packing, the highest first: name -> x, y; and the height it takes"""
    sky, out = [(0, WIDE, 0)], {}   # x, width, height
    for n, (w, h) in sorted(cells.items(), key=lambda q: (-q[1][1], -q[1][0], q[0])):
        best = None
        for i, (x, _, _) in enumerate(sky):
            if x + w > WIDE:
                continue
            y = max(s[2] for s in sky if s[0] < x + w and s[0] + s[1] > x)
            if best is None or (y, x) < best:
                best = (y, x)
        y, x = best
        out[n] = (x, y)
        new = [(x, w, y + h)]
        for a, b, c in sky:
            if a < x:
                new.append((a, min(b, x - a), c))
            if a + b > x + w:
                q = max(a, x + w)
                new.append((q, a + b - q, c))
        sky = sorted(new)
    return out, -(-max(s[2] for s in sky) // 64) * 64


def spread(im, used, less):
    """texels out of use get the mean of what is in use near them: down to half the size again and again, and back up"""
    h, w = used.shape[0] // less, used.shape[1] // less
    k = used[:h * less, :w * less].reshape(h, less, w, less).mean((1, 3))[..., None]
    k = np.where(k > .5, 1.0, 0.0)
    levels = [(im * k, k)]
    while min(levels[-1][1].shape[:2]) > 1:
        a, b = levels[-1]
        a, b = (np.pad(q, ((0, q.shape[0] % 2), (0, q.shape[1] % 2), (0, 0))) for q in (a, b))
        s = lambda q: q[::2, ::2] + q[1::2, ::2] + q[::2, 1::2] + q[1::2, 1::2]
        levels.append((s(a), s(b)))
    a, b = levels[-1]
    full = a / np.maximum(b, 1e-9)
    for a, b in levels[-2::-1]:
        up = full.repeat(2, 0).repeat(2, 1)[:b.shape[0], :b.shape[1]]
        full = np.where(b > 0, a / np.maximum(b, 1e-9), up)
    return full.round().clip(0, 255).astype(np.uint8)


def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def coarser(parts, rows):
    """the same buildings one after the other with fewer triangles"""
    P, I = parts[0], parts[5]
    out, new, n = [], [], 0
    for r in rows:
        q = I[r["first"]:r["first"] + r["count"]]
        u, k = np.unique(q, return_inverse=True)
        p = P[u] - P[u].mean(0)                 # near zero floats are finer
        o = np.empty(len(q), np.uint32)
        c = G.mo.simplify(o, k.astype(np.uint32), p.astype(np.float32), len(q), len(u), target_index_count=0, target_error=OFF, options=G.mo.SIMPLIFY_ERROR_ABSOLUTE | G.mo.SIMPLIFY_PRUNE)
        o = u[o[:c]]
        new.append({**r, "first": n, "count": int(c)})
        out.append(o)
        n += c
    u, k = np.unique(np.concatenate(out), return_inverse=True)
    order = np.full(len(u), len(k))             # corners in the order of their first use, as the packer likes them
    np.minimum.at(order, k, np.arange(len(k)))
    rank = np.argsort(np.argsort(order, kind="stable"), kind="stable")
    u = u[np.argsort(order, kind="stable")]
    return [a[u] for a in parts[:5]] + [rank[k].astype(np.uint32)], new


def pack(slot, arrays, grid, bits):
    """one mesh with one material as a packed GLB; places in steps of 1 / grid metres, normals in octahedra of so many bits: what nobody sees takes room"""
    arrays = [(arrays[0] * grid).round() / grid, G.oct_encode(arrays[1].astype(float), bits), *arrays[2:]]
    blob, V, A = b"", [], []
    for a, (t, k) in zip(arrays, (("VEC3", 5126), ("VEC3", 5122), ("VEC2", 5126), ("VEC2", 5126), ("VEC4", 5123), ("SCALAR", 5125))):
        V.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, **({"byteStride": 8} if k == 5122 else {})))
        A.append(dict(bufferView=len(V) - 1, componentType=k, count=len(a), type=t, **({"normalized": True} if k in (5122, 5123) else {})))
        blob += a.tobytes()
    A[0].update(min=arrays[0].min(0).tolist(), max=arrays[0].max(0).tolist())
    J = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="landmark hulls")], buffers=[dict(byteLength=len(blob))], bufferViews=V, accessors=A, materials=[dict(name=slot)],
             meshes=[dict(name="landmark hulls", primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2, TEXCOORD_1=3, COLOR_0=4), indices=5, material=0)])])
    was = G.mo.optimize_vertex_cache
    G.mo.optimize_vertex_cache = lambda out, idx, *_: out.__setitem__(slice(None), idx)  # the buildings stay one after the other
    try:
        return G.pack(G.join(J, blob), [1])
    finally:
        G.mo.optimize_vertex_cache = was


def main(folder):
    f = folder / "manifest.json"
    d = json.loads(f.read_text())
    sheets, slots = d["sheets"], {}
    for e in d["kinds"].values():
        for s in e["lods"][-1]["slots"]:
            slots[s] = {**sheets[s], **({**sheets[s]["later"]} if "later" in sheets[s] else {})}   # the large maps of the towers
            if "later" in sheets[s] and "glow" in slots[s]:
                slots[s]["glow"] = dict(map=sheets[s]["later"]["glow"], strength=sheets[s]["glow"]["strength"])
    cells = {}
    for s in slots:
        base = s.replace("_far_windows", "")
        w = SIZE.get(base) or (768 if s.endswith("_far_windows") else 0)
        if s == "salesforce_tower_crown_glow":
            cells[s] = (512 + 2 * EDGE, 128 + 2 * EDGE)
        else:
            cells[s] = (w, w) if w else (32, 32)
    at, high = lay(cells)
    # ---- the mesh
    P, N, U, S, C, I, rows, n0, i0 = [], [], [], [], [], [], [], 0, 0
    for name, e in d["kinds"].items():
        J, B = G.split((folder / e["glb"]).read_bytes())
        c, s = cos(e["heading"]), sin(e["heading"])
        first, lo, hi = i0, np.full(3, np.inf), np.full(3, -np.inf)
        node = next(q for q in J["nodes"] if "mesh" in q)
        assert not any(k in node for k in ("matrix", "translation", "rotation", "scale")), name
        for p in J["meshes"][node["mesh"]]["primitives"]:
            m = J["materials"][p["material"]]["name"]
            g = {k: G.unpack(J, B, i).astype(np.float64) for k, i in p["attributes"].items()}
            for k, i in p["attributes"].items():
                a = J["accessors"][i]
                if a.get("normalized"):
                    g[k] /= {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[a["componentType"]]
            x, y, z = g["POSITION"].T
            # the page turns a file's x round (glb.ts), in the file it has to be the other way
            turn = lambda x, z: (-x * c + z * s, x * s + z * c)
            wx, wz = turn(x, z)
            w = np.stack([e["x"] + wx, e["base_y"] + y, e["z"] + wz], 1)
            nx, ny, nz = g["NORMAL"].T
            kx, kz = turn(nx, nz)
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
            P.append(w * (-1, 1, 1)), N.append(np.stack([-kx, ny, kz], 1))
            (cx, cy), (cw, ch) = at[m], cells[m]
            if cw == 32:
                uv = np.full((len(x), 2), 0.0) + [(cx + 16) / WIDE, (cy + 16) / high]
            else:
                t = g["TEXCOORD_0"]
                assert t.min() > -.02 and t.max() < 1.02, (m, t.min(), t.max())
                uv = (np.clip(t, 0, 1) * [cw - 2 * EDGE, ch - 2 * EDGE] + [cx + EDGE, cy + EDGE]) / [WIDE, high]
            U.append(uv)
            glow = slots[m].get("glow", {}).get("strength", 1) * (GLOW if m.endswith("_glow") else 1)
            S.append(np.stack([np.full(len(x), -float(glow)), np.zeros(len(x))], 1))      # below zero: landmarkWear.ts takes it for the strength of the glow
            col = g["COLOR_0"][:, :3]
            C.append(np.concatenate([col, np.ones((len(col), 1))], 1))
            q = G.unpack(J, B, p["indices"]).ravel().astype(np.uint32)
            o = np.empty_like(q)
            G.mo.optimize_vertex_cache(o, q, len(q), len(x))
            I.append(o + n0)
            n0 += len(x)
            i0 += len(q)
        rows.append(dict(name=name, first=first, count=i0 - first, box=[round(float(v), 2) for v in (*lo, *hi)]))
    # ---- what of the sheets is in use; the rest takes the colours next to it, or the small versions of the sheets would be dark along every edge
    im = Image.new("L", (WIDE, high))
    dr = ImageDraw.Draw(im)
    uv, tri = np.concatenate(U) * [WIDE, high], np.concatenate(I).reshape(-1, 3)
    for q in uv[tri].round(1).tolist():
        dr.polygon([tuple(p) for p in q], fill=255, outline=255)
    for m, (x, y) in at.items():                # one colour all over: every corner lies in its middle, and one texel would be lost in the smaller sheets
        if cells[m][0] == 32:
            dr.rectangle([x, y, x + 31, y + 31], fill=255)
    used = np.asarray(im) > 0
    pic = lambda p, mode="RGB": Image.open(folder / p).convert(mode)
    done = []                                   # all files change over together at the end: a new mesh doesn't fit an old sheet
    for kind, (less, q) in MAPS.items():
        im = np.empty((high // less, WIDE // less, 3), np.uint8)
        im[:] = FLAT[kind]
        for s, m in slots.items():
            (x, y), (w, h), v = at[s], cells[s], m.get(kind)
            v = v.get("map") or v.get("color") if isinstance(v, dict) else v
            X, Y, W_, H_ = x // less, y // less, w // less, h // less
            if v is None and kind == "orm":
                v = "#%02x%02x%02x" % (255, round(m.get("roughness", .8) * 255), round(m.get("metallic", 0) * 255))
            if v is None:
                continue
            if v.startswith("#"):
                im[Y:Y + H_, X:X + W_] = rgb(v)
            elif w == 32:                       # tiled stone: its mean will do from 350 m on
                im[Y:Y + H_, X:X + W_] = np.asarray(pic(v)).reshape(-1, 3).mean(0).round() if kind != "normal" else FLAT["normal"]
            else:
                b = EDGE // less
                t = np.asarray(pic(v).resize((W_ - 2 * b, H_ - 2 * b), Image.LANCZOS))
                if kind == "glow":
                    t = (t * next((np.array(c) for n, c in WARM.items() if s.startswith(n)), 1.0)).round().astype(np.uint8)
                im[Y:Y + H_, X:X + W_] = np.pad(t, ((b, b), (b, b), (0, 0)), mode="edge")
        im = spread(im, used, less)
        p = folder / f"tex/hulls_{kind[0] if kind != 'orm' else 'm'}.webp"
        Image.fromarray(im).save(p.with_suffix(".tmp"), "WEBP", quality=q, method=6, use_sharp_yuv=True)
        done.append((p.with_suffix(".tmp"), p))
        print(p.name, im.shape[1], "x", im.shape[0], p.with_suffix(".tmp").stat().st_size // 1000, "kB")
        small = Image.fromarray(im).resize((im.shape[1] // LESS, im.shape[0] // LESS), Image.BOX)
        p = p.with_name(p.name.replace("hulls_", "hulls_first_"))
        small.save(p.with_suffix(".tmp"), "WEBP", quality=q - 4, method=6, use_sharp_yuv=True)
        done.append((p.with_suffix(".tmp"), p))
        print(p.name, *small.size, p.with_suffix(".tmp").stat().st_size // 1000, "kB")
    parts = [np.concatenate(P).astype(np.float32), np.concatenate(N).astype(np.float32), np.concatenate(U).astype(np.float32), np.concatenate(S).astype(np.float32),
             (np.concatenate(C) * 65535).round().astype(np.uint16), np.concatenate(I).astype(np.uint32)]

    def write(name, slot, parts, rows, *fine):
        packed = pack(slot, parts, *fine)
        t = folder / f"{name}.tmp"
        t.write_bytes(packed)
        done.append((t, folder / f"{name}.glb"))
        n = len(parts[5]) // 3
        print(f"{name}.glb", len(parts[0]), "corners", n, "triangles", len(packed) // 1000, "kB,", len(rows), "buildings")
        return dict(glb=f"{name}.glb", lods=[dict(node="landmark hulls", tris=n, slots=[slot])], rows=rows)
    d["hulls"] = {**write("hulls", SHEET, parts, rows, 128, 11), "first": write("hulls_first", FIRST, *coarser(parts, rows), 16, 8)}
    for s, k in ((SHEET, "hulls"), (FIRST, "hulls_first")):
        sheets[s] = dict(color=f"tex/{k}_c.webp", normal=f"tex/{k}_n.webp", orm=f"tex/{k}_m.webp", glow=dict(map=f"tex/{k}_g.webp", strength=1))
    f.with_suffix(".tmp").write_text(json.dumps(d, separators=(",", ":")))
    for a, b in [*done, (f.with_suffix(".tmp"), f)]:
        os.replace(a, b)


if __name__ == "__main__":
    import fcntl
    root = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive"))
    with open(root / "work/props/landmarks/manifest.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        main(Path(sys.argv[1]))

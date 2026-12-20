"""A car under its cover, from the scan "Covered Car" by Poly Haven (CC0): python cover.py <raw/ph/covered_car> <folder of the built cars> [--textures <folder>]
Makes further looks of three bodies, stretched to their length, in other colours of cloth."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from panels import _f, _simp, _u, compact

LOOKS = {"boxy2": (4.62, (.70, .72, .75)), "city2": (4.06, (.80, .66, .47))}  # length, colour of the cloth; only the rarer bodies: every look is as likely as the others
KIND = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}


def read(folder):
    J = json.loads((folder / "covered_car_2k.gltf").read_text())
    B = (folder / J["buffers"][0]["uri"]).read_bytes()

    def acc(i):
        a = J["accessors"][i]; b = J["bufferViews"][a["bufferView"]]; n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(B, KIND[a["componentType"]], a["count"] * n, b.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, n)
    cloth, wheels = None, []
    for nd in J["nodes"]:
        p = J["meshes"][nd["mesh"]]["primitives"][0]
        v, n, q = (acc(p["attributes"][k]).astype(float) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        f = acc(p["indices"]).reshape(-1, 3).astype(int)
        v = v + nd.get("translation", (0, 0, 0))
        g = (np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), f, np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1), np.stack([q[:, 0], 1 - q[:, 1]], 1))
        if "wheel" in nd["name"]:
            wheels.append(g)
        else:
            cloth = g
    return cloth, wheels


def join(l):
    o = np.cumsum([0] + [len(x[0]) for x in l])
    return tuple(np.concatenate([x[i] + (o[k] if i == 1 else 0) for k, x in enumerate(l)]) for i in range(4))


def fewer(v, f, n, q, err, nw=.05, uw=.4):
    """like panels.simplify, with the texture as a third thing to keep: seams stay seams"""
    idx, dst = np.ascontiguousarray(f, np.uint32).ravel(), np.zeros(f.size, np.uint32)
    P, A = np.ascontiguousarray(v, np.float32), np.ascontiguousarray(np.c_[n, q], np.float32)
    ext = float(np.ptp(v, 0).max())
    w = np.array([nw / ext] * 3 + [uw / ext] * 2, np.float32)
    k = _simp(dst.ctypes.data_as(_u), idx.ctypes.data_as(_u), len(idx), P.ctypes.data_as(_f), len(P), 12, A.ctypes.data_as(_f), 20, w.ctypes.data_as(_f), 5, None, 0, err / ext, 0, None)
    v, f, n, q = compact(v, dst[:k].reshape(-1, 3).astype(np.int64), n, q)
    return v, f, n, q


def textures(src, out, cloth):
    """the cloth as a neutral one that takes a colour, with the stains of the scan; the wheels as they are"""
    P = lambda k: Image.open(src / f"textures/covered_car_{k}_2k.jpg").convert("RGB")
    c = P("diff"); S = c.size[0]
    im = Image.new("L", (S, S)); d = ImageDraw.Draw(im)
    q = np.stack([cloth[3][:, 0] * S, (1 - cloth[3][:, 1]) * S], 1)
    for t in cloth[1]:
        d.polygon([tuple(x) for x in q[t]], fill=255, outline=255)
    m = np.asarray(im.filter(ImageFilter.MaxFilter(7)), float)[..., None] / 255
    a = (np.asarray(c, float) / 255) ** 2.2
    L = a @ [.2126, .7152, .0722]
    r = L / np.median(L[m[..., 0] > .5])
    soft = np.clip(.40 * r ** .62, 0, .8)[..., None]
    hue = a / np.maximum(L, 1e-4)[..., None]; hue /= np.median(hue[m[..., 0] > .5], 0)
    a = a * (1 - m) + soft * hue ** .55 * m
    save = lambda x, k: x.save(out / f"car_cover_{k}.png")
    save(Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)), "c")
    save(P("nor_gl").resize((1024, 1024), Image.LANCZOS), "n"); save(P("arm").resize((1024, 1024), Image.LANCZOS), "orm")


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    cloth, wheels = read(src)
    if "--textures" in sys.argv:
        textures(src, Path(sys.argv[sys.argv.index("--textures") + 1]), cloth)
    lo, hi = cloth[0].min(0), cloth[0].max(0)
    print("cloth", len(cloth[1]), "triangles", lo.round(3), hi.round(3))
    for name, (length, tint) in LOOKS.items():
        k = length / (hi[1] - lo[1])
        for lod in (0, 1, 2):
            parts = [cloth] + [w for w in wheels]
            ref = np.concatenate([p[0] for p in parts[:1]])
            y0, x0 = ref[:, 1].min(), (ref[:, 0].min() + ref[:, 0].max()) / 2
            made = []
            for i, (v, f, n, q) in enumerate(parts):
                v = (v - [x0, y0, 0]) * [1, k, 1]
                n = n / [1, k, 1]; n /= np.linalg.norm(n, axis=1, keepdims=True)
                if lod:
                    v, f, n, q = fewer(v, f, n, q, (0, .010, .05)[lod] * (1 if i == 0 else .6), *((.05, .4) if lod == 1 else (.02, .08)))
                made.append((v, f, n, q))
            v, f, n, q = join(made)
            c = np.ones((len(v), 3)) * tint
            c[len(made[0][0]):] = 1
            np.savez(out / f"{name}{f'.l{lod}' if lod else ''}.npz", **{f"car_cover|{a}": b for a, b in zip("vfnqc", (v.astype(np.float32), f, n.astype(np.float32), q.astype(np.float32), c.astype(np.float32)))})
        (out / f"{name}.json").write_text(json.dumps(dict(body=name[:-1], length=length, look=dict(dirt=0, cover=name))))
        print(name, len(f))

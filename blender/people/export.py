"""The files of the crowd as docs/PEOPLE.md says, out of the baked people:  py export.py <folder> <name> ...
Copies the moves that lie in the folder (moves.json) into people.json. Pictures and files first, people.json last."""
import hashlib, io, json, os, sys
import numpy as np
from PIL import Image
from bake import enough
from looks import LOOKS, TYPES
from mh import WORK
import weave

D = np.dtype([("p", "<u2", 3), ("n", "u1", 2), ("uv", "<u2", 2), ("b", "<u4")])


def corners(v, n, u, part, W, one=False):
    q = np.zeros(len(v), D); q["p"] = np.clip(np.rint((v + [1.1, .1, 1.1]) / 2.2 * 65535), 0, 65535); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); s = np.abs(n).sum(1); p = np.stack([n[:, 0], n[:, 2]], 1) / s[:, None]; low = n[:, 1] < 0; f = (1 - np.abs(p[:, ::-1])) * np.where(p >= 0, 1, -1); p = np.where(low[:, None], f, p); q["n"] = np.clip(np.rint((p * .5 + .5) * 255), 0, 255); q["uv"] = np.clip(np.rint(u * 65535), 0, 65535); b, w = enough(v, None, W)
    if one: w[:] = [127, 0, 0]
    b = np.where(w > 0, b, 0); w[:, 0] = 127 - w[:, 1] - w[:, 2]; b[:, 0] = np.argmax(W, 1); q["b"] = b[:, 0] | b[:, 1] << 5 | b[:, 2] << 10 | part << 15 | w[:, 1] << 19 | w[:, 2] << 26; return q


def tidy(v, f, *more):
    """triangles in an order the card likes, corners in the order they are used; none without area"""
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1); f = f[a > 1e-9]; c = v[f].mean(1); g = np.floor((c - c.min(0)) / .06).astype(int); f = f[np.lexsort((c[:, 1], g[:, 0], g[:, 2], g[:, 1]))]; u, i = np.unique(f.ravel(), return_index=True); o = u[np.argsort(i)]; to = np.zeros(len(v), int); to[o] = np.arange(len(o)); return (v[o], to[f], *(m[o] for m in more))


def put(folder, name, ext, data): h = hashlib.sha256(data).hexdigest()[:10]; n = f"{name}.{h}.{ext}"; open(os.path.join(folder, n), "wb").write(data); return n


def srgb(x): return np.where(x < .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def webp(a, q):
    b = io.BytesIO(); a = np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8); Image.fromarray(a).convert("RGB").save(b, "WEBP", quality=q, method=6); return b.getvalue()


def half(a): h, w = a.shape[:2]; return a.reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3)).reshape((h // 2, w // 2) + a.shape[2:])


def pictures(z, k, folder, name):
    c, t, b, h = (z[f"{n}{k}"] for n in ("colour", "tint", "bump", "hollow")); b, h = (b, h) if k == 0 else (half(b), half(h)); return dict(colour=put(folder, name + "_c", "webp", webp(srgb(c), 84)), tint=put(folder, name + "_t", "webp", webp(t, 70)), bump=put(folder, name + "_b", "webp", webp(b, 88)), hollow=put(folder, name + "_h", "webp", webp(h, 78)))


def threads(folder, before=""):
    """the pictures of the kinds of cloth: slope of the threads, and how much rougher"""
    return {k: dict(zip(("slope", "rough"), (before + put(folder, "cloth_" + k, "webp", webp(a, 90)), before + put(folder, "cloth_" + k + "_r", "webp", webp(r, 80))))) for k, (a, r) in ((k, weave.pictures(k)) for k in weave.KINDS)}


def cloths(L):
    """the kind of cloth of each part: what is worn outermost there"""
    c = {{2: "top", 3: "jacket", 4: "legs"}[g.get("part", 4 if g["cut"] == "trousers" else 2)]: weave.OF[g["cloth"]] for g in L["wear"]}; bag = next((t for t in L.get("things", ()) if t["what"] in ("backpack", "crossbody", "carrier")), None)
    if L.get("shoes") and L["shoes"][0] in ("boot", "chelsea", "dress", "loafer"): c["shoes"] = "leather"
    c["skin"] = "skin"
    if bag: c["bag"] = "leather" if bag.get("leather") else "twill"
    return c


def moving(L):
    """its clips: what the line says, else what goes with the body and with what it holds"""
    T = next(t for t in TYPES if t["name"] == L["body"]); has = {t["what"] for t in L.get("things", ())}; C = dict(L.get("clips", {}))
    C.setdefault("walk", "walk_heavy" if "heavy" in T["name"] else "walk_m" if T["body"]["sex"] > .5 else "walk_w"); C.setdefault("stand", ["stand_a", "stand_phone"] if "phone" in has else ["stand_a"])
    held = has & {"cup", "carrier", "phone"}; C["stand"] = list(C["stand"]) + ["stand_b"] * ("cup" not in has) + (["stand_clasp"] if not held else []) + (["stand_strap"] if has & {"backpack", "crossbody"} and not held else [])          # ways to stand about: nobody at a kerb like the next one
    if not has & {"cup", "carrier"} and C["walk"] != "jog": C["talk"] = ["stand_talk", "stand_listen"]
    return C


def main(folder, names):
    os.makedirs(folder + "/look", exist_ok=True); mv = json.load(open(folder + "/moves.json")); C, T, looks = [], [], []; nc = nt = 0
    for name in names:
        L = next(l for l in LOOKS if l["name"] == name); z = np.load(WORK + f"baked/{name}/baked.npz"); forms = []; body = [t["name"] for t in TYPES].index(L["body"])
        for k in range(4):
            v, f, u, n, p, w = tidy(z[f"v{k}"], z[f"f{k}"], z[f"u{k}"], z[f"n{k}"], z[f"p{k}"], z[f"w{k}"])[:6]; q = corners(v, n, u, p, w, k == 3)
            f = f[:, ::-1] if inside(v, f, n) else f
            if k == 0: f = once(f, p); d = np.array([len(q), len(f)], "<u4").tobytes() + q.tobytes() + f.astype("<u2").tobytes(); forms.append(dict(file="look/" + put(folder + "/look", name, "bin", d), corner=0, corners=len(q), tri=0, tris=len(f), pictures={a: "look/" + b for a, b in pictures(z, 0, folder + "/look", name).items()}))
            else: forms.append(dict(corner=nc, corners=len(q), tri=nt, tris=len(f))); C.append(q); T.append(f.astype("<u2")); nc += len(q); nt += len(f)
        looks.append(dict(name=name, body=body, pictures=pictures(z, 1, folder, name), tall=list(L["tall"]), kind=list(L["kind"]), share=L["share"], pace=L["pace"], shoes=L["shoes"][0] if L.get("shoes") else "none", cloth=cloths(L), tint=L["tint"] | {k: [[.5] * 3] for k in ("skin", "hair", "top", "jacket", "legs", "shoes") if k not in L["tint"]}, clips=moving(L), forms=forms))
    crowd = put(folder, "crowd", "bin", np.array([nc, nt], "<u4").tobytes() + np.concatenate(C).tobytes() + np.concatenate(T).tobytes()); cloth = threads(folder); json.dump(dict(files=dict(crowd=crowd, moves=mv["file"], cloth=cloth), sides=2, bodies=mv["bodies"], moments=mv["moments"], clips=mv["clips"], looks=looks), open(folder + "/people.json", "w")); used = [crowd, mv["file"]] + [x for q in cloth.values() for x in q.values()] + [x for l in looks for x in l["pictures"].values()]; far = sum(os.path.getsize(folder + "/" + x) for x in used); near = [os.path.getsize(folder + "/" + l["forms"][0]["file"]) + sum(os.path.getsize(folder + "/" + x) for x in l["forms"][0]["pictures"].values()) for l in looks]; print("%d looks, %.0f kB before the first is seen, closest forms %s kB each" % (len(looks), far / 1e3, [round(x / 1e3) for x in near]))


def once(f, p):
    """hair and lashes without the second of two triangles that lie back to back: in the closest form they are drawn from both sides ("sides": 2)"""
    k = np.isin(p[f[:, 0]], (1, 7)); first = np.zeros(len(f), bool); first[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]] = True; return f[first | ~k]


def inside(v, f, n):
    """the format wants cross(b - a, c - a) to point into the body"""
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); return (c * n[f].sum(1)).sum() > 0


if __name__ == "__main__": main(sys.argv[1].rstrip("/"), sys.argv[2:])

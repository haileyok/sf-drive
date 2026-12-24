"""More colour sets for the crowd: twelve a person instead of three, from what people wear in this city, so that hardly two alike are seen in a street.

walkers.py keeps each garment in the lightest colour any of its sets needs; a set multiplies that (moves.json people[].sets: top, jacket, legs, shoes, sRGB). Here the first sets stay unless
their shoes can't be told from the trousers or the skin above them (they looked barefoot); the others are drawn from the palettes below: shoes stand out from trousers, a jacket from what
is under it. What the garment's own dye can't give (a multiplier over one) is not taken.

  python export/walkers_sets.py <parts/walkers>
"""
import json, os, sys
import numpy as np
from PIL import Image

G = ("top", "jacket", "legs", "shoes"); SETS = 12
PAL = {      # sRGB, as seen in the shade
    "top": ["#e9e6df", "#d9d4c8", "#1f2023", "#2b3447", "#6d7176", "#4b5340", "#6b2a30", "#b08a3e", "#3c5f63", "#8fa3b5", "#a95d3f", "#c9b7a0", "#3a3a3d", "#7d4f5f"],
    "jacket": ["#18191b", "#232a38", "#3e4434", "#8a6a45", "#5b5e62", "#3e5670", "#7e4428", "#25372f", "#54242b", "#a9987c", "#2e2a28", "#6f7f8c", "#8d8f8e", "#b5662f"],
    "legs": ["#16171a", "#222a3a", "#3c4d68", "#5f7391", "#4d4f53", "#8d7c5f", "#4a4a38", "#3a2e27", "#a59c8a", "#2a2b2e", "#6c6f73"],
    "shoes": ["#141416", "#e2dfd8", "#4a2f20", "#7b7d80", "#2a2320", "#c9c4ba", "#6e4a2c"]}
lin = lambda c: np.where(np.asarray(c, float) <= .04045, np.asarray(c, float) / 12.92, ((np.asarray(c, float) + .055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
hexa = lambda s: lin([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)]); lum = lambda c: float(np.dot(c, (.2126, .7152, .0722)))


def apart(a, b):
    """how far two colours are from each other, about as the eye takes them: 1 is a clear difference"""
    a, b = srgb(np.asarray(a)), srgb(np.asarray(b)); return float(np.hypot(abs(lum(a) - lum(b)) / .16, np.linalg.norm((a - a.mean()) - (b - b.mean())) / .22))


def main(P):
    j = json.load(open(f"{P}/part.json")); data = open(f"{P}/part.bin", "rb").read(); mv = json.load(open(f"{P}/moves.json")); names = [m["name"] for m in j["materials"]]; mended = made = 0
    for p in mv["people"]:
        if not p.get("sets"): continue
        M = next(m for m in j["meshes"] if m["name"] == f"{p['name']} body"); uv = np.frombuffer(data, "<f4", M["verts"] * 2, M["uv"]).reshape(-1, 2); idx = np.frombuffer(data, "<u4", M["tris"] * 3, M["idx"]).reshape(-1, 3); mt = np.frombuffer(data, "<u2", M["tris"], M["mats"])
        img = lin(np.asarray(Image.open(f"{P}/tex/walker_{p['name']}_c.webp").convert("RGB")) / 255.); H, W = img.shape[:2]; own = {}
        for k in np.unique(mt):
            k_ = names[(M.get("matlist") or range(len(names)))[k]].split()[-1]; q = uv[idx[mt == k]].mean(1) % 1; own[k_] = img[np.minimum((q[:, 1] * H).astype(int), H - 1), np.minimum((q[:, 0] * W).astype(int), W - 1)].mean(0)
        if "jacket" not in own and "cloth" in own: own["jacket"] = own["cloth"]
        S = np.array(p["sets"]).reshape(-1, 4, 3)[:3]; rng = np.random.default_rng(int.from_bytes(p["name"].encode(), "little")); seen = lambda s, g: own[g] * lin(s[G.index(g)]) if g in own else None; skin = own.get("skin", np.array([.4, .25, .18]))
        def options(g):
            out = []
            for h in PAL[g]:
                m = hexa(h) / np.maximum(own[g], 1e-4)
                if m.max() <= 1.12: out.append((hexa(h), np.clip(m, 0, 1)))
            return out
        opt = {g: options(g) for g in G if g in own}; sets = []
        for s in S:
            s = s.copy()
            if "shoes" in own and "legs" in own and min(apart(seen(s, "shoes"), seen(s, "legs")), apart(seen(s, "shoes"), skin)) < .8:
                c = max(opt["shoes"], key=lambda o: min(apart(o[0], seen(s, "legs")), apart(o[0], skin))) if opt["shoes"] else None
                s[3] = srgb(c[1]) if c else s[3] * .35; mended += 1
            sets.append(s)
        tries = 0
        while len(sets) < SETS and tries < 4000:
            tries += 1; s = np.ones((4, 3)); pick = {}
            for g in opt:
                if not opt[g]: s[G.index(g)] = sets[0][G.index(g)]; pick[g] = seen(s, g); continue
                c, m = opt[g][rng.integers(len(opt[g]))]; s[G.index(g)] = srgb(m); pick[g] = c
            if "shoes" in pick and min(apart(pick["shoes"], pick["legs"]) if "legs" in pick else 9, apart(pick["shoes"], skin)) < .9: continue
            if "jacket" in pick and "top" in pick and apart(pick["jacket"], pick["top"]) < 1.0: continue
            if "jacket" in pick and "legs" in pick and apart(pick["jacket"], pick["legs"]) < .5: continue
            if tries < 3000 and min(sum(apart(seen(s, g), seen(t, g)) for g in opt) for t in sets) < 2.2: continue      # not much like one that is there
            sets.append(s); made += 1
        p["sets"] = np.round(np.array(sets), 4).ravel().tolist()
    f = f"{P}/moves.json"; os.replace(f, f + ".three") if not os.path.exists(f + ".three") else None; json.dump(mv, open(f, "w"), separators=(",", ":")); print(f"{made} new colour sets, {mended} pairs of shoes mended, {sum(len(p.get('sets') or []) // 12 for p in mv['people'])} in all")


main(sys.argv[1])

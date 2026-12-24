"""Everybody in the crowd looked worried: inner brows up, mouth corners down, eyes wide open. This moves a few places of each face by millimetres: the corners of the mouth up and a little out, the
inner brows down, the upper lids lower, for some more than for others. The heads know where they are by their eyes (a mesh of their own) and by the profile between nose and chin.

  python export/walkers_faces.py <parts/walkers> [preview.png]      keeps the old corners beside it (part.bin.worried); run again, it begins from those
"""
import json, os, shutil, sys
import numpy as np


def arrays(M, b):
    v = np.frombuffer(b, "<f4", M["verts"] * 3, M["pos"]).reshape(-1, 3).copy(); idx = np.frombuffer(b, "<u4", M["tris"] * 3, M["idx"]).reshape(-1, 3)
    return v, idx, np.frombuffer(b, "<u2", M["tris"], M["mats"]) if "mats" in M else np.zeros(M["tris"], int)


def relaxed(name, v, idx, mt, names):
    eyes = [k for k in np.unique(mt) if names[k].endswith("eyes")]; e = v[np.unique(idx[np.isin(mt, eyes)])]; left, right = e[e[:, 0] > 0].mean(0), e[e[:, 0] <= 0].mean(0); mid = (left + right) / 2; gap = left[0] - right[0]
    skin = [k for k in np.unique(mt) if names[k].endswith(("skin", "face"))]; s = v[np.unique(idx[np.isin(mt, skin)])]; line = s[(abs(s[:, 0] - mid[0]) < .004) & (s[:, 2] > mid[2] - .02)]
    # the profile below the nose: two lips stand out, the mouth lies between them
    ys = np.arange(mid[1] - .095, mid[1] - .045, .0008); z = np.array([line[abs(line[:, 1] - y) < .0022][:, 2].max(initial=-1) for y in ys]); z = np.where(z < 0, np.nan, z); z = np.interp(ys, ys[~np.isnan(z)], z[~np.isnan(z)])
    dip = [k for k in range(3, len(ys) - 3) if z[k] <= z[k - 3:k + 4].min() + 1e-6 and z[max(0, k - 12):k].max(initial=0) > z[k] + .0005 and z[k:k + 12].max(initial=0) > z[k] + .0005]; at = ys[min(dip, key=lambda k: abs(ys[k] - (mid[1] - 1.12 * gap)))] if dip else mid[1] - 1.12 * gap
    r = np.random.default_rng(int.from_bytes(name.encode(), "little")); glad = r.uniform(.55, 1.15); calm = r.uniform(.8, 1.25); d = np.zeros_like(v); q = gap / .0585
    free = np.ones(len(v), bool); free[np.unique(idx[np.isin(mt, eyes)])] = False; front = np.clip((v[:, 2] - (mid[2] - .045)) / .02, 0, 1) * free
    def push(x, y, sx, sy, move):
        w = np.exp(-.5 * (((v[:, 0] - mid[0] - x) / sx) ** 2 + ((v[:, 1] - y) / sy) ** 2)) * front; d[:] += w[:, None] * np.array(move)
    for side in (1, -1):
        push(side * .0245 * q, at, .0085 * q, .008 * q, (side * .0012 * glad, .0040 * glad, -.0008))                # corners of the mouth
        push(side * .0350 * q, at + .030 * q, .014 * q, .012 * q, (0, .0014 * glad, .0010 * glad))                 # what they lift: the cheeks
        push(side * .0120 * q, mid[1] + .0205 * q, .0085 * q, .0075 * q, (0, -.0010 * calm, 0))                    # inner brows
        push(side * .0400 * q, mid[1] + .0215 * q, .0100 * q, .0070 * q, (0, .0003 * calm, 0))                     # outer brows
        push(side * gap / 2, mid[1] + .0062 * q, .0110 * q, .0032 * q, (0, -.0011 * calm, .0003))                  # upper lids
    return v + d, (mid, at, len(dip))


def main(P, preview=None):
    f = f"{P}/part.bin"; old = f + ".worried"
    if not os.path.exists(old): shutil.copy(f, old)
    j = json.load(open(f"{P}/part.json")); b = bytearray(open(old, "rb").read()); names = [m["name"] for m in j["materials"]]; shots = []
    for M in j["meshes"]:
        if not M["name"].endswith(" head"): continue
        v, idx, mt = arrays(M, bytes(b)); w, say = relaxed(M["name"], v, idx, mt, names); b[M["pos"]:M["pos"] + M["verts"] * 12] = w.astype("<f4").tobytes(); shots.append((M, v, w, idx, mt)); print(M["name"], "mouth %.1f mm under the eyes" % ((say[0][1] - say[1]) * 1e3), "" if say[2] else "(not found, by proportion)")
    if preview: picture(P, j, bytes(b), names, shots, preview)
    else: open(f + ".new", "wb").write(b); os.replace(f + ".new", f)


def picture(P, j, b, names, shots, out):
    """before and after, face on, in plain light"""
    from PIL import Image
    N = 300; rows = []; lin = lambda c: (c / 255.) ** 2.2
    for M, v0, v1, idx, mt in shots:
        uv = np.frombuffer(b, "<f4", M["verts"] * 2, M["uv"]).reshape(-1, 2); pair = []; cx, cy = 0, np.median(v0[np.unique(idx[[names[k].endswith("eyes") for k in mt]]), 1]) - .025; tex = {}
        for k in np.unique(mt): c = j["materials"][k].get("color"); tex[k] = lin(np.asarray(Image.open(f"{P}/{c}").convert("RGB")).astype(float)) if c else None
        for v in (v0, v1):
            img = np.full((N, N, 3), .55); zb = np.full((N, N), -9.); s = N / .2; X = (v[:, 0] - cx) * s + N / 2; Y = N / 2 - (v[:, 1] - cy) * s
            for t, k in zip(idx, mt):
                if names[k].endswith("cornea"): continue
                x, y, z = X[t], Y[t], v[t, 2]; x0, x1, y0, y1 = int(max(0, x.min())), int(min(N - 1, x.max() + 1)), int(max(0, y.min())), int(min(N - 1, y.max() + 1))
                if x1 < x0 or y1 < y0: continue
                D = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
                if abs(D) < 1e-9: continue
                n = np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]]); n /= np.linalg.norm(n) + 1e-12; n = n * np.sign(n[2] or 1); gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
                a = ((gx - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (gy - y[0])) / D; c = ((x[1] - x[0]) * (gy - y[0]) - (gx - x[0]) * (y[1] - y[0])) / D; ok = (a >= -1e-3) & (c >= -1e-3) & (a + c <= 1.001)
                if not ok.any(): continue
                q = z[0] + a * (z[1] - z[0]) + c * (z[2] - z[0]); ok &= q > zb[y0:y1 + 1, x0:x1 + 1]
                if not ok.any(): continue
                T = tex[k]; w = uv[t[0]] + a[..., None] * (uv[t[1]] - uv[t[0]]) + c[..., None] * (uv[t[2]] - uv[t[0]]); col = np.array(j["materials"][k]["base"]) * (T[(w[..., 1] % 1 * T.shape[0]).astype(int) % T.shape[0], (w[..., 0] % 1 * T.shape[1]).astype(int) % T.shape[1]] if T is not None else 1); l = .35 + .75 * max(0, n @ np.array([.45, .5, .74]))
                S = img[y0:y1 + 1, x0:x1 + 1]; S[ok] = (np.broadcast_to(col, S.shape) * l)[ok]; zb[y0:y1 + 1, x0:x1 + 1][ok] = q[ok]
            pair.append(np.clip(img, 0, 1) ** (1 / 2.2))
        rows.append(np.vstack(pair))
    k = 9; sheet = np.vstack([np.hstack(rows[i:i + k] + [np.zeros_like(rows[0])] * (k - len(rows[i:i + k]))) for i in range(0, len(rows), k)]); Image.fromarray((sheet * 255).astype(np.uint8)).save(out)


if __name__ == "__main__": main(*sys.argv[1:3])

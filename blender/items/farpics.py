"""Bushes from afar: every look of a leafy kind photographed from its own fine form, from the front, from the side and from above, without the light but with the shade between its twigs. The far form
wears them (farform.py), so a slope 200 m away has the outline, the gaps and the colours of the bushes that stand there and needs a tenth of the triangles.

  python blender/items/farpics.py [kind ...]      WORK/items/built/<kind>.npz -> WORK/items/far/<kind>_<look>_<view>.png and <kind>.json; then labels.py, then build.py once more"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, gaussian_filter, label, maximum_filter

W = Path.home() / "scratch-ref/sf-drive/work/items"
LIB = Path(os.environ.get("ITEMS_OUT", Path(__file__).resolve().parents[2] / "public/assets/items"))
OUT, PPM, SS = W / "far", 56, 3                       # pixels per metre, and how many times finer it is looked at
LIGHT = 1.35                                          # eight sheets stand in each other's shade more than leaves do


@njit(cache=True, fastmath=True)
def draw(X, Y, Z, col, uv, I, tex, cut, zb, img):
    H, W = zb.shape
    T = tex.shape[0]
    for t in range(I.shape[0]):
        a, b, c = I[t]
        d = (Y[b] - Y[c]) * (X[a] - X[c]) + (X[c] - X[b]) * (Y[a] - Y[c])
        if abs(d) < 1e-9:
            continue
        for j in range(max(0, int(min(Y[a], Y[b], Y[c]))), min(H - 1, int(max(Y[a], Y[b], Y[c])) + 1) + 1):
            for i in range(max(0, int(min(X[a], X[b], X[c]))), min(W - 1, int(max(X[a], X[b], X[c])) + 1) + 1):
                u = ((Y[b] - Y[c]) * (i + .5 - X[c]) + (X[c] - X[b]) * (j + .5 - Y[c])) / d
                v = ((Y[c] - Y[a]) * (i + .5 - X[c]) + (X[a] - X[c]) * (j + .5 - Y[c])) / d
                w = 1 - u - v
                if u < -1e-6 or v < -1e-6 or w < -1e-6:
                    continue
                z = u * Z[a] + v * Z[b] + w * Z[c]
                if z <= zb[j, i]:
                    continue
                r, g, q = tex[0, 0, 0], tex[0, 0, 1], tex[0, 0, 2]
                if T > 1:
                    e = tex[min(T - 1, max(0, int((1 - (u * uv[a, 1] + v * uv[b, 1] + w * uv[c, 1])) * T))), min(T - 1, max(0, int((u * uv[a, 0] + v * uv[b, 0] + w * uv[c, 0]) * T)))]
                    if cut and e[3] < .42:
                        continue
                    r, g, q = e[0], e[1], e[2]
                zb[j, i] = z
                for k, s in enumerate((r, g, q)):
                    img[j, i, k] = s * (u * col[a, k] + v * col[b, k] + w * col[c, k])


SHEETS, PLAIN = {}, {}
FLAT = ("crack_weeds", "wisteria_wall", "trumpet_vine")          # on walls and in joints: no photographs


STIFF = set("""horsetail bamboo_clump yucca flax pampas_grass agave strelitzia banana_plant elephant_ear canna column_cactus prickly_pear cordyline tree_fern fern_clump agapanthus echium calla_lily sunflowers
    artichoke bunch_grass grass_clump blue_fescue dahlias angel_trumpet pompon_tree lemon_tree japanese_maple aeonium euphorbia protea flower_spikes calathea_clump mexican_sage succulent_bed""".split())      # stalks, blades and crowns: their outline is right as it is


def sheet(i):
    """half the size: about as fine as the picture is looked at"""
    if i not in SHEETS:
        a = np.asarray(Image.open(LIB / f"labels{f'_{i}' if i else ''}.webp").convert("RGBA"), np.float32) / 255
        a = np.dstack([a[..., :3] ** 2.2, a[..., 3]])
        SHEETS[i] = .25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])
    return SHEETS[i]


def plain(i):
    """what a surface shows of its colour on average"""
    if i not in PLAIN:
        a = np.asarray(Image.open(LIB / f"surf/{i}_c.webp").convert("RGB"), np.float32) / 255
        PLAIN[i] = np.append((a ** 2.2).mean((0, 1)) / .3, 1).astype(np.float32).reshape(1, 1, 4)
    return PLAIN[i]


def one(kind):
    D, info = np.load(W / f"built/{kind}.npz", allow_pickle=True), []
    for look in sorted({int(f.split(".")[0]) for f in D.files if f[0].isdigit()}):
        parts = []
        for m in ("item", "item_cut"):
            p = f"{look}.0.{m}."
            if p + "index" in D:
                V, S, I = D[p + "position"].astype(float), D[p + "isurf"][:, 0].astype(int), D[p + "index"].astype(np.int64)
                C = (D[p + "itint"][:, :3] / 255.) ** 2.2 * (.75 + .25 * D[p + "itint"][:, 3:] / 255.)
                V = np.column_stack([-V[:, 0], -V[:, 2], V[:, 1]])
                for l in np.unique(S[I[:, 0]]):
                    parts.append((V, C, D[p + "uv"].astype(float), I[S[I[:, 0]] == l], l, m == "item_cut"))
        P = np.concatenate([V[np.unique(I)] for V, _, _, I, _, _ in parts])
        lo, hi = P.min(0), P.max(0)
        lo[2] = 0
        box, thick, stem, views = [], [], False, ((0, 2, 1, -1), (1, 2, 0, 1), (0, 1, 2, 1))                                  # across, up, towards the eye and its sign
        for n, (x, y, z, s) in enumerate(views):
            k = PPM * SS
            w, h = math.ceil((hi[x] - lo[x]) * PPM / 4) * 4, math.ceil((hi[y] - lo[y]) * PPM / 4) * 4
            zb, im = np.full((h * SS, w * SS), -1e9), np.zeros((h * SS, w * SS, 3))
            for V, C, uv, I, l, cut in parts:
                draw((V[:, x] - lo[x]) * k, h * SS - (V[:, y] - lo[y]) * k, V[:, z] * s, C, uv, I, sheet(255 - l) if l > 200 else plain(l), cut, zb, im)
            a = zb > -1e8
            far = np.where(a, zb, zb[a].min())
            top = gaussian_filter(maximum_filter(far, int(.16 * k)), .07 * k)                         # what lies deep between its neighbours is dark
            wide = gaussian_filter(maximum_filter(far[::SS, ::SS], int(.55 * PPM)), .24 * PPM).repeat(SS, 0).repeat(SS, 1)      # and what lies between two boughs: that is what one still sees from 200 m
            im *= ((.38 + .62 * np.exp(-np.maximum(0, top - far - .05) / .16)) * (.45 + .55 * np.exp(-np.maximum(0, wide - far - .10) / .30)))[..., None]
            full = a
            if kind not in STIFF and hi[2] > .5 and min(w, h) > .5 * PPM:                                                    # boughs stand out of the outline by a hand or two
                g = np.random.default_rng((len(kind), look, n))
                nz = [gaussian_filter(g.normal(0, 1, (h, w)), s_ * PPM) for s_ in (.055, .13)]
                nz = sum(u / u.std() for u in nz) / 1.4
                bite = np.clip(.15 + .6 * nz, 0, 1.7) * min(.085, .03 * hi[2] + .025) * PPM * SS
                if n < 2:
                    bite *= np.clip(np.arange(h, 0, -1) / h * 6 - .6, 0, 1)[:, None]                  # not where it stands
                b = a & (distance_transform_edt(np.pad(a, 1))[1:-1, 1:-1] > bite.repeat(SS, 0).repeat(SS, 1))
                lump, _ = label(b[::SS, ::SS])
                size = np.bincount(lump.ravel())
                size[0] = 0
                if b.sum() > .7 * a.sum() and size.max() > .85 * size.sum():                         # nothing hangs in the air, and what is airy already stays as it is
                    a = b & binary_dilation(lump == size.argmax(), iterations=2).repeat(SS, 0).repeat(SS, 1)
            q = np.dstack([im * a[..., None], a]).reshape(h, SS, w, SS, 4).mean((1, 3))
            rgb = LIGHT * np.where(q[..., 3:] > .02, q[..., :3] / np.maximum(q[..., 3:], .02), im[a].mean(0))
            Image.fromarray((np.clip(np.dstack([rgb ** (1 / 2.2), q[..., 3]]), 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(OUT / f"{kind}_{look}_{n}.png")
            a = full
            thick.append(a[a.shape[0] // 4: a.shape[0] * 3 // 4].sum() / max(1, binary_closing(np.pad(a, 40), iterations=30)[40:-40, 40:-40][a.shape[0] // 4: a.shape[0] * 3 // 4].sum()))
            if n < 2:                                                                                        # a crown on a stem
                w_ = lambda q: np.ptp(np.flatnonzero(q.any(0))) if q.any() else 0  # noqa: E731
                stem = stem or w_(a[-a.shape[0] // 6: -a.shape[0] // 20]) < .3 * w_(a)
            box.append([float(lo[x]), float(lo[y]), w / PPM, h / PPM])
        info.append(dict(h=float(hi[2]), box=box, open=bool(min(thick[:2]) < .8 or stem), thick=[round(float(v), 2) for v in thick]))
    (OUT / f"{kind}.json").write_text(json.dumps(info))
    return kind, len(info)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(one, [k for k in sys.argv[1:] if k not in FLAT]):
            print(*r, flush=True)

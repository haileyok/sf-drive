"""Quick pictures of built models on the processor, without Blender or a browser: for checking shapes, normals and texture mapping, not light.
python look.py <out.png> <texture folder> <camera> <a.npz>[@x,y,z] ...     camera: az,el,dist,fov,tx,ty,tz[,w,h]
az 0 looks at the front (from -Y). Texture of slot s: s_c.png, s_n.png, s_orm.png; `--map lens_red=steel_bits,...` borrows another slot's."""
import os, sys
from pathlib import Path
import numba as nb
import numpy as np
from PIL import Image


@nb.njit(parallel=True, fastmath=True, cache=True)
def raster(P, W, H, Z, I, B):
    """nearest triangle per pixel; P: screen x, y and 1/depth per corner"""
    band = 32
    for b in nb.prange((H + band - 1) // band):
        y0b, y1b = b * band, min(H, (b + 1) * band)
        for t in range(len(P)):
            x0, y0, w0 = P[t, 0]; x1, y1, w1 = P[t, 1]; x2, y2, w2 = P[t, 2]
            if w0 <= 0 or w1 <= 0 or w2 <= 0:
                continue
            ya, yb = max(int(np.ceil(min(y0, y1, y2))), y0b), min(int(np.floor(max(y0, y1, y2))), y1b - 1)
            if ya > yb:
                continue
            xa, xb = max(int(np.ceil(min(x0, x1, x2))), 0), min(int(np.floor(max(x0, x1, x2))), W - 1)
            d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if d >= 0:  # seen from behind
                continue
            for y in range(ya, yb + 1):
                for x in range(xa, xb + 1):
                    b1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d
                    b2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d
                    b0 = 1 - b1 - b2
                    if b0 < 0 or b1 < 0 or b2 < 0:
                        continue
                    w = b0 * w0 + b1 * w1 + b2 * w2
                    if w > Z[y, x]:
                        Z[y, x] = w; I[y, x] = t
                        B[y, x, 0], B[y, x, 1], B[y, x, 2] = b0 * w0 / w, b1 * w1 / w, b2 * w2 / w


def load(path, shift):
    d = np.load(path)
    for m in dict.fromkeys(k.split("|")[0] for k in d.files):
        yield m, d[f"{m}|v"] + shift, d[f"{m}|f"], d[f"{m}|n"], d[f"{m}|q"], d[f"{m}|c"]


def picture(out, tex, cam, files, maps={}, alpha=("car_glass", "car_glass_dark", "lamp_clear", "lamp_red", "lamp_tint", "kerb_glass"), ss=2, sun=None):
    az, el, dist, fov, tx, ty, tz = cam[:7]
    W, H = (int(cam[7]), int(cam[8])) if len(cam) > 8 else (900, 900)
    W, H = W * ss, H * ss
    a, e = np.radians(az), np.radians(el)
    back = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    eye = np.array([tx, ty, tz]) + back * dist
    right = np.cross([0, 0, 1.], back); right /= np.linalg.norm(right)
    upv = np.cross(back, right)
    f = max(W, H) / 2 / np.tan(np.radians(fov) / 2)
    slots, T, V, N, Q, C, S_ = [], [], [], [], [], [], []
    for p, sh in files:
        for m, v, t, n, q, c in load(p, sh):
            if m in alpha:
                continue
            if m not in slots:
                slots.append(m)
            V.append(v[t]); N.append(n[t]); Q.append(q[t]); C.append(c[t]); S_.append(np.full(len(t), slots.index(m)))
    # the ground
    k = np.arange(-20, 20)
    gx, gy = (x.ravel()[:, None] for x in np.meshgrid(k, k))
    g = np.concatenate([np.stack([gx + a_, gy + b_, np.zeros((len(gx), 3))], -1) for a_, b_ in ((np.array((0, 1, 1)), np.array((0, 0, 1))), (np.array((0, 1, 0)), np.array((0, 1, 1))))]).astype(float)
    if "LOOK_HOLE" in os.environ:  # half sizes of a pit that would lie under the ground
        q = np.abs(g[:, :, :2].mean(1)) < [float(x) for x in os.environ["LOOK_HOLE"].split(",")]
        g = g[~q.all(1)]
    m = len(g)
    V.append(g); N.append(np.tile([0, 0, 1.], (m, 3, 1))); Q.append(np.zeros((m, 3, 2))); C.append(np.full((m, 3, 3), .22)); S_.append(np.full(m, -1))
    V, N, Q, C, S_ = (np.concatenate(x) for x in (V, N, Q, C, S_))
    r = V - eye
    d = -(r @ back)
    P = np.stack([W / 2 + f * (r @ right) / np.maximum(d, 1e-6), H / 2 - f * (r @ upv) / np.maximum(d, 1e-6), np.where(d > .02, 1 / np.maximum(d, 1e-6), -1)], -1)
    Z, I, B = np.zeros((H, W)), np.full((H, W), -1, np.int64), np.zeros((H, W, 3))
    raster(P, W, H, Z, I, B)
    hit = I >= 0
    i, b = I[hit], B[hit][:, :, None]
    pos, n, uv, col = ((A[i] * b).sum(1) for A in (V, N, Q, C))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    alb, orm = col.copy(), np.tile([1, .6, 0.], (len(i), 1))
    e1, e2 = V[i, 1] - V[i, 0], V[i, 2] - V[i, 0]
    q1, q2 = Q[i, 1] - Q[i, 0], Q[i, 2] - Q[i, 0]
    det = q1[:, 0] * q2[:, 1] - q2[:, 0] * q1[:, 1]
    tang = (e1 * q2[:, 1:] - e2 * q1[:, 1:]) * np.sign(det)[:, None]
    bitn = (e2 * q1[:, :1] - e1 * q2[:, :1]) * np.sign(det)[:, None]
    for A in (tang, bitn):
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    for k, m in enumerate(slots):
        sel = S_[i] == k
        if not sel.any():
            continue
        if m.startswith("paint_"):  # a company's own colour
            alb[sel] *= (np.array([int(m[j:j + 2], 16) for j in (6, 8, 10)]) / 255) ** 2.2
            orm[sel] = [1, .15, 0]
            continue
        base = maps.get(m, m)
        for kind in "c", "n", "orm":
            fp = Path(tex) / f"{base}_{kind}.png"
            if not fp.exists():
                continue
            im = np.asarray(Image.open(fp).convert("RGB"), np.float32) / 255
            h, w = im.shape[:2]
            x, y = uv[sel, 0] % 1 * w - .5, (1 - uv[sel, 1] % 1) * h - .5
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            g_ = lambda a_, b_: im[np.clip(b_, 0, h - 1), a_ % w]
            s = (g_(x0, y0) * (1 - fx) + g_(x0 + 1, y0) * fx) * (1 - fy) + (g_(x0, y0 + 1) * (1 - fx) + g_(x0 + 1, y0 + 1) * fx) * fy
            if kind == "c":
                alb[sel] *= s ** 2.2
            elif kind == "orm":
                orm[sel] = s
            else:
                s = s * 2 - 1
                nn = tang[sel] * s[:, :1] + bitn[sel] * s[:, 1:2] + n[sel] * s[:, 2:]
                n[sel] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    view = eye - pos
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    sun = np.array(sun, float) if sun is not None else np.array([.55, -.62, .56]) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])  # over the camera's shoulder
    sun /= np.linalg.norm(sun)
    hv = sun + view
    hv /= np.linalg.norm(hv, axis=1, keepdims=True)
    nl, nh = np.clip(n @ sun, 0, 1), np.clip((n * hv).sum(1), 0, 1)
    rou, met = np.clip(orm[:, 1], .08, 1), orm[:, 2]
    a2 = rou ** 4
    D = a2 / (np.pi * (nh ** 2 * (a2 - 1) + 1) ** 2)
    f0 = .04 * (1 - met)[:, None] + alb * met[:, None]
    env = lambda z: np.where(z[:, None] > 0, np.array([.55, .65, .80]) * (1.2 - .5 * z[:, None]), np.array([.20, .19, .18]))
    ref = 2 * (n * view).sum(1, keepdims=True) * n - view
    dif = alb * (1 - met)[:, None]
    fres = f0 + (1 - f0) * (1 - np.clip((n * view).sum(1), 0, 1))[:, None] ** 5 * (1 - rou)[:, None]
    L = dif * (nl[:, None] * np.array([2.6, 2.4, 2.1]) + env(n[:, 2]) * .75) + f0 * (D * nl)[:, None] * .8 + fres * env(ref[:, 2]) * (1 - .5 * rou)[:, None]
    sh = np.ones(len(L))
    img = np.tile(np.array([.55, .66, .82]) * .9, (H, W, 1))
    img[hit] = L * sh[:, None]
    img = img * .85
    img = np.clip((img * (2.51 * img + .03)) / (img * (2.43 * img + .59) + .14), 0, 1) ** (1 / 2.2)
    im = Image.fromarray((img * 255).astype(np.uint8)).resize((W // ss, H // ss), Image.LANCZOS)
    if out:
        im.save(out)
    return im


if __name__ == "__main__":
    a = sys.argv[1:]
    maps = {}
    if "--map" in a:
        i = a.index("--map")
        maps = dict(x.split("=") for x in a[i + 1].split(","))
        del a[i:i + 2]
    fs = [(x.partition("@")[0], np.array([float(t) for t in x.partition("@")[2].split(",")]) if "@" in x else np.zeros(3)) for x in a[3:]]
    picture(a[0], a[1], [float(x) for x in a[2].split(",")], fs, maps)

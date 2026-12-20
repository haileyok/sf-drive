"""CPU preview: reflective paint under a made-up street sky, zebra stripes, or clay. No GPU."""
import math
import numba as nb
import numpy as np
from PIL import Image


@nb.njit(cache=True, fastmath=True)
def _ras(P, N, V, I, W, H, nb_, pb, zb, ib):
    for t in range(P.shape[0]):
        a, b, c = P[t, 0], P[t, 1], P[t, 2]
        if a[2] < .05 or b[2] < .05 or c[2] < .05:
            continue
        ar = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if ar >= -1e-9:
            continue
        x0, x1 = max(0, int(min(a[0], b[0], c[0]))), min(W - 1, int(max(a[0], b[0], c[0])) + 1)
        y0, y1 = max(0, int(min(a[1], b[1], c[1]))), min(H - 1, int(max(a[1], b[1], c[1])) + 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5
                w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / ar
                w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / ar
                w2 = 1 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                iz = w0 / a[2] + w1 / b[2] + w2 / c[2]
                z = 1 / iz
                if z >= zb[y, x]:
                    continue
                zb[y, x] = z
                ib[y, x] = I[t]
                for q in range(3):
                    nb_[y, x, q] = (w0 * N[t, 0, q] / a[2] + w1 * N[t, 1, q] / b[2] + w2 * N[t, 2, q] / c[2]) * z
                    pb[y, x, q] = (w0 * V[t, 0, q] / a[2] + w1 * V[t, 1, q] / b[2] + w2 * V[t, 2, q] / c[2]) * z


def env(d):
    """a street: sky gradient, sun-side glow, dark house row up to 25 degrees, asphalt"""
    z = d[..., 2]
    az = np.arctan2(d[..., 0], -d[..., 1])
    sky = np.stack([.45 + .5 * np.exp(-z * 3), .62 + .36 * np.exp(-z * 3), .95 + .05 * z], -1) * 1.1
    skyline = .22 + .05 * np.sin(az * 7) * np.sign(np.sin(az * 23)) + .03 * np.sin(az * 41)
    house = np.stack([.24 + .08 * np.sin(az * 19), .22 + .06 * np.sin(az * 19), .2 + .04 * np.sin(az * 13)], -1)
    ground = np.stack([.17, .17, .175] * np.ones(z.shape + (1,)) * (1 + .5 * np.exp(z[..., None] * 8)), -2)[..., 0, :] if False else np.ones(z.shape + (3,)) * .17
    k = np.clip((z - skyline) * 60, 0, 1)[..., None]
    g = np.clip(z * 80 + .5, 0, 1)[..., None]
    return ground * (1 - g) + (house * (1 - k) + sky * k) * g


def render(v, f, n, mat, mats, az=35, el=8, W=1100, H=560, fov=22, dist=9.5, at=None, mode="paint", ss=2, mirror=True):
    """mats: {id: (rgb, kind)} kind in paint, matte, glass, chrome"""
    if mirror:
        k = len(v)
        v = np.concatenate([v, v * [-1, 1, 1]])
        n = np.concatenate([n, n * [-1, 1, 1]])
        f, mat = np.concatenate([f, f[:, ::-1] + k]), np.concatenate([mat, mat])
    W, H = W * ss, H * ss
    c = (v.min(0) + v.max(0)) / 2 if at is None else np.array(at, float)
    a, e = math.radians(az), math.radians(el)
    d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    fw = -d
    rt = np.cross(fw, [0, 0, 1.])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    eye = c + d * dist
    fl = W / 2 / math.tan(math.radians(fov / 2))

    def pr(X):
        q = X - eye
        z = q @ fw
        return np.stack([W / 2 + (q @ rt) / z * fl, H / 2 - (q @ up) / z * fl, z], -1)
    p = pr(v)
    nbuf, pb, zb, ib = np.zeros((H, W, 3)), np.zeros((H, W, 3)), np.full((H, W), 1e9), np.full((H, W), -1, np.int64)
    _ras(p[f], n[f], v[f], mat.astype(np.int64), W, H, nbuf, pb, zb, ib)
    j, i = np.mgrid[0:H, 0:W]
    ray = fw + ((i + .5 - W / 2) / fl)[..., None] * rt - ((j + .5 - H / 2) / fl)[..., None] * up
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    img = env(ray)
    t = np.where(ray[..., 2] < -1e-3, -eye[2] / np.minimum(ray[..., 2], -1e-3), 1e9)
    gp = eye + ray * np.minimum(t, 200)[..., None]
    lo, hi = v.min(0), v.max(0)
    shade = np.clip(np.hypot(np.maximum(np.abs(gp[..., 0] - c[0]) - (hi[0] - lo[0]) / 2 + .1, 0), np.maximum(np.abs(gp[..., 1] - (lo[1] + hi[1]) / 2) - (hi[1] - lo[1]) / 2 + .1, 0)) / .35, 0, 1)
    img = np.where((t < 1e8)[..., None], .3 * (.25 + .75 * shade)[..., None] * np.ones(3), img)
    hit = ib >= 0
    N = nbuf / np.maximum(np.linalg.norm(nbuf, axis=-1, keepdims=True), 1e-9)
    R = ray - 2 * (ray * N).sum(-1, keepdims=True) * N
    fr = .04 + .96 * np.clip(1 + (ray * N).sum(-1), 0, 1)[..., None] ** 5
    sun = np.array([.35, -.55, .76])
    sun /= np.linalg.norm(sun)
    lam = np.clip((N * sun).sum(-1), 0, 1)[..., None]
    amb = (.5 + .5 * N[..., 2:3])
    hz = np.clip((pb[..., 2:3]) / .5, .35, 1)
    if mode == "zebra":
        col = np.where(np.sin(np.arctan2(R[..., 2], np.hypot(R[..., 0], R[..., 1])) * 42)[..., None] > 0, .95, .04) * np.ones(3)
    else:
        col = np.zeros((H, W, 3))
        refl = env(R)
        for k, (rgb, kind) in mats.items():
            m = ib == k
            base = np.array(rgb)
            dif = base * (1.1 * lam + .55 * amb * hz)
            c_ = dif if kind == "matte" else dif + refl * fr * 1.0 if kind == "paint" else base * .3 + refl * np.maximum(fr, .06) if kind == "glass" else refl * base
            col[m] = c_[m]
        if mode == "clay":
            col = .6 * (1.0 * lam + .5 * amb) * np.ones(3)
    img = np.where(hit[..., None], col, img)
    img = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return Image.fromarray(img).resize((W // ss, H // ss), Image.LANCZOS)


def sheet(ims, cols, out):
    w, h = ims[0].size
    S = Image.new("RGB", (w * cols, h * -(-len(ims) // cols)))
    for k, im in enumerate(ims):
        S.paste(im, (k % cols * w, k // cols * h))
    S.save(out)

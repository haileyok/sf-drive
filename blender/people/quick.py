"""Quick pictures on the processor: rays of embree, a sun, a sky with its own shade, no Blender. shot(path, [(v, f, colour or per corner colours)], eye, at, fov, size)"""
import numpy as np
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
from PIL import Image
norm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Scene:
    def __init__(s, parts):
        s.v = np.vstack([p[0] for p in parts]).astype(np.float32); o = np.cumsum([0] + [len(p[0]) for p in parts]); s.f = np.vstack([p[1] + a for p, a in zip(parts, o)]).astype(np.int32); s.c = np.vstack([np.broadcast_to(np.asarray(p[2], float), (len(p[0]), 3)) for p in parts]); s.part = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
        n = np.zeros((len(s.v), 3)); c = np.cross(s.v[s.f[:, 1]] - s.v[s.f[:, 0]], s.v[s.f[:, 2]] - s.v[s.f[:, 0]])
        for k in range(3): np.add.at(n, s.f[:, k], c)
        s.n = norm(n); s.scene = rs.EmbreeScene(); TriangleMesh(s.scene, s.v[s.f].astype(np.float32))
    def hit(s, o, d, far=1e9):
        r = s.scene.run(o.astype(np.float32), d.astype(np.float32), dists=np.full(len(o), far, np.float32), query="INTERSECT", output=1); return r["primID"], r["u"], r["v"], r["tfar"]
    def shade(s, o, d): return s.scene.run(o.astype(np.float32), d.astype(np.float32), dists=np.full(len(o), 9., np.float32), query="OCCLUDED") >= 0


def shot(path, parts, eye, at, fov=30, size=(400, 800), sun=(.5, .8, .6), ss=2, sky=12, back=(.72, .72, .70), floor=True):
    if floor: parts = parts + [(np.array([[-9, 0, -9], [-9, 0, 9], [9, 0, 9], [9, 0, -9.]]), np.array([[0, 1, 2], [0, 2, 3]]), (.32, .32, .31))]
    S = Scene(parts); W, H = size[0] * ss, size[1] * ss; eye, at = np.array(eye, float), np.array(at, float); f = norm(at - eye); r = norm(np.cross([0, 1, 0], f)); u = np.cross(f, r); t = np.tan(np.radians(fov / 2)); y, x = np.mgrid[0:H, 0:W]; rg = np.random.default_rng(1); d = norm(f + r * ((x + .5) / W * 2 - 1).reshape(-1, 1) * t * W / H + u * (1 - (y + .5) / H * 2).reshape(-1, 1) * t); o = np.broadcast_to(eye, d.shape)
    i, a, b, far = S.hit(o, d); h = i >= 0; img = np.tile(np.array(back, float), (len(d), 1)); T = S.f[i[h]]; w = np.stack([1 - a[h] - b[h], a[h], b[h]], 1)[..., None]; n = norm((S.n[T] * w).sum(1)); g = norm(np.cross(S.v[T[:, 1]] - S.v[T[:, 0]], S.v[T[:, 2]] - S.v[T[:, 0]])); v = -d[h]; n *= np.sign((n * v).sum(1))[:, None]; g *= np.sign((g * v).sum(1))[:, None]; c = (S.c[T] * w).sum(1); p = eye + d[h] * far[h][:, None] + g * 4e-4; L = norm(np.array(sun, float))
    lit = np.clip(n @ L, 0, 1) * ~S.shade(p, np.broadcast_to(L, p.shape)); amb = np.zeros(len(p))
    for _ in range(sky):
        q = norm(rg.normal(size=p.shape)); q = norm(n + q * .98); amb += ~S.shade(p, q) * (.55 + .45 * q[:, 1])
    amb /= sky; img[h] = c * (lit[:, None] * np.array([1.0, .95, .86]) * 1.05 + amb[:, None] * np.array([.50, .56, .66]) * .8)
    img = img.reshape(H, W, 3).reshape(size[1], ss, size[0], ss, 3).mean((1, 3)); img = np.where(img < .0031308, img * 12.92, 1.055 * np.maximum(img, 1e-9) ** (1 / 2.4) - .055); Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def row(paths, out, height=None):
    I = [Image.open(p) for p in paths]; h = height or I[0].height; I = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in I]; o = Image.new("RGB", (sum(i.width for i in I), h)); x = 0
    for i in I: o.paste(i, (x, 0)); x += i.width
    o.save(out)

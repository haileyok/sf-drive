"""Pictures of a baked person on the processor, as the game's shader reads the files: colour x palette, slopes, roughness, sky. py view.py <name> [form]"""
import sys
import numpy as np
from PIL import Image
import quick
from forms import smooth
from mh import WORK, norm
from looks import LOOKS


class Baked:
    both = False                                                              # drawn from both sides

    def __init__(s, name, form=0, pick=None):
        z = np.load(WORK + f"baked/{name}/baked.npz"); a = 0 if form == 0 else 1; s.v, s.f, s.u, s.n, s.p = (z[f"{k}{form}"] for k in "vfunp"); s.pic = {k: z[f"{k}{a}"] for k in ("colour", "tint", "bump", "hollow")}; L = next(l for l in LOOKS if l["name"] == name); s.look = L; pick = pick or {}; s.pal = np.full((9, 3), .5); s.both = form == 0
        for i, k in enumerate(("skin", "hair", "top", "jacket", "legs", "shoes")): t = L["tint"].get(k) or [[.5] * 3]; s.pal[i] = t[pick.get(k, 0) % len(t)]


def tex(a, u):
    h, w = a.shape[:2]; a = a.reshape(h, w, -1); x, y = np.clip(u[:, 0] * w - .5, 0, w - 1.001), np.clip(u[:, 1] * h - .5, 0, h - 1.001); i, j = x.astype(int), y.astype(int); fx, fy = (x - i)[:, None], (y - j)[:, None]; return (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy


def show(path, people, eye, at, fov=25, size=(420, 800), sun=(.55, .75, .55), ss=2, sky=16, back=(.62, .66, .72), ground=(.30, .29, .28)):
    """people: list of (Baked, (x, z), turn in degrees)"""
    V, F, U, N, P, K = [], [], [], [], [], []; at_ = 0
    for i, (b, xz, yaw) in enumerate(people): a = np.radians(yaw); R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); V.append(b.v @ R + [xz[0], 0, xz[1]]); N.append(b.n @ R); F.append(b.f + at_); U.append(b.u); P.append(b.p); K.append(np.full(len(b.f), i)); at_ += len(b.v)
    g = 60.; V.append(np.array([[-g, 0, -g], [-g, 0, g], [g, 0, g], [g, 0, -g.real]])); N.append(np.tile([0, 1., 0], (4, 1))); F.append(np.array([[0, 1, 2], [0, 2, 3]]) + at_); U.append(np.zeros((4, 2))); P.append(np.full(4, 15)); K.append(np.full(2, -1)); V, F, U, N, P, K = (np.concatenate(x) for x in (V, F, U, N, P, K)); S = quick.Scene([(V, F, (.5, .5, .5))]); W, H = size[0] * ss, size[1] * ss; eye, at = np.array(eye, float), np.array(at, float); f = norm(at - eye); r = norm(np.cross([0, 1, 0], f)); u = np.cross(f, r); t = np.tan(np.radians(fov / 2)); y, x = np.mgrid[0:H, 0:W]; d = norm(f + r * ((x + .5) / W * 2 - 1).reshape(-1, 1) * t * W / H + u * (1 - (y + .5) / H * 2).reshape(-1, 1) * t); o = np.broadcast_to(eye, d.shape); i, a, b, far = S.hit(o, d); geo = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    two = np.array([b.both for b, _, _ in people]); die = np.random.default_rng(5); new = np.ones(len(i), bool)
    for _ in range(24):                                                      # the game draws the back of a triangle for hair and lashes of the closest form only, and hair has holes
        z = np.maximum(i, 0); w = np.stack([1 - a - b, a, b], 1)[..., None]; hr = (i >= 0) & (K[z] >= 0) & (P[F[z, 0]] == 1) & new; gone = np.zeros(len(i), bool); q = np.flatnonzero(hr)
        for m_, (B, _y, _z) in enumerate(people): j = q[K[i[q]] == m_]; al = smooth(.25, .75, tex(B.pic["tint"], (U[F[i[j]]] * w[j]).sum(1))[:, 0]) if len(j) else 0; nn = np.abs((norm((N[F[i[j]]] * w[j]).sum(1)) * d[j]).sum(1)) if len(j) else 0; gone[j] = die.random(len(j)) > al * (.3 + .7 * smooth(0, .36, nn))
        k = np.flatnonzero(((i >= 0) & ((geo[z] * d).sum(1) > 0) & ~(two[K[z]] & np.isin(P[F[z, 0]], (1, 7))) & (K[z] >= 0)) | gone)
        if not len(k): break
        new[:] = False; new[k] = True; i2, a2, b2, t2 = S.hit(o[k] + d[k] * (far[k] + 1.5e-5)[:, None], d[k]); i[k], a[k], b[k], far[k] = i2, a2, b2, far[k] + 1.5e-5 + t2
    h = np.flatnonzero(i >= 0); img = np.tile(np.array(back, float), (len(d), 1)) * (1 + .25 * d[:, 1:2]); T = F[i[h]]; w = np.stack([1 - a[h] - b[h], a[h], b[h]], 1)[..., None]; n = norm((N[T] * w).sum(1)); uv = (U[T] * w).sum(1); p = eye + d[h] * far[h][:, None]; vw = -d[h]; part = P[T[:, 0]]; who = K[i[h]]
    e1, e2, u1, u2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]], U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]; dt = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; dt = np.where(np.abs(dt) < 1e-14, 1, dt); tu, tv = norm((e1 * u2[:, 1:2] - e2 * u1[:, 1:2]) / dt[:, None]), norm((e2 * u1[:, 0:1] - e1 * u2[:, 0:1]) / dt[:, None]); col = np.tile(np.array(ground, float), (len(h), 1)); rough = np.full(len(h), .9); ao = np.ones(len(h))
    for k, (B, _, _) in enumerate(people):
        m = who == k
        if not m.any(): continue
        c = tex(B.pic["colour"], uv[m]); ti = np.where((part[m] == 1)[:, None], 1, tex(B.pic["tint"], uv[m])) * (part[m] <= 5)[:, None]; bu = tex(B.pic["bump"], uv[m]); col[m] = c * (1 - ti + 2 * B.pal[np.minimum(part[m], 8)] * ti); rough[m] = bu[:, 2]; ao[m] = tex(B.pic["hollow"], uv[m])[:, 0] * np.where((geo[i[h[m]]] * d[h[m]]).sum(1) > 0, .45, 1); n[m] = norm(n[m] + tu[m] * (bu[:, :1] * 2 - 1) - tv[m] * (bu[:, 1:2] * 2 - 1))
    L = norm(np.array(sun, float)); lit = ~S.shade(p + n * 2e-3 + L * 4e-3 + (n * .016 + L * .012) * (part == 1)[:, None], np.broadcast_to(L, p.shape)); bl = n @ L; sk = part == 0; wr = np.where(sk[:, None], [[.22, .09, .06]], np.where((part == 1)[:, None], .25, 0.)); df = np.clip((bl[:, None] + wr) / (1 + wr) ** 2, 0, 1); rg = np.random.default_rng(2); gr = who < 0; am = np.zeros(len(h))
    if gr.any():
        for _ in range(sky): q = norm(rg.normal(size=(gr.sum(), 3))); q = norm(n[gr] + q * .98); am[gr] += ~S.shade(p[gr] + n[gr] * 2e-3, q)
        am[gr] /= sky
    am[~gr] = ao[~gr]; up = .5 + .5 * n[:, 1:2]; amb = up * np.array([.50, .60, .78]) + (1 - up) * np.array([.24, .22, .20]); hv = norm(L + vw); nv, nh, nl, vh = np.clip((n * vw).sum(1), 1e-3, 1), np.clip((n * hv).sum(1), 0, 1), np.clip(bl, 0, 1), np.clip((hv * vw).sum(1), 0, 1); al = np.maximum(rough, .08) ** 2; D = al ** 2 / (np.pi * (nh ** 2 * (al ** 2 - 1) + 1) ** 2); kk = (rough + 1) ** 2 / 8; G = nl * nv / ((nl * (1 - kk) + kk) * (nv * (1 - kk) + kk)); Fr = .04 + .96 * (1 - vh) ** 5; sp = np.where(gr, 0, D * G * Fr / (4 * nv + 1e-3)); sunc = np.array([3.0, 2.8, 2.45]) * .95; Fa = .04 + .3 * (1 - nv) ** 5 * (1 - rough)
    out = col * (df * lit[:, None] * sunc / 1.0 * .85 + amb * am[:, None] * 1.0) + (sp * lit * np.where(gr, 0, .35 + .65 * ao))[:, None] * sunc + (Fa * am ** 2)[:, None] * amb * (~gr)[:, None]; img[h] = out; img = img.reshape(H, W, 3).reshape(size[1], ss, size[0], ss, 3).mean((1, 3)) * .62; img = img * (2.51 * img + .03) / (img * (2.43 * img + .59) + .14); img = np.clip(img, 0, 1) ** (1 / 2.2); Image.fromarray((img * 255).astype(np.uint8)).save(path)


if __name__ == "__main__":
    n = sys.argv[1]; out = WORK + "look/"; b = Baked(n); ps = []
    for i, (e, a, fv, s) in enumerate((((.5, 1.35, 4.2), (0, .87, 0), 25, (420, 800)), ((3.2, 1.45, 2.6), (0, .87, 0), 25, (420, 800)), ((-1.4, 1.5, -3.9), (0, .87, 0), 25, (420, 800)), ((.40, 1.60, 1.25), (0, 1.52, 0), 24, (640, 800)))): show(out + f"v{i}{n}.png", [(b, (0, 0), 0)], e, a, fv, s); ps.append(out + f"v{i}{n}.png")
    quick.row(ps, out + f"view_{n}.png"); ps = []
    for k in range(4): show(out + f"l{k}{n}.png", [(Baked(n, k), (0, 0), 0)], (1.3, 1.5, 4.0), (0, .87, 0), 25, (420, 800)); ps.append(out + f"l{k}{n}.png")
    quick.row(ps, out + f"forms_{n}.png"); z = b.pic; I = [Image.fromarray((np.clip(x, 0, 1) ** g * 255).astype(np.uint8)).convert("RGB").resize((700, 700)) for x, g in ((z["colour"], 1 / 2.2), (z["tint"], 1), (z["bump"], 1), (z["hollow"], 1))]; o = Image.new("RGB", (1400, 1400)); [o.paste(x, (i % 2 * 700, i // 2 * 700)) for i, x in enumerate(I)]; o.save(out + f"atlas_{n}.png")

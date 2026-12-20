"""One file for the page: export.py <person> <folder> -> <folder>/<person>.bin (meshes, bones), <person>_{cloth,skin}_*.webp, hair.webp, <person>_eye.webp
   x to her right, y up, z where she looks (Babylon's left-handed axes), metres, soles on y = 0. File: length of the head (u32), head as JSON, then the arrays, each at a multiple of 4."""
import sys, os, json
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
from cloth import norm
from outfit import Skin, tangents, smooth_w
from shoes import SOLE
import texel as T

Image.MAX_IMAGE_PIXELS = None


def tidy(C):
    """layers that lie under others give way, or they come through when she moves; what nobody sees goes"""
    from scipy.spatial import cKDTree
    v, n, part, f = C["v"].astype(float).copy(), C["n"].astype(float), C["part"].astype(int), C["f"]; st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); c, p = v[f].mean(1), part[f[:, 0]]; keep = np.ones(len(f), bool)
    sock = p == 50; shoe = v[(part == 40) | (part == 41)]; near = cKDTree(shoe[:, :2]).query_ball_point(c[sock][:, :2], .02); top = np.array([shoe[i, 2].max() if len(i) else -1 for i in near]); keep[sock] = (c[sock][:, 2] > top - .003) & (c[sock][:, 2] < .15); v[part == 50] -= n[part == 50] * .007
    legs = (part == 0) | ((part == 20) & (C["kind"] == 1)); keep[(p == 0) & (v[f][:, :, 2].min(1) > .905)] = False; v[legs] -= n[legs] * (.015 * st(.790, .860, v[legs][:, 2]) + .018 * st(.855, .900, v[legs][:, 2]))[:, None]
    tee = np.isin(part, (1, 11)); coat = part == 2; t = cKDTree(v[coat]); d, i = t.query(v[tee]); w = v[coat][i] - v[tee]; out = n[tee] * np.where(part[tee] == 11, -1, 1)[:, None]; cover = ((d < .07) & ((w * out).sum(1) > .2 * d)).astype(float); q = cKDTree(v[tee]).query(v[tee], 24)[1]
    for _ in range(4): cover = cover[q].mean(1)
    z = v[tee][:, 2]; away = v[tee] * [1 / .17 ** 2, 1 / .115 ** 2, 0]; away /= np.linalg.norm(away, axis=1)[:, None]; move = away * ((.010 + .007 * st(0, -.08, v[tee][:, 1])) * st(.905, .865, z))[:, None] - out * ((.011 + .013 * st(.91, .965, z) * st(1.22, 1.08, z)) * st(.35, .8, cover) * st(.88, .93, z) * st(1.30, 1.22, z))[:, None]          # the hem stands off the trousers, straight out
    inner = part[tee] == 11; j = cKDTree(v[tee][~inner]).query(v[tee][inner])[1]; move[inner] = move[~inner][j] - away[inner] * (.0025 * st(.93, .88, z[inner]))[:, None]; v[tee] += move   # the inside goes along with the outside, a little further in
    f = f[keep]; used = np.unique(f); mp = np.full(len(v), -1); mp[used] = np.arange(len(used)); print("tidied: %d triangles gone, shirt under the jacket %d of %d corners" % ((~keep).sum(), (cover > .5).sum(), tee.sum()))
    o = {k: a[used] for k, a in C.items() if len(a) == len(v)}; o["v"] = v[used]; o["f"] = mp[f]; return o


def swing(C, names, J):
    """weights of the clothes: the hem hangs on bones of its own, the cuffs go halfway with the hand"""
    C["v"] = v = C["v"].astype(float); kind = C["kind"]; W = np.hstack([C["W"], np.zeros((len(v), len(names) - C["W"].shape[1]))]); I = names.index; W /= W.sum(1, keepdims=True); trunk = [I(b) for b in ("hips", "spine1", "spine2", "chest", "thighL", "thighR")]
    st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    much = np.where((kind == 0) | (kind == 4), .85 * st(1.20, .95, v[:, 2]), 0) * W[:, trunk].sum(1) ** 2
    # the shirt has no hem bones: hips, spine and both thighs already fill the four places a corner has
    front = st(.03, -.06, v[:, 1]); left = st(-.03, .03, v[:, 0]); share = np.stack([front * left, front * (1 - left), 1 - front], 1); W *= (1 - much)[:, None]; W[:, [I("hemL"), I("hemR"), I("hemB")]] += much[:, None] * share
    for s in "LR":
        arm = J[I("hand" + s)] - J[I("farm" + s)]; l = np.linalg.norm(arm); d = (v - J[I("hand" + s)]) @ (arm / l); m = (np.isin(kind, (0, 4))) & (W[:, [I("farm" + s), I("ftw" + s), I("hand" + s)]].sum(1) > .6)
        short = max(0, d[m].max() - .036); up = short * st(-.21, .0, d) * m; v -= up[:, None] * (arm / l); d = d - up          # sleeves end at the root of the thumb, or the hand cuts through them
        cut = m & (d > -.06); c = J[I("hand" + s)] + d[:, None] * (arm / l); q = v - c; v[cut] = (c + q * 1.07)[cut]                                                  # and are a little wide there
        g = .62 * st(-.055, .0, d) * m; W *= (1 - g)[:, None]; W[:, I("hand" + s)] += g
        print("cuff", s, "%d corners go with the hand" % (g > .1).sum(), "end at %.3f" % d[m].max())
    return W


def main(name, to):
    os.makedirs(to, exist_ok=True); P = PEOPLE[name]; k = P["stature"]; place = lambda v: np.stack([-v[:, 0], v[:, 2] + SOLE, -v[:, 1]], 1) * k; turn = lambda n: np.stack([-n[:, 0], n[:, 2], -n[:, 1]], 1); sk = Skin(name); names = list(sk.n); rig = sk.rig
    H, HA, C, B = (np.load(f"{WORK}/{f}.npz") for f in (f"{name}_head", f"{name}_hair", f"{name}_cloth", "body")); J, par = [*rig.joint], [*rig.parent]; hd = names.index("head")
    for i, q in enumerate((0, 4, 8, 12)): names.append("tail%d" % (i + 1)); J.append(HA["mid"][q]); par.append(hd if i == 0 else len(names) - 2)
    for s in "LR": names.append("eye" + s); J.append(H["ec" + s]); par.append(hd)
    # what swings at the bottom of the jacket and the shirt: front left, front right, back
    sp = names.index("hips")
    for b, at in (("hemL", (.105, -.085, 1.20)), ("hemR", (-.105, -.085, 1.20)), ("hemB", (0, .085, 1.20))): names.append(b); J.append(np.array(at)); par.append(sp)
    nb = len(names); J = np.array(J); meshes, blob = {}, []

    def put(a):
        a = np.ascontiguousarray(a); at = sum(len(b) for b in blob); b = a.tobytes(); blob.append(b + b"\0" * (-len(b) % 4)); return at

    def mesh(key, v, n, t, uv, extra, W, f, **more):
        """extra: four numbers 0..1 of each corner; more: shifts (metres) of the corners when she blinks or smiles"""
        W = np.hstack([W, np.zeros((len(W), nb - W.shape[1]))]); i = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, i, 1); w /= np.maximum(w.sum(1), 1e-9)[:, None]; q = np.floor(w * 255 + .5).astype(int); q[:, 0] += 255 - q.sum(1); a = lambda x, w=0: np.round(np.clip(np.c_[x, np.zeros(len(x)) + w], -1, 1) * 32767).astype("<i2"); u = np.asarray(uv, float);
        e1, e2, d1, d2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], u[f[:, 1]] - u[f[:, 0]], u[f[:, 2]] - u[f[:, 0]]; dv = (e2 * d1[:, :1] - e1 * d2[:, :1]) * np.sign(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])[:, None]; side = np.zeros(len(v))
        for j in range(3): np.add.at(side, f[:, j], (np.cross(n[f[:, j]], t[f[:, j]]) * dv).sum(1))   # is the picture mirrored here?
        side = np.where(side < 0, -1, 1); assert u.min() > -1e-3 and u.max() < 1.001, (key, u.min(0), u.max(0))
        o = dict(corners=len(v), triangles=len(f), p=put(place(v).astype("<f4")), n=put(a(turn(n))), t=put(a(turn(t), side)), uv=put(np.round(np.clip(u, 0, 1) * 65535).astype("<u2")), k=put(np.round(np.clip(extra, 0, 1) * 255).astype("u1")), b=put(i.astype("u1")), w=put(q.astype("u1")), i=put(f.astype("<u4" if len(v) > 65535 else "<u2")), low=place(v).min(0).round(4).tolist(), high=place(v).max(0).round(4).tolist())
        for m, d in more.items(): o[m] = put((turn(d) * k).astype("<f4"))
        meshes[key] = o; print("%-6s %6d corners %6d triangles" % (key, len(v), len(f)))

    # ---- skin: face, back of the head and neck, hands. One picture: face left, back and hand on the right
    v, F, U = H["v"].astype(float), H["f"], H["u"].astype(float); parts = []; hb = np.zeros((len(v), len(sk.n)))
    t = np.zeros(len(v)); up = v[:, 2]; hb = sk.get(v, (sk.arm["L"] + sk.arm["R"] < .3) & (sk.v[:, 2] > 1.25) & (sk.v[:, 2] < 1.66)); jaw = T.smooth(1.40, 1.47, up + .25 * np.clip(-(v[:, 1] + .02), 0, .06)); hb *= (1 - jaw)[:, None]; hb[:, hd] += jaw
    from skin import L68, hairline
    l = v[L68] * 1e3; behind = hairline((v * 1e3)[None], l)[0]; atlas = lambda u, x, y, w, h: np.stack([(u[..., 0] * w + x) / 3, (u[..., 1] * h + y) / 2], -1)
    fc = np.concatenate([np.arange(0, 11144), np.arange(13226, 14034)]); tr, a, b = T.tri(F[fc]); q = np.ones(len(tr), bool); z = v[tr].mean(1)[:, 2] > 1.335 + .30 * np.clip(v[tr].mean(1)[:, 1], 0, .06); tr, a, b = tr[q & z], a[q & z], b[q & z]; uv = U[fc][a, b]; tile = np.floor(uv.mean(1)[:, 0] + 1e-6); tile = np.where(fc[a[:, 0]] >= 13226, 0, tile); uv[..., 0] -= tile[:, None]; uv = np.clip(uv, 0, 1); uv = np.where((tile == 0)[:, None, None], atlas(uv, 0, 0, 2, 2), atlas(uv, 2, 1, 1, 1))
    nh = T.normals(v, F[:14034]); key = np.c_[tr.ravel(), np.round(uv.reshape(-1, 2) * 8192)]; un, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); idx = tr.ravel()[first]; vv, uu, nn, ff = v[idx], uv.reshape(-1, 2)[first], nh[idx], inv.reshape(-1, 3); th = np.load(f"{WORK}/{name}_thick.npz"); ao = np.r_[th["ao"], np.ones(max(0, len(v) - len(th["ao"])))][idx]
    under = T.smooth(8, 22, behind[idx]) * (idx < 11144)                  # the scalp takes the colour of the hair: whatever shows between the locks
    parts.append((vv, nn, tangents(vv, nn, uu, ff), uu, np.c_[ao, under, np.zeros(len(vv)), np.ones(len(vv))], hb[idx], ff, H["m_blink"][idx], H["m_smile"][idx]))
    bv, bn = B["v1"].astype(float), T.normals(B["v1"].astype(float), B["f1"]); bt, a, b = T.tri(B["f1"]); u = B["u1"][a, b]; tl = np.floor(u.mean(1)); hand = (tl[:, 0] == 2) & ((tl[:, 1] == 0) | (tl[:, 1] == 2)); wr = {s: names.index("hand" + s) for s in "LR"}; far = np.min([((bv - J[wr[s]]) @ norm(J[names.index("farm" + s)] - J[wr[s]])) + 9 * (bv[:, 0] * k_ < 0) for s, k_ in (("L", 1), ("R", -1))], 0); keep = hand & (far[bt].mean(1) < .050); bt, u = bt[keep], u[keep] - tl[keep][:, None]; uv = atlas(np.clip(u, 0, 1), 2, 0, 1, 1); key = np.c_[bt.ravel(), np.round(uv.reshape(-1, 2) * 8192)]; un, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); bv = bv.copy(); t_ = T.smooth(-.034, .0, far)
    for s_ in 'LR': h_, x_ = J[wr[s_]], norm(J[names.index('farm' + s_)] - J[wr[s_]]); on_ = bv[:, 0] * (1 if s_ == 'L' else -1) > 0; q_ = bv - h_; al = (q_ @ x_)[:, None] * x_; bv[on_] = (h_ + al + (q_ - al) * (1 - .20 * t_)[:, None])[on_]      # the wrist gives way inside the sleeve
    idx = bt.ravel()[first]; ff = inv.ravel().reshape(-1, 3); vv, uu, nn = bv[idx], uv.reshape(-1, 2)[first], bn[idx]; parts.append((vv, nn, tangents(vv, nn, uu, ff), uu, np.c_[np.full(len(vv), .8), np.zeros((len(vv), 2)), np.ones(len(vv))], sk.W[idx].astype(float), ff, np.zeros_like(vv), np.zeros_like(vv)))
    at = 0; cat = [[] for _ in range(9)]
    for p in parts: [cat[i].append(x + (at if i == 6 else 0)) for i, x in enumerate(p)]; at += len(p[0])
    c = [np.concatenate(x) for x in cat]; mesh("skin", c[0], c[1], c[2], c[3], c[4], c[5], c[6], blink=c[7], smile=c[8])
    # ---- eyes: how much of the sky each point sees past the lids
    from embreex import rtcore_scene; from embreex.mesh_construction import TriangleMesh
    es = rtcore_scene.EmbreeScene(); ht = T.tri(F[np.r_[0:11144, 13226:14034]])[0]; TriangleMesh(es, v[ht].astype(np.float32)); rg = np.random.default_rng(3); E = []
    for s in "LR":
        ev, ef = H["ev" + s].astype(float), T.tri(H["ef"])[0]; en = T.normals(ev, H["ef"]); cn = H["ec" + s]; en *= np.sign((en * (ev - cn)).sum(1).mean()); g = np.cross(ev[ef[:, 1]] - ev[ef[:, 0]], ev[ef[:, 2]] - ev[ef[:, 0]]); fl = (g * en[ef].sum(1)).sum(1) < 0; ef = ef.copy(); ef[fl] = ef[fl][:, ::-1]; free = np.zeros(len(ev)); w = np.zeros(len(ev))
        for r in range(192): d = norm(rg.normal(0, 1, ev.shape)); d *= np.sign((d * en).sum(1))[:, None]; c_ = (d * en).sum(1) * (1 + .5 * d[:, 2]); h = es.run((ev + en * 2e-4).astype(np.float32), d.astype(np.float32), dists=np.full(len(ev), .08, np.float32), query="OCCLUDED"); free += c_ * (h < 0); w += c_
        W = np.zeros((len(ev), nb)); W[:, names.index("eye" + s)] = 1; front = ev[:, 1] < cn[1] + .004; ef = ef[front[ef].any(1)]; eu = np.clip(H["eu"].astype(float), 0, 1); E.append((ev, en, tangents(ev, en, eu, ef), eu, np.c_[free / w, np.full(len(ev), s == "L"), np.zeros(len(ev)), np.ones(len(ev))], W, ef))
    n0 = len(E[0][0]); c = [np.concatenate([a, b + (n0 if i == 6 else 0)]) for i, (a, b) in enumerate(zip(*E))]; mesh("eyes", *c)
    # ---- the line of water at the lower lid
    tf = T.tri(F[24692:25018])[0]; ids = np.unique(tf); mp = np.full(len(v), -1); mp[ids] = np.arange(len(ids)); tn = T.normals(v, F[24692:25018])[ids]; W = np.zeros((len(ids), nb)); W[:, hd] = 1; mesh("tear", v[ids], tn, norm(np.cross(tn, [0, 0, 1.])), np.full((len(ids), 2), .5), np.ones((len(ids), 4)), W, mp[tf], blink=H["m_blink"][ids])
    # ---- hair, brows, lashes in one: extra = on top, root to tip, lighter or darker, how much is there; tail bones along the tail
    h = {k_[2:]: HA[k_] for k_ in HA.files if k_[:2] == "h_"}; b = {k_[2:]: HA[k_] for k_ in HA.files if k_[:2] == "b_"}; W = np.zeros((len(h["v"]), nb)); q = np.clip(h["tail"].astype(float), 0, 1); x = np.clip(q * 4 - .1, 0, 3.0); i = np.minimum(x.astype(int), 2); fr = x - i; n = np.arange(len(q)); t1 = names.index("tail1"); W[n, t1 + i] += 1 - fr; W[n, t1 + i + 1] += fr; on = q <= 0; W[on] = 0; W[on, hd] = 1
    he = np.c_[h["occ"], h["root"], np.clip(h["tint"] / 5 + .5, .13, 1), h["fade"]]; Wb = np.zeros((len(b["v"]), nb)); Wb[:, hd] = 1; be = np.c_[np.full(len(b["v"]), .9), b["root"], np.full(len(b["v"]), .05), np.ones(len(b["v"]))]
    lv, ln, lu, y, lf = HA["l_v"].astype(float), HA["l_n"].astype(float), HA["l_uv"], HA["l_y"], HA["l_f"]; lt = norm(np.cross(ln, [1., 0, 0])); Wl = np.zeros((len(lv), nb)); Wl[:, hd] = 1; le = np.c_[np.full(len(lv), .7), y, np.zeros(len(lv)), np.ones(len(lv))]      # number 3 at 0: lash, at .05: brow
    z = [np.zeros((len(a), 3)) for a in (h["v"], b["v"])]; n1, n2 = len(h["v"]), len(h["v"]) + len(b["v"]); mesh("hair", np.vstack([h["v"], b["v"], lv]), np.vstack([h["n"], b["n"], ln]), np.vstack([h["t"], b["t"], lt]), np.vstack([h["uv"], b["uv"], lu]), np.vstack([he, be, le]), np.vstack([W, Wb, Wl]), np.vstack([h["f"], b["f"] + n1, lf + n2]), blink=np.vstack(z + [HA["l_blink"]]))
    C = tidy({q: C[q] for q in C.files}); C["W"] = swing(C, names, J)
    mesh("cloth", C["v"], C["n"], C["t"], C["uv"], np.c_[C["kind"] / 8, C["inside"], np.zeros(len(C["v"])), np.ones(len(C["v"]))], C["W"], C["f"])
    for m in meshes.values(): pass
    head = json.dumps(dict(bones=[dict(name=n, parent=int(p), at=place(j[None])[0].round(5).tolist()) for n, p, j in zip(names, par, J)], meshes=meshes, height=round(float((1.6413 + SOLE) * k), 3), hair=P["hair"]["color"], iris=P["iris"]), separators=(",", ":")).encode(); head += b" " * (-len(head) % 4); open(f"{to}/{name}.bin", "wb").write(np.uint32(len(head)).tobytes() + head + b"".join(blob)); print("%.1f MB, %d bones, %d triangles" % (sum(map(len, blob)) / 1e6, nb, sum(m["triangles"] for m in meshes.values())))
    # ---- pictures
    op = lambda f: Image.open(f"{WORK}/{f}.png")
    if "nopic" in sys.argv: return
    web = lambda im, f, q=86, **o: (im.save(f"{to}/{f}.webp", quality=q, method=6, **o), print("%-22s %s %.2f MB" % (f, im.size, os.path.getsize(f"{to}/{f}.webp") / 1e6)))[0]
    web(op(f"{name}_cloth_c"), f"{name}_cloth_c", 94); web(op(f"{name}_cloth_n"), f"{name}_cloth_n", 92)
    def sheet(e, S=1024):
        o = np.zeros((2 * S, 3 * S, 3), np.uint8)
        for tag, x, y, w in (("face", 0, 0, 2), ("back", 2, 0, 1), ("b2", 2, 1, 1)):
            r = lambda q: np.stack([np.asarray(c.resize((w * S, w * S), Image.LANCZOS)) for c in op(f"{name}_skin_{tag}_{q}").split()], -1)   # each by itself: PIL multiplies by the fourth
            if e == "c": a = r("c")
            elif e == "n": a = r("n").copy(); a[..., 2] = r("m")[..., 1]
            else: m = r("m"); a = np.stack([m[..., 0], m[..., 2], m[..., 3] if m.shape[2] > 3 else m[..., 2] * 0], -1)
            o[y * S:(y + w) * S, x * S:(x + w) * S] = a[..., :3]
        return Image.fromarray(o)
    web(sheet("c"), f"{name}_skin_c", 95); web(sheet("n"), f"{name}_skin_n", 93); web(sheet("m", 512), f"{name}_skin_m", 90, lossless=True)
    a = np.asarray(op("hair_atlas")); web(Image.fromarray(a[..., [0, 1, 3]]), "hair", 90); a = np.asarray(op(f"{name}_eye")); web(Image.fromarray(a[..., :3]).resize((1024, 1024)), f"{name}_eye", 90); web(Image.fromarray(a[..., 3]).resize((512, 512)).convert("RGB"), f"{name}_eye_h", 90)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

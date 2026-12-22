"""The heads of the near crowd for the part `people`: ICT's head that blender/people/heads.py fitted onto a look made for the near view
(blender/people/close.py), posed as close.py posed the body, in the look's own frame (the frame of its baked form, soles on y = 0).

Skin on skin.py's two sheets (family `skin`, as the player's), eyes with the iris on its plane under a cornea of its own, the line of water along
the lower lids, lashes as ribbons. The look's body takes the head's skin tone where they meet (colour_match)."""
import importlib.util, json, os, pickle, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import people_her  # noqa: E402
import people_mesh  # noqa: E402

CROWD = Path.home() / "scratch-ref/sf-drive/work/people"
PW = Path.home() / "scratch-ref/sf-drive/work/player"
CODE = Path(__file__).resolve().parents[2] / "blender"
R_CP = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
FACE_F, BACK_F = (0, 9230), (9230, 11144)                    # skin.py's sheets, by ICT's faces
TEAR = (24692, 25018)
SKIN_P = people_her.SKIN_P


def _player(mod):
    """a module of blender/player by a name of its own (blender/people has a hair.py too)"""
    sys.path.append(str(CODE / "player"))
    spec = importlib.util.spec_from_file_location("player_" + mod, CODE / "player" / f"{mod}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def matrices(name):
    """the 24 bones' matrices of the pose close.py gave the look (from its pickles, kept beside the fit once found)"""
    f = CROWD / f"near/{name}_pose.npz"
    if f.exists():
        return np.load(f)["M"]
    NAMES = ["hips", "spine", "chest", "neck", "head", "clavL", "uarmL", "farmL", "handL", "clavR", "uarmR", "farmR", "handR",
             "thighL", "shinL", "footL", "toeL", "thighR", "shinR", "footR", "toeR", "bag", "tail", "spare"]
    J = pickle.load(open(CROWD / f"stand/{name}_c.pkl", "rb"))["J"]
    T, Q = pickle.load(open(CROWD / f"posed/{name}_c.pkl", "rb"))["rest"]
    M = np.stack([np.c_[T[n], Q[n] - T[n] @ J[n]] for n in NAMES])
    np.savez(f, M=M)
    return M


def skinned(W, M, x):
    A = np.einsum("vb,bij->vij", W, M)
    return np.einsum("vij,vj->vi", A[:, :, :3], x) + A[:, :, 3]


def tris(q):
    """ICT's faces (quads, -1 in the fourth corner of a triangle) as triangles, with the corner numbers of each (for the uv per corner)"""
    tri = q[:, 3] < 0
    f = np.vstack([q[tri][:, :3], q[~tri][:, [0, 1, 2]], q[~tri][:, [0, 2, 3]]])
    idx = np.r_[np.flatnonzero(tri), np.flatnonzero(~tri), np.flatnonzero(~tri)]
    cor = np.vstack([np.tile([0, 1, 2], (tri.sum(), 1)), np.tile([0, 1, 2], ((~tri).sum(), 1)), np.tile([0, 2, 3], ((~tri).sum(), 1))])
    return f, idx, cor


def vertex_normals(v, f):
    n = np.zeros_like(v); c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for j in range(3):
        np.add.at(n, f[:, j], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def srgb(x): return np.where(x < .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def linear(x): return np.where(x < .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def head(name, out, gain=None, body=0, hair=None, most=90000, skin=None):
    """the head of the near look `name`: (V, N, U, F, names, mats, info, X) in the look's posed frame, before the look's scale. hair: its colour
    (linear), for the cards over the look's hair (cards()), as many as `most` triangles leave beside the body's (`body`) and the head's; skin: if given, the
    triangles of face and neck thinned to as many (people_mesh.slim); X: the vertex words (family `hair`: card | lightness << 16; 0 elsewhere)"""
    D = np.load(PW / f"near_{name}_head.npz"); fit = np.load(CROWD / f"near/{name}_fit.npz"); M = matrices(name); t = fit["t"]; W = fit["W"].astype(float)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    tag = f"near_{name}"
    pz = CROWD / f"near/{name}_posed.npz"                     # heads.py pose: posed, its neck under the collar
    v = np.load(pz)["v"] if pz.exists() else skinned(W, M, (D["v"] - t) @ R_CP)
    hd = M[4]
    rigid = lambda p: p @ hd[:, :3].T + hd[:, 3]
    files = pictures(name, out, gain)
    V, N, U, F, T = [], [], [], [], []; mats = {}; at = 0
    # skin: ICT's faces as heads.py kept them, the corners doubled where the uv is not one
    q = D["f"][D["keep_f"]]; f, idx, cor = tris(q); uvc = D["u"][D["keep_f"]][idx[:, None], cor]          # (n, 3, 2)
    back = np.isin(D["keep_f"][idx], np.arange(*BACK_F))
    uvc = uvc.copy(); uvc[back, :, 0] -= 1
    allf, _, _ = tris(D["f"][D["keep_f"]])
    vn = vertex_normals(v, allf)
    key = np.c_[f.ravel(), np.round(uvc.reshape(-1, 2) * 8192).astype(np.int64), np.repeat(back, 3)]
    un, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    corner = f.ravel()[first]
    sv, sn, su = v[corner], vn[corner], uvc.reshape(-1, 2)[first]
    sf = inv.ravel().reshape(-1, 3)
    su = np.c_[su[:, 0], 1 - su[:, 1]]                          # the engine counts v from the top row
    names = np.where(back, f"{tag} head and neck", f"{tag} face")
    sn = people_mesh.normals(sv, sf, people_mesh.weld(sv), ref=sn)       # one normal where the sheets meet (no division: 90k triangles a person)
    if skin is not None and len(sf) > skin:                              # fewer where it is flat; the corners left keep their normal and uv
        sf, names = people_mesh.slim(sf, names, skin, sv)
        u_, inv = np.unique(sf, return_inverse=True); sv, sn, su, sf = sv[u_], sn[u_], su[u_], inv.reshape(-1, 3)
    for which, fl in (("face", "face"), ("head and neck", "back")):
        mats[f"{tag} {which}"] = dict(kind="skin", family="skin", files=files[fl], rough=1, metal=0, p=SKIN_P)
    V.append(sv); N.append(sn); U.append(su); F.append(sf); T.append(names); at += len(sv)
    # eyes: eyeball.py's balls, rigid with the head; the iris onto its plane, a cornea over it
    ev, ef, eu, sides = [], [], [], []
    for k, s in enumerate("LR"):
        e = rigid((D["ev" + s] - t) @ R_CP); ff, _, _ = tris(D["ef"])
        ev.append(e); ef.append(ff + sum(len(x) for x in ev[:-1])); eu.append(D["eu"]); sides.append(np.full(len(e), k))
    ev, ef, eu, sides = np.vstack(ev), np.vstack(ef), np.vstack(eu), np.concatenate(sides)
    en = vertex_normals(ev, ef)
    c_ = np.stack([ev[sides == k].mean(0) for k in (0, 1)])[sides]
    en *= np.sign(((ev - c_) * en).sum(1, keepdims=True) + 1e-12)
    e2, n2, f2, nm, cv, cn, cu, cf = people_her.eyes(eu, ev, en, ef, sides)
    V.append(cv); N.append(cn); U.append(cu); F.append(cf + at); T.append(np.full(len(cf), f"{tag} cornea")); at += len(cv)
    V.append(e2); N.append(n2); U.append(np.c_[eu[:, 0], 1 - eu[:, 1]]); F.append(f2 + at); T.append(np.full(len(f2), f"{tag} eyes")); at += len(e2)
    mats[f"{tag} eyes"] = dict(kind="eyes", files=files["eyes"], rough=1, metal=0)
    mats[f"{tag} cornea"] = dict(kind="eyes", files=(None, None), rough=.02, metal=0, base=[.98, .98, .98], flags=["glass"])
    # the line of water along the lower lids
    tf, _, _ = tris(D["f"][TEAR[0]:TEAR[1]]); ids = np.unique(tf); mp = np.full(len(v), -1); mp[ids] = np.arange(len(ids))
    V.append(v[ids]); N.append(vertex_normals(v, tf)[ids]); U.append(np.full((len(ids), 2), .5)); F.append(mp[tf] + at); T.append(np.full(len(tf), f"{tag} tear line")); at += len(ids)
    mats[f"{tag} tear line"] = dict(kind="eyes", files=(None, None), rough=.03, metal=0, base=[1, 1, 1], flags=["glass"])
    # lashes: blender/player/hair.py's, ribbons over ICT's strips
    ph = _player("hair")
    lv, ln, lb, lf, solid = ph.lashes(D, np.random.default_rng(sum(map(ord, name))))
    lv = rigid((lv - t) @ R_CP); ln = ((ln @ R_CP) @ hd[:, :3].T)
    V.append(lv); N.append(ln / np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-9)); U.append(np.full((len(lv), 2), .5)); F.append(lf + at); T.append(np.full(len(lf), f"{tag} lashes")); at += len(lv)
    mats[f"{tag} lashes"] = dict(kind="lashes", files=files["lashes"], rough=1, metal=0, base=[.5, .5, .5])
    X = [np.zeros(at, np.uint32)]; ncards = 0; left = 0
    if hair is not None:
        r = cards(name, most - body - sum(len(f) for f in F), seed=sum(map(ord, name)))
        if r is not None:
            cv, cn, cu, cf, cid, left = r; rg = np.random.default_rng(sum(map(ord, name)) + 7)
            V.append(cv); N.append(cn); U.append(cu); F.append(cf + at); T.append(np.full(len(cf), f"{tag} hair")); at += len(cv)
            light = np.clip(np.round(128 + 34 * rg.normal(size=cid.max() + 1)), 70, 200).astype(np.uint32)
            X.append((cid.astype(np.uint32) & 0xffff) | (light[cid] << 16)); ncards = int(cid.max())
            mats[f"{tag} hair"] = dict(kind="hair", family="hair", files=card_picture(out), rough=1, metal=0, base=[float(c) for c in hair], p=HAIR_P)
    V, N, U, F, T = np.concatenate(V), np.concatenate(N), np.concatenate(U), np.concatenate(F), np.concatenate(T)
    return V, N, U, F, T, mats, dict(triangles=len(F), skin=int((np.char.find(T.astype(str), "face") >= 0).sum()), cards=ncards, cards_left=int(left)), np.concatenate(X)


ATLAS = PW / "hair_atlas.png"                                  # blender/player/hair_atlas.py: eight columns of strands, root at the top
HAIR_P = [0.38, 0.92, 0.30, 0.36, 0, 0, 0, 0, 0, 0, 0, 0]       # family `hair`: melanin, redness, roughness along, across


def cards(name, most, seed=0, layers=2.6, cell=.003):
    """the look's hair as cards of single strands on the crowd's surface of hair (which stays beneath, closed, so nothing shows through). The locks
    of blender/people/hair.py run under that surface (5 to 15 mm, it is their union, smoothed, and the cover of the scalp), so each is laid onto
    it along its own way; a card is taken where the surface has fewer than `layers` cards yet (cells of 3 mm), each a little over those before
    it. As wide as four of its lock, tapering, painted with the strands of a column of the atlas, the tip where the strands end. Posed as the
    surface is (its nearest corner's weights). Returns (V, N, U, F, card of each corner from 1, triangles not taken) in the look's posed frame, or
    None; most: triangles"""
    from scipy.spatial import cKDTree
    s = pickle.load(open(CROWD / f"stand/{name}_c.pkl", "rb")); hp = [q for q in s["pieces"] if q["kind"] == "hair" and q.get("locks") is not None]
    if not hp:
        return None
    h = hp[0]; L = h["locks"]; X, NX, WX = h["x"], h["n"], h["W"].astype(float); WX /= np.maximum(WX.sum(1, keepdims=True), 1e-9)
    T = cKDTree(X); rg = np.random.default_rng(seed); M = matrices(name)
    order = np.lexsort((L["s"], L["i"])); _, start = np.unique(L["i"][order], return_index=True); stop = np.r_[start[1:], len(order)]
    locks = []
    for a, b in zip(start, stop):
        k = order[a:b]; s_ = L["s"][k]
        if len(k) >= 3 and s_[-1] - s_[0] >= .012:
            d, j = T.query(L["c"][k]); locks.append((np.median(((X[j] - L["c"][k]) * NX[j]).sum(1)), k))
    locks.sort(key=lambda x: x[0] + rg.uniform(0, .004))                      # the outer first, a little shuffled
    cnt = {}; V, N, U, F, Wv, C = [], [], [], [], [], []; n = 0; tri = 0; left = 0
    for _, k in locks:
        c, r, s_ = L["c"][k], L["r"][k], L["s"][k]; length = s_[-1] - s_[0]
        m = int(np.clip(length / .009, 2, 12)) + 1; t = np.linspace(s_[0], s_[-1], m)
        c = np.stack([np.interp(t, s_, c[:, j]) for j in range(3)], 1); r = np.interp(t, s_, r)
        d, j = T.query(c, workers=8); o = NX[j]; dep = ((X[j] - c) * o).sum(1)
        p = c + o * np.maximum(dep, 0)[:, None]
        key = [tuple(x) for x in np.floor(p / cell).astype(np.int64)]; have = np.array([cnt.get(q, 0) for q in key])
        if have.mean() >= layers:
            continue
        if tri + 2 * (m - 1) > most:
            left += 2 * (m - 1); continue
        for q in key: cnt[q] = cnt.get(q, 0) + 1
        p = p + o * (.0005 + .0007 * have.mean())                              # over the cards that lie there already
        tg = np.gradient(p, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        sd = np.cross(tg, o); sd /= np.maximum(np.linalg.norm(sd, axis=1, keepdims=True), 1e-9)
        tw = rg.normal(0, .22); sd = sd * np.cos(tw) + o * np.sin(tw)                            # a card lies a little on edge, as locks do
        q_ = np.linspace(0, 1, m); w = np.clip(np.median(r) * 4.2, .0035, .0085) * rg.uniform(.85, 1.2) * (1 - .55 * q_ ** 1.6)
        col = int(rg.choice((2, 3, 3, 4))); u0 = rg.uniform(0, .68); span = float(np.clip(w[0] / .020, .18, .32))
        tip = rg.uniform(.86, .97); root = max(0., tip - length / .11); uu = (col + .02 + .96 * np.array([u0, u0 + span])) / 8
        V.append(np.stack([p - sd * w[:, None] / 2, p + sd * w[:, None] / 2], 1).reshape(-1, 3))
        nn = np.stack([o - sd * .25, o + sd * .25], 1).reshape(-1, 3); N.append(nn / np.linalg.norm(nn, axis=1, keepdims=True))
        U.append(np.stack(np.broadcast_arrays(uu[None, :], (root + (tip - root) * q_)[:, None]), -1).reshape(-1, 2))
        i = np.arange(m - 1) * 2 + n; F.append(np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)]))
        Wv.append(np.repeat(WX[j], 2, axis=0)); n += 2 * m; tri += 2 * (m - 1); C.append(np.full(2 * m, len(C) + 1))
    if not V:
        return None
    V, N, U, F, Wv = np.vstack(V), np.vstack(N), np.vstack(U), np.vstack(F), np.vstack(Wv)
    A = np.einsum("vb,bij->vij", Wv, M[:Wv.shape[1]])
    Vp = np.einsum("vij,vj->vi", A[:, :, :3], V) + A[:, :, 3]; Np = np.einsum("vij,vj->vi", A[:, :, :3], N); Np /= np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-9)
    return Vp, Np, U, F, np.concatenate(C), left


def card_picture(out):
    """the atlas's strands, alpha as the atlas has it, full size (a strand is a texel): the cards' picture, one for all. Grey round 1, the shade
    of each strand: the family `hair` takes its colour from the material (the hair's) and from the card's word, only the alpha from here"""
    files = ("near_hair_cards_c.webp", "near_hair_cards_d.webp")
    if not (out / files[0]).exists() or (out / files[0]).stat().st_mtime < ATLAS.stat().st_mtime:
        a = np.asarray(Image.open(ATLAS).convert("RGBA")).astype(np.float32) / 255
        c = srgb(np.clip(np.repeat(.75 + .5 * a[..., :1], 3, -1), 0, 1))
        Image.fromarray(np.round(np.concatenate([c, a[..., 3:]], -1) * 255).astype(np.uint8), "RGBA").save(out / files[0], lossless=True, method=4, exact=True)
        d = np.zeros((64, 64, 4), np.float32); d[..., 0] = d[..., 1] = .5; d[..., 2] = .42
        Image.fromarray(np.round(d * 255).astype(np.uint8), "RGBA").save(out / files[1], lossless=True)
    return files


def pictures(name, out, gain=None):
    """the sheets of skin.py (face 2048, back of the head and neck 1024), the eye of eye.py, a solid picture for the lashes; gain: the skin's colour
    times this (linear), so that it meets the body's"""
    out.mkdir(parents=True, exist_ok=True); tag = f"near_{name}"
    rd = lambda f: np.asarray(Image.open(f)).astype(np.float32) / 255
    save_d = lambda a, f: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), "RGBA").save(out / f, lossless=True, method=4, exact=True)
    files = {}
    g = np.ones(3) if gain is None else np.asarray(gain, float)
    for sheet in ("face", "back"):
        c = rd(PW / f"{tag}_skin_{sheet}_c.png")[..., :3]; n, m = rd(PW / f"{tag}_skin_{sheet}_n.png"), rd(PW / f"{tag}_skin_{sheet}_m.png")
        c = srgb(np.clip(linear(c) * g, 0, 1))
        Image.fromarray(np.round(c * 255).astype(np.uint8)).save(out / f"{tag}_skin_{sheet}_c.webp", quality=94, method=6)
        save_d(np.stack([n[..., 0], 1 - n[..., 1], np.clip(m[..., 0], .2, 1), m[..., 2]], 2), f"{tag}_skin_{sheet}_d.webp")
        files[sheet] = (f"{tag}_skin_{sheet}_c.webp", f"{tag}_skin_{sheet}_d.webp")
    Image.open(PW / f"{tag}_eye.png").convert("RGB").save(out / f"{tag}_eye_c.webp", quality=94, method=6)
    e = np.asarray(Image.open(PW / f"{tag}_eye.png")).shape
    yy, xx = (np.mgrid[:e[0], :e[1]] + .5) / np.array(e[:2])[:, None, None]
    rr = np.hypot(xx - .5, yy - .5)
    save_d(np.stack([np.full(e[:2], .5), np.full(e[:2], .5), np.where(rr < people_her.IRIS, .45, .12), np.zeros(e[:2])], 2), f"{tag}_eye_d.webp")
    files["eyes"] = (f"{tag}_eye_c.webp", f"{tag}_eye_d.webp")
    P = json.load(open(PW / f"{tag}.json")); hc = np.array(P["hair"]["color"], float) * .6
    Image.fromarray(np.round(np.tile(srgb(np.clip(hc, 0, 1)), (8, 8, 1)) * 255).astype(np.uint8)).save(out / f"{tag}_lash_c.webp", lossless=True)
    save_d(np.tile([.5, .5, .5, 0], (8, 8, 1)), f"{tag}_lash_d.webp")
    files["lashes"] = (f"{tag}_lash_c.webp", f"{tag}_lash_d.webp")
    return files


def neck_colour(name):
    """the mean colour (linear) of the head's skin in a band above its lower edge, as skin.py painted it"""
    D = np.load(PW / f"near_{name}_head.npz"); tag = f"near_{name}"
    q = D["f"][D["keep_f"]]; f, idx, cor = tris(q); uvc = D["u"][D["keep_f"]][idx[:, None], cor]
    v = D["v"]; rel = v - np.array([0, -.1135, 1.5335]); c = rel[f].mean(1)
    low = c[:, 2] < np.percentile(c[:, 2], 4) + .02
    out = []
    for sheet, rng_ in (("face", FACE_F), ("back", BACK_F)):
        img = linear(np.asarray(Image.open(PW / f"{tag}_skin_{sheet}_c.png").convert("RGB")).astype(np.float32) / 255)
        k = low & np.isin(D["keep_f"][idx], np.arange(*rng_))
        u = uvc[k].mean(1); u[:, 0] -= sheet == "back"
        S = img.shape[0]; px = np.clip((u[:, 0] * S).astype(int), 0, S - 1); py = np.clip(((1 - u[:, 1]) * S).astype(int), 0, S - 1)
        out.append(img[py, px])
    return np.vstack(out).mean(0)


def edge(name):
    """where the head's skin ends, posed (the look's frame before its scale): the corners of the lowest 2 cm of ICT's neck"""
    D = np.load(PW / f"near_{name}_head.npz"); fit = np.load(CROWD / f"near/{name}_fit.npz"); M = matrices(name)
    W = fit["W"].astype(float); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    f, _, _ = tris(D["f"][D["keep_f"]]); ids = np.unique(f); z = D["v"][ids, 2]
    low = ids[z < np.percentile(z, 3) + .02]
    pz = CROWD / f"near/{name}_posed.npz"
    return np.load(pz)["v"][low] if pz.exists() else skinned(W[low], M, (D["v"][low] - fit["t"]) @ R_CP)

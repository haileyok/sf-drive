"""The player for the part `people`: the figure the game draws (blender/player/export.py -> work/player/pub/girl.bin), posed on the CPU as she stands
at ease in the game (src/player/moves.ts `standing`, rig.ts, the hands of `fingers`), legs reaching the feet by two-bone IK. Used by people.py."""
import json, math, struct
from pathlib import Path

import numpy as np
from PIL import Image

import people_mesh

PLAYER = Path.home() / "scratch-ref/sf-drive/work/player"
PUB = PLAYER / "pub"

# standing at ease with the weight on the left leg (moves.ts): degrees about x (forward down), y (to the right), z (left side down), z then x then y
EASE = {"hips": [2, -4, -4.5], "spine1": [-3, 1, 3], "spine2": [0, 1, 2.6], "chest": [1.5, 2, 1.6], "neck": [3, 0, -1], "head": [-3.5, 1, -2.2],
        "clavL": [0, 0, 1], "uarmL": [2, 0, 7], "farmL": [-6, 0, 16], "handL": [13, 0, 8],
        "clavR": [0, 0, 0], "uarmR": [4, 0, -13], "farmR": [-9, 0, -16], "handR": [12, 0, -8]}
EASE_HIPS = [-0.036, -0.012, 0.004]
# standing by her car: the left arm a little out from the body, so that the hand is near the door
BY_THE_CAR = {"uarmL": [2, 0, 1], "farmL": [-10, 0, 14], "handL": [10, 0, 4]}   # z: below 0 the left arm goes out
EASE.update(BY_THE_CAR)
#        beside  ahead  h  pitch  yaw  roll toe knee
FEET = {"L": [-0.074, -0.012, 0, 0, -0.02, 0, 0, -0.04], "R": [0.092, 0.045, 0, 0, 0.12, 0, 0, 0.16]}


def ease_q(x, y, z):
    x, y, z = (math.radians(a) / 2 for a in (x, y, z))
    sx, cx, sy, cy, sz, cz = math.sin(x), math.cos(x), math.sin(y), math.cos(y), math.sin(z), math.cos(z)
    return np.array([sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz])


def about(v, deg):
    a = math.radians(deg) / 2
    v = np.asarray(v, float)
    return np.array([*(v * math.sin(a)), math.cos(a)])


def times(a, b):
    return np.array([a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                     a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])


def matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) or 1)


class Her:
    def __init__(self):
        b = (PUB / "girl.bin").read_bytes()
        n = struct.unpack_from("<I", b)[0]
        self.head = h = json.loads(b[4:4 + n])
        base = 4 + n                                          # the head is padded to 4 bytes, and n counts the padding
        self.bones = h["bones"]
        self.names = [x["name"] for x in self.bones]
        self.parent = [x["parent"] for x in self.bones]
        self.at = np.array([x["at"] for x in self.bones], float)
        self.meshes = {}
        for key, m in h["meshes"].items():
            c, t = m["corners"], m["triangles"]
            a = lambda off, dt, k: np.frombuffer(b, dt, c * k, base + off)
            self.meshes[key] = dict(
                p=a(m["p"], "<f4", 3).reshape(-1, 3).astype(float), n=a(m["n"], "<i2", 4).reshape(-1, 4)[:, :3] / 32767.0,
                t=a(m["t"], "<i2", 4).reshape(-1, 4) / 32767.0, uv=a(m["uv"], "<u2", 2).reshape(-1, 2) / 65535.0, k=a(m["k"], "u1", 4).reshape(-1, 4) / 255.0,
                b=a(m["b"], "u1", 4).reshape(-1, 4).astype(int), w=a(m["w"], "u1", 4).reshape(-1, 4) / 255.0,
                f=np.frombuffer(b, "<u4" if c > 65535 else "<u2", t * 3, base + m["i"]).reshape(-1, 3).astype(np.int64))
        self.hair_colour = h["hair"]

    def idx(self, name):
        return self.names.index(name)

    def pose(self):
        """turns and places of all bones standing at ease: a matrix (3 x 4) for each"""
        nb = len(self.names)
        q = np.tile([0, 0, 0, 1.0], (nb, 1))
        for k, v in EASE.items():
            q[self.idx(k)] = ease_q(*v)
        self.fingers(q)
        g = np.zeros((nb, 4))
        p = np.zeros((nb, 3))
        for i in range(nb):                                  # parents come first in the list
            j = self.parent[i]
            if j < 0:
                g[i], p[i] = q[i], self.at[i] + EASE_HIPS
            else:
                g[i] = times(g[j], q[i])
                p[i] = p[j] + matrix(g[j]) @ (self.at[i] - self.at[j])
        M = np.zeros((nb, 3, 4))
        for i in range(nb):
            R = matrix(g[i])
            M[i, :, :3], M[i, :, 3] = R, p[i] - R @ self.at[i]
        for s in "LR":
            self.leg(M, s)
        return M

    def leg(self, M, s):
        th, sh, ft, to = (self.idx(k + s) for k in ("thigh", "shin", "foot", "toe"))
        at = self.at
        H = M[0][:, :3] @ at[th] + M[0][:, 3]                 # the hip joint goes with the hips
        f = FEET[s]
        A = np.array([f[0], at[ft][1] + f[2], at[ft][2] + f[1]])
        l1, l2 = np.linalg.norm(at[sh] - at[th]), np.linalg.norm(at[ft] - at[sh])
        d = min(np.linalg.norm(A - H), (l1 + l2) * .9995)
        u = unit(A - H)
        A = H + u * d
        hint = np.array([math.sin(f[7] * .5), 0, math.cos(f[7] * .5)])
        bend = unit(hint - u * (u @ hint))
        a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        K = H + u * a + bend * math.sqrt(max(l1 * l1 - a * a, 0))

        def frame(y, fwd):
            y = unit(y)
            z = unit(fwd - y * (y @ fwd))
            return np.stack([np.cross(y, z), y, z], 1)
        fw = np.array([0, 0, 1.0])
        Rt = frame(K - H, bend) @ frame(at[sh] - at[th], fw).T
        Rs = frame(A - K, bend) @ frame(at[ft] - at[sh], fw).T
        yaw = f[4]                                            # towards her right is positive, as in the game
        Rf = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        for i, R, P in ((th, Rt, H), (sh, Rs, K), (ft, Rf, A), (to, Rf, A + Rf @ (at[to] - at[ft]))):
            M[i, :, :3], M[i, :, 3] = R, P - R @ at[i]

    def fingers(self, q, c=0.0):
        """the hands hanging at ease (moves.ts `fingers` with closed = 0)"""
        at = lambda n: self.at[self.idx(n)]
        for s, k in (("L", 1), ("R", -1)):
            m = unit(at("middle2" + s) - at("middle1" + s))
            across = at("index1" + s) - at("pinky1" + s)
            palm = unit(np.cross(across, m))
            if palm[0] * k < 0:
                palm = -palm
            for f, a, b, spread in (("index", 22, 34, 3), ("middle", 30, 42, 0), ("ring", 36, 46, -3), ("pinky", 40, 46, -7)):
                d = unit(at(f + "2" + s) - at(f + "1" + s))
                flat = unit(d - palm * (d @ palm))
                side = math.degrees(math.asin(max(-1, min(1, np.cross(flat, m) @ palm))))
                bend = unit(np.cross(m, palm))
                q[self.idx(f + "1" + s)] = times(about(bend, a + 34 * c), about(palm, side * .9 + spread * k))
                q[self.idx(f + "2" + s)] = about(unit(np.cross(d, palm)), b + 34 * c)
            t = unit(at("thumb2" + s) - at("thumb1" + s))
            to = unit(m + palm * (.34 + .25 * c) + unit(across) * .10)
            ax = np.cross(t, to)
            far = math.degrees(math.asin(min(1, np.linalg.norm(ax))))
            q[self.idx("thumb1" + s)] = about(unit(ax), far * .95)
            q[self.idx("thumb2" + s)] = about(unit(np.cross(t, palm)), 12 + 22 * c)

    def skinned(self):
        """every mesh posed: key -> (positions, normals)"""
        M = self.pose()
        out = {}
        for key, m in self.meshes.items():
            A = np.einsum("vk,vkij->vij", m["w"], M[m["b"]])
            v = np.einsum("vij,vj->vi", A[:, :, :3], m["p"]) + A[:, :, 3]
            n = np.einsum("vij,vj->vi", A[:, :, :3], m["n"])
            out[key] = (v, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
        return out


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def pictures(her, out):
    """her pictures in the engine's two: colour (sRGB, alpha = how much hair) and detail (normal along u and v, roughness, metal)"""
    out.mkdir(parents=True, exist_ok=True)
    rd = lambda f: np.asarray(Image.open(f)).astype(np.float32) / 255
    save_c = lambda a, f: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(out / f, quality=95, method=6, exact=True)
    save_d = lambda a, f: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), "RGBA").save(out / f, lossless=True, method=4, exact=True)
    files = {}
    # skin: the full-size sources of skin.py and skin_body.py, each sheet a material of its own (face 4096, back of the head and neck 2048, hands 2048).
    # detail for the family `skin`: normal (green turned round: the sources have it pointing up the picture, the engine along +v, down it), roughness,
    # a = thickness of the tissue / 40 mm. The cavity shade of the sources is left out (no baked occlusion)
    for tag in SKIN_SHEETS:
        n, m = rd(PLAYER / f"girl_skin_{tag}_n.png"), rd(PLAYER / f"girl_skin_{tag}_m.png")
        Image.open(PLAYER / f"girl_skin_{tag}_c.png").convert("RGB").save(out / f"her_skin_{tag}_c.webp", quality=95, method=6)
        save_d(np.stack([n[..., 0], 1 - n[..., 1], np.clip(m[..., 0], .2, 1), m[..., 2]], 2), f"her_skin_{tag}_d.webp")
        files[f"skin {tag}"] = (f"her_skin_{tag}_c.webp", f"her_skin_{tag}_d.webp")
    # cloth: the lossless sources; roughness and metal come with the materials (by kind of cloth)
    c, n = rd(PLAYER / "girl_cloth_c.png"), rd(PLAYER / "girl_cloth_n.png")
    Image.open(PLAYER / "girl_cloth_c.png").convert("RGB").save(out / "her_cloth_c.webp", quality=95, method=6)
    save_d(np.stack([n[..., 0], 1 - n[..., 1], np.ones(n.shape[:2]), np.ones(n.shape[:2])], 2), "her_cloth_d.webp")
    files["cloth"] = ("her_cloth_c.webp", "her_cloth_d.webp")
    # eyes
    Image.open(PLAYER / "girl_eye.png").convert("RGB").save(out / "her_eye_c.webp", quality=95, method=6)
    e = np.asarray(Image.open(PLAYER / "girl_eye.png")).shape
    yy, xx = (np.mgrid[:e[0], :e[1]] + .5) / np.array(e[:2])[:, None, None]
    rr = np.hypot(xx - .5, yy - .5)
    save_d(np.stack([np.full(e[:2], .5), np.full(e[:2], .5), np.where(rr < IRIS, .45, .12), np.zeros(e[:2])], 2), "her_eye_d.webp")     # the white is wet, the iris lies under the cornea
    files["eyes"] = ("her_eye_c.webp", "her_eye_d.webp")
    # hair: the game makes its colour from her hair colour and the picture (r: lighter or darker lock, g: root to tip, b: how much hair)
    hp = rd(PUB / "hair.webp")
    col = np.array(her.hair_colour)[None, None, :] * (.20 + 1.55 * hp[..., :1]) * (.42 + .62 * hp[..., 1:2])
    col = np.clip(col, .02, .85)
    srgb = np.where(col < .0031308, col * 12.92, 1.055 * col ** (1 / 2.4) - .055)
    alpha = smooth(.30, .46, hp[..., 2])
    Image.fromarray(np.round(np.concatenate([srgb, alpha[..., None]], 2) * 255).astype(np.uint8), "RGBA").save(out / "her_hair_c.webp", quality=95, method=6, exact=True)
    save_d(np.stack([np.full(hp.shape[:2], .5), np.full(hp.shape[:2], .5), np.full(hp.shape[:2], .42), np.zeros(hp.shape[:2])], 2), "her_hair_d.webp")
    files["hair"] = ("her_hair_c.webp", "her_hair_d.webp")
    return files


# steps of Loop subdivision for her meshes as the game has them
FINER = {"skin": 1, "cloth": 1}

# the sheets of her skin, by the name of their sources (girl_skin_<tag>_*.png), and the material each becomes
SKIN_SHEETS = {"face": "her face", "back": "her head and neck", "b2": "her hands"}
# family skin: depth of scattering (mm), oiliness
SKIN_P = [1.2, .35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def skin_sheets(uv, v, n, f):
    """uv of the game's skin sheet (v from the top) to those of the three sources; corners that more than one sheet uses are doubled"""
    c = uv[f].mean(1)
    sheet = np.where(c[:, 0] < 2 / 3, 0, np.where(c[:, 1] < .5, 1, 2))
    tags = list(SKIN_SHEETS)
    key = f * 3 + sheet[:, None]
    u, inv = np.unique(key.ravel(), return_inverse=True)
    corner, which = u // 3, u % 3
    q = uv[corner].copy()
    face, back, hand = which == 0, which == 1, which == 2
    q[face, 0] *= 1.5
    q[back, 0] = (q[back, 0] - 2 / 3) * 3
    q[back, 1] *= 2
    q[hand, 0] = (q[hand, 0] - 2 / 3) * 3
    q[hand, 1] = (q[hand, 1] - .5) * 2
    assert q.min() > -.002 and q.max() < 1.002, (q.min(0), q.max(0))
    names = np.array([SKIN_SHEETS[tags[k]] for k in sheet])
    return np.clip(q, 0, 1), v[corner], n[corner], inv.reshape(-1, 3), names


def mesh(her, out, strands=True):
    """one mesh of her in her own frame, soles on y = 0: positions, normals, uv, triangles, material names per triangle, materials"""
    files = pictures(her, out)
    posed = her.skinned()
    V, N, U, F, T = [], [], [], [], []
    mats = {}
    at = 0
    for key in ("skin", "eyes", "hair", "cloth"):
        m = her.meshes[key]
        v, n = posed[key]
        f = m["f"]
        if key == "cloth":
            kind = np.round(m["k"][:, 0] * 8).astype(int)[f[:, 0]]
            names = np.where(kind > 3.5, "her metal", np.where(kind > 2.5, "her leather", "her cloth"))
            mats.update({"her cloth": dict(kind="cloth", files=files["cloth"], rough=.86, metal=0), "her leather": dict(kind="cloth", files=files["cloth"], rough=.62, metal=0),
                         "her metal": dict(kind="metal", files=files["cloth"], rough=.42, metal=1)})
        elif key == "hair":
            # the cards of her hair give way to strands (people_hair.py, a mesh of their own); the lashes stay, ribbons already; her brows are in the skin
            z = m["k"][:, 2][f[:, 0]]
            if strands:
                f = f[z < .02]
                z = z[z < .02]
            names = np.where(z < .02, "her lashes", np.where(z < .1, "her brows", "her hair"))
            mats.update({"her hair": dict(kind="hair", files=files["hair"], rough=1, metal=0), "her brows": dict(kind="hair", files=files["hair"], rough=1, metal=0, base=[.56] * 3),
                         "her lashes": dict(kind="lashes", files=files["hair"], rough=1, metal=0, base=[.13] * 3)})
        elif key == "eyes":
            # the iris laid back onto its plane, under a clear cornea of its own; the white stays where it is
            v, n, f, names, cv, cn, cu, cf = eyes(m["uv"], v, n, f, m["b"][:, 0])
            mats["her eyes"] = dict(kind="eyes", files=files["eyes"], rough=1, metal=0)
            mats["her cornea"] = dict(kind="eyes", files=(None, None), rough=.02, metal=0, base=[.98, .98, .98], flags=["glass"])
            V.append(cv); N.append(cn); U.append(cu); F.append(cf + at); T.append(np.full(len(cf), "her cornea"))
            at += len(cv)
        # girl.bin counts v from the bottom row of a picture (Babylon turns the pictures over as it loads them); the engine counts from the top row
        uv = np.c_[m["uv"][:, 0], 1 - m["uv"][:, 1]]
        if key == "skin":
            # the game's one sheet (export.py: face on the left two thirds, back of the head above and hands below on the right) back to its sources
            uv, v, n, f, names = skin_sheets(uv, v, n, f)
            for tag, name in SKIN_SHEETS.items():
                mats[name] = dict(kind="skin", family="skin", files=files[f"skin {tag}"], rough=1, metal=0, p=SKIN_P)
        if key in FINER:
            # smoother: no facets on the jaw, the neck, the fingers, collars and hems
            for _ in range(FINER[key]):
                v, f, uv, src = people_mesh.loop(v, f, uv)
                n = n[src].sum(1)
                names = np.tile(names, 4)
            n = people_mesh.normals(v, f, people_mesh.weld(v), ref=n)
        V.append(v); N.append(n); U.append(uv); F.append(f + at); T.append(names)
        at += len(v)
    # the line of water along the lower lids
    tv, tn = posed["tear"]
    V.append(tv); N.append(tn); U.append(np.full((len(tv), 2), .5)); F.append(her.meshes["tear"]["f"] + at); T.append(np.full(len(her.meshes["tear"]["f"]), "her tear line"))
    mats["her tear line"] = dict(kind="eyes", files=(None, None), rough=.03, metal=0, base=[1, 1, 1], flags=["glass"])
    V, N, U, F, T = np.concatenate(V), np.concatenate(N), np.concatenate(U), np.concatenate(F), np.concatenate(T)
    return V, N, U, F, T, mats


IRIS = .142                      # radius of the iris in the eye's picture (eye.py: middle = pole, .5 = 90 degrees from it)


def eyes(uv, v, n, f, side):
    """her eyes as the engine needs them: the iris (inside IRIS in the picture) moved back onto a plane through the limbus, a little forward in the middle as
    a real iris is; the cornea as a copy of the dome that was there, a hair's breadth outside it, for the material `glass`. Returns the eyes (v, n, f,
    material names) and the cornea (v, n, uv, f)"""
    v, n = v.copy(), n.copy()
    r = np.linalg.norm(uv - .5, axis=1)
    CV, CN, CU, CF = [], [], [], []
    at = 0
    for k in np.unique(side):
        on = side == k
        P = v[on & (r > .2)]
        A = np.c_[2 * P, np.ones(len(P))]
        c, *_ = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)
        C = c[:3]
        pole = v[on][np.argmin(r[on])]
        a = (pole - C) / np.linalg.norm(pole - C)
        rim = on & (np.abs(r - IRIS) < .012)
        d0 = ((v[rim] - C) @ a).mean()
        # the cornea: the dome as it was
        tri = f[on[f].all(1) & (r[f] < IRIS + .004).all(1)]
        ids = np.unique(tri)
        mp = np.full(len(v), -1)
        mp[ids] = np.arange(len(ids))
        CV.append(v[ids] + n[ids] * 2e-5); CN.append(n[ids]); CU.append(np.c_[uv[ids, 0], 1 - uv[ids, 1]]); CF.append(mp[tri] + at)
        at += len(ids)
        # the iris: onto its plane, 0.35 mm forward at the pupil
        q = on & (r < IRIS)
        depth = d0 + .00035 * (1 - r[q] / IRIS)
        v[q] -= (((v[q] - C) @ a) - depth)[:, None] * a
        n[q] = n[q] * .25 + a * .75
        n[q] /= np.linalg.norm(n[q], axis=1, keepdims=True)
    names = np.full(len(f), "her eyes")
    return v, n, f, names, np.concatenate(CV), np.concatenate(CN), np.concatenate(CU), np.concatenate(CF)


# her hair as the family `hair` will shade it (Chiang et al. 2016 style parameters): copper, as her hair colour in the game; the lightness of each lock in
# the vertex word (people_hair.py) varies it
HAIR = dict(kind="strands", family="hair", base=[0.37, 0.118, 0.034], rough=.3, metal=0, p=[0.38, 0.92, 0.28, 0.36, 0, 0, 0, 0, 0, 0, 0, 0])


def hair(her):
    """her hair as strands, posed as mesh() poses her, in two forms: (form, (positions, normals, uv, triangles, vertex words, what was checked)) for the
    reference (every strand) and the live picture (every fourth, twice as wide)"""
    import people_hair
    S, M = people_hair.strands(), her.pose()
    return [("reference", people_hair.ribbons(her, M, S=S)), ("live", people_hair.ribbons(her, M, every=4, widen=2.0, S=S))]

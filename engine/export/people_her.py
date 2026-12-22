"""The player for the part `people`: the figure the game draws (blender/player/export.py -> work/player/pub/girl.bin), posed on the CPU as she stands
at ease in the game (src/player/moves.ts `standing`, rig.ts, the hands of `fingers`), legs reaching the feet by two-bone IK. Used by people.py."""
import json, math, struct
from pathlib import Path

import numpy as np
from PIL import Image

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
    # skin: colour as painted; the normal's y turns round (the game's B runs against v); roughness from the third picture; the cavity shade is left out
    c, n, m = rd(PUB / "girl_skin_c.webp"), rd(PUB / "girl_skin_n.webp"), Image.open(PUB / "girl_skin_m.webp")
    r = np.asarray(m.resize((c.shape[1], c.shape[0]), Image.BICUBIC)).astype(np.float32)[..., 0] / 255
    Image.open(PUB / "girl_skin_c.webp").save(out / "her_skin_c.webp", quality=96, method=6)
    save_d(np.stack([n[..., 0], 1 - n[..., 1], np.clip(r, .2, 1), np.zeros_like(r)], 2), "her_skin_d.webp")
    files["skin"] = ("her_skin_c.webp", "her_skin_d.webp")
    # cloth: the lossless sources; roughness and metal come with the materials (by kind of cloth)
    c, n = rd(PLAYER / "girl_cloth_c.png"), rd(PLAYER / "girl_cloth_n.png")
    Image.open(PLAYER / "girl_cloth_c.png").convert("RGB").save(out / "her_cloth_c.webp", quality=95, method=6)
    save_d(np.stack([n[..., 0], 1 - n[..., 1], np.ones(n.shape[:2]), np.ones(n.shape[:2])], 2), "her_cloth_d.webp")
    files["cloth"] = ("her_cloth_c.webp", "her_cloth_d.webp")
    # eyes
    Image.open(PLAYER / "girl_eye.png").convert("RGB").save(out / "her_eye_c.webp", quality=95, method=6)
    e = np.asarray(Image.open(PLAYER / "girl_eye.png")).shape
    save_d(np.stack([np.full(e[:2], .5), np.full(e[:2], .5), np.full(e[:2], .08), np.zeros(e[:2])], 2), "her_eye_d.webp")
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
            names = np.full(len(f), "her eyes")
            mats["her eyes"] = dict(kind="eyes", files=files["eyes"], rough=1, metal=0)
        else:
            names = np.full(len(f), "her skin")
            mats["her skin"] = dict(kind="skin", files=files["skin"], rough=1, metal=0)
        # girl.bin counts v from the bottom row of a picture (Babylon turns the pictures over as it loads them); the engine counts from the top row
        V.append(v); N.append(n); U.append(np.c_[m["uv"][:, 0], 1 - m["uv"][:, 1]]); F.append(f + at); T.append(names)
        at += len(v)
    V, N, U, F, T = np.concatenate(V), np.concatenate(N), np.concatenate(U), np.concatenate(F), np.concatenate(T)
    return V, N, U, F, T, mats


# her hair as the family `hair` will shade it (Chiang et al. 2016 style parameters): copper, as her hair colour in the game; the lightness of each lock in
# the vertex word (people_hair.py) varies it
HAIR = dict(kind="strands", family="hair", base=[0.37, 0.118, 0.034], rough=.3, metal=0, p=[0.38, 0.92, 0.28, 0.36, 0, 0, 0, 0, 0, 0, 0, 0])


def hair(her):
    """her hair as strands, posed as mesh() poses her, in two forms: (form, (positions, normals, uv, triangles, vertex words, what was checked)) for the
    reference (every strand) and the live picture (every fourth, twice as wide)"""
    import people_hair
    S, M = people_hair.strands(), her.pose()
    return [("reference", people_hair.ribbons(her, M, S=S)), ("live", people_hair.ribbons(her, M, every=4, widen=2.0, S=S))]

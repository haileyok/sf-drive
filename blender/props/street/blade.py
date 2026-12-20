"""Street name blades with what holds them, several looks: python blade.py <folder of work files> <public/assets/props>
1 m long along x, the game stretches x to the length of the name (0.6 to 1.8) and writes the name on slot `blade_face`, u and v 0..1 on both sides.
v0: 0.20 m high, on a post or on the blade below it. v1: 0.30 m high, held at its end by two arms on a traffic light's pole, which stands behind the origin (+Y here); the blade reaches from there towards +X."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
P = Path(__file__).resolve().parents[1]
sys.path += [str(P), str(P / "cars"), str(P / "poles")]
import glb
import steel_sheet as sheet
from model import Model
from parts import lathe, rot, soft, weld
from sheet_tools import noise, normals

FACE, BITS = "blade_face", "steel_bits"
R = .012  # corner radius
OFF = .092  # from the pole's middle to the end of a v1 blade, before stretching
# bow: metres at the ends, curl: a bent corner (which end, how far in, metres), tilt: degrees out of level
LOOKS = {0: [dict(), dict(bow=.006, tilt=.8), dict(curl=(1, .16, .035), tilt=-1.2), dict(bow=-.010, curl=(-1, .07, .016), tilt=1.7), dict(bow=.004, tilt=-.5)],
         1: [dict(tilt=.3), dict(bow=.012, tilt=-.6), dict(curl=(-1, .10, .03), bow=-.006, tilt=.9)]}
MATERIALS = {FACE: dict(color="tex/blade_c.webp", normal="tex/blade_n.webp", roughness=.42)}


class Blade(Model):
    tex = sheet

    def __init__(self, v, k, lod, seed):
        self.out, self.H, self.k, self.lod, self.big = [], (.10, .15)[v], k, lod, v == 1
        self.rng = np.random.default_rng(seed)
        self.faces()
        if self.big:
            self.shift(.5)
        if lod < 2:
            self.bolted() if self.big else self.capped()
        if self.big:
            self.shift(OFF)

    def shift(self, d):
        for q in self.out:
            q[2][:, 0] += d

    def warp(self, V):
        """bow, bent corner, not quite level"""
        k, V = self.k, V.copy()
        x, z = V[:, 0], V[:, 2]
        V[:, 1] += k.get("bow", 0) * (4 * x * x)
        if "curl" in k:
            e, d, a = k["curl"]
            t = np.clip((x * e - (.5 - d) + (z / self.H) * .35 * d) / d, 0, 1.4)
            V[:, 1] += a * t ** 2
        V[:, 2] += np.tan(np.radians(k.get("tilt", 0))) * x
        return V

    def faces(self):
        H, t = self.H, .0016
        n = (18, 6, 1)[self.lod]
        x = np.linspace(-.5, .5, n + 1)
        if self.lod == 0:  # round corners
            e = .5 - R * (1 - np.sin(np.linspace(0, np.pi / 2, 5)))
            x = np.unique(np.round(np.r_[x[np.abs(x) < .5 - R], e, -e, .5 - R, R - .5], 5))
        h = np.full(len(x), H)
        if self.lod == 0:
            d = np.clip(R - (.5 - np.abs(x)), 0, R)
            h = H - R + np.sqrt(np.maximum(R * R - d * d, 0))
        zz = np.linspace(-1, 1, 5 if self.lod == 0 else 2)
        X, Z = np.repeat(x, len(zz)), (h[:, None] * zz).ravel()
        m = len(zz)
        i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(m - 1), indexing="ij")
        A = (i * m + j).ravel()
        F = np.concatenate([np.stack([A, A + m, A + m + 1], 1), np.stack([A, A + m + 1, A + 1], 1)])
        for s in (-1, 1):  # front = -Y
            V = self.warp(np.stack([X, np.full(len(X), s * t), Z], 1))
            f = F if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])[1] * s > 0 else F[:, ::-1]
            _, _, N = self.smooth(V, f)
            # u runs to the reader's right: towards +X on the front
            self.add("face", FACE, V, f, N, np.stack([(X + .5) if s < 0 else (.5 - X), (Z / H + 1) / 2], 1))
        if self.lod:
            return
        o = np.concatenate([np.stack([x, -h], 1), np.stack([x[::-1], h[::-1]], 1)])
        k = len(o)
        a, b = (self.warp(np.stack([o[:, 0], np.full(k, s * t), o[:, 1]], 1)) for s in (-1, 1))
        q = np.arange(k)
        r = (q + 1) % k
        V = np.concatenate([a, b])
        F = np.concatenate([np.stack([q, r, r + k], 1), np.stack([q, r + k, q + k], 1)])
        self.solid("edge", V, F, "zinc")

    def smooth(self, V, F):
        g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = np.zeros(V.shape)
        for i in range(3):
            np.add.at(N, F[:, i], g)
        return V, F, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    def solid(self, tag, V, F, sw, deg=35, col=None):
        V, F, N = weld(*soft(V, F, deg))
        c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        if (c * (V[F].mean(1) - V.mean(0))).sum() < 0:
            F, N = F[:, ::-1], -N
        self.add(tag, BITS, V, F, N, sheet.swatch(sw, len(V)), col)

    def box(self, tag, c, s, sw, ch=.0015, col=None):
        """block with chamfered edges"""
        from scipy.spatial import ConvexHull
        s = np.asarray(s, float)
        g = np.array([[a, b, c_] for a in (-1, 1) for b in (-1, 1) for c_ in (-1, 1)], float)
        V = np.concatenate([g * (s - ch * np.eye(3)[i] * 0 - ch * (1 - np.eye(3)[i])) for i in range(3)])
        F = ConvexHull(V).simplices.copy()
        nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fl = (nn * V[F].mean(1)).sum(1) < 0
        F[fl] = F[fl][:, ::-1]
        self.solid(tag, V + c, F, sw, 20, col)

    def screw(self, c, d, r=.0055, sw="steel"):
        if self.lod:
            return
        v, f = lathe([(r * .55, .001), (r * .6, .0042), (r, .0040), (r * 1.02, .0005), (r * 1.7, .0004), (r * 1.75, -.001)], 10)
        d = np.asarray(d, float)
        e2 = np.cross([0, 0, 1.], d)
        B = np.stack([d, e2, np.cross(d, e2)])
        self.solid("screw", v @ B + c, f, sw)

    def capped(self):
        """a cast cap with a slot: its lower half sits on the post, or astride the blade underneath"""
        z, al = -self.H, (.92, .93, .95)
        dirt = np.array(al) * self.rng.uniform(.7, 1)
        for s in (-1, 1):
            self.box("cap", (0, s * .0078, z + .011), (.060, .0060, .019), "zinc", col=dirt)
        n = (20, 10)[self.lod]
        prof = [(0, .004), (.030, .004), (.0355, .001), (.0370, -.004), (.0370, -.044), (.0360, -.046), (.0325, -.046)]
        v, f = lathe(prof if self.lod == 0 else [prof[0], prof[3], prof[4]], n)
        V = np.stack([v[:, 1], v[:, 2], v[:, 0]], 1)
        self.solid("cap", V + [0, 0, z - .010], f, "zinc", 40, dirt)
        for x in (-.036, .036):
            self.screw((x, -.0138, z + .012), (0, -1., 0))
        for x in (-.036, .036):
            self.screw((x, .0138, z + .012), (0, 1., 0))
        self.screw((.0370, 0, z - .034), (1., 0, 0))
        self.screw((-.0370, 0, z - .034), (-1., 0, 0))
        if self.lod == 0 and self.rng.random() < .6:  # rust has run out of the slot
            self.box("rust", (.02, 0, z - .0065), (.022, .0125, .0012), "rusty", .0004, (.8, .8, .8))

    def bolted(self):
        """two flat arms strapped to the pole, a clamp over the end of the blade"""
        dirt = (.85, .86, .88)
        for s in (-1, 1):
            self.box("clamp", (.019, s * .0046, 0), (.019, .0030, .118), "zinc", col=dirt)
        for z in (-.088, .088):
            self.box("arm", (-.070, .0115, z), (.106, .0042, .016), "zinc", col=dirt)
            for s in (-1, 1):
                self.screw((.019, s * (.0075 if s < 0 else .0155), z), (0, float(s), 0), .0075)
            if self.lod == 0:
                for x in (-.050, .050):
                    self.box("band", (x - OFF, .032, z), (.0035, .026, .0095), "steel", .0006, (.8, .8, .8))
                self.box("band", (-OFF, .0170, z), (.051, .0014, .0095), "steel", .0005, (.8, .8, .8))


def paint(tex):
    """what years outdoors leave on white sheeting; the name is multiplied in by the game"""
    rng = np.random.default_rng(12)
    H, W = 256, 1024
    y = np.linspace(0, 1, H)[:, None] * np.ones(W)
    a = np.ones((H, W, 3)) * [.965, .962, .945]
    big = noise(rng, H, W, 60) * .5 + noise(rng, H, W, 14) * .3
    a *= (1 - .035 * np.clip(big + .4, 0, 2))[..., None]
    runs = np.clip(noise(rng, 2, W, 3.0)[:1] * .7 + noise(rng, 2, W, 12)[:1] * .6 - .5, 0, 2) * np.clip(1.1 - y, 0, 1) ** 1.6  # dirt washed down from the top edge
    a *= 1 - runs[..., None] * np.array([.10, .13, .17])
    rim = np.clip(1 - np.minimum(np.minimum(y, 1 - y) * H, np.minimum(np.arange(W), W - 1 - np.arange(W)) * 1.4) / 7, 0, 1)
    a *= 1 - (rim * np.clip(.5 + .4 * noise(rng, H, W, 5), 0, 1))[..., None] * np.array([.22, .27, .32])
    sp = np.clip(noise(rng, H, W, 1.1) - 2.7, 0, 1)
    a *= 1 - sp[..., None] * np.array([.5, .55, .6])
    h = noise(rng, H, W, 30) * .22 + noise(rng, H, W, 3) * .02
    for _ in range(46):  # scratches
        x, q, l, an = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(8, 60), rng.normal(0, .5)
        t = np.linspace(0, 1, int(l * 2))
        i, j = np.clip(q + np.sin(an) * l * t, 0, H - 1).astype(int), np.clip(x + np.cos(an) * l * t, 0, W - 1).astype(int)
        h[i, j] -= .25
        a[i, j] *= rng.uniform(.75, .95)
    n = normals(h, .30)
    q8 = lambda b: Image.fromarray((np.clip(b, 0, 1) * 255 + .5).astype(np.uint8))
    tex.mkdir(parents=True, exist_ok=True)
    q8(a).save(tex / "blade_c.webp", quality=92, method=6)
    q8(n * .5 + .5).save(tex / "blade_n.webp", lossless=True, method=6)


if __name__ == "__main__":
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    paint(out / "tex")
    nodes, ents, looks = [], {}, {}
    for v, ks in LOOKS.items():
        looks[f"street_blade.v{v}"] = len(ks)
        for i, k in enumerate(ks):
            name, lods = f"street_blade.v{v}.v{i}", []
            for lod in (0, 1, 2):
                m = Blade(v, k, lod, 40 + v * 10 + i)
                m.save(work / f"{name}.l{lod}.npz")
                d = np.load(work / f"{name}.l{lod}.npz")
                lods.append((f"{name}.l{lod}", {s: tuple(d[f"{s}|{x}"] for x in "vfnqc") for s in dict.fromkeys(q.split("|")[0] for q in d.files)}))
            nodes += lods
            ents[name] = glb.entry("street_blade.glb", lods, note="1 m long; scale local x to the wanted length")
            print(name, [x["tris"] for x in ents[name]["lods"]])
    size, gz = glb.write(out / "street_blade.glb", nodes)
    glb.publish(out, "blades", ents, looks, MATERIALS)
    print(f"{size / 1e3:.0f} kB, gzipped {gz / 1e3:.0f} kB")

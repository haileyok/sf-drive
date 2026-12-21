"""Halls behind the glass of landmarks: lobbies, foyers, a nave. Made like the houses' rooms (blender/facades/rooms.py), larger, with stone, and with 1024 pixels a side.

  blender -b -P blender/landmarks/halls.py -- <folder> [name ...]      then      python blender/landmarks/halls.py <folder> <landmarks folder>

The first writes {name}_{day,ceil}.npy, the second tex/halls.bin (as blender/facades/bundle.py does): h_{2i}.webp by day, h_{2i+1}.webp by lamplight, in the order of NAMES.
value = (radiance / 4)^(1/2.2). Which hall stands where: classic.py, Lobby; how it is drawn: src/world/landmarkWear.ts.
"""
import io
import json
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np

NAMES = ("oak", "granite", "white", "club", "foyer", "nave", "hotel", "museum")
SIZE = dict(oak=(14, 13.4, 14), granite=(12, 10, 12), white=(12, 9.6, 12), club=(9, 4.2, 9), foyer=(10, 8, 12), nave=(16, 12, 20), hotel=(12, 7, 13), museum=(12, 8, 13))


def pack(src, out):
    from PIL import Image
    of, data = {}, bytearray()
    for i, n in enumerate(NAMES):
        for j, g in enumerate(("day", "ceil")):
            a = np.maximum(np.load(f"{src}/{n}_{g}.npy"), 0)       # first row = floor, like v = 0
            a = np.stack([np.asarray(Image.fromarray(a[..., c]).resize((1024, 1024), Image.LANCZOS)) for c in range(3)], -1)
            k = 10 if g == "day" else .30 / np.minimum(a, 4 * np.median(a.mean(-1)) + 1).mean()
            b = io.BytesIO()
            Image.fromarray((np.clip(a * k / 4, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)).save(b, "WEBP", quality=80, method=6)
            of[f"h_{2 * i + j}.webp"] = [len(data), b.tell()]
            data += b.getvalue()
            print(n, g, "mean", round(float(a.mean() * k), 3), b.tell())
    head = json.dumps(of, separators=(",", ":")).encode()
    (Path(out) / "tex/halls.bin").write_bytes(struct.pack("<I", len(head)) + head + data)
    print("halls.bin", 4 + len(head) + len(data))


if "bpy" not in sys.modules and __name__ == "__main__":
    pack(*sys.argv[1:3])
    sys.exit()

import bpy  # noqa
from mathutils import Vector  # noqa

args = sys.argv[sys.argv.index("--") + 1:]
OUT = args[0]
Path(OUT).mkdir(parents=True, exist_ok=True)
src = (Path(__file__).parents[1] / "facades/rooms.py").read_text()
sys.argv = [sys.argv[0], "--", OUT]
exec(compile(src[:src.index("for i in ONLY or range(36)")], "rooms.py", "exec"))
R0 = Room

shade = lambda k, c: [v * k for v in c]
LIME, TRAV, CREAM, OAK2, DARK, BRASS, STEEL = (.62, .57, .48), (.5, .43, .33), (.74, .69, .58), (.42, .25, .12), (.045, .036, .032), (.55, .36, .13), (.5, .5, .5)


class Lobby(R0):
    """a hall: walls, floor and ceiling of stone, joints as real gaps in the colour"""

    def __init__(self, name, wall, floor, ceil=(.72, .7, .66), joint=1.2, course=.9, slab=1.2, polish=.12, vein=.25, wallrough=.25):
        W, H, D = SIZE[name]
        super().__init__(60 + NAMES.index(name), W, H, D, (.5, .5, .5), (.5, .5, .5), ceil)
        self.name = name
        for o in list(bpy.context.scene.collection.objects)[:1] + list(bpy.context.scene.collection.objects)[2:]:
            bpy.data.objects.remove(o)
        t = .1
        F, G = self.stone(floor, polish, slab, slab, vein, True), self.stone(wall, wallrough, joint, course, vein)
        self.put(-W / 2, W / 2, 0, D, -t, 0, F)
        self.put(-W / 2 - t, -W / 2, 0, D, 0, H, G)
        self.put(W / 2, W / 2 + t, 0, D, 0, H, G)
        self.put(-W / 2 - t, W / 2 + t, D, D + t, 0, H, G)
        self.wallmat, self.floormat = G, F

    def stone(self, c, rough=.2, jx=1.2, jz=.9, vein=.25, flat=False, metal=0.0):
        """slabs with joints and veins, by their place in the room"""
        k = ("stone", tuple(c), rough, jx, jz, vein, flat)
        if k in self.mats:
            return self.mats[k]
        m = bpy.data.materials.new("s")
        m.use_nodes = True
        nt = m.node_tree
        N, L = nt.nodes.new, nt.links.new
        b = nt.nodes["Principled BSDF"]
        b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
        g = N("ShaderNodeNewGeometry")
        x = N("ShaderNodeSeparateXYZ"); L(g.outputs["Position"], x.inputs[0])
        def f(op, a, v=None):
            n = N("ShaderNodeMath"); n.operation = op
            for i, q in enumerate((a, v)):
                if q is None: continue
                if isinstance(q, (int, float)): n.inputs[i].default_value = q
                else: L(q, n.inputs[i])
            return n.outputs[0]
        nx = N("ShaderNodeSeparateXYZ"); L(g.outputs["Normal"], nx.inputs[0])
        along = f("ADD", x.outputs[0], f("MULTIPLY", x.outputs[1], 1.0)) if not flat else x.outputs[0]        # on a side wall x is constant, on the back wall y
        up = x.outputs[1] if flat else x.outputs[2]
        jt = lambda v, p: f("LESS_THAN", f("PINGPONG", v, p / 2), .006)
        joint = f("MAXIMUM", jt(along, jx), jt(up, jz))
        cell = N("ShaderNodeCombineXYZ"); L(f("FLOOR", f("DIVIDE", along, jx)), cell.inputs[0]); L(f("FLOOR", f("DIVIDE", up, jz)), cell.inputs[1])
        wn = N("ShaderNodeTexWhiteNoise"); L(cell.outputs[0], wn.inputs[0])
        nz = N("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value, nz.inputs["Distortion"].default_value = 1.3, 8, 1.6
        add = N("ShaderNodeVectorMath"); L(g.outputs["Position"], add.inputs[0]); L(wn.outputs["Color"], add.inputs[1])
        L(add.outputs[0], nz.inputs["Vector"])
        v = f("SUBTRACT", f("ADD", 1, f("MULTIPLY", f("SUBTRACT", nz.outputs[0], .5), 2.2 * vein)), f("MULTIPLY", joint, .55))
        v = f("MULTIPLY", v, f("ADD", .94, f("MULTIPLY", wn.outputs[0], .12)))
        mx = N("ShaderNodeVectorMath"); mx.operation = "SCALE"; mx.inputs[0].default_value = c; L(v, mx.inputs["Scale"])
        L(mx.outputs[0], b.inputs["Base Color"])
        self.mats[k] = m
        return m

    def put(self, x0, x1, y0, y1, z0, z1, m, bevel=0.0):
        o = self.box(x0, x1, y0, y1, z0, z1, (.5, .5, .5), bevel=bevel)
        o.data.materials.clear(); o.data.materials.append(m)
        return o

    def coffers(self, nx, ny, c, z, rail=.28, deep=.5, e=1.5, lamp=True, gilt=None):
        """beams below the ceiling, a light in each field"""
        W, D = self.W, self.D
        for i in range(nx + 1): x = -W / 2 + W * i / nx; self.box(max(-W / 2, x - rail / 2), min(W / 2, x + rail / 2), 0, D, z - deep, z, c)
        for j in range(ny + 1): y = D * j / ny; self.box(-W / 2, W / 2, max(0, y - rail / 2), min(D, y + rail / 2), z - deep, z, c)
        for i in range(nx):
            for j in range(ny):
                x, y = -W / 2 + W * (i + .5) / nx, D * (j + .5) / ny
                a, b = W / nx / 2 - rail / 2, D / ny / 2 - rail / 2
                if gilt:
                    for s, q in ((1, .12), (.62, .06)):
                        for x0, x1, y0, y1 in ((-a, a, -b, -b + .05), (-a, a, b - .05, b), (-a, -a + .05, -b, b), (a - .05, a, -b, b)):
                            self.box(x + x0 * s, x + x1 * s, y + y0 * s, y + y1 * s, z - deep + .02 * s + q, z - deep + .08 * s + q, gilt, .3, metal=.8)
                if lamp: self.cyl(x, y, z - .05, z - .03, .11, (1, 1, 1), emit=30); self.light(x, y, z - .3, 34 * e, .1)

    def cove(self, x0, x1, y0, y1, z, e=4.0, w=.12):
        """a line of light round a field of the ceiling"""
        for a in ((x0, x1, y0, y0 + w), (x0, x1, y1 - w, y1), (x0, x0 + w, y0, y1), (x1 - w, x1, y0, y1)): self.box(*a, z, z + .03, (1, .97, .92), .5, e)

    def lift(self, x, c=BRASS, h=2.5, w=1.15, frame=DARK):
        """a lift in the back wall: frame, two leaves, a lit arrow"""
        D = self.D
        self.box(x - w / 2 - .16, x + w / 2 + .16, D - .10, D, 0, h + .18, frame, .15)
        for s in (-1, 1): self.box(x + min(0, s * w / 2) + .006, x + max(0, s * w / 2) - .006, D - .12, D - .02, .01, h, c, .25, metal=.9)
        self.box(x - .14, x + .14, D - .13, D - .1, h + .06, h + .13, (1, .85, .6), .5, 6)
        self.box(x + w / 2 + .3, x + w / 2 + .36, D - .03, D, 1.0, 1.2, STEEL, .3, metal=.9)

    def counter(self, x, y, w, d, h, c, top, light=True):
        """a desk for the porter: a front of slabs, a shelf for the visitors, screens"""
        m = self.stone(c, .15, 1.0, 1.5, .3)
        self.put(x - w / 2, x + w / 2, y, y + .14, .08, h, m); self.put(x - w / 2, x - w / 2 + .14, y, y + d, .08, h, m); self.put(x + w / 2 - .14, x + w / 2, y, y + d, .08, h, m)
        self.box(x - w / 2 + .05, x + w / 2 - .05, y + .05, y + d, 0, .08, DARK); self.box(x - w / 2 - .06, x + w / 2 + .06, y - .1, y + .32, h, h + .05, top, .1)
        if light: self.box(x - w / 2 + .1, x + w / 2 - .1, y + .02, y + .06, .03, .06, (1, .9, .75), .5, 8)
        for k in (-.28, .22): self.box(x + k * w - .28, x + k * w + .28, y + .5, y + .53, h - .1, h + .24, (.03, .03, .035), .3)
        self.cyl(x + .42 * w, y + .15, h + .05, h + .28, .07, (.6, .6, .58), .10); self.bunch(x + .42 * w, y + .15, h + .5)

    def bunch(self, x, y, z):
        for _ in range(26): a, q, s = self.r.uniform(0, 6.3), self.r.uniform(0, .2), self.r.uniform(-.2, .16); self.ball(x + q * math.cos(a), y + q * math.sin(a), z + s, .05, self.r.choice(((.75, .72, .66), (.6, .12, .2), (.1, .22, .06), (.1, .22, .06))))

    def armchair(self, x, y, c, turn=0.0, w=.78):
        n = len(bpy.context.scene.collection.objects)
        self.box(-w / 2, w / 2, -.38, .38, .14, .42, c, .8, bevel=.06); self.box(-w / 2, w / 2, .2, .4, .3, .82, c, .8, bevel=.07)
        for s in (-1, 1): self.box(s * w / 2 - .07, s * w / 2 + .07, -.38, .4, .14, .6, c, .8, bevel=.05)
        for o in list(bpy.context.scene.collection.objects)[n:]: o.location = (x, y, 0); o.rotation_euler = (0, 0, turn)

    def tree(self, x, y, h=4.0, c=(.045, .11, .03), pot=(.6, .58, .54), r0=.36):
        """a fig in a tub"""
        r = self.r
        self.cyl(x, y, 0, .62, r0, pot, r0 * 1.12, rough=.4, n=32); self.cyl(x, y, .6, .63, r0 * 1.02, (.05, .035, .02))
        for k in range(3): self.cyl(x + .05 * k - .05, y, .6, h * .62, .03, (.2, .15, .1), .02, n=8)
        v, f = [], []
        for _ in range(900):
            a, b, q = r.uniform(0, 6.283), math.acos(r.uniform(-1, 1)), r.uniform(.35, 1) ** .5
            p = Vector((x + math.cos(a) * math.sin(b) * q * h * .24, y + math.sin(a) * math.sin(b) * q * h * .24, h * .72 + math.cos(b) * q * h * .27))
            d = Vector((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-.9, .3))).normalized(); s = d.cross(Vector((r.uniform(-1, 1), r.uniform(-1, 1), 1))).normalized(); l = r.uniform(.08, .15)
            n = len(v); v += [tuple(p), tuple(p + d * l * .5 + s * l * .28), tuple(p + d * l), tuple(p + d * l * .5 - s * l * .28)]; f.append((n, n + 1, n + 2, n + 3))
        self.add(v, f, self.mat(c, .45))

    def column(self, x, y, h, r, m, cap=(.7, .66, .56), base=.35, gilt=None):
        n, v, f = 28, [], []
        prof = [(r * 1.35, 0), (r * 1.35, .1), (r * 1.18, .14), (r * 1.22, .24), (r, .3), (r * .98, h * .5), (r * .88, h - .55), (r * 1.0, h - .5), (r * .92, h - .46), (r * 1.25, h - .12), (r * 1.45, h - .1), (r * 1.45, h)]
        for q, z in prof: v += [(x + q * math.cos(2 * math.pi * k / n), y + q * math.sin(2 * math.pi * k / n), z) for k in range(n)]
        for i in range(len(prof) - 1): f += [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for k in range(n)]
        lo = [q for q in f if q[0] // n < 4 or q[0] // n > 5]; mid = [q for q in f if 4 <= q[0] // n <= 5]
        self.add(v, mid, m, True); self.add(v, lo, self.mat(gilt or cap, .35, metal=.7 if gilt else 0.0), True)
        self.box(x - r * 1.5, x + r * 1.5, y - r * 1.5, y + r * 1.5, h, h + .12, cap)

    def chandelier(self, x, y, z, r=.8, p=260, arms=12, c=BRASS):
        self.cyl(x, y, z + .5, self.H, .015, c, n=8); self.cyl(x, y, z - .15, z + .5, .05, c, .1, rough=.25, metal=.9)
        for q, dz in ((r, 0), (r * .55, .32)):
            m = max(6, int(arms * q / r))
            for k in range(m):
                a = 2 * math.pi * k / m; u, w = x + q * math.cos(a), y + q * math.sin(a)
                self.cyl(u, w, z + dz, z + dz + .12, .02, (.85, .83, .78), n=8); self.ball(u, w, z + dz + .17, .05, (1, .9, .72), 26); self.ball(u, w, z + dz - .1, .035, (.8, .8, .8), 1.5)
            v, f, n = [], [], 40
            for k in range(n): a = 2 * math.pi * k / n; v += [(x + (q - .03) * math.cos(a), y + (q - .03) * math.sin(a), z + dz - .03), (x + (q + .03) * math.cos(a), y + (q + .03) * math.sin(a), z + dz - .03), (x + (q + .03) * math.cos(a), y + (q + .03) * math.sin(a), z + dz + .02), (x + (q - .03) * math.cos(a), y + (q - .03) * math.sin(a), z + dz + .02)]
            for k in range(n):
                for i in range(4): j = (k + 1) % n; f.append((k * 4 + i, k * 4 + (i + 1) % 4, j * 4 + (i + 1) % 4, j * 4 + i))
            self.add(v, f, self.mat(c, .25, metal=.9))
        self.light(x, y, z - .25, p, .4); self.light(x, y, z + .8, p * .6, .4)

    def rug(self, x0, x1, y0, y1, c, d):
        self.box(x0, x1, y0, y1, 0, .012, d, .95); self.box(x0 + .16, x1 - .16, y0 + .16, y1 - .16, 0, .014, c, .95)
        q = self.r
        for _ in range(int((x1 - x0) * (y1 - y0) * 5)): x, y, s = q.uniform(x0 + .3, x1 - .3), q.uniform(y0 + .3, y1 - .3), q.uniform(.04, .1); self.box(x - s, x + s, y - s, y + s, 0, .016, [v * q.uniform(.6, 1.6) for v in q.choice((c, d))], .95)

    def render(self):
        sc, W, H, D = bpy.context.scene, self.W, self.H, self.D
        cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
        co.location = (0, -D, H / 2); co.rotation_euler = (math.pi / 2, 0, 0); cam.sensor_fit = "HORIZONTAL"; cam.angle = 2 * math.atan(W / 2 / D)
        n = 1200; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = n, round(n * H / W), 100
        w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 0
        self.sheet([(-W * .45, .02, .3), (W * .45, .02, .3), (W * .45, .02, H - .3), (-W * .45, .02, H - .3)], 1.0, "day")
        sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 128; sc.cycles.adaptive_threshold = .03; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.cycles.max_bounces = 8; sc.render.threads_mode = "FIXED"; sc.render.threads = 24
        sc.render.use_persistent_data = True; sc.view_settings.view_transform = "Raw"; sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
        import time; t0 = time.time()
        for g in ("day", "ceil"):
            for s, e, q in self.emit: s.default_value = e if q == g else 0
            for l, e, q in self.lit: l.energy = e if q == g else 0
            p = f"{OUT}/{self.name}_{g}"; sc.render.filepath = p + ".exr"; bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(p + ".exr"); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
            np.save(p + ".npy", a.reshape(im.size[1], im.size[0], im.channels)[..., :3]); bpy.data.images.remove(im); Path(p + ".exr").unlink()
            print("[hall]", self.name, g, round(float(a.mean()), 4), round(time.time() - t0), "s", flush=True)


def oak():
    """a tall lobby: pale stone, a back wall of warm wood, over it the ceiling comes forward in steps with light in each"""
    r = Lobby("oak", LIME, (.42, .4, .36), slab=1.5, joint=1.8, course=1.5, vein=.18)
    W, H, D = SIZE["oak"]
    for k in range(9):      # the steps of the ceiling, lower towards the back
        y, z = D * (.12 + .1 * k), H - .15 - .062 * k * k
        r.box(-W / 2, W / 2, y, D, z - .28, z, (.6, .44, .27), .5); r.box(-W / 2, W / 2, y - .03, y, z - .06, z - .03, (1, .86, .62), .5, 5)
        for x in np.linspace(-W / 2 + .7, W / 2 - .7, 10): r.cyl(x, y + .7, z - .29, z - .278, .06, (1, .95, .85), emit=40, n=14)
        if k % 2: [r.light(x, y + .6, z - .5, 330, .15) for x in (-4, 4)]
    for k in range(47): x = -4.6 + .2 * k; r.box(x, x + .12, D - .12, D, 0, H - 4.0, shade(r.r.uniform(.8, 1.15), OAK2), .45)
    r.counter(0, D - 4.4, 6.4, 1.6, 1.12, (.7, .68, .63), (.08, .07, .065))
    for x in (-6.2, -5.3): r.lift(x, STEEL)
    for x in (5.3, 6.2): r.lift(x, STEEL)
    for i in range(5):      # gates
        x = 2.0 + i * .95; r.box(x - .09, x + .09, D - 7.1, D - 5.7, 0, 1.0, (.55, .55, .56), .25, metal=.8, bevel=.02)
        if i < 4: r.box(x + .1, x + .44, D - 6.42, D - 6.40, .25, 1.35, (.4, .5, .5), .05); r.box(x + .5, x + .84, D - 6.42, D - 6.40, .25, 1.35, (.4, .5, .5), .05)
        r.box(x - .05, x + .05, D - 7.12, D - 7.1, .72, .8, (.2, 1, .4), .5, 3)
    r.rug(-6.3, -2.2, 2.8, 6.6, (.2, .22, .24), (.32, .33, .34))
    for x, y, t in ((-5.4, 3.6, .9), (-5.4, 5.6, 2.2), (-3.0, 3.7, -.9), (-3.1, 5.7, -2.3)): r.armchair(x, y, (.34, .2, .1), t + math.pi)
    r.cyl(-4.2, 4.6, .36, .4, .55, DARK, n=36); r.cyl(-4.2, 4.6, 0, .36, .1, DARK); r.tree(-6.1, 7.6, 3.4); r.tree(6.1, 2.2, 3.8)
    r.box(W / 2 - .04, W / 2, 3.6, 8.4, 2.0, 5.2, (.1, .1, .1)); q = r.r
    for _ in range(150): y, z, s, u = q.uniform(3.7, 8.0), q.uniform(2.1, 4.9), q.uniform(.1, .7), q.uniform(.05, .3); r.box(W / 2 - .06, W / 2 - .04, y, min(8.3, y + s), z, z + u, tone(q))
    for y in (4, 6, 8): r.spot(W / 2 - 2.4, y, 6.6, (W / 2, y, 3.6), 60, 60)
    return r


def granite():
    """dark polished stone, bronze, a pale floor; the lifts at the back"""
    r = Lobby("granite", (.075, .052, .043), TRAV, joint=1.5, course=1.25, slab=1.5, vein=.5, wallrough=.09, polish=.16)
    W, H, D = SIZE["granite"]
    r.coffers(4, 4, (.16, .1, .05), H, .22, .55, 6)
    for x in (-4.6, -2.75, 2.75, 4.6): r.lift(x, (.42, .27, .11), 2.9, 1.25, (.02, .016, .014))
    r.put(-1.6, 1.6, D - .3, D, 0, H - .6, r.stone(TRAV, .3, 1.6, 1.25, .25)); r.box(-1.25, 1.25, D - .35, D - .3, 2.2, 5.6, (.3, .1, .05), .9)
    for k in range(70): x, z, s = r.r.uniform(-1.2, 1.0), r.r.uniform(2.25, 5.3), r.r.uniform(.08, .5); r.box(x, min(1.22, x + s), D - .37, D - .35, z, z + s * .5, [v * r.r.uniform(.5, 1.4) for v in r.r.choice(((.45, .2, .06), (.6, .45, .2), (.2, .06, .04), (.1, .1, .14)))], .9)
    for x in (-3.65, 3.65):
        r.put(x - .55, x + .55, 5.6, 6.7, 0, H - .5, r.stone((.075, .052, .043), .08, 1.1, 1.25, .5)); r.box(x - .58, x + .58, 5.57, 6.73, 0, .18, (.02, .016, .014), .1)
    r.counter(0, D - 4.2, 4.4, 1.4, 1.12, (.07, .05, .04), TRAV)
    for s in (-1, 1):
        r.box(s * 4.7 - .95, s * 4.7 + .95, 2.4, 3.1, .3, .45, (.05, .035, .03), .5, bevel=.04); r.box(s * 4.7 - .8, s * 4.7 + .8, 2.5, 3.0, 0, .3, (.3, .19, .08), .3, metal=.8)
        for z in (3.1, 5.4): r.box(s * W / 2 - s * .02 - .12, s * W / 2 - s * .02 + .12, 3.9, 4.1, z, z + .8, (1, .8, .52), .5, 5); r.light(s * (W / 2 - .5), 4.0, z + .4, 45, .2)
        r.tree(s * 5.2, 7.7, 2.7, pot=(.05, .04, .035))
    for x in (-1, 0, 1): r.spot(x, D - 2.2, H - .7, (x, D, 3.6), 80, 50)
    return r


def white():
    """pale marble and glass, trees in tubs, a picture as large as the wall"""
    r = Lobby("white", (.74, .73, .7), (.66, .65, .62), (.78, .78, .77), joint=1.5, course=2.0, slab=1.0, vein=.14, wallrough=.2)
    W, H, D = SIZE["white"]
    for j in range(5): y = .9 + 2.5 * j; r.box(-W / 2 + .6, W / 2 - .6, y, y + .16, H - .03, H - .01, (1, .98, .94), .5, 7); r.light(-2.6, y, H - .5, 150, .3); r.light(2.6, y, H - .5, 150, .3)
    q = r.r; r.box(-3.4, 3.4, D - .08, D, 1.6, 6.4, (.05, .09, .2), .7)
    for k in range(120):
        u, z, w, h = q.uniform(-3.35, 2.6), q.uniform(1.65, 5.9), q.uniform(.15, 1.6), q.uniform(.08, .5); r.box(u, min(3.35, u + w), D - .1, D - .08, z, z + h, q.choice(((.05, .16, .34), (.08, .3, .42), (.75, .68, .5), (.7, .28, .08), (.6, .1, .08), (.04, .07, .16), (.7, .7, .66))), .7)
    r.counter(0, D - 3.6, 5.0, 1.4, 1.1, (.72, .71, .68), (.3, .19, .1))
    for x in (-5.2, 5.2): r.lift(x, STEEL, 2.6, 1.2, (.4, .4, .4))
    for s in (-1, 1):
        for y in (2.0, 5.2): r.tree(s * 4.9, y, 4.6, pot=(.7, .69, .66))
        r.box(s * 2.7 - 1.0, s * 2.7 + 1.0, 3.2, 3.75, .32, .44, (.06, .055, .05), .5, bevel=.04); r.box(s * 2.7 - .9, s * 2.7 + .9, 3.3, 3.65, 0, .32, (.7, .69, .66))
    for x in (-3, 0, 3): r.spot(x, D - 2.6, H - .3, (x, D, 4), 60, 60)
    return r


def club():
    """the hall of a house of flats: panels of walnut, a fire, rugs, lamps with shades"""
    r = Lobby("club", (.6, .55, .46), (.36, .31, .25), (.7, .67, .6), joint=30, course=30, slab=1.2, vein=.12, wallrough=.6)
    W, H, D = SIZE["club"]; q = r.r
    for k in range(9): x = -W / 2 + k; r.box(x + .015, x + .985, D - .05, D, .12, H - .2, shade(q.uniform(.85, 1.15), WALNUT), .35)
    for s in (-1, 1):
        for k in range(5): r.box(min(s * W / 2, s * W / 2 - s * .04), max(s * W / 2, s * W / 2 - s * .04), 4.0 + k + .015, 4.985 + k, .12, H - .2, shade(q.uniform(.85, 1.15), WALNUT), .35)
    r.put(-1.9, 1.9, D - .35, D, 0, H - .2, r.stone((.5, .46, .4), .3, 1.9, 1.0, .3)); r.box(-1.0, 1.0, D - .38, D - .3, .45, 1.05, (.02, .018, .016), .2)
    for k in range(40): x = q.uniform(-.9, .9); r.box(x - .02, x + .02, D - .4, D - .385, .5, .5 + q.uniform(.08, .32), (1, .42, .1), .5, 6)
    r.light(0, D - .7, .8, 22, .2, (1, .6, .3)); r.frame(0, 2.4, 2.4, 1.5, y=D - .36)
    r.box(-.95, .95, D - .37, D - .35, 1.6, 3.1, (.7, .66, .56))
    for _ in range(40): u, z, s = q.uniform(-.9, .6), q.uniform(1.65, 2.9), q.uniform(.1, .5); r.box(u, min(.92, u + s), D - .385, D - .37, z, min(3.08, z + s * .4), tone(q))
    r.rug(-3.0, 3.0, 2.6, 7.4, (.22, .1, .07), (.35, .3, .22)); r.sofa(-2.3, 6.0, 1.9, (.4, .36, .3), face=1); r.sofa(2.3, 6.0, 1.9, (.4, .36, .3), face=1)
    for x, y, t in ((-1.8, 3.4, 2.6), (1.8, 3.4, -2.6), (-.6, 3.0, 3.1)): r.armchair(x, y, (.1, .16, .15), t)
    r.table(0, 5.2, 1.5, .9, .4, WALNUT); r.cyl(.2, 5.2, .4, .62, .07, (.55, .3, .2), .11); r.bunch(.2, 5.2, .8)
    for x, y in ((-3.9, 7.7), (3.9, 7.7), (-3.9, 2.6), (3.9, 2.6)): r.box(x - .25, x + .25, y - .25, y + .25, 0, .6, WALNUT); r.cyl(x, y, .6, .95, .05, BRASS, .03, metal=.9); r.cyl(x, y, .95, 1.3, .24, (1, .84, .6), .16, emit=2.6); r.light(x, y, 1.5, 34, .12); r.light(x, y, .85, 20, .12)
    r.cove(-3.6, 3.6, .8, D - .9, H - .12, 6)
    for x in (-2.4, 0, 2.4):
        for y in (1.6, 4.4, 7.2): r.cyl(x, y, H - .02, H - .008, .06, (1, .95, .85), emit=40); r.light(x, y, H - .2, 30, .08)
    r.tree(-4.0, 1.2, 2.3); r.tree(4.0, 1.2, 2.3); return r


def foyer():
    """the grand foyer of a theatre: pairs of columns, a coffered vault with gilt, lanterns, doors into the house"""
    r = Lobby("foyer", CREAM, (.5, .44, .34), joint=1.4, course=.8, slab=.9, vein=.2, wallrough=.4)
    W, H, D = SIZE["foyer"]; m = r.stone((.56, .47, .34), .15, 30, 30, .6)
    n, R, z0 = 18, W / 2 - .55, H - 2.7; v, f = [], []       # the vault
    ell = lambda a: (-R * math.cos(a), z0 + 2.5 * math.sin(a))
    for i in range(n): a0, a1 = math.pi * i / n, math.pi * (i + 1) / n; (x0, z0_), (x1, z1_) = ell(a0), ell(a1); k = len(v); v += [(x0, 0, z0_), (x1, 0, z1_), (x1, D, z1_), (x0, D, z0_)]; f.append((k, k + 1, k + 2, k + 3))
    r.add(v, f, r.mat((.55, .47, .34), .6))
    for i in range(1, n, 2):     # ribs along and across, a rose in each field
        x, z = ell(math.pi * i / n); r.box(x - .05, x + .05, 0, D, z - .1, z + .02, (.62, .46, .2), .35, metal=.6)
    for j in range(13):
        y = D * j / 12
        for i in range(n): a = math.pi * (i + .5) / n; x, z = ell(a); r.box(x - .32, x + .32, y - .05, y + .05, z - .09, z + .12, (.66, .56, .38), .5)
        if j < 12:
            for i in range(2, n - 1, 2): x, z = ell(math.pi * i / n); r.ball(x, y + D / 24, z - .05, .1, (.62, .44, .16), sz=.5)
    for s in (-1, 1):
        r.box(min(s * W / 2, s * (W / 2 - .75)), max(s * W / 2, s * (W / 2 - .75)), 0, D, z0 - .45, z0, (.66, .6, .48), .5); r.box(min(s * W / 2, s * (W / 2 - .85)), max(s * W / 2, s * (W / 2 - .85)), 0, D, z0 - .12, z0, (.62, .46, .2), .35, metal=.6)
        for y in (.9, 1.7, 4.4, 5.2, 7.9, 8.7, 11.2): r.column(s * (W / 2 - .45), y, z0 - .57, .24, m, gilt=(.6, .43, .18))
        for y in (3.05, 6.55, 10.0):     # mirrors and doors between them, a lamp on each side
            r.box(min(s * W / 2, s * (W / 2 - .06)), max(s * W / 2, s * (W / 2 - .06)), y - .85, y + .85, 0, 3.4, (.3, .17, .08), .3); r.box(min(s * W / 2, s * (W / 2 - .08)), max(s * W / 2, s * (W / 2 - .08)), y - .74, y + .74, .1, 3.25, (.12, .06, .03), .25)
            for e in (-1, 1): r.box(min(s * W / 2, s * (W / 2 - .22)), max(s * W / 2, s * (W / 2 - .22)), y + e * 1.02 - .06, y + e * 1.02 + .06, 2.2, 2.55, (1, .85, .6), .5, 6)
    for x in (-2.5, 0, 2.5): r.box(x - .95, x + .95, D - .1, D, 0, 3.7, (.62, .46, .2), .35, metal=.6); r.box(x - .83, x + .83, D - .13, D - .02, .02, 3.55, (.2, .03, .03), .8); r.box(x - .01, x + .01, D - .14, D - .13, .02, 3.55, (.02, .01, .01)); [r.cyl(x + e * .1, D - .16, 1.0, 1.3, .02, BRASS, metal=.9) for e in (-1, 1)]
    r.box(-3.6, 3.6, D - .08, D, 4.1, 4.3, (.62, .46, .2), .35, metal=.6)
    for y in (2.6, 6.2, 9.8): r.chandelier(0, y, H - 2.6, .75, 330)
    for s in (-1, 1):
        for y in (3, 6.5, 10): r.light(s * (W / 2 - 1.2), y, 2.5, 60, .2)
    r.box(-1.5, 1.5, 0, D - .2, 0, .012, (.25, .03, .035), .95); [r.box(s * 1.5 - .05, s * 1.5 + .05, 0, D - .2, 0, .014, (.5, .36, .14), .9) for s in (-1, 1)]
    for s in (-1, 1): r.box(s * 3.2 - .8, s * 3.2 + .8, 4.6, 5.1, .3, .45, (.3, .05, .05), .9, bevel=.04); r.box(s * 3.2 - .75, s * 3.2 + .75, 4.65, 5.05, .1, .3, (.5, .36, .14), .4, metal=.6)
    return r


def nave():
    """pews, a raised altar under a hanging of rods with light on it, tall slits of coloured glass"""
    r = Lobby("nave", (.42, .39, .34), (.2, .12, .08), (.4, .38, .35), joint=1.6, course=1.2, slab=.4, vein=.15, wallrough=.7, polish=.3)
    W, H, D = SIZE["nave"]; q = r.r
    for i in range(9):      # ribs of concrete run up to the ceiling
        for s in (-1, 1): r.box(min(s * W / 2, s * (W / 2 - .5)), max(s * W / 2, s * (W / 2 - .5)), 1.2 + 2.2 * i, 1.55 + 2.2 * i, 0, H, (.45, .42, .37), .8)
    for i in range(6): x = -W / 2 + W * (i + .5) / 6; r.box(x - .18, x + .18, 0, D, H - .8, H, (.42, .39, .35), .8)
    for s in (-1, 1):
        for i in range(8):
            z = .9
            while z < H - 1.2: h = q.uniform(.15, .6); r.box(min(s * W / 2, s * (W / 2 - .03)), max(s * W / 2, s * (W / 2 - .03)), 2.0 + 2.2 * i, 2.9 + 2.2 * i, z, z + h, q.choice(((.06, .12, .4), (.5, .08, .05), (.6, .36, .07), (.06, .25, .16), (.2, .07, .3))), .3, .16); z += h + .03
    for x0, x1 in ((-6.6, -1.1), (1.1, 6.6)):       # pews
        for j in range(13):
            y = 1.4 + .98 * j; r.box(x0, x1, y, y + .4, .42, .47, OAK2, .4); r.box(x0, x1, y - .05, y, .3, .92, [v * .85 for v in OAK2], .4); r.box(x0, x1, y - .12, y - .04, .86, .9, OAK2, .4)
            for x in (x0, x1): r.box(x - .04, x + .04, y - .1, y + .42, 0, .95, [v * .7 for v in OAK2], .4)
    r.box(-1.0, 1.0, 0, D - 5, 0, .012, (.22, .035, .03), .95)
    for k in range(3): r.box(-5.2 + .5 * k, 5.2 - .5 * k, D - 4.6 + .45 * k, D, 0, .16 * (k + 1), (.55, .51, .44), .4)
    r.put(-1.4, 1.4, D - 2.6, D - 1.7, .48, 1.5, r.stone((.7, .67, .6), .2, 3, 3, .3)); r.box(-1.6, 1.6, D - 2.75, D - 1.6, 1.5, 1.6, (.72, .7, .64), .2)
    for x in (-1.2, -.95, .95, 1.2): r.cyl(x, D - 2.3, 1.6, 1.9, .025, (.8, .77, .68)); r.ball(x, D - 2.3, 1.94, .025, (1, .7, .35), 30, 1.6)
    r.box(-.09, .09, D - .12, D, 4.0, 8.2, (.55, .36, .13), .3, metal=.8); r.box(-1.2, 1.2, D - .12, D, 6.5, 6.7, (.55, .36, .13), .3, metal=.8)
    for _ in range(420): a, k, z = q.uniform(0, 6.283), q.uniform(0, 1) ** .5 * 1.7, q.uniform(3.4, 9.5); r.cyl(k * math.cos(a), D - 2.4 + k * math.sin(a) * .7, z, z + q.uniform(.4, 1.0), .012, (.8, .78, .7), n=5, metal=.7, rough=.25)
    for s in (-1, 1):     # the organ
        for k in range(11): x = s * (4.0 + .32 * k); r.cyl(x, D - .4, 1.4, 4.0 + 2.6 * math.sin(math.pi * (k + 1) / 12), .13, (.6, .58, .52), rough=.25, metal=.85)
        r.box(min(s * 3.7, s * 7.5), max(s * 3.7, s * 7.5), D - .8, D - .1, 0, 1.4, WALNUT, .4)
        r.cyl(s * 2.4, D - 3.0, .48, 1.5, .04, BRASS, metal=.9); r.ball(s * 2.4, D - 3.0, 1.56, .05, (1, .75, .4), 30, 1.4)
    for x in (-1.2, 0, 1.2): r.spot(x, D - 6, H - 1, (x * .6, D - 2.2, 2.4), 420, 40)
    for x in (-3.2, 3.2): r.spot(x, D - 6, H - 1, (x * 1.6, D - .4, 3.4), 260, 60)
    for x in (-3.9, 3.9):
        for y in (3, 6.6, 10.2, 13.8): r.cyl(x, y, H - 4.0, H, .012, DARK, n=6); r.cyl(x, y, H - 4.6, H - 4.0, .2, (1, .85, .62), .2, emit=5); r.light(x, y, H - 4.9, 190, .2)
    return r


def hotel():
    """the hall of a grand hotel: yellow marble columns, red carpet with a pattern, a gilded ceiling, crystal, palms"""
    r = Lobby("hotel", (.6, .5, .36), (.55, .5, .42), (.72, .66, .54), joint=1.6, course=30, slab=.8, vein=.2, wallrough=.4)
    W, H, D = SIZE["hotel"]; m = r.stone((.5, .34, .13), .1, 30, 30, .8); q = r.r
    r.coffers(3, 4, (.7, .62, .48), H, .5, .55, 5, gilt=(.62, .44, .17))
    for s in (-1, 1):
        for y in (1.6, 4.85, 8.1, 11.35): r.column(s * 3.9, y, H - .7, .36, m, gilt=(.62, .44, .17))
        for y in (3.2, 6.5, 9.7): r.box(min(s * W / 2, s * (W / 2 - .05)), max(s * W / 2, s * (W / 2 - .05)), y - 1.1, y + 1.1, .9, 5.0, (.62, .44, .17), .35, metal=.7); r.box(min(s * W / 2, s * (W / 2 - .07)), max(s * W / 2, s * (W / 2 - .07)), y - .95, y + .95, 1.05, 4.85, (.6, .62, .62), .03, metal=1.0)
        for y in (3.2, 6.5, 9.7): r.light(s * (W / 2 - .9), y, 3.4, 50, .2)
        r.tree(s * 4.7, 1.0, 2.6, (.05, .15, .04), (.4, .26, .1)); r.tree(s * 2.6, D - 1.0, 2.8, (.05, .15, .04), (.4, .26, .1))
    r.rug(-3.2, 3.2, .6, D - 2.4, (.28, .045, .035), (.42, .3, .12))
    r.counter(0, D - 2.2, 4.2, 1.2, 1.12, (.42, .28, .12), (.6, .56, .48)); r.box(-2.1, 2.1, D - .1, D, 1.2, 4.6, WALNUT, .35)
    for i in range(12):
        for j in range(5): r.box(-1.95 + .33 * i, -1.66 + .33 * i, D - .12, D - .1, 1.7 + .32 * j, 1.97 + .32 * j, (.03, .02, .015)); r.box(-1.9 + .33 * i, -1.8 + .33 * i, D - .125, D - .12, 1.72 + .32 * j, 1.8 + .32 * j, (.7, .66, .56))
    r.cyl(0, D - .12, 3.75, 3.76, .0, DARK); r.box(-.42, .42, D - .14, D - .1, 3.55, 4.4, (.62, .44, .17), .3, metal=.8); r.box(-.34, .34, D - .15, D - .14, 3.63, 4.32, (.85, .82, .72), .5, .8)
    for x, y, t in ((-2.2, 3.2, 2.2), (2.2, 3.2, -2.2), (-2.2, 6.0, .9), (2.2, 6.0, -.9)): r.armchair(x, y, (.12, .2, .14), t, .85)
    r.sofa(0, 6.8, 2.0, (.35, .1, .07), face=1); r.cyl(0, 4.6, .7, .76, .75, WALNUT, n=36); r.cyl(0, 4.6, 0, .7, .12, WALNUT, .08); r.cyl(0, 4.6, .76, 1.15, .1, (.2, .3, .5), .16); [r.bunch(x, 4.6 + y, 1.45 + z) for x, y, z in ((0, 0, .15), (-.18, .1, 0), (.18, -.1, 0))]
    r.chandelier(0, 4.6, H - 2.5, 1.0, 520, 16); r.chandelier(0, 9.0, H - 2.5, .8, 420, 14)
    return r


def museum():
    """a hall of travertine: arches along both sides, a broad stair at the back, a figure on a plinth, a banner"""
    r = Lobby("museum", (.62, .55, .43), (.52, .47, .38), (.68, .63, .54), joint=1.5, course=.75, slab=1.2, vein=.12, wallrough=.5)
    W, H, D = SIZE["museum"]; m = r.stone((.6, .53, .42), .5, 1.5, .75, .12); q = r.r
    r.coffers(5, 5, (.66, .6, .5), H, .3, .45, 5)
    for k in range(14): r.put(-3.0, 3.0, D - 5.2 + .32 * k, D, .17 * k, .17 * (k + 1), m)
    for s in (-1, 1):
        r.put(min(s * 3.0, s * 3.4), max(s * 3.0, s * 3.4), D - 5.4, D, 0, 3.2, m); r.box(min(s * 3.0, s * 3.4) - .05, max(s * 3.0, s * 3.4) + .05, D - 5.45, D, 3.2, 3.32, (.7, .64, .54), .4)
        for y in (1.7, 4.4, 7.1, 10.4):
            r.box(min(s * W / 2, s * (W / 2 - .04)), max(s * W / 2, s * (W / 2 - .04)), y - .85, y + .85, 0, 3.4, (.12, .1, .085), .6)
            n = 16; v = [(s * (W / 2 - .04), y, 3.4)] + [(s * (W / 2 - .04), y + .85 * math.cos(math.pi * k / n), 3.4 + .85 * math.sin(math.pi * k / n)) for k in range(n + 1)]
            r.add(v, [(0, k, k + 1) for k in range(1, n + 1)], r.mat((.12, .1, .085), .6)); r.box(min(s * (W / 2 - .05), s * (W / 2 - .13)), max(s * (W / 2 - .05), s * (W / 2 - .13)), y - 1.02, y - .85, 0, 3.4, (.68, .62, .5)); r.box(min(s * (W / 2 - .05), s * (W / 2 - .13)), max(s * (W / 2 - .05), s * (W / 2 - .13)), y + .85, y + 1.02, 0, 3.4, (.68, .62, .5))
            r.light(s * (W / 2 - 1.0), y, 4.6, 40, .2)
    r.put(-.6, .6, 4.6, 5.8, 0, 1.1, r.stone((.3, .28, .25), .3, 3, 3, .3)); c = (.18, .16, .13)       # somebody seated, of dark stone
    r.box(-.42, .42, 4.8, 5.6, 1.1, 1.45, c, .4, bevel=.12); r.cyl(0, 5.25, 1.45, 2.1, .3, c, .24, rough=.4); r.ball(0, 5.2, 2.36, .19, c, sz=1.2); [r.ball(s * .33, 5.05, 1.62, .15, c) for s in (-1, 1)]; [r.cyl(s * .33, 5.15, 1.6, 2.02, .09, c, .11) for s in (-1, 1)]
    for x, c in ((-4.4, (.5, .06, .05)), (4.4, (.07, .16, .3))): r.box(x - .55, x + .55, D - .06, D - .03, 2.6, 6.8, c, .9); [r.box(x - .4, x - .4 + q.uniform(.3, .8), D - .07, D - .06, 3.0 + .3 * k, 3.1 + .3 * k, (.75, .7, .6)) for k in range(5)]
    r.box(-1.7, 1.7, D - .05, D, 3.6, 6.6, (.1, .1, .1)); [r.box(u, min(1.65, u + s), D - .07, D - .05, z, min(6.55, z + s * .5), tone(q)) for u, z, s in ((q.uniform(-1.65, 1.2), q.uniform(3.65, 6.3), q.uniform(.1, .7)) for _ in range(80))]
    for x in (-1, 1): r.spot(x, D - 4, H - .6, (x * .5, D, 5), 90, 55); r.spot(x * 1.5, 2.4, H - .6, (0, 5.2, 2), 90, 40)
    r.box(3.6, 5.0, 2.6, 3.4, 0, 1.05, WALNUT, .4); r.box(3.55, 5.05, 2.55, 3.45, 1.05, 1.1, (.6, .56, .48), .2)
    for x in (-3.6, -1.9): r.box(x - .7, x + .7, 2.2, 2.7, .35, .47, WALNUT, .4); [r.box(x + e * .55 - .05, x + e * .55 + .05, 2.25, 2.65, 0, .35, DARK) for e in (-1, 1)]
    return r


for name in args[1:] or NAMES:
    globals()[name]().render()

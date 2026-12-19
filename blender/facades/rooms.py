"""Rooms behind the windows: 16 interiors rendered for pre-projected interior mapping.

  blender -b -P blender/facades/rooms.py -- <outdir> [index ...]     then   python blender/facades/pack_rooms.py <outdir>

A room is a box W x H x D (x right, z up, y away from the window). The camera stands D in front of the window opening
and frames it exactly, so a point (x, y, z) with x, z in -1..1 and depth d in 0..1 lands at (x, z) / (1 + d).
Lamps are neutral white; the shader gives them a colour temperature.
"""
import math
import random
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]
ONLY = [int(a) for a in argv[1:]]
RES = 512


class Room:
    def __init__(self, i, W, H, D, wall, floor, ceil=(0.75, 0.74, 0.72)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.i, self.W, self.H, self.D = i, W, H, D
        self.r = random.Random(100 + i)
        self.mats = {}
        t = 0.05
        self.box(-W / 2, W / 2, 0, D, -t, 0, floor, 0.45, wood=floor[0] > floor[2] * 1.6)
        self.box(-W / 2, W / 2, 0, D, H, H + t, ceil)
        self.box(-W / 2 - t, -W / 2, 0, D, -t, H + t, wall)
        self.box(W / 2, W / 2 + t, 0, D, -t, H + t, wall)
        self.box(-W / 2 - t, W / 2 + t, D, D + t, -t, H + t, wall)

    def mat(self, c, rough=0.7, emit=0.0, wood=False, metal=0.0):
        k = (tuple(round(v, 3) for v in c), rough, emit, wood, metal)
        if k in self.mats:
            return self.mats[k]
        m = bpy.data.materials.new("m")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*c, 1)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if emit:
            b.inputs["Emission Color"].default_value = (*c, 1)
            b.inputs["Emission Strength"].default_value = emit
        if wood:
            tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); br = nt.nodes.new("ShaderNodeTexBrick")
            mp.inputs["Rotation"].default_value = (0, 0, math.pi / 2)
            mp.inputs["Scale"].default_value = (1, 1, 1)
            br.inputs["Scale"].default_value = 1
            br.inputs["Brick Width"].default_value = 1.1
            br.inputs["Row Height"].default_value = 0.11
            br.inputs["Mortar Size"].default_value = 0.002
            br.inputs["Color1"].default_value = (*[v * 1.2 for v in c], 1); br.inputs["Color2"].default_value = (*[v * 0.75 for v in c], 1)
            br.inputs["Mortar"].default_value = (*[v * 0.3 for v in c], 1)
            nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], br.inputs["Vector"]); nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
        self.mats[k] = m
        return m

    def add(self, verts, faces, m, smooth=False):
        me = bpy.data.meshes.new("o"); me.from_pydata(verts, [], faces); me.update()
        o = bpy.data.objects.new("o", me); bpy.context.scene.collection.objects.link(o); me.materials.append(m)
        if smooth:
            for p in me.polygons: p.use_smooth = True
        return o

    def box(self, x0, x1, y0, y1, z0, z1, c, rough=0.7, emit=0.0, wood=False, metal=0.0, bevel=0.0):
        v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        o = self.add(v, f, self.mat(c, rough, emit, wood, metal))
        if bevel:
            b = o.modifiers.new("b", "BEVEL"); b.width = bevel; b.segments = 3
        return o

    def cyl(self, x, y, z0, z1, r0, c, r1=None, rough=0.6, emit=0.0, n=24, metal=0.0):
        r1 = r0 if r1 is None else r1
        v = [(x + r0 * math.cos(2 * math.pi * k / n), y + r0 * math.sin(2 * math.pi * k / n), z0) for k in range(n)]
        v += [(x + r1 * math.cos(2 * math.pi * k / n), y + r1 * math.sin(2 * math.pi * k / n), z1) for k in range(n)]
        f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
        return self.add(v, f, self.mat(c, rough, emit, False, metal))

    def ball(self, x, y, z, r, c, emit=0.0, sz=1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, y, z), segments=20, ring_count=12)
        o = bpy.context.object; o.scale.z = sz; o.data.materials.append(self.mat(c, 0.6, emit))

    def light(self, x, y, z, power, size=0.25, c=(1, 1, 1)):
        l = bpy.data.lights.new("l", "POINT"); l.energy = power; l.shadow_soft_size = size; l.color = c
        o = bpy.data.objects.new("l", l); o.location = (x, y, z); bpy.context.scene.collection.objects.link(o)

    def panel(self, x0, x1, y0, y1, z, e):
        self.box(x0, x1, y0, y1, z - 0.02, z, (1, 1, 1), 0.5, e)

    # furniture
    def lamp(self, x, y, h=1.55, floor=True, base=0.0, p=38):
        if floor:
            self.cyl(x, y, 0, 0.03, 0.14, (0.05, 0.05, 0.05)); self.cyl(x, y, 0.03, h - 0.1, 0.012, (0.1, 0.09, 0.07), metal=0.8)
        else:
            self.cyl(x, y, base, base + 0.26, 0.07, (0.3, 0.35, 0.36), 0.04); h = base + 0.42
        self.cyl(x, y, h - 0.14, h + 0.12, 0.19, (0.95, 0.88, 0.76), 0.13, emit=2.4)
        self.light(x, y, h + 0.22, p * 0.6, 0.1); self.light(x, y, h - 0.24, p * 0.5, 0.1)

    def pendant(self, x, y, z, r=0.2, p=60, c=(0.95, 0.92, 0.86), e=3):
        self.cyl(x, y, z + 0.1, self.H, 0.006, (0.05, 0.05, 0.05)); self.ball(x, y, z, r, c, e, 0.8); self.light(x, y, z - r - 0.08, p, 0.15)

    def frame(self, x, z, w, h, side=None, y=None):
        r = self.r
        cols = [[r.uniform(0.05, 0.8) for _ in range(3)] for _ in range(3)]
        def put(a0, a1, z0, z1, c, d):
            if side is None: self.box(a0, a1, self.D - d, self.D, z0, z1, c)
            else:
                X = side * self.W / 2
                self.box(min(X, X - side * d), max(X, X - side * d), a0, a1, z0, z1, c)
        put(x - w / 2, x + w / 2, z - h / 2, z + h / 2, r.choice([(0.03, 0.03, 0.03), (0.6, 0.5, 0.3), (0.8, 0.8, 0.8)]), 0.03)
        put(x - w / 2 + 0.03, x + w / 2 - 0.03, z - h / 2 + 0.03, z + h / 2 - 0.03, cols[0], 0.034)
        put(x - w * 0.25, x + w * 0.3, z - h * 0.3, z + h * 0.05, cols[1], 0.036); put(x - w * 0.05, x + w * 0.2, z - h * 0.05, z + h * 0.32, cols[2], 0.038)

    def plant(self, x, y, h=1.3, base=0.0):
        r = self.r
        self.cyl(x, y, base, base + 0.28, 0.11, (0.55, 0.3, 0.2), 0.15)
        v, f = [], []
        for k in range(70):
            a, e, l = r.uniform(0, 6.28), r.uniform(0.2, 1.45), r.uniform(0.35, 1) * (h - 0.28)
            z0 = base + 0.28
            d = (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
            s = (-math.sin(a) * 0.05, math.cos(a) * 0.05, 0)
            m = (x + d[0] * l * 0.6, y + d[1] * l * 0.6, z0 + d[2] * l * 0.8); t = (x + d[0] * l, y + d[1] * l, z0 + d[2] * l * 0.8 - 0.08)
            n = len(v); v += [(x, y, z0), (m[0] - s[0], m[1] - s[1], m[2]), t, (m[0] + s[0], m[1] + s[1], m[2])]; f.append((n, n + 1, n + 2, n + 3))
        self.add(v, f, self.mat((0.05, 0.14, 0.035), 0.5))

    def shelf(self, x0, x1, z0, z1, rows, depth=0.3, side=None, c=(0.35, 0.22, 0.12), a0=0, a1=0, goods=False):
        """Bookcase on the back wall, or on a side wall between the depths a0 and a1."""
        r = self.r
        def b(u0, u1, d0, d1, zz0, zz1, col, **k):
            if side is None: self.box(u0, u1, self.D - d1, self.D - d0, zz0, zz1, col, **k)
            else:
                X = side * self.W / 2; p, q = X - side * d0, X - side * d1
                self.box(min(p, q), max(p, q), u0, u1, zz0, zz1, col, **k)
        if side is not None: x0, x1 = a0, a1
        for k in range(rows + 1):
            z = z0 + (z1 - z0) * k / rows; b(x0, x1, 0, depth, z - 0.012, z + 0.012, c)
        for x in np.linspace(x0, x1, max(2, int((x1 - x0) / 0.8) + 1)): b(x - 0.012, x + 0.012, 0, depth, z0, z1, c)
        rh = (z1 - z0) / rows
        for k in range(rows):
            x = x0 + 0.03; z = z0 + rh * k + 0.012
            while x < x1 - 0.05:
                if goods:
                    w = r.uniform(0.06, 0.13); n = r.randint(2, 6); h = r.uniform(0.45, 0.85) * rh; col = [r.uniform(0.03, 0.85) for _ in range(3)]
                    for _ in range(n):
                        if x < x1 - w: b(x, x + w * 0.9, 0.05, depth - 0.02, z, z + h, col)
                        x += w
                else:
                    if r.random() < 0.12: x += r.uniform(0.05, 0.25); continue
                    w = r.uniform(0.02, 0.055); h = r.uniform(0.55, 0.88) * rh; g = r.uniform(0.02, 0.7); col = [min(0.9, max(0.02, g * r.uniform(0.5, 1.5))) for _ in range(3)]
                    b(x, x + w * 0.95, 0.03, r.uniform(0.15, 0.22), z, z + h, col); x += w

    def sofa(self, x, y, w, c, face=-1, d=0.9):
        y0, y1 = (y, y + d)
        self.box(x - w / 2, x + w / 2, y0, y1, 0.1, 0.42, c, 0.9, bevel=0.05); back = (y1 - 0.24, y1) if face < 0 else (y0, y0 + 0.24)
        self.box(x - w / 2, x + w / 2, *back, 0.3, 0.86, c, 0.9, bevel=0.06)
        for s in (-1, 1): self.box(x + s * w / 2 - 0.1, x + s * w / 2 + 0.1, y0, y1, 0.1, 0.62, c, 0.9, bevel=0.05)
        for k in range(3):
            px = x + (k - 1) * w * 0.27 + self.r.uniform(-0.05, 0.05)
            self.box(px - 0.2, px + 0.2, y1 - 0.40 if face < 0 else y0 + 0.24, y1 - 0.24 if face < 0 else y0 + 0.4, 0.44, 0.8, [self.r.uniform(0.1, 0.8) for _ in range(3)], 0.9, bevel=0.05)

    def table(self, x, y, w, d, h, c, t=0.04):
        self.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, h - t, h, c, 0.4)
        for sx in (-1, 1):
            for sy in (-1, 1): self.box(x + sx * (w / 2 - 0.06) - 0.025, x + sx * (w / 2 - 0.06) + 0.025, y + sy * (d / 2 - 0.06) - 0.025, y + sy * (d / 2 - 0.06) + 0.025, 0, h - t, c)

    def chair(self, x, y, c, face=1, h=0.45):
        self.box(x - 0.22, x + 0.22, y - 0.22, y + 0.22, h - 0.04, h, c); yb = y + face * 0.2
        self.box(x - 0.22, x + 0.22, yb - 0.02, yb + 0.02, h, h + 0.45, c)
        for sx in (-1, 1):
            for sy in (-1, 1): self.box(x + sx * 0.19 - 0.015, x + sx * 0.19 + 0.015, y + sy * 0.19 - 0.015, y + sy * 0.19 + 0.015, 0, h, c)

    def desk(self, x, y, w=1.5):
        self.table(x, y, w, 0.75, 0.74, (0.6, 0.58, 0.55), 0.03)
        for k in (-0.3, 0.3):
            self.box(x + k * w - 0.28, x + k * w + 0.28, y - 0.02, y + 0.01, 0.9, 1.25, (0.02, 0.02, 0.025), 0.3)
            self.box(x + k * w - 0.26, x + k * w + 0.26, y - 0.03, y - 0.021, 0.92, 1.23, (0.35, 0.5, 0.75), 0.3, 0.7)
            self.box(x + k * w - 0.03, x + k * w + 0.03, y, y + 0.03, 0.74, 0.95, (0.05, 0.05, 0.05))
        self.box(x - 0.24, x + 0.24, y - 0.75, y - 0.68, 0.5, 1.05, (0.04, 0.04, 0.045), 0.8, bevel=0.03); self.box(x - 0.24, x + 0.24, y - 0.72, y - 0.28, 0.42, 0.5, (0.04, 0.04, 0.045), 0.8); self.cyl(x, y - 0.5, 0.05, 0.42, 0.03, (0.1, 0.1, 0.1))

    def ceiling_grid(self, e, n=(2, 3)):
        W, D, H = self.W, self.D, self.H
        for a in range(1, int(W / 0.6) + 1): self.box(-W / 2 + a * 0.6 - 0.01, -W / 2 + a * 0.6 + 0.01, 0, D, H - 0.004, H, (0.45, 0.45, 0.45))
        for a in range(1, int(D / 0.6) + 1): self.box(-W / 2, W / 2, a * 0.6 - 0.01, a * 0.6 + 0.01, H - 0.004, H, (0.45, 0.45, 0.45))
        for a in range(n[0]):
            for b in range(n[1]):
                x, y = -W / 2 + (a + 0.5) * W / n[0], (b + 0.5) * D / n[1]
                self.panel(x - 0.3, x + 0.3, y - 0.6, y + 0.6, H, e)

    def skirting(self, c=(0.8, 0.79, 0.76)):
        W, D, H = self.W, self.D, self.H
        self.box(-W / 2, W / 2, D - 0.02, D, 0, 0.14, c); self.box(-W / 2, -W / 2 + 0.02, 0, D, 0, 0.14, c); self.box(W / 2 - 0.02, W / 2, 0, D, 0, 0.14, c)
        self.box(-W / 2, W / 2, D - 0.05, D, H - 0.09, H, c); self.box(-W / 2, -W / 2 + 0.05, 0, D, H - 0.09, H, c); self.box(W / 2 - 0.05, W / 2, 0, D, H - 0.09, H, c)

    def door(self, x, side=None, a=0, c=(0.75, 0.74, 0.7), h=2.1):
        if side is None:
            self.box(x - 0.5, x + 0.5, self.D - 0.03, self.D, 0, h + 0.08, c); self.box(x - 0.41, x + 0.41, self.D - 0.035, self.D, 0.01, h, [v * 0.85 for v in c])
            for z0, z1 in ((0.2, 0.9), (1.05, h - 0.15)): self.box(x - 0.3, x + 0.3, self.D - 0.045, self.D, z0, z1, [v * 0.95 for v in c])
        else:
            X = side * self.W / 2; q = lambda d: (min(X, X - side * d), max(X, X - side * d))
            self.box(*q(0.03), a - 0.5, a + 0.5, 0, h + 0.08, c); self.box(*q(0.035), a - 0.41, a + 0.41, 0.01, h, [v * 0.85 for v in c])

    def render(self):
        sc = bpy.context.scene
        cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
        co.location = (0, -self.D, self.H / 2); co.rotation_euler = (math.pi / 2, 0, 0)
        cam.sensor_fit = "HORIZONTAL"; cam.angle = 2 * math.atan(self.W / 2 / self.D)
        sc.render.resolution_x = RES * 2; sc.render.resolution_y = max(4, round(RES * 2 * self.H / self.W)); sc.render.resolution_percentage = 100
        w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 0.01
        sc.render.engine = "CYCLES"
        p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
        for d in p.devices: d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"; sc.cycles.samples = 512; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.cycles.max_bounces = 8
        sc.view_settings.view_transform = "Raw"
        sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
        sc.render.filepath = f"{OUT}/room_{self.i:02d}.exr"
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
        np.save(f"{OUT}/room_{self.i:02d}.npy", a.reshape(im.size[1], im.size[0], im.channels)[..., :3])


OAK, WALNUT, PINE = (0.36, 0.2, 0.09), (0.16, 0.08, 0.04), (0.5, 0.32, 0.16)


def r0():
    r = Room(0, 3.6, 2.8, 4.2, (0.62, 0.58, 0.5), OAK); r.skirting()
    r.box(-1.3, 1.3, 1.3, 3.2, 0, 0.012, (0.35, 0.12, 0.1), 0.95); r.sofa(-0.1, 3.15, 2.1, (0.12, 0.17, 0.24)); r.table(0, 2.1, 1.0, 0.55, 0.4, WALNUT)
    r.lamp(1.45, 3.75, p=60); r.plant(-1.5, 3.8, 1.7); r.frame(-0.45, 1.65, 0.8, 0.6); r.frame(0.45, 1.7, 0.6, 0.8); r.shelf(0, 0, 0, 1.9, 5, side=-1, a0=1.0, a1=2.6); r.light(0, 2, 2.6, 25, 0.3); return r


def r1():
    r = Room(1, 3.6, 2.9, 4.2, (0.28, 0.36, 0.34), WALNUT); r.skirting()
    r.shelf(-1.78, 1.78, 0, 2.6, 7); r.sofa(-0.9, 2.0, 0.95, (0.45, 0.2, 0.07), d=0.85); r.sofa(0.95, 2.2, 0.95, (0.5, 0.45, 0.35), d=0.85)
    r.pendant(0, 2.4, 2.05, 0.24, 70); r.table(0, 1.6, 0.6, 0.6, 0.42, OAK); r.lamp(-1.5, 3.2, p=30); r.frame(1.6, 1.6, 0.7, 0.9, side=1); return r


def r2():
    r = Room(2, 3.6, 2.7, 4.0, (0.55, 0.6, 0.62), PINE); r.skirting()
    r.box(-0.85, 0.85, 1.9, 3.9, 0.12, 0.5, (0.75, 0.73, 0.7), 0.95, bevel=0.08); r.box(-0.88, 0.88, 1.85, 3.1, 0.2, 0.56, (0.2, 0.28, 0.4), 0.95, bevel=0.08)
    r.box(-0.95, 0.95, 3.9, 4.0, 0, 1.25, (0.3, 0.27, 0.24), 0.9, bevel=0.04)
    for s in (-1, 1): r.box(s * 0.42 - 0.33, s * 0.42 + 0.33, 3.45, 3.85, 0.5, 0.68, (0.85, 0.84, 0.82), 0.95, bevel=0.07); r.box(s * 1.35 - 0.24, s * 1.35 + 0.24, 3.55, 3.98, 0, 0.55, WALNUT); r.lamp(s * 1.35, 3.76, floor=False, base=0.55, p=34)
    r.frame(0, 1.85, 1.2, 0.7); r.box(-1.8, -1.2, 0.8, 2.6, 0, 2.3, (0.72, 0.7, 0.66)); return r


def r3():
    r = Room(3, 3.6, 2.7, 3.6, (0.68, 0.67, 0.6), (0.4, 0.38, 0.34)); c = r.r.choice([(0.7, 0.7, 0.66), (0.2, 0.3, 0.28)])
    r.box(-1.8, 1.0, 3.0, 3.6, 0.08, 0.88, c); r.box(-1.8, 1.0, 2.96, 3.6, 0.88, 0.92, (0.5, 0.48, 0.45), 0.2)
    for k in range(5): r.box(-1.78 + k * 0.56, -1.26 + k * 0.56, 2.985, 3.0, 0.12, 0.84, [v * 1.05 for v in c]); r.box(-1.56 + k * 0.56, -1.44 + k * 0.56, 2.96, 2.98, 0.74, 0.76, (0.3, 0.3, 0.3), metal=1)
    for k in (0, 1, 3, 4): r.box(-1.78 + k * 0.56, -1.26 + k * 0.56, 3.25, 3.6, 1.45, 2.3, c)
    r.box(-0.66, -0.14, 3.1, 3.6, 1.6, 2.7, (0.5, 0.5, 0.5), 0.3, metal=0.9); r.box(1.05, 1.75, 2.9, 3.6, 0, 1.85, (0.6, 0.6, 0.62), 0.25, metal=0.9)
    r.box(-1.8, 1.0, 3.57, 3.6, 0.92, 1.45, (0.75, 0.78, 0.76), 0.15); r.table(0, 1.6, 1.6, 0.8, 0.9, OAK)
    for x in (-0.45, 0.45): r.pendant(x, 1.6, 1.85, 0.13, 32)
    for k in range(6): r.cyl(-1.5 + 0.4 * k, 3.35, 0.92, 0.92 + r.r.uniform(0.12, 0.3), 0.05, [r.r.uniform(0.1, 0.8) for _ in range(3)])
    r.panel(-0.6, 0.6, 2.2, 2.5, 2.7, 5); return r


def r4():
    r = Room(4, 3.6, 2.9, 4.0, (0.5, 0.2, 0.15), OAK); r.skirting()
    r.table(0, 2.2, 1.9, 0.95, 0.75, WALNUT)
    for x in (-0.6, 0, 0.6): r.chair(x, 2.95, (0.1, 0.06, 0.04), 1); r.chair(x, 1.45, (0.1, 0.06, 0.04), -1)
    r.pendant(0, 2.2, 1.85, 0.27, 85); r.box(-1.1, 1.1, 3.6, 4.0, 0, 0.85, WALNUT, 0.35); r.frame(0, 1.75, 1.5, 0.95)
    r.plant(1.55, 3.5, 1.6); r.cyl(-0.8, 3.8, 0.85, 1.2, 0.09, (0.1, 0.25, 0.4)); r.lamp(0.85, 3.8, floor=False, base=0.85, p=18); return r


def r5():
    r = Room(5, 3.4, 2.7, 3.8, (0.72, 0.7, 0.66), PINE); r.skirting()
    r.desk(-0.2, 3.2, 1.7); r.shelf(-1.7, 1.7, 1.55, 2.4, 2, 0.28); r.shelf(0, 0, 0, 2.2, 6, side=1, a0=1.2, a1=3.0); r.lamp(-1.4, 3.4, p=45); r.panel(-0.2, 0.2, 1.6, 2.0, 2.7, 6); r.plant(-1.4, 1.6, 1.1); return r


def r6():
    r = Room(6, 3.8, 2.7, 4.4, (0.42, 0.42, 0.44), WALNUT); r.skirting()
    r.box(-0.75, 0.75, 4.34, 4.38, 1.0, 1.85, (0.02, 0.02, 0.02), 0.2); r.box(-0.72, 0.72, 4.33, 4.34, 1.03, 1.82, (0.25, 0.45, 0.8), 0.2, 2.2); r.box(-1.1, 1.1, 3.95, 4.4, 0.1, 0.55, OAK)
    r.sofa(0, 1.2, 2.2, (0.3, 0.28, 0.26), face=1); r.light(0, 3.9, 1.4, 14, 0.5, (0.5, 0.7, 1)); r.lamp(1.6, 3.9, p=22); r.plant(-1.6, 3.9, 1.3); r.table(0, 2.9, 1.1, 0.6, 0.4, OAK); return r


def r7():
    r = Room(7, 3.0, 2.9, 4.6, (0.66, 0.6, 0.46), OAK); r.skirting(); r.door(0.75); r.door(0, side=-1, a=2.6)
    for k in range(9): r.box(-1.5, -0.45, 3.0 + k * 0.17, 4.6, 0, 0.18 * (k + 1), (0.45, 0.3, 0.17))
    for k in range(9): r.cyl(-0.47, 3.05 + k * 0.17, 0.18 * (k + 1), 0.18 * (k + 1) + 0.85, 0.018, (0.8, 0.79, 0.76))
    r.pendant(0.3, 2.2, 2.3, 0.18, 70); r.box(1.1, 1.5, 1.6, 2.5, 0, 0.85, WALNUT); r.frame(2.05, 1.6, 0.6, 0.8, side=1); r.lamp(1.3, 1.9, floor=False, base=0.85, p=16); return r


def office(i, wall, n):
    r = Room(i, 4.2, 3.0, 7.0, wall, (0.16, 0.17, 0.19), (0.72, 0.72, 0.7)); r.ceiling_grid(n); return r


def r8():
    r = office(8, (0.7, 0.7, 0.68), 7)
    for y in (1.9, 3.7, 5.5):
        for x in (-1.1, 1.1): r.desk(x, y, 1.7); r.box(x - 0.9, x + 0.9, y + 0.4, y + 0.44, 0.3, 1.2, (0.25, 0.32, 0.38), 0.95)
    return r


def r9():
    r = office(9, (0.6, 0.63, 0.66), 6); r.table(0, 3.6, 1.4, 3.6, 0.74, (0.3, 0.18, 0.1), 0.05)
    for k in range(5):
        for s in (-1, 1): r.box(s * 1.05 - 0.22, s * 1.05 + 0.22, 2.1 + k * 0.75, 2.5 + k * 0.75, 0.42, 0.5, (0.04, 0.04, 0.05)); r.box(s * 1.25 - 0.03, s * 1.25 + 0.03, 2.1 + k * 0.75, 2.5 + k * 0.75, 0.5, 1.05, (0.04, 0.04, 0.05))
    r.box(-0.9, 0.9, 6.92, 6.98, 1.1, 2.1, (0.02, 0.02, 0.02), 0.2); r.box(-0.87, 0.87, 6.91, 6.92, 1.13, 2.07, (0.6, 0.7, 0.85), 0.2, 0.8); r.plant(1.7, 6.5, 1.6); return r


def r10():
    r = office(10, (0.66, 0.62, 0.55), 6); r.desk(-0.4, 2.6, 1.9); r.shelf(-2.1, 2.1, 0, 2.2, 5, 0.35, c=(0.4, 0.38, 0.35)); r.door(0, side=1, a=4.5); r.plant(-1.7, 1.2, 1.4); r.frame(4.0, 1.7, 1.2, 0.8, side=-1)
    for x in (-0.8, 0.8): r.chair(x, 4.6, (0.08, 0.1, 0.14))
    return r


def r11():
    r = office(11, (0.74, 0.74, 0.72), 5); r.door(-0.9); r.door(0.9)
    for y in (2.4, 4.6): r.box(-2.1, 0.3, y, y + 0.06, 0, 1.45, (0.42, 0.44, 0.46), 0.95); r.box(0.27, 0.33, y - 1.5, y, 0, 1.45, (0.42, 0.44, 0.46), 0.95); r.desk(-0.9, y - 0.45, 1.6)
    r.box(1.5, 2.05, 5.2, 6.6, 0, 1.3, (0.55, 0.56, 0.58), 0.5); return r


def r12():
    r = Room(12, 5.6, 3.4, 6.5, (0.72, 0.72, 0.68), (0.5, 0.49, 0.46))
    r.shelf(-2.78, 2.78, 0, 2.5, 6, 0.45, goods=True, c=(0.7, 0.7, 0.7)); r.shelf(0, 0, 0, 2.3, 5, 0.45, side=-1, a0=1.5, a1=6, goods=True, c=(0.7, 0.7, 0.7)); r.shelf(0, 0, 0, 2.3, 5, 0.45, side=1, a0=2.5, a1=6, goods=True, c=(0.7, 0.7, 0.7))
    for x0 in (-0.9, 0.55):
        for k in range(4):
            z = 0.1 + 0.36 * k; r.box(x0, x0 + 0.5, 2.6, 5.2, z - 0.02, z, (0.7, 0.7, 0.7)); y = 2.6
            while y < 5.1:
                w = r.r.uniform(0.12, 0.3); r.box(x0 + 0.03, x0 + 0.47, y, y + w * 0.92, z, z + r.r.uniform(0.18, 0.3), [r.r.uniform(0.04, 0.85) for _ in range(3)]); y += w
    r.box(1.3, 2.7, 1.2, 1.8, 0, 1.05, (0.35, 0.22, 0.14))
    for y in (1.2, 3.2, 5.2):
        for x in (-1.6, 0, 1.6): r.panel(x - 0.09, x + 0.09, y - 0.6, y + 0.6, 3.4, 16)
    return r


def r13():
    r = Room(13, 5.6, 3.6, 6.0, (0.78, 0.76, 0.72), OAK)
    for s in (-1, 1):
        r.cyl(s * 2.45, 1.6, 1.62, 1.62, 0.01, (0.1, 0.1, 0.1))
        r.box(s * 2.45 - 0.012, s * 2.45 + 0.012, 1.4, 5.2, 1.6, 1.625, (0.1, 0.1, 0.1)); y = 1.5
        g = [r.r.uniform(0.05, 0.6) for _ in range(3)]
        while y < 5.1:
            if r.r.random() < 0.08: g = [r.r.uniform(0.03, 0.7) for _ in range(3)]
            r.box(s * 2.45 - 0.22, s * 2.45 + 0.22, y, y + 0.03, 1.62 - r.r.uniform(0.7, 1.05), 1.57, [max(0.02, v * r.r.uniform(0.7, 1.3)) for v in g], 0.95); y += 0.055
    r.table(0, 2.6, 1.8, 0.9, 0.8, (0.6, 0.5, 0.38))
    for k in range(9): r.box(-0.8 + (k % 5) * 0.34, -0.52 + (k % 5) * 0.34, 2.25 + (k // 5) * 0.42, 2.6 + (k // 5) * 0.42, 0.8, 0.8 + r.r.uniform(0.05, 0.2), [r.r.uniform(0.05, 0.8) for _ in range(3)], 0.95)
    for x in (-0.95, 0.95):  # dress forms near the window
        r.cyl(x, 0.9, 0.9, 1.45, 0.14, [r.r.uniform(0.05, 0.6) for _ in range(3)], 0.2, 0.9); r.cyl(x, 0.9, 0.35, 0.9, 0.3, [r.r.uniform(0.05, 0.6) for _ in range(3)], 0.14, 0.9); r.cyl(x, 0.9, 0, 0.4, 0.015, (0.05, 0.05, 0.05)); r.cyl(x, 0.9, 1.45, 1.6, 0.05, (0.7, 0.6, 0.5))
    r.box(-1.0, 1.0, 5.0, 5.5, 0, 1.0, (0.25, 0.24, 0.22)); r.frame(0, 2.2, 1.6, 1.0)
    for x in (-1.8, 0, 1.8):
        for y in (1.2, 2.8, 4.4): r.cyl(x, y, 3.3, 3.45, 0.06, (1, 1, 1), emit=8); r.light(x, y, 3.2, 55, 0.08)
    return r


def r14():
    r = Room(14, 5.6, 3.6, 6.5, (0.2, 0.26, 0.24), WALNUT)
    r.box(-2.2, 1.6, 4.3, 4.9, 0, 1.08, (0.35, 0.2, 0.1)); r.box(-2.3, 1.7, 4.2, 5.0, 1.08, 1.13, (0.6, 0.58, 0.55), 0.2); r.box(-2.4, 1.4, 6.42, 6.48, 1.9, 2.9, (0.03, 0.03, 0.03))
    for k in range(3):
        for j in range(7): r.box(-2.2 + k * 1.25, -2.2 + k * 1.25 + r.r.uniform(0.5, 0.95), 6.40, 6.42, 2.0 + j * 0.115, 2.045 + j * 0.115, (0.8, 0.8, 0.75))
    r.shelf(-2.4, 1.4, 1.05, 1.75, 2, 0.3, goods=True); r.box(0.4, 1.2, 4.45, 4.85, 1.13, 1.6, (0.5, 0.5, 0.52), 0.25, metal=0.9); r.box(-2.0, -0.8, 4.35, 4.85, 1.13, 1.5, (0.8, 0.75, 0.6), 0.2, 0.6)
    for x, y in ((-1.8, 1.4), (0.1, 1.5), (1.9, 1.3), (-0.9, 2.9), (1.3, 3.0)):
        r.cyl(x, y, 0.7, 0.74, 0.33, OAK); r.cyl(x, y, 0, 0.7, 0.03, (0.05, 0.05, 0.05)); r.cyl(x, y, 0, 0.02, 0.2, (0.05, 0.05, 0.05)); r.chair(x - 0.55, y, (0.08, 0.07, 0.06)); r.chair(x + 0.55, y, (0.08, 0.07, 0.06), -1); r.cyl(x + 0.1, y, 0.74, 0.84, 0.04, (0.8, 0.8, 0.78))
    for x in (-1.8, -0.6, 0.6, 1.8): r.pendant(x, 4.4, 2.35, 0.14, 42)
    for x in (-1.6, 0, 1.6): r.pendant(x, 1.9, 2.5, 0.16, 48)
    r.plant(2.4, 5.6, 1.8); return r


def r15():
    r = Room(15, 5.6, 3.8, 7.0, (0.62, 0.57, 0.48), (0.42, 0.4, 0.37), (0.8, 0.79, 0.76))
    r.box(-2.8, 2.8, 6.9, 7, 0, 3.8, (0.4, 0.34, 0.27), 0.15)
    for x in (-1.5, 0.2): r.box(x - 0.55, x + 0.55, 6.86, 6.9, 0, 2.3, (0.55, 0.5, 0.42), 0.25, metal=1); r.box(x - 0.005, x + 0.005, 6.85, 6.86, 0, 2.3, (0.05, 0.05, 0.05))
    r.box(1.2, 2.6, 3.6, 4.4, 0, 1.1, WALNUT, 0.3); r.box(1.1, 2.7, 3.5, 4.5, 1.1, 1.15, (0.6, 0.58, 0.55), 0.1); r.plant(-2.4, 5.9, 2.0); r.plant(-2.4, 1.4, 1.8); r.sofa(-1.7, 3.2, 1.6, (0.25, 0.2, 0.16)); r.frame(3.6, 2.0, 1.8, 1.2, side=-1)
    r.lamp(1.4, 3.8, floor=False, base=1.15, p=18)
    for y in (1.4, 3.5, 5.6): r.panel(-0.9, 0.9, y - 0.5, y + 0.5, 3.8, 6)
    return r


for i in ONLY or range(16):
    globals()[f"r{i}"]().render()

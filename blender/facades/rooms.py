"""Rooms behind the windows: 28 interiors rendered for pre-projected interior mapping, one picture per group of lights.

  blender -b -P blender/facades/rooms.py -- <outdir> [index ...]     then   python blender/facades/pack_rooms.py <outdir>

Groups: day (a window of radiance 1), ceil (what hangs from the ceiling), lamp (table and floor lamps), tv (a screen), hall (light through
an open door). Light adds up, so the shader mixes them per room and hour. Offices, shops and the lobby have day and ceil only.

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
HOME = ("day", "ceil", "lamp", "tv", "hall")


def mute(c, k=0.5):
    """Things people own are duller than random numbers."""
    g = sum(c) / 3
    return [g + (v - g) * k for v in c]


class Room:
    def __init__(self, i, W, H, D, wall, floor, ceil=(0.75, 0.74, 0.72)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.i, self.W, self.H, self.D = i, W, H, D
        self.r = random.Random(100 + i)
        self.mats = {}
        self.home = i < 8 or 15 < i < 20
        self.grp, self.emit, self.lit = "ceil", [], []
        t = 0.05
        self.box(-W / 2, W / 2, 0, D, -t, 0, floor, 0.45, wood=floor[0] > floor[2] * 1.6)
        self.box(-W / 2, W / 2, 0, D, H, H + t, ceil)
        self.box(-W / 2 - t, -W / 2, 0, D, -t, H + t, wall)
        self.box(W / 2, W / 2 + t, 0, D, -t, H + t, wall)
        self.box(-W / 2 - t, W / 2 + t, D, D + t, -t, H + t, wall)

    def mat(self, c, rough=0.7, emit=0.0, wood=False, metal=0.0):
        k = (tuple(round(v, 3) for v in c), rough, emit, wood, metal, self.grp if emit else "")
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
            self.emit.append((b.inputs["Emission Strength"], emit, self.grp))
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
        self.lit.append((l, power, self.grp))

    def sheet(self, v, e, grp, seen=False):
        """A glowing rectangle: the window, a screen, an open door."""
        was, self.grp = self.grp, grp
        o = self.add(v, [(0, 1, 2, 3)], self.mat((0.05, 0.045, 0.04), 0.9)); m = o.data.materials[0].copy(); o.data.materials[0] = m
        b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Emission Color"].default_value = (1, 1, 1, 1); b.inputs["Emission Strength"].default_value = e
        self.emit.append((b.inputs["Emission Strength"], e, grp)); o.visible_camera = seen; self.grp = was

    def hall(self, side, a, e=1.6):
        """An open door in a side wall with a lit corridor behind it."""
        X = side * (self.W / 2 - 0.004); q = lambda d: (min(X, X - side * d), max(X, X - side * d))
        self.sheet([(X, a - 0.41, 0.01), (X, a + 0.41, 0.01), (X, a + 0.41, 2.05), (X, a - 0.41, 2.05)], e, "hall", True)
        for u0, u1, z0, z1 in ((-0.5, -0.41, 0, 2.14), (0.41, 0.5, 0, 2.14), (-0.5, 0.5, 2.05, 2.14)): self.box(*q(0.03), a + u0, a + u1, z0, z1, (0.78, 0.77, 0.73))
        self.box(min(X, X - side * 0.78), max(X, X - side * 0.78), a + 0.42, a + 0.46, 0.01, 2.04, (0.76, 0.75, 0.71))

    def tv(self, x=0.4, e=2.0):
        """A set that stands beside the window and faces the room: only its light is seen."""
        self.sheet([(x - 0.6, 0.1, 0.55), (x + 0.6, 0.1, 0.55), (x + 0.6, 0.1, 1.25), (x - 0.6, 0.1, 1.25)], e, "tv")

    def panel(self, x0, x1, y0, y1, z, e):
        self.box(x0, x1, y0, y1, z - 0.02, z, (1, 1, 1), 0.5, e)

    def bar3(self, a, b, t, c):
        d = np.subtract(b, a); u = np.cross(d, (1, 0, 0)); u = u / np.linalg.norm(u) * t / 2; v = np.cross(d, u); v = v / np.linalg.norm(v) * t / 2
        p = [tuple(np.add(q, np.add(np.multiply(u, i), np.multiply(v, j)))) for q in (a, b) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        self.add(p, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (0, 3, 2, 1), (4, 5, 6, 7)], self.mat(c, 0.4))

    # furniture
    def lamp(self, x, y, h=1.55, floor=True, base=0.0, p=38):
        was, self.grp = self.grp, "lamp"
        if floor:
            self.cyl(x, y, 0, 0.03, 0.14, (0.05, 0.05, 0.05)); self.cyl(x, y, 0.03, h - 0.1, 0.012, (0.1, 0.09, 0.07), metal=0.8)
        else:
            self.cyl(x, y, base, base + 0.26, 0.07, (0.3, 0.35, 0.36), 0.04); h = base + 0.42
        self.cyl(x, y, h - 0.14, h + 0.12, 0.19, (0.95, 0.88, 0.76), 0.13, emit=2.4)
        self.light(x, y, h + 0.22, p * 0.6, 0.1); self.light(x, y, h - 0.24, p * 0.5, 0.1); self.grp = was

    def pendant(self, x, y, z, r=0.2, p=60, c=(0.95, 0.92, 0.86), e=3):
        self.cyl(x, y, z + 0.1, self.H, 0.006, (0.05, 0.05, 0.05)); self.ball(x, y, z, r, c, e, 0.8); self.light(x, y, z - r - 0.08, p, 0.15)

    def frame(self, x, z, w, h, side=None, y=None):
        r = self.r
        cols = [mute([r.uniform(0.05, 0.75) for _ in range(3)], 0.4) for _ in range(3)]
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
                    w = r.uniform(0.06, 0.13); n = r.randint(2, 6); h = r.uniform(0.45, 0.85) * rh; col = mute([r.uniform(0.03, 0.8) for _ in range(3)], 0.55)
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
            self.box(px - 0.2, px + 0.2, y1 - 0.40 if face < 0 else y0 + 0.24, y1 - 0.24 if face < 0 else y0 + 0.4, 0.44, 0.8, mute([self.r.uniform(0.1, 0.75) for _ in range(3)]), 0.9, bevel=0.05)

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
        was, self.grp = self.grp, "tv" if self.home else self.grp
        self.table(x, y, w, 0.75, 0.74, (0.6, 0.58, 0.55), 0.03)
        for k in (-0.3, 0.3):
            self.box(x + k * w - 0.28, x + k * w + 0.28, y - 0.02, y + 0.01, 0.9, 1.25, (0.02, 0.02, 0.025), 0.3)
            self.box(x + k * w - 0.26, x + k * w + 0.26, y - 0.03, y - 0.021, 0.92, 1.23, (0.35, 0.5, 0.75), 0.3, 0.7)
            self.box(x + k * w - 0.03, x + k * w + 0.03, y, y + 0.03, 0.74, 0.95, (0.05, 0.05, 0.05))
        self.box(x - 0.24, x + 0.24, y - 0.75, y - 0.68, 0.5, 1.05, (0.04, 0.04, 0.045), 0.8, bevel=0.03); self.box(x - 0.24, x + 0.24, y - 0.72, y - 0.28, 0.42, 0.5, (0.04, 0.04, 0.045), 0.8); self.cyl(x, y - 0.5, 0.05, 0.42, 0.03, (0.1, 0.1, 0.1)); self.grp = was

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

    def rose(self, x, y, r=0.38):
        """Plaster rose round the ceiling light."""
        for k, (q, d) in enumerate(((r, 0.02), (r * 0.78, 0.035), (r * 0.4, 0.05))): self.cyl(x, y, self.H - d, self.H, q, (0.8, 0.79, 0.77), q * 1.05, n=40)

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
        w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 0
        ww, z0, z1 = (min(1.5, self.W * 0.42), 0.7, self.H - 0.35) if self.home else (self.W * 0.9, 0.7 if self.i < 12 else 0.4, self.H - 0.3)
        self.sheet([(-ww / 2, 0.02, z0), (ww / 2, 0.02, z0), (ww / 2, 0.02, z1), (-ww / 2, 0.02, z1)], 1.0, "day")
        sc.render.engine = "CYCLES"
        p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
        for d in p.devices: d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"; sc.cycles.samples = 384; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.cycles.max_bounces = 8
        sc.render.use_persistent_data = True
        sc.view_settings.view_transform = "Raw"
        sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
        for g in HOME if self.home else HOME[:2]:
            for s, e, q in self.emit: s.default_value = e if q == g else 0
            for l, e, q in self.lit: l.energy = e if q == g else 0
            sc.render.filepath = f"{OUT}/room_{self.i:02d}_{g}.exr"
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(sc.render.filepath); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
            np.save(f"{OUT}/room_{self.i:02d}_{g}.npy", a.reshape(im.size[1], im.size[0], im.channels)[..., :3]); bpy.data.images.remove(im)


OAK, WALNUT, PINE = (0.36, 0.2, 0.09), (0.16, 0.08, 0.04), (0.5, 0.32, 0.16)


def r0():
    r = Room(0, 3.6, 2.8, 4.2, (0.62, 0.58, 0.5), OAK); r.skirting()
    r.box(-1.3, 1.3, 1.3, 3.2, 0, 0.012, (0.35, 0.12, 0.1), 0.95); r.sofa(-0.1, 3.15, 2.1, (0.12, 0.17, 0.24)); r.table(0, 2.1, 1.0, 0.55, 0.4, WALNUT)
    r.lamp(1.45, 3.75, p=60); r.plant(-1.5, 3.8, 1.7); r.frame(-0.45, 1.65, 0.8, 0.6); r.frame(0.45, 1.7, 0.6, 0.8); r.shelf(0, 0, 0, 1.9, 5, side=-1, a0=1.0, a1=2.6); r.rose(0, 2.1); r.pendant(0, 2.1, 2.3, 0.18, 60); r.hall(1, 2.0); r.tv(-0.5); return r


def r1():
    r = Room(1, 3.6, 2.9, 4.2, (0.28, 0.36, 0.34), WALNUT); r.skirting()
    r.shelf(-1.78, 1.78, 0, 2.6, 7); r.sofa(-0.9, 2.0, 0.95, (0.45, 0.2, 0.07), d=0.85); r.sofa(0.95, 2.2, 0.95, (0.5, 0.45, 0.35), d=0.85)
    r.rose(0, 2.4); r.pendant(0, 2.4, 2.05, 0.24, 70); r.table(0, 1.6, 0.6, 0.6, 0.42, OAK); r.lamp(-1.5, 3.2, p=30); r.frame(1.6, 1.6, 0.7, 0.9, side=1); r.hall(-1, 1.4); r.tv(); return r


def r2():
    r = Room(2, 3.6, 2.7, 4.0, (0.55, 0.6, 0.62), PINE); r.skirting()
    r.box(-0.85, 0.85, 1.9, 3.9, 0.12, 0.5, (0.75, 0.73, 0.7), 0.95, bevel=0.08); r.box(-0.88, 0.88, 1.85, 3.1, 0.2, 0.56, (0.2, 0.28, 0.4), 0.95, bevel=0.08)
    r.box(-0.95, 0.95, 3.9, 4.0, 0, 1.25, (0.3, 0.27, 0.24), 0.9, bevel=0.04)
    for s in (-1, 1): r.box(s * 0.42 - 0.33, s * 0.42 + 0.33, 3.45, 3.85, 0.5, 0.68, (0.85, 0.84, 0.82), 0.95, bevel=0.07); r.box(s * 1.35 - 0.24, s * 1.35 + 0.24, 3.55, 3.98, 0, 0.55, WALNUT); r.lamp(s * 1.35, 3.76, floor=False, base=0.55, p=34)
    r.frame(0, 1.85, 1.2, 0.7); r.box(-1.8, -1.2, 0.8, 2.6, 0, 2.3, (0.72, 0.7, 0.66)); r.pendant(0, 2.0, 2.5, 0.19, 55); r.hall(1, 2.3); r.tv(0); return r


def r3():
    r = Room(3, 3.6, 2.7, 3.6, (0.68, 0.67, 0.6), (0.4, 0.38, 0.34)); c = r.r.choice([(0.7, 0.7, 0.66), (0.2, 0.3, 0.28)])
    r.box(-1.8, 1.0, 3.0, 3.6, 0.08, 0.88, c); r.box(-1.8, 1.0, 2.96, 3.6, 0.88, 0.92, (0.5, 0.48, 0.45), 0.2)
    for k in range(5): r.box(-1.78 + k * 0.56, -1.26 + k * 0.56, 2.985, 3.0, 0.12, 0.84, [v * 1.05 for v in c]); r.box(-1.56 + k * 0.56, -1.44 + k * 0.56, 2.96, 2.98, 0.74, 0.76, (0.3, 0.3, 0.3), metal=1)
    for k in (0, 1, 3, 4): r.box(-1.78 + k * 0.56, -1.26 + k * 0.56, 3.25, 3.6, 1.45, 2.3, c)
    r.box(-0.66, -0.14, 3.1, 3.6, 1.6, 2.7, (0.5, 0.5, 0.5), 0.3, metal=0.9); r.box(1.05, 1.75, 2.9, 3.6, 0, 1.85, (0.6, 0.6, 0.62), 0.25, metal=0.9)
    r.box(-1.8, 1.0, 3.57, 3.6, 0.92, 1.45, (0.75, 0.78, 0.76), 0.15); r.table(0, 1.6, 1.6, 0.8, 0.9, OAK)
    for x in (-0.45, 0.45): r.pendant(x, 1.6, 1.85, 0.13, 32)
    for k in range(6): r.cyl(-1.5 + 0.4 * k, 3.35, 0.92, 0.92 + r.r.uniform(0.12, 0.3), 0.05, [r.r.uniform(0.1, 0.8) for _ in range(3)])
    r.panel(-0.6, 0.6, 2.2, 2.5, 2.7, 5); r.hall(-1, 1.5); r.tv(-0.6, 1.2); return r


def r4():
    r = Room(4, 3.6, 2.9, 4.0, (0.5, 0.2, 0.15), OAK); r.skirting()
    r.table(0, 2.2, 1.9, 0.95, 0.75, WALNUT)
    for x in (-0.6, 0, 0.6): r.chair(x, 2.95, (0.1, 0.06, 0.04), 1); r.chair(x, 1.45, (0.1, 0.06, 0.04), -1)
    r.rose(0, 2.2); r.pendant(0, 2.2, 1.85, 0.27, 85); r.box(-1.1, 1.1, 3.6, 4.0, 0, 0.85, WALNUT, 0.35); r.frame(0, 1.75, 1.5, 0.95)
    r.plant(1.55, 3.5, 1.6); r.cyl(-0.8, 3.8, 0.85, 1.2, 0.09, (0.1, 0.25, 0.4)); r.lamp(0.85, 3.8, floor=False, base=0.85, p=18); r.hall(-1, 2.2); r.tv(0.5); return r


def r5():
    r = Room(5, 3.4, 2.7, 3.8, (0.72, 0.7, 0.66), PINE); r.skirting()
    r.desk(-0.2, 3.2, 1.7); r.shelf(-1.7, 1.7, 1.55, 2.4, 2, 0.28); r.shelf(0, 0, 0, 2.2, 6, side=1, a0=1.2, a1=3.0); r.lamp(-1.4, 3.4, p=45); r.panel(-0.2, 0.2, 1.6, 2.0, 2.7, 6); r.plant(-1.4, 1.6, 1.1); r.hall(-1, 2.5); return r


def r6():
    r = Room(6, 3.8, 2.7, 4.4, (0.42, 0.42, 0.44), WALNUT); r.skirting()
    r.box(-0.75, 0.75, 4.34, 4.38, 1.0, 1.85, (0.02, 0.02, 0.02), 0.2); r.sheet([(-0.72, 4.33, 1.03), (0.72, 4.33, 1.03), (0.72, 4.33, 1.82), (-0.72, 4.33, 1.82)], 2.2, "tv", True); r.box(-1.1, 1.1, 3.95, 4.4, 0.1, 0.55, OAK)
    r.sofa(0, 1.2, 2.2, (0.3, 0.28, 0.26), face=1); r.pendant(0, 2.2, 2.35, 0.17, 45); r.lamp(1.6, 3.9, p=22); r.plant(-1.6, 3.9, 1.3); r.table(0, 2.9, 1.1, 0.6, 0.4, OAK); r.hall(1, 2.4); return r


def r7():
    r = Room(7, 3.0, 2.9, 4.6, (0.66, 0.6, 0.46), OAK); r.skirting(); r.door(0.75); r.door(0, side=-1, a=2.6)
    for k in range(9): r.box(-1.5, -0.45, 3.0 + k * 0.17, 4.6, 0, 0.18 * (k + 1), (0.45, 0.3, 0.17))
    for k in range(9): r.cyl(-0.47, 3.05 + k * 0.17, 0.18 * (k + 1), 0.18 * (k + 1) + 0.85, 0.018, (0.8, 0.79, 0.76))
    r.pendant(0.3, 2.2, 2.3, 0.18, 70); r.box(1.1, 1.5, 1.6, 2.5, 0, 0.85, WALNUT); r.frame(2.05, 1.6, 0.6, 0.8, side=1); r.lamp(1.3, 1.9, floor=False, base=0.85, p=16); r.hall(1, 3.6); r.tv(0.3, 1.2); return r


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


def wares(r, x0, x1, z0, z1, rows, depth=0.45, side=None, a0=0, a1=0, c=(0.62, 0.62, 0.6)):
    """Shelves of a shop that sells hardware, paint, lamps, toys: every compartment holds a stock of one thing, tins, bottles, cartons, jars or bins."""
    q = r.r
    def at(u, d):
        if side is None: return u, r.D - d
        return side * (r.W / 2 - d), u
    def b(u0, u1, d0, d1, zz0, zz1, col, **k):
        (xa, ya), (xb, yb) = at(u0, d0), at(u1, d1); r.box(min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb), zz0, zz1, col, **k)
    def cy(u, d, zz0, zz1, rad, col, r1=None, **k): r.cyl(*at(u, d), zz0, zz1, rad, col, r1, n=16, **k)
    if side is not None: x0, x1 = a0, a1
    n = max(1, round((x1 - x0) / 0.9)); w = (x1 - x0) / n; rh = (z1 - z0) / rows
    for k in range(rows + 1): b(x0, x1, 0, depth, z0 + rh * k - 0.014, z0 + rh * k + 0.014, c)
    for k in range(n + 1): b(x0 + w * k - 0.012, x0 + w * k + 0.012, 0, depth, z0, z1, c)
    b(x0, x1, 0, 0.012, z0, z1, (0.5, 0.5, 0.48))
    paint = [(0.62, 0.06, 0.05), (0.05, 0.16, 0.42), (0.75, 0.52, 0.05), (0.78, 0.77, 0.73), (0.06, 0.3, 0.16), (0.1, 0.1, 0.11), (0.72, 0.25, 0.06), (0.35, 0.5, 0.58)]
    for i in range(n):
        for k in range(rows):
            u, e, z, kind = x0 + w * i + 0.05, x0 + w * (i + 1) - 0.05, z0 + rh * k + 0.014, q.choice(("tins", "tins", "cartons", "cartons", "bottles", "jars", "bins", "bulky"))
            col, col2 = mute(list(q.choice(paint)), 0.8), mute(list(q.choice(paint)), 0.8)
            # a price rail, and labels on it
            b(u - 0.03, e + 0.03, depth, depth + 0.006, z - 0.03, z + 0.012, (0.7, 0.69, 0.62))
            if kind == "tins":
                rad = q.choice((0.055, 0.085)); h = min(rad * 2.1, rh - 0.05); m = 2 if h * 2 < rh - 0.06 else 1
                while u + rad * 2 < e:
                    for t in range(m if q.random() < 0.85 else 1):
                        cy(u + rad, depth - rad - 0.03, z + h * t, z + h * (t + 1) - 0.004, rad, (0.6, 0.6, 0.6), metal=0.6, rough=0.35)
                        cy(u + rad, depth - rad - 0.03, z + h * t + 0.015, z + h * (t + 1) - 0.02, rad + 0.002, col if q.random() < 0.8 else col2)
                    u += rad * 2 + 0.012
            elif kind == "cartons":
                bw = q.uniform(0.13, 0.26); h = q.uniform(0.09, 0.2); m = max(1, int((rh - 0.05) / h))
                while u + bw < e:
                    for t in range(q.randint(1, m)):
                        b(u, u + bw - 0.006, 0.05, depth - q.uniform(0.02, 0.06), z + h * t, z + h * (t + 1) - 0.004, col); b(u + bw * 0.2, u + bw * 0.75, depth - 0.02, depth - 0.018, z + h * (t + 0.25), z + h * (t + 0.7), col2)
                    u += bw
            elif kind == "bottles":
                h = min(rh - 0.06, q.uniform(0.2, 0.3))
                while u + 0.08 < e: cy(u + 0.036, depth - 0.07, z, z + h * 0.72, 0.034, col, rough=0.3); cy(u + 0.036, depth - 0.07, z + h * 0.72, z + h, 0.03, col2, 0.012); u += 0.078
            elif kind == "jars":
                while u + 0.12 < e:
                    h = min(rh - 0.05, 0.17); cy(u + 0.055, depth - 0.08, z, z + h, 0.05, mute([q.uniform(0.05, 0.6) for _ in range(3)], 0.8), rough=0.15); cy(u + 0.055, depth - 0.08, z + h, z + h + 0.02, 0.052, (0.55, 0.5, 0.4), metal=0.7); u += 0.125
            elif kind == "bins":
                while u + 0.24 < e: b(u, u + 0.225, 0.08, depth - 0.02, z, z + 0.13, col); b(u + 0.02, u + 0.205, 0.1, depth - 0.05, z + 0.125, z + 0.16, (0.4, 0.38, 0.34)); u += 0.24
            else:
                while u + 0.3 < e: h = q.uniform(0.55, 0.9) * (rh - 0.03); bw = q.uniform(0.25, 0.4); b(u, min(e, u + bw), 0.05, depth - 0.05, z, z + h, mute(list(q.choice(paint)), 0.6)); u += bw + q.uniform(0.02, 0.15)


def side(r, s, d0, d1, y0, y1, z0, z1, c, *a, **k):
    """A box on the side wall s (-1 or 1), from d0 to d1 out of it."""
    X = s * r.W / 2; p, q = X - s * d0, X - s * d1
    r.box(min(p, q), max(p, q), y0, y1, z0, z1, c, *a, **k)


def boards(r, c, h=1.05, rail=None, back=True, pitch=0.13):
    """Tongue and groove boards along the lower walls, with a rail and a skirting."""
    rail = rail or [v * 1.15 for v in c]; dark = [v * 0.35 for v in c]
    for s in (-1, 1):
        side(r, s, 0, 0.02, 0, r.D, 0, h, c, 0.45); side(r, s, 0, 0.045, 0, r.D, h, h + 0.05, rail, 0.4); side(r, s, 0, 0.035, 0, r.D, 0, 0.16, rail, 0.45)
        y = pitch
        while y < r.D: side(r, s, 0, 0.0212, y - 0.004, y + 0.004, 0.16, h, dark); y += pitch
    if back:
        r.box(-r.W / 2, r.W / 2, r.D - 0.02, r.D, 0, h, c, 0.45); r.box(-r.W / 2, r.W / 2, r.D - 0.045, r.D, h, h + 0.05, rail, 0.4); r.box(-r.W / 2, r.W / 2, r.D - 0.035, r.D, 0, 0.16, rail)


def tiles(r, a, b=None, t=0.3, joint=(0.12, 0.12, 0.11), y1=None):
    """Floor tiles with their joints; in two colours like a chessboard, or one that varies a little."""
    q, y = r.r, 0
    n = int(math.ceil(r.W / t))
    r.box(-r.W / 2, r.W / 2, 0, y1 or r.D, 0, 0.002, joint, 0.8)
    shades = [[v * k for v in a] for k in (0.88, 0.95, 1.0, 1.06)]
    for j in range(int(math.ceil((y1 or r.D) / t))):
        for i in range(n):
            x0 = -r.W / 2 + i * t; c = (a if (i + j) & 1 else b) if b else q.choice(shades)
            r.box(x0 + 0.004, min(r.W / 2, x0 + t - 0.004), j * t + 0.004, min(y1 or r.D, (j + 1) * t - 0.004), 0, 0.006, c, 0.3)


def notices(r, s, y0, y1, z0=1.1, z1=1.95, n=9):
    """A cork board with papers."""
    q = r.r; side(r, s, 0, 0.02, y0 - 0.04, y1 + 0.04, z0 - 0.04, z1 + 0.04, (0.2, 0.13, 0.07)); side(r, s, 0, 0.024, y0, y1, z0, z1, (0.42, 0.28, 0.15), 0.95)
    for k in range(n):
        w, h = q.choice(((0.2, 0.28), (0.15, 0.2), (0.28, 0.2), (0.1, 0.14))); y, z = q.uniform(y0, y1 - w), q.uniform(z0, z1 - h); c = q.choice(((0.8, 0.79, 0.75), (0.8, 0.79, 0.75), (0.75, 0.68, 0.3), (0.35, 0.55, 0.65), (0.7, 0.35, 0.3)))
        side(r, s, 0, 0.027 + 0.001 * k, y, y + w, z, z + h, c, 0.9)
        for j in range(4): side(r, s, 0, 0.0275 + 0.001 * k, y + w * 0.12, y + w * q.uniform(0.5, 0.88), z + h * (0.75 - 0.17 * j), z + h * (0.79 - 0.17 * j), (0.1, 0.1, 0.12))


def odds(r, s, y=0.45):
    """What hangs beside the door of any shop: extinguisher, switches, thermostat, a pipe up the wall, a heater."""
    X = s * (r.W / 2 - 0.12)
    r.cyl(X, y, 0.75, 1.17, 0.07, (0.55, 0.04, 0.03), rough=0.3); r.cyl(X, y, 1.17, 1.26, 0.022, (0.05, 0.05, 0.05)); side(r, s, 0, 0.004, y - 0.12, y + 0.12, 1.42, 1.68, (0.6, 0.05, 0.04))
    side(r, -s, 0, 0.012, y - 0.05, y + 0.12, 1.14, 1.27, (0.75, 0.74, 0.7), 0.3); side(r, -s, 0, 0.03, y + 0.22, y + 0.31, 1.45, 1.57, (0.7, 0.69, 0.66), 0.3)
    r.cyl(-s * (r.W / 2 - 0.025), y - 0.18, 0, r.H, 0.014, (0.45, 0.45, 0.45), metal=0.8); side(r, -s, 0, 0.05, y - 0.24, y - 0.12, 0.3, 0.42, (0.5, 0.5, 0.5), metal=0.6)


def wall_lamp(r, s, y, z=1.95, p=14, c=(0.95, 0.75, 0.45)):
    X = s * (r.W / 2 - 0.14); side(r, s, 0, 0.12, y - 0.012, y + 0.012, z - 0.012, z + 0.012, (0.1, 0.09, 0.07)); r.cyl(X, y, z - 0.08, z + 0.09, 0.08, c, 0.05, emit=3); r.light(X - s * 0.1, y, z + 0.12, p, 0.06)


def r12():  # hardware, paint, lamps, toys: a bit of everything
    r = Room(12, 5.6, 3.4, 6.5, (0.72, 0.72, 0.68), (0.5, 0.49, 0.46)); q = r.r
    wares(r, -2.78, 2.78, 0.08, 2.45, 5); wares(r, 0, 0, 0.08, 2.3, 5, side=1, a0=2.6, a1=6)
    # tools on a perforated board
    r.box(-2.8, -2.77, 1.4, 5.9, 0.75, 2.6, (0.6, 0.5, 0.36)); wares(r, 0, 0, 0.08, 0.72, 1, side=-1, a0=1.4, a1=5.9)
    y = 1.55
    while y < 5.8:
        z, w, c = 2.45, q.uniform(0.05, 0.16), mute(list(q.choice(((0.6, 0.05, 0.04), (0.08, 0.08, 0.09), (0.75, 0.45, 0.04), (0.5, 0.33, 0.18), (0.55, 0.56, 0.58)))), 0.9)
        while z > 1.0:
            h = q.uniform(0.18, 0.42)
            if z - h < 0.85: break
            r.box(-2.76, -2.73, y, y + 0.028, z - h, z, c, 0.4); r.box(-2.76, -2.72, y - w * 0.3, y + w * 0.7, z - q.uniform(0.05, 0.1), z, (0.5, 0.51, 0.53), 0.3, metal=0.7); z -= h + 0.06
        y += w + 0.06
    # two low islands with things in stacks, and buckets on top
    for x0 in (-1.35, 0.45):
        r.box(x0, x0 + 0.7, 2.9, 5.0, 0.08, 0.12, (0.62, 0.62, 0.6)); r.box(x0, x0 + 0.7, 2.9, 5.0, 0.6, 0.64, (0.62, 0.62, 0.6)); r.box(x0 + 0.33, x0 + 0.37, 2.9, 5.0, 0.12, 0.64, (0.62, 0.62, 0.6))
        y = 2.95
        while y < 4.8:
            c = mute([q.uniform(0.04, 0.7) for _ in range(3)], 0.7); w = q.uniform(0.18, 0.34)
            for t in range(q.randint(1, 3)): r.box(x0 + 0.03, x0 + 0.3, y, y + w - 0.02, 0.12 + 0.13 * t, 0.12 + 0.13 * t + 0.125, c); r.box(x0 + 0.4, x0 + 0.67, y, y + w - 0.02, 0.12 + 0.13 * t, 0.12 + 0.13 * t + 0.125, c)
            if q.random() < 0.6: r.cyl(x0 + 0.35, y + w / 2, 0.64, 0.64 + q.uniform(0.2, 0.34), 0.11, mute([q.uniform(0.05, 0.7) for _ in range(3)], 0.8), 0.14)
            else: r.box(x0 + 0.12, x0 + 0.58, y, y + w - 0.03, 0.64, 0.64 + q.uniform(0.1, 0.35), mute([q.uniform(0.05, 0.7) for _ in range(3)], 0.7))
            y += w
    # the counter with its till, brooms in a barrel
    r.box(1.35, 2.7, 1.3, 1.8, 0, 0.94, (0.4, 0.27, 0.17), wood=True); r.box(1.3, 2.75, 1.25, 1.85, 0.94, 0.98, (0.2, 0.13, 0.08), 0.35)
    r.box(1.9, 2.25, 1.45, 1.7, 0.98, 1.1, (0.08, 0.08, 0.09)); r.box(1.93, 2.22, 1.5, 1.53, 1.12, 1.33, (0.05, 0.05, 0.06)); r.box(1.42, 1.62, 1.4, 1.6, 0.98, 1.2, (0.55, 0.1, 0.07))
    r.cyl(-2.35, 1.0, 0, 0.55, 0.2, (0.35, 0.24, 0.15), 0.24)
    for k in range(6):
        a = k * 1.05; r.bar3((-2.35 + 0.08 * math.cos(a), 1.0 + 0.08 * math.sin(a), 0.1), (-2.35 + 0.2 * math.cos(a), 1.0 + 0.2 * math.sin(a), 1.45), 0.026, (0.55, 0.42, 0.26))
    for y in (1.2, 3.2, 5.2):
        for x in (-1.6, 0, 1.6): r.panel(x - 0.09, x + 0.09, y - 0.6, y + 0.6, 3.4, 16)
    tiles(r, (0.46, 0.45, 0.41), t=0.305); odds(r, 1, 0.5); wares(r, 0, 0, 0.08, 1.35, 3, 0.4, side=1, a0=1.95, a1=2.6)
    # seeds and cards on a turning stand, a stack of baskets, sheets of paper about offers
    for k in range(5): r.cyl(2.2, 0.95, 0.35 + 0.28 * k, 0.55 + 0.28 * k, 0.17, mute([q.uniform(0.1, 0.8) for _ in range(3)], 0.7), 0.2, n=8)
    r.cyl(2.2, 0.95, 0, 1.75, 0.02, (0.5, 0.5, 0.5), metal=0.9)
    for k in range(6): r.box(-2.75, -2.38, 0.28, 0.72, 0.06 * k, 0.06 * k + 0.05, (0.45, 0.04, 0.03), 0.4)
    for k in range(3): side(r, 1, 0, 0.004, 1.0 + 0.45 * k, 1.36 + 0.45 * k, 1.9, 2.4, [(0.7, 0.62, 0.1), (0.75, 0.74, 0.7), (0.6, 0.08, 0.06)][k])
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
    # nothing near the window: the items put their own dress forms there (pipeline/items_fixtures.py)
    r.box(-1.0, 1.0, 5.0, 5.5, 0, 1.0, (0.25, 0.24, 0.22)); r.frame(0, 2.2, 1.6, 1.0)
    for x in (-1.8, 0, 1.8):
        for y in (1.2, 2.8, 4.4): r.cyl(x, y, 3.3, 3.45, 0.06, (1, 1, 1), emit=8); r.light(x, y, 3.2, 55, 0.08)
    r.skirting(); odds(r, 1, 0.4)
    for s in (-1, 1):
        # a shelf over the rail with folded things and boxes, a mirror by the window
        side(r, s, 0, 0.34, 1.35, 5.3, 1.86, 1.89, (0.5, 0.36, 0.2)); y = 1.4
        while y < 5.1:
            w = r.r.uniform(0.24, 0.36)
            if r.r.random() < 0.75: side(r, s, 0.03, 0.31, y, y + w, 1.89, 1.89 + r.r.uniform(0.08, 0.3), mute([r.r.uniform(0.08, 0.75) for _ in range(3)], 0.45), 0.95)
            y += w + 0.05
    side(r, -1, 0, 0.03, 0.55, 1.15, 0.25, 2.05, (0.35, 0.2, 0.1)); side(r, -1, 0, 0.034, 0.6, 1.1, 0.3, 2.0, (0.75, 0.77, 0.78), 0.02, metal=1)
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
    r.plant(2.4, 5.6, 1.8)
    boards(r, (0.17, 0.1, 0.055)); odds(r, 1, 0.35)
    # a ledge along the wall with high stools, pictures and lamps over it, bags of coffee on a shelf, a board with papers
    side(r, -1, 0, 0.36, 0.5, 3.6, 1.06, 1.1, OAK, 0.35)
    for y in (0.8, 1.45, 2.1, 2.75, 3.4): r.cyl(-2.25, y, 0.68, 0.73, 0.17, (0.08, 0.07, 0.06)); r.cyl(-2.25, y, 0, 0.68, 0.02, (0.35, 0.35, 0.36), metal=0.9); r.cyl(-2.25, y, 0, 0.015, 0.2, (0.35, 0.35, 0.36), metal=0.9)
    for y in (0.75, 1.55, 2.35, 3.2): r.frame(y, 1.75, 0.45, 0.6, side=-1)
    for y in (1.15, 2.75): wall_lamp(r, -1, y, 2.25)
    notices(r, 1, 0.75, 1.75, 1.2, 2.0, 11)
    r.shelf(0, 0, 1.25, 2.35, 3, 0.26, side=1, a0=2.2, a1=4.0, goods=True); r.plant(2.45, 0.55, 1.1)
    return r


def r15():
    r = Room(15, 5.6, 3.8, 7.0, (0.62, 0.57, 0.48), (0.42, 0.4, 0.37), (0.8, 0.79, 0.76))
    r.box(-2.8, 2.8, 6.9, 7, 0, 3.8, (0.4, 0.34, 0.27), 0.15)
    for x in (-1.5, 0.2): r.box(x - 0.55, x + 0.55, 6.86, 6.9, 0, 2.3, (0.55, 0.5, 0.42), 0.25, metal=1); r.box(x - 0.005, x + 0.005, 6.85, 6.86, 0, 2.3, (0.05, 0.05, 0.05))
    r.box(1.2, 2.6, 3.6, 4.4, 0, 1.1, WALNUT, 0.3); r.box(1.1, 2.7, 3.5, 4.5, 1.1, 1.15, (0.6, 0.58, 0.55), 0.1); r.plant(-2.4, 5.9, 2.0); r.plant(-2.4, 1.4, 1.8); r.sofa(-1.7, 3.2, 1.6, (0.25, 0.2, 0.16)); r.frame(3.6, 2.0, 1.8, 1.2, side=-1)
    r.lamp(1.4, 3.8, floor=False, base=1.15, p=18); r.emit = [(a, b, "ceil") for a, b, _ in r.emit]; r.lit = [(a, b, "ceil") for a, b, _ in r.lit]
    for y in (1.4, 3.5, 5.6): r.panel(-0.9, 0.9, y - 0.5, y + 0.5, 3.8, 6)
    return r


def r16():  # a child's room
    r = Room(16, 3.4, 2.7, 3.8, (0.58, 0.66, 0.7), PINE); r.skirting()
    r.box(-1.65, -0.7, 1.7, 3.75, 0.0, 0.32, (0.8, 0.79, 0.76)); r.box(-1.62, -0.72, 1.72, 3.72, 0.3, 0.52, (0.75, 0.55, 0.3), 0.95, bevel=0.06); r.box(-1.65, -0.7, 1.7, 3.75, 1.45, 1.6, (0.8, 0.79, 0.76)); r.box(-1.62, -0.72, 1.72, 3.72, 1.58, 1.75, (0.3, 0.45, 0.55), 0.95, bevel=0.05)
    for x, y in ((-1.65, 1.7), (-0.74, 1.7), (-0.74, 3.7)): r.box(x, x + 0.05, y, y + 0.05, 0, 2.0, (0.8, 0.79, 0.76))
    r.shelf(0, 1.6, 0, 1.2, 3, 0.35, goods=True, c=(0.8, 0.79, 0.76)); r.pendant(0.3, 2.0, 2.2, 0.21, 55, (0.95, 0.8, 0.55)); r.lamp(1.2, 3.62, floor=False, base=1.2, p=20); r.frame(0.7, 1.95, 0.5, 0.6)
    for k in range(9): x = -1.5 + k * 0.38; r.add([(x, 3.74, 2.3 - 0.06 * math.sin(k * 0.37)), (x + 0.2, 3.74, 2.3 - 0.06 * math.sin(k * 0.37 + 0.2)), (x + 0.1, 3.74, 2.08)], [(0, 1, 2)], r.mat(mute([r.r.uniform(0.1, 0.8) for _ in range(3)], 0.7)))
    r.box(-0.4, 1.1, 1.2, 2.8, 0, 0.012, (0.5, 0.42, 0.3), 0.95); r.hall(1, 2.0); r.tv(0.7, 0.8); return r


def r17():  # a bathroom
    r = Room(17, 2.6, 2.7, 3.2, (0.72, 0.74, 0.73), (0.5, 0.5, 0.48))
    for k in range(9): r.box(-1.3, 1.3, 3.185, 3.2, 0.15 * k + 0.005, 0.15 * k + 0.145, (0.78, 0.8, 0.79), 0.12)
    r.box(-1.25, -0.5, 1.4, 3.1, 0.05, 0.58, (0.85, 0.85, 0.84), 0.15, bevel=0.08); r.box(0.15, 1.1, 2.75, 3.18, 0, 0.82, (0.35, 0.42, 0.42)); r.box(0.12, 1.13, 2.72, 3.18, 0.82, 0.86, (0.8, 0.79, 0.77), 0.2)
    r.box(0.3, 0.95, 3.16, 3.19, 1.1, 1.95, (0.6, 0.62, 0.63), 0.03, metal=1); r.box(0.4, 0.85, 3.05, 3.18, 2.0, 2.08, (1, 1, 1), 0.5, 6); r.light(0.62, 2.95, 1.98, 22, 0.15); r.pendant(-0.2, 1.7, 2.5, 0.15, 40)
    r.box(-1.28, -1.2, 1.4, 1.46, 0.6, 2.05, (0.7, 0.7, 0.7), 0.2, metal=1); r.add([(-0.5 + 0.03 * math.sin(k * 1.7), 1.42 + k * 0.05, z) for k in range(14) for z in (0.45, 2.0)], [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(13)], r.mat((0.7, 0.7, 0.66), 0.9), True)
    r.grp = "lamp"; r.light(0.6, 2.6, 1.2, 9, 0.1); r.grp = "ceil"; r.plant(1.05, 1.3, 0.9); r.hall(1, 1.9); r.tv(0, 0.5); return r


def r18():  # being painted: dust sheets, a ladder, a bare bulb
    r = Room(18, 3.6, 2.9, 4.2, (0.7, 0.69, 0.66), OAK); r.skirting()
    r.box(-1.7, 1.2, 0.8, 3.6, 0, 0.012, (0.66, 0.64, 0.58), 0.95); r.box(-0.8, 0.9, 2.7, 3.7, 0.02, 0.75, (0.7, 0.69, 0.65), 0.95, bevel=0.12)
    for s in (-1, 1): r.bar3((s * 0.22 - 1.2, 2.2, 0), (s * 0.15 - 1.2, 2.55, 1.8), 0.03, (0.6, 0.62, 0.64)); r.bar3((s * 0.22 - 1.2, 3.0, 0), (s * 0.15 - 1.2, 2.6, 1.8), 0.025, (0.6, 0.62, 0.64))
    for k in range(6): r.box(-1.2 - 0.2, -1.2 + 0.2, 2.2 + 0.055 * k, 2.28 + 0.055 * k, 0.28 * (k + 1), 0.28 * (k + 1) + 0.02, (0.6, 0.62, 0.64))
    r.box(-1.8, 0.2, 4.185, 4.2, 0.14, 2.8, (0.45, 0.52, 0.5)); r.cyl(0.9, 1.9, 0.01, 0.2, 0.09, (0.75, 0.75, 0.73)); r.cyl(1.2, 2.1, 0.01, 0.2, 0.09, (0.45, 0.52, 0.5))
    r.pendant(0, 2.1, 2.45, 0.05, 80, (1, 1, 1), 40); r.lamp(1.3, 3.4, h=1.2, p=40); r.hall(1, 2.3); r.tv(0, 0.8); return r


def r19():  # one room with a kitchen along the wall, plants, a bicycle's worth of clutter
    r = Room(19, 4.2, 3.0, 5.0, (0.76, 0.75, 0.72), (0.42, 0.33, 0.23)); c = (0.18, 0.24, 0.22)
    r.box(-2.1, -1.5, 2.2, 4.8, 0, 0.88, c); r.box(-2.1, -1.46, 2.2, 4.8, 0.88, 0.92, (0.7, 0.69, 0.66), 0.2); r.box(-2.1, -1.75, 2.2, 3.9, 1.5, 2.2, c); r.box(-2.1, -1.45, 4.3, 4.95, 0, 1.9, (0.6, 0.6, 0.62), 0.25, metal=0.9)
    r.sofa(0.8, 3.6, 2.0, (0.32, 0.3, 0.27)); r.table(0.7, 2.5, 1.0, 0.6, 0.38, OAK); r.box(-0.3, 1.9, 2.0, 4.0, 0, 0.012, (0.55, 0.5, 0.42), 0.95); r.frame(0.8, 1.75, 1.3, 0.9); r.frame(-0.4, 1.8, 0.5, 0.7); r.plant(1.75, 1.4, 1.9); r.plant(-0.9, 4.6, 1.5); r.plant(1.85, 4.6, 1.3)
    r.box(-2.05, 2.05, 2.6, 2.75, 2.8, 3.0, (0.3, 0.2, 0.12))
    for x in (-1.2, 0, 1.2): r.pendant(x, 2.68, 2.35, 0.11, 30)
    r.lamp(1.85, 3.9, p=55); r.lamp(-1.75, 2.5, floor=False, base=0.92, p=18); r.hall(-1, 1.3); r.tv(0.8); return r


def r20():  # a restaurant with white cloths and a bench along the wall
    r = Room(20, 5.6, 3.6, 7.0, (0.5, 0.2, 0.13), WALNUT); r.box(-2.8, 2.8, 6.95, 7, 0, 1.1, (0.2, 0.11, 0.06)); r.box(-2.75, -2.15, 1.0, 6.5, 0, 0.46, (0.22, 0.06, 0.05), 0.6, bevel=0.03); r.box(-2.78, -2.62, 1.0, 6.5, 0.46, 1.05, (0.22, 0.06, 0.05), 0.6, bevel=0.03)
    for k, y in enumerate((1.3, 2.6, 3.9, 5.2)):
        for x in (-1.75, 1.7) + ((0.0,) if k & 1 else ()):
            r.box(x - 0.4, x + 0.4, y - 0.38, y + 0.38, 0.45, 0.76, (0.8, 0.79, 0.76), 0.9); r.cyl(x, y, 0, 0.5, 0.04, (0.05, 0.05, 0.05)); r.cyl(x + 0.1, y + 0.1, 0.76, 0.86, 0.03, (0.95, 0.7, 0.35), emit=6); r.cyl(x - 0.15, y - 0.1, 0.76, 0.93, 0.03, (0.6, 0.62, 0.62), 0.045, 0.1); r.cyl(x + 0.2, y - 0.15, 0.76, 0.775, 0.12, (0.85, 0.85, 0.83), rough=0.2)
            r.chair(x + 0.62, y, (0.12, 0.07, 0.04), 0.2)
    r.box(0.6, 2.6, 6.3, 6.6, 0, 1.12, (0.18, 0.1, 0.05)); r.shelf(0.6, 2.6, 1.4, 2.6, 3, 0.25, goods=True); r.frame(2.6, 1.9, 0.9, 0.7, side=1); r.frame(4.4, 1.9, 0.9, 0.7, side=1); r.frame(3.6, 1.9, 1.4, 0.8, side=-1); r.door(-0.6)
    for x, y in ((-1.7, 1.9), (-1.7, 4.5), (1.7, 1.9), (1.7, 4.5), (0, 3.2)): r.pendant(x, y, 2.3, 0.17, 30, (0.95, 0.75, 0.45))
    boards(r, (0.14, 0.075, 0.04), 1.1, back=False); odds(r, 1, 0.3)
    for y in (0.9, 2.7, 5.2): wall_lamp(r, 1, y, 2.1)
    r.frame(1.4, 1.95, 0.8, 0.6, side=-1); r.frame(0.75, 1.7, 0.5, 0.75, side=1); r.box(2.1, 2.7, 0.5, 0.95, 0, 1.05, (0.2, 0.11, 0.06), 0.35); r.box(2.2, 2.6, 0.6, 0.85, 1.05, 1.13, (0.75, 0.74, 0.7)); r.plant(-2.45, 0.55, 1.7)
    return r


def r21():  # a laundromat
    r = Room(21, 5.6, 3.2, 7.0, (0.62, 0.7, 0.72), (0.5, 0.5, 0.47))
    for s in (-1, 1):
        for k in range(8):
            y = 0.9 + 0.72 * k; X = s * 2.8; a, b = sorted((X, X - s * 0.7)); r.box(a, b, y, y + 0.68, 0, 1.02 if s < 0 else 1.95, (0.78, 0.79, 0.79), 0.25, bevel=0.015)
            for z in ((0.52,) if s < 0 else (0.5, 1.45)):
                r.box(*sorted((X - s * 0.70, X - s * 0.72)), y + 0.12, y + 0.56, z - 0.22, z + 0.22, (0.3, 0.32, 0.34), 0.2, metal=0.9); r.box(*sorted((X - s * 0.72, X - s * 0.725)), y + 0.18, y + 0.5, z - 0.16, z + 0.16, (0.03, 0.035, 0.045), 0.05)
            r.box(*sorted((X - s * 0.7, X - s * 0.71)), y + 0.08, y + 0.6, 0.86 if s < 0 else 1.78, 0.98 if s < 0 else 1.9, (0.15, 0.25, 0.45))
    r.table(0, 3.6, 0.9, 2.6, 0.9, (0.75, 0.75, 0.73)); r.box(-0.35, 0.3, 2.7, 3.2, 0.9, 1.15, (0.5, 0.2, 0.2), 0.9, bevel=0.08); r.box(-0.3, 0.3, 4.0, 4.5, 0.9, 1.05, (0.3, 0.4, 0.6), 0.9, bevel=0.06)
    r.box(-1.6, 1.6, 6.9, 7, 1.9, 2.7, (0.2, 0.42, 0.55)); r.box(-1.4, 1.4, 6.88, 6.9, 2.1, 2.5, (0.85, 0.84, 0.8)); r.door(1.0)
    for x in (-0.5, 0.0, 0.5, 1.0): r.chair(x - 1.3, 6.4, (0.75, 0.35, 0.1), 1)
    for y in (1.2, 3.2, 5.2):
        for x in (-1.2, 1.2): r.panel(x - 0.09, x + 0.09, y - 0.6, y + 0.6, 3.2, 18)
    tiles(r, (0.56, 0.56, 0.53), (0.3, 0.42, 0.46), 0.305); odds(r, 1, 0.35); notices(r, -1, 1.0, 2.2, 1.35, 2.1, 12)
    side(r, 1, 0, 0.32, 0.55, 0.88, 0.7, 1.75, (0.6, 0.12, 0.08), 0.3); side(r, 1, 0.32, 0.325, 0.6, 0.83, 1.2, 1.65, (0.75, 0.74, 0.7), 0.3)
    for k in range(3): side(r, -1, 0, 0.004, 2.6 + 0.9 * k, 3.2 + 0.9 * k, 1.5, 1.95, [(0.75, 0.74, 0.7), (0.72, 0.6, 0.12), (0.2, 0.35, 0.55)][k])
    return r


def r22():  # a barber
    r = Room(22, 5.2, 3.3, 6.0, (0.7, 0.72, 0.68), (0.12, 0.12, 0.12))
    for i in range(9):
        for j in range(10):
            if (i + j) & 1: r.box(-2.6 + i * 0.58, -2.6 + (i + 1) * 0.58, j * 0.6, (j + 1) * 0.6, 0, 0.003, (0.72, 0.72, 0.7), 0.2)
    for k in range(4):
        y = 1.3 + 1.2 * k; r.box(-2.6, -2.2, y - 0.5, y + 0.5, 0.8, 0.86, (0.3, 0.18, 0.1)); r.box(-2.59, -2.57, y - 0.42, y + 0.42, 1.0, 2.1, (0.7, 0.72, 0.73), 0.03, metal=1); r.box(-2.6, -2.52, y - 0.4, y + 0.4, 2.16, 2.24, (1, 1, 1), 0.4, 6)
        r.cyl(-1.4, y, 0, 0.04, 0.32, (0.6, 0.6, 0.62), metal=0.9); r.cyl(-1.4, y, 0.04, 0.45, 0.06, (0.6, 0.6, 0.62), metal=0.9); r.box(-1.7, -1.1, y - 0.28, y + 0.28, 0.45, 0.6, (0.32, 0.05, 0.04), 0.4, bevel=0.04); r.box(-1.18, -1.05, y - 0.26, y + 0.26, 0.6, 1.2, (0.32, 0.05, 0.04), 0.4, bevel=0.04)
        for d in (-0.32, 0.32): r.box(-1.65, -1.15, y + d - 0.04, y + d + 0.04, 0.72, 0.78, (0.75, 0.75, 0.75), 0.2, metal=0.9)
        for _ in range(6): x = -2.5 + r.r.uniform(0, 0.25); yy = y + r.r.uniform(-0.4, 0.4); r.cyl(x, yy, 0.86, 0.86 + r.r.uniform(0.1, 0.24), 0.025, mute([r.r.uniform(0.1, 0.8) for _ in range(3)], 0.6))
    for k in range(4): r.chair(2.2, 1.4 + 0.7 * k, (0.1, 0.1, 0.1), 1)
    r.frame(2.0, 1.9, 0.7, 1.0, side=1); r.frame(3.4, 1.9, 0.7, 1.0, side=1); r.door(1.4); r.shelf(-1.2, 0.4, 0, 2.0, 5, 0.3, goods=True)
    for y in (1.6, 3.4, 5.0): r.pendant(0.5, y, 2.6, 0.2, 55)
    r.skirting((0.25, 0.25, 0.25)); odds(r, 1, 0.35); boards(r, (0.62, 0.62, 0.58), 0.95, (0.12, 0.12, 0.12), back=False, pitch=0.2)
    for k in range(5): r.cyl(2.42, 0.62 + 0.06 * k, 0.95 + 0.1 * k, 0.99 + 0.1 * k, 0.02, (0.5, 0.5, 0.5))
    r.frame(0.95, 1.75, 0.5, 0.7, side=1); r.frame(0.75, 1.7, 0.55, 0.8, side=-1); r.plant(-2.3, 0.45, 1.3)
    return r


def r23():  # a gallery
    r = Room(23, 5.6, 3.8, 7.0, (0.82, 0.82, 0.81), (0.42, 0.41, 0.39)); r.frame(-1.2, 1.7, 1.5, 1.3); r.frame(1.2, 1.7, 1.5, 1.3)
    for s in (-1, 1):
        for y, w, h in ((1.8, 1.1, 1.4), (3.6, 1.5, 1.0), (5.5, 1.1, 1.5)): r.frame(y, 1.7, w, h, side=s)
    r.box(-0.3, 0.3, 2.6, 3.2, 0, 1.05, (0.82, 0.82, 0.81)); r.ball(0, 2.9, 1.27, 0.22, (0.35, 0.2, 0.1), sz=1.2); r.box(-0.8, 0.8, 4.4, 4.9, 0.3, 0.42, (0.4, 0.26, 0.14)); r.box(1.3, 2.5, 6.0, 6.5, 0, 1.0, (0.8, 0.8, 0.79))
    for x in (-1.7, 0, 1.7):
        r.box(x - 0.015, x + 0.015, 0.8, 6.4, 3.55, 3.58, (0.05, 0.05, 0.05))
        for y in (1.6, 3.2, 4.8, 6.0): r.cyl(x, y, 3.34, 3.55, 0.05, (0.06, 0.06, 0.06)); r.cyl(x, y, 3.335, 3.34, 0.045, (1, 1, 1), emit=30); r.light(x, y, 3.25, 22, 0.06)
    odds(r, 1, 0.3); r.box(-2.8, 2.8, 0, 7.0, 0, 0.001, (0.36, 0.35, 0.33), 0.25)
    for y in (1.75, 3.5, 5.25): r.box(-2.8, 2.8, y - 0.004, y + 0.004, 0, 0.003, (0.12, 0.12, 0.11))
    for s in (-1, 1): r.frame(0.75, 1.65, 0.6, 0.75, side=s); side(r, s, 0, 0.004, 1.15, 1.25, 1.2, 1.28, (0.75, 0.74, 0.72)); side(r, s, 0, 0.02, 0, 7.0, 0, 0.12, (0.72, 0.72, 0.71))
    return r


def r24():  # a corner store: fruit by the window, coolers at the back
    r = Room(24, 5.6, 3.2, 6.5, (0.66, 0.66, 0.6), (0.46, 0.45, 0.42))
    for k in range(5):
        x = -2.4 + 1.0 * k; r.box(x - 0.46, x + 0.46, 0.35, 1.05, 0, 0.62, (0.4, 0.26, 0.13)); c = [(0.7, 0.12, 0.05), (0.8, 0.45, 0.04), (0.3, 0.5, 0.08), (0.75, 0.65, 0.1), (0.45, 0.08, 0.1)][k]
        for i in range(8):
            for j in range(6): r.ball(x - 0.38 + i * 0.108, 0.42 + j * 0.108, 0.66 + 0.03 * j, 0.052, [v * [0.75, 0.9, 1.0, 1.15][(i * 5 + j * 3) % 4] for v in c])
    for k in range(4):
        x = -2.7 + 1.35 * k; r.box(x, x + 1.33, 6.0, 6.45, 0, 0.1, (0.12, 0.12, 0.13)); r.box(x, x + 1.33, 6.0, 6.45, 2.1, 2.3, (0.12, 0.12, 0.13)); r.box(x, x + 1.33, 6.42, 6.46, 0.1, 2.1, (0.85, 0.93, 1.0), 0.5, 1.1)
        for j in range(5):
            z = 0.2 + 0.37 * j; u = x + 0.08; r.box(x, x + 1.33, 6.05, 6.4, z - 0.015, z, (0.6, 0.6, 0.6))
            while u < x + 1.18:
                w = 0.075; col = mute([r.r.uniform(0.05, 0.9) for _ in range(3)], 0.8); n = r.r.randint(1, 4)
                for i in range(n):
                    if u + w * i < x + 1.2: r.cyl(u + 0.035 + w * i, 6.12, z, z + 0.24, 0.032, col, 0.026, n=10)
                u += w * n
        r.box(x + 1.30, x + 1.36, 5.97, 6.03, 0.1, 2.1, (0.5, 0.5, 0.5), 0.3, metal=0.8)
    r.shelf(0, 0, 0, 2.1, 6, 0.4, side=-1, a0=1.6, a1=5.8, goods=True, c=(0.75, 0.75, 0.73))
    for k in range(4):
        z = 0.1 + 0.34 * k; r.box(-0.9, -0.3, 2.2, 5.0, z - 0.02, z, (0.7, 0.7, 0.7)); y = 2.2
        while y < 4.9: w = r.r.uniform(0.08, 0.2); r.box(-0.88, -0.32, y, y + w * 0.92, z, z + r.r.uniform(0.15, 0.29), mute([r.r.uniform(0.04, 0.85) for _ in range(3)], 0.7)); y += w
    r.box(1.4, 2.1, 1.7, 3.8, 0, 1.0, (0.3, 0.22, 0.15)); r.box(1.35, 2.15, 1.65, 3.85, 1.0, 1.04, (0.6, 0.6, 0.58)); r.shelf(0, 0, 0.9, 2.4, 5, 0.25, side=1, a0=1.6, a1=4.4, goods=True); r.box(1.5, 1.8, 2.2, 2.6, 1.04, 1.4, (0.1, 0.1, 0.11))
    for y in (1.0, 3.0, 5.0):
        for x in (-1.6, 0.2, 1.8): r.panel(x - 0.08, x + 0.08, y - 0.6, y + 0.6, 3.2, 15)
    tiles(r, (0.5, 0.49, 0.45), t=0.305); odds(r, 1, 1.3)
    side(r, -1, 0, 0.5, 0.1, 1.5, 0, 0.95, (0.12, 0.2, 0.42), 0.4); side(r, -1, 0.02, 0.48, 0.12, 1.48, 0.95, 0.99, (0.65, 0.75, 0.8), 0.1)
    for k in range(4): side(r, -1, 0, 0.004, 0.15 + 0.36 * k, 0.45 + 0.36 * k, 1.35 + 0.1 * (k & 1), 1.85 + 0.1 * (k & 1), mute([r.r.uniform(0.1, 0.8) for _ in range(3)], 0.8))
    for k in range(7): side(r, 1, 0, 0.004, 0.12 + 0.2 * k, 0.28 + 0.2 * k, 1.25 + 0.3 * (k % 3), 1.48 + 0.3 * (k % 3), mute([r.r.uniform(0.1, 0.8) for _ in range(3)], 0.8))
    return r


def r25():  # a bar: dark wood, a wall of bottles with light behind them
    r = Room(25, 5.6, 3.5, 7.0, (0.13, 0.09, 0.08), (0.2, 0.12, 0.07), (0.1, 0.1, 0.1)); r.box(0.9, 1.5, 1.4, 6.0, 0, 1.08, (0.16, 0.08, 0.04), 0.4); r.box(0.75, 1.6, 1.3, 6.1, 1.08, 1.14, (0.25, 0.13, 0.06), 0.15)
    r.box(2.72, 2.78, 1.6, 6.0, 1.2, 2.6, (1.0, 0.72, 0.4), 0.5, 0.9)
    for j in range(3):
        z = 1.2 + 0.45 * j; r.box(2.45, 2.75, 1.6, 6.0, z - 0.02, z, (0.12, 0.07, 0.04)); y = 1.7
        while y < 5.95:
            h = r.r.uniform(0.22, 0.34); c = r.r.choice([(0.3, 0.13, 0.03), (0.05, 0.14, 0.05), (0.5, 0.5, 0.5), (0.35, 0.05, 0.03), (0.1, 0.2, 0.3)]); r.cyl(2.58, y, z, z + h * 0.65, 0.036, c, rough=0.1, n=10); r.cyl(2.58, y, z + h * 0.65, z + h, 0.012, c, rough=0.1, n=8); y += r.r.uniform(0.085, 0.13)
    for k in range(6): y = 1.8 + 0.75 * k; r.cyl(0.4, y, 0.72, 0.78, 0.17, (0.3, 0.05, 0.04), 0.18); r.cyl(0.4, y, 0, 0.72, 0.03, (0.4, 0.4, 0.42), metal=0.9); r.cyl(0.4, y, 0, 0.02, 0.2, (0.4, 0.4, 0.42), metal=0.9)
    for y in (1.5, 3.2, 4.9): r.box(-2.75, -2.3, y - 0.6, y + 0.6, 0, 0.48, (0.25, 0.05, 0.04), 0.5, bevel=0.03); r.cyl(-1.7, y, 0.7, 0.74, 0.32, (0.25, 0.13, 0.06)); r.cyl(-1.7, y, 0, 0.7, 0.03, (0.05, 0.05, 0.05)); r.pendant(-1.7, y, 1.95, 0.12, 14, (0.95, 0.6, 0.25)); r.frame(y, 1.75, 0.6, 0.8, side=-1)
    for y in (2.2, 3.6, 5.0): r.pendant(1.2, y, 2.2, 0.13, 20, (0.95, 0.65, 0.3))
    r.door(-0.8, c=(0.2, 0.1, 0.05))
    boards(r, (0.10, 0.05, 0.028), 1.25, (0.17, 0.09, 0.05)); odds(r, 1, 0.3)
    for y in (0.75, 2.35, 4.05): wall_lamp(r, -1, y, 1.85, 8, (0.95, 0.6, 0.25))
    for k, y in enumerate((0.55, 1.1, 2.0, 2.75, 3.7)): r.frame(y, 2.35 if k & 1 else 1.95, 0.4, 0.5, side=-1)
    for k in range(3): r.frame(0.55 + 0.42 * k, 1.75 + 0.25 * (k & 1), 0.34, 0.42, side=1)
    # a game in the corner, glasses on a rack over the bar, beer signs that shine
    r.box(2.05, 2.75, 0.35, 0.95, 0, 0.75, (0.05, 0.05, 0.06), 0.3); r.box(2.35, 2.75, 0.35, 0.95, 0.75, 1.75, (0.25, 0.03, 0.03), 0.3); r.box(2.33, 2.35, 0.42, 0.88, 0.95, 1.6, (0.5, 0.25, 0.1), 0.4, 1.2)
    side(r, -1, 0.0, 0.05, 1.35, 1.8, 1.55, 1.8, (0.9, 0.2, 0.08), 0.4, 1.6)
    r.box(0.9, 1.5, 1.5, 5.9, 2.35, 2.39, (0.14, 0.07, 0.04))
    for k in range(26): r.cyl(1.05 + 0.3 * (k & 1), 1.65 + 0.16 * k, 2.2, 2.35, 0.035, (0.6, 0.62, 0.62), 0.03, rough=0.05, n=12)
    return r


def r26():  # records and books in bins
    r = Room(26, 5.4, 3.5, 6.5, (0.55, 0.52, 0.42), OAK); r.shelf(-2.6, 2.6, 0, 2.6, 7); r.shelf(0, 0, 0, 2.3, 6, 0.3, side=1, a0=2.0, a1=6.0)
    for x0 in (-2.6, -0.7):
        for y0 in (1.2, 2.7, 4.2):
            r.box(x0, x0 + 1.2, y0, y0 + 1.0, 0, 0.72, (0.35, 0.22, 0.12)); r.box(x0 + 0.03, x0 + 1.17, y0 + 0.02, y0 + 0.98, 0.72, 0.74, (0.05, 0.05, 0.05))
            for i in range(3):
                y = y0 + 0.06
                while y < y0 + 0.92: r.box(x0 + 0.06 + i * 0.38, x0 + 0.37 + i * 0.38, y, y + 0.012, 0.6, 0.98 + r.r.uniform(-0.02, 0.02), mute([r.r.uniform(0.03, 0.85) for _ in range(3)], 0.7)); y += 0.03
    for k in range(8): r.frame(1.3 + 0.62 * k, 2.0 + 0.4 * (k % 2), 0.38, 0.38, side=-1)
    r.box(1.0, 2.2, 1.0, 1.6, 0, 1.0, (0.3, 0.18, 0.1)); r.box(1.2, 1.7, 1.1, 1.5, 1.0, 1.12, (0.05, 0.05, 0.05)); r.plant(2.3, 0.7, 1.4)
    for x, y in ((-1.5, 1.8), (0.4, 1.8), (-1.5, 4.2), (0.4, 4.2), (1.9, 3.0)): r.pendant(x, y, 2.6, 0.18, 48)
    r.skirting((0.3, 0.2, 0.12)); odds(r, 1, 1.9); r.shelf(0, 0, 0, 1.1, 3, 0.3, side=-1, a0=0.3, a1=1.15); notices(r, 1, 0.35, 1.55, 1.35, 2.2, 14)
    for k in range(5): r.frame(0.45 + 0.42 * k, 2.35, 0.36, 0.36, side=-1)
    return r


def r27():  # empty, to let
    r = Room(27, 5.6, 3.5, 7.0, (0.7, 0.69, 0.66), (0.4, 0.39, 0.37))
    for x in (-1.4, 1.4): r.box(x - 0.15, x + 0.15, 3.4, 3.7, 0, 3.5, (0.66, 0.65, 0.62))
    for s in (-1, 1): r.bar3((s * 0.22 + 0.7, 2.2, 0), (s * 0.15 + 0.7, 2.6, 2.0), 0.03, (0.6, 0.45, 0.1)); r.bar3((s * 0.22 + 0.7, 3.1, 0), (s * 0.15 + 0.7, 2.65, 2.0), 0.025, (0.6, 0.45, 0.1))
    for k in range(7): r.box(0.5, 0.9, 2.2 + 0.055 * k, 2.28 + 0.055 * k, 0.28 * (k + 1), 0.28 * (k + 1) + 0.02, (0.6, 0.45, 0.1))
    r.box(-2.4, -1.2, 5.6, 6.4, 0, 0.5, (0.45, 0.33, 0.2), 0.9); r.box(-2.3, -1.6, 5.7, 6.2, 0.5, 0.9, (0.5, 0.37, 0.23), 0.9); r.box(-1.9, -0.4, 6.98, 7, 0.3, 2.2, (0.55, 0.52, 0.46)); r.door(1.4)
    for k in range(5): r.cyl(-0.9 + 0.33 * k, 4.6 + 0.1 * (k % 2), 0, 0.3, 0.13, (0.7, 0.7, 0.68))
    r.pendant(-0.3, 2.6, 2.7, 0.05, 70, (1, 1, 1), 40)
    # what the last tenant left: marks of shelves on the walls, mended holes, wires, a floor half cleared of its tiles, post behind the door
    q = r.r; tiles(r, (0.4, 0.37, 0.32), (0.33, 0.31, 0.28), 0.305, y1=2.4); r.box(-2.8, 2.8, 2.4, 7.0, 0, 0.003, (0.3, 0.28, 0.25), 0.8)
    for k in range(26): x, y = q.uniform(-2.7, 2.7), q.uniform(2.35, 6.6); w = q.uniform(0.1, 0.5); r.box(x, min(2.8, x + w), y, y + q.uniform(0.08, 0.4), 0.003, 0.0045, [v * q.uniform(0.6, 1.3) for v in (0.33, 0.29, 0.23)], 0.9)
    for s in (-1, 1):
        for k in range(4): side(r, s, 0, 0.002, 0.7, 4.6, 0.55 + 0.45 * k, 0.59 + 0.45 * k, (0.5, 0.48, 0.43))
        for y in (0.7, 1.7, 2.7, 3.7, 4.6): side(r, s, 0, 0.0025, y - 0.02, y + 0.02, 0.3, 2.2, (0.48, 0.46, 0.41))
        for k in range(16): y, z, h = q.uniform(0.2, 6.5), q.uniform(0.4, 3.0), q.uniform(0.03, 0.12); side(r, s, 0, 0.003, y, y + h * q.uniform(0.8, 2.0), z, z + h, (0.85, 0.85, 0.83), 0.9)
        side(r, s, 0, 0.015, 0, 5.2 if s < 0 else 2.1, 0, 0.13, (0.5, 0.48, 0.44))
        side(r, s, 0, 0.0015, 0, 7.0, 0, 1.15, (0.55, 0.53, 0.48))
    odds(r, 1, 0.45)
    for k in range(3): r.bar3((-1.0 + 0.8 * k, 3.0, 3.5), (-1.0 + 0.8 * k + q.uniform(-0.15, 0.15), 3.0, 2.7 + 0.1 * k), 0.012, (0.05, 0.05, 0.05))
    for k in range(24): x, y = q.gauss(0.9, 0.28), q.gauss(0.55, 0.22); w = q.uniform(0.1, 0.24); r.box(x, x + w, max(0.05, y), max(0.05, y) + w * q.uniform(0.6, 1.4), 0.007 + 0.002 * k, 0.0085 + 0.002 * k, q.choice([(0.8, 0.79, 0.75), (0.8, 0.79, 0.75), (0.65, 0.5, 0.2), (0.5, 0.12, 0.1), (0.2, 0.35, 0.55)]), 0.9)
    r.bar3((-2.55, 1.1, 0.02), (-2.74, 1.25, 1.5), 0.028, (0.55, 0.42, 0.26)); r.box(-2.7, -2.4, 1.0, 1.15, 0, 0.12, (0.5, 0.35, 0.12), 0.95)
    r.box(-2.75, -2.05, 1.9, 2.5, 0, 0.45, (0.45, 0.33, 0.2), 0.9); r.box(-2.65, -2.2, 1.95, 2.4, 0.45, 0.72, (0.5, 0.37, 0.23), 0.9); r.cyl(2.3, 1.3, 0, 0.36, 0.15, (0.72, 0.72, 0.7), 0.16); r.cyl(2.45, 1.75, 0, 0.36, 0.15, (0.72, 0.72, 0.7), 0.16)
    return r


for i in ONLY or range(28):
    globals()[f"r{i}"]().render()

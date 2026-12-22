"""Rooms behind the windows: 36 interiors rendered for pre-projected interior mapping, one picture per group of lights.

  blender -b -P blender/facades/rooms.py -- <outdir> [index ...]     then   python blender/facades/pack_rooms.py <outdir>
  python blender/facades/furniture.py <outdir>     and   blender -b -P blender/facades/rooms.py -- <outdir> shell [index ...]     for what is behind panes near by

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
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]
SHELL = "shell" in argv      # only what stays of the shops when their furniture is geometry (furniture.py), larger
ONLY = [int(a) for a in argv[1:] if a != "shell"] or ([12, 13, 14, *range(20, 39)] if SHELL else [])
RES = 512
WINDOWS = {12: 40, 13: 34, 14: 14, 20: 9, 21: 16, 22: 16, 23: 20, 24: 40, 25: 5, 26: 26, 28: 46, 29: 18, 30: 24, 31: 14, 32: 4, 33: 24, 34: 30, 35: 26}
LOBBIES = (36, 37, 38)      # no lamps behind the pane, but looked into from as near as the shops
SHOPS = {27, *WINDOWS, *LOBBIES}
HOME = ("day", "ceil", "lamp", "tv", "hall")


def mute(c, k=0.5):
    """Things people own are duller than random numbers."""
    g = sum(c) / 3
    return [g + (v - g) * k for v in c]


# what is printed on boxes and spines, and what clothes are made of: random numbers would give every shop the pastels of an ice cream parlour
PRINT = ((0.75, 0.72, 0.62), (0.75, 0.72, 0.62), (0.8, 0.79, 0.75), (0.6, 0.05, 0.04), (0.42, 0.06, 0.07), (0.05, 0.13, 0.33), (0.1, 0.24, 0.42), (0.76, 0.47, 0.06), (0.07, 0.24, 0.13), (0.04, 0.04, 0.05), (0.46, 0.32, 0.19), (0.66, 0.22, 0.07), (0.3, 0.42, 0.46), (0.55, 0.52, 0.45), (0.24, 0.27, 0.16))
CLOTH = ((0.025, 0.032, 0.06), (0.018, 0.018, 0.02), (0.018, 0.018, 0.02), (0.08, 0.12, 0.21), (0.17, 0.25, 0.38), (0.52, 0.46, 0.37), (0.7, 0.68, 0.63), (0.7, 0.68, 0.63), (0.15, 0.17, 0.09), (0.22, 0.03, 0.04), (0.26, 0.26, 0.27), (0.38, 0.23, 0.12), (0.5, 0.17, 0.1), (0.09, 0.2, 0.22), (0.62, 0.42, 0.4))


def tone(q, of=PRINT):
    k = q.uniform(0.75, 1.2)
    return [min(0.85, max(0.015, v * k * q.uniform(0.92, 1.08))) for v in q.choice(of)]


def printed(nt, c, seed):
    """What is printed on a carton, a tin or a bottle of colour c, for its base colour: a band, a label, a coloured lid or stripes, a name in large letters and rows of small ones.
    Measured along the thing's own box, so that a stock of one kind looks the same all along; nothing of it is a shape, and pictures from far off don't change."""
    q = random.Random(seed); L = nt.links; node = lambda t, **k: (n := nt.nodes.new(t), [setattr(n, a, v) for a, v in k.items()])[0]
    def M(op, a, b=None):
        n = node("ShaderNodeMath", operation=op)
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L.new(v, n.inputs[i])
        return n.outputs[0]
    def mix(f, a, b):
        n = node("ShaderNodeMix", data_type="RGBA"); L.new(f, n.inputs[0]) if not isinstance(f, (int, float)) else setattr(n.inputs[0], "default_value", f)
        for i, v in ((6, a), (7, b)):
            if isinstance(v, tuple): n.inputs[i].default_value = (*v, 1)
            else: L.new(v, n.inputs[i])
        return n.outputs[2]
    within = lambda x, lo, hi: M("LESS_THAN", M("ABSOLUTE", M("SUBTRACT", x, (lo + hi) / 2)), (hi - lo) / 2)
    g = node("ShaderNodeSeparateXYZ"); L.new(node("ShaderNodeTexCoord").outputs["Generated"], g.inputs[0]); nr = node("ShaderNodeSeparateXYZ"); L.new(node("ShaderNodeNewGeometry").outputs["Normal"], nr.inputs[0])
    aside = M("GREATER_THAN", M("ABSOLUTE", nr.outputs[0]), 0.72); u = M("ADD", M("MULTIPLY", g.outputs[0], M("SUBTRACT", 1.0, aside)), M("MULTIPLY", g.outputs[1], aside)); v = g.outputs[2]
    def words(lo, hi, n, a=0.16, b=0.84, thick=0.42):
        """A row of n letters from lo to hi: each has three by three strokes, some of them left out, and a gap behind it."""
        t = M("MULTIPLY", u, float(n)); w = node("ShaderNodeTexWhiteNoise", noise_dimensions="2D"); at = node("ShaderNodeCombineXYZ")
        L.new(M("ADD", M("FLOOR", M("MULTIPLY", t, 3.0)), float(q.randrange(500))), at.inputs[0]); L.new(M("FLOOR", M("MULTIPLY", M("SUBTRACT", v, lo), 3.0 / (hi - lo))), at.inputs[1]); L.new(at.outputs[0], w.inputs["Vector"])
        return M("MULTIPLY", M("MULTIPLY", within(v, lo, hi), within(u, a, b)), M("MULTIPLY", M("GREATER_THAN", w.outputs[0], thick), M("LESS_THAN", M("FRACT", t), 0.8)))
    light = sum(c) / 3 > 0.33; dark = ((0.5, 0.04, 0.03), (0.03, 0.08, 0.26), (0.04, 0.17, 0.08), (0.05, 0.05, 0.055), (0.62, 0.3, 0.03)); pale = ((0.78, 0.75, 0.66), (0.78, 0.75, 0.66), (0.76, 0.55, 0.1), (0.7, 0.74, 0.76))
    d = q.choice(dark if light else pale); e = q.choice(pale if light else dark); kind = q.randrange(5); col = tuple(c); n = q.randint(4, 8)
    if kind == 0: a = q.uniform(0.3, 0.42); f = mix(within(v, a, a + 0.36), col, d); f = mix(words(a + 0.11, a + 0.26, n), f, col); return mix(words(0.12, 0.17, 16), f, d)
    if kind == 1:
        paper = (0.76, 0.74, 0.68) if q.random() < 0.7 else d; ink = (0.05, 0.05, 0.06) if sum(paper) > 1.2 else (0.76, 0.74, 0.68); f = mix(M("MULTIPLY", within(v, 0.16, 0.84), within(u, 0.1, 0.9)), col, paper)
        f = mix(words(0.58, 0.74, n), f, col if abs(sum(col) - sum(paper)) > 0.5 else ink)
        for k in range(3): f = mix(words(0.42 - 0.09 * k, 0.455 - 0.09 * k, 15, b=q.uniform(0.5, 0.84)), f, ink)
        return f
    if kind == 2:
        f = mix(M("GREATER_THAN", v, 0.6), col, d); f = mix(words(0.68, 0.85, n), f, col); r2 = M("ADD", M("POWER", M("MULTIPLY", M("SUBTRACT", u, 0.5), 1.0), 2.0), M("POWER", M("SUBTRACT", v, 0.33), 2.0))
        f = mix(M("LESS_THAN", r2, 0.035), f, e); return mix(M("LESS_THAN", r2, 0.012), f, d)
    if kind == 3: f = mix(M("MULTIPLY", within(v, 0.06, 0.4), M("LESS_THAN", M("FRACT", M("MULTIPLY", M("ADD", u, v), q.choice((2.0, 3.0, 4.0)))), 0.45)), col, d); return mix(words(0.55, 0.78, n), f, d)
    f = mix(within(v, 0.1, 0.16), col, d); f = mix(within(v, 0.86, 0.92), f, d); f = mix(words(0.46, 0.7, n), f, d); return mix(words(0.28, 0.34, 14), f, d)


class Room:
    pr = False      # what is made now has print on it (`printed`)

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
        k = (tuple(round(v, 3) for v in c), rough, emit, wood, metal, self.grp if emit else "", self.pr)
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
        if self.pr: nt.links.new(printed(nt, c, repr(k[0])), b.inputs["Base Color"])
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

    def spot(self, x, y, z, at, power, cone=52, c=(0.06, 0.06, 0.06), arm=0.0, e=60):
        """A small spotlight at (x, y, z) that shines at a place: its can, the lens one sees glow, the cone. `arm`: how far below its rail or the ceiling it hangs."""
        d = np.subtract(at, (x, y, z)); d = d / np.linalg.norm(d); u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u)
        ring = lambda q, r: [tuple(np.add((x, y, z), np.add(d * q, (u * math.cos(2 * math.pi * k / 14) + v * math.sin(2 * math.pi * k / 14)) * r))) for k in range(14)]
        self.add(ring(0, 0.045) + ring(-0.13, 0.038), [(k, (k + 1) % 14, 14 + (k + 1) % 14, 14 + k) for k in range(14)] + [tuple(range(14, 28))], self.mat(c, 0.4))
        self.add(ring(-0.004, 0.042), [tuple(range(14))[::-1]], self.mat((1, 1, 1), 0.5, e))
        if arm: self.cyl(x, y, z, z + arm, 0.008, c)
        power *= 6; l = bpy.data.lights.new("l", "SPOT"); l.energy = power; l.shadow_soft_size = 0.03; l.spot_size = math.radians(cone); l.spot_blend = 0.7
        o = bpy.data.objects.new("l", l); o.location = tuple(np.add((x, y, z), d * 0.02)); o.rotation_euler = Vector(tuple(-d)).to_track_quat("Z", "Y").to_euler(); bpy.context.scene.collection.objects.link(o)
        self.lit.append((l, power, self.grp))

    def tube(self, x, y0, y1, z, e=30, drop=0.0):
        """A light fitting for tubes: a white trough with a glowing strip below, hung from wires or on the ceiling."""
        self.box(x - 0.07, x + 0.07, y0, y1, z, z + 0.05, (0.75, 0.75, 0.74), 0.4); self.box(x - 0.045, x + 0.045, y0 + 0.02, y1 - 0.02, z - 0.012, z, (1, 1, 1), 0.5, e)
        if drop:
            for y in (y0 + 0.12, y1 - 0.12): self.cyl(x, y, z + 0.05, z + drop, 0.004, (0.3, 0.3, 0.3), n=6)

    def till(self, x, y, z, f=-1):
        """A cash register: drawer, screen for the clerk, a card reader. f: the side of the customers (-1 the window)."""
        self.box(x - 0.2, x + 0.2, y - 0.2, y + 0.2, z, z + 0.1, (0.07, 0.07, 0.08), 0.35); self.box(x - 0.015, x + 0.015, y - 0.02, y + 0.02, z + 0.1, z + 0.24, (0.2, 0.2, 0.2), 0.3)
        self.box(x - 0.17, x + 0.17, y - 0.02, y + 0.015, z + 0.2, z + 0.44, (0.05, 0.05, 0.06), 0.3); self.box(x - 0.15, x + 0.15, y + f * 0.026 - 0.004, y + f * 0.026 + 0.004, z + 0.225, z + 0.42, (0.35, 0.55, 0.8), 0.3, 1.5); self.box(x + 0.26, x + 0.35, y - 0.16, y, z, z + 0.05, (0.08, 0.08, 0.09), 0.3)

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

    def pendant(self, x, y, z, r=0.2, p=60, c=(0.95, 0.92, 0.86), e=None):
        # in a shop the globe is what one sees first: many times as bright as the walls
        e = e or (3 if self.home else 14)
        self.cyl(x, y, z + 0.1, self.H, 0.006, (0.05, 0.05, 0.05)); self.ball(x, y, z, r, c, e, 0.8); self.light(x, y, z - r - 0.08, p, 0.15)

    def frame(self, x, z, w, h, side=None, y=None):
        r = self.r
        def put(a0, a1, z0, z1, c, d):
            a0, a1, z0, z1 = max(a0, x - w / 2), min(a1, x + w / 2), max(z0, z - h / 2), min(z1, z + h / 2)
            if a1 - a0 < 0.002 or z1 - z0 < 0.002: return
            if side is None: self.box(a0, a1, self.D - d, self.D, z0, z1, c)
            else:
                X = side * self.W / 2
                self.box(min(X, X - side * d), max(X, X - side * d), a0, a1, z0, z1, c)
        full = (x - w / 2, x + w / 2, z - h / 2, z + h / 2); b = 0.03; put(*full, r.choice([(0.03, 0.03, 0.03), (0.03, 0.03, 0.03), (0.5, 0.38, 0.16), (0.3, 0.18, 0.09), (0.78, 0.78, 0.76)]), 0.03)
        if r.random() < 0.45: put(full[0] + b, full[1] - b, full[2] + b, full[3] - b, (0.78, 0.77, 0.73), 0.0325); b += 0.13 * min(w, h)
        a0, a1, z0, z1 = full[0] + b, full[1] - b, full[2] + b, full[3] - b; W, H, k = a1 - a0, z1 - z0, r.randrange(4); f = lambda u0, u1, v0, v1, c, d: put(a0 + W * max(0, u0), a0 + W * min(1, u1), z0 + H * max(0, v0), z0 + H * min(1, v1), c, 0.033 + 0.0004 * d)
        q = random.Random(round(x * 100) * 31 + round(z * 100) * 7919 + round(w * 100) + self.i)
        def shape(pts, c, d):
            """A flat outline in the picture, places from 0 to 1 on it; cut off at its edges."""
            d = 0.033 + 0.0004 * d; P = [(a0 + W * min(1, max(0, u)), z0 + H * min(1, max(0, v))) for u, v in pts]; X = (side or 0) * self.W / 2
            self.add([(a, self.D - d, b) if side is None else (X - side * d, a, b) for a, b in P], [tuple(range(len(P)))], self.mat(c))
        def ridge(f_, c, d, n=48): shape([(0, 0), (1, 0)] + [(1 - i / n, f_(1 - i / n)) for i in range(n + 1)], c, d)
        if k == 0:    # land and sky: a few bands, one range of hills behind the other
            sky, land = r.choice(((0.55, 0.62, 0.66), (0.72, 0.5, 0.3), (0.3, 0.36, 0.42), (0.75, 0.7, 0.58))), r.choice(((0.12, 0.16, 0.07), (0.3, 0.22, 0.1), (0.06, 0.12, 0.17))); hz = r.uniform(0.3, 0.6); f(0, 1, 0, 1, sky, 0)
            for j in range(5): f(0, 1, hz + (1 - hz) * j / 5, hz + (1 - hz) * (j + 1) / 5, [v * (1.12 - 0.09 * j) for v in sky], 1)
            for j in range(42): r.random()      # what was drawn by lot here before
            waves = [[(q.uniform(0.3, 1), 2.2 * 1.9 ** o * q.uniform(0.8, 1.2), q.uniform(0, 6.3), 0.5 ** o) for o in range(4)] for _ in range(4)]
            if q.random() < 0.4: a, b, e = q.uniform(0.2, 0.8), hz + (1 - hz) * q.uniform(0.35, 0.75), q.uniform(0.04, 0.08); shape([(a + e * math.cos(t * 0.3927) * H / W, b + e * math.sin(t * 0.3927)) for t in range(16)], [min(1, v * 1.5) for v in sky], 2)
            for j, wave in enumerate(waves):
                far_ = 1 - j / 3; top = hz * (0.25 + 0.75 * far_); amp = 0.13 * (0.4 + 0.6 * far_); mix = [land[i] * (0.9 + 0.35 * (j & 1)) * (1 - 0.55 * far_) + sky[i] * 0.55 * far_ for i in range(3)]
                ridge(lambda u, wave=wave, top=top, amp=amp: top + amp * sum(g * w_ * math.sin(u * fr + ph) for g, fr, ph, w_ in wave), mix, 3 + j)
        elif k == 1:  # broad strokes one over the other
            f(0, 1, 0, 1, tone(r), 0); two = [tone(r) for _ in range(3)]
            for j in range(26):
                u, v = r.uniform(-0.1, 0.95), r.uniform(-0.05, 0.95); l, t = r.uniform(0.05, 0.4), r.uniform(0.02, 0.09); c = [g * r.uniform(0.75, 1.25) for g in r.choice(two)]; lean, bow = q.uniform(-0.35, 0.35), q.uniform(-0.05, 0.05)
                edge = [(u + l * i / 6, v + lean * l * i / 6 + bow * math.sin(math.pi * i / 6)) for i in range(7)]; shape(edge + [(a - 0.012 * q.random(), b + t * (0.75 + 0.5 * q.random())) for a, b in edge[::-1]], c, 1 + j)
        elif k == 2:  # two or three soft fields
            c = tone(r); f(0, 1, 0, 1, c, 0); m = r.choice((2, 3))
            for j in range(m): g = tone(r); [f(0.08 - 0.012 * e, 0.92 + 0.012 * e, (j + 0.12) / m - 0.012 * e, (j + 0.88) / m + 0.012 * e, [g[q] * (1 - e / 5) + c[q] * e / 5 for q in range(3)], 6 - e) for e in (4, 3, 2, 1, 0)]
        else:         # a photograph: greys, a dark figure or a house
            f(0, 1, 0, 1, (0.4, 0.4, 0.39), 0)
            for j in range(8): f(0, 1, j / 8, (j + 1) / 8, [0.16 + 0.06 * j * r.uniform(0.8, 1.2)] * 3, 1)
            u = r.uniform(0.25, 0.6)
            for j in range(7): r.random()
            ink, g = (0.045, 0.045, 0.047), W / H; ring = lambda a, b, ra, rb, n=20, t0=0.0: [(a + ra / g * math.cos(t0 + 2 * math.pi * i / n), b + rb * math.sin(t0 + 2 * math.pi * i / n)) for i in range(n)]; what = q.randrange(4)
            if what == 0:      # somebody, from the chest up
                shape([(u - 0.34 / g, 0), (u + 0.34 / g, 0), (u + 0.31 / g, 0.2), (u + 0.2 / g, 0.31), (u + 0.07 / g, 0.36), (u + 0.065 / g, 0.46), (u - 0.065 / g, 0.46), (u - 0.07 / g, 0.36), (u - 0.2 / g, 0.31), (u - 0.31 / g, 0.2)], ink, 3); shape(ring(u, 0.58, 0.135, 0.175), (0.3, 0.3, 0.3), 4); shape(ring(u - 0.02 / g, 0.65, 0.155, 0.14), ink, 5); shape(ring(u + 0.02 / g, 0.55, 0.115, 0.13), (0.34, 0.34, 0.335), 6)
            elif what == 1:    # a tree by itself
                ridge(lambda t: 0.2 + 0.04 * math.sin(t * 3 + u), (0.09, 0.09, 0.09), 3); shape([(u - 0.02 / g, 0.18), (u + 0.02 / g, 0.18), (u + 0.012 / g, 0.5), (u - 0.012 / g, 0.5)], ink, 4)
                for i in range(13): shape(ring(u + q.gauss(0, 0.13) / g, 0.6 + q.gauss(0, 0.08), q.uniform(0.06, 0.12), q.uniform(0.05, 0.09), 11, i), [v * q.uniform(0.9, 1.6) for v in ink], 5 + i)
            elif what == 2:    # a bridge in the fog
                ridge(lambda t: 0.17 + 0.05 * math.sin(t * 2.2 + u * 5), (0.12, 0.12, 0.12), 3); deck = lambda t: 0.33 - 0.03 * t; shape([(0, deck(0)), (1, deck(1)), (1, deck(1) + 0.018), (0, deck(0) + 0.018)], ink, 4); T_ = (0.28, 0.78)
                for t in T_: shape([(t - 0.012 / g, 0.12), (t + 0.012 / g, 0.12), (t + 0.012 / g, 0.8), (t - 0.012 / g, 0.8)], ink, 5)
                cable = lambda t: 0.4 + 0.4 * ((t - 0.53) / 0.25) ** 2 if 0.28 <= t <= 0.78 else 0.8 - 0.42 * (abs(t - 0.53) - 0.25) / 0.28; ts = [i / 60 for i in range(61)]; shape([(t, cable(t)) for t in ts] + [(t, cable(t) + 0.009) for t in ts[::-1]], ink, 6)
                for i in range(1, 30): t = i / 30; shape([(t, deck(t)), (t + 0.003, deck(t)), (t + 0.003, cable(t)), (t, cable(t))], ink, 4)
            else:              # a house on a hill
                ridge(lambda t: 0.16 + 0.1 * math.sin(t * 2.4 + u), (0.1, 0.1, 0.1), 3); e = 0.17 / g; shape([(u - e, 0.15), (u + e, 0.15), (u + e, 0.5), (u, 0.68), (u - e, 0.5)], (0.26, 0.26, 0.26), 4); shape([(u + e, 0.15), (u + e * 2.1, 0.17), (u + e * 2.1, 0.47), (u + e, 0.5)], ink, 4); shape([(u - e * 1.15, 0.48), (u, 0.665), (u + e * 1.15, 0.48), (u + e * 1.15, 0.52), (u, 0.71), (u - e * 1.15, 0.52)], ink, 5)
                for a, b in ((-0.5, 0.36), (0.5, 0.36), (0.5, 0.2)): shape([(u + e * (a - 0.2), b), (u + e * (a + 0.2), b), (u + e * (a + 0.2), b + 0.1), (u + e * (a - 0.2), b + 0.1)], ink, 5)
                shape([(u - e * 0.7, 0.15), (u - e * 0.3, 0.15), (u - e * 0.3, 0.32), (u - e * 0.7, 0.32)], ink, 5)

    def leaf(self, o, d, length, wide, droop, k=3, at=0.45, fold=0.35):
        """A leaf from o towards d: narrow at both ends, widest at `at`, folded along its rib, bent down by `droop`."""
        d = np.array(d, float); d /= np.linalg.norm(d); side = np.cross(d, (0, 0, 1)) if abs(d[2]) < 0.98 else np.array((1.0, 0, 0)); side /= np.linalg.norm(side); up = np.cross(side, d); p = np.array(o, float); v, f = [tuple(p)], []
        for q in range(1, k + 1):
            t = q / (k + 1) + 0.05; w = wide / 2 * (t / at if t < at else ((1 - t) / (1 - at)) ** 0.7); c = p + d * length * t + np.array((0, 0, -droop * length * t * t)); n = up * w * fold; v += [tuple(c - side * w + n), tuple(c), tuple(c + side * w + n)]
        v.append(tuple(p + d * length + np.array((0, 0, -droop * length)))); e = len(v) - 1; f = [(0, 2, 1), (0, 3, 2)]
        for q in range(k - 1): a = 1 + 3 * q; f += [(a, a + 1, a + 4, a + 3), (a + 1, a + 2, a + 5, a + 4)]
        return v, f + [(e - 3, e - 2, e), (e - 2, e - 1, e)]

    def plant(self, x, y, h=1.3, base=0.0):
        """A plant in a pot, one of four sorts. What a room draws by lot after it stays as it was with the plants of old: 210 throws."""
        for _ in range(210): self.r.random()
        q = random.Random(round(x * 100) * 7919 + round(y * 100) * 31 + self.i); u = q.uniform; big = h - 0.28; z0 = base + 0.26
        pot = q.choice(((0.55, 0.3, 0.2), (0.62, 0.6, 0.55), (0.16, 0.17, 0.18), (0.3, 0.36, 0.34))); self.cyl(x, y, base, base + 0.28, 0.105, pot, 0.145); self.cyl(x, y, base + 0.27, base + 0.283, 0.128, (0.05, 0.035, 0.025))
        kind = q.choice((0, 1, 2)) if h > 0.8 else q.choice((2, 2, 3)); parts, stalks = [], []
        if kind == 0:        # a rubber tree: broad leaves all the way up a few stems
            for k in range(3):
                a = k * 2.1 + u(0, 1); lean = u(0.05, 0.16); top = big * u(0.72, 0.95); foot = np.array((x + 0.03 * math.cos(a), y + 0.03 * math.sin(a), z0)); d = np.array((lean * math.cos(a), lean * math.sin(a), 1.0)); stalks.append((foot, foot + d * top, 0.011))
                for j in range(13):
                    t = 0.18 + 0.82 * j / 12; b = a + j * 2.4 + u(-0.3, 0.3); e = 0.15 + 0.9 * t * t; l = u(0.22, 0.32) * min(1, big); parts.append(self.leaf(foot + d * top * t, (math.cos(b) * math.cos(e), math.sin(b) * math.cos(e), math.sin(e)), l, l * 0.52, u(0.15, 0.5) * (1.1 - t)))
        elif kind == 1:      # a dragon tree: tufts of long narrow leaves on canes
            for k in range(2 if big > 0.8 else 1):
                a = k * 2.8 + u(0, 1); top = big * ((0.42, 0.7)[k] if big > 0.8 else 0.3); foot = np.array((x + 0.05 * math.cos(a), y + 0.05 * math.sin(a), z0)); end = foot + (0.04 * math.cos(a), 0.04 * math.sin(a), top); stalks.append((foot, end, 0.017))
                for j in range(17): b = j * 2.4 + u(-0.2, 0.2); e = 1.35 - 1.25 * j / 16; l = u(0.42, 0.58) * min(1, big * 0.9); parts.append(self.leaf(end - (0, 0, 0.004 * j), (math.cos(b) * math.cos(e), math.sin(b) * math.cos(e), math.sin(e)), l, 0.042, u(0.35, 0.6) * (0.4 + j / 26), 4, 0.35, 0.5))
        elif kind == 2:      # a snake plant: blades that stand up
            for j in range(14): b, d = j * 2.4, 0.075 * (j / 14) ** 0.5; e = u(1.28, 1.52); l = big * u(0.6, 1.0) * (1.1 - 0.4 * j / 14); parts.append(self.leaf((x + d * math.cos(b), y + d * math.sin(b), z0), (math.cos(b) * math.cos(e), math.sin(b) * math.cos(e), math.sin(e)), l, 0.062, 0.02, 3, 0.4, 0.3))
        else:                # something with round leaves on thin stalks
            for j in range(16):
                b, e = j * 2.4 + u(-0.2, 0.2), u(0.5, 1.35); l = big * u(0.45, 0.8); foot = np.array((x, y, z0)); d = np.array((math.cos(b) * math.cos(e), math.sin(b) * math.cos(e), math.sin(e))); end = foot + d * l; stalks.append((foot, end, 0.004)); w = u(0.07, 0.11); parts.append(self.leaf(end - d * w * 0.2, (d[0], d[1], d[2] * 0.2), w * 1.15, w, 0.35, 2, 0.5, 0.15))
        def joined(parts, c, smooth):
            v, f = [], []
            for a, b in parts: n = len(v); v += a; f += [tuple(n + i for i in g) for g in b]
            if v: self.add(v, f, self.mat(c, 0.45), smooth)
        green = ((0.035, 0.1, 0.03), (0.06, 0.15, 0.04), (0.055, 0.12, 0.05), (0.07, 0.19, 0.05))[kind]; half = len(parts) // 2; joined(parts[:half], green, True); joined(parts[half:], [v * 1.35 for v in green], True)
        def stalk(a, b, r):
            d = (b - a) / np.linalg.norm(b - a); s = np.cross(d, (1, 0, 0.1)); s /= np.linalg.norm(s); t = np.cross(d, s); o = [s * r, (-s * 0.5 + t * 0.87) * r, (-s * 0.5 - t * 0.87) * r]; return [tuple(a + k) for k in o] + [tuple(b + k) for k in o], [(i, (i + 1) % 3, 3 + (i + 1) % 3, 3 + i) for i in range(3)]
        joined([stalk(*q_) for q_ in stalks], (0.13, 0.1, 0.06) if kind < 2 else [v * 1.2 for v in green], True)

    def cloth(self, x, y, w, d, z0, z1, c=(0.8, 0.79, 0.76)):
        """A cloth over a table: its corners hang lowest, and between them it falls in folds."""
        q = random.Random(round(x * 100) * 7919 + round(y * 100)); up, down = [], []; W, D = w / 2, d / 2; corner = [(-W, -D), (W, -D), (W, D), (-W, D)]
        for k in range(4):
            (ax, ay), (bx, by) = corner[k], corner[(k + 1) % 4]; nx, ny = ((0, -1), (1, 0), (0, 1), (-1, 0))[k]; px, py = ((-1, 0), (0, -1), (1, 0), (0, 1))[k]
            for t, out, low in ((0, 0.055, 1.0), (0.12, 0.012, 0.8), (0.27, 0.036 + q.uniform(-0.01, 0.012), 0.45), (0.42, 0.010, 0.25), (0.58, 0.032 + q.uniform(-0.01, 0.012), 0.25), (0.74, 0.010, 0.45), (0.88, 0.04, 0.8)):
                u, v = ax + (bx - ax) * t, ay + (by - ay) * t; up.append((x + u, y + v, z1)); down.append((x + u + nx * out + (px * out if t == 0 else 0), y + v + ny * out + (py * out if t == 0 else 0), z0 - 0.09 * low + 0.03))
        n = len(up); self.add(up + down, [(k, n + k, n + (k + 1) % n, (k + 1) % n) for k in range(n)] + [tuple(range(n)), tuple(range(n, 2 * n))[::-1]], self.mat(c, 0.9), True)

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
                    w = r.uniform(0.06, 0.13); n = r.randint(2, 6); h = r.uniform(0.45, 0.85) * rh; col = tone(r); self.pr = True
                    for _ in range(n):
                        if x < x1 - w: b(x, x + w * 0.9, 0.05, depth - 0.02, z, z + h, col)
                        x += w
                    self.pr = False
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
            self.box(px - 0.2, px + 0.2, y1 - 0.40 if face < 0 else y0 + 0.24, y1 - 0.24 if face < 0 else y0 + 0.4, 0.44, 0.8, tone(self.r), 0.9, bevel=0.05)

    def table(self, x, y, w, d, h, c, t=0.04):
        self.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, h - t, h, c, 0.4)
        for sx in (-1, 1):
            for sy in (-1, 1): self.box(x + sx * (w / 2 - 0.06) - 0.025, x + sx * (w / 2 - 0.06) + 0.025, y + sy * (d / 2 - 0.06) - 0.025, y + sy * (d / 2 - 0.06) + 0.025, 0, h - t, c)

    def chair(self, x, y, c, face=1, h=0.45):
        self.box(x - 0.22, x + 0.22, y - 0.22, y + 0.22, h - 0.04, h, c); yb = y + face * 0.2
        self.box(x - 0.21, x + 0.21, yb - 0.012, yb + 0.012, h + 0.27, h + 0.43, c, bevel=0.01); self.box(x - 0.18, x + 0.18, yb - 0.01, yb + 0.01, h + 0.13, h + 0.18, c)
        for sx in (-1, 1): self.box(x + sx * 0.19 - 0.015, x + sx * 0.19 + 0.015, yb - 0.015, yb + 0.015, h, h + 0.45, c)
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
        # every shop lights what stands behind its pane, so that one sees it from the street: lamps right behind the glass that shine into the room
        if self.i in WINDOWS:
            for k in range(4): x = (k - 1.5) * self.W * 0.24; self.spot(x, 0.16, self.H - 0.22, (x * 1.05, 1.5, 0.5), WINDOWS[self.i], 62, arm=0.1)
        cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
        co.location = (0, -self.D, self.H / 2); co.rotation_euler = (math.pi / 2, 0, 0)
        cam.sensor_fit = "HORIZONTAL"; cam.angle = 2 * math.atan(self.W / 2 / self.D)
        n = RES * (4 if SHELL else 3 if self.i in SHOPS else 2); sc.render.resolution_x = n; sc.render.resolution_y = max(4, round(n * self.H / self.W)); sc.render.resolution_percentage = 100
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
        if SHELL:
            mesh = [o for o in sc.collection.objects if o.type == "MESH"]
            for k in np.load(f"{OUT}/gone_{self.i:02d}.npy"): mesh[k].visible_camera = False
            for k in np.load(f"{OUT}/drop_{self.i:02d}.npy"): mesh[k].hide_render = True
            for g in HOME[:2]:
                for s, e, q in self.emit: s.default_value = e if q == g else 0
                for l, e, q in self.lit: l.energy = e if q == g else 0
                self.shot(sc, f"{g}_shell")
            return
        for g in HOME if self.home else HOME[:2]:
            for s, e, q in self.emit: s.default_value = e if q == g else 0
            for l, e, q in self.lit: l.energy = e if q == g else 0
            sc.render.filepath = f"{OUT}/room_{self.i:02d}_{g}.exr"
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(sc.render.filepath); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
            np.save(f"{OUT}/room_{self.i:02d}_{g}.npy", a.reshape(im.size[1], im.size[0], im.channels)[..., :3]); bpy.data.images.remove(im)
        if self.i in SHOPS: self.behind(sc)

    def shot(self, sc, name):
        sc.render.filepath = f"{OUT}/room_{self.i:02d}_{name}.exr"
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
        np.save(f"{OUT}/room_{self.i:02d}_{name}.npy", a.reshape(im.size[1], im.size[0], im.channels)[..., :3]); bpy.data.images.remove(im)

    def behind(self, sc):
        """For shops one looks into from close by: how far away everything is, and once more the room without what stands free in it, which keeps its shadows."""
        free = []
        for o in sc.collection.objects:
            if o.type != "MESH" or not o.visible_camera: continue
            v = np.array([o.matrix_basis @ Vector(c) for c in o.bound_box]); lo, hi = v.min(0), v.max(0); mid = (lo + hi) / 2; edge = np.array([mid[0] + self.W / 2, self.W / 2 - mid[0], self.D - mid[1]])
            on = lo[0] < 0.06 - self.W / 2 or hi[0] > self.W / 2 - 0.06 or hi[1] > self.D - 0.06 or hi[2] > self.H - 0.06 or hi[2] < 0.03
            if not on and edge.min() > 0.4: free.append(o)
        for o in free: o.visible_camera = False
        for g in HOME[:2]:
            for s, e, q in self.emit: s.default_value = e if q == g else 0
            for l, e, q in self.lit: l.energy = e if q == g else 0
            self.shot(sc, f"{g}_behind")
        for o in free: o.visible_camera = True
        m = bpy.data.materials.new("far"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        cd, em, out = nt.nodes.new("ShaderNodeCameraData"), nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cd.outputs["View Z Depth"], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
        bpy.context.view_layer.material_override = m
        sc.cycles.samples = 1; sc.cycles.use_denoising = False; sc.cycles.pixel_filter_type = "GAUSSIAN"; sc.cycles.filter_width = 0.01; sc.cycles.max_bounces = 0
        self.shot(sc, "far"); np.save(f"{OUT}/room_{self.i:02d}_deep.npy", np.float32(self.D))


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
    for k in range(6): r.cyl(-1.5 + 0.4 * k, 3.35, 0.92, 0.92 + r.r.uniform(0.12, 0.3), 0.05, tone(r.r))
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
    """An office floor's shell: carpet squares, a grid ceiling, a skirting, sockets. Panes are often seen at a flat angle and then show little but a side wall: none is left bare."""
    r = Room(i, 4.2, 3.0, 7.0, wall, (0.13, 0.14, 0.155), (0.72, 0.72, 0.7)); r.ceiling_grid(n); q = r.r
    for a in range(12):
        for b in range(7): k = q.uniform(0.82, 1.2); r.box(-2.1 + b * 0.6, min(2.1, -1.5 + b * 0.6), a * 0.6, min(7, a * 0.6 + 0.6), 0, 0.003, [v * k for v in (0.12, 0.13, 0.145)], 0.95)
    for s in (-1, 1):
        side(r, s, 0, 0.015, 0, 7, 0, 0.1, (0.09, 0.09, 0.095))
        for y in (0.9, 3.1, 5.3): side(r, s, 0, 0.008, y, y + 0.12, 0.28, 0.36, (0.8, 0.79, 0.76))
    r.box(-2.1, 2.1, 6.985, 7, 0, 0.1, (0.09, 0.09, 0.095)); return r


def door_in(r, s, y, c=WALNUT, glass=False, w=0.92, h=2.14):
    """A door in a side wall with its frame and handle, or a sash of glass beside it."""
    side(r, s, 0, 0.03, y - 0.06, y + w + 0.06, 0, h + 0.07, (0.24, 0.24, 0.25), 0.4); side(r, s, 0, 0.034, y, y + w, 0.01, h, c, 0.4)
    side(r, s, 0.03, 0.08, y + 0.05, y + 0.17, 1.0, 1.03, (0.7, 0.7, 0.7), 0.25, metal=1); side(r, s, 0, 0.012, y + w + 0.16, y + w + 0.34, 1.45, 1.6, (0.1, 0.2, 0.3), 0.4)
    if glass: side(r, s, 0, 0.036, y + 0.62, y + 0.8, 0.4, 1.95, (0.16, 0.2, 0.22), 0.1)


def files(r, s, y0, y1, h=1.05, c=(0.5, 0.51, 0.52), top=True):
    """Low steel cabinets along a side wall, with binders, plants and paper on them."""
    q = r.r; n = max(1, round((y1 - y0) / 0.9)); w = (y1 - y0) / n; m = round(h / 0.34)
    for k in range(n):
        y = y0 + k * w; side(r, s, 0, 0.45, y + 0.004, y + w - 0.004, 0.05, h, c, 0.4)
        for j in range(m): side(r, s, 0.45, 0.462, y + 0.02, y + w - 0.02, 0.07 + j * (h - 0.09) / m, 0.05 + (j + 1) * (h - 0.09) / m, [v * 1.05 for v in c], 0.4); side(r, s, 0.462, 0.475, y + w * 0.4, y + w * 0.6, (j + 0.78) * (h - 0.09) / m + 0.05, (j + 0.78) * (h - 0.09) / m + 0.065, (0.2, 0.2, 0.2), 0.3)
    y = y0 + 0.08
    while top and y < y1 - 0.4:
        kind = q.choice(("binders", "binders", "plant", "tray", "box", "none"))
        if kind == "binders":
            col = tone(q)
            for _ in range(q.randint(3, 8)):
                if y > y1 - 0.12: break
                t = q.choice((0.05, 0.075)); side(r, s, 0.1, 0.38, y, y + t - 0.004, h, h + 0.32, col if q.random() < 0.75 else tone(q), 0.6); side(r, s, 0.38, 0.382, y + 0.012, y + t - 0.016, h + 0.17, h + 0.27, (0.75, 0.74, 0.7)); y += t
        elif kind == "plant": r.plant(s * (r.W / 2 - 0.24), y + 0.2, 0.75, h); y += 0.45
        elif kind == "tray":
            for j in range(3): side(r, s, 0.08, 0.4, y, y + 0.26, h + 0.07 * j, h + 0.07 * j + 0.012, (0.08, 0.08, 0.09), 0.4); side(r, s, 0.1, 0.38, y + 0.01, y + 0.25, h + 0.07 * j + 0.012, h + 0.07 * j + q.uniform(0.02, 0.05), (0.78, 0.77, 0.73))
            y += 0.32
        elif kind == "box": side(r, s, 0.06, 0.4, y, y + 0.32, h, h + 0.26, (0.5, 0.37, 0.22), 0.8); side(r, s, 0.4, 0.402, y + 0.08, y + 0.24, h + 0.08, h + 0.17, (0.78, 0.77, 0.73)); y += 0.38
        y += q.uniform(0.05, 0.35)


def white_board(r, s, y0, y1, z0=0.95, z1=2.05):
    """A board with writing, boxes and arrows, half wiped off."""
    q = r.r; side(r, s, 0, 0.02, y0 - 0.02, y1 + 0.02, z0 - 0.02, z1 + 0.02, (0.55, 0.55, 0.56), 0.3, metal=0.6); side(r, s, 0, 0.023, y0, y1, z0, z1, (0.7, 0.71, 0.71), 0.15); side(r, s, 0, 0.09, y0 + 0.2, y1 - 0.2, z0 - 0.04, z0 - 0.02, (0.6, 0.6, 0.6), 0.3)
    for k in range(5):
        y, z, c = q.uniform(y0 + 0.08, y1 - 0.6), z1 - 0.12 - 0.2 * k, q.choice(((0.03, 0.05, 0.2), (0.03, 0.05, 0.2), (0.35, 0.03, 0.03), (0.02, 0.02, 0.02), (0.02, 0.2, 0.08)))
        for j in range(q.randint(1, 2)):
            u = y
            while u < min(y1 - 0.1, y + q.uniform(0.4, 1.0)): w = q.uniform(0.03, 0.12); side(r, s, 0, 0.0235, u, u + w, z - 0.07 * j - 0.012, z - 0.07 * j + q.uniform(-0.002, 0.012), c); u += w + 0.025
    for k in range(3):
        y, z = q.uniform(y0 + 0.1, y1 - 0.35), q.uniform(z0 + 0.08, z1 - 0.3)
        for a in ((0, 0.24, 0, 0.007), (0, 0.24, 0.15, 0.157), (0, 0.007, 0, 0.157), (0.233, 0.24, 0, 0.157)): side(r, s, 0, 0.0236, y + a[0], y + a[1], z + a[2], z + a[3], (0.03, 0.05, 0.2))


def clock(r, x, z):
    r.box(x - 0.15, x + 0.15, 6.965, 6.985, z - 0.15, z + 0.15, (0.04, 0.04, 0.04)); r.box(x - 0.135, x + 0.135, 6.96, 6.97, z - 0.135, z + 0.135, (0.8, 0.8, 0.78)); r.box(x - 0.006, x + 0.006, 6.955, 6.962, z, z + 0.11, (0.02, 0.02, 0.02)); r.box(x, x + 0.08, 6.955, 6.962, z - 0.006, z + 0.006, (0.02, 0.02, 0.02))


def clutter(r, x, y, w):
    """What lies on a desk: paper, a cup, a telephone, a lamp."""
    q = r.r
    for _ in range(4): a, b = x + q.uniform(-0.45, 0.38) * w, y + q.uniform(-0.3, 0.1); r.box(a, a + 0.21, b, b + 0.28, 0.74, 0.74 + q.uniform(0.003, 0.03), q.choice(((0.78, 0.77, 0.73), (0.78, 0.77, 0.73), (0.6, 0.5, 0.2), (0.2, 0.32, 0.42))))
    a = x + q.choice((-1, 1)) * w * 0.44; r.cyl(a, y - 0.1, 0.74, 0.84, 0.04, tone(q), rough=0.3); r.box(x - 0.2, x + 0.2, y - 0.26, y - 0.12, 0.74, 0.76, (0.05, 0.05, 0.055)); r.box(x + 0.26, x + 0.32, y - 0.24, y - 0.14, 0.74, 0.77, (0.05, 0.05, 0.055))


def r8():  # an open floor
    r = office(8, (0.62, 0.62, 0.59), 7)
    for y in (1.9, 3.7, 5.5):
        for x in (-0.95, 0.95):
            r.desk(x, y, 1.6); clutter(r, x, y, 1.6); r.box(x - 0.82, x + 0.82, y + 0.4, y + 0.44, 0.3, 1.2, (0.2, 0.29, 0.35), 0.95); r.box(x - 0.83, x + 0.83, y + 0.395, y + 0.445, 1.2, 1.22, (0.5, 0.5, 0.5), 0.3)
            if r.r.random() < 0.6: r.plant(x + 0.6, y + 0.2, 0.5, 0.74)
    files(r, -1, 0.35, 2.6); white_board(r, -1, 2.95, 5.0); files(r, -1, 5.2, 6.8)
    r.frame(1.4, 1.75, 1.3, 0.8, side=-1); door_in(r, 1, 0.5, (0.3, 0.17, 0.08), True); r.frame(2.5, 1.65, 0.8, 1.1, side=1); files(r, 1, 1.95, 3.7); notices(r, 1, 4.1, 5.3); side(r, 1, 0, 0.04, 5.6, 6.9, 0, 2.6, (0.12, 0.25, 0.28), 0.6)
    r.box(-2.1, 0.7, 6.4, 6.98, 0, 0.9, (0.42, 0.27, 0.14), 0.4); r.box(-2.1, 0.7, 6.36, 6.98, 0.9, 0.94, (0.6, 0.59, 0.57), 0.2); r.box(-2.1, 0.7, 6.6, 6.98, 1.5, 2.2, (0.7, 0.69, 0.66), 0.4)
    for k in range(6): r.box(-1.632 + 0.467 * k, -1.624 + 0.467 * k, 6.59, 6.6, 1.5, 2.2, (0.1, 0.1, 0.1))
    r.box(-1.2, -0.85, 6.5, 6.85, 0.94, 1.3, (0.05, 0.05, 0.055), 0.3); r.box(-0.4, 0.05, 6.55, 6.85, 0.94, 1.2, (0.55, 0.55, 0.56), 0.25, metal=0.8); r.door(1.4, c=(0.3, 0.17, 0.08)); clock(r, 1.4, 2.5); return r


def r9():  # a meeting room: slats of oak on one wall, glass to the corridor on the other
    r = office(9, (0.55, 0.57, 0.58), 6); r.box(-0.75, 0.75, 1.9, 5.5, 0.7, 0.75, (0.33, 0.19, 0.09), 0.3, bevel=0.015); r.box(-0.3, 0.3, 2.6, 4.8, 0, 0.7, (0.1, 0.1, 0.105))
    for k in range(5):
        for s in (-1, 1):
            y = 2.05 + k * 0.75; x = s * (1.08 + r.r.uniform(-0.04, 0.1)); r.box(x - 0.23, x + 0.23, y, y + 0.46, 0.42, 0.5, (0.045, 0.05, 0.06), 0.8, bevel=0.03); r.box(x + s * 0.2 - 0.03, x + s * 0.2 + 0.03, y + 0.02, y + 0.44, 0.55, 1.05, (0.045, 0.05, 0.06), 0.8, bevel=0.025); r.cyl(x, y + 0.23, 0.05, 0.42, 0.028, (0.6, 0.6, 0.6), metal=1); r.cyl(x, y + 0.23, 0.02, 0.05, 0.26, (0.5, 0.5, 0.5), 0.05, metal=1)
            if r.r.random() < 0.55: r.box(s * 0.5 - 0.14, s * 0.5 + 0.14, y + 0.12, y + 0.34, 0.75, 0.757, (0.78, 0.77, 0.73)); r.cyl(s * 0.42, y + 0.02, 0.75, 0.87, 0.035, (0.5, 0.55, 0.56), rough=0.1)
    y = 0.0
    while y < 7: side(r, -1, 0, 0.035, y, y + 0.055, 0.1, 3.0, [v * r.r.uniform(0.85, 1.15) for v in (0.3, 0.17, 0.08)], 0.45); y += 0.085
    side(r, -1, 0, 0.005, 0, 7, 0.1, 3.0, (0.03, 0.025, 0.02)); white_board(r, -1, 2.4, 4.9)
    side(r, 1, 0, 0.012, 0.2, 6.4, 0.1, 2.7, (0.09, 0.115, 0.125), 0.06); side(r, 1, 0, 0.016, 0.2, 6.4, 1.05, 1.45, (0.42, 0.45, 0.46), 0.7)
    for y in (0.2, 1.7, 2.65, 4.15, 5.65, 6.4): side(r, 1, 0, 0.05, y - 0.025, y + 0.025, 0, 2.75, (0.05, 0.05, 0.052), 0.35)
    for z in (0.08, 2.7): side(r, 1, 0, 0.05, 0.2, 6.4, z, z + 0.05, (0.05, 0.05, 0.052), 0.35)
    r.box(-0.9, 0.9, 6.92, 6.98, 1.1, 2.1, (0.02, 0.02, 0.02), 0.2); r.box(-0.87, 0.87, 6.91, 6.92, 1.13, 2.07, (0.3, 0.42, 0.55), 0.2, 0.8); r.box(-0.75, 0.1, 6.905, 6.912, 1.75, 1.83, (0.75, 0.75, 0.75), 0.3, 1)
    for k in range(4): r.box(-0.75, -0.2 + 0.2 * (k % 3), 6.905, 6.912, 1.58 - k * 0.09, 1.61 - k * 0.09, (0.6, 0.62, 0.65), 0.3, 0.8)
    r.box(-1.0, 1.0, 6.5, 6.98, 0, 0.72, (0.33, 0.19, 0.09), 0.4); r.plant(1.7, 6.5, 1.7); r.plant(-1.7, 6.5, 1.3); r.cyl(0, 3.7, 0.75, 0.87, 0.09, (0.05, 0.05, 0.055), 0.07, rough=0.3); return r


def r10():  # a room of one's own: books, a rug, chairs for visitors
    r = office(10, (0.56, 0.51, 0.42), 6); r.desk(-0.3, 2.6, 1.9); clutter(r, -0.3, 2.6, 1.9); r.shelf(-2.1, 2.1, 0, 2.5, 6, 0.35, c=(0.3, 0.17, 0.08)); r.box(-1.6, 1.5, 3.2, 5.9, 0.003, 0.014, (0.3, 0.09, 0.06), 0.95); r.box(-1.45, 1.35, 3.35, 5.75, 0.003, 0.016, (0.42, 0.3, 0.17), 0.95); r.box(-1.3, 1.2, 3.5, 5.6, 0.003, 0.018, (0.22, 0.07, 0.06), 0.95)
    door_in(r, 1, 4.9); r.shelf(0, 0, 0, 2.5, 6, 0.33, side=1, a0=0.15, a1=1.75, c=(0.3, 0.17, 0.08)); r.frame(2.55, 1.75, 0.9, 1.15, side=1); r.frame(3.9, 1.75, 0.9, 1.15, side=1); files(r, 1, 2.0, 4.4, 0.72, (0.3, 0.17, 0.08))
    for y, z, w, h in ((0.75, 1.95, 0.6, 0.45), (0.75, 1.4, 0.6, 0.45), (1.5, 1.68, 0.6, 0.98), (3.9, 1.75, 1.7, 1.1), (5.5, 1.95, 0.55, 0.45), (5.5, 1.4, 0.55, 0.45)): r.frame(y, z, w, h, side=-1)
    r.sofa(-1.6, 3.5, 0.9, (0.16, 0.08, 0.045), d=0.85); r.plant(-1.75, 2.3, 1.5); r.plant(1.7, 6.2, 1.4)
    for x in (-0.7, 0.7): r.chair(x, 4.6, (0.16, 0.09, 0.05)); r.box(x - 0.2, x + 0.2, 4.4, 4.8, 0.45, 0.5, (0.1, 0.14, 0.13), 0.9, bevel=0.02)
    return r


def r11():  # partitions, files to the ceiling, paper everywhere
    r = office(11, (0.6, 0.59, 0.54), 5); r.door(-0.9, c=(0.42, 0.4, 0.36)); r.door(0.9, c=(0.42, 0.4, 0.36)); clock(r, 0, 2.35); r.box(-0.25, 0.25, 6.975, 6.985, 2.5, 2.72, (0.04, 0.3, 0.12), 0.4, 0.5)
    for y in (2.4, 4.6):
        r.box(-2.1, 0.3, y, y + 0.06, 0, 1.45, (0.3, 0.36, 0.38), 0.95); r.box(-2.1, 0.33, y - 0.01, y + 0.07, 1.45, 1.48, (0.45, 0.45, 0.45), 0.3); r.box(0.27, 0.33, y - 1.5, y, 0, 1.45, (0.3, 0.36, 0.38), 0.95); r.box(0.26, 0.34, y - 1.5, y, 1.45, 1.48, (0.45, 0.45, 0.45), 0.3); r.desk(-0.9, y - 0.45, 1.6); clutter(r, -0.9, y - 0.45, 1.6)
        for k in range(6): u, v = r.r.uniform(-1.9, 0.0), r.r.uniform(1.0, 1.25); r.box(u, u + 0.15, y - 0.004, y, v, v + 0.18, r.r.choice(((0.78, 0.77, 0.73), (0.7, 0.62, 0.25), (0.6, 0.35, 0.3))))
    files(r, 1, 1.75, 6.8, 1.4); notices(r, 1, 2.0, 3.3, 1.78, 2.5); r.frame(4.4, 2.15, 0.9, 0.6, side=1); r.frame(5.7, 2.15, 0.7, 0.6, side=1); door_in(r, 1, 0.4, (0.42, 0.4, 0.36), True)
    r.shelf(0, 0, 1.55, 2.45, 2, 0.3, side=-1, a0=0.9, a1=2.35, c=(0.4, 0.4, 0.4)); r.shelf(0, 0, 1.55, 2.45, 2, 0.3, side=-1, a0=3.1, a1=4.55, c=(0.4, 0.4, 0.4)); notices(r, -1, 4.9, 6.6, 1.1, 1.95, 14); files(r, -1, 4.8, 6.8, 0.7); return r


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
                        r.pr = True; cy(u + rad, depth - rad - 0.03, z + h * t + 0.015, z + h * (t + 1) - 0.02, rad + 0.002, col if q.random() < 0.8 else col2); r.pr = False
                    u += rad * 2 + 0.012
            elif kind == "cartons":
                bw = q.uniform(0.13, 0.26); h = q.uniform(0.09, 0.2); m = max(1, int((rh - 0.05) / h))
                while u + bw < e:
                    for t in range(q.randint(1, m)):
                        r.pr = True; b(u, u + bw - 0.006, 0.05, depth - q.uniform(0.02, 0.06), z + h * t, z + h * (t + 1) - 0.004, col); r.pr = False; b(u + bw * 0.2, u + bw * 0.75, depth - 0.02, depth - 0.018, z + h * (t + 0.25), z + h * (t + 0.7), col2)
                    u += bw
            elif kind == "bottles":
                h = min(rh - 0.06, q.uniform(0.2, 0.3))
                while u + 0.08 < e: r.pr = True; cy(u + 0.036, depth - 0.07, z, z + h * 0.72, 0.034, col, rough=0.3); r.pr = False; cy(u + 0.036, depth - 0.07, z + h * 0.72, z + h, 0.03, col2, 0.012); u += 0.078
            elif kind == "jars":
                while u + 0.12 < e:
                    h = min(rh - 0.05, 0.17); cy(u + 0.055, depth - 0.08, z, z + h, 0.05, tone(q), rough=0.15); cy(u + 0.055, depth - 0.08, z + h, z + h + 0.02, 0.052, (0.55, 0.5, 0.4), metal=0.7); u += 0.125
            elif kind == "bins":
                while u + 0.24 < e: b(u, u + 0.225, 0.08, depth - 0.02, z, z + 0.13, col); b(u + 0.02, u + 0.205, 0.1, depth - 0.05, z + 0.125, z + 0.16, (0.4, 0.38, 0.34)); u += 0.24
            else:
                while u + 0.3 < e: h = q.uniform(0.55, 0.9) * (rh - 0.03); bw = q.uniform(0.25, 0.4); r.pr = True; b(u, min(e, u + bw), 0.05, depth - 0.05, z, z + h, mute(list(q.choice(paint)), 0.6)); r.pr = False; u += bw + q.uniform(0.02, 0.15)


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
            c = tone(q); w = q.uniform(0.18, 0.34); r.pr = True
            for t in range(q.randint(1, 3)): r.box(x0 + 0.03, x0 + 0.3, y, y + w - 0.02, 0.12 + 0.13 * t, 0.12 + 0.13 * t + 0.125, c); r.box(x0 + 0.4, x0 + 0.67, y, y + w - 0.02, 0.12 + 0.13 * t, 0.12 + 0.13 * t + 0.125, c)
            if q.random() < 0.6: r.cyl(x0 + 0.35, y + w / 2, 0.64, 0.64 + q.uniform(0.2, 0.34), 0.11, tone(q), 0.14)
            else: r.box(x0 + 0.12, x0 + 0.58, y, y + w - 0.03, 0.64, 0.64 + q.uniform(0.1, 0.35), tone(q))
            y += w; r.pr = False
    # the counter with its till, brooms in a barrel
    r.box(1.35, 2.7, 1.3, 1.8, 0, 0.94, (0.4, 0.27, 0.17), wood=True); r.box(1.3, 2.75, 1.25, 1.85, 0.94, 0.98, (0.2, 0.13, 0.08), 0.35)
    r.till(2.05, 1.58, 0.98, -1); r.box(1.42, 1.62, 1.4, 1.6, 0.98, 1.2, (0.55, 0.1, 0.07))
    r.cyl(-2.35, 1.0, 0, 0.55, 0.2, (0.35, 0.24, 0.15), 0.24)
    for k in range(6):
        a = k * 1.05; r.bar3((-2.35 + 0.08 * math.cos(a), 1.0 + 0.08 * math.sin(a), 0.1), (-2.35 + 0.2 * math.cos(a), 1.0 + 0.2 * math.sin(a), 1.45), 0.026, (0.55, 0.42, 0.26))
    # two rows of tubes over the aisles, not all of them lit, and spots on what is to be sold
    for x in (-1.75, 1.55):
        for y in (1.9, 4.4): r.tube(x, y - 0.6, y + 0.6, 2.95, 26 if (x, y) != (1.55, 1.9) else 0.0, 0.45)
    for x in (-1.9, -0.6, 0.7, 1.9): r.spot(x, 4.7, 3.2, (x, 6.2, 1.3), 95, 60, arm=0.2)
    r.spot(-1.0, 1.4, 3.2, (-1.0, 3.1, 0.8), 80, 46, arm=0.2); r.spot(0.8, 1.4, 3.2, (0.8, 3.1, 0.8), 80, 46, arm=0.2); r.pendant(2.05, 1.5, 2.05, 0.11, 22)
    r.box(-0.02 - 0.98, -0.02 + -0.98 + 0.04, 2.9, 5.0, 0.64, 1.62, (0.5, 0.5, 0.48)); q2 = random.Random(5)
    for k in range(2):
        z = 1.0 + 0.36 * k; r.box(-1.33, -0.67, 2.9, 5.0, z, z + 0.02, (0.62, 0.62, 0.6)); y = 2.93
        while y < 4.85:
            w, h, c = q2.uniform(0.09, 0.2), q2.uniform(0.14, 0.31), tone(q2)
            r.pr = True
            for x in (-1.31, -0.94): r.box(x, x + 0.25, y, y + w * 0.93, z + 0.02, z + 0.02 + h, c)
            r.pr = False
            y += w
    tiles(r, (0.46, 0.45, 0.41), t=0.305); odds(r, 1, 0.5); wares(r, 0, 0, 0.08, 1.35, 3, 0.4, side=1, a0=1.95, a1=2.6)
    # seeds and cards on a turning stand, a stack of baskets, sheets of paper about offers
    for k in range(5): r.cyl(2.2, 0.95, 0.35 + 0.28 * k, 0.55 + 0.28 * k, 0.17, tone(q), 0.2, n=8)
    r.cyl(2.2, 0.95, 0, 1.75, 0.02, (0.5, 0.5, 0.5), metal=0.9)
    for k in range(6): r.box(-2.75, -2.38, 0.28, 0.72, 0.06 * k, 0.06 * k + 0.05, (0.45, 0.04, 0.03), 0.4)
    r.pr = True
    for k in range(3): side(r, 1, 0, 0.004, 1.0 + 0.45 * k, 1.36 + 0.45 * k, 1.9, 2.4, [(0.7, 0.62, 0.1), (0.75, 0.74, 0.7), (0.6, 0.08, 0.06)][k])
    r.pr = False
    return r


def r13():
    r = Room(13, 5.6, 3.6, 6.0, (0.78, 0.76, 0.72), OAK)
    for s in (-1, 1):
        r.cyl(s * 2.45, 1.6, 1.62, 1.62, 0.01, (0.1, 0.1, 0.1))
        r.box(s * 2.45 - 0.012, s * 2.45 + 0.012, 1.4, 5.2, 1.6, 1.625, (0.1, 0.1, 0.1)); y = 1.5
        g = tone(r.r, CLOTH)
        while y < 5.1:
            if r.r.random() < 0.08: g = tone(r.r, CLOTH)
            r.box(s * 2.45 - 0.22, s * 2.45 + 0.22, y, y + 0.03, 1.62 - r.r.uniform(0.7, 1.05), 1.57, [max(0.02, v * r.r.uniform(0.7, 1.3)) for v in g], 0.95); y += 0.055
    r.table(0, 2.6, 1.8, 0.9, 0.8, (0.6, 0.5, 0.38))
    for k in range(9): r.box(-0.8 + (k % 5) * 0.34, -0.52 + (k % 5) * 0.34, 2.25 + (k // 5) * 0.42, 2.6 + (k // 5) * 0.42, 0.8, 0.8 + r.r.uniform(0.05, 0.2), tone(r.r, CLOTH), 0.95)
    # nothing near the window: the items put their own dress forms there (pipeline/items_fixtures.py)
    r.box(-1.0, 1.0, 5.0, 5.5, 0, 1.0, (0.25, 0.24, 0.22)); r.frame(0, 2.2, 1.6, 1.0)
    for x in (-1.8, 0, 1.8):
        r.box(x - 0.015, x + 0.015, 0.7, 5.0, 3.42, 3.45, (0.06, 0.06, 0.06))
    for y in (1.5, 2.9, 4.3):
        for s in (-1, 1): r.spot(s * 1.8, y, 3.3, (s * 2.5, y + 0.35, 1.2), 70, 48, arm=0.12)
    r.spot(0, 1.2, 3.3, (0, 2.6, 0.8), 95, 44, arm=0.12); r.spot(-0.4, 3.4, 3.3, (-0.3, 6.0, 2.1), 75, 40, arm=0.12); r.spot(0.5, 3.4, 3.3, (0.5, 5.2, 1.0), 55, 36, arm=0.12)
    r.light(0, 3.0, 3.0, 26, 0.5); r.till(0.55, 5.2, 1.0, -1)
    r.skirting(); odds(r, 1, 0.4)
    for s in (-1, 1):
        # a shelf over the rail with folded things and boxes, a mirror by the window
        side(r, s, 0, 0.34, 1.35, 5.3, 1.86, 1.89, (0.5, 0.36, 0.2)); y = 1.4
        while y < 5.1:
            w = r.r.uniform(0.24, 0.36)
            if r.r.random() < 0.75: side(r, s, 0.03, 0.31, y, y + w, 1.89, 1.89 + r.r.uniform(0.08, 0.3), tone(r.r, CLOTH), 0.95)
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
    for x in (-1.8, -0.6, 0.6): r.pendant(x, 4.4, 2.25, 0.13, 40)
    for x in (-1.6, 0, 1.6): r.pendant(x, 1.9, 2.3, 0.15, 26)
    for x in (-1.7, -0.5, 0.7): r.spot(x, 5.0, 3.4, (x, 6.4, 1.9), 60, 50, arm=0.2)
    r.spot(1.9, 1.0, 3.4, (1.9, 1.3, 0.7), 40, 40, arm=0.2); r.till(-0.1, 4.6, 1.13, -1)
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
    for k in range(9): x = -1.5 + k * 0.38; r.add([(x, 3.74, 2.3 - 0.06 * math.sin(k * 0.37)), (x + 0.2, 3.74, 2.3 - 0.06 * math.sin(k * 0.37 + 0.2)), (x + 0.1, 3.74, 2.08)], [(0, 1, 2)], r.mat(tone(r.r)))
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
    r = Room(20, 5.6, 3.6, 7.0, (0.3, 0.095, 0.065), WALNUT, (0.3, 0.27, 0.23)); r.box(-2.8, 2.8, 6.95, 7, 0, 1.1, (0.2, 0.11, 0.06)); r.box(-2.75, -2.15, 1.0, 6.5, 0, 0.46, (0.22, 0.06, 0.05), 0.6, bevel=0.03); r.box(-2.78, -2.62, 1.0, 6.5, 0.46, 1.05, (0.22, 0.06, 0.05), 0.6, bevel=0.03)
    for k, y in enumerate((1.3, 2.6, 3.9, 5.2)):
        for x in (-1.75, 1.7) + ((0.0,) if k & 1 else ()):
            r.cloth(x, y, 0.8, 0.76, 0.48, 0.76); r.cyl(x, y, 0.02, 0.5, 0.04, (0.05, 0.05, 0.05)); r.cyl(x, y, 0, 0.025, 0.22, (0.05, 0.05, 0.05), 0.2); r.cyl(x + 0.1, y + 0.1, 0.76, 0.86, 0.03, (0.95, 0.7, 0.35), emit=6); r.cyl(x - 0.15, y - 0.1, 0.76, 0.93, 0.03, (0.6, 0.62, 0.62), 0.045, 0.1); r.cyl(x + 0.2, y - 0.15, 0.76, 0.775, 0.12, (0.85, 0.85, 0.83), rough=0.2)
            r.chair(x + 0.62, y, (0.12, 0.07, 0.04), 0.2)
    r.box(0.6, 2.6, 6.3, 6.6, 0, 1.12, (0.18, 0.1, 0.05)); rack(r, 0.6, 2.6, 1.4, 2.6, 3); r.frame(2.6, 1.9, 0.9, 0.7, side=1); r.frame(4.4, 1.9, 0.9, 0.7, side=1); r.frame(3.6, 1.9, 1.4, 0.8, side=-1); r.door(-0.6)
    for x, y in ((-1.7, 1.9), (-1.7, 4.5), (1.7, 1.9), (1.7, 4.5), (0, 3.2)): r.pendant(x, y, 2.15, 0.15, 9, (0.95, 0.75, 0.45), 12)
    # each table in its own pool, the rest is dim
    for k, y in enumerate((1.3, 2.6, 3.9, 5.2)):
        for x in (-1.75, 1.7) + ((0.0,) if k & 1 else ()): r.spot(x, y - 0.25, 3.5, (x, y, 0.76), 28, 26, e=30)
    for x in (1.1, 2.1): r.spot(x, 5.6, 3.5, (x, 6.9, 1.9), 40, 40, e=30)
    for y in (2.6, 3.6, 4.4): r.spot(-1.7 if y == 3.6 else 1.7, y, 3.5, (-2.8 if y == 3.6 else 2.8, y, 1.9), 22, 34, e=30)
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
        r.tube(-1.2, y - 0.6, y + 0.6, 2.95, 30, 0.25)
        if y < 5: r.tube(1.2, y - 0.6, y + 0.6, 2.95, 30 if y > 3 else 6, 0.25)
    r.box(-1.4, 1.4, 6.87, 6.88, 2.1, 2.5, (0.85, 0.84, 0.8), 0.5, 1.6)
    for s in (-1, 1): side(r, s, 0, 0.012, 0, 7.0, 0, 1.25, (0.2, 0.34, 0.42), 0.4)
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
        y = 1.3 + 1.2 * k; r.box(-2.6, -2.2, y - 0.5, y + 0.5, 0.8, 0.86, (0.3, 0.18, 0.1)); r.box(-2.59, -2.57, y - 0.42, y + 0.42, 1.0, 2.1, (0.7, 0.72, 0.73), 0.03, metal=1); r.box(-2.6, -2.52, y - 0.4, y + 0.4, 2.16, 2.24, (1, 1, 1), 0.4, 34)
        r.cyl(-1.4, y, 0, 0.04, 0.32, (0.6, 0.6, 0.62), metal=0.9); r.cyl(-1.4, y, 0.04, 0.45, 0.06, (0.6, 0.6, 0.62), metal=0.9); r.box(-1.7, -1.1, y - 0.28, y + 0.28, 0.45, 0.6, (0.32, 0.05, 0.04), 0.4, bevel=0.04); r.box(-1.18, -1.05, y - 0.26, y + 0.26, 0.6, 1.2, (0.32, 0.05, 0.04), 0.4, bevel=0.04)
        for d in (-0.32, 0.32): r.box(-1.65, -1.15, y + d - 0.04, y + d + 0.04, 0.72, 0.78, (0.75, 0.75, 0.75), 0.2, metal=0.9)
        for _ in range(6): x = -2.5 + r.r.uniform(0, 0.25); yy = y + r.r.uniform(-0.4, 0.4); r.cyl(x, yy, 0.86, 0.86 + r.r.uniform(0.1, 0.24), 0.025, tone(r.r))
    for k in range(4): r.chair(2.2, 1.4 + 0.7 * k, (0.1, 0.1, 0.1), 1)
    r.frame(2.0, 1.9, 0.7, 1.0, side=1); r.frame(3.4, 1.9, 0.7, 1.0, side=1); r.door(1.4); r.shelf(-1.2, 0.4, 0, 2.0, 5, 0.3, goods=True)
    for x, y in ((0.9, 1.6), (-0.3, 3.2), (1.3, 4.9)): r.pendant(x, y, 2.45, 0.17, 24)
    for k in range(4): r.spot(-0.4, 1.3 + 1.2 * k, 3.15, (-1.5, 1.3 + 1.2 * k, 0.7), 45, 36, arm=0.15)
    r.spot(1.0, 2.6, 3.15, (2.6, 2.4, 1.9), 40, 52, arm=0.15)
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
        for y in (1.6, 3.2, 4.8, 6.0): r.cyl(x, y, 3.34, 3.55, 0.05, (0.06, 0.06, 0.06)); r.light(x, y, 3.2, 1.6, 0.3)
    for s in (-1, 1):
        for y, w in ((0.75, 14), (1.8, 34), (3.6, 40), (5.5, 34)): r.spot(s * 1.7, y - 0.15, 3.4, (s * 2.8, y, 1.65), w, 40, c=(0.75, 0.75, 0.74), arm=0.15)
        r.spot(s * 1.0, 5.2, 3.4, (s * 1.2, 7.0, 1.7), 42, 40, c=(0.75, 0.75, 0.74), arm=0.15)
    r.spot(0, 1.8, 3.4, (0, 2.9, 1.2), 34, 24, arm=0.15); r.spot(0, 3.6, 3.4, (0, 4.6, 0.4), 22, 34, arm=0.15)
    odds(r, 1, 0.3); r.box(-2.8, 2.8, 0, 7.0, 0, 0.001, (0.36, 0.35, 0.33), 0.25)
    for y in (1.75, 3.5, 5.25): r.box(-2.8, 2.8, y - 0.004, y + 0.004, 0, 0.003, (0.12, 0.12, 0.11))
    for s in (-1, 1): r.frame(0.75, 1.65, 0.6, 0.75, side=s); side(r, s, 0, 0.004, 1.15, 1.25, 1.2, 1.28, (0.75, 0.74, 0.72)); side(r, s, 0, 0.02, 0, 7.0, 0, 0.12, (0.72, 0.72, 0.71))
    return r


def rack(r, x0, x1, z0, z1, rows):
    """Bottles on boards on the back wall, a strip of light over each row, glasses hanging under the lowest."""
    q = r.r; D = r.D; rh = (z1 - z0) / rows; r.box(x0, x1, D - 0.02, D, z0, z1 + 0.03, (0.1, 0.055, 0.03))
    for x in np.linspace(x0, x1, max(2, round((x1 - x0) / 0.9) + 1)): r.box(max(x0, x - 0.012), min(x1, x + 0.012), D - 0.26, D, z0, z1 + 0.03, (0.14, 0.08, 0.04))
    for k in range(rows + 1):
        z = z0 + rh * k; r.box(x0, x1, D - 0.26, D, z, z + 0.022, (0.14, 0.08, 0.04))
        if k == rows: break
        r.box(x0 + 0.03, x1 - 0.03, D - 0.05, D - 0.035, z + rh - 0.02, z + rh - 0.008, (1, 0.8, 0.5), 0.5, 4); x = x0 + 0.07; n = 0
        while x < x1 - 0.05:
            if n == 0: n, c, l, h = q.randint(2, 5), q.choice(((0.03, 0.07, 0.025), (0.02, 0.022, 0.02), (0.36, 0.17, 0.04), (0.55, 0.57, 0.55), (0.42, 0.22, 0.05), (0.08, 0.18, 0.26), (0.25, 0.03, 0.03))), tone(q), q.uniform(0.24, 0.33)
            h = min(h, rh - 0.05); y = D - 0.14; r.cyl(x, y, z + 0.022, z + h * 0.62, 0.036, c, n=10, rough=0.12); r.cyl(x, y, z + h * 0.62, z + h * 0.76, 0.036, c, 0.013, n=10, rough=0.12); r.cyl(x, y, z + h * 0.76, z + h, 0.013, l, n=8, rough=0.3); r.cyl(x, y, z + h * 0.2, z + h * 0.48, 0.0368, l, n=10, rough=0.8); x += 0.086; n -= 1
    for k in range(int((x1 - x0) / 0.11)): x = x0 + 0.07 + 0.11 * k; r.cyl(x, D - 0.14, z0 - 0.13, z0 - 0.05, 0.032, (0.6, 0.62, 0.62), 0.025, n=10, rough=0.05); r.cyl(x, D - 0.14, z0 - 0.05, z0, 0.004, (0.6, 0.62, 0.62), n=6)


def coolers(r, x0, w, n, y):
    """n glass doors of w metres from x0 on, y deep in the room: rows of bottles and cans, lit from the door frames."""
    q = r.r; r.box(x0, x0 + w * n, y, y + 0.5, 0, 0.12, (0.1, 0.1, 0.11)); r.box(x0, x0 + w * n, y, y + 0.5, 2.1, 2.34, (0.06, 0.065, 0.07)); r.box(x0, x0 + w * n, y + 0.44, y + 0.5, 0.12, 2.1, (0.5, 0.53, 0.55), 0.5, 0.35)
    for k in range(n + 1): x = x0 + w * k; r.box(x - 0.035, x + 0.035, y - 0.03, y + 0.03, 0.12, 2.1, (0.09, 0.09, 0.1), 0.3, metal=0.6); r.box(x - 0.012, x + 0.012, y + 0.03, y + 0.045, 0.2, 2.05, (0.88, 0.95, 1.0), 0.5, 14)
    for k in range(n):
        x = x0 + w * k; r.box(x + w - 0.13, x + w - 0.105, y - 0.07, y - 0.045, 0.85, 1.35, (0.6, 0.6, 0.6), 0.3, metal=0.9)
        for j in range(5):
            z = 0.18 + 0.38 * j; r.box(x + 0.04, x + w - 0.04, y + 0.06, y + 0.44, z - 0.02, z, (0.55, 0.55, 0.56)); r.box(x + 0.04, x + w - 0.04, y + 0.055, y + 0.06, z - 0.03, z + 0.012, (0.75, 0.72, 0.55)); u = x + 0.085
            while u < x + w - 0.08:
                c, l, m, tall = q.choice((tone(q), tone(q), (0.05, 0.16, 0.05), (0.3, 0.14, 0.03), (0.6, 0.62, 0.62))), tone(q), q.randint(2, 5), q.random() < 0.6
                for _ in range(m):
                    if u > x + w - 0.08: break
                    if tall: r.cyl(u, y + 0.12, z, z + 0.19, 0.035, c, n=12, rough=0.2); r.cyl(u, y + 0.12, z + 0.19, z + 0.25, 0.035, c, 0.014, n=12, rough=0.2); r.cyl(u, y + 0.12, z + 0.25, z + 0.275, 0.016, l, n=8); r.cyl(u, y + 0.12, z + 0.06, z + 0.15, 0.0358, l, n=12)
                    else: r.cyl(u, y + 0.12, z, z + 0.13, 0.034, c, n=12, rough=0.3); r.cyl(u, y + 0.12, z + 0.13, z + 0.26, 0.034, c, n=12, rough=0.3); r.cyl(u, y + 0.12, z + 0.045, z + 0.09, 0.0348, l, n=12); r.cyl(u, y + 0.12, z + 0.175, z + 0.22, 0.0348, l, n=12)
                    r.cyl(u, y + 0.2, z, z + 0.2, 0.034, [v * 0.8 for v in c], n=8); u += 0.074


def r24():  # a corner store: fruit by the window, coolers at the back
    r = Room(24, 5.6, 3.2, 6.5, (0.5, 0.49, 0.42), (0.46, 0.45, 0.42), (0.55, 0.54, 0.5))
    for k in range(5):
        x = -2.4 + 1.0 * k; r.box(x - 0.46, x + 0.46, 0.35, 1.05, 0, 0.62, (0.4, 0.26, 0.13)); c = [(0.7, 0.12, 0.05), (0.8, 0.45, 0.04), (0.3, 0.5, 0.08), (0.75, 0.65, 0.1), (0.45, 0.08, 0.1)][k]
        for n in range(110):
            u, v = r.r.uniform(-0.41, 0.41), r.r.uniform(0.05, 0.62); g = r.r.uniform(0.7, 1.2); r.ball(x + u, 0.4 + v, 0.64 + 0.24 * v + 0.05 * math.cos(u * 3.6) + r.r.uniform(-0.01, 0.015), r.r.uniform(0.036, 0.046), [c[0] * g, c[1] * g * r.r.uniform(0.8, 1.2), c[2] * g])
        r.box(x - 0.1, x + 0.1, 0.335, 0.35, 0.42, 0.58, (0.82, 0.78, 0.6))
    coolers(r, -2.7, 1.35, 4, 6.0)
    r.box(-2.75, 2.75, 6.3, 6.34, 2.42, 2.85, (0.05, 0.22, 0.16), 0.5)
    for k in range(5): r.box(-2.4 + 1.02 * k, -1.7 + 1.02 * k, 6.29, 6.3, 2.55, 2.72, (0.85, 0.8, 0.62), 0.5)
    r.shelf(0, 0, 0, 2.1, 6, 0.4, side=-1, a0=1.6, a1=5.8, goods=True, c=(0.75, 0.75, 0.73))
    for k in range(4):
        z = 0.1 + 0.34 * k; r.box(-0.9, -0.3, 2.2, 5.0, z - 0.02, z, (0.7, 0.7, 0.7)); y = 2.2
        while y < 4.9: w = r.r.uniform(0.08, 0.2); r.pr = True; r.box(-0.88, -0.32, y, y + w * 0.92, z, z + r.r.uniform(0.15, 0.29), tone(r.r)); r.pr = False; y += w
    r.box(1.4, 2.1, 1.7, 3.8, 0, 1.0, (0.3, 0.22, 0.15)); r.box(1.35, 2.15, 1.65, 3.85, 1.0, 1.04, (0.6, 0.6, 0.58)); r.shelf(0, 0, 0.9, 2.4, 5, 0.25, side=1, a0=1.6, a1=4.4, goods=True); r.till(1.75, 2.3, 1.04, -1)
    for y in (1.0, 3.0, 5.0):
        for x in (-1.6, 0.75): r.tube(x, y - 0.6, y + 0.6, 2.95, 24 if (x, y) not in ((0.75, 1.0), (-1.6, 5.0)) else 0.0, 0.25)
    for x in (-1.9, -0.4, 1.1): r.spot(x, 1.7, 3.1, (x, 0.75, 0.6), 60, 50, arm=0.1)
    r.pendant(1.75, 2.4, 2.15, 0.12, 20)
    tiles(r, (0.5, 0.49, 0.45), t=0.305); odds(r, 1, 1.3)
    side(r, -1, 0, 0.5, 0.1, 1.5, 0, 0.95, (0.12, 0.2, 0.42), 0.4); side(r, -1, 0.02, 0.48, 0.12, 1.48, 0.95, 0.99, (0.65, 0.75, 0.8), 0.1)
    r.pr = True
    for k in range(4): side(r, -1, 0, 0.004, 0.15 + 0.36 * k, 0.45 + 0.36 * k, 1.35 + 0.1 * (k & 1), 1.85 + 0.1 * (k & 1), tone(r.r))
    for k in range(7): side(r, 1, 0, 0.004, 0.12 + 0.2 * k, 0.28 + 0.2 * k, 1.25 + 0.3 * (k % 3), 1.48 + 0.3 * (k % 3), tone(r.r))
    r.pr = False
    return r


def r25():  # a bar: dark wood, a wall of bottles with light behind them
    r = Room(25, 5.6, 3.5, 7.0, (0.13, 0.09, 0.08), (0.2, 0.12, 0.07), (0.1, 0.1, 0.1)); r.box(0.9, 1.5, 1.4, 6.0, 0, 1.08, (0.16, 0.08, 0.04), 0.4); r.box(0.75, 1.6, 1.3, 6.1, 1.08, 1.14, (0.25, 0.13, 0.06), 0.15)
    r.box(2.72, 2.78, 1.6, 6.0, 1.2, 2.6, (1.0, 0.72, 0.4), 0.5, 1.6)
    for j in range(3):
        z = 1.2 + 0.45 * j; r.box(2.45, 2.75, 1.6, 6.0, z - 0.02, z, (0.12, 0.07, 0.04)); y = 1.7
        while y < 5.95:
            h = r.r.uniform(0.22, 0.34); c = r.r.choice([(0.3, 0.13, 0.03), (0.05, 0.14, 0.05), (0.5, 0.5, 0.5), (0.35, 0.05, 0.03), (0.1, 0.2, 0.3)]); r.cyl(2.58, y, z, z + h * 0.65, 0.036, c, rough=0.1, n=10); r.cyl(2.58, y, z + h * 0.65, z + h, 0.012, c, rough=0.1, n=8); y += r.r.uniform(0.085, 0.13)
    for k in range(6): y = 1.8 + 0.75 * k; r.cyl(0.4, y, 0.72, 0.78, 0.17, (0.3, 0.05, 0.04), 0.18); r.cyl(0.4, y, 0, 0.72, 0.03, (0.4, 0.4, 0.42), metal=0.9); r.cyl(0.4, y, 0, 0.02, 0.2, (0.4, 0.4, 0.42), metal=0.9)
    for y in (1.5, 3.2, 4.9): r.box(-2.75, -2.3, y - 0.6, y + 0.6, 0, 0.48, (0.25, 0.05, 0.04), 0.5, bevel=0.03); r.cyl(-1.7, y, 0.7, 0.74, 0.32, (0.25, 0.13, 0.06)); r.cyl(-1.7, y, 0, 0.7, 0.03, (0.05, 0.05, 0.05)); r.pendant(-1.7, y, 1.95, 0.12, 14, (0.95, 0.6, 0.25)); r.frame(y, 1.75, 0.6, 0.8, side=-1)
    for y in (2.2, 3.6, 5.0): r.pendant(0.6, y, 2.0, 0.11, 20, (0.95, 0.65, 0.3))      # in front of the rack with the glasses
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
                while y < y0 + 0.92: r.pr = True; r.box(x0 + 0.06 + i * 0.38, x0 + 0.37 + i * 0.38, y, y + 0.012, 0.6, 0.98 + r.r.uniform(-0.02, 0.02), tone(r.r)); r.pr = False; y += 0.03
    for k in range(8): r.frame(1.3 + 0.62 * k, 2.0 + 0.4 * (k % 2), 0.38, 0.38, side=-1)
    r.box(1.0, 2.2, 1.0, 1.6, 0, 1.0, (0.3, 0.18, 0.1)); r.box(1.2, 1.7, 1.1, 1.5, 1.0, 1.12, (0.05, 0.05, 0.05)); r.plant(2.3, 0.7, 1.4)
    for x, y in ((-1.5, 1.8), (0.0, 1.8), (-1.5, 4.2), (0.0, 4.2)): r.pendant(x, y, 2.35, 0.16, 16)
    for x in (-1.8, -0.6, 0.6, 1.8): r.spot(x, 5.0, 3.35, (x, 6.4, 1.5), 55, 56, arm=0.12)
    for y in (2.6, 4.2): r.spot(1.4, y, 3.35, (2.7, y + 0.2, 1.2), 45, 56, arm=0.12); r.spot(-0.6, y - 1.0, 3.35, (-0.8, y - 0.5, 0.8), 45, 44, arm=0.12)
    r.spot(1.6, 0.7, 3.35, (1.6, 1.3, 1.0), 40, 36, arm=0.12); r.till(1.9, 1.3, 1.0, -1)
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


def turned(r, x, y, z, prof, c, rough=0.35, emit=0.0, n=16):
    """What a potter's wheel makes: (radius, height) from the foot to the rim."""
    v = [(x + q * math.cos(2 * math.pi * k / n), y + q * math.sin(2 * math.pi * k / n), z + h) for q, h in prof for k in range(n)]
    r.add(v, [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for j in range(len(prof) - 1) for k in range(n)], r.mat(c, rough, emit), True)


def pot(r, x, y, z, h, c):
    """A vase, a jug, a bowl or a bottle."""
    a, k = h * r.r.uniform(0.28, 0.5), r.r.randrange(4)
    turned(r, x, y, z, [(a * u, h * w) for u, w in (((0.5, 0), (1, 0.35), (0.8, 0.75), (0.45, 0.92), (0.55, 1)), ((0.7, 0), (0.95, 0.2), (1, 0.6), (0.9, 1)), ((0.4, 0), (0.9, 0.18), (1.3, 0.42), (1.36, 0.45)), ((0.8, 0), (0.85, 0.55), (0.3, 0.72), (0.26, 1)))[k]], c)


def bunch(r, x, y, z, c, n=16, h=0.42, w=0.17, big=0.034):
    """Cut flowers of one kind, their stems in a bucket that ends at z: leaves and heads."""
    q = r.r; v, f, lv, lf = [], [], [], []
    for k in range(n):
        a, e = q.uniform(0, 6.28), w * math.sqrt(q.random()); px, py, pz, b = x + e * math.cos(a), y + e * math.sin(a), z + h * q.uniform(0.62, 1.0) - e * 0.4, big * q.uniform(0.75, 1.25); o = len(v)
        for i in range(5):
            t = math.pi * i / 4
            for j in range(7): u = 2 * math.pi * j / 7; v.append((px + b * math.sin(t) * math.cos(u), py + b * math.sin(t) * math.sin(u), pz + b * 0.8 * math.cos(t)))
        f += [(o + i * 7 + j, o + i * 7 + (j + 1) % 7, o + i * 7 + 7 + (j + 1) % 7, o + i * 7 + 7 + j) for i in range(4) for j in range(7)]
        for m in range(3):
            g, l, y0 = q.uniform(0, 6.28), q.uniform(0.07, 0.16), z + (pz - z) * q.uniform(0.1, 0.85); o2 = len(lv); d = (math.cos(g), math.sin(g)); bx, by = x + (px - x) * 0.8, y + (py - y) * 0.8
            lv += [(bx, by, y0), (bx + d[0] * l * 0.5 - d[1] * 0.02, by + d[1] * l * 0.5 + d[0] * 0.02, y0 + l * 0.6), (bx + d[0] * l, by + d[1] * l, y0 + l * 0.7), (bx + d[0] * l * 0.5 + d[1] * 0.02, by + d[1] * l * 0.5 - d[0] * 0.02, y0 + l * 0.6)]; lf.append((o2, o2 + 1, o2 + 2, o2 + 3))
    r.add(lv, lf, r.mat(q.choice(((0.05, 0.14, 0.04), (0.08, 0.17, 0.06), (0.1, 0.16, 0.09))), 0.6)); r.add(v, f, r.mat(c, 0.7), True)


def bucket(r, x, y, z, c, **k):
    r.cyl(x, y, z, z + 0.3, 0.1, r.r.choice(((0.42, 0.43, 0.44), (0.42, 0.43, 0.44), (0.08, 0.08, 0.09), (0.12, 0.2, 0.16))), 0.135, rough=0.35, metal=0.5); bunch(r, x, y, z + 0.28, c, **k)


BLOOMS = ((0.72, 0.03, 0.05), (0.8, 0.22, 0.32), (0.82, 0.72, 0.62), (0.82, 0.8, 0.74), (0.85, 0.55, 0.04), (0.8, 0.26, 0.03), (0.42, 0.14, 0.5), (0.62, 0.38, 0.68), (0.78, 0.45, 0.42), (0.12, 0.16, 0.5), (0.7, 0.72, 0.4))


def r28():  # a florist: buckets on steps on both sides of the window, a cooler at the back, plants on shelves and from the ceiling
    r = Room(28, 5.6, 3.6, 7.0, (0.16, 0.22, 0.17), (0.36, 0.35, 0.33)); q = r.r; at = 0
    for s in (-1, 1):
        for k in range(3):
            d0, d1, z = 0.05 + 0.42 * k, 0.47 + 0.42 * k, 0.62 - 0.27 * k
            side(r, s, d0, d1, 0.35, 3.3, max(0.0, z - 0.04), z, (0.36, 0.23, 0.12))
            for y in (0.4, 1.8, 3.2): side(r, s, d0 + 0.02, d1 - 0.02, y - 0.02, y + 0.02, 0, z - 0.04, (0.3, 0.19, 0.1))
            for j in range(8): bucket(r, s * (r.W / 2 - (d0 + d1) / 2) + q.uniform(-0.03, 0.03), 0.52 + 0.37 * j, z, BLOOMS[(at := at + q.choice((1, 1, 3))) % 11], n=q.randint(12, 22), h=q.uniform(0.34, 0.55), big=q.choice((0.022, 0.03, 0.036, 0.05)))
        # house plants on two boards above them
        for z in (1.62, 2.25):
            side(r, s, 0, 0.3, 0.4, 5.4, z - 0.03, z, (0.4, 0.27, 0.15))
            for j in range(9): r.plant(s * (r.W / 2 - 0.16), 0.65 + 0.56 * j + q.uniform(-0.08, 0.08), q.uniform(0.42, 0.62), z)
    # the counter: a roll of paper, ribbons, a bunch half wrapped, the till
    r.box(-0.75, 1.15, 3.9, 4.55, 0, 0.92, (0.55, 0.53, 0.48)); r.box(-0.8, 1.2, 3.85, 4.6, 0.92, 0.97, (0.42, 0.27, 0.14)); r.till(0.75, 4.25, 0.97); r.box(-0.65, 0.05, 4.15, 4.4, 0.97, 1.12, (0.5, 0.36, 0.2), 0.9)
    for k in range(5): r.cyl(-0.6 + 0.13 * k, 4.0, 0.97, 1.03, 0.05, BLOOMS[k * 2], n=14)
    bunch(r, 0.25, 4.1, 1.0, (0.8, 0.22, 0.32), n=20, h=0.32); bucket(r, 0, 1.55, 0.42, (0.82, 0.8, 0.74), n=26, h=0.6, w=0.24, big=0.045); r.box(-0.45, 0.45, 1.15, 1.95, 0.36, 0.42, (0.38, 0.25, 0.14))
    for x, y in ((-0.38, 1.22), (0.38, 1.22), (-0.38, 1.88), (0.38, 1.88)): r.box(x - 0.025, x + 0.025, y - 0.025, y + 0.025, 0, 0.36, (0.3, 0.2, 0.1))
    for x, y in ((-0.3, 1.35), (0.32, 1.4), (-0.28, 1.8), (0.3, 1.8)): bucket(r, x, y, 0.42, BLOOMS[(at := at + 2) % 11], n=14, h=0.34, big=0.03)
    # the cooler
    for k in range(3):
        x = -1.95 + 1.3 * k; r.box(x, x + 1.28, 6.3, 6.95, 0, 0.12, (0.1, 0.1, 0.11)); r.box(x, x + 1.28, 6.3, 6.95, 2.2, 2.4, (0.1, 0.1, 0.11)); r.box(x, x + 1.28, 6.92, 6.96, 0.12, 2.2, (0.85, 0.93, 0.98), 0.5, 1.7); r.box(x + 1.26, x + 1.32, 6.27, 6.33, 0.12, 2.2, (0.4, 0.4, 0.4), 0.3, metal=0.8)
        for z in (0.12, 1.15):
            r.box(x, x + 1.28, 6.35, 6.9, z - 0.02, z, (0.6, 0.6, 0.6))
            for j in range(4): bucket(r, x + 0.18 + 0.31 * j, 6.6, z, BLOOMS[(at := at + 3) % 11], n=16, h=0.42, big=0.034)
    for x, y, h in ((-1.35, 0.55, 0.9), (1.3, 0.5, 0.7), (-1.1, 5.2, 1.6), (1.9, 5.6, 1.9), (-2.3, 5.9, 1.7)): r.plant(x, y, h)
    for x, y, z in ((-1.3, 1.0, 2.55), (1.35, 1.3, 2.7), (0.1, 2.6, 2.6), (-1.0, 3.3, 2.75), (1.1, 4.9, 2.7)): r.cyl(x, y, z + 0.28, 3.6, 0.004, (0.2, 0.18, 0.14), n=6); r.plant(x, y, 0.62, z)
    for x, y, z in ((-0.35, 3.95, 2.25), (0.75, 3.95, 2.25)): turned(r, x, y, z, ((0.2, 0), (0.17, 0.08), (0.05, 0.16), (0.03, 0.22)), (0.05, 0.08, 0.06)); r.ball(x, y, z + 0.03, 0.06, (1, 0.95, 0.85), 40); r.cyl(x, y, z + 0.2, 3.6, 0.006, (0.05, 0.05, 0.05)); r.light(x, y, z - 0.06, 34, 0.06)
    for s in (-1, 1):
        for y in (0.7, 1.9, 3.1): r.spot(s * 1.2, y, 3.3, (s * 2.1, y, 0.7), 50, 50, arm=0.2)
        r.spot(s * 1.0, 4.6, 3.3, (s * 2.6, 4.9, 1.8), 30, 44, arm=0.2)
    r.spot(0, 0.9, 3.3, (0, 1.6, 0.7), 46, 40, arm=0.2); odds(r, 1, 5.7); tiles(r, (0.34, 0.33, 0.31), t=0.4)
    return r


def r29():  # ceramics and lamps: light wood shelves with pots, a table in the middle, a crowd of hanging lamps
    r = Room(29, 5.6, 3.6, 7.0, (0.74, 0.71, 0.65), (0.42, 0.3, 0.18)); q = r.r; glaze = ((0.75, 0.73, 0.68), (0.68, 0.62, 0.5), (0.08, 0.16, 0.24), (0.12, 0.22, 0.2), (0.45, 0.2, 0.1), (0.05, 0.05, 0.055), (0.35, 0.42, 0.42), (0.6, 0.45, 0.25), (0.1, 0.24, 0.42))
    for s in (-1, 1):
        for k in range(5):
            z = 0.42 + 0.44 * k; side(r, s, 0, 0.34, 0.4, 6.4, z - 0.035, z, (0.5, 0.36, 0.2)); y = 0.55; c = q.choice(glaze)
            while y < 6.3:
                if q.random() < 0.25: c = q.choice(glaze)
                h = q.uniform(0.09, 0.33); pot(r, s * (r.W / 2 - q.uniform(0.14, 0.2)), y, z, h, [v * q.uniform(0.9, 1.1) for v in c]); y += 0.11 + h * 0.55 + (q.uniform(0.1, 0.4) if q.random() < 0.12 else 0)
        for y in (0.4, 2.4, 4.4, 6.4): side(r, s, 0, 0.34, y - 0.02, y + 0.02, 0, 2.25, (0.46, 0.33, 0.18))
    r.table(0, 2.2, 1.3, 2.2, 0.8, (0.45, 0.3, 0.17), 0.05); r.table(0, 4.6, 1.0, 1.0, 0.55, (0.45, 0.3, 0.17), 0.05)
    for k in range(16): c = q.choice(glaze); x, y = -0.48 + 0.32 * (k % 4), 1.35 + 0.55 * (k // 4); [turned(r, x, y, 0.8 + 0.022 * j, ((0.05, 0), (0.12, 0.02), (0.125, 0.025)), c) for j in range(q.randint(2, 5))] if q.random() < 0.55 else pot(r, x, y, 0.8, q.uniform(0.14, 0.3), c)
    for x, y in ((-0.25, 4.4), (0.25, 4.75)): pot(r, x, y, 0.55, 0.55, q.choice(glaze))
    # lamps that stand: a pot for a foot and a shade that glows
    for x, y, z in ((0.45, 1.3, 0.8), (-0.45, 3.1, 0.8), (0.1, 4.55, 0.55), (-2.0, 0.75, 0.0), (2.05, 6.3, 0.9)):
        if not z: r.cyl(x, y, 0, 1.3, 0.015, (0.08, 0.07, 0.06)); z = 1.05
        else: pot(r, x, y, z, 0.26, q.choice(glaze))
        turned(r, x, y, z + 0.28, ((0.17, 0), (0.12, 0.2)), (0.95, 0.88, 0.76), 0.8, 9); r.light(x, y, z + 0.55, 12, 0.08); r.light(x, y, z + 0.24, 10, 0.08)
    r.box(1.5, 2.45, 6.05, 6.6, 0, 0.9, (0.5, 0.36, 0.2)); r.till(1.72, 6.25, 0.9)
    r.box(-1.6, 1.0, 6.7, 7.0, 0, 0.75, (0.5, 0.36, 0.2)); r.frame(-0.2, 1.75, 1.6, 1.1)
    for k in range(9): pot(r, -1.45 + 0.29 * k, 6.84, 0.75, q.uniform(0.12, 0.36), q.choice(glaze))
    for k, (x, y, z) in enumerate(((-1.35, 1.0, 2.45), (-0.75, 1.5, 2.75), (0.0, 1.2, 2.4), (0.8, 1.6, 2.7), (1.45, 1.0, 2.5), (-1.2, 2.9, 2.6), (0.1, 3.2, 2.5), (1.25, 3.0, 2.72), (-0.6, 4.6, 2.55), (0.8, 4.8, 2.6))):
        r.cyl(x, y, z, 3.6, 0.005, (0.05, 0.05, 0.05), n=6)
        if k % 3 == 0: r.pendant(x, y, z - 0.1, q.uniform(0.1, 0.19), 14, (0.95, 0.9, 0.8), 12)
        elif k % 3 == 1: turned(r, x, y, z - 0.2, ((0.2, 0), (0.18, 0.07), (0.05, 0.17), (0.03, 0.22)), q.choice(((0.5, 0.33, 0.1), (0.05, 0.05, 0.05), (0.1, 0.2, 0.18))), 0.3); r.ball(x, y, z - 0.17, 0.055, (1, 0.95, 0.85), 34); r.light(x, y, z - 0.26, 16, 0.06)
        else: turned(r, x, y, z - 0.3, ((0.05, 0), (0.17, 0.06), (0.19, 0.16), (0.13, 0.27), (0.04, 0.3)), (0.95, 0.75, 0.45), 0.5, 7); r.light(x, y, z - 0.38, 14, 0.1)
    for s in (-1, 1):
        for y in (1.4, 3.4, 5.4): r.spot(s * 1.5, y, 3.35, (s * 2.7, y, 1.3), 22, 58, arm=0.15)
    odds(r, 1, 0.2)
    return r


def r30():  # an optician: rows of glasses on boards with light behind them, a table to try them on, letters to read at the back
    r = Room(30, 5.6, 3.4, 7.0, (0.8, 0.8, 0.78), (0.5, 0.42, 0.31)); q = r.r; rims = ((0.02, 0.02, 0.022), (0.02, 0.02, 0.022), (0.16, 0.07, 0.03), (0.35, 0.22, 0.08), (0.45, 0.03, 0.04), (0.05, 0.1, 0.3), (0.5, 0.5, 0.52), (0.3, 0.42, 0.4))
    def specs(put, z, c):
        # two lenses and a bridge: seen from the street a pair is a dozen pixels wide
        for a in (-0.04, 0.04):
            put(a - 0.032, a + 0.032, z, z + 0.05, c); put(a - 0.022, a + 0.022, z + 0.009, z + 0.042, (0.55, 0.6, 0.62), 0.002)
        put(-0.012, 0.012, z + 0.03, z + 0.038, c)
    for s in (-1, 1):
        side(r, s, 0, 0.05, 0.5, 5.6, 0.75, 2.45, (0.62, 0.62, 0.6)); X = s * (r.W / 2 - 0.05); side(r, s, 0, 0.42, 0.5, 5.6, 0, 0.62, (0.78, 0.78, 0.76)); side(r, s, 0, 0.44, 0.48, 5.62, 0.62, 0.66, (0.42, 0.28, 0.15))
        for k in range(6):
            z = 0.88 + 0.26 * k; side(r, s, 0.05, 0.17, 0.52, 5.58, z - 0.012, z, (0.85, 0.87, 0.87), 0.2); side(r, s, 0.05, 0.056, 0.55, 5.55, z + 0.195, z + 0.222, (1, 1, 1), 0.5, 7)
            for j in range(26):
                if q.random() < 0.08: continue
                y, c = 0.68 + 0.19 * j, q.choice(rims)
                specs(lambda a, b, z0, z1, col, o=0.0: side(r, s, 0.12, 0.125 + o, y + a, y + b, z0, z1, col, 0.25), z + 0.01, c)
        for y in (0.5, 2.2, 3.9, 5.6): side(r, s, 0, 0.18, y - 0.025, y + 0.025, 0.66, 2.5, (0.42, 0.28, 0.15))
        for k in range(3): side(r, s, 0.1, 0.35, 0.8 + 1.7 * k, 1.1 + 1.7 * k, 0.66, 0.95, q.choice(((0.75, 0.74, 0.7), (0.2, 0.32, 0.36), (0.6, 0.12, 0.08))))
    # two tables with a mirror each
    for x, y in ((-0.75, 2.6), (0.85, 4.2)):
        r.table(x, y, 0.9, 0.65, 0.74, (0.42, 0.28, 0.15)); r.box(x - 0.17, x + 0.17, y - 0.015, y + 0.015, 0.8, 1.2, (0.05, 0.05, 0.05), 0.4); r.box(x - 0.15, x + 0.15, y - 0.02, y - 0.015, 0.82, 1.18, (0.75, 0.78, 0.8), 0.05, metal=1.0); r.chair(x, y - 0.75, (0.12, 0.13, 0.14), -1); r.chair(x, y + 0.7, (0.12, 0.13, 0.14), 1)
        for k in range(3): xx = x - 0.32 + 0.3 * k; specs(lambda a, b, z0, z1, col, o=0.0: r.box(xx + a, xx + b, y - 0.26 - o, y - 0.255, z0, z1, col, 0.25), 0.75, q.choice(rims))
    # the window: glasses on blocks of different height
    for k in range(6):
        x, h = -2.0 + 0.8 * k, (0.75, 0.95, 0.62, 0.88, 0.7, 1.0)[k]; r.box(x - 0.15, x + 0.15, 0.5, 0.8, 0, h, ((0.8, 0.8, 0.78), (0.42, 0.28, 0.15))[k % 2]); xx = x; specs(lambda a, b, z0, z1, col, o=0.0: r.box(xx + a * 1.3, xx + b * 1.3, 0.6 - o, 0.605, z0, z0 + (z1 - z0) * 1.3, col, 0.25), h + 0.005, q.choice(rims)); r.spot(x, 0.35, 3.1, (x, 0.65, h), 20, 26, (0.75, 0.75, 0.74), 0.1)
    # letters to read, on a lit box: such as look the same in a mirror, for every other shop is one
    r.box(-0.5, 0.5, 6.9, 7.0, 1.0, 2.35, (0.1, 0.1, 0.1)); r.box(-0.46, 0.46, 6.89, 6.9, 1.04, 2.31, (1, 1, 0.98), 0.5, 5)
    z = 2.22
    for row in range(7):
        h, n = 0.2 * 0.72 ** row, row + 1
        for k in range(n):
            x = (k - (n - 1) / 2) * h * 1.7
            for a, b, z0, z1 in q.choice((((-.5, -.3, 0, 1), (.3, .5, 0, 1), (-.5, .5, .4, .6)), ((-.5, .5, .8, 1), (-.1, .1, 0, 1)), ((-.5, -.3, 0, 1), (.3, .5, 0, 1), (-.5, .5, .8, 1), (-.5, .5, 0, .2)), ((-.5, -.3, 0, 1), (.3, .5, 0, 1), (-.5, .5, 0, .2)), ((-.1, .1, 0, 1),))): r.box(x + a * h * 0.9, x + b * h * 0.9, 6.885, 6.889, z - h + z0 * h, z - h + z1 * h, (0.01, 0.01, 0.01))
        z -= h * 1.45
    r.door(1.7); r.box(-2.5, -1.0, 5.9, 6.5, 0, 1.02, (0.78, 0.78, 0.76)); r.box(-2.55, -0.95, 5.85, 6.55, 1.02, 1.06, (0.42, 0.28, 0.15)); r.till(-1.4, 6.15, 1.06); r.plant(2.35, 6.4, 1.5); r.frame(-1.75, 1.75, 1.1, 0.8)
    for x, y in ((-0.75, 2.4), (0.85, 4.0), (-1.75, 6.0)): r.pendant(x, y, 2.05, 0.13, 26)
    for x, y in ((0.0, 5.6), (1.2, 2.0)): r.spot(x, y, 3.2, (x + 0.2, y + 0.3, 0), 30, 60, (0.75, 0.75, 0.74), 0.1)
    odds(r, 1, 6.1)
    return r


def r31():  # a counter with lit boards over it, booths, flags of cut paper: tacos, burgers, breakfast at any hour
    r = Room(31, 5.6, 3.4, 7.0, (0.62, 0.58, 0.46), (0.4, 0.16, 0.09), (0.62, 0.6, 0.56)); q = r.r; tiles(r, (0.42, 0.15, 0.085), (0.5, 0.42, 0.3), 0.33)
    for s in (-1, 1):
        side(r, s, 0, 0.02, 0, 7.0, 0, 1.25, (0.04, 0.27, 0.27), 0.2); side(r, s, 0, 0.035, 0, 7.0, 1.25, 1.31, (0.75, 0.72, 0.62), 0.25)
        for k in range(8): side(r, s, 0, 0.0215, 0, 7.0, 0.155 * (k + 1) - 0.003, 0.155 * (k + 1) + 0.003, (0.02, 0.12, 0.12))
        for k in range(45): side(r, s, 0, 0.0215, 0.155 * (k + 1) - 0.003, 0.155 * (k + 1) + 0.003, 0, 1.25, (0.02, 0.12, 0.12))
    # booths: benches back to back with a table between
    for s in (-1, 1):
        for k in range(3):
            y = 0.95 + 1.45 * k
            for d in (-0.55, 0.55): side(r, s, 0.03, 1.15, y + d - 0.2, y + d + 0.2, 0.12, 0.46, (0.5, 0.035, 0.03), 0.35, bevel=0.03); side(r, s, 0.03, 1.15, y + d * 1.32 - 0.05, y + d * 1.32 + 0.05, 0.4, 1.12, (0.5, 0.035, 0.03), 0.35, bevel=0.03); side(r, s, 0.03, 1.16, y + d * 1.32 - 0.055, y + d * 1.32 + 0.055, 1.12, 1.145, (0.62, 0.62, 0.62), 0.2, metal=0.9)
            # the back that stands to the window is quilted, with a kick plate under it
            if not k and d > 0:
                Y = y - 0.55 * 1.32 - 0.05; side(r, s, 0.03, 1.15, Y - 0.012, Y + 0.02, 0.0, 0.4, (0.35, 0.35, 0.35), 0.35, metal=0.8)
                for j in range(8): side(r, s, 0.035 + 0.139 * j, 0.035 + 0.139 * j + 0.133, Y - 0.028, Y + 0.02, 0.42, 1.1, ((0.5, 0.035, 0.03), (0.62, 0.58, 0.48))[j % 2], 0.3, bevel=0.022)
            side(r, s, 0.03, 1.1, y - 0.3, y + 0.3, 0.72, 0.76, (0.72, 0.7, 0.64), 0.25); X = s * (2.8 - 0.75); r.cyl(X, y, 0, 0.72, 0.035, (0.5, 0.5, 0.5), metal=0.9)
            for a in (-0.3, 0.1): r.cyl(X + s * a, y + 0.05, 0.76, 0.9, 0.022, ((0.6, 0.03, 0.02), (0.72, 0.5, 0.05))[a > 0], 0.014, n=10)
            r.box(X - 0.12 + s * 0.35, X + 0.12 + s * 0.35, y - 0.1, y + 0.1, 0.76, 0.86, (0.35, 0.35, 0.36), 0.3, metal=0.9); r.pendant(X, y, 1.95, 0.0, 26, (0.8, 0.2, 0.06), 0.0); turned(r, X, y, 1.86, ((0.21, 0), (0.17, 0.1), (0.05, 0.17), (0.03, 0.24)), (0.5, 0.05, 0.03), 0.3); r.ball(X, y, 1.9, 0.06, (1, 0.95, 0.85), 40)
        r.frame(1.65, 1.95, 0.7, 0.5, side=s); r.frame(3.1, 1.95, 0.55, 0.7, side=s)
    # the counter and what is behind it
    r.box(-1.9, 1.9, 5.0, 5.55, 0, 1.02, (0.04, 0.27, 0.27), 0.2); r.box(-1.95, 1.95, 4.92, 5.6, 1.02, 1.07, (0.6, 0.6, 0.6), 0.25, metal=0.9)
    for k in range(6): x = -1.55 + 0.62 * k; r.cyl(x, 4.55, 0.66, 0.74, 0.17, (0.5, 0.035, 0.03), rough=0.3); r.cyl(x, 4.55, 0, 0.66, 0.03, (0.6, 0.6, 0.6), metal=0.9); r.cyl(x, 4.55, 0, 0.03, 0.2, (0.6, 0.6, 0.6), metal=0.9)
    r.till(1.45, 5.25, 1.07); r.box(-1.7, -0.7, 5.05, 5.4, 1.07, 1.42, (0.6, 0.65, 0.66), 0.1, 0.4)
    for k in range(9): r.box(-1.65 + 0.11 * k, -1.57 + 0.11 * k, 5.12, 5.3, 1.09, 1.2, (0.5, 0.28, 0.08)); r.cyl(-0.4 + 0.13 * k, 5.3, 1.07, 1.2, 0.04, q.choice(PRINT), n=10)
    r.box(-2.0, 2.0, 6.92, 7.0, 0.9, 1.85, (0.62, 0.62, 0.6), 0.25, metal=0.8); r.box(-1.6, 1.6, 6.9, 6.93, 1.0, 1.7, (1, 0.93, 0.8), 0.5, 1.6)
    for k in range(5): r.box(-1.4 + 0.6 * k, -1.05 + 0.6 * k, 6.8, 6.88, 1.0, q.uniform(1.2, 1.5), (0.4, 0.4, 0.4), 0.3, metal=0.9)
    for k in range(4):
        x = -1.95 + 1.0 * k; r.box(x, x + 0.94, 6.0, 6.06, 2.15, 2.85, (0.03, 0.03, 0.03)); c = ((0.8, 0.12, 0.05), (0.85, 0.6, 0.08), (0.82, 0.8, 0.72), (0.08, 0.35, 0.3))[k]; r.box(x + 0.03, x + 0.91, 5.99, 6.0, 2.18, 2.82, c, 0.5, 1.5)
        for j in range(5): r.box(x + 0.08, x + 0.08 + q.uniform(0.3, 0.55), 5.985, 5.99, 2.24 + 0.095 * j, 2.27 + 0.095 * j, (0.04, 0.03, 0.03) if k in (1, 2) else (0.85, 0.83, 0.75), 0.5); r.box(x + 0.74, x + 0.86, 5.985, 5.99, 2.24 + 0.095 * j, 2.27 + 0.095 * j, (0.04, 0.03, 0.03) if k in (1, 2) else (0.85, 0.83, 0.75), 0.5)
    r.box(-2.05, 2.1, 5.95, 6.1, 2.85, 2.95, (0.3, 0.3, 0.3), 0.3)
    # flags on strings
    for y in (1.3, 2.7, 4.1):
        for k in range(17):
            x = -2.7 + 0.33 * k; z = 3.05 - 0.24 * math.sin(math.pi * (k + 0.5) / 17); c = ((0.75, 0.05, 0.25), (0.85, 0.5, 0.04), (0.05, 0.45, 0.25), (0.06, 0.3, 0.6), (0.5, 0.08, 0.45), (0.85, 0.75, 0.1))[k % 6]
            r.box(x, x + 0.27, y, y + 0.004, z - 0.24, z, c, 0.9); r.box(x + 0.1, x + 0.17, y - 0.002, y, z - 0.16, z - 0.08, [v * 0.3 for v in c], 0.9)
            for j in range(4): r.box(x + 0.01 + 0.068 * j, x + 0.05 + 0.068 * j, y, y + 0.004, z - 0.29, z - 0.24, c, 0.9)
    for x in (-1.2, 0, 1.2): r.spot(x, 4.0, 3.2, (x, 5.2, 1.1), 26, 50, arm=0.15)
    r.tube(0.0, 6.1, 6.7, 3.2, 14); odds(r, 1, 6.2); r.plant(-2.4, 6.4, 1.6)
    return r


def r32():  # a noodle bar: a long counter with stools, steam behind it, paper lanterns, strips with the dishes on the wall
    r = Room(32, 5.6, 3.2, 7.0, (0.07, 0.055, 0.045), (0.17, 0.16, 0.15), (0.05, 0.045, 0.04)); q = r.r; wood, pale = (0.3, 0.17, 0.08), (0.46, 0.3, 0.16)
    for k in range(46): side(r, -1, 0, 0.03, 0.02 + 0.152 * k, 0.12 + 0.152 * k, 0, 1.15, wood, 0.5)
    side(r, -1, 0, 0.05, 0, 7.0, 1.15, 1.2, pale, 0.4)
    # the counter runs into the depth on the right, the kitchen lies behind it
    r.box(0.35, 0.85, 0.9, 5.9, 0, 1.0, wood, 0.5); r.box(0.2, 0.95, 0.85, 5.95, 1.0, 1.05, pale, 0.25); r.box(0.8, 0.95, 0.85, 5.95, 1.05, 1.24, wood, 0.4)
    for k in range(32): r.box(0.335, 0.35, 0.95 + 0.155 * k, 1.05 + 0.155 * k, 0.05, 0.96, pale, 0.5)
    for k in range(7):
        y = 1.2 + 0.7 * k; r.cyl(-0.12, y, 0.62, 0.7, 0.17, (0.05, 0.05, 0.05)); r.cyl(-0.12, y, 0, 0.62, 0.025, (0.1, 0.1, 0.1), metal=0.8); r.cyl(-0.12, y, 0, 0.02, 0.19, (0.1, 0.1, 0.1), metal=0.8)
        turned(r, 0.45, y, 1.05, ((0.05, 0), (0.1, 0.05), (0.115, 0.085)), q.choice(((0.7, 0.68, 0.62), (0.05, 0.05, 0.06), (0.4, 0.04, 0.03), (0.1, 0.17, 0.3)))); r.cyl(0.66, y + 0.2, 1.05, 1.18, 0.03, (0.35, 0.05, 0.03), n=10); r.cyl(0.36, y + 0.22, 1.05, 1.15, 0.028, (0.72, 0.72, 0.68), n=12)
    r.box(2.1, 2.78, 1.0, 6.2, 0, 0.9, (0.45, 0.45, 0.45), 0.3, metal=0.9)
    for k in range(3): r.cyl(2.4, 1.7 + 1.4 * k, 0.9, 1.35, 0.24, (0.5, 0.5, 0.5), rough=0.3, metal=0.9); r.cyl(2.4, 1.7 + 1.4 * k, 1.35, 1.39, 0.25, (0.55, 0.55, 0.55), rough=0.3, metal=0.9)
    r.box(2.05, 2.8, 1.2, 5.6, 2.15, 2.55, (0.4, 0.4, 0.4), 0.3, metal=0.9); r.box(2.2, 2.6, 1.4, 5.4, 2.14, 2.15, (1, 0.95, 0.85), 0.5, 5)
    side(r, 1, 0, 0.02, 0.8, 6.4, 0.9, 2.15, (0.6, 0.62, 0.6), 0.2)
    for z in (1.55, 1.85):
        side(r, 1, 0.02, 0.2, 1.0, 6.2, z - 0.02, z, pale)
        y = 1.05
        while y < 6.1: h = q.uniform(0.1, 0.24); r.cyl(2.68, y, z, z + h, 0.04, q.choice(((0.7, 0.68, 0.62), (0.08, 0.2, 0.12), (0.35, 0.2, 0.08), (0.5, 0.05, 0.03), (0.6, 0.6, 0.58))), q.choice((0.015, 0.035, 0.045)), n=12); y += 0.1
    # small tables on the left
    for k in range(4):
        y = 1.1 + 1.35 * k; r.box(-2.7, -1.95, y - 0.3, y + 0.3, 0.7, 0.74, pale, 0.3); r.box(-2.36, -2.3, y - 0.03, y + 0.03, 0, 0.7, (0.05, 0.05, 0.05)); r.chair(-2.3, y - 0.52, wood, -0.9); r.chair(-2.3, y + 0.52, wood, 0.9); r.cyl(-2.6, y, 0.74, 0.86, 0.03, (0.35, 0.05, 0.03), n=10); turned(r, -2.2, y + 0.08, 0.74, ((0.05, 0), (0.1, 0.05), (0.115, 0.085)), (0.7, 0.68, 0.62))
    # the dishes, one to a strip of paper, brushed from the top down, the price in red below
    side(r, -1, 0, 0.02, 0.4, 6.4, 2.3, 2.325, pale)
    y = 0.5
    while y < 6.2:
        w, h = q.uniform(0.14, 0.2), q.choice((0.62, 0.72, 0.72, 0.86)); paper = q.choice(((0.74, 0.7, 0.56), (0.74, 0.7, 0.56), (0.78, 0.76, 0.7), (0.72, 0.6, 0.34))); side(r, -1, 0, 0.006, y, y + w, 2.3 - h, 2.31, paper, 0.9); X = -r.W / 2 + 0.009
        g = w * 0.7; z = 2.27; m = y + w / 2
        while z - g > 2.3 - h + 0.13:
            pt = lambda u, v: (X, m + (u - 0.5) * g + q.uniform(-0.004, 0.004), z - (1 - v) * g + q.uniform(-0.004, 0.004))
            for u0, v0, u1, v1 in q.choice((((0.05, 0.8, 0.95, 0.85), (0.5, 1, 0.48, 0.05), (0.48, 0.6, 0.05, 0.1), (0.52, 0.6, 0.95, 0.1)), ((0.1, 0.95, 0.9, 0.95), (0.1, 0.95, 0.1, 0.1), (0.9, 0.95, 0.9, 0.1), (0.1, 0.52, 0.9, 0.52), (0.1, 0.1, 0.9, 0.1)), ((0.2, 1, 0.1, 0.55), (0.1, 0.7, 0.95, 0.72), (0.55, 0.95, 0.5, 0.02), (0.15, 0.35, 0.9, 0.36)), ((0.05, 0.9, 0.9, 0.92), (0.3, 0.9, 0.25, 0.05), (0.7, 0.9, 0.75, 0.05), (0.05, 0.5, 0.95, 0.48), (0.5, 0.45, 0.5, 0.1)), ((0.1, 0.8, 0.35, 0.65), (0.05, 0.4, 0.3, 0.05), (0.45, 0.9, 0.95, 0.92), (0.7, 0.92, 0.65, 0.05), (0.45, 0.45, 0.95, 0.5)))):
                r.bar3(pt(u0, v0), pt(u1, v1), q.uniform(0.012, 0.019), (0.025, 0.02, 0.02))
            z -= g * 1.18
        for k in range(3): r.bar3((X, m - 0.035 + 0.035 * k, 2.3 - h + 0.03), (X, m - 0.03 + 0.035 * k, 2.3 - h + 0.085), 0.012, (0.5, 0.03, 0.02))
        y += w + q.uniform(0.05, 0.12)
    # a curtain before the back room, beams, lanterns
    r.box(-1.6, -0.4, 6.95, 7.0, 0, 2.1, (0.5, 0.36, 0.2), 0.5, 0.5); r.box(-1.75, -0.25, 6.86, 6.9, 2.05, 2.12, wood)
    for k in range(4): r.box(-1.62 + 0.31 * k, -1.33 + 0.31 * k, 6.87, 6.88, 1.25, 2.05, (0.03, 0.05, 0.16), 0.9); r.cyl(-1.475 + 0.31 * k, 6.865, 1.62, 1.625, 0.09, (0.7, 0.7, 0.66), n=20)
    for k in range(9): r.box(-2.8, 2.8, 0.4 + 0.8 * k, 0.52 + 0.8 * k, 2.98, 3.2, wood)
    for k, (x, y) in enumerate(((-0.25, 1.1), (0.75, 2.6), (-0.25, 4.1), (0.75, 5.6))):      # none hides another one, or it could not be seen from the side
        c, z = (0.95, 0.16, 0.05) if k % 2 == 0 else (0.95, 0.8, 0.52), 2.3
        turned(r, x, y, z, ((0.09, 0), (0.17, 0.06), (0.19, 0.17), (0.17, 0.28), (0.09, 0.34)), c, 0.6, 5); r.cyl(x, y, z - 0.02, z, 0.09, (0.02, 0.02, 0.02)); r.cyl(x, y, z + 0.34, z + 0.36, 0.09, (0.02, 0.02, 0.02))
        r.cyl(x, y, z + 0.36, 3.2, 0.004, (0.05, 0.05, 0.05), n=6); r.light(x, y, z - 0.2, 20, 0.15)
    for k in range(4): r.pendant(-2.3, 1.1 + 1.35 * k, 1.85, 0.11, 9, (0.95, 0.75, 0.45), 9)
    for y in (2.0, 3.6, 5.2): r.spot(1.2, y, 2.95, (2.4, y, 0.9), 30, 60)
    r.box(-0.2, 0.9, 6.5, 6.9, 0, 1.0, wood); rack(r, 0.0, 1.7, 1.2, 2.3, 3); r.till(0.45, 6.6, 1.0); odds(r, 1, 0.4)
    return r


def r33():  # an apothecary: cabinets with drawers, jars and boxes above them, a ladder on a rail
    r = Room(33, 5.6, 3.6, 7.0, (0.36, 0.42, 0.36), OAK, (0.7, 0.68, 0.62)); q = r.r; dark, brass = (0.2, 0.105, 0.05), (0.62, 0.42, 0.14)
    def wall(at, a0, a1):
        """A cabinet from a0 to a1; at(u0, u1, d0, d1, z0, z1, c, ...) puts a box on that wall."""
        at(a0, a1, 0, 0.5, 0.1, 0.95, dark, 0.4); at(a0, a1, 0, 0.46, 0, 0.1, (0.05, 0.03, 0.02)); at(a0, a1, 0, 0.53, 0.95, 0.99, [v * 1.5 for v in dark], 0.3); at(a0, a1, 0, 0.36, 2.72, 2.86, dark, 0.4)
        n = max(1, round((a1 - a0) / 0.3)); w = (a1 - a0) / n
        for k in range(n):
            for j in range(4): u = a0 + w * k; at(u + 0.012, u + w - 0.012, 0.5, 0.515, 0.13 + 0.2 * j, 0.31 + 0.2 * j, [v * q.uniform(1.0, 1.5) for v in dark], 0.35); at(u + w / 2 - 0.045, u + w / 2 + 0.045, 0.515, 0.522, 0.23 + 0.2 * j, 0.275 + 0.2 * j, (0.72, 0.69, 0.58)); at(u + w / 2 - 0.012, u + w / 2 + 0.012, 0.515, 0.54, 0.18 + 0.2 * j, 0.2 + 0.2 * j, brass, 0.3, metal=0.9)
        m = max(1, round((a1 - a0) / 1.1)); W = (a1 - a0) / m
        for k in range(m + 1): u = a0 + W * k; at(max(a0, u - 0.025), min(a1, u + 0.025), 0, 0.32, 0.99, 2.72, dark, 0.4)
        for j in range(5):
            z = 0.99 + 0.345 * j; at(a0, a1, 0, 0.3, z - 0.02, z, [v * 1.3 for v in dark]) if j else None; u = a0 + 0.06; kind = 0
            while u < a1 - 0.1:
                if q.random() < 0.16: kind = q.randrange(3)
                if kind == 0: w2, h, c = 0.11, 0.2, q.choice(((0.24, 0.11, 0.03), (0.24, 0.11, 0.03), (0.6, 0.62, 0.58), (0.05, 0.12, 0.25))); at(u, u + 0.09, 0.14, 0.23, z, z + h, c, 0.12); at(u + 0.012, u + 0.078, 0.23, 0.233, z + 0.05, z + 0.13, (0.75, 0.72, 0.6)); at(u + 0.015, u + 0.075, 0.155, 0.215, z + h, z + h + 0.035, brass if q.random() < 0.3 else (0.05, 0.04, 0.03))
                elif kind == 1: w2, h, c = q.uniform(0.08, 0.14), q.uniform(0.12, 0.24), tone(q); r.pr = True; at(u, u + w2 - 0.008, 0.05, 0.24, z, z + h, c); r.pr = False; at(u + 0.012, u + w2 - 0.02, 0.24, 0.242, z + h * 0.35, z + h * 0.7, tone(q))
                else: w2, h = 0.13, 0.16; at(u, u + 0.12, 0.1, 0.22, z, z + h, (0.74, 0.73, 0.69), 0.25); at(u + 0.03, u + 0.09, 0.22, 0.222, z + 0.05, z + 0.1, (0.1, 0.2, 0.3))
                u += w2
    wall(lambda u0, u1, d0, d1, z0, z1, c, *a, **k: r.box(u0, u1, 7.0 - d1, 7.0 - d0, z0, z1, c, *a, **k), -2.3, 2.3)
    for s in (-1, 1): wall(lambda u0, u1, d0, d1, z0, z1, c, *a, s=s, **k: side(r, s, d0, d1, u0, u1, z0, z1, c, *a, **k), 1.0, 6.3)
    # a counter with a brass rail, scales and a till, two tables with baskets
    r.box(-1.2, 1.2, 4.3, 4.9, 0, 0.98, dark, 0.35); r.box(-1.27, 1.27, 4.22, 4.98, 0.98, 1.03, (0.62, 0.6, 0.56), 0.15); r.till(0.8, 4.6, 1.03); r.cyl(-0.5, 4.6, 1.03, 1.45, 0.02, brass, metal=0.9); r.box(-0.8, -0.2, 4.59, 4.61, 1.43, 1.45, brass, 0.3, metal=0.9)
    for x in (-0.76, -0.24): r.cyl(x, 4.6, 1.2, 1.22, 0.11, brass, 0.12, metal=0.9); r.cyl(x, 4.6, 1.22, 1.44, 0.003, brass, n=6)
    for x, y in ((-0.85, 1.9), (0.9, 2.3)):
        r.table(x, y, 1.0, 1.0, 0.78, OAK)
        for i in range(3):
            for j in range(3): X, Y = x - 0.32 + 0.32 * i, y - 0.32 + 0.32 * j; c = tone(q); h = q.uniform(0.08, 0.26); r.pr = True; r.box(X - 0.12, X + 0.12, Y - 0.12, Y + 0.12, 0.78, 0.78 + h, c) if q.random() < 0.5 else r.cyl(X, Y, 0.78, 0.78 + h, 0.1, c, 0.12, n=16); r.pr = False
    r.bar3((-2.0, 5.2, 0), (-2.42, 5.2, 2.7), 0.04, OAK); r.bar3((-2.0, 5.6, 0), (-2.42, 5.6, 2.7), 0.04, OAK); side(r, -1, 0.36, 0.4, 1.0, 6.3, 2.68, 2.71, brass, 0.3, metal=0.9)
    for k in range(8): z = 0.32 * (k + 1); X = -2.0 - 0.42 * z / 2.7; r.box(X - 0.02, X + 0.02, 5.2, 5.6, z - 0.015, z + 0.015, OAK)
    for x, y in ((-1.1, 1.6), (1.1, 1.6), (-0.8, 4.4), (0.8, 4.4), (0, 3.0)): r.pendant(x, y, 2.45, 0.16, 34, (0.95, 0.9, 0.78), 12)
    for s in (-1, 1):
        for y in (1.8, 3.4, 5.2): r.spot(s * 1.4, y, 3.4, (s * 2.6, y, 1.7), 18, 62, arm=0.12)
    for x in (-1.2, 0, 1.2): r.spot(x, 5.4, 3.4, (x, 6.8, 1.8), 16, 56, arm=0.12)
    r.plant(-1.6, 0.5, 0.9); odds(r, 1, 0.4)
    return r


def r34():  # a bakery: a long glass counter with lamps in it, loaves on boards behind it
    r = Room(34, 5.6, 3.5, 6.5, (0.7, 0.62, 0.52), (0.5, 0.47, 0.42), (0.76, 0.75, 0.72)); q = r.r; tiles(r, (0.6, 0.58, 0.54), (0.09, 0.13, 0.13), 0.24); crust = ((0.42, 0.2, 0.07), (0.52, 0.29, 0.11), (0.34, 0.15, 0.05), (0.62, 0.42, 0.2), (0.7, 0.55, 0.33)); sweet = ((0.75, 0.3, 0.36), (0.16, 0.07, 0.035), (0.8, 0.76, 0.66), (0.72, 0.55, 0.12), (0.5, 0.06, 0.08), (0.38, 0.52, 0.3), (0.55, 0.32, 0.13))
    # white tiles on the back wall, boards with bread
    r.box(-2.8, 2.8, 6.48, 6.5, 0.9, 2.3, (0.76, 0.76, 0.73), 0.15)
    for k in range(9): r.box(-2.8, 2.8, 6.478, 6.48, 0.9 + 0.155 * k, 0.905 + 0.155 * k, (0.45, 0.45, 0.43))
    for k in range(36): r.box(-2.8 + 0.155 * k, -2.795 + 0.155 * k, 6.478, 6.48, 0.9, 2.3, (0.45, 0.45, 0.43))
    for z in (1.15, 1.55, 1.95):
        r.box(-2.5, 1.0, 6.14, 6.48, z - 0.03, z, (0.42, 0.27, 0.14)); x = -2.4; r.box(-2.5, 1.0, 6.44, 6.47, z + 0.33, z + 0.345, (1, 0.95, 0.85), 0.5, 5)
        while x < 0.85:
            w = q.uniform(0.09, 0.16); c = q.choice(crust); n = q.randint(2, 5)
            for _ in range(n):
                if x + w < 0.95: r.ball(x + w, 6.3, z + w * 0.55, w * 0.95, [v * q.uniform(0.85, 1.15) for v in c], sz=0.62)
                x += w * 1.9
            x += 0.06
    r.box(1.3, 2.6, 6.44, 6.48, 1.35, 2.75, (0.025, 0.03, 0.028))
    for k in range(9): r.box(1.4, 1.4 + q.uniform(0.4, 0.75), 6.43, 6.44, 1.45 + 0.135 * k, 1.48 + 0.135 * k, (0.75, 0.74, 0.68)); r.box(2.3, 2.5, 6.43, 6.44, 1.45 + 0.135 * k, 1.48 + 0.135 * k, (0.75, 0.74, 0.68))
    # the counter
    r.box(-2.4, 1.6, 3.7, 4.5, 0, 0.42, (0.16, 0.33, 0.3), 0.35); r.box(-2.4, 1.6, 4.45, 4.5, 0.42, 1.25, (0.6, 0.6, 0.58), 0.3); r.box(-2.42, 1.62, 3.68, 4.5, 1.25, 1.29, (0.66, 0.65, 0.62), 0.1)
    for x in (-2.4, -1.4, -0.4, 0.6, 1.58): r.box(x, x + 0.02, 3.7, 4.45, 0.42, 1.25, (0.5, 0.5, 0.5), 0.3, metal=0.9)
    for j, z in enumerate((0.44, 0.72, 0.98)):
        d = 3.75 + 0.08 * j; r.box(-2.38, 1.58, d, 4.45, z - 0.012, z, (0.7, 0.72, 0.72), 0.15); r.box(-2.38, 1.58, 3.74, 3.76, z + 0.235, z + 0.25, (1, 0.96, 0.88), 0.5, 11); x = -2.3
        while x < 1.45:
            k, c, n = q.randrange(4), q.choice(sweet), q.randint(3, 6); r.box(x - 0.03, x + 0.13 * n, d + 0.02, 4.4, z, z + 0.008, (0.78, 0.77, 0.74)); r.box(x + 0.02, x + 0.12, 3.735, 3.74, z + 0.01, z + 0.06, (0.8, 0.79, 0.75))
            for i in range(n):
                if x > 1.45: break
                for y in (d + 0.1, d + 0.28, d + 0.46):
                    g = [v * q.uniform(0.85, 1.15) for v in c]
                    if k == 0: r.cyl(x + 0.05, y, z, z + 0.07, 0.045, (0.55, 0.35, 0.17), 0.055, n=12); r.ball(x + 0.05, y, z + 0.085, 0.05, g, sz=0.7)
                    elif k == 1: r.box(x + 0.005, x + 0.1, y - 0.07, y + 0.07, z, z + 0.05, (0.6, 0.42, 0.2)); r.box(x + 0.005, x + 0.1, y - 0.07, y + 0.07, z + 0.05, z + 0.085, g)
                    elif k == 2: r.ball(x + 0.05, y, z + 0.035, 0.058, q.choice(crust), sz=0.62)
                    else: r.cyl(x + 0.05, y, z, z + 0.045, 0.055, g, n=14); r.cyl(x + 0.05, y, z + 0.045, z + 0.05, 0.02, [v * 0.4 for v in g], n=10)
                x += 0.125
            x += 0.09
    for x, c in ((-1.6, (0.78, 0.74, 0.66)), (-0.9, (0.75, 0.4, 0.44)), (0.1, (0.2, 0.09, 0.045))): r.cyl(x, 4.05, 1.29, 1.33, 0.03, (0.75, 0.75, 0.73)); r.cyl(x, 4.05, 1.33, 1.35, 0.17, (0.78, 0.78, 0.76)); r.cyl(x, 4.05, 1.35, 1.5, 0.14, c); [r.ball(x + 0.1 * math.cos(a), 4.05 + 0.1 * math.sin(a), 1.51, 0.022, (0.6, 0.04, 0.06)) for a in np.linspace(0, 5.6, 9)]
    r.till(1.2, 4.2, 1.29); r.box(1.75, 2.75, 3.75, 4.4, 0, 0.98, (0.42, 0.27, 0.14)); r.box(1.9, 2.5, 3.9, 4.35, 0.98, 1.45, (0.55, 0.55, 0.56), 0.25, metal=0.9)
    # two small tables, a bench, lamps like bells
    for x, y in ((-2.0, 1.3), (-2.0, 2.5), (1.9, 1.5)): r.cyl(x, y, 0.71, 0.74, 0.3, (0.7, 0.69, 0.66), rough=0.15); r.cyl(x, y, 0, 0.71, 0.025, (0.05, 0.05, 0.05)); r.cyl(x, y, 0, 0.02, 0.18, (0.05, 0.05, 0.05)); r.chair(x + 0.52, y, (0.16, 0.33, 0.3), -0.9); r.cyl(x - 0.05, y + 0.08, 0.74, 0.82, 0.035, (0.75, 0.75, 0.73), 0.042)
    side(r, -1, 0, 0.42, 0.7, 3.1, 0.38, 0.45, (0.42, 0.27, 0.14)); side(r, -1, 0, 0.05, 0.7, 3.1, 0.45, 0.95, (0.42, 0.27, 0.14))
    for y in (1.1, 1.9, 2.7): r.frame(y, 1.75, 0.5, 0.65, side=-1)
    r.frame(1.8, 1.8, 0.9, 1.1, side=1)
    for x in (-2.0, -1.2, -0.4, 0.4, 1.2): turned(r, x, 4.0, 2.2, ((0.17, 0), (0.15, 0.06), (0.06, 0.15), (0.025, 0.24)), (0.16, 0.33, 0.3), 0.3); r.ball(x, 4.0, 2.24, 0.055, (1, 0.95, 0.85), 40); r.cyl(x, 4.0, 2.42, 3.5, 0.005, (0.05, 0.05, 0.05), n=6); r.light(x, 4.0, 2.12, 26, 0.06)
    for x in (-2.0, 1.9): r.pendant(x, 1.8, 2.35, 0.16, 26)
    for x in (-1.8, -0.6, 0.6, 1.9): r.spot(x, 5.0, 3.3, (x, 6.4, 1.6), 18, 56, arm=0.12)
    r.plant(2.4, 0.6, 1.2); odds(r, 1, 3.0)
    return r


def r35():  # wine and spirits: walls of bottles, cases stacked on the floor
    r = Room(35, 5.6, 3.2, 6.5, (0.55, 0.5, 0.4), (0.3, 0.27, 0.23), (0.6, 0.59, 0.55)); q = r.r; tiles(r, (0.34, 0.3, 0.25), t=0.305); wood = (0.33, 0.2, 0.1)
    glass = ((0.03, 0.07, 0.025), (0.03, 0.07, 0.025), (0.02, 0.022, 0.02), (0.4, 0.2, 0.05), (0.45, 0.26, 0.08), (0.62, 0.64, 0.62), (0.08, 0.2, 0.3), (0.25, 0.03, 0.03))
    def wall(at, bottle, a0, a1, z1=2.45, rows=6):
        rh = (z1 - 0.12) / rows; at(a0, a1, 0, 0.02, 0, z1, [v * 0.5 for v in wood]); at(a0, a1, 0, 0.34, z1, z1 + 0.05, wood)
        for u in np.linspace(a0, a1, max(2, round((a1 - a0) / 1.0) + 1)): at(max(a0, u - 0.015), min(a1, u + 0.015), 0, 0.34, 0, z1, wood)
        for k in range(rows):
            z = 0.12 + rh * k; at(a0, a1, 0, 0.34, z - 0.02, z, wood); at(a0, a1, 0.34, 0.345, z - 0.045, z, (0.72, 0.7, 0.62)); at(a0, a1, 0.3, 0.315, z + rh - 0.035, z + rh - 0.022, (1, 0.9, 0.75), 0.5, 3); u = a0 + 0.06; n = 0
            while u < a1 - 0.05:
                if n == 0: n, c, l, big = q.randint(3, 9), q.choice(glass), tone(q), q.uniform(0.85, 1.05)
                bottle(u, 0.27, z, min(rh - 0.05, 0.31 * big), c, l); u += 0.082; n -= 1
    def bot(x, y, z, h, c, l, face):
        r.cyl(x, y, z, z + h * 0.62, 0.035, c, n=10, rough=0.12); r.cyl(x, y, z + h * 0.62, z + h * 0.76, 0.035, c, 0.013, n=10, rough=0.12); r.cyl(x, y, z + h * 0.76, z + h, 0.013, l, n=8, rough=0.3); r.cyl(x, y, z + h * 0.16, z + h * 0.48, 0.0358, l, n=10, rough=0.8)
    wall(lambda u0, u1, d0, d1, z0, z1, c, *a, **k: r.box(u0, u1, 6.5 - d1, 6.5 - d0, z0, z1, c, *a, **k), lambda u, d, z, h, c, l: bot(u, 6.5 - d, z, h, c, l, 0), -2.4, 1.2)
    for s, a0, a1 in ((-1, 0.8, 6.1), (1, 3.2, 6.1)): wall(lambda u0, u1, d0, d1, z0, z1, c, *a, s=s, **k: side(r, s, d0, d1, u0, u1, z0, z1, c, *a, **k), lambda u, d, z, h, c, l, s=s: bot(s * (2.8 - d), u, z, h, c, l, s), a0, a1)
    coolers(r, 1.3, 0.72, 2, 5.95)
    # the counter on the right by the door, small bottles behind it
    r.box(1.5, 2.1, 0.9, 2.9, 0, 1.02, wood, 0.4); r.box(1.44, 2.16, 0.85, 2.95, 1.02, 1.06, (0.12, 0.11, 0.1), 0.15); r.till(1.8, 1.4, 1.06); r.box(1.6, 2.0, 2.2, 2.7, 1.06, 1.3, (0.6, 0.62, 0.62), 0.1); wares(r, 0, 0, 0.9, 2.2, 4, 0.22, side=1, a0=0.7, a1=3.0)
    # cases, some of them open, with bottles in them
    for x, y, n in ((-0.8, 1.6, 3), (-0.3, 1.6, 2), (-0.8, 2.05, 2), (0.0, 3.4, 4), (0.5, 3.4, 2), (0.0, 3.85, 3), (-1.0, 4.4, 2)):
        for k in range(n): c = q.choice(((0.42, 0.29, 0.17), (0.42, 0.29, 0.17), (0.62, 0.58, 0.5), (0.5, 0.36, 0.2))); r.pr = True; r.box(x - 0.2, x + 0.2, y - 0.17, y + 0.17, 0.3 * k, 0.3 * k + 0.29, [v * q.uniform(0.85, 1.1) for v in c], 0.9); r.pr = False; r.box(x - 0.12, x + 0.12, y - 0.162, y - 0.16, 0.3 * k + 0.08, 0.3 * k + 0.2, tone(q), 0.9)
        c, l = q.choice(glass), tone(q); [bot(x - 0.12 + 0.08 * i, y - 0.08 + 0.09 * j, 0.3 * n - 0.06, 0.3, c, l, 0) for i in range(4) for j in range(3)]
    r.cyl(0.7, 1.9, 0, 0.85, 0.29, wood, 0.29); r.cyl(0.7, 1.9, 0.4, 0.46, 0.31, (0.1, 0.1, 0.1), metal=0.8); r.cyl(0.7, 1.9, 0.85, 0.88, 0.33, wood)
    for k in range(9): a = 0.7 * k; bot(0.7 + 0.2 * math.cos(a), 1.9 + 0.2 * math.sin(a), 0.88, 0.31, glass[k % 3], tone(q), 0)
    for x, y in ((-1.3, 1.6), (-1.3, 3.4), (-1.3, 5.2), (0.6, 1.8), (0.6, 3.6)): r.tube(x, y - 0.5, y + 0.5, 3.0, 9, 0.15)
    for x, y, z in ((-0.6, 1.7, 0.6), (0.2, 3.5, 0.9), (0.7, 1.9, 1.0)): r.spot(x, y - 0.8, 3.0, (x, y, z), 26, 40, arm=0.1)
    for x in (-1.6, -0.4, 0.8): r.spot(x, 5.0, 3.0, (x, 6.3, 1.3), 18, 60, arm=0.1)
    r.pendant(1.8, 1.9, 2.1, 0.13, 22); odds(r, 1, 0.3)
    return r


# ---- halls behind the doors of offices, hotels and old blocks of flats

def lift(r, x, c, frame, w=1.0, h=2.15, side_=None, lit=(1.0, 0.72, 0.4)):
    """Doors of a lift in the back wall: two leaves, a frame, an arrow and a button that glow."""
    D = r.D; r.box(x - w / 2 - 0.09, x + w / 2 + 0.09, D - 0.05, D, 0, h + 0.09, frame, 0.3, metal=0.9)
    for s in (-1, 1): r.box(x + (0.004 if s > 0 else -w / 2), x + (w / 2 if s > 0 else -0.004), D - 0.055, D - 0.045, 0.01, h, c, 0.28, metal=0.9)
    r.box(x - 0.07, x + 0.07, D - 0.06, D, h + 0.16, h + 0.24, (0.03, 0.03, 0.03), 0.3); r.box(x - 0.03, x + 0.03, D - 0.064, D - 0.06, h + 0.18, h + 0.22, lit, 0.5, 5)
    r.box(x + w / 2 + 0.16, x + w / 2 + 0.24, D - 0.02, D, 1.0, 1.18, frame, 0.3, metal=0.9); r.ball(x + w / 2 + 0.2, D - 0.022, 1.13, 0.012, lit, 5)


def armchair(r, x, y, c, turn=1, legs=(0.12, 0.07, 0.04)):
    """An easy chair that looks along the hall (turn 1: away from the window, -1: towards it)."""
    b = lambda x0, x1, y0, y1, z0, z1, bv=0.05: r.box(x + x0, x + x1, y + min(turn * y0, turn * y1), y + max(turn * y0, turn * y1), z0, z1, c, 0.85, bevel=bv)
    b(-0.3, 0.3, -0.3, 0.38, 0.18, 0.44); b(-0.38, 0.38, -0.42, -0.24, 0.18, 0.88); b(-0.4, -0.28, -0.4, 0.36, 0.18, 0.62, 0.04); b(0.28, 0.4, -0.4, 0.36, 0.18, 0.62, 0.04)
    for sx in (-1, 1):
        for sy in (-1, 1): r.cyl(x + sx * 0.32, y + sy * 0.32, 0, 0.18, 0.015, legs, 0.022)


def urn(r, x, y, z, h, c, top=None):
    """A large vase with branches in it."""
    turned(r, x, y, z, [(0.42 * h * u, h * v) for u, v in ((0.55, 0), (0.6, 0.05), (0.45, 0.1), (0.95, 0.5), (1.0, 0.7), (0.62, 0.92), (0.72, 1.0))], c, 0.2)
    q = r.r; v, f = [], []
    for k in range(26):
        a, e = k * 2.4, q.uniform(0.5, 1.45); a_ = r.leaf((x, y, z + h * 0.95), (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)), h * q.uniform(0.9, 1.7), 0.05, q.uniform(0.1, 0.5), 3, 0.4, 0.3); n = len(v); v += a_[0]; f += [tuple(n + i for i in g) for g in a_[1]]
    r.add(v, f, r.mat(top or (0.06, 0.14, 0.05), 0.5), True)


def r36():  # an old block of flats or a hotel: marble to the height of a hand rail, a chessboard on the floor, brass boxes for the post, two lifts, a palm
    r = Room(36, 5.0, 3.8, 7.0, (0.66, 0.58, 0.42), (0.5, 0.47, 0.42), (0.78, 0.74, 0.64)); W, D, H = r.W, r.D, r.H; brass, stone, dark = (0.62, 0.42, 0.16), (0.68, 0.64, 0.56), (0.07, 0.075, 0.07)
    tiles(r, (0.62, 0.59, 0.52), (0.06, 0.065, 0.06), 0.4)
    for s in (-1, 1):
        for k in range(7): c = [v * (0.92 + 0.05 * ((k * 5 + (s > 0) * 3) % 4)) for v in stone]; side(r, s, 0, 0.03, k * 1.0 + 0.004, k * 1.0 + 0.996, 0.18, 1.28, c, 0.18)
        side(r, s, 0, 0.045, 0, D, 0, 0.18, dark, 0.15); side(r, s, 0, 0.055, 0, D, 1.28, 1.35, dark, 0.15)
        for y in (0.5, 2.6, 4.7): side(r, s, 0, 0.02, y, y + 1.75, 1.55, 3.0, (0.6, 0.52, 0.36)); side(r, s, 0, 0.03, y + 0.05, y + 1.7, 1.6, 2.95, (0.72, 0.64, 0.48))
        side(r, s, 0, 0.1, 0, D, H - 0.2, H - 0.1, (0.74, 0.7, 0.6)); side(r, s, 0, 0.2, 0, D, H - 0.1, H, (0.8, 0.76, 0.66))
    r.box(-W / 2, W / 2, D - 0.03, D, 0.18, 2.6, stone, 0.18); r.box(-W / 2, W / 2, D - 0.045, D, 0, 0.18, dark, 0.15); r.box(-W / 2, W / 2, D - 0.06, D, 2.6, 2.68, dark, 0.15); r.box(-W / 2, W / 2, D - 0.2, D, H - 0.1, H, (0.8, 0.76, 0.66))
    for x in (-1.0, 0.55): lift(r, x, brass, dark)
    r.cyl(-0.22, D - 0.06, 2.95, 2.955, 0.2, brass, n=32, metal=0.9)
    # a clock over the lifts
    o = r.cyl; ring = [(-0.22 + 0.24 * math.cos(a * math.pi / 16), D - 0.05, 3.1 + 0.24 * math.sin(a * math.pi / 16)) for a in range(32)]; r.add(ring, [tuple(range(32))], r.mat((0.9, 0.87, 0.78), 0.4, 0.5)); r.box(-0.227, -0.213, D - 0.06, D - 0.054, 3.1, 3.29, (0.03, 0.03, 0.03)); r.box(-0.22, -0.09, D - 0.06, D - 0.054, 3.093, 3.107, (0.03, 0.03, 0.03))
    # beams under the ceiling, three lamps of glass between them
    for y in (1.6, 3.4, 5.2): r.box(-W / 2, W / 2, y - 0.14, y + 0.14, H - 0.22, H, (0.76, 0.71, 0.6))
    for y in (0.75, 2.5, 4.3, 6.1): r.rose(0, y, 0.3); r.cyl(0, y, H - 0.62, H, 0.012, brass, metal=0.9); turned(r, 0, y, H - 0.92, ((0.03, 0), (0.19, 0.08), (0.24, 0.2), (0.2, 0.31), (0.04, 0.33)), (1, 0.9, 0.72), 0.4, 6); r.light(0, y, H - 1.05, 62, 0.14)
    # boxes for the post, a shelf below them
    side(r, -1, 0, 0.09, 3.3, 5.1, 0.95, 1.95, [v * 0.8 for v in brass], 0.3, metal=0.9)
    for a in range(9):
        for b in range(5): side(r, -1, 0.09, 0.098, 3.33 + 0.194 * a, 3.33 + 0.194 * a + 0.18, 0.98 + 0.19 * b, 0.98 + 0.19 * b + 0.175, brass, 0.25, metal=0.9); side(r, -1, 0.098, 0.103, 3.38 + 0.194 * a, 3.38 + 0.194 * a + 0.08, 1.1 + 0.19 * b, 1.12 + 0.19 * b, (0.05, 0.05, 0.05)); side(r, -1, 0.098, 0.106, 3.47 + 0.194 * a, 3.48 + 0.194 * a, 1.03 + 0.19 * b, 1.045 + 0.19 * b, (0.1, 0.1, 0.1))
    side(r, -1, 0, 0.3, 3.25, 5.15, 0.82, 0.86, dark, 0.15)
    # a table with lamp and mirror opposite, two chairs, a rug, the palm
    X = W / 2 - 0.24; r.box(X - 0.22, X + 0.2, 3.3, 4.7, 0.78, 0.82, WALNUT, 0.25)
    for y in (3.36, 4.64):
        for x in (X - 0.17, X + 0.15): r.cyl(x, y, 0, 0.78, 0.018, WALNUT, 0.03)
    r.lamp(X, 3.55, floor=False, base=0.82, p=0); r.emit = [(a, b, "ceil") for a, b, _ in r.emit]; r.lit = [(a, b, "ceil") for a, b, _ in r.lit]; r.light(X, 3.55, 1.5, 14, 0.1); r.light(X, 3.55, 1.0, 10, 0.1)
    urn(r, X, 4.35, 0.82, 0.34, (0.1, 0.16, 0.3)); side(r, 1, 0.03, 0.06, 3.35, 4.65, 1.5, 2.75, brass, 0.3, metal=0.9); side(r, 1, 0.06, 0.066, 3.42, 4.58, 1.57, 2.68, (0.75, 0.78, 0.78), 0.03, metal=1.0)
    r.box(-0.95, 0.95, 1.7, 5.0, 0.006, 0.02, (0.25, 0.04, 0.04), 0.95); r.box(-0.85, 0.85, 1.8, 4.9, 0.02, 0.022, (0.42, 0.28, 0.12), 0.95); r.box(-0.8, 0.8, 1.85, 4.85, 0.022, 0.024, (0.28, 0.05, 0.045), 0.95)
    for k in range(7): r.box(-0.16, 0.16, 2.05 + 0.41 * k, 2.25 + 0.41 * k, 0.024, 0.026, (0.45, 0.32, 0.15), 0.95)
    armchair(r, X - 0.3, 2.45, (0.2, 0.06, 0.05)); armchair(r, X - 0.3, 5.55, (0.2, 0.06, 0.05), -1); r.plant(-1.95, 2.35, 1.9); r.plant(-1.95, 6.2, 1.6); r.cyl(1.95, 1.62, 0, 0.55, 0.13, brass, metal=0.9)
    for s in (-1, 1): wall_lamp(r, s, 2.45 if s < 0 else 5.6, 2.1, 10)
    return r


def r37():  # an office building: a counter of stone with a screen, gates of glass, steel lifts, lines of light in a dark ceiling, one large painting
    r = Room(37, 5.0, 3.8, 7.0, (0.6, 0.6, 0.58), (0.45, 0.44, 0.42), (0.12, 0.12, 0.12)); W, D, H = r.W, r.D, r.H; steel, q = (0.55, 0.56, 0.57), r.r
    tiles(r, (0.5, 0.49, 0.47), t=0.8, joint=(0.25, 0.25, 0.24))
    for k in range(9): side(r, -1, 0, 0.03, k * 0.8 + 0.003, k * 0.8 + 0.797, 0, H, [v * q.uniform(0.94, 1.05) for v in (0.34, 0.33, 0.32)], 0.25)
    # slats of oak on the right wall
    for k in range(64): side(r, 1, 0, 0.05, 0.05 + 0.108 * k, 0.05 + 0.108 * k + 0.07, 0, H, [v * q.uniform(0.85, 1.15) for v in (0.36, 0.22, 0.11)], 0.5)
    r.box(-W / 2, W / 2, D - 0.04, D, 0, H, (0.5, 0.49, 0.47), 0.2)
    for x in (-1.55, -0.2, 1.15): lift(r, x, steel, (0.3, 0.3, 0.31), 1.05, 2.3, lit=(0.8, 0.9, 1.0))
    r.box(-W / 2, W / 2, D - 0.05, D, 2.62, 2.66, (1, 1, 1), 0.5, 4)
    # lines of light
    for k, x in enumerate((-1.9, -0.95, 0.0, 0.95, 1.9)): r.box(x - 0.09, x + 0.09, 0.2, D - 0.2, H - 0.1, H - 0.04, (0.05, 0.05, 0.05)); r.box(x - 0.035, x + 0.035, 0.25, D - 0.25, H - 0.105, H - 0.1, (1, 1, 1), 0.5, 26)
    # the counter
    r.box(-2.3, -0.65, 3.0, 3.75, 0, 1.08, (0.62, 0.6, 0.56), 0.15); r.box(-2.36, -0.59, 2.93, 3.3, 1.08, 1.14, (0.1, 0.1, 0.1), 0.12); r.box(-2.2, -0.75, 2.985, 3.0, 0.1, 0.16, (1, 0.9, 0.75), 0.5, 6)
    r.box(-2.27, -0.68, 2.988, 3.0, 0.22, 1.05, (0.04, 0.035, 0.03), 0.6)
    for k in range(12): r.box(-2.24 + 0.128 * k, -2.24 + 0.128 * k + 0.09, 2.975, 3.0, 0.24, 1.02, (0.3, 0.18, 0.09), 0.4)
    r.box(-1.75, -1.25, 3.42, 3.45, 1.12, 1.45, (0.03, 0.03, 0.035), 0.3); r.box(-1.52, -1.48, 3.44, 3.47, 1.0, 1.2, (0.05, 0.05, 0.05)); r.box(-1.1, -0.95, 3.05, 3.2, 1.14, 1.17, (0.7, 0.7, 0.7), 0.3); urn(r, -2.05, 3.1, 1.14, 0.24, (0.75, 0.74, 0.7), (0.1, 0.2, 0.06))
    # gates before the lifts
    for x in (-0.35, 0.55, 1.45, 2.3):
        r.box(x - 0.09, x + 0.09, 4.45, 5.65, 0, 0.95, steel, 0.3, metal=0.9, bevel=0.02); r.box(x - 0.092, x + 0.092, 4.44, 5.66, 0.95, 0.98, (0.04, 0.04, 0.045), 0.15); r.box(x - 0.03, x + 0.03, 4.52, 4.62, 0.98, 0.985, (0.2, 0.9, 0.4), 0.5, 3)
        if x < 2: r.box(x + 0.09, x + 0.43, 5.04, 5.055, 0.25, 1.35, (0.55, 0.66, 0.66), 0.05); r.box(x + 0.47, x + 0.81, 5.04, 5.055, 0.25, 1.35, (0.55, 0.66, 0.66), 0.05)
    # the painting, chairs and a low table under it
    X = -W / 2 + 0.03; r.box(X, X + 0.05, 0.75, 2.65, 1.25, 2.75, (0.8, 0.79, 0.75))
    for k in range(34):
        y, z, l, h = q.uniform(0.78, 2.3), q.uniform(1.28, 2.6), q.uniform(0.12, 0.6), q.uniform(0.03, 0.2); r.box(X + 0.05, X + 0.051 + 0.0003 * k, y, min(2.62, y + l), z, min(2.72, z + h), q.choice(((0.08, 0.2, 0.32), (0.75, 0.32, 0.08), (0.12, 0.13, 0.14), (0.7, 0.66, 0.55), (0.3, 0.45, 0.5), (0.8, 0.6, 0.2))))
    for y in (1.2, 2.2): r.spot(-1.2, y, H - 0.12, (-2.45, y, 2.0), 20, 50)
    armchair(r, 1.75, 1.75, (0.13, 0.15, 0.17)); armchair(r, 1.75, 3.45, (0.13, 0.15, 0.17), -1); r.cyl(1.75, 2.6, 0.36, 0.39, 0.34, (0.6, 0.58, 0.54), n=32, rough=0.15); r.cyl(1.75, 2.6, 0, 0.36, 0.03, (0.1, 0.1, 0.1)); r.cyl(1.75, 2.6, 0, 0.015, 0.2, (0.1, 0.1, 0.1))
    for k in range(3): r.box(1.6 + 0.012 * k, 1.82 + 0.012 * k, 2.52 + 0.01 * k, 2.8 + 0.01 * k, 0.39 + 0.012 * k, 0.4 + 0.012 * k, tone(q))
    r.box(2.0, 2.42, 0.6, 1.02, 0, 0.5, (0.14, 0.14, 0.14), 0.5); r.plant(2.2, 0.8, 1.9, 0.24); r.box(0.75, 2.3, 4.0, 4.03, 0, 0.0, (0, 0, 0)) if False else None
    r.box(-0.95, 0.95, 0.35, 1.9, 0.006, 0.02, (0.06, 0.06, 0.065), 0.95)
    return r


def r38():  # new flats: a wall of boards with light along it, a bench, parcels in a rack, a cloud of small lamps, a bicycle somebody has left
    r = Room(38, 5.0, 3.6, 7.0, (0.72, 0.7, 0.66), (0.42, 0.29, 0.17), (0.8, 0.79, 0.77)); W, D, H = r.W, r.D, r.H; q = r.r; oak, green = (0.44, 0.29, 0.15), (0.1, 0.2, 0.17)
    for k in range(47): side(r, -1, 0, 0.035, 0.04 + 0.148 * k, 0.04 + 0.148 * k + 0.14, 0.1, 2.75, [v * q.uniform(0.82, 1.12) for v in oak], 0.45)
    side(r, -1, 0, 0.07, 0, D, 2.75, 2.8, oak, 0.4); side(r, -1, 0.035, 0.06, 0.1, D - 0.1, 2.8, 2.815, (1, 0.93, 0.8), 0.5, 9); side(r, -1, 0, 0.04, 0, D, 0, 0.1, (0.05, 0.05, 0.05))
    r.box(-W / 2, W / 2, D - 0.02, D, 0, H, green, 0.6); lift(r, 1.2, (0.42, 0.42, 0.42), (0.08, 0.08, 0.08), 1.0, 2.2); r.door(-1.55, c=(0.12, 0.22, 0.19)); r.box(-1.7, -1.4, D - 0.03, D, 2.35, 2.5, (0.2, 0.9, 0.4), 0.5, 2.5)
    r.frame(-0.2, 1.75, 1.15, 0.9)
    # the bench and its cushions
    side(r, -1, 0.02, 0.52, 1.5, 4.0, 0.36, 0.44, oak, 0.4); side(r, -1, 0.1, 0.44, 1.6, 1.68, 0, 0.36, (0.05, 0.05, 0.05)); side(r, -1, 0.1, 0.44, 3.82, 3.9, 0, 0.36, (0.05, 0.05, 0.05)); side(r, -1, 0.04, 0.5, 1.52, 3.98, 0.44, 0.52, (0.3, 0.28, 0.24), 0.95, bevel=0.03)
    for y, c in ((1.75, (0.55, 0.25, 0.08)), (2.2, (0.7, 0.67, 0.6)), (3.55, (0.1, 0.22, 0.24))): side(r, -1, 0.06, 0.2, y - 0.21, y + 0.21, 0.52, 0.92, c, 0.95, bevel=0.05)
    # the rack for parcels
    for z in (0.08, 0.55, 1.02, 1.49, 1.96): side(r, 1, 0.02, 0.5, 3.4, 5.6, z - 0.03, z, (0.06, 0.06, 0.06), 0.4)
    for y in (3.4, 4.5, 5.57): side(r, 1, 0.02, 0.05, y, y + 0.03, 0, 2.0, (0.06, 0.06, 0.06)); side(r, 1, 0.47, 0.5, y, y + 0.03, 0, 2.0, (0.06, 0.06, 0.06))
    for z in (0.08, 0.55, 1.02, 1.49):
        y = 3.5
        while y < 5.4:
            w, h, d = q.uniform(0.18, 0.5), q.uniform(0.1, 0.36), q.uniform(0.22, 0.4)
            if q.random() < 0.82 and y + w < 5.52: c = q.choice(((0.46, 0.31, 0.18), (0.46, 0.31, 0.18), (0.5, 0.35, 0.21), (0.78, 0.77, 0.74), (0.12, 0.14, 0.2))); side(r, 1, 0.06, 0.06 + d, y, y + w, z, z + h, c, 0.85); side(r, 1, 0.06, 0.0605 + d, y + w * 0.44, y + w * 0.56, z, z + h + 0.001, [v * 1.25 for v in c], 0.4); side(r, 1, 0.06, 0.061 + d, y + 0.02, y + min(0.14, w * 0.5), z + h * 0.45, z + h * 0.85, (0.82, 0.81, 0.78))
            y += w + 0.03
    # a small desk with a screen, somebody's coffee
    r.box(0.55, 1.95, 2.5, 3.0, 0, 1.0, oak, 0.4); r.box(0.5, 2.0, 2.45, 3.05, 1.0, 1.05, (0.78, 0.77, 0.74), 0.15); r.box(1.0, 1.5, 2.8, 2.825, 1.12, 1.44, (0.03, 0.03, 0.035), 0.3); r.box(1.23, 1.27, 2.82, 2.85, 1.05, 1.2, (0.05, 0.05, 0.05)); r.cyl(0.75, 2.65, 1.05, 1.15, 0.035, (0.8, 0.79, 0.75), 0.042); r.plant(1.8, 2.72, 0.55, 1.05)
    # lamps of different height
    for k, (x, y, z) in enumerate(((-0.55, 1.2, 2.5), (-0.15, 1.65, 2.8), (0.3, 1.15, 2.35), (0.05, 2.2, 2.6), (-0.6, 2.35, 2.75), (-0.3, 3.0, 2.45), (0.35, 2.75, 2.85), (-0.75, 4.2, 2.6), (0.1, 4.4, 2.75), (-0.35, 5.2, 2.5))): r.pendant(x, y, z, 0.085 + 0.02 * (k % 3), 17, (1, 0.93, 0.8), 16)
    for x, y in ((1.6, 1.2), (1.6, 4.4), (-1.7, 5.6)): r.spot(x, y, H - 0.02, (x + 0.2, y + 0.2, 0), 26, 62, (0.75, 0.75, 0.74))
    r.box(-0.85, 1.1, 0.7, 3.4, 0.006, 0.018, (0.5, 0.46, 0.38), 0.95)
    for k in range(9): r.box(-0.85, 1.1, 0.95 + 0.27 * k, 1.0 + 0.27 * k, 0.018, 0.019, (0.25, 0.22, 0.18), 0.95)
    r.box(-2.35, -1.9, 0.7, 1.15, 0, 0.42, (0.7, 0.68, 0.63), 0.6); r.plant(-2.12, 0.92, 2.0, 0.16); r.plant(-2.05, 4.75, 1.4)
    # the bicycle leans on the right wall
    for y in (1.35, 2.35 - 0.0):
        X = W / 2 - 0.2; n = 28; ring = lambda a, rr: [(X + a, y + rr * math.cos(2 * math.pi * k / n), 0.34 + rr * math.sin(2 * math.pi * k / n)) for k in range(n)]; v = ring(-0.015, 0.33) + ring(0.015, 0.33) + ring(0.015, 0.3) + ring(-0.015, 0.3); r.add(v, [(m * n + k, m * n + (k + 1) % n, ((m + 1) % 4) * n + (k + 1) % n, ((m + 1) % 4) * n + k) for m in range(4) for k in range(n)], r.mat((0.03, 0.03, 0.03), 0.6), True)
        for k in range(9): a = k * math.pi / 9; r.bar3((X, y + 0.3 * math.cos(a), 0.34 + 0.3 * math.sin(a)), (X + 0.001, y - 0.3 * math.cos(a), 0.34 - 0.3 * math.sin(a)), 0.004, (0.5, 0.5, 0.5))
    X = W / 2 - 0.2; col = (0.12, 0.3, 0.32)
    for a, b, w in (((X, 1.35, 0.34), (X + 0.001, 1.8, 0.3), 0.016), ((X, 1.35, 0.34), (X + 0.001, 1.68, 0.78), 0.016), ((X, 1.8, 0.3), (X + 0.001, 1.66, 0.86), 0.03), ((X, 1.8, 0.3), (X + 0.001, 2.2, 0.8), 0.034), ((X, 1.68, 0.78), (X + 0.001, 2.18, 0.84), 0.03), ((X, 2.35, 0.34), (X + 0.001, 2.16, 0.92), 0.024)): r.bar3(a, b, w, col)
    r.box(X - 0.06, X + 0.06, 1.52, 1.78, 0.86, 0.91, (0.05, 0.04, 0.035), 0.6, bevel=0.02); r.box(X - 0.27, X + 0.08, 2.14, 2.17, 0.95, 0.975, (0.05, 0.05, 0.05)); r.cyl(X, 1.8, 0.29, 0.31, 0.09, (0.3, 0.3, 0.3), metal=0.8)
    return r


for i in ONLY or range(39):
    globals()[f"r{i}"]().render()

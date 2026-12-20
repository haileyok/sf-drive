"""Things people put behind their windows: 36 objects on 4 sheets of 3 x 3, colour in even light with an alpha channel.

  blender -b -P blender/facades/sill.py -- <outdir>      then   python blender/facades/pack_rooms.py <outdir>

A cell is 0.5 m wide and high; things stand 0.02 m above its lower edge, the last three of sheet 3 hang from its upper edge.
"""
import math
import random
import sys

import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1]
C = 0.5
R = random.Random(7)
mats = {}


def mat(c, rough=0.6, metal=0.0, glass=False):
    k = (*[round(v, 3) for v in c], rough, metal, glass)
    if k not in mats:
        m = bpy.data.materials.new("m"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
        if glass: b.inputs["Alpha"].default_value = 0.72; b.inputs["Roughness"].default_value = 0.1
        mats[k] = m
    return mats[k]


def add(v, f, m, smooth=False):
    me = bpy.data.meshes.new("o"); me.from_pydata([tuple(map(float, p)) for p in v], [], f); me.update()
    o = bpy.data.objects.new("o", me); bpy.context.scene.collection.objects.link(o); me.materials.append(m)
    if smooth:
        for p in me.polygons: p.use_smooth = True
    return o


class Cell:
    def __init__(self, i): self.x, self.z = (i % 3 + 0.5) * C, (i // 3) * C + 0.02

    def turn(self, prof, c, x=0, y=0, z=0, n=32, rough=0.5, **k):
        """Turned body from (radius, height) pairs."""
        v = [(self.x + x + r * math.cos(2 * math.pi * a / n), y + r * math.sin(2 * math.pi * a / n), self.z + z + h) for r, h in prof for a in range(n)]
        f = [(j * n + a, j * n + (a + 1) % n, (j + 1) * n + (a + 1) % n, (j + 1) * n + a) for j in range(len(prof) - 1) for a in range(n)]
        add(v, f + [tuple(range(n))[::-1], tuple(range((len(prof) - 1) * n, len(prof) * n))], mat(c, rough, **k), True)

    def box(self, x0, x1, z0, z1, c, y0=-0.06, y1=0.06, rough=0.7, tilt=0.0, bevel=0.0, **k):
        cs, sn, cx = math.cos(tilt), math.sin(tilt), (x0 + x1) / 2
        v = [(self.x + cx + (x - cx) * cs + (z - z0) * sn, y, self.z + z0 + (z - z0) * cs - (x - cx) * sn) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        o = add(v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat(c, rough, **k))
        if bevel: b = o.modifiers.new("b", "BEVEL"); b.width = bevel; b.segments = 3

    def ball(self, x, z, r, c, y=0.0, s=(1, 1, 1), rot=0.0, rough=0.6):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(self.x + x, y, self.z + z), rotation=(0, rot, 0), segments=24, ring_count=14)
        o = bpy.context.object; o.scale = s; o.data.materials.append(mat(c, rough))
        for p in o.data.polygons: p.use_smooth = True

    def blade(self, x, z, az, el, l, w, c, bend=0.5, y=0.0, n=6, tip=0.05):
        """Leaf that rises at `el` and bends down along its length."""
        v, f, px, py, pz, e = [], [], self.x + x, y, self.z + z, el
        for j in range(n + 1):
            t = j / n; q = w * (math.sin(math.pi * min(1, t * 0.8 + 0.18)) if tip < 0.5 else 1 - t * 0.6)
            v += [(px - math.sin(az) * q, py + math.cos(az) * q, pz), (px, py, pz - q * 0.35), (px + math.sin(az) * q, py - math.cos(az) * q, pz)]
            px += math.cos(az) * math.cos(e) * l / n; py += math.sin(az) * math.cos(e) * l / n; pz += math.sin(e) * l / n; e -= bend / n * 2
            if j: b = 3 * j; f += [(b - 3, b - 2, b + 1, b), (b - 2, b - 1, b + 2, b + 1)]
        add(v, f, mat(c, 0.45), True)

    def pot(self, r=0.07, h=0.12, c=(0.42, 0.2, 0.12), x=0):
        self.turn([(r * 0.72, 0), (r * 0.95, h * 0.8), (r * 1.08, h * 0.8), (r * 1.1, h), (r * 0.98, h), (r * 0.95, h * 0.88)], c, x, rough=0.85)

    def books(self, x0, x1, hmax=0.26, lean=False):
        x = x0
        while x < x1:
            w, h = R.uniform(0.015, 0.04), R.uniform(0.17, hmax); g = R.uniform(0.05, 0.6); c = [min(0.8, max(0.03, g * R.uniform(0.6, 1.4))) for _ in range(3)]
            self.box(x, x + w * 0.95, 0, h, c, -0.08, 0.05); x += w
        if lean: self.box(x + 0.005, x + 0.03, 0, 0.23, (0.35, 0.12, 0.1), -0.08, 0.05, tilt=0.35)


G1, G2, G3, SAGE = (0.06, 0.13, 0.03), (0.1, 0.19, 0.05), (0.03, 0.08, 0.025), (0.2, 0.27, 0.18)
CLAY, WHITE, GLAZE, INK = (0.42, 0.2, 0.12), (0.72, 0.7, 0.66), (0.1, 0.2, 0.3), (0.03, 0.03, 0.035)


def pothos(c):
    c.pot(c=WHITE)
    for k in range(46):
        a, l = R.uniform(0, 6.28), R.uniform(0.05, 0.16); c.blade(0.05 * math.cos(a), 0.11 + R.uniform(0, 0.08), a, R.uniform(0.1, 1.3), l, 0.022, R.choice([G1, G2, G2]), 1.3, 0.05 * math.sin(a))


def succulents(c):
    for x, q in ((-0.13, CLAY), (0.02, WHITE), (0.15, (0.3, 0.32, 0.33))):
        c.pot(0.045, 0.07, q, x)
        for j in range(3):
            for k in range(9): c.blade(x, 0.07 + j * 0.008, k * 0.7 + j * 0.35, 0.25 + j * 0.45, 0.05, 0.012, SAGE if x < 0 else G2, -0.3)


def snake(c):
    c.pot(0.075, 0.13, (0.2, 0.22, 0.24))
    for k in range(13): c.blade(R.uniform(-0.04, 0.04), 0.12, R.uniform(0, 6.28), R.uniform(1.25, 1.52), R.uniform(0.2, 0.33), 0.018, R.choice([G1, G3, (0.16, 0.2, 0.06)]), 0.05, R.uniform(-0.03, 0.03))


def spider(c):
    c.pot(0.07, 0.11, GLAZE)
    for k in range(60): c.blade(0, 0.11, R.uniform(0, 6.28), R.uniform(0.6, 1.45), R.uniform(0.16, 0.3), 0.006, R.choice([G2, (0.3, 0.36, 0.17)]), 1.6, n=9)


def tulips(c):
    c.turn([(0.035, 0), (0.05, 0.05), (0.035, 0.13), (0.045, 0.17)], (0.5, 0.6, 0.62), glass=True)
    q = R.choice([(0.6, 0.1, 0.08), (0.7, 0.45, 0.08), (0.6, 0.3, 0.36)])
    for k in range(9):
        a, e, l = R.uniform(0, 6.28), R.uniform(1.0, 1.45), R.uniform(0.2, 0.27); c.blade(0, 0.12, a, e, l, 0.004, G2, 0.3)
        c.ball(math.cos(a) * math.cos(e - 0.1) * l, 0.12 + math.sin(e - 0.1) * l, 0.018, q, math.sin(a) * math.cos(e) * l, (1, 1, 1.5)); c.blade(0, 0.13, a + 0.5, e - 0.3, l * 0.8, 0.012, G2, 0.5)


def pampas(c):
    c.turn([(0.045, 0), (0.075, 0.07), (0.05, 0.16), (0.022, 0.2), (0.03, 0.22)], (0.55, 0.5, 0.43), rough=0.9)
    for k in range(8):
        a, e = R.uniform(0, 6.28), R.uniform(1.2, 1.5); c.blade(0, 0.2, a, e, 0.12, 0.002, (0.4, 0.32, 0.2), 0.1)
        for j in range(14): c.blade(math.cos(a) * math.cos(e) * 0.1, 0.3 + 0.009 * j, a + R.uniform(-1, 1), R.uniform(0.7, 1.4), 0.055, 0.003, (0.55, 0.45, 0.32), 0.8)


def orchid(c):
    c.pot(0.05, 0.1, WHITE)
    for a in (0, 2.0, 3.4, 5): c.blade(0, 0.1, a, 0.5, 0.15, 0.025, G1, 1.1)
    for s in (-1, 1):
        for j in range(12): t = j / 11; c.ball(s * (0.02 + 0.12 * t * t), 0.1 + 0.27 * math.sin(t * 1.75), 0.004, G2)
        for j in range(5): t = 0.55 + j * 0.11; x, z = s * (0.02 + 0.12 * t * t), 0.1 + 0.27 * math.sin(t * 1.75); [c.ball(x + 0.014 * math.cos(q), z + 0.014 * math.sin(q), 0.012, (0.75, 0.6, 0.68), -0.02, (1, 0.3, 1)) for q in np.arange(5) * 1.256]


def cactus(c):
    c.pot(0.06, 0.09, CLAY, -0.05); c.pot(0.05, 0.07, WHITE, 0.12)
    c.ball(-0.05, 0.19, 0.045, G1, s=(1, 1, 2.4)); c.ball(0.005, 0.2, 0.022, G1, s=(1, 1, 1.9), rot=0.4); c.ball(-0.1, 0.16, 0.02, G1, s=(1, 1, 1.6), rot=-0.5); c.ball(0.12, 0.11, 0.05, G3, s=(1, 1, 0.85))


def herbs(c):
    c.box(-0.21, 0.21, 0, 0.1, (0.3, 0.2, 0.12), -0.06, 0.06)
    for x, q, l in ((-0.14, G2, 0.12), (0, SAGE, 0.18), (0.14, G1, 0.13)):
        for k in range(40): c.blade(x + R.uniform(-0.05, 0.05), 0.09 + R.uniform(0, 0.05), R.uniform(0, 6.28), R.uniform(0.4, 1.5), R.uniform(0.5, 1) * l, 0.009, q, 0.7, R.uniform(-0.04, 0.04))


def cat(c, q=(0.1, 0.09, 0.085)):
    c.ball(0, 0.11, 0.085, q, s=(0.95, 0.9, 1.25)); c.ball(0.0, 0.2, 0.06, q, s=(0.9, 0.9, 1.3)); c.ball(0.01, 0.285, 0.052, q, -0.02, (1, 0.95, 0.9))
    for s in (-1, 1): c.turn([(0.02, 0), (0.001, 0.045)], q, 0.01 + s * 0.03, -0.015, 0.315, 8); c.ball(s * 0.035, 0.025, 0.028, q, -0.07, (0.8, 1.2, 0.9))
    for j in range(12): c.ball(0.08 + 0.012 * j - 0.0012 * j * j, 0.02 + 0.0012 * j * j * 0.6, 0.016, q, 0.03)


def loaf(c):
    q = (0.5, 0.3, 0.14); c.ball(0, 0.075, 0.085, q, s=(1.75, 0.9, 0.9)); c.ball(-0.14, 0.12, 0.052, q, -0.01); c.ball(-0.15, 0.1, 0.026, (0.7, 0.66, 0.6), -0.045)
    for s in (-1, 1): c.turn([(0.02, 0), (0.001, 0.042)], q, -0.14 + s * 0.03, -0.005, 0.152, 8)
    for j in range(14): c.ball(0.13 + 0.03 * math.sin(j * 0.2), 0.02, 0.014, q, 0.02 - j * 0.008)


def lampf(c, q=(0.68, 0.62, 0.5)):
    c.turn([(0.06, 0), (0.06, 0.012), (0.02, 0.03), (0.045, 0.09), (0.02, 0.17), (0.008, 0.2), (0.008, 0.26)], GLAZE, rough=0.2); c.turn([(0.12, 0.25), (0.08, 0.41)], q, rough=0.9)


def candles(c):
    for x, h, q in ((-0.14, 0.3, 0.012), (-0.05, 0.36, 0.012), (0.07, 0.16, 0.035), (0.16, 0.1, 0.038)):
        if q < 0.02: c.turn([(0.035, 0), (0.035, 0.008), (0.007, 0.02), (0.01, h - 0.18), (0.018, h - 0.17)], (0.5, 0.36, 0.12), x, metal=1.0, rough=0.3); c.turn([(q, h - 0.17), (q * 0.9, h)], (0.72, 0.68, 0.58), x)
        else: c.turn([(q, 0), (q, h)], (0.7, 0.65, 0.54), x)


def bottles(c):
    for x, q in ((-0.18, (0.05, 0.16, 0.07)), (-0.09, (0.3, 0.12, 0.03)), (0.0, (0.06, 0.16, 0.36)), (0.09, (0.4, 0.46, 0.46)), (0.18, (0.06, 0.2, 0.1))):
        r, h = R.uniform(0.026, 0.038), R.uniform(0.14, 0.2); c.turn([(r, 0), (r, h), (0.012, h + 0.05), (0.012, h + 0.1), (0.014, h + 0.1)], q, x, glass=True)


def tea(c):
    c.turn([(0.05, 0), (0.085, 0.06), (0.06, 0.12), (0.02, 0.135), (0.012, 0.155)], GLAZE, -0.08, rough=0.2); c.blade(0.0, 0.06, 0, 0.7, 0.07, 0.01, GLAZE, -0.6, tip=1); c.turn([(0.03, 0), (0.038, 0.085)], WHITE, 0.09); c.turn([(0.03, 0), (0.038, 0.085)], (0.5, 0.2, 0.12), 0.18)


def frames(c):
    c.box(-0.19, -0.01, 0, 0.25, (0.25, 0.16, 0.09), 0, 0.02); c.box(-0.17, -0.03, 0.02, 0.23, (0.12, 0.11, 0.1), -0.004, 0.0); c.box(0.02, 0.17, 0, 0.19, (0.6, 0.58, 0.52), -0.03, -0.01); c.box(0.035, 0.155, 0.015, 0.175, (0.3, 0.33, 0.36), -0.034, -0.03)


def bust(c):
    q = (0.7, 0.68, 0.63); c.turn([(0.055, 0), (0.055, 0.02), (0.035, 0.04)], q); c.ball(0, 0.09, 0.075, q, s=(1.1, 0.65, 0.7)); c.turn([(0.032, 0.11), (0.03, 0.19)], q); c.ball(0, 0.235, 0.055, q, s=(0.82, 1, 1.15)); c.ball(0, 0.265, 0.05, q, 0.015, (0.95, 1, 0.8)); c.ball(0, 0.23, 0.012, q, -0.056, (0.7, 1, 1.5))


def vases(c):
    c.turn([(0.03, 0), (0.07, 0.1), (0.045, 0.2), (0.02, 0.25), (0.035, 0.29)], (0.08, 0.17, 0.3), -0.1, rough=0.15); c.turn([(0.04, 0), (0.065, 0.05), (0.06, 0.09), (0.03, 0.12), (0.034, 0.13)], (0.5, 0.42, 0.3), 0.08, rough=0.8)


def globe(c):
    c.turn([(0.06, 0), (0.05, 0.012), (0.01, 0.025), (0.01, 0.06)], (0.25, 0.14, 0.07)); c.ball(0, 0.18, 0.115, (0.12, 0.24, 0.32), rough=0.3)
    for k in range(16): a, e = R.uniform(-1.4, 1.4), R.uniform(-1, 1.1); c.ball(0.113 * math.sin(a) * math.cos(e), 0.18 + 0.113 * math.sin(e), R.uniform(0.015, 0.035), (0.36, 0.33, 0.17), -0.1 * math.cos(a) * math.cos(e), (1, 0.35, 1))


def boxes(c):
    q = (0.42, 0.29, 0.17); c.box(-0.2, 0.12, 0, 0.2, q, -0.1, 0.1); c.box(-0.16, 0.08, 0.2, 0.36, [v * 0.9 for v in q], -0.1, 0.1); c.box(-0.055, -0.025, 0, 0.36, (0.5, 0.42, 0.28), -0.102, -0.1); c.box(0.13, 0.22, 0, 0.12, (0.55, 0.54, 0.5), -0.08, 0.05)


def toys(c):
    for k in range(9): x, z = -0.2 + (k % 5) * 0.07 + (k // 5) * 0.035, (k // 5) * 0.06; g = R.choice([(0.55, 0.12, 0.08), (0.1, 0.25, 0.45), (0.65, 0.5, 0.1), (0.15, 0.35, 0.15)]); c.box(x, x + 0.058, z, z + 0.058, g, tilt=R.uniform(-0.05, 0.05))
    c.ball(0.17, 0.07, 0.055, (0.4, 0.26, 0.13), s=(1, 0.8, 1.2)); c.ball(0.17, 0.165, 0.045, (0.4, 0.26, 0.13))
    for s in (-1, 1): c.ball(0.17 + s * 0.035, 0.205, 0.017, (0.4, 0.26, 0.13)); c.ball(0.17 + s * 0.055, 0.08, 0.02, (0.4, 0.26, 0.13), -0.03)


def speaker(c):
    c.box(-0.09, 0.09, 0, 0.3, (0.06, 0.045, 0.035), -0.08, 0.08); c.turn([(0.06, 0), (0.06, 0.004)], (0.05, 0.05, 0.05), 0, -0.05, 0.1); c.ball(0, 0.1, 0.055, (0.12, 0.12, 0.13), -0.08, (1, 0.15, 1)); c.ball(0, 0.22, 0.025, (0.15, 0.15, 0.16), -0.08, (1, 0.2, 1)); c.books(0.12, 0.2, 0.2)


def clock(c):
    c.box(-0.09, 0.09, 0, 0.03, (0.25, 0.14, 0.07)); c.ball(0, 0.12, 0.09, (0.28, 0.16, 0.08), 0.0, (1, 0.5, 1)); c.ball(0, 0.12, 0.074, (0.72, 0.7, 0.62), -0.03, (1, 0.3, 1)); c.box(-0.003, 0.003, 0.12, 0.175, INK, -0.058, -0.055); c.box(-0.003, 0.003, 0.12, 0.155, INK, -0.058, -0.055, tilt=1.2)


def fan(c):
    c.turn([(0.08, 0), (0.075, 0.02), (0.015, 0.03), (0.012, 0.14)], (0.5, 0.52, 0.52)); c.ball(0, 0.25, 0.03, (0.45, 0.47, 0.47), -0.02)
    for k in range(4): c.blade(0, 0.25, 0 if k % 2 else math.pi, (0.6, 0.9, -0.7, -0.5)[k], 0.1, 0.035, (0.35, 0.4, 0.42), 0)
    for q in (0.12, 0.09, 0.06):
        n = 60; v = [(c.x + (q + d) * math.cos(2 * math.pi * k / n), -0.05, c.z + 0.25 + (q + d) * math.sin(2 * math.pi * k / n)) for k in range(n) for d in (-0.002, 0.002)]; add(v, [(2 * k, 2 * k + 1, (2 * k + 3) % (2 * n), (2 * k + 2) % (2 * n)) for k in range(n)], mat((0.6, 0.62, 0.62), 0.3))


def sink(c):
    c.turn([(0.035, 0), (0.038, 0.13), (0.012, 0.16), (0.012, 0.19)], (0.62, 0.7, 0.72), -0.13); c.box(-0.17, -0.11, 0.18, 0.21, (0.15, 0.35, 0.55)); c.turn([(0.028, 0), (0.028, 0.12), (0.01, 0.14), (0.01, 0.17)], (0.3, 0.45, 0.12), -0.03, glass=True); c.box(0.04, 0.13, 0, 0.03, (0.65, 0.52, 0.12)); c.turn([(0.032, 0), (0.036, 0.09)], WHITE, 0.18)
    for k in range(4): c.blade(0.18, 0.05, R.uniform(0, 6.28), 1.35, 0.13, 0.004, (0.4, 0.3, 0.2), 0)


def brushes(c):
    c.turn([(0.042, 0), (0.042, 0.11)], (0.5, 0.5, 0.46), -0.08)
    for k in range(9): a = R.uniform(0, 6.28); c.blade(-0.08, 0.06, a, R.uniform(1.25, 1.5), R.uniform(0.15, 0.24), 0.004, R.choice([(0.5, 0.35, 0.16), INK, (0.5, 0.1, 0.08)]), 0, tip=1)
    c.box(0.02, 0.2, 0, 0.035, (0.5, 0.48, 0.42)); c.box(0.03, 0.19, 0.035, 0.06, (0.2, 0.3, 0.4)); c.box(0.02, 0.17, 0.06, 0.085, (0.45, 0.14, 0.1))


def shells(c):
    for k in range(9): c.ball(-0.2 + k * 0.05, 0.018, R.uniform(0.016, 0.028), R.choice([(0.6, 0.55, 0.48), (0.35, 0.34, 0.33), (0.5, 0.4, 0.32)]), 0, (1.2, 1, 0.75))
    c.turn([(0.05, 0), (0.05, 0.13), (0.045, 0.14)], (0.5, 0.56, 0.56), 0.1, 0.03, glass=True)


def radio(c):
    c.box(-0.16, 0.16, 0, 0.18, (0.3, 0.2, 0.12), bevel=0.02); c.box(-0.14, 0.03, 0.02, 0.16, (0.5, 0.45, 0.35), -0.065, -0.06); c.ball(0.1, 0.12, 0.022, (0.55, 0.5, 0.42), -0.065, (1, 0.4, 1)); c.ball(0.1, 0.055, 0.022, (0.55, 0.5, 0.42), -0.065, (1, 0.4, 1)); c.blade(0.13, 0.18, 0, 1.2, 0.2, 0.002, (0.6, 0.6, 0.6), 0, tip=1)


def lantern(c):
    c.turn([(0.075, 0), (0.075, 0.02)], INK); c.turn([(0.075, 0.2), (0.03, 0.26), (0.012, 0.27), (0.012, 0.3)], INK); c.turn([(0.035, 0.02), (0.035, 0.12)], (0.72, 0.66, 0.52))
    for a in range(6): x = 0.07 * math.cos(a * 1.047 + 0.2); c.box(x - 0.003, x + 0.003, 0.02, 0.2, INK, 0.07 * math.sin(a * 1.047 + 0.2) - 0.003, 0.07 * math.sin(a * 1.047 + 0.2) + 0.003)


def fern(c):
    c.pot(0.075, 0.1, (0.36, 0.38, 0.36))
    for k in range(26):
        a, e = R.uniform(0, 6.28), R.uniform(0.5, 1.4); l, x, y, z, q = R.uniform(0.16, 0.25), 0.0, 0.0, 0.1, e
        for j in range(11):
            t = j / 10; w = 0.035 * math.sin(math.pi * (0.15 + 0.8 * t)); [c.blade(x, z, a + s * 1.2, q * 0.4, w, 0.005, G2, 0.6, y, 3) for s in (-1, 1)]
            x += math.cos(a) * math.cos(q) * l / 11; y += math.sin(a) * math.cos(q) * l / 11; z += math.sin(q) * l / 11; q -= 0.17


def fig(c):
    c.pot(0.07, 0.12, WHITE); c.turn([(0.007, 0.1), (0.005, 0.4)], (0.25, 0.18, 0.1))
    for k in range(26): a = k * 2.4; c.blade(0, 0.18 + 0.0095 * k, a, 0.5, R.uniform(0.08, 0.13), 0.034, R.choice([G1, G3, G1]), 0.8)


def books1(c): c.books(-0.2, 0.17, 0.27, True)
def books2(c): c.box(-0.2, 0.02, 0, 0.03, (0.2, 0.26, 0.33)); c.box(-0.19, 0.0, 0.03, 0.055, (0.5, 0.46, 0.38)); c.box(-0.2, 0.01, 0.055, 0.095, (0.36, 0.12, 0.09)); c.books(0.06, 0.2, 0.25); c.ball(-0.1, 0.13, 0.035, (0.5, 0.4, 0.2))
def cat2(c): cat(c, (0.45, 0.42, 0.38))
def lamp2(c): lampf(c, (0.35, 0.12, 0.1))


def hangp(c):
    z = 0.26; c.turn([(0.03, z - 0.07), (0.075, z - 0.03), (0.08, z + 0.03)], CLAY)
    for s in (-1, 0, 1): c.blade(s * 0.075, z + 0.03, 0 if s < 0 else math.pi, math.atan2(0.45 - z, 0.075) if s else 1.57, 0.22, 0.0015, (0.5, 0.45, 0.36), 0, tip=1)
    for k in range(70): a = R.uniform(0, 6.28); c.blade(0.06 * math.cos(a), z + 0.02, a, R.uniform(-0.2, 1.0), R.uniform(0.08, 0.26), 0.012, R.choice([G1, G2, SAGE]), 2.4, 0.06 * math.sin(a), 8)


def prisms(c):
    for x, n in ((-0.12, 4), (0.0, 6), (0.12, 3)):
        c.box(x - 0.001, x + 0.001, 0.46 - n * 0.06, 0.48, (0.5, 0.5, 0.5), -0.001, 0.001)
        for j in range(n): c.ball(x, 0.44 - j * 0.06, R.uniform(0.009, 0.016), R.choice([(0.2, 0.4, 0.6), (0.65, 0.7, 0.7), (0.6, 0.4, 0.1), (0.5, 0.15, 0.2)]), rough=0.1)


def paper(c):
    for j in range(13): t = (j / 12 - 0.5) * 2; c.ball(0, 0.25 + t * 0.14, 0.155 * math.sqrt(max(0.02, 1 - t * t * 0.95)), (0.74, 0.71, 0.63), 0, (1, 1, 0.12), rough=0.95)
    c.box(-0.0015, 0.0015, 0.4, 0.48, INK, -0.001, 0.001)


SHEETS = [
    [pothos, succulents, snake, spider, tulips, books1, cat, frames, vases],
    [orchid, cactus, herbs, fern, pampas, books2, lampf, bottles, bust],
    [fig, tea, candles, globe, boxes, toys, loaf, speaker, clock],
    [sink, brushes, shells, radio, cat2, lamp2, hangp, prisms, paper],
]

for n, sheet in enumerate(SHEETS):
    bpy.ops.wm.read_factory_settings(use_empty=True); mats.clear()
    for i, f in enumerate(sheet): f(Cell(i))
    sc = bpy.context.scene; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.75
    l = bpy.data.lights.new("l", "SUN"); l.energy = 0.9; l.angle = 1.2; o = bpy.data.objects.new("l", l); o.rotation_euler = (0.75, 0.25, 0); sc.collection.objects.link(o)
    cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = 3 * C; co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; co.location = (1.5 * C, -3, 1.5 * C); co.rotation_euler = (math.pi / 2, 0, 0)
    sc.render.resolution_x = sc.render.resolution_y = 1024; sc.render.film_transparent = True; sc.render.engine = "CYCLES"
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"; sc.cycles.samples = 128; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 3; sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"; sc.render.image_settings.color_mode = "RGBA"; sc.render.filepath = f"{OUT}/sill_{n}.exr"
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(sc.render.filepath); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a); np.save(f"{OUT}/sill_{n}.npy", a.reshape(im.size[1], im.size[0], im.channels))

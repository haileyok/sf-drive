"""Toolkit of the landmarks, on top of blender/props/kit.py.

Axes while modelling: Blender, metres, Z up, front = -Y. Someone who looks at the front has +X on the right.
Game frame: x = -X, y = Z, z = -Y.   Site.world(x, z) turns world coordinates into model X, Y.

Site      where a landmark stands (world x, z, heading in degrees, ground elevation)
LM        Builder with a tint per face (vertex colour) and UVs in metres divided by the tile size of the material
Wall      a straight wall seen from outside: u to the right, z up, d out of the wall
finish()  objects l0 and l1, vertex AO, LOD1 baked from LOD0 (textures tex/<name>_far_*.webp), GLB, manifest, sheets
The GLB refers to the shared texture sheets in tex/ by URI, so that every landmark uses one copy.
"""
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "props"))
from kit import *  # noqa
from kit import _nt
import numpy as np
from mathutils.geometry import tessellate_polygon

TEX = OUT_LANDMARKS / "tex"
LW = WORK / "landmarks"
LSHEETS = LW / "sheets"
for _d in (TEX, LW, LSHEETS):
    _d.mkdir(parents=True, exist_ok=True)
MATS = {}  # material name -> glTF description


# ------------------------------------------------------------------ materials

def _tinted(m):
    """base colour = texture x vertex colour"""
    nt = m.node_tree
    b = bsdf(m)
    i = b.inputs["Base Color"]
    a = nt.nodes.new("ShaderNodeVertexColor")
    a.layer_name = "Col"
    x = nt.nodes.new("ShaderNodeMix")
    x.data_type, x.blend_type = "RGBA", "MULTIPLY"
    x.inputs[0].default_value = 1
    if i.is_linked:
        nt.links.new(i.links[0].from_socket, x.inputs[6])
    else:
        x.inputs[6].default_value = i.default_value
    nt.links.new(a.outputs["Color"], x.inputs[7])
    nt.links.new(x.outputs[2], i)
    return m


def sheet_mat(name, tile=1.0, emissive=False, double=False, base=None, strength=1.0):
    """material on tex/<base>_{c,m,n,e}.webp; strength: how bright the map e is at its whitest"""
    base = base or name
    n = name if name.startswith("lm_") or base != name else "lm_" + name
    if n in MATS and SLOTS.get(n) and SLOTS[n].name in bpy.data.materials:
        return SLOTS[n]
    f = lambda k: TEX / f"{base}_{k}.webp"
    m = slot(n, image=f("c"), orm=f("m"), normal=f("n"), emit_image=f("e") if emissive else None, double=double)
    m["tile"] = tile
    if emissive and strength != 1:
        bsdf(m).inputs["Emission Strength"].default_value = strength
    MATS[n] = dict(base=base, emissive=emissive, double=double, strength=strength)
    return _tinted(m)


def plain(name, color="#ffffff", rough=.5, metal=0.0, emit=None, strength=1.0, double=False):
    """untextured, tinted by the vertex colour as well; names of lights end in _glow"""
    if name in MATS and SLOTS.get(name) and SLOTS[name].name in bpy.data.materials:
        return SLOTS[name]
    m = slot(name, color=color, rough=rough, metal=metal, emit=emit, strength=strength, double=double)
    m["tile"] = 1.0
    MATS[name] = dict(color=srgb(color)[:3], rough=rough, metal=metal, emit=[c * strength for c in srgb(emit)[:3]] if emit else None, double=double)
    return _tinted(m)


def room_mat(name, size, layers, power, **more):
    """glass with a room of `size` = width, height, depth in metres behind it: up to four pictures of the houses' rooms (first layer of each: blender/facades/rooms.py), drawn with
    depth by src/world/landmarkWear.ts. The whole part of u says which picture, whether it is lit, turned round, and the colour of its light (classic.py, Hall)."""
    if name in MATS and SLOTS.get(name) and SLOTS[name].name in bpy.data.materials:
        return SLOTS[name]
    m = plain(name, "#0b0c0e", .05, 0)
    bsdf(m).inputs["IOR"].default_value = 2.0
    MATS[name]["rooms"] = dict(size=[round(v, 3) for v in size], layers=list(layers), power=power, **more)
    nt = m.node_tree        # here a lit room is one colour, its mean; the hull is baked from it

    def add(op, a, v):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        nt.links.new(a, n.inputs[0])
        n.inputs[1].default_value = v
        return n.outputs[0]
    u = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nt.nodes.new("ShaderNodeUVMap").outputs[0], u.inputs[0])
    code = add("FLOOR", u.outputs[0], 0)
    on = add("MODULO", add("FLOOR", add("DIVIDE", code, 4), 0), 2)
    which = nt.nodes.new("ShaderNodeValToRGB")                                        # the picture's mean
    which.color_ramp.interpolation = "CONSTANT"
    means = [HALL_MEAN[k // 2] if "halls" in more else ROOM_MEAN for k in layers]
    ramp = which.color_ramp.elements
    while len(ramp) < 4:
        ramp.new(1)
    for i, e in enumerate(ramp):
        e.position, e.color = i / 4, (*means[min(i, len(means) - 1)], 1)
    nt.links.new(add("ADD", add("DIVIDE", add("MODULO", code, 4), 4), .1), which.inputs[0])
    tint = nt.nodes.new("ShaderNodeMix")                                              # from lamplight to daylight tubes, as in landmarkWear.ts
    tint.data_type = "RGBA"
    nt.links.new(add("DIVIDE", add("FLOOR", add("DIVIDE", code, 16), 0), 3), tint.inputs[0])
    tint.inputs[6].default_value, tint.inputs[7].default_value = (1, .78, .53, 1), (.94, .97, 1, 1)
    c = nt.nodes.new("ShaderNodeVectorMath")
    c.operation = "MULTIPLY"
    nt.links.new(which.outputs[0], c.inputs[0])
    nt.links.new(tint.outputs[2], c.inputs[1])
    k = nt.nodes.new("ShaderNodeVectorMath")
    k.operation = "SCALE"
    nt.links.new(c.outputs[0], k.inputs[0])
    nt.links.new(add("MULTIPLY", on, power / .3), k.inputs["Scale"])                   # the hull burns at .3 (src/world/landmarks.ts)
    nt.links.new(k.outputs[0], bsdf(m).inputs["Emission Color"])
    bsdf(m).inputs["Emission Strength"].default_value = 1
    return m


# linear means of the pictures by lamplight: of the houses' rooms, and of halls.py in the order of its NAMES
ROOM_MEAN = (.088, .079, .070)
HALL_MEAN = [(.111, .090, .065), (.105, .085, .068), (.089, .087, .082), (.108, .093, .076), (.106, .080, .054), (.091, .078, .066), (.112, .081, .050), (.094, .078, .058)]


class Lib:
    """the shared sheets, made when first used"""
    T = dict(stone=3.6, smooth=3.0, granite=2.0, brick=1.6, metal=4.0, alu=2.0, roof=6.0)

    def __getattr__(self, k):
        if k in self.T:
            return sheet_mat(k, self.T[k])
        if k in ("tower_windows", "sash_windows"):
            return sheet_mat(k, 1.0, emissive=True)
        raise AttributeError(k)


M = Lib()


def col(h, k=1.0):
    """wanted albedo '#rrggbb' -> vertex tint (the sheets have a mean albedo of 0.75)"""
    return tuple(min(1.0, c * k / .75) for c in srgb(h)[:3])


# ------------------------------------------------------------------ window cells

class Cells:
    """picks cells of the window sheets; returns UV corners (bottom-left, bottom-right, top-right, top-left)"""

    def __init__(self, seed, lit=.45):
        self.r = random.Random(seed)
        self.lit = lit

    @staticmethod
    def uv(c0, c1, r0, r1, C, R):
        return [(c0 / C, 1 - r1 / R), (c1 / C, 1 - r1 / R), (c1 / C, 1 - r0 / R), (c0 / C, 1 - r0 / R)]

    def floor(self):
        """row and first column of an office floor"""
        q = self.r.random()
        k = self.lit
        row = self.r.randrange(0, 6) if q < k * .55 else self.r.randrange(6, 9) if q < k else self.r.randrange(9, 12) if q < k + (1 - k) * .45 else self.r.randrange(12, 16)
        return row, self.r.randrange(16)

    def office(self, row, c, n=1.0):
        return self.uv(c, c + n, row, row + 1, 16, 16)

    def home(self, n=1.0, lit=None):
        """a flat behind curtain-wall glass: lit or dark by itself"""
        c = self.r.randrange(16)
        return self.office(self.r.randrange(0, 6) if self.r.random() < (self.lit if lit is None else lit) else self.r.randrange(12, 16), c, n)

    def sash(self, lit=None):
        r = self.r.randrange(2) + (0 if self.r.random() < (self.lit if lit is None else lit) else 2)
        c = self.r.randrange(16)
        return self.uv(c, c + 1, r, r + 1, 16, 8)

    def panes(self, n=1.0, c=None):
        c = self.r.randrange(16) if c is None else c
        return self.uv(c, c + n, 5, 6, 16, 8)

    def hall(self, n=2.0, top=0.0, bottom=1.0, c=None):
        c = self.r.randrange(16) if c is None else c
        return self.uv(c, c + n, 4 + top, 4 + bottom, 16, 8)

    def stained(self, k=0, n=1.0, top=0.0, bottom=1.0):
        c = self.r.randrange(8 - int(math.ceil(n))) + 8 * k
        return self.uv(c, c + n, 6 + top, 6 + bottom, 16, 8)

    def door(self, k):
        return self.uv(k * 2, k * 2 + 2, 7, 8, 16, 8)


# ------------------------------------------------------------------ geometry

class Site:
    def __init__(self, name, x, z, heading, base_y, source, lots=()):
        """`lots`: ids of the generated buildings (data/buildings) that stand here now; the page leaves them out (`replaces` of the manifest)"""
        self.name, self.x, self.z, self.h, self.y, self.source, self.lots = name, x, z, math.radians(heading), base_y, source, [str(i) for i in lots]

    def world(self, x, z):
        dx, dz = x - self.x, z - self.z
        c, s = math.cos(self.h), math.sin(self.h)
        return -(dx * c - dz * s), -(dx * s + dz * c)

    def to_world(self, X, Y):
        lx, lz = -X, -Y
        c, s = math.cos(self.h), math.sin(self.h)
        return self.x + lx * c + lz * s, self.z - lx * s + lz * c


def V2(p):
    return Vector((p[0], p[1]))


class LM(Builder):
    def __init__(self, name):
        super().__init__(name)
        self.tint = (1.0, 1.0, 1.0)
        self.vary = 0.0
        self.cols = []
        self.rng = random.Random(name)

    def raw(self, verts, faces, uvs, mat, islands=None):
        t = mat.get("tile", 0)
        if t and t != 1.0:
            uvs = [[(p[0] / t, p[1] / t) for p in u] for u in uvs]
        n = len(self.f)
        r = super().raw(verts, faces, uvs, mat, islands)
        for f in self.f[n:]:
            k = 1 + self.rng.uniform(-self.vary, self.vary) if self.vary else 1.0
            self.cols.append([tuple(c * k for c in self.tint)] * len(f))
        return r

    def flat(self, rings, z, mat, up=True):
        """horizontal polygon with holes; rings of (x, y), the first one outside"""
        rings = [[Vector((p[0], p[1], 0)) for p in r] for r in rings]
        pts = [p for r in rings for p in r]
        T = tessellate_polygon(rings)
        F = []
        for t in T:
            a, b, c = (pts[i] for i in t)
            s = (b - a).cross(c - a).z
            if abs(s) < 1e-9:
                continue
            F.append(list(t) if (s > 0) == up else list(t)[::-1])
        self.raw([(p.x, p.y, z) for p in pts], F, [[(pts[i].x, pts[i].y) for i in f] for f in F], mat)

    def band(self, path, prof, mat, closed=True, caps=False, u0=0.0):
        """mitred moulding along a counter-clockwise path of (x, y); prof = [(out, z)] from bottom to top"""
        P = [V2(p) for p in path]
        n = len(P)
        nr = []
        for i in range(n if closed else n - 1):
            d = (P[(i + 1) % n] - P[i]).normalized()
            nr.append(Vector((d.y, -d.x)))
        mit = []
        for i in range(n):
            if not closed and i in (0, n - 1):
                mit.append(nr[0 if i == 0 else -1])
                continue
            a, b = nr[i - 1], nr[i % len(nr)]
            mit.append((a + b) / max(.25, 1 + a.dot(b)))
        m = len(prof)
        L = [0.0]
        for a, b in zip(prof, prof[1:]):
            L.append(L[-1] + math.hypot(a[0] - b[0], a[1] - b[1]))
        L = [v + prof[0][1] for v in L]
        V, F, U = [], [], []
        run = u0
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            ln = (P[j] - P[i]).length
            b = len(V)
            for k in (i, j):
                V += [(P[k].x + mit[k].x * d, P[k].y + mit[k].y * d, z) for d, z in prof]
            for k in range(m - 1):
                F.append([b + k, b + m + k, b + m + k + 1, b + k + 1])
                U.append([(run, L[k]), (run + ln, L[k]), (run + ln, L[k + 1]), (run, L[k + 1])])
            run += ln
        self.raw(V, F, U, mat)
        if caps and not closed:
            for k, fl in ((0, 1), (n - 1, 0)):
                pts = [(P[k].x + mit[k].x * d, P[k].y + mit[k].y * d, z) for d, z in prof]
                self.poly(pts if fl == 0 else pts[::-1], mat)

    def walls(self, path, z0, z1, mat, closed=True):
        self.band(path, [(0, z0), (0, z1)], mat, closed)

    def column(self, x, y, z0, h, r, mat, seg=14, order="doric", base=True, taper=.85, sy=1.0):
        """r = radius at the bottom of the shaft"""
        z, p = 0.0, []
        k = r * taper
        if base:
            self.box((x, y, z0 + r * .17), (r * 2.8, r * 2.8 * sy, r * .34), mat, faces="xXyYZ")
            p += [(r * 1.38, r * .34), (r * 1.38, r * .55), (r * 1.18, r * .68), (r * 1.2, r * .85), (r, r * .98)]
        else:
            p += [(r, 0)]
        cap = {"doric": r * .9, "ionic": r * 1.0, "corinthian": r * 2.3}[order]
        t = h - cap
        b = p[-1][1]
        p += [(r * .99, b + (t - b) * .35), (r * (taper + .06), b + (t - b) * .75), (k, t - r * .1), (k * 1.12, t - r * .05), (k * 1.12, t + r * .05), (k, t + r * .08)]
        if order == "corinthian":
            p += [(k * 1.02, t + cap * .1), (k * 1.3, t + cap * .32), (k * 1.08, t + cap * .36), (k * 1.42, t + cap * .62), (k * 1.12, t + cap * .66), (k * 1.6, t + cap * .88)]
            self.lathe(p, mat, seg, (x, y, z0), sy=sy)
            self.box((x, y, z0 + h - cap * .06), (r * 2.75, r * 2.75 * sy, cap * .13), mat, faces="xXyYz")
            for a in range(4):  # corner volutes
                t2 = math.radians(45 + 90 * a)
                self.box((x + math.cos(t2) * k * 1.62, y + math.sin(t2) * k * 1.62 * sy, z0 + h - cap * .22), (r * .34, r * .34, cap * .22), mat, faces="xXyYz")
        elif order == "ionic":
            p += [(k * 1.05, t + cap * .3), (k * 1.3, t + cap * .55)]
            self.lathe(p, mat, seg, (x, y, z0), sy=sy)
            for s in (-1, 1):
                self.cyl((x + s * r * 1.12, y - r * 1.05, z0 + t + cap * .42), (x + s * r * 1.12, y + r * 1.05, z0 + t + cap * .42), r * .4, mat=mat, seg=10, cap0=True, cap1=True)
            self.box((x, y, z0 + h - cap * .16), (r * 2.6, r * 2.4 * sy, cap * .32), mat, faces="xXyYz")
        else:
            p += [(k, t + cap * .35), (k * 1.32, t + cap * .62)]
            self.lathe(p, mat, seg, (x, y, z0), sy=sy)
            self.box((x, y, z0 + h - cap * .19), (r * 2.6, r * 2.6 * sy, cap * .38), mat, faces="xXyYz")

    def finish(self, sharp=32.0, merge=2e-4, collection=None):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.array([c for u in self.uv for p in u for c in p], np.float32))
        d = me.attributes.new("dens", "FLOAT", "FACE")
        d.data.foreach_set("value", np.array(self.dn, np.float32))
        me.attributes.new("fid", "INT", "FACE").data.foreach_set("value", np.arange(len(self.f), dtype=np.int32))
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
        ca.data.foreach_set("color", np.array([c for f in self.cols for p in f for c in (*p, 1.0)], np.float32))
        me.color_attributes.active_color = ca
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(sharp))
        me.update()
        ob = bpy.data.objects.new(self.name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob


class Wall:
    """a to b counter-clockwise round the building, seen from outside: u to the right from a, z up, d outwards"""

    def __init__(self, B, a, b, uo=0.0):
        self.B, self.a, self.b = B, V2(a), V2(b)
        self.L = (self.b - self.a).length
        self.t = (self.b - self.a) / self.L
        self.n = Vector((self.t.y, -self.t.x))
        self.uo = uo

    def P(self, u, z, d=0.0):
        p = self.a + self.t * u + self.n * d
        return (p.x, p.y, z)

    def rect(self, u0, u1, z0, z1, mat, d=0.0, uv=None):
        if u1 - u0 < 1e-4 or z1 - z0 < 1e-4:
            return
        o = self.uo
        self.B.raw([self.P(u0, z0, d), self.P(u1, z0, d), self.P(u1, z1, d), self.P(u0, z1, d)], [[0, 1, 2, 3]],
                   [uv or [(u0 + o, z0), (u1 + o, z0), (u1 + o, z1), (u0 + o, z1)]], mat)

    def slab(self, u0, u1, z0, z1, d0, d1, mat, faces="FLRTB"):
        """box standing out of the wall from d0 to d1 (d1 > d0); no back"""
        P, B, o = self.P, self.B, self.uo
        if "F" in faces:
            self.rect(u0, u1, z0, z1, mat, d1)
        q = {"L": ([P(u0, z0, d0), P(u0, z0, d1), P(u0, z1, d1), P(u0, z1, d0)], [(d0, z0), (d1, z0), (d1, z1), (d0, z1)]),
             "R": ([P(u1, z0, d1), P(u1, z0, d0), P(u1, z1, d0), P(u1, z1, d1)], [(d1, z0), (d0, z0), (d0, z1), (d1, z1)]),
             "T": ([P(u0, z1, d1), P(u1, z1, d1), P(u1, z1, d0), P(u0, z1, d0)], [(u0 + o, d1), (u1 + o, d1), (u1 + o, d0), (u0 + o, d0)]),
             "B": ([P(u0, z0, d0), P(u1, z0, d0), P(u1, z0, d1), P(u0, z0, d1)], [(u0 + o, d0), (u1 + o, d0), (u1 + o, d1), (u0 + o, d1)])}
        for k in faces:
            if k in q:
                B.raw(q[k][0], [[0, 1, 2, 3]], [q[k][1]], mat)

    def reveal(self, u0, u1, z0, z1, d0, d1, mat, faces="LRTB"):
        """the four sides of an opening that goes from d0 (outside) in to d1 (inside)"""
        P, B, o = self.P, self.B, self.uo
        q = {"L": ([P(u0, z0, d0), P(u0, z0, d1), P(u0, z1, d1), P(u0, z1, d0)], [(d0, z0), (d1, z0), (d1, z1), (d0, z1)]),
             "R": ([P(u1, z0, d1), P(u1, z0, d0), P(u1, z1, d0), P(u1, z1, d1)], [(d1, z0), (d0, z0), (d0, z1), (d1, z1)]),
             "B": ([P(u0, z0, d0), P(u1, z0, d0), P(u1, z0, d1), P(u0, z0, d1)], [(u0 + o, d0), (u1 + o, d0), (u1 + o, d1), (u0 + o, d1)]),
             "T": ([P(u0, z1, d1), P(u1, z1, d1), P(u1, z1, d0), P(u0, z1, d0)], [(u0 + o, d1), (u1 + o, d1), (u1 + o, d0), (u0 + o, d0)])}
        for k in faces:
            B.raw(q[k][0], [[0, 1, 2, 3]], [q[k][1]], mat)

    def punched(self, us, zs, mat, depth, win, u0=0.0, u1=None, z0=None, z1=None, sill=0.0, d=0.0, skip=()):
        """wall with a grid of openings us x zs; win(i, j) -> (material, uv) or None for a blank; no T-junctions"""
        u1 = self.L if u1 is None else u1
        z0 = zs[0][0] if z0 is None else z0
        z1 = zs[-1][1] if z1 is None else z1
        U = [u0] + [v for a in us for v in a] + [u1]
        Z = [z0] + [v for a in zs for v in a] + [z1]
        for i in range(len(U) - 1):
            for j in range(len(Z) - 1):
                if U[i + 1] - U[i] < 1e-4 or Z[j + 1] - Z[j] < 1e-4:
                    continue
                w = win(i // 2, j // 2) if i % 2 and j % 2 else None
                if not w:
                    self.rect(U[i], U[i + 1], Z[j], Z[j + 1], mat, d)
                    continue
                self.reveal(U[i], U[i + 1], Z[j], Z[j + 1], d, d - depth, mat)
                self.rect(U[i], U[i + 1], Z[j], Z[j + 1], w[0], d - depth, w[1])
                if sill:
                    self.slab(U[i] - .08, U[i + 1] + .08, Z[j] - sill, Z[j], d, d + sill * .8, mat)

    @staticmethod
    def curve(w, rise=None, n=10, pointed=0.0):
        """arch from (-w/2, 0) over the top to (w/2, 0); pointed 0 = round, 1 = equilateral Gothic, more = lancet"""
        h = w / 2
        if pointed <= 0:
            k = (rise or h) / h
            return [(-h * math.cos(math.pi * i / n), h * k * math.sin(math.pi * i / n)) for i in range(n + 1)]
        R = h * (1 + pointed)  # radius; centre of the left arc at x = R - h
        cx = R - h
        a1 = math.acos(cx / R)
        m = max(2, n // 2)
        left = [(cx - R * math.cos(a1 * i / m), R * math.sin(a1 * i / m)) for i in range(m + 1)]
        return left + [(-x, y) for x, y in left[-2::-1]]

    def arch(self, u0, u1, z0, zs, mat, depth, glass=None, ul=None, ur=None, ztop=None, d=0.0, n=10, rise=None, pointed=0.0, sill=True, trim=0.0, trim_d=.1):
        """opening u0..u1 from z0 up to the springing zs, with an arch above, in the wall rectangle ul..ur, z0..ztop.
        glass = (material, uv corners)"""
        ul, ur = u0 if ul is None else ul, u1 if ur is None else ur
        C = self.curve(u1 - u0, rise, n, pointed)
        c = (u0 + u1) / 2
        A = [(c + x, zs + y) for x, y in C]
        top = max(y for _, y in A)
        ztop = top if ztop is None else ztop
        B, P, o = self.B, self.P, self.uo
        for a, b in ((ul, u0), (u1, ur)):
            self.rect(a, b, z0, zs, mat, d)
            self.rect(a, b, zs, ztop, mat, d)
        for (xa, ya), (xb, yb) in zip(A, A[1:]):
            q = [(xa, ya), (xb, yb), (xb, ztop), (xa, ztop)]
            if ztop - max(ya, yb) < 1e-3:
                q = [p for k, p in enumerate(q) if not (k == 2 and ztop - yb < 1e-3) and not (k == 3 and ztop - ya < 1e-3)]
            if len(q) > 2:
                B.raw([P(x, y, d) for x, y in q], [list(range(len(q)))], [[(x + o, y) for x, y in q]], mat)
            B.raw([P(xa, ya, d), P(xa, ya, d - depth), P(xb, yb, d - depth), P(xb, yb, d)], [[0, 1, 2, 3]], [[(d, ya), (d - depth, ya), (d - depth, yb), (d, yb)]], mat)
            if trim:
                k0, k1 = [(1 + trim / max(1e-6, math.hypot(x - c, max(0, y - zs)) or 1)) for x, y in ((xa, ya), (xb, yb))]
                a2, b2 = (c + (xa - c) * k0, zs + (ya - zs) * k0), (c + (xb - c) * k1, zs + (yb - zs) * k1)
                e = d + trim_d
                B.raw([P(xa, ya, e), P(xb, yb, e), P(*b2, e), P(*a2, e), P(xa, ya, d), P(xb, yb, d), P(*b2, d), P(*a2, d)], [[0, 1, 2, 3], [4, 5, 1, 0], [3, 2, 6, 7]],
                      [[(xa, ya), (xb, yb), b2, a2], [(xa, 0), (xb, 0), (xb, .1), (xa, .1)], [(xa, 0), (xb, 0), (xb, .1), (xa, .1)]], mat)
        self.reveal(u0, u1, z0, zs, d, d - depth, mat, "LRB" if sill else "LR")
        if glass:
            self.glazing(A, u0, u1, z0, zs, top, glass, d - depth)
        return A

    def glazing(self, A, u0, u1, z0, zs, top, glass, d):
        m, uv = glass
        (a, b), (e, _), (_, f) = uv[0], uv[1], uv[2]
        g = lambda x, y: (a + (e - a) * (x - u0) / (u1 - u0), b + (f - b) * (y - z0) / (top - z0))
        if zs > z0 + 1e-4:
            self.B.raw([self.P(u0, z0, d), self.P(u1, z0, d), self.P(u1, zs, d), self.P(u0, zs, d)], [[0, 1, 2, 3]], [[g(u0, z0), g(u1, z0), g(u1, zs), g(u0, zs)]], m)
        pts = [(u1, zs)] + [p for p in A[::-1][1:-1]] + [(u0, zs)]
        self.B.raw([self.P(x, y, d) for x, y in pts], [list(range(len(pts)))], [[g(x, y) for x, y in pts]], m)

    def repeat(self, u0, u1, n, w, z0, z1, d0, d1, mat, faces="FLRB"):
        """n equal blocks (dentils, modillions, balusters) with their centres evenly between u0 and u1"""
        for i in range(n):
            c = u0 + (u1 - u0) * (i + .5) / n
            self.slab(c - w / 2, c + w / 2, z0, z1, d0, d1, mat, faces)


def bays(L, n, w, m0=0.0, m1=None):
    """n openings of width w, evenly spaced over a wall of length L between the margins"""
    m1 = m0 if m1 is None else m1
    p = (L - m0 - m1) / n
    return [(m0 + p * (i + .5) - w / 2, m0 + p * (i + .5) + w / 2) for i in range(n)]


def rect_ring(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def ngon(n, r, cx=0.0, cy=0.0, phase=0.0, sy=1.0):
    return [(cx + r * math.cos(2 * math.pi * i / n + phase), cy + r * math.sin(2 * math.pi * i / n + phase) * sy) for i in range(n)]


def beam(B, a, b, w, h, mat, faces=(0, 1, 2, 3), chamfer=.12, ext=0.0):
    """bar of an eight-sided section w x h from a to b"""
    a, b = Vector(a), Vector(b)
    t = (b - a).normalized()
    a, b = a - t * ext, b + t * ext
    s = t.cross(Vector((0, 0, 1)))
    s = s.normalized() if s.length > .05 else Vector((1, 0, 0))
    n = s.cross(t)
    c = chamfer
    sec = [(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)]
    if not c:
        sec = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    m = len(sec)
    V = [tuple(p + s * x + n * y) for p in (a, b) for x, y in sec]
    L = (b - a).length
    r = 0.0
    U, F = [], []
    for i in range(m):
        j = (i + 1) % m
        e = math.dist(sec[i], sec[j])
        F.append([i, i + m, j + m, j])
        U.append([(0, r), (L, r), (L, r + e), (0, r + e)])
        r += e
    B.raw(V, F, U, mat)


def red_light(B, x, y, z, r=.15, pole=1.6):
    """aviation light on a short pole that starts at z"""
    B.tint = (1, 1, 1)
    if pole:
        B.cyl((x, y, z), (x, y, z + pole), .05, mat=M.metal, seg=5)
    B.sphere((x, y, z + pole + r * .6), r, plain("aviation_glow", "#a01010", .3, 0, "#ff1808", 6.0), 8, 5)


def letters(B, w, text, u0, z0, height, d0, d1, face, side, width=None, back=True, stroke=.18, vertical=False, step=1.25, serif=False, side_tint=None):
    """raised letters on the wall w, from depth d0 to d1; width squeezes or stretches the line; vertical = one letter below the other;
    side_tint: the colour of back and sides when it is not that of the face (letters that shine on their face only, painted metal behind)"""
    import contextlib
    other = (lambda: B.paint(side_tint, 0)) if side_tint is not None else contextlib.nullcontext
    if serif:
        from serif import text_shapes  # roman capitals
    else:
        from glyphs import text_shapes
    items = [(text, 0, 0)] if not vertical else [(c, 0, -i * height * step) for i, c in enumerate(text)]
    for txt, du, dz in items:
        g, wd = text_shapes(txt, height, stroke=stroke)
        if height < (.5 if serif else .34):  # nobody is near enough to see the corners of so small a curve
            g = g.simplify(height * .026)
        k = width / wd if width and not vertical else 1.0
        off = -wd / 2 if vertical else 0
        for poly in getattr(g, "geoms", [g]):
            if poly.is_empty:
                continue
            rings = [list(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]
            rings = [[(u0 + du + (x + off) * k, z0 + dz + y) for x, y in r] for r in rings]
            pts = [p for r in rings for p in r]
            T = tessellate_polygon([[Vector((x, y, 0)) for x, y in r] for r in rings])
            for d, fl, m in ((d1, False, face), (d0, True, side)):
                if fl and not back:
                    continue
                F = []
                for t in T:
                    a, b, c = (Vector(pts[i]) for i in t)
                    s = (b - a).cross(c - a)
                    if abs(s) > 1e-9:
                        F.append(list(t) if (s > 0) != fl else list(t)[::-1])
                with (other() if fl else contextlib.nullcontext()):
                    B.raw([w.P(x, y, d) for x, y in pts], F, [[pts[i] for i in f] for f in F], m)
            for q, r in enumerate(rings if d1 - d0 > .006 else ()):         # painted letters have no sides
                ar = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1]))
                if (ar < 0) != (q > 0):
                    r = r[::-1]
                with other():
                    for (a, za), (b, zb) in zip(r, r[1:] + r[:1]):
                        B.quad(w.P(a, za, d1), w.P(a, za, d0), w.P(b, zb, d0), w.P(b, zb, d1), side)


# ------------------------------------------------------------------ vertex AO

def vertex_ao(ob, dist=5.0, strength=.55, samples=96):
    """ambient occlusion per face corner, multiplied into the vertex colours. Every corner becomes one texel of a bake."""
    me = ob.data
    n = len(me.loops)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.empty(n, np.int32)
    me.loops.foreach_get("vertex_index", lv)
    tot = np.array([p.loop_total for p in me.polygons])
    ctr, nrm = np.empty(len(tot) * 3, np.float32), np.empty(len(tot) * 3, np.float32)
    me.polygons.foreach_get("center", ctr)
    me.polygons.foreach_get("normal", nrm)
    ctr, nrm = np.repeat(ctr.reshape(-1, 3), tot, 0), np.repeat(nrm.reshape(-1, 3), tot, 0)
    p = co[lv]
    p = p + (ctr - p) * .22 + nrm * .02
    side = int(math.ceil(math.sqrt(n)))
    # a small triangle per corner, turned to the face normal, covering its texel
    ref = np.where(np.abs(nrm[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t = np.cross(ref, nrm)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    s = np.cross(nrm, t)
    r = .004
    V = np.stack([p - t * r - s * r, p + t * 3 * r - s * r, p - t * r + s * 3 * r], 1).reshape(-1, 3)
    hm = bpy.data.meshes.new("_ao")
    hm.from_pydata(V.tolist(), [], np.arange(n * 3).reshape(-1, 3).tolist())
    i = np.arange(n)
    u0, v0 = (i % side) / side, (i // side) / side
    e = 1 / side
    uv = np.stack([np.stack([u0, v0], 1), np.stack([u0 + 2 * e, v0], 1), np.stack([u0, v0 + 2 * e], 1)], 1)
    uv = uv * [1, 1]
    # keep each triangle inside its own texel: half-size, around the centre
    c = np.stack([u0 + e / 2, v0 + e / 2], 1)[:, None]
    uv = c + (uv - np.stack([u0, v0], 1)[:, None] - e * .66) * .72
    hm.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    ho = bpy.data.objects.new("_ao", hm)
    sc = bpy.context.scene
    sc.collection.objects.link(ho)
    m = bpy.data.materials.new("_ao")
    nt = _nt(m)
    img = bpy.data.images.new("_ao", side, side, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img
    nt.nodes.active = tn
    hm.materials.append(m)
    sc.world = sc.world or bpy.data.worlds.new("w")
    sc.world.light_settings.distance = dist
    others = [o for o in sc.objects if o not in (ob, ho) and not o.hide_render]
    for o in others:
        o.hide_render = True
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    select([ho])
    bpy.ops.object.bake(type="AO", margin=0, use_clear=False)
    for o in others:
        o.hide_render = False
    a = np.empty(side * side * 4, np.float32)
    img.pixels.foreach_get(a)
    ao = a.reshape(-1, 4)[:n, 0]
    bpy.data.objects.remove(ho)
    bpy.data.images.remove(img)
    glass = np.array(["window" in x.name or "glow" in x.name for x in me.materials])
    mi = np.empty(len(tot), np.int32)
    me.polygons.foreach_get("material_index", mi)
    k = np.where(glass[np.repeat(mi, tot)], strength * .5, strength)
    c = np.empty(n * 4, np.float32)
    ca = me.color_attributes["Col"].data
    ca.foreach_get("color", c)
    c = c.reshape(-1, 4)
    c[:, :3] *= (1 - k + k * np.clip(ao, 0, 1))[:, None]
    ca.foreach_set("color", c.ravel())
    me.update()
    log(f"{ob.name}: vertex AO of {n} corners, mean {ao.mean():.2f}")


# ------------------------------------------------------------------ LOD1 from LOD0

def flat_uv(ob):
    """faces of a hull whose picture coordinates are missing, or squeezed or stretched to nothing, get those of their own plane in metres: without them they show the colour of a neighbour"""
    me = ob.data
    uvl = me.uv_layers.active.data
    slots = [bool(m.get("slot")) for m in me.materials]
    n = 0
    for p in me.polygons:
        if slots[p.material_index] or p.area < .5:
            continue
        li = list(p.loop_indices)
        q = [uvl[i].uv for i in li]
        a = abs(sum(q[i].x * q[(i + 1) % len(q)].y - q[(i + 1) % len(q)].x * q[i].y for i in range(len(q)))) / 2
        if .3 < a / p.area < 3:
            continue
        nv = p.normal
        t = Vector((0, 0, 1)).cross(nv)
        t = t.normalized() if t.length > .05 else Vector((1, 0, 0))
        s = nv.cross(t)
        off = Vector((round(nv.x * 7) * 1000, round(nv.y * 7) * 1000 + round(nv.dot(p.center) * 2) * 400))     # faces of one plane stay together, others go elsewhere
        for i in li:
            v = me.vertices[me.loops[i].vertex_index].co
            uvl[i].uv = Vector((v.dot(t), v.dot(s))) + off
        n += 1
    if n:
        log(f"{ob.name}: {n} faces without a picture of their own mended")


def bake_far(l0, l1, name, size=1024, extrude=2.5, reach=6.0, samples=16, keep_uv=False, light=False):
    """bake colour, roughness, metal, normal and emission of l0 on the atlas of l1; material <name>_far_windows"""
    import PIL.Image as PI
    s = bpy.context.scene
    if not keep_uv:
        flat_uv(l1)
        pack_atlas([l1], margin=.003)
        log(f"{name}: far atlas use {uv_use([l1]):.2f}")
    s.render.bake.use_selected_to_active = True
    s.render.bake.cage_extrusion = extrude
    s.render.bake.max_ray_distance = reach
    s.cycles.use_denoising = False
    mine = [m for m in l1.data.materials if not m.get("slot")]
    tn = []

    def target(img):
        for m, t in tn:
            m.node_tree.nodes.remove(t)
        tn.clear()
        for m in mine:
            t = m.node_tree.nodes.new("ShaderNodeTexImage")
            t.image = img
            m.node_tree.nodes.active = t
            tn.append((m, t))
        for m in l1.data.materials:
            if m.get("slot"):
                t = m.node_tree.nodes.new("ShaderNodeTexImage")
                t.image = dummy
                m.node_tree.nodes.active = t
                tn.append((m, t))
    dummy = bpy.data.images.new("_dummy", 8, 8)

    def run(kind, cs="Non-Color", spp=samples):
        img = bpy.data.images.new(f"{name}_{kind}", size, size, float_buffer=True, alpha=False)
        img.colorspace_settings.name = cs
        target(img)
        s.cycles.samples = spp
        select([l0, l1])
        bpy.context.view_layer.objects.active = l1
        bpy.ops.object.bake(type=kind, margin=max(4, size // 128), use_clear=True, use_selected_to_active=True, cage_extrusion=extrude, max_ray_distance=reach)
        a = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(a)
        bpy.data.images.remove(img)
        return a.reshape(size, size, 4)[::-1, :, :3].copy()

    def channel(ch):
        undo = []
        for m in l0.data.materials:
            nt, b = m.node_tree, bsdf(m)
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
            e = nt.nodes.new("ShaderNodeEmission")
            if ch:
                i = b.inputs[ch]
                if i.is_linked:
                    nt.links.new(i.links[0].from_socket, e.inputs["Color"])
                else:
                    v = i.default_value
                    e.inputs["Color"].default_value = tuple(v) if hasattr(v, "__len__") else (v, v, v, 1)
            else:
                i = b.inputs["Emission Color"]
                lamp = 2.5 if "_glow" in m.name else 1  # the game gives lamps .75 and windows .3 of their strength (src/world/landmarks.ts); the far sheet counts as windows
                if i.is_linked:
                    nt.links.new(i.links[0].from_socket, e.inputs["Color"])
                    e.inputs["Strength"].default_value = (MATS.get(m.name.split(".")[0], {}).get("strength") or 1) * lamp
                    if "flood" in m:  # floodlight has its full strength at night, windows .3 of theirs
                        e.inputs["Strength"].default_value = b.inputs["Emission Strength"].default_value / .3 / 2
                else:
                    e.inputs["Color"].default_value = i.default_value
                    e.inputs["Strength"].default_value = b.inputs["Emission Strength"].default_value * lamp
            nt.links.new(e.outputs[0], out.inputs["Surface"])
            undo.append((nt, e, b, out))
        r = run("EMIT")
        for nt, e, b, out in undo:
            nt.nodes.remove(e)
            nt.links.new(b.outputs[0], out.inputs["Surface"])
        return r
    for m in l0.data.materials:  # strengths may be zero for a day sheet
        if "_day" in m:
            del m["_day"]
    c = channel("Base Color")
    r, mt = channel("Roughness")[..., 0], channel("Metallic")[..., 0]
    e = channel(None)
    peak = min(6.0, max(1.0, float(np.percentile(e.max(-1)[e.max(-1) > 0], 99.9)))) if e.max() > 0 else 1.0
    e = e / peak
    nr = run("NORMAL")
    for m, t in tn:
        m.node_tree.nodes.remove(t)
    s.render.bake.use_selected_to_active = False
    nr[nr.sum(-1) < 1e-4] = (.5, .5, 1)
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    enc = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.clip(x, 0, 1) ** (1 / 2.4) - .055)
    kb = 0
    for k, a, q in (("c", enc(c), 80), ("m", np.stack([np.ones_like(r), r, mt], -1), 75), ("n", nr, 80), ("e", enc(e), 78)):
        f = TEX / f"{name}_far_{k}.webp"
        im = PI.fromarray(to8(a))
        if light:  # loads before the first picture: about 90 kB with the hull
            n = min(size, 1024)     # lit windows are told apart from 800 m, and webp keeps their colour only at half the size: they get the full 1024
            n, q = dict(c=(n, 82), n=(n // 2, 78), m=(n // 4, 75), e=(n, 92))[k]
            im = im.resize((n, n), PI.BOX)
        elif k in "mn":
            im = im.resize((size // 2, size // 2), PI.BOX)
        im.save(f, quality=q, method=6, use_sharp_yuv=True)
        kb += f.stat().st_size / 1024
    old = bpy.data.materials.get(f"{name}_far_windows")
    if old:
        bpy.data.materials.remove(old)
        MATS.pop(f"{name}_far_windows", None)
        SLOTS.pop(f"{name}_far_windows", None)
    fm = sheet_mat(f"{name}_far_windows", 1.0, emissive=True, base=f"{name}_far", strength=round(peak, 2))
    ca = l1.data.color_attributes.get("Col")
    if ca:
        ca.data.foreach_set("color", np.ones(len(l1.data.loops) * 4, np.float32))
    swap_atlas(l1, fm)
    log(f"{name}: far textures {size}px, {kb:.0f} kB")


# ------------------------------------------------------------------ GLB

def write_glb(path, objs):
    """own writer: normals i8, colours u8, positions rounded to 1/1024 m, textures by URI in tex/"""
    bin_, views, accs, meshes, nodes = bytearray(), [], [], [], []
    mats, mat_ids, imgs, texs = [], {}, [], []

    def view(b, target, stride=None):
        while len(bin_) % 4:
            bin_.append(0)
        v = {"buffer": 0, "byteOffset": len(bin_), "byteLength": len(b), "target": target}
        if stride:
            v["byteStride"] = stride
        bin_.extend(b)
        views.append(v)
        return len(views) - 1

    def acc(v, ct, n, ty, **kw):
        accs.append({"bufferView": v, "componentType": ct, "count": n, "type": ty, **kw})
        return len(accs) - 1

    def texture(uri):
        if uri not in imgs:
            imgs.append(uri)
            i = len(imgs) - 1
            texs.append({"sampler": 0, "source": i, "extensions": {"EXT_texture_webp": {"source": i}}})
        return {"index": imgs.index(uri)}

    def material(name):
        if name in mat_ids:
            return mat_ids[name]
        d = MATS[name]
        if "polished" in d:
            j = {"name": name, "pbrMetallicRoughness": {"baseColorTexture": texture(f"tex/{d['base']}_c.webp"), "roughnessFactor": d["polished"], "metallicFactor": 0.0}}
        elif "base" in d:
            t = lambda k: texture(f"tex/{d['base']}_{k}.webp")
            j = {"name": name, "pbrMetallicRoughness": {"baseColorTexture": t("c"), "metallicRoughnessTexture": t("m")}, "normalTexture": t("n"), "occlusionTexture": t("m")}
            if d["emissive"]:
                j |= {"emissiveTexture": t("e"), "emissiveFactor": [1, 1, 1]}
                if d.get("strength", 1) != 1:
                    j["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": d["strength"]}}
        else:
            j = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*map(float, d["color"]), 1], "roughnessFactor": d["rough"], "metallicFactor": d["metal"]}}
            if d["emit"]:
                k = max(d["emit"])
                j["emissiveFactor"] = [round(c / max(k, 1), 5) for c in d["emit"]]
                if k > 1:
                    j["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": round(k, 4)}}
        if "rooms" in d:
            j["extras"] = {"rooms": d["rooms"]}
        mats.append(j)
        mat_ids[name] = len(mats) - 1
        return mat_ids[name]
    nv = 0
    for ob in objs:
        me = ob.data
        me.calc_loop_triangles()
        nl = len(me.loops)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        lv = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", lv)
        pos = co.reshape(-1, 3)[lv]
        nr = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", nr)
        nr = nr.reshape(-1, 3)
        uv = np.empty(nl * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        c = np.empty(nl * 4, np.float32)
        me.color_attributes["Col"].data.foreach_get("color", c)
        c = (np.clip(c.reshape(-1, 4), 0, 1) * 255 + .5).astype(np.uint8)
        wear = me.uv_layers.get("wear")
        if wear is None:
            c[:, 3] = 255
        else:
            u2 = np.empty(nl * 2, np.float32)
            wear.data.foreach_get("uv", u2)
            u2 = u2.reshape(-1, 2)
            u2 = np.round(np.stack([u2[:, 0], 1 - u2[:, 1]], 1).clip(0, 1) * 65535).astype(np.uint16)
        pos = np.round(np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1) * 1024) / 1024
        ni = np.round(np.stack([nr[:, 0], nr[:, 2], -nr[:, 1], nr[:, 0] * 0], 1) * 127).astype(np.int8)
        uv = np.round(np.stack([uv[:, 0], 1 - uv[:, 1]], 1) * 4096) / 4096
        nt = len(me.loop_triangles)
        tl, tm = np.empty(nt * 3, np.int32), np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        me.loop_triangles.foreach_get("material_index", tm)
        bare = np.isin(tm, [k for k, m in enumerate(me.materials) if m and m.name in MATS and not {"base", "polished", "rooms"} & set(MATS[m.name])])
        q = tl.reshape(-1, 3)[bare].ravel()                      # no texture: no coordinates, and colours in steps of 4, so that corners fall together
        uv[q] = 0
        c[q] = np.minimum(255, (c[q].astype(int) + 2) // 4 * 4)
        tl = tl.reshape(-1, 3)
        prims = []
        for k in np.unique(tm):
            t = tl[tm == k]
            p = pos[t]
            t = t[np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) > 1e-7]
            if not len(t):
                continue
            rec = np.concatenate([pos[t.ravel()].astype(np.float32).view(np.uint8).reshape(-1, 12), ni[t.ravel()].view(np.uint8).reshape(-1, 4),
                                  uv[t.ravel()].astype(np.float32).view(np.uint8).reshape(-1, 8), c[t.ravel()]] + ([u2[t.ravel()].view(np.uint8).reshape(-1, 4)] if wear else []), 1)
            vo = np.ascontiguousarray(rec).view(np.dtype((np.void, rec.shape[1]))).ravel()
            _, first, inv = np.unique(vo, return_index=True, return_inverse=True)
            order = np.argsort(first)  # keep the order of first use
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            idx, src = rank[inv.ravel()], t.ravel()[first[order]]
            N_ = ni[src]
            if MATS.get(me.materials[k].name, {}).get("double"):    # cloth: its back has corners of its own, a material lit from both sides would need a program of its own
                idx = np.concatenate([idx, idx.reshape(-1, 3)[:, ::-1].ravel() + len(src)])
                src, N_ = np.concatenate([src, src]), np.concatenate([N_, -N_])
            n = len(src)
            nv += n
            P = pos[src].astype(np.float32)
            a = {"POSITION": acc(view(P.tobytes(), 34962), 5126, n, "VEC3", min=P.min(0).tolist(), max=P.max(0).tolist()),
                 "NORMAL": acc(view(N_.tobytes(), 34962, 4), 5120, n, "VEC3", normalized=True),
                 "TEXCOORD_0": acc(view(uv[src].astype(np.float32).tobytes(), 34962), 5126, n, "VEC2"),
                 "COLOR_0": acc(view(c[src].tobytes(), 34962), 5121, n, "VEC4", normalized=True)}
            if wear:
                a["TEXCOORD_1"] = acc(view(np.ascontiguousarray(u2[src]).tobytes(), 34962), 5123, n, "VEC2", normalized=True)
            w = np.uint16 if n < 65535 else np.uint32
            i = acc(view(idx.astype(w).tobytes(), 34963), 5123 if w == np.uint16 else 5125, len(idx), "SCALAR")
            prims.append({"attributes": a, "indices": i, "material": material(me.materials[k].name)})
        meshes.append({"name": ob.name, "primitives": prims})
        nodes.append({"name": ob.name, "mesh": len(meshes) - 1})
    ext = ["KHR_mesh_quantization"] + (["EXT_texture_webp"] if imgs else []) + (["KHR_materials_emissive_strength"] if any("extensions" in m for m in mats) else [])
    g = {"asset": {"version": "2.0", "generator": "sf-drive lkit"}, "extensionsUsed": ext, "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0,
         "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": accs, "bufferViews": views,
         "buffers": [{"byteLength": len(bin_)}]}
    if imgs:
        g |= {"images": [{"uri": u, "mimeType": "image/webp"} for u in imgs], "textures": texs, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ += b"\0" * (-len(bin_) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(bin_)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)
    import gzip
    log(f"{Path(path).name}: {Path(path).stat().st_size / 1e6:.2f} MB ({len(gzip.compress(bytes(bin_), 6)) / 1e6:.2f} gzipped), {nv} vertices, materials {list(mat_ids)}")


# ------------------------------------------------------------------ pictures

def glow(on):
    """emission of all materials off (day) or on"""
    for m in bpy.data.materials:
        try:
            b = bsdf(m)
        except Exception:
            continue
        i = b.inputs["Emission Strength"]
        if on and "_day" in m:
            i.default_value = m["_day"]
            del m["_day"]
        elif not on and "_day" not in m:
            m["_day"] = i.default_value
            i.default_value = 0


def pictures(ob, out, views, size=(700, 700), cols=3, night=(), samples=48, sun=40.0, sun_el=38.0, lod=None):
    """views: (az, el, dist, (x, y, z) target, fov); az 0 = in front, 90 = from +X. `night` = indices drawn with the lights on"""
    s = bpy.context.scene
    hid = [o for o in s.objects if o.type == "MESH" and o != ob and not o.hide_render]
    for o in hid:
        o.hide_render = True
    was = ob.hide_render
    ob.hide_render = False
    try:
        s.view_settings.view_transform = "AgX"
    except Exception:
        pass
    g = ground_plane(6000, "#6b6963")
    lt = bpy.data.lights.new("_sun", "SUN")
    lo = bpy.data.objects.new("_sun", lt)
    s.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(90 - sun_el), 0, math.radians(sun))
    lt.angle = math.radians(.6)
    tmp, lab = [], []
    (LW / "tmp").mkdir(exist_ok=True)
    for i, (az, el, dist, tgt, fov) in enumerate(views):
        n = i in night
        world(polyhaven_hdri("kloofendal_48d_partly_cloudy_puresky"), .8 if not n else .012, 60)
        lt.energy = 0 if n else 3.2
        glow(n)
        p = LW / "tmp" / f"{Path(out).stem}_{i}.png"
        shoot(p, tgt, az, el, dist, fov, size, samples, exposure=0.0 if not n else 1.0)
        tmp.append(p)
        lab.append(f"{ob.name} {tris(ob)} tris  az {az} el {el} dist {dist}{' night' if n else ''}")
    glow(True)
    for o in hid:
        o.hide_render = False
    ob.hide_render = was
    bpy.data.objects.remove(g)
    bpy.data.objects.remove(lo)
    montage(tmp, out, cols, lab)
    for p in tmp:
        p.unlink()


# ------------------------------------------------------------------ the usual end of a script

def publish(site, build, far, views=None, night=(), far_size=1024, extrude=2.5, reach=6.0, ao=5.0, ao_k=.55, notes="", footprint=None, size=(700, 700), cols=3, extra=None, far_keep_uv=False, bake=True, to=350, touch=None, mid=0, wear=None):
    """build(B) fills LOD0, far(B) LOD1 (material FAR, and slot materials that are kept). Flags: --sheet [indices], --no-bake
    touch(l0) may change the finished near form.  bake=False: LOD1 has no textures of its own, only slot materials. to: distance where LOD1 takes over
    Three files: <name>.glb is the hull alone, which is there before the first picture; <name>_near.glb and, with `mid`, <name>_mid.glb are fetched as the
    camera comes near. wear: dirt and floodlight in sheets of their own, dict(N, weight, dirt, floods), see weather.py. mid: distance up to which the near form shows; build() then runs a second time with B.fine = False for the form between `mid` and `to`"""
    name = site.name
    B = LM(f"{name}.l0")
    build(B)
    l0 = B.finish()
    log(f"{l0.name}: {tris(l0)} tris")
    if flag("ground"):              # only the light of its lamps on the street
        if (wear or {}).get("floods"):
            import groundlight
            groundlight.ground_light(l0, wear["floods"]["lamps"], site, SCRATCH, log)
        return
    P = light = None
    if wear:
        import weather as WE
        P = WE.Patches(l0, wear.get("N", 1024), weight=wear.get("weight"))
        if flag("cover") and mid:       # only the check of Patches.cover
            M_ = LM(f"{name}.mid")
            M_.fine = False
            build(M_)
            lm = M_.finish()
            P._find(WE.loops_of(lm.data), [m.name for m in lm.data.materials])
            for o in (l0, lm):
                L = WE.loops_of(o.data)
                k = WE.warped(L) > .015
                log(f"{o.name}: {k.sum()} warped faces, {L['a'][k].sum():.0f} m2")
            return
        light = WE.weather(l0, P, name, True, wear.get("dirt", {}), wear.get("floods"))
        WE.dress(l0, name, light)
        extra = {**(extra or {}), "wear": dict(dirt=f"tex/{name}_w.webp", **(dict(light=f"tex/{name}_l.webp", **light["game"]) if light else {}))}
    elif ao:
        vertex_ao(l0, ao, ao_k)
    if touch and not wear:
        touch(l0)
    only = flag("sheet")
    vs = list(views or [])
    if flag("no-bake"):
        l1 = None
    else:
        F = LM(f"{name}.l1")
        far(F)
        l1 = F.finish(sharp=25)
        log(f"{l1.name}: {tris(l1)} tris")
        if bake:
            bake_far(l0, l1, name, far_size, extrude, reach, keep_uv=far_keep_uv, light=True)
        elif ao:
            vertex_ao(l1, ao, ao_k)
        f = OUT_LANDMARKS / f"{name}.glb"
        forms = [("near", l0, mid or to)]
        if mid:
            M_ = LM(f"{name}.mid")
            M_.fine = False
            build(M_)
            lm = M_.finish()
            log(f"{lm.name}: {tris(lm)} tris")
            if wear:
                WE.weather(lm, P, name, False, wear.get("dirt", {}), wear.get("floods"), light)
            elif ao:
                vertex_ao(lm, ao, ao_k)
            if touch and not wear:
                touch(lm)
            forms.append(("mid", lm, to))
        write_glb(f, [l1])
        pack(f)
        e = entry(f.name, [l1], x=round(site.x, 2), z=round(site.z, 2), heading=round(site.h, 4), base_y=round(site.y, 2), placed_from=site.source,
                  footprint=[round(float(v), 2) for p in (footprint or []) for v in site.to_world(*p)], **(extra or {}))
        e["forms"] = []
        for k, o, d in forms:
            g = OUT_LANDMARKS / f"{name}_{k}.glb"
            write_glb(g, [o])
            pack(g)
            e["forms"].append(dict(glb=g.name, to=d, **entry("", [o])["lods"][0]))
        if notes:
            e["notes"] = notes
        if site.lots:
            e["lots"] = site.lots
        import fcntl
        with open(LW / "manifest.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            manifest(OUT_LANDMARKS, name, {name: e})
            sheets(OUT_LANDMARKS)
        import subprocess  # all hulls once more in one mesh; its numbers and pictures need more than Blender's own Python
        py = SCRATCH / "venv/bin/python"
        for left in (2, 1, 0):          # another building may just be writing one of its pictures
            r = subprocess.run([str(py) if py.exists() else "python3", str(Path(__file__).with_name("atlas.py")), str(OUT_LANDMARKS)], capture_output=True, text=True)
            if r.returncode == 0:
                log(r.stdout.splitlines()[-1])
                break
            log("hulls:", *r.stderr.splitlines()[-1:])
            if not left:
                r.check_returncode()
            time.sleep(8)
    if only is not None and vs:
        idx = [int(k) for k in str(only).split(",")] if only is not True else range(len(vs))
        pictures(l0, LSHEETS / f"{name}.png", [vs[k] for k in idx], size, cols, [j for j, k in enumerate(idx) if k in night])
        if l1 and only is True:
            pictures(l1, LSHEETS / f"{name}_far.png", vs[:3], (500, 500), 3, [j for j in range(3) if j in night])
    return l0, l1


def sheets(folder):
    """`sheets` of the manifest: what every material of the files wears, so that the page unpacks them in a worker and makes each material once (src/world/landmarks.ts).
    A map as in props' `materials`; `glow` = what it gives off, a map or a colour, and how strong"""
    f = folder / "manifest.json"
    d = json.loads(f.read_text())
    srgb = lambda c: "#" + "".join(f"{round(255 * min(1, max(0, x * 12.92 if x <= .0031308 else 1.055 * x ** (1 / 2.4) - .055))):02x}" for x in c[:3])
    out = {}
    for e in d["kinds"].values():
        for g in [e["glb"], *(q["glb"] for q in e.get("forms", ()))]:
            b = (folder / g).read_bytes()
            J = json.loads(b[20:20 + struct.unpack_from("<I", b, 12)[0]])
            tex = lambda t: J["images"][J["textures"][t["index"]].get("extensions", {}).get("EXT_texture_webp", J["textures"][t["index"]])["source"]]["uri"]
            for m in J.get("materials", ()):
                p, o = m.get("pbrMetallicRoughness", {}), {}
                o["color"] = tex(p["baseColorTexture"]) if "baseColorTexture" in p else srgb(p.get("baseColorFactor", (1, 1, 1)))
                if "normalTexture" in m:
                    o["normal"] = tex(m["normalTexture"])
                if "metallicRoughnessTexture" in p:
                    o["orm"] = tex(p["metallicRoughnessTexture"])
                else:
                    o["roughness"], o["metallic"] = round(p.get("roughnessFactor", 1), 3), round(p.get("metallicFactor", 1), 3)
                if any(m.get("emissiveFactor", (0,))):
                    k = m.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)
                    o["glow"] = dict(map=tex(m["emissiveTexture"]), strength=k) if "emissiveTexture" in m else dict(color=srgb(m["emissiveFactor"]), strength=k)
                if m.get("doubleSided"):
                    o["twoSided"] = True
                if "rooms" in m.get("extras", {}):
                    o["rooms"] = m["extras"]["rooms"]
                if m.get("alphaMode") == "MASK":
                    o["cutoff"] = m.get("alphaCutoff", .5)
                if "_far_c." in str(o["color"]) and (folder / o["color"].replace("_far_", "_far0_")).exists():  # small maps first (thin.py), these later
                    o["later"] = {k: o[k] for k in ("color", "normal", "orm") if k in o}
                    if "map" in o.get("glow", ()):
                        o["later"]["glow"] = o["glow"]["map"]
                        o["glow"]["map"] = o["glow"]["map"].replace("_far_", "_far0_")
                    for k in ("color", "normal", "orm"):
                        if k in o:
                            o[k] = o[k].replace("_far_", "_far0_")
                was = out.setdefault(m["name"], o)
                assert was == o, f"{g}: {m['name']} differs from the one of another file: {o} / {was}"
    d["sheets"] = {**out, **{k: v for k, v in d.get("sheets", {}).items() if k.startswith("hulls_")}}
    t = f.with_suffix(".tmp")
    t.write_text(json.dumps(replaces(d), separators=(",", ":")))
    t.replace(f)


def replaces(d):
    """`replaces` at the top of the manifest: which generated buildings the page leaves out, and for which landmark"""
    return {"replaces": {i: n for n, e in d["kinds"].items() for i in e.get("lots", ())}, **{k: v for k, v in d.items() if k != "replaces"}}


def pack(f):
    """meshopt, in place: a third of the size (blender/props/glbpack.py)"""
    import subprocess
    was = f.stat().st_size
    py = SCRATCH / "venv/bin/python"
    subprocess.run([str(py) if py.exists() else "python3", str(Path(__file__).parents[1] / "props/glbpack.py"), str(f)], check=True, stdout=subprocess.DEVNULL)
    log(f"{f.name}: {was / 1e6:.2f} -> {f.stat().st_size / 1e6:.2f} MB")


def far_mat():
    m = bpy.data.materials.get("_far")
    if not m:
        m = bpy.data.materials.new("_far")
        _nt(m)
    return m

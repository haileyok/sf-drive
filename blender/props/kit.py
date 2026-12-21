"""Shared toolkit for the sf-drive prop and landmark scripts (Blender 5.3, headless).

Conventions while modelling: Blender axes, metres, Z up, the prop's FRONT faces -Y, its right-hand side
(seen from behind, i.e. the driver's right) is -X, origin on the ground at the centre of the base.
The glTF exporter (+Y up) and Babylon's loader turn that into y up, +z front, no mirroring.

Builder   collects geometry with natural UVs in metres (so that a family can be packed into one atlas
          with an even texel density) and per-face materials.
bake_family()  packs all atlas faces of many objects, bakes the procedural materials with Cycles into one
          albedo / occlusion-roughness-metallic / normal set and swaps them for a single material.
slot()    materials that must stay separate (lenses, glass, lamps, sign faces) are "slots": they keep their
          own UVs and are never baked.
export()  writes the GLB and updates manifest.json.
sheet()   renders a contact sheet with Cycles.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

SCRATCH = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive"))
sys.path.append(str(SCRATCH / "tools/bpy-site"))  # scipy, pillow, shapely for Blender's Python 3.13

REPO = Path(__file__).resolve().parents[2]
OUT_PROPS = REPO / "public/assets/props"
OUT_LANDMARKS = REPO / "public/assets/landmarks"
WORK = SCRATCH / "work/props"
RAW = SCRATCH / "raw/props"
SHEETS = WORK / "sheets"
for d in (OUT_PROPS, OUT_LANDMARKS, WORK, RAW, SHEETS):
    d.mkdir(parents=True, exist_ok=True)

_t0 = time.time()


def log(*a):
    print(f"[kit {time.time() - _t0:6.1f}s]", *a, flush=True)


def args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def flag(name, default=None):
    """--name value or --name (True)."""
    a = args()
    if f"--{name}" not in a:
        return default
    i = a.index(f"--{name}")
    return a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("--") else True


# ------------------------------------------------------------------ scene

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    try:
        bpy.ops.preferences.addon_enable(module="cycles")
    except Exception:
        pass
    cpu = bool(os.environ.get("SF_CPU"))  # SF_CPU=1: the graphics card is not even asked for
    if not cpu:
        p = bpy.context.preferences.addons["cycles"].preferences
        p.compute_device_type = "OPTIX"
        p.refresh_devices() if hasattr(p, "refresh_devices") else p.get_devices()
        for d in p.devices:
            d.use = d.type == "OPTIX"
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU" if cpu else "GPU"
    s.cycles.samples = 64
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE" if cpu else "OPTIX"
    s.render.film_transparent = False
    s.unit_settings.system = "METRIC"
    return s


def fetch(url, path):
    """Download once (CC0 sources only; list them in docs/CREDITS.md)."""
    import urllib.request
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        path.write_bytes(data)
        log("fetched", url, len(data))
    return path


def polyhaven_hdri(name, res="2k"):
    return fetch(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{res}/{name}_{res}.hdr", RAW / f"hdri/{name}_{res}.hdr")


def polyhaven_tex(name, maps=("diff", "nor_gl", "rough"), res="2k", ext="jpg"):
    return {m: fetch(f"https://dl.polyhaven.org/file/ph-assets/Textures/{ext}/{res}/{name}/{name}_{m}_{res}.{ext}",
                     RAW / f"tex/{name}/{name}_{m}_{res}.{ext}") for m in maps}


# ------------------------------------------------------------------ materials

SLOTS = {}


def _nt(mat):
    try:
        mat.use_nodes = True
    except Exception:
        pass
    return mat.node_tree


def bsdf(mat):
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def srgb(h):
    """'#rrggbb' or (r,g,b) in sRGB 0..1 -> linear rgba."""
    if isinstance(h, str):
        h = h.lstrip("#")
        h = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple((c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in h[:3]) + (1.0,)


def slot(name, color="#808080", rough=0.4, metal=0.0, emit=None, strength=1.0, alpha=1.0, image=None,
         normal=None, orm=None, emit_image=None, double=False, blend=False, coat=0.0, transmission=0.0):
    """A material that survives export under exactly this name."""
    if name in SLOTS and SLOTS[name].name in bpy.data.materials:
        return SLOTS[name]
    m = bpy.data.materials.new(name)
    m.name = name
    nt = _nt(m)
    b = bsdf(m)
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.03
    b.inputs["Transmission Weight"].default_value = transmission
    if emit:
        b.inputs["Emission Color"].default_value = srgb(emit)
        b.inputs["Emission Strength"].default_value = strength

    def tex(img, cs):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img if isinstance(img, bpy.types.Image) else bpy.data.images.load(str(img), check_existing=True)
        t.image.colorspace_settings.name = cs
        return t
    if image:
        t = tex(image, "sRGB")
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if blend:
            nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if emit_image:
        t = tex(emit_image, "sRGB")
        nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = strength
    if normal:
        t = tex(normal, "Non-Color")
        n = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t.outputs["Color"], n.inputs["Color"])
        nt.links.new(n.outputs["Normal"], b.inputs["Normal"])
    if orm:
        link_orm(m, tex(orm, "Non-Color"))
    m.use_backface_culling = not double
    if blend:
        m.surface_render_method = "BLENDED"
    m["slot"] = True
    SLOTS[name] = m
    return m


def link_orm(mat, tex_node, occlusion=True):
    nt = mat.node_tree
    b = bsdf(mat)
    s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_node.outputs["Color"], s.inputs["Color"])
    nt.links.new(s.outputs["Green"], b.inputs["Roughness"])
    nt.links.new(s.outputs["Blue"], b.inputs["Metallic"])
    if occlusion:
        g = bpy.data.node_groups.get("glTF Material Output")
        if not g:
            g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            g.nodes.new("NodeGroupInput")
        gn = nt.nodes.new("ShaderNodeGroup")
        gn.node_tree = g
        nt.links.new(s.outputs["Red"], gn.inputs["Occlusion"])


class PM:
    """Small helper to write procedural (to be baked) materials: every call returns a socket."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.nt = _nt(self.mat)
        self.b = bsdf(self.mat)
        self.co = self.nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]

    def node(self, t, **kw):
        n = self.nt.nodes.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def set(self, inp, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, inp)
        elif isinstance(v, str):
            inp.default_value = srgb(v)
        else:
            inp.default_value = v

    def noise(self, scale, detail=4, rough=0.6, stretch=(1, 1, 1), distortion=0.0, offset=(0, 0, 0)):
        m = self.node("ShaderNodeMapping")
        m.inputs["Scale"].default_value = stretch
        m.inputs["Location"].default_value = offset
        self.link(self.co, m.inputs["Vector"])
        n = self.node("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        n.inputs["Distortion"].default_value = distortion
        self.link(m.outputs[0], n.inputs["Vector"])
        return n.outputs[0]

    def voronoi(self, scale, stretch=(1, 1, 1), feature="F1"):
        m = self.node("ShaderNodeMapping")
        m.inputs["Scale"].default_value = stretch
        self.link(self.co, m.inputs["Vector"])
        n = self.node("ShaderNodeTexVoronoi", feature=feature)
        n.inputs["Scale"].default_value = scale
        self.link(m.outputs[0], n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, v, a, b, lo=0.0, hi=1.0, smooth=True):
        n = self.node("ShaderNodeMapRange", clamp=True)
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        self.set(n.inputs["Value"], v)
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = a, b
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = lo, hi
        return n.outputs[0]

    def math(self, op, a, b=0.0, c=None):
        n = self.node("ShaderNodeMath", operation=op)
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        if c is not None:
            self.set(n.inputs[2], c)
        return n.outputs[0]

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def add(self, a, b):
        return self.math("ADD", a, b)

    def mix(self, f, a, b, blend="MIX"):
        """colour mix"""
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.set(n.inputs[0], f)
        self.set(n.inputs[6], a)
        self.set(n.inputs[7], b)
        return n.outputs[2]

    def mixf(self, f, a, b):
        n = self.node("ShaderNodeMix", data_type="FLOAT")
        self.set(n.inputs[0], f)
        self.set(n.inputs[2], a)
        self.set(n.inputs[3], b)
        return n.outputs[0]

    def ao(self, dist=0.05, samples=16, inside=False):
        n = self.node("ShaderNodeAmbientOcclusion", samples=samples, inside=inside)
        n.inputs["Distance"].default_value = dist
        return n.outputs["AO"]

    def up(self):
        g = self.node("ShaderNodeNewGeometry")
        s = self.node("ShaderNodeSeparateXYZ")
        self.link(g.outputs["Normal"], s.inputs[0])
        return s.outputs[2]

    def height(self):
        s = self.node("ShaderNodeSeparateXYZ")
        self.link(self.co, s.inputs[0])
        return s.outputs[2]

    def edge(self, radius=0.006, samples=8):
        """1 on convex edges, 0 on flat parts (compares the bevelled normal with the real one)."""
        bv = self.node("ShaderNodeBevel", samples=samples)
        bv.inputs["Radius"].default_value = radius
        g = self.node("ShaderNodeNewGeometry")
        d = self.node("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        self.link(bv.outputs[0], d.inputs[0])
        self.link(g.outputs["Normal"], d.inputs[1])
        e = self.ramp(d.outputs["Value"], 0.995, 0.8)
        return self.mul(e, self.ramp(self.ao(radius * 3, 8), 0.45, 0.8))

    def image(self, path, scale=1.0, cs="sRGB", blend=0.25, rot=(0, 0, 0)):
        """box-projected image, `scale` = metres per repeat"""
        m = self.node("ShaderNodeMapping")
        m.inputs["Scale"].default_value = (1 / scale,) * 3
        m.inputs["Rotation"].default_value = rot
        self.link(self.co, m.inputs["Vector"])
        t = self.node("ShaderNodeTexImage", projection="BOX", projection_blend=blend)
        t.image = bpy.data.images.load(str(path), check_existing=True)
        t.image.colorspace_settings.name = cs
        self.link(m.outputs[0], t.inputs["Vector"])
        return t.outputs["Color"]

    def done(self, color, rough, metal=0.0, bump=None, bump_dist=0.002, bump_strength=1.0, bevel=0.003):
        self.set(self.b.inputs["Base Color"], color)
        self.set(self.b.inputs["Roughness"], rough)
        self.set(self.b.inputs["Metallic"], metal)
        nrm = None
        if bevel:
            bv = self.node("ShaderNodeBevel", samples=8)
            bv.inputs["Radius"].default_value = bevel
            nrm = bv.outputs[0]
        if bump is not None:
            bp = self.node("ShaderNodeBump")
            bp.inputs["Distance"].default_value = bump_dist
            bp.inputs["Strength"].default_value = bump_strength
            self.set(bp.inputs["Height"], bump)
            if nrm:
                self.link(nrm, bp.inputs["Normal"])
            nrm = bp.outputs[0]
        if nrm:
            self.link(nrm, self.b.inputs["Normal"])
        return self.mat


# ------------------------------------------------------------------ geometry

def rot(axis, deg):
    return Matrix.Rotation(math.radians(deg), 4, axis)


def tr(x, y, z):
    return Matrix.Translation((x, y, z))


class Builder:
    """Geometry collector. `at` is the current transform, `dens` the texel-density weight of new faces."""

    def __init__(self, name):
        self.name = name
        self.v, self.f, self.uv, self.mi, self.dn, self.mats = [], [], [], [], [], []
        self.at = Matrix.Identity(4)
        self.dens = 1.0
        self.island = 0.0  # running offset keeps islands apart before packing

    def _m(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def raw(self, verts, faces, uvs, mat, islands=None):
        """verts [(x,y,z)], faces [idx...], uvs per face corner in metres."""
        base = len(self.v)
        flip = self.at.determinant() < 0
        self.v += [tuple(self.at @ Vector(p)) for p in verts]
        mi = self._m(mat)
        off = 0 if mat.get("slot") else self.island
        mx = 0.0
        for fc, u in zip(faces, uvs):
            if len(set(fc)) < 3:
                continue
            u = [(p[0] + off, p[1]) for p in u]
            mx = max(mx, max(p[0] for p in u))
            fc = [base + i for i in fc]
            if flip:
                fc, u = fc[::-1], u[::-1]
            self.f.append(fc)
            self.uv.append(u)
            self.mi.append(mi)
            self.dn.append(self.dens)
        if not mat.get("slot"):
            self.island = mx + 1.0
        return base

    # primitives; every one returns None, all UVs in metres unless uv01 is asked for
    def quad(self, a, b, c, d, mat, uv=None):
        """corners counter-clockwise seen from outside: bottom-left, bottom-right, top-right, top-left"""
        w = (Vector(b) - Vector(a)).length
        h = (Vector(d) - Vector(a)).length
        self.raw([a, b, c, d], [[0, 1, 2, 3]], [uv or [(0, 0), (w, 0), (w, h), (0, h)]], mat)

    def poly(self, pts, mat, axis=None, uv=None):
        """planar polygon, counter-clockwise from outside; uv(p)->(u,v) or automatic"""
        P = [Vector(p) for p in pts]
        n = Vector((0, 0, 0))
        for i, p in enumerate(P):
            q = P[(i + 1) % len(P)]
            n += p.cross(q)
        n.normalize()
        ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((0, 1, 0))
        t = ref.cross(n).normalized()
        s = n.cross(t)
        u = [uv(p) for p in P] if uv else [(p.dot(t), p.dot(s)) for p in P]
        if not uv:
            mnx = min(a for a, _ in u)
            u = [(a - mnx, b) for a, b in u]
        self.raw(pts, [list(range(len(pts)))], [u], mat)

    def box(self, c, s, mat, bev=0.0, faces="xXyYzZ", taper=1.0):
        """centre, size; bev chamfers every edge; taper scales the top"""
        hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
        cx, cy, cz = c

        def P(x, y, z):
            k = taper if z > 0 else 1.0
            return (cx + x * k, cy + y * k, cz + z)
        if bev <= 0:
            Q = {"x": [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)],
                 "X": [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
                 "y": [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
                 "Y": [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)],
                 "z": [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)],
                 "Z": [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]}
            for k in faces:
                self.quad(*[P(*p) for p in Q[k]], mat)
            return
        b = min(bev, hx * .98, hy * .98, hz * .98)
        V, idx = [], {}

        def vid(sx, sy, sz, ax):
            k = (sx, sy, sz, ax)
            if k not in idx:
                p = [sx * (hx - (0 if ax == 0 else b)), sy * (hy - (0 if ax == 1 else b)), sz * (hz - (0 if ax == 2 else b))]
                idx[k] = len(V)
                V.append(P(*p))
            return idx[k]
        F = []
        sgn = (-1, 1)
        for ax in range(3):
            o = [(ax + 1) % 3, (ax + 2) % 3]
            for sg in sgn:
                ring = []
                for a, bb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    t = [0, 0, 0]
                    t[ax], t[o[0]], t[o[1]] = sg, a, bb
                    ring.append(vid(*t, ax))
                F.append(ring if sg > 0 else ring[::-1])
        for ax in range(3):  # edge chamfers parallel to ax
            o = [(ax + 1) % 3, (ax + 2) % 3]
            for a in sgn:
                for bb in sgn:
                    t0, t1 = [0] * 3, [0] * 3
                    t0[ax], t1[ax] = -1, 1
                    t0[o[0]] = t1[o[0]] = a
                    t0[o[1]] = t1[o[1]] = bb
                    q = [vid(*t0, o[0]), vid(*t1, o[0]), vid(*t1, o[1]), vid(*t0, o[1])]
                    F.append(q)
        for a in sgn:
            for bb in sgn:
                for cc in sgn:
                    F.append([vid(a, bb, cc, 0), vid(a, bb, cc, 1), vid(a, bb, cc, 2)])
        ctr = Vector(P(0, 0, 0))
        G = []
        for q in F:
            p = [Vector(V[i]) for i in q]
            n = (p[1] - p[0]).cross(p[2] - p[0])
            G.append(q if n.dot(sum(p, Vector()) / len(p) - ctr) > 0 else q[::-1])
        # UV: cross-shaped by dominant axis, one island per side; chamfers join the island of their first face
        U = []
        for q in G:
            p = [Vector(V[i]) - ctr for i in q]
            n = (p[1] - p[0]).cross(p[2] - p[0])
            a = max(range(3), key=lambda i: (round(abs(n[i]), 9), -i))
            sg = 1 if n[a] > 0 else -1
            if a == 0:
                U.append([(sg * w.y + (0 if sg > 0 else 3 * s[1] + 1) + 2 * s[0], w.z) for w in p])
            elif a == 1:
                U.append([(-sg * w.x + (4 * s[1] + 2 * s[0] + 3) * (1 if sg > 0 else 0) - s[0], w.z) for w in p])
            else:
                U.append([(w.x + (0 if sg > 0 else 2 * s[0] + .5), sg * w.y + 3 * s[2] + 2 * s[1] + 1) for w in p])
        mn = min(u[0] for uu in U for u in uu)
        U = [[(u[0] - mn, u[1]) for u in uu] for uu in U]
        self.raw(V, G, U, mat)

    def lathe(self, prof, mat, seg=16, c=(0, 0, 0), a0=0.0, a1=360.0, uv01=False, cap0=False, cap1=False, sy=1.0, phase=0.0):
        """profile [(r,z)] bottom to top (outside on the right when going up), round the z axis"""
        full = abs(a1 - a0) >= 359.9
        n = len(prof)
        V, F, U = [], [], []
        cols = seg if full else seg + 1
        for j in range(cols):
            t = math.radians(a0 + (a1 - a0) * j / seg + phase)
            cs, sn = math.cos(t), math.sin(t)
            V += [(c[0] + r * cs, c[1] + r * sn * sy, c[2] + z) for r, z in prof]
        L = [0.0]
        for i in range(1, n):
            L.append(L[-1] + math.hypot(prof[i][0] - prof[i - 1][0], prof[i][1] - prof[i - 1][1]))
        rm = max(r for r, _ in prof)
        W = rm * math.radians(a1 - a0)
        for j in range(seg):
            j1 = (j + 1) % cols
            for i in range(n - 1):
                a, b, cc, d = j * n + i, j1 * n + i, j1 * n + i + 1, j * n + i + 1
                u0, u1 = W * j / seg, W * (j + 1) / seg
                if uv01:
                    u0, u1 = j / seg, (j + 1) / seg
                uv = [(u0, L[i]), (u1, L[i]), (u1, L[i + 1]), (u0, L[i + 1])]
                if uv01:
                    uv = [(p, q / L[-1]) for p, q in uv]
                q, uq = [a, b, cc, d], uv
                if prof[i][0] < 1e-6:
                    q, uq = [a, cc, d], [uv[0], uv[2], uv[3]]
                elif prof[i + 1][0] < 1e-6:
                    q, uq = [a, b, d], [uv[0], uv[1], uv[3]]
                F.append(q)
                U.append(uq)
        self.raw(V, F, U, mat)
        for on, k, sg in ((cap0, 0, -1), (cap1, n - 1, 1)):
            if on and prof[k][0] > 1e-6:
                ring = [V[j * n + k] for j in range(cols)]
                self.poly(ring if sg > 0 else ring[::-1], mat)

    def cyl(self, p0, p1, r0, r1=None, mat=None, seg=12, cap0=False, cap1=False):
        self.tube([p0, p1], [r0, r0 if r1 is None else r1], mat, seg, cap0, cap1)

    def tube(self, path, radius, mat, seg=8, cap0=False, cap1=False, section=None, twist=0.0, up=None):
        """sweep a circle (or `section` [(x,y)] scaled by radius) along a path, parallel-transported"""
        P = [Vector(p) for p in path]
        n = len(P)
        R = radius if isinstance(radius, (list, tuple, np.ndarray)) else [radius] * n
        T = []
        for i in range(n):
            t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)])
            T.append(t.normalized())
        ref = Vector(up) if up else (Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((0, 1, 0)))
        N = (ref - T[0] * ref.dot(T[0])).normalized()
        sec = section or [(math.cos(2 * math.pi * k / seg), math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        m = len(sec)
        V, L = [], [0.0]
        for i in range(n):
            if i:
                L.append(L[-1] + (P[i] - P[i - 1]).length)
                N = (N - T[i] * N.dot(T[i])).normalized()
            Bn = T[i].cross(N)
            ca, sa = math.cos(twist * i), math.sin(twist * i)
            for x, y in sec:
                x, y = x * ca - y * sa, x * sa + y * ca
                V.append(tuple(P[i] + (N * x + Bn * y) * R[i]))
        per = [0.0]
        for k in range(m):
            a, b = sec[k], sec[(k + 1) % m]
            per.append(per[-1] + math.hypot(a[0] - b[0], a[1] - b[1]))
        rm = max(R)
        F, U = [], []
        for i in range(n - 1):
            for k in range(m):
                k1 = (k + 1) % m
                F.append([i * m + k, i * m + k1, (i + 1) * m + k1, (i + 1) * m + k])
                U.append([(per[k] * rm, L[i]), (per[k + 1] * rm, L[i]), (per[k + 1] * rm, L[i + 1]), (per[k] * rm, L[i + 1])])
        self.raw(V, F, U, mat)
        if cap0 and R[0] > 1e-6:
            self.poly(V[:m][::-1], mat)
        if cap1 and R[-1] > 1e-6:
            self.poly(V[-m:], mat)

    def prism(self, pts, z0, z1, mat, caps=(True, True), sides=True, smooth=True):
        """extrude a counter-clockwise xy polygon from z0 to z1 (use .at to turn it)"""
        m = len(pts)
        if sides:
            V = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
            L = [0.0]
            for k in range(m):
                a, b = pts[k], pts[(k + 1) % m]
                L.append(L[-1] + math.hypot(a[0] - b[0], a[1] - b[1]))
            self.raw(V, [[k, (k + 1) % m, m + (k + 1) % m, m + k] for k in range(m)],
                     [[(L[k], z0), (L[k + 1], z0), (L[k + 1], z1), (L[k], z1)] for k in range(m)], mat)
        if caps[1]:
            self.poly([(x, y, z1) for x, y in pts], mat)
        if caps[0]:
            self.poly([(x, y, z0) for x, y in pts][::-1], mat)

    def sphere(self, c, r, mat, seg=12, rings=8, sz=1.0, z0=-1.0, z1=1.0):
        a0, a1 = math.asin(max(-1, z0)), math.asin(min(1, z1))
        prof = [(r * max(0.0, math.cos(a0 + (a1 - a0) * i / rings)), r * sz * math.sin(a0 + (a1 - a0) * i / rings)) for i in range(rings + 1)]
        prof = [(0.0 if p[0] < 1e-6 * r else p[0], p[1]) for p in prof]
        self.lathe(prof, mat, seg, c)

    def grid(self, fn, nu, nv, mat, uvfn=None, closed_u=False):
        """fn(u,v)->(x,y,z), u and v in 0..1; outside is du x dv"""
        V = [fn(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
        W = nu + 1
        P = [Vector(p) for p in V]
        if not uvfn:
            lu = sum((P[nv // 2 * W + i + 1] - P[nv // 2 * W + i]).length for i in range(nu))
            lv = sum((P[(j + 1) * W + nu // 2] - P[j * W + nu // 2]).length for j in range(nv))
            uvfn = lambda u, v: (u * lu, v * lv)
        F, U = [], []
        for j in range(nv):
            for i in range(nu):
                F.append([j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i])
                U.append([uvfn(i / nu, j / nv), uvfn((i + 1) / nu, j / nv), uvfn((i + 1) / nu, (j + 1) / nv), uvfn(i / nu, (j + 1) / nv)])
        self.raw(V, F, U, mat)

    def mesh_from(self, obj_or_mesh, mat=None):
        me = obj_or_mesh.data if hasattr(obj_or_mesh, "data") else obj_or_mesh
        uvl = me.uv_layers.active
        base_m = [m for m in me.materials]
        groups = {}
        for p in me.polygons:
            groups.setdefault(p.material_index, []).append(p)
        for k, ps in groups.items():
            ids = {}
            F, U = [], []
            for p in ps:
                F.append([ids.setdefault(v, len(ids)) for v in p.vertices])
                U.append([tuple(uvl.data[l].uv) if uvl else (0, 0) for l in p.loop_indices])
            self.raw([tuple(me.vertices[v].co) for v in ids], F, U, mat or base_m[k])

    def finish(self, sharp=35.0, weighted=False, merge=1e-5, collection=None):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        uvl = me.uv_layers.new(name="UVMap")
        flat = np.array([c for u in self.uv for p in u for c in p], dtype=np.float32)
        uvl.data.foreach_set("uv", flat)
        d = me.attributes.new("dens", "FLOAT", "FACE")
        d.data.foreach_set("value", np.array(self.dn, dtype=np.float32))
        me.validate(verbose=False)
        if merge:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
            bmesh.ops.dissolve_degenerate(bm, dist=merge, edges=bm.edges)
            bm.to_mesh(me)
            bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(sharp))
        me.update()
        ob = bpy.data.objects.new(self.name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        if weighted:
            md = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
            md.keep_sharp = True
            apply_mods(ob)
        return ob


def apply_mods(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = ob.name
    bpy.data.meshes.remove(old)
    return ob


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def arc(c, r, a0, a1, n, plane="xz"):
    """points on an arc, degrees"""
    out = []
    for i in range(n + 1):
        t = math.radians(a0 + (a1 - a0) * i / n)
        u, v = r * math.cos(t), r * math.sin(t)
        out.append((c[0] + u, c[1], c[2] + v) if plane == "xz" else (c[0], c[1] + u, c[2] + v) if plane == "yz" else (c[0] + u, c[1] + v, c[2]))
    return out


def rrect(w, h, r, n=4):
    """rounded rectangle, counter-clockwise, centred"""
    pts = []
    for cx, cy, a in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(n + 1):
            t = math.radians(a + 90 * i / n)
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts


# ------------------------------------------------------------------ atlas + bake

def select(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def pack_atlas(objs, margin=0.0015, rotate=True):
    """Scale UVs (metres) by the per-face density, then pack every atlas island of all objects together."""
    for ob in objs:
        me = ob.data
        uvl = me.uv_layers.active
        w = np.empty(len(me.polygons), np.float32)
        me.attributes["dens"].data.foreach_get("value", w)
        uv = np.empty(len(me.loops) * 2, np.float32)
        uvl.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        k = ob.get("dens", 1.0)
        n = np.array([p.loop_total for p in me.polygons])
        is_slot = np.array([bool(m.get("slot")) for m in me.materials])[np.array([p.material_index for p in me.polygons])]
        f = np.where(is_slot, 1.0, w * k)
        uv *= np.repeat(f, n)[:, None]
        uvl.data.foreach_set("uv", uv.ravel())
        me.polygons.foreach_set("select", ~is_slot)
        me.vertices.foreach_set("select", np.zeros(len(me.vertices), bool))
        me.edges.foreach_set("select", np.zeros(len(me.edges), bool))
        for p in me.polygons:
            p.select = not is_slot[p.index]
        me.update()
    select(objs)
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=rotate, rotate_method="AXIS_ALIGNED", scale=True, merge_overlap=False,
                            margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")


def uv_use(objs):
    a = 0.0
    for ob in objs:
        me = ob.data
        uv = me.uv_layers.active.data
        for p in me.polygons:
            if me.materials[p.material_index].get("slot"):
                continue
            q = [uv[i].uv for i in p.loop_indices]
            a += abs(sum(q[i].x * q[(i + 1) % len(q)].y - q[(i + 1) % len(q)].x * q[i].y for i in range(len(q)))) / 2
    return a


def bake_family(objs, name, size=2048, samples=16, normal=True, ground=True, spread=None, ao_dist=0.6, keep_uv=False):
    """Bake all non-slot materials of objs into one PBR texture set and give them the material `name`."""
    import PIL.Image as PI
    s = bpy.context.scene
    if not keep_uv:
        pack_atlas(objs)
        log(f"{name}: atlas use {uv_use(objs):.2f}")
    others = [o for o in s.objects if o not in objs and not o.hide_render]
    for o in others:
        o.hide_render = True
    # stand the objects apart so that they do not shade each other, on a ground plane for contact dirt
    where = [o.matrix_world.copy() for o in objs]
    step = spread or max(max(o.dimensions) for o in objs) * 1.6 + 1
    side = math.ceil(math.sqrt(len(objs)))
    for i, o in enumerate(objs):
        o.matrix_world = Matrix.Translation(((i % side) * step, (i // side) * step, 0)) @ where[i]
    pl = None
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=step * side * 3 + 50, location=(0, 0, -0.004))
        pl = bpy.context.object
    dummy = bpy.data.images.new("_dummy", 8, 8)
    mats = {m for o in objs for m in o.data.materials}
    atlas_mats = [m for m in mats if not m.get("slot")]
    s.world = s.world or bpy.data.worlds.new("w")
    s.world.light_settings.distance = ao_dist
    res = {}

    def run(kind, img, spp):
        nodes = []
        for m in mats:
            t = m.node_tree.nodes.new("ShaderNodeTexImage")
            t.image = dummy if m.get("slot") else img
            for n in m.node_tree.nodes:
                n.select = False
            t.select = True
            m.node_tree.nodes.active = t
            nodes.append((m, t))
        s.cycles.samples = spp
        s.cycles.use_denoising = False
        s.render.bake.margin = 6
        s.render.bake.use_clear = False
        select(objs)
        bpy.ops.object.bake(type=kind, margin=max(4, size // 340), use_clear=False)
        for m, t in nodes:
            m.node_tree.nodes.remove(t)

    def emit(channel):
        img = bpy.data.images.new(f"{name}_{channel}", size, size, float_buffer=True, alpha=False)
        img.colorspace_settings.name = "Non-Color"
        undo = []
        for m in atlas_mats:
            nt = m.node_tree
            b = bsdf(m)
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
            e = nt.nodes.new("ShaderNodeEmission")
            i = b.inputs[channel]
            if i.is_linked:
                nt.links.new(i.links[0].from_socket, e.inputs["Color"])
            else:
                v = i.default_value
                e.inputs["Color"].default_value = tuple(v) if hasattr(v, "__len__") else (v, v, v, 1)
            nt.links.new(e.outputs[0], out.inputs["Surface"])
            undo.append((nt, e, b, out))
        run("EMIT", img, samples)
        for nt, e, b, out in undo:
            nt.nodes.remove(e)
            nt.links.new(b.outputs[0], out.inputs["Surface"])
        a = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(a)
        bpy.data.images.remove(img)
        return a.reshape(size, size, 4)[::-1, :, :3]

    col = emit("Base Color")
    rgh = emit("Roughness")[..., 0]
    met = emit("Metallic")[..., 0]
    img = bpy.data.images.new(f"{name}_ao", size, size, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    run("AO", img, max(64, samples))
    ao = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(ao)
    ao = ao.reshape(size, size, 4)[::-1, :, 0]
    bpy.data.images.remove(img)
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    enc = np.where(col <= .0031308, col * 12.92, 1.055 * np.clip(col, 0, 1) ** (1 / 2.4) - .055)
    d = WORK / "tex"
    d.mkdir(exist_ok=True)
    PI.fromarray(to8(enc)).save(d / f"{name}_albedo.png")
    PI.fromarray(to8(np.stack([ao, rgh, met], -1))).save(d / f"{name}_orm.png")
    res["albedo"], res["orm"] = d / f"{name}_albedo.png", d / f"{name}_orm.png"
    if normal:
        img = bpy.data.images.new(f"{name}_normal", size, size, float_buffer=True, alpha=False)
        img.colorspace_settings.name = "Non-Color"
        run("NORMAL", img, max(24, samples))
        a = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(size, size, 4)[::-1, :, :3].copy()
        a[a.sum(-1) < 1e-4] = (.5, .5, 1)
        bpy.data.images.remove(img)
        PI.fromarray(to8(a)).save(d / f"{name}_normal.png")
        res["normal"] = d / f"{name}_normal.png"
    for o, w in zip(objs, where):
        o.matrix_world = w
    if pl:
        bpy.data.objects.remove(pl)
    for o in others:
        o.hide_render = False
    final = pbr(name, res["albedo"], res["orm"], res.get("normal"))
    for o in objs:
        swap_atlas(o, final)
    log(f"{name}: baked {size}px")
    return final


def swap_atlas(ob, final):
    """all non-slot materials -> final"""
    me = ob.data
    old = list(me.materials)
    idx = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", idx)
    keep = []
    if any(not m.get("slot") or m == final for m in old):
        keep.append(final)
    keep += [m for m in old if m.get("slot") and m != final]
    mp = np.array([keep.index(m) if (m.get("slot") and m != final) else 0 for m in old])
    me.materials.clear()
    for m in keep:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", mp[idx].astype(np.int32))
    if "dens" in me.attributes:
        me.attributes.remove(me.attributes["dens"])
    me.update()


def pbr(name, albedo, orm=None, normal=None, **kw):
    if name in SLOTS:
        SLOTS.pop(name)
    old = bpy.data.materials.get(name)
    if old:
        old.name = name + "_old"
    m = slot(name, image=albedo, orm=orm, normal=normal, **kw)
    return m


# ------------------------------------------------------------------ export

def export(objs, path, quality=88, vcol=False, fmt="WEBP"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    select(objs)
    kw = dict(filepath=str(path), export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
              export_animations=False, export_image_format=fmt, export_image_quality=quality, export_normals=True,
              export_texcoords=True, export_tangents=False, export_materials="EXPORT", export_extras=False,
              export_cameras=False, export_lights=False, export_skins=False, export_morph=False)
    if vcol:
        kw.update(export_vertex_color="ACTIVE", export_all_vertex_colors=False)
    else:
        kw.update(export_vertex_color="NONE")
    bpy.ops.export_scene.gltf(**kw)
    log("exported", path.name, f"{path.stat().st_size / 1e6:.2f} MB", sum(tris(o) for o in objs), "tris")
    return path


def manifest(folder, family, entries):
    """entries: {kind: {"glb":..., "lods":[{"node":..., "tris":..., "slots":[...]}], "size":[w,h,d], ...}} ; replaces this family's
    entries. Locked and written in one step, so builds may run side by side and the game never reads half a file."""
    import fcntl
    f = Path(folder) / "manifest.json"
    with open(f.with_name(".manifest.kit.lock"), "w") as lock:  # not the callers' own lock files: they may already hold those
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(f.read_text()) if f.exists() else {"kinds": {}}
        data["kinds"] = {k: v for k, v in data["kinds"].items() if v.get("family") != family}
        for k, v in entries.items():
            data["kinds"][k] = {"family": family, **v}
        data["kinds"] = dict(sorted(data["kinds"].items()))
        tmp = f.with_name(f".manifest.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, f)


def entry(glb, lods, **extra):
    """manifest entry from a list of LOD objects; size is in Babylon axes [x, y (up), z]"""
    b = [Vector(c) for c in lods[0].bound_box]
    mn = [min(p[i] for p in b) for i in range(3)]
    mx = [max(p[i] for p in b) for i in range(3)]
    return {"glb": glb,
            "lods": [{"node": o.name, "tris": tris(o), "slots": sorted({o.data.materials[p.material_index].name for p in o.data.polygons})} for o in lods],
            "size": [round(mx[0] - mn[0], 3), round(mx[2] - mn[2], 3), round(mx[1] - mn[1], 3)],
            "min": [round(-mx[0], 3), round(mn[2], 3), round(-mx[1], 3)], "max": [round(-mn[0], 3), round(mx[2], 3), round(-mn[1], 3)], **extra}


def from_npz(name, path, mats, shift=(0, 0, 0)):
    """mesh written by model.Model.save -> one object; mats = {mesh name in the file: Blender material}, one slot each"""
    import numpy as np
    d = np.load(path)
    keys = [m for m in mats if f"{m}|v" in d]
    k, V, F, N, Q, C, MI = 0, [], [], [], [], [], []
    for i, m in enumerate(keys):
        v, f, n, q, c = (d[f"{m}|{x}"] for x in "vfnqc")
        V.append(v); F.append(f + k); N.append(n); Q.append(q); C.append(c); MI.append(np.full(len(f), i)); k += len(v)
    V, F, N, Q, C, MI = map(np.concatenate, (V, F, N, Q, C, MI))
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.loops.add(len(F) * 3); me.polygons.add(len(F))
    me.vertices.foreach_set("co", (V + np.array(shift, np.float32)).astype(np.float32).ravel())
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.foreach_set("loop_start", np.arange(len(F)) * 3)
    for m in keys:
        me.materials.append(mats[m])
    me.polygons.foreach_set("material_index", MI)
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", Q[F.ravel()].ravel())
    a = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.concatenate([C, np.ones((len(C), 1))], 1).astype(np.float32).ravel())
    me.update()
    me.validate()
    me.normals_split_custom_set_from_vertices(N)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def vcol(m):
    """multiply the base colour by the vertex colour"""
    nt, b = m.node_tree, bsdf(m)
    a = nt.nodes.new("ShaderNodeVertexColor")
    a.layer_name = "Color"
    x = nt.nodes.new("ShaderNodeMix")
    x.data_type, x.blend_type = "RGBA", "MULTIPLY"
    x.inputs[0].default_value = 1
    s = b.inputs["Base Color"]
    if s.is_linked:
        nt.links.new(s.links[0].from_socket, x.inputs[6])
    else:
        x.inputs[6].default_value = s.default_value
    nt.links.new(a.outputs["Color"], x.inputs[7])
    nt.links.new(x.outputs[2], s)


# ------------------------------------------------------------------ pictures

def world(hdri=None, strength=1.0, rotation=0.0, color=None):
    s = bpy.context.scene
    w = bpy.data.worlds.new("sheet")
    s.world = w
    nt = _nt(w)
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    if hdri:
        e = nt.nodes.new("ShaderNodeTexEnvironment")
        e.image = bpy.data.images.load(str(hdri), check_existing=True)
        m = nt.nodes.new("ShaderNodeMapping")
        m.inputs["Rotation"].default_value = (0, 0, math.radians(rotation))
        c = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(c.outputs["Generated"], m.inputs["Vector"])
        nt.links.new(m.outputs[0], e.inputs["Vector"])
        nt.links.new(e.outputs[0], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = srgb(color or "#a0a8b0")
    bg.inputs["Strength"].default_value = strength


def ground_plane(size=200, color="#77746f", rough=0.85):
    m = bpy.data.materials.new("_ground")
    _nt(m)
    bsdf(m).inputs["Base Color"].default_value = srgb(color)
    bsdf(m).inputs["Roughness"].default_value = rough
    bpy.ops.mesh.primitive_plane_add(size=size)
    p = bpy.context.object
    p.name = "_ground"
    p.data.materials.append(m)
    return p


def shoot(path, target, az, el, dist, fov=35.0, size=(800, 800), samples=64, exposure=0.0, ortho=None):
    """camera at azimuth `az` degrees (0 = in front of the prop, 90 = from its left (+X)), elevation `el`"""
    s = bpy.context.scene
    cam = bpy.data.objects.get("_cam")
    if not cam:
        cam = bpy.data.objects.new("_cam", bpy.data.cameras.new("_cam"))
        s.collection.objects.link(cam)
    s.camera = cam
    a, e = math.radians(az), math.radians(el)
    t = Vector(target)
    p = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    cam.location = p
    cam.rotation_euler = (t - p).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(fov)
    cam.data.clip_end = 20000
    cam.data.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        cam.data.ortho_scale = ortho
    s.render.resolution_x, s.render.resolution_y = size
    s.render.resolution_percentage = 100
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.view_settings.exposure = exposure
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def montage(paths, out, cols=4, labels=None):
    import PIL.Image as PI
    import PIL.ImageDraw as PD
    ims = [PI.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    rows = math.ceil(len(ims) / cols)
    sheet = PI.new("RGB", (w * cols, h * rows), (30, 30, 30))
    d = PD.Draw(sheet)
    for i, im in enumerate(ims):
        x, y = i % cols * w, i // cols * h
        sheet.paste(im, (x, y))
        if labels:
            d.text((x + 8, y + 6), str(labels[i]), fill=(255, 255, 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    log("sheet", out)


def sheet(objs, out, views=((25, 8), (115, 12), (205, 25), (0, 2)), size=(560, 560), samples=48, hdri="kloofendal_48d_partly_cloudy_puresky",
          strength=1.0, cols=None, fov=30.0, zoom=1.0, focus=None, lift=0.0):
    """one row of views per object, one PNG"""
    s = bpy.context.scene
    vis = [o for o in s.objects if o.type == "MESH" and not o.hide_render]
    for o in vis:
        o.hide_render = True
    world(polyhaven_hdri(hdri) if hdri else None, strength)
    g = ground_plane()
    g.location.z = -lift
    tmp, labels = [], []
    (WORK / "tmp").mkdir(exist_ok=True)
    for ob in objs:
        ob.hide_render = False
        b = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        c = sum(b, Vector()) / 8
        r = max((p - c).length for p in b)
        if focus:
            c, r = Vector(focus[:3]), focus[3]
        for v in views:
            p = WORK / "tmp" / f"{Path(out).stem}_{ob.name}_{len(tmp)}.png"
            shoot(p, c, v[0], v[1], r / math.sin(math.radians(fov / 2)) * 0.95 / zoom, fov, size, samples)
            tmp.append(p)
            labels.append(f"{ob.name}  {tris(ob)} tris  az {v[0]}")
        ob.hide_render = True
    for o in vis:
        o.hide_render = False
    bpy.data.objects.remove(g)
    montage(tmp, out, cols or len(views), labels)
    for p in tmp:
        p.unlink()


def save_blend(name):
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / f"{name}.blend"), compress=True)

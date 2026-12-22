"""What rain, soot and lamps leave on a building, in a second set of UVs that its near and middle form share (docs/LANDMARKS.md, "Weather and floodlight").

Every wall that is flat and large is a patch, a rectangle in the atlas; <name>_w.webp says how dark it is there (204 = as clean as the sheet, less = AO, soot,
streaks, damp foot; more = washed, bird dirt), <name>_l.webp what falls on it at night. All smaller pieces have both in their corners: colour, and in alpha the root of
the light; their second UV points to a blank spot. src/world/landmarks.ts shows it, `dress` does the same for Blender and for the far sheets.
"""
import math

from classic import *
from mathutils.bvhtree import BVHTree
import lkit
from lighthue import one_hue
from lkit import _nt

CLEAN = 204
LUX = .0031
R = np.random.default_rng(7)
SKIP = ("window", "glow", "letters", "hands", "precast", "leafage")


def loops_of(me):
    n, m = len(me.loops), len(me.polygons)
    co, no, nr, ce, ar = np.empty(len(me.vertices) * 3, np.float32), np.empty(n, np.int32), np.empty(m * 3, np.float32), np.empty(m * 3, np.float32), np.empty(m, np.float32)
    st, tot, mi = np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", no)
    for k, a in (("normal", nr), ("center", ce), ("area", ar), ("loop_start", st), ("loop_total", tot), ("material_index", mi)):
        me.polygons.foreach_get(k, a)
    assert (np.diff(st) == tot[:-1]).all()
    return dict(p=co.reshape(-1, 3)[no], n=nr.reshape(-1, 3), c=ce.reshape(-1, 3), a=ar, start=st, tot=tot, mi=mi, of=np.repeat(np.arange(m), tot))


def warped(L):
    """how far the corners of each face lie from the plane through its middle"""
    return np.maximum.reduceat(np.abs(((L["p"] - L["c"][L["of"]]) * L["n"][L["of"]]).sum(1)), L["start"])


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fine_noise(shape, step, octaves=2, r=None):
    """0..1 with features of about `step` pixels (y, x)"""
    r = r or R
    h, w = shape
    out, k, s = np.zeros(shape, np.float32), 1.0, 0
    sy, sx = (step, step) if np.isscalar(step) else step
    for _ in range(octaves):
        gh, gw = max(2, int(math.ceil(h / sy)) + 2), max(2, int(math.ceil(w / sx)) + 2)
        g = r.random((gh, gw)).astype(np.float32)
        y, x = np.arange(h) / max(sy, 1e-3), np.arange(w) / max(sx, 1e-3)
        y0, x0 = np.minimum(y.astype(int), gh - 2), np.minimum(x.astype(int), gw - 2)
        fy, fx = np.clip(y - y0, 0, 1)[:, None], np.clip(x - x0, 0, 1)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx
        b = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx
        out += k * (a * (1 - fy) + b * fy)
        s += k
        k *= .55
        sy, sx = max(1, sy / 2.1), max(1, sx / 2.1)
    return out / s


def value_noise(p, size, seed=0):
    """0..1 at the points p, features of `size` metres"""
    q = p / size
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(p), np.float32)
    for k in range(8):
        d = np.array([k & 1, k >> 1 & 1, k >> 2])
        c = i + d
        h = (c[:, 0] * 73856093 ^ c[:, 1] * 19349663 ^ c[:, 2] * 83492791 ^ seed * 2654435761) & 0xffffffff
        h = (h ^ h >> 13) * 1274126177 & 0xffffffff
        out += ((h ^ h >> 16) & 0xffff) / 65535 * np.where(d, f, 1 - f).prod(1)
    return out


class Patches:
    """rectangles in the planes of a near form, and where they lie in the atlas"""

    def __init__(self, ob, N=1024, small=.30, least=2.5, weight=None, near=.32):
        self.N = N
        L = loops_of(ob.data)
        names = [m.name for m in ob.data.materials]
        skip = np.array([any(s in n for s in SKIP) for n in names])
        ok = (L["a"] > small) & ~skip[L["mi"]]
        n = L["n"]
        # the direction to a fifth of a degree
        wall = np.abs(n[:, 2]) < .5
        key = np.where(wall, np.round(np.degrees(np.arctan2(n[:, 1], n[:, 0])) * 5) % 1800, 5000 + np.round(np.degrees(np.arctan2(n[:, 1], n[:, 0])) * (np.hypot(n[:, 0], n[:, 1]) > .02)))
        key = key * 1000 + np.round(np.degrees(np.arcsin(np.clip(n[:, 2], -1, 1))) * 2)
        self.of = np.full(len(n), -1, np.int32)
        self.P = []  # dict(n, u, v, d, rect)
        ks, inv = np.unique(key[ok], return_inverse=True)
        idx = np.nonzero(ok)[0]
        order = np.argsort(inv, kind="stable")
        for g in np.split(idx[order], np.cumsum(np.bincount(inv))[:-1]):
            if L["a"][g].sum() < least:
                continue
            nn = n[g][L["a"][g].argmax()].astype(float)
            nn /= np.linalg.norm(nn)
            u = np.cross((0, 0, 1.0), nn) if abs(nn[2]) < .999 else np.array([1.0, 0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(nn, u)
            d = L["c"][g] @ nn
            o = np.argsort(d)
            cut = [0]
            for k in range(1, len(o)):
                if d[o[k]] - d[o[k - 1]] > .12 or d[o[k]] - d[o[cut[-1]]] > near:
                    cut.append(k)
            for a, b in zip(cut, cut[1:] + [len(o)]):
                q = o[a:b]
                if self._double(g[q], L, u, v, d[q]):  # one face behind another: they cannot share a place on the sheet
                    c = [0] + [k for k in range(1, len(q)) if d[q[k]] - d[q[k - 1]] > .012] + [len(q)]
                    for e, f in zip(c, c[1:]):
                        self._split(g[q[e:f]], L, nn, u, v, least)
                else:
                    self._split(g[q], L, nn, u, v, least)
        # what lies in the same plane, however small: slivers between ornaments would show their three corners
        for k, p in enumerate(self.P):
            i = np.nonzero((self.of < 0) & ~skip[L["mi"]] & (n @ p["n"] > .9995) & (np.abs(L["c"] @ p["n"] - p["d"]) < .025))[0]
            c = np.stack([L["c"][i] @ p["u"], L["c"][i] @ p["v"]], 1)
            self.of[i[(c > p["lo"]).all(1) & (c < p["hi"]).all(1)]] = k
        self._pack(weight)
        from mathutils.bvhtree import BVHTree
        me = ob.data
        self.tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [q.vertices[:] for q in me.polygons])

    def cover(self, P, k):
        """how much of a face (its corners P) lies over what is painted on patch k: on a shell a patch is a narrow strip of its rectangle, and the rest of that is black"""
        c = P.mean(0)
        q = np.concatenate([c[None], *(c + (P - c) * t for t in (.4, .85)), c + ((P + np.roll(P, -1, 0)) / 2 - c) * .85])
        p = self.P[k]
        q = q - np.outer(q @ p["n"] - p["d"], p["n"])       # where the sheet is read
        hit = [self.tree.find_nearest(x.tolist(), .7)[2] for x in q]
        return sum(i is not None and self.of[i] == k for i in hit) / len(hit)

    @staticmethod
    def _double(f, L, u, v, d):
        import shapely
        if d[-1] - d[0] < .012:
            return False
        g = []
        for i in f:
            p = L["p"][L["start"][i]:L["start"][i] + L["tot"][i]]
            g.append(shapely.Polygon(np.stack([p @ u, p @ v], 1)))
        g = shapely.make_valid(np.array(g))
        i, j = shapely.STRtree(g).query(g, predicate="intersects")
        m = (i < j) & (np.abs(d[i] - d[j]) > .012)
        return bool(m.any()) and float(shapely.area(shapely.intersection(g[i[m]], g[j[m]])).sum()) > .02

    def _split(self, f, L, n, u, v, least):
        """one patch for all that hangs together, with gaps of up to 1.5 m"""
        if L["a"][f].sum() < least:
            return
        lo, hi = [], []
        for i in f:
            p = L["p"][L["start"][i]:L["start"][i] + L["tot"][i]]
            q = np.stack([p @ u, p @ v], 1)
            lo.append(q.min(0))
            hi.append(q.max(0))
        lo, hi = np.array(lo), np.array(hi)
        left, groups = np.ones(len(f), bool), []
        while left.any():
            k = np.nonzero(left)[0][0]
            a, b, mem = lo[k].copy(), hi[k].copy(), np.zeros(len(f), bool)
            mem[k] = True
            while True:
                new = left & ~mem & (lo < b + 1.5).all(1) & (hi > a - 1.5).all(1)
                if not new.any():
                    break
                mem |= new
                a, b = np.minimum(a, lo[new].min(0)), np.maximum(b, hi[new].max(0))
            left &= ~mem
            groups.append((a, b, mem))
        for a, b, mem in groups:
            if L["a"][f[mem]].sum() < least or L["a"][f[mem]].sum() < .12 * (b - a).prod():
                continue
            self.of[f[mem]] = len(self.P)
            self.P.append(dict(n=n, u=u, v=v, d=float(np.median(L["c"][f[mem]] @ n)), lo=a, hi=b))

    def _pack(self, weight):
        N, pad = self.N, 2
        size = np.array([p["hi"] - p["lo"] for p in self.P])
        w = np.array([weight(p) if weight else 1.0 for p in self.P])

        def lay(s):
            px = np.ceil(np.minimum(size * (s * w)[:, None], N - 2 * pad - 4)).astype(int).clip(4) + 2 * pad
            turn = px[:, 1] > px[:, 0]
            q = np.where(turn[:, None], px[:, ::-1], px)
            sky = [(0, 0, N)]  # x, y, width: the skyline, from the left
            sky = [(0, 0, 256), (256, 0, N - 256)]
            sky[0] = (0, 20, 256)  # the blank spots
            out = np.zeros((len(px), 2), int)
            for k in np.argsort(-q[:, 1] * 10000 - q[:, 0]):
                a, b = q[k]
                best = None
                for i, (x, y, _) in enumerate(sky):
                    if x + a > N:
                        break
                    j, top, r = i, 0, a
                    while r > 0:
                        top = max(top, sky[j][1])
                        r -= sky[j][2]
                        j += 1
                    if top + b <= N and (best is None or (top + b, x) < best[:2]):
                        best = (top + b, x, i, top)
                if best is None:
                    return None
                _, x, i, top = best
                out[k] = x, top
                new, r = [(x, top + b, a)], a
                j = i
                while r > 0:
                    sx, sy, sw = sky[j]
                    if sw > r:
                        new.append((sx + r, sy, sw - r))
                    r -= sw
                    j += 1
                sky[i:j] = new
            return out, px, turn
        a, b = 1.0, 60.0
        for _ in range(18):
            m = (a * b) ** .5
            a, b = (m, b) if lay(m) else (a, m)
        self.scale = a
        out, px, turn = lay(a)
        for k, p in enumerate(self.P):
            sz = px[k] - 2 * pad
            p |= dict(at=out[k] + pad, px=sz, turn=bool(turn[k]), s=sz / np.maximum(p["hi"] - p["lo"], 1e-6))
        log(f"weather: {len(self.P)} patches, {(size.prod(1)).sum():.0f} m2, {a:.1f} px/m, {px.prod(1).sum() / N ** 2:.2f} of the sheet")

    def uv(self, k, pts):
        """atlas coordinates (0..1, v up) of points on patch k"""
        p = self.P[k]
        q = np.stack([pts @ p["u"], pts @ p["v"]], 1)
        q = (np.clip(q, p["lo"] - .02, p["hi"] + .02) - p["lo"]) * p["s"]
        if p["turn"]:
            q = q[:, ::-1]
        x, y = (p["at"] + q).T
        return np.stack([x / self.N, y / self.N], 1)

    def lay(self, ob, own=True):
        """second UVs for a form: its patches (own), or for the middle form the patches of the near one its faces lie in. Returns the faces that have a patch"""
        me = ob.data
        L = loops_of(me)
        of = self.of if own else self._find(L, [m.name for m in me.materials])
        uv = np.tile(np.array([[8 / self.N, 8 / self.N]]), (len(L["p"]), 1))
        for k in np.unique(of[of >= 0]):
            m = of[L["of"]] == k
            uv[m] = self.uv(k, L["p"][m].astype(float))
        l = me.uv_layers.get("wear") or me.uv_layers.new(name="wear", do_init=False)
        l.data.foreach_set("uv", uv.astype(np.float32).ravel())
        me.uv_layers.active = me.uv_layers[0]
        me.uv_layers[0].active_render = True
        return of

    def _find(self, L, names):
        skip = np.array([any(s in n for s in SKIP) for n in names])
        of = np.full(len(L["a"]), -1, np.int32)
        best = np.full(len(of), 9.0)
        for k, p in enumerate(self.P):
            m = (L["n"] @ p["n"] > .996) & (L["a"] > .12) & ~skip[L["mi"]]
            if not m.any():
                continue
            i = np.nonzero(m)[0]
            d = np.abs(L["c"][i] @ p["n"] - p["d"])
            lo, hi = (np.stack([f.reduceat(L["p"] @ p[x], L["start"])[i] for x in "uv"], 1) for f in (np.minimum, np.maximum))
            q = (d < .5) & (d < best[i]) & (lo > p["lo"] - .6).all(1) & (hi < p["hi"] + .6).all(1)
            of[i[q]], best[i[q]] = k, d[q]
        bad = [f for f in np.nonzero(of >= 0)[0] if self.cover(L["p"][L["start"][f]:L["start"][f] + L["tot"][f]], of[f]) < .6]
        log(f"weather: {len(bad)} of {(of >= 0).sum()} faces of the middle form ({L['a'][bad].sum():.0f} of {L['a'][of >= 0].sum():.0f} m2) hang over the edge of their patch and take the light of their corners")
        of[bad] = -1
        return of


# ------------------------------------------------------------------ baking

def _alone(ob, keep=()):
    s = bpy.context.scene
    hid = [o for o in s.objects if o.type in ("MESH", "LIGHT") and o is not ob and o not in keep and not o.hide_render]
    for o in hid:
        o.hide_render = True
    return hid


def rain_world():
    """a sky that is bright only where rain comes from, 30 to 80 degrees above the horizon"""
    w = bpy.data.worlds.new("_rain")
    w.use_nodes = True
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    t, s, m = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeMapRange")
    m.inputs["From Min"].default_value, m.inputs["From Max"].default_value = .45, .75
    nt.links.new(t.outputs["Generated"], s.inputs[0])
    nt.links.new(s.outputs[2], m.inputs[0])
    nt.links.new(m.outputs[0], bg.inputs["Strength"])
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    return w


def bake_sheet(ob, N, kind, spp, **k):
    """what falls on the patches of ob, N x N x 3, row 0 at the bottom"""
    s = bpy.context.scene
    me = ob.data
    img = bpy.data.images.new("_b", N, N, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    tn = []
    for m in me.materials:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = img
        m.node_tree.nodes.active = t
        tn.append((m, t))
    me.uv_layers.active = me.uv_layers["wear"]
    s.cycles.samples = spp
    s.render.bake.use_selected_to_active = False
    select([ob])
    bpy.ops.object.bake(type=kind, margin=3, use_clear=True, **k)
    me.uv_layers.active = me.uv_layers[0]
    for m, t in tn:
        m.node_tree.nodes.remove(t)
    a = np.empty(N * N * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(N, N, 4)[..., :3].copy()


class Corners:
    """a texel for every corner of a mesh, as vertex_ao has it, for as many bakes as one likes"""

    def __init__(self, ob, want):
        L = loops_of(ob.data)
        self.n = len(L["p"])
        self.want = np.nonzero(want)[0]
        ctr, nrm = L["c"][L["of"]][self.want], L["n"][L["of"]][self.want]
        p = L["p"][self.want]
        # a warped face lies above or below the plane of its middle: a point 2 cm over that plane would be inside the wall and dark
        p = p + (ctr - p) * .22 + nrm * (.02 + warped(L)[L["of"]][self.want])[:, None]
        self.p, self.nrm = p, nrm
        n = len(p)
        self.side = side = int(math.ceil(math.sqrt(max(n, 1))))
        ref = np.where(np.abs(nrm[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        t = np.cross(ref, nrm)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        s = np.cross(nrm, t)
        r = .004
        V = np.stack([p - t * r - s * r, p + t * 3 * r - s * r, p - t * r + s * 3 * r], 1).reshape(-1, 3)
        hm = bpy.data.meshes.new("_corners")
        hm.from_pydata(V.tolist(), [], np.arange(n * 3).reshape(-1, 3).tolist())
        i = np.arange(n)
        e = 1 / side
        c = np.stack([(i % side + .5) * e, (i // side + .5) * e], 1)[:, None]
        uv = c + (np.array([[[0, 0], [2 * e, 0], [0, 2 * e]]]) - e * .66) * .72
        hm.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
        self.ob = bpy.data.objects.new("_corners", hm)
        bpy.context.scene.collection.objects.link(self.ob)
        m = bpy.data.materials.new("_corners")
        self.nt = _nt(m)
        self.img = bpy.data.images.new("_corners", side, side, float_buffer=True, alpha=False)
        self.img.colorspace_settings.name = "Non-Color"
        t = self.nt.nodes.new("ShaderNodeTexImage")
        t.image = self.img
        self.nt.nodes.active = t
        hm.materials.append(m)
        self.ob.visible_shadow = self.ob.visible_diffuse = False

    def bake(self, kind, spp, fill=1.0, **k):
        s = bpy.context.scene
        s.cycles.samples = spp
        s.render.bake.use_selected_to_active = False
        select([self.ob])
        bpy.ops.object.bake(type=kind, margin=0, use_clear=False, **k)
        a = np.empty(self.side ** 2 * 4, np.float32)
        self.img.pixels.foreach_get(a)
        out = np.full((self.n, 3), fill, np.float32)
        out[self.want] = a.reshape(-1, 4)[:len(self.want), :3]
        return out

    def free(self):
        bpy.data.objects.remove(self.ob)
        bpy.data.images.remove(self.img)


def lamps(spec, site_z=None):
    """floodlights: dicts with at, to, cd (candela in the middle of the beam) or lm (lumen), cone (degrees), blend, size (m), color; area=(w, h): a glowing panel"""
    out = []
    for q in spec:
        if "area" in q:
            l = bpy.data.lights.new("_flood", "AREA")
            l.shape, l.size, l.size_y = "RECTANGLE", *q["area"]
            l.spread = math.radians(q.get("cone", 180))
        else:
            l = bpy.data.lights.new("_flood", "SPOT" if q.get("cone", 90) < 180 else "POINT")
            l.shadow_soft_size = q.get("size", .25)
            if l.type == "SPOT":
                l.spot_size, l.spot_blend = math.radians(q.get("cone", 90)), q.get("blend", .7)
        l.energy = q["cd"] * 4 * math.pi if "cd" in q else q["lm"]  # one watt of Blender's stands for one lumen: a bake then gives lux / pi
        l.color = srgb(q["color"])[:3] if "color" in q else (1, 1, 1)
        o = bpy.data.objects.new("_flood", l)
        bpy.context.scene.collection.objects.link(o)
        o.location = q["at"]
        o.rotation_euler = (Vector(q["to"]) - Vector(q["at"])).to_track_quat("-Z", "Y").to_euler()
        out.append(o)
    return out


def paved(rects):
    """the pavement under a canopy, x0, y0, x1, y1, z, which throws the light of its lamps back at the lining; only there while the lamps are"""
    out = []
    for x0, y0, x1, y1, z in rects:
        me = bpy.data.meshes.new("_floor")
        me.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
        m = bpy.data.materials.new("_floor")
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs
        b["Base Color"].default_value, b["Roughness"].default_value = (.36, .34, .31, 1), 1
        me.materials.append(m)
        o = bpy.data.objects.new("_floor", me)
        bpy.context.scene.collection.objects.link(o)
        out.append(o)
    return out


def street(p, lo=13.0, up=.5):
    """weight of a patch for who stands in the street: walls that begin below lo count full, those higher up less, roofs and soffits little"""
    z = (p["lo"][1] * p["v"] + p["d"] * p["n"])[2]
    n = p["n"][2]
    return .16 if n > .5 else .3 if n < -.5 else 1.0 if z < lo else up


def zones(P, sheet):
    """how much light the walls get, by side and height, for the log"""
    out = {}
    for p in P.P:
        if abs(p["n"][2]) > .4 or p["s"].min() <= 0:
            continue
        (x, y), (a, e) = p["at"], p["px"]
        cut = sheet[y:y + (a if p["turn"] else e), x:x + (e if p["turn"] else a)].max(-1)
        cut = cut.T if p["turn"] else cut
        side = "front right back left".split()[int(round(math.degrees(math.atan2(p["n"][0], -p["n"][1])) / 90)) % 4]
        zz = (np.arange(cut.shape[0]) + .5) / p["s"][1] + (p["lo"][1] * p["v"] + p["d"] * p["n"])[2]
        for lo, hi in ((0, 6), (6, 14), (14, 30), (30, 48), (48, 90)):
            m = (zz >= lo) & (zz < hi)
            if m.any():
                q = out.setdefault((side, lo), [0.0, 0.0])
                k = 1 / p["s"].prod()
                q[0] += float(cut[m].sum()) * k
                q[1] += m.sum() * cut.shape[1] * k
    for side in "front right back left".split():
        log("  lux", side, " ".join(f"{lo}m:{v[0] / v[1] * math.pi:.0f}" for (s, lo), v in sorted(out.items()) if s == side))


# ------------------------------------------------------------------ dirt

def dark(b):
    """brightness 0..1.25 -> what the albedo is multiplied with: soot is brown"""
    return np.clip(b, 0, 1.25)[..., None] ** np.array([.90, 1.0, 1.14])


class Below:
    """how far down the next floor, ledge or the ground is"""

    def __init__(self, ob, name):
        me = ob.data
        me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        try:
            z = np.load(SCRATCH / f"work/landmarks/ctx/{name}.npz")
            G = np.concatenate([z[k].reshape(-1, 3) for k in z.files])
        except FileNotFoundError:
            G = np.zeros((0, 3))
        self.t = BVHTree.FromPolygons(np.concatenate([V, G]).tolist(), np.concatenate([T.reshape(-1, 3), np.arange(len(G)).reshape(-1, 3) + len(V)]).tolist())

    def __call__(self, p, n, out=.10, most=4.0):
        q = p + n * out
        h = np.full(len(p), most, np.float32)
        dn = Vector((0, 0, -1))
        for i, o in enumerate(q.tolist()):
            r = self.t.ray_cast(o, dn, most)
            if r[0]:
                h[i] = r[3]
        return h


def up2(a, shape):
    """a coarse grid, straight between its points"""
    h, w = shape
    y, x = np.linspace(0, a.shape[0] - 1, h), np.linspace(0, a.shape[1] - 1, w)
    y0, x0 = np.minimum(y.astype(int), max(a.shape[0] - 2, 0)), np.minimum(x.astype(int), max(a.shape[1] - 2, 0))
    y1, x1 = np.minimum(y0 + 1, a.shape[0] - 1), np.minimum(x0 + 1, a.shape[1] - 1)
    fy, fx = (y - y0)[:, None], (x - x0)[None]
    return (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy


def patch_dirt(P, p, ao, soot, rain, below, w):
    """brightness of one patch, rows from below. w: strength, blocks=(length, height, how different), repairs per 100 m2"""
    H, W = ao.shape
    sx, sy = p["s"]
    z0 = (p["lo"][1] * p["v"] + p["d"] * p["n"])[2]
    wall = abs(p["n"][2]) < .5
    k = w.get("strength", 1.0)
    b = 1 - w.get("ao", .55) * (1 - ao)
    b *= 1 - .42 * k * smooth(1 - soot, .15, .95) * (.6 + .8 * fine_noise((H, W), .9 * sx))
    b *= 1 + .07 * (fine_noise((H, W), 2.6 * sx, 3) - .5) + .07 * (fine_noise((H, W), .25 * sx + 1, 2) - .5)
    if wall:
        a = max(1, int(round(.22 * sy)))
        up = np.concatenate([rain[a:], np.repeat(rain[-1:], a, 0)])[:H]
        dn = np.concatenate([np.repeat(rain[:1], a, 0), rain])[:H]
        edge = smooth(up - dn, .18, .55)                                       # the underside of a sill or a cornice
        b *= 1 - .26 * k * smooth(1 - rain, .25, .9) * (.5 + 1.0 * fine_noise((H, W), 1.4 * sx, 3))  # what no rain reaches keeps its film
        side = np.abs(np.gradient(up2(edge[::1], (H, W)), axis=1)) * max(2.0, .12 * sx)
        amp = fine_noise((1, W), (1, max(1.2, .11 * sx)), 2)[0] ** 2.2 * 2.3 * (.35 + 1.3 * fine_noise((1, W), (1, 1.1 * sx))[0])
        L = (.25 + 3.0 * fine_noise((1, W), (1, max(1.5, .3 * sx)))[0] ** 2.5) * sy
        wide = fine_noise((1, W), (1, max(2.0, .42 * sx)), 3)[0] ** 1.8 * 1.5
        for src, L, f in ((np.clip(edge * amp + .9 * np.clip(side, 0, 1) * (amp > .15), 0, 1.3), L, .46), (edge * wide, (.4 + 3.2 * fine_noise((1, W), (1, .9 * sx))[0] ** 1.5) * sy, .30)):
            S, run = np.zeros((H, W), np.float32), np.zeros(W, np.float32)
            for y in range(H - 1, -1, -1):
                run = np.maximum(src[y], run * np.exp(-1 / L))
                S[y] = run
            S *= .7 + .6 * fine_noise((H, W), (.8 * sy, max(1.2, .06 * sx)), 2)
            b *= 1 - f * k * np.clip(S, 0, 1.15)
        # height above the ground, for the foot below and for the birds: they don't sit on steps and plinths
        q = 6
        U, V = np.meshgrid((np.arange(0, W + q, q) + .5) / sx + p["lo"][0], (np.arange(0, H + q, q) + .5) / sy + p["lo"][1])
        pts = U[..., None] * p["u"] + V[..., None] * p["v"] + p["d"] * p["n"]
        h = up2(below(pts.reshape(-1, 3), p["n"]).reshape(U.shape), ((U.shape[0] - 1) * q, (U.shape[1] - 1) * q))[:H, :W]
        # birds sit on ledges
        n = int(edge.sum() / max(sx * a, 1) / 7)
        ys, xs = np.nonzero((edge > .6) & (h > 1.2))
        for _ in range(min(n, 40) if len(ys) else 0):
            q = R.integers(len(ys))
            l, r = int(R.uniform(.12, .7) * sy) + 1, max(.5, R.uniform(.015, .05) * sx)
            yy = np.arange(max(0, ys[q] - l), ys[q] + 1)
            g = np.exp(-((np.arange(W) - xs[q]) / r) ** 2)
            b[yy] += .16 * g[None] * np.linspace(.3, 1, len(yy))[:, None]
        # the foot: damp, splashed, scuffed
        nz = fine_noise((H, W), (.35 * sy, .5 * sx), 3)
        b *= 1 - k * (.30 * np.exp(-h / .16) + .22 * np.exp(-h / (.35 + 1.1 * nz)) * (.5 + nz))
        if "splash" in w:  # rain thrown up from the pavement: a darker band with a ragged top, single drops above it
            hs, s = w["splash"]
            top = hs * (.8 + .4 * fine_noise((1, W), (1, max(2.0, .5 * sx)), 2)[0])[None]
            drop = smooth(fine_noise((H, W), max(1.5, .025 * sx), 1), .62, .78) * np.exp(-np.clip(h - top, 0, None) / .12)
            b *= 1 - s * np.maximum(smooth(top - h, -.02, .04) * (.75 + .25 * nz), .8 * drop)
            chip = smooth(fine_noise((H, W), max(1.5, .04 * sx), 1), .80, .86) * np.exp(-h / .30)     # knocked off near the pavement, the plaster dark below
            b *= 1 - .9 * s * chip
    else:
        b *= 1 - .16 * k * fine_noise((H, W), 1.1 * sx, 3)
    if "blocks" in w and wall:
        l, h, d, *q = w["blocks"]
        zz = (np.arange(H) + .5) / sy + z0
        row = np.floor((zz - (q[0] if q else 0)) / h).astype(int)
        uu = (np.arange(W) + .5) / sx + p["lo"][0]
        c = np.floor(uu[None] / l + .5 * (row[:, None] % 2)).astype(int)
        t = R.random((97, 193)).astype(np.float32)
        b *= 1 + d * 2 * (t[row[:, None] % 97, c % 193] - .5)
    if "lifts" in w and wall:  # cast concrete: the joint between two pours, dirt that hangs in it, lime that ran out of it
        h, d = w["lifts"]
        y = ((np.arange(H) + .5) / sy + z0)[:, None] / h + .02 * (fine_noise((H, W), (1e6, 2.0 * sx), 2) - .5)
        f = (y - np.floor(y)) * h
        t = R.random(211).astype(np.float32)[np.floor(y).astype(int) % 211]
        b *= 1 + d * 1.4 * (t - .5)
        e = max(.03, .6 / sy)
        b *= 1 - d * 3.0 * np.exp(-(np.minimum(f, h - f) / e) ** 2) * (.25 + 1.1 * fine_noise((H, W), (.5 * sy, 1.3 * sx), 2))
        b *= 1 + d * 1.5 * np.exp(-(h - f) / .30) * smooth(fine_noise((H, W), (1.2 * sy, .5 * sx), 3), .5, .8)
    for _ in range(R.poisson(w.get("repairs", 1.5) * H * W / sx / sy / 100)):
        x, y, dx, dy = R.uniform(0, W), R.uniform(0, H), R.uniform(.12, .7) * sx, R.uniform(.10, .5) * sy
        ys, xs = slice(int(max(0, y - dy)), int(y + dy) + 1), slice(int(max(0, x - dx)), int(x + dx) + 1)
        yy, xx = np.meshgrid(np.arange(H)[ys], np.arange(W)[xs], indexing="ij")
        if yy.size:
            m = (np.abs((yy - y) / dy) ** 5 + np.abs((xx - x) / dx) ** 5 + .5 * (fine_noise(yy.shape, .2 * sx + 1) - .5)) < 1
            b[ys, xs] *= 1 + m * R.choice([-.07, -.05, .05, .08])
    return np.clip(b, .18, 1.22)


def sunk(ob, L):
    """moves the letters of `lm_engraved` 4 cm behind their wall for the time of the bake, sides and all: an edge left standing out would smear the wall round
    every letter. Returns where everything was, or None"""
    me = ob.data
    k = [i for i, m in enumerate(me.materials) if m.name.startswith("lm_engraved")]
    if not k:
        return None
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    f = np.nonzero(np.isin(L["mi"], k))[0]
    new, c, n = co.copy(), L["c"][f], L["n"][f]
    for i, q in enumerate(f):       # the fronts have by far the most area of what stands within 1.2 m and looks to no side of this face
        near = np.abs(c - c[i]).max(1) < 1.2
        d = np.unique(n[near].round(1), axis=0, return_inverse=True)
        w = np.bincount(d[1].ravel(), L["a"][f][near])
        t = d[0][w.argmax()]
        for v in me.polygons[int(q)].vertices:
            new[v] = co[v] - t / np.linalg.norm(t) * .04
    me.vertices.foreach_set("co", new.ravel())
    me.update()
    return co.ravel()


def joined(L, has, light, lo=.8):
    """corners without a patch that meet in one place and look nearly the same way get one light: a shell or a rippled wall would show every face otherwise"""
    i = np.nonzero(~has)[0]
    if not len(i):
        return light
    _, g = np.unique((L["p"][i] / .02).round().astype(np.int64), axis=0, return_inverse=True)
    g = g.ravel()
    o = np.argsort(g, kind="stable")
    n, a, out = L["n"][L["of"]][i][o], np.sqrt(L["a"][L["of"]][i][o]), light.copy()
    ends = np.cumsum(np.bincount(g))
    val, res = light[i][o], light[i][o].copy()
    for b, e in zip(np.r_[0, ends[:-1]], ends):
        if e - b > 1:
            w = np.clip(n[b:e] @ n[b:e].T - lo, 0, None) * a[b:e]
            res[b:e] = w @ val[b:e] / np.maximum(w.sum(1, keepdims=True), 1e-9)
    out[i[o]] = res
    return out


def weather(ob, P, name, own=True, w={}, floods=None, W=None):
    """puts dirt and light on a form. The near one (own) makes the two sheets as well. W: what the near form's call returned, for the middle form"""
    s = bpy.context.scene
    me = ob.data
    s.cycles.use_denoising = False
    s.world = s.world or bpy.data.worlds.new("w")
    old = s.world
    of = P.lay(ob, own)
    L = loops_of(me)
    names = [m.name for m in me.materials]
    pane = np.array([any(q in n for q in SKIP) for n in names])[L["mi"]][L["of"]]
    has = (of >= 0)[L["of"]]
    lights = [*lamps(floods["lamps"]), *paved(floods.get("floor", ()))] if floods else []
    C = Corners(ob, ~has)
    flat = sunk(ob, L)                  # letters cut into a wall lie on it and must not shade it
    if flat is not None:                # nor may they be painted into its place on the sheet while they are inside it
        cut = np.array(["lm_engraved" in n for n in names])[L["mi"]][L["of"]]
        lay = np.empty(len(cut) * 2, np.float32)
        me.uv_layers["wear"].data.foreach_get("uv", lay)
        me.uv_layers["wear"].data.foreach_set("uv", np.where(cut[:, None], 8 / P.N, lay.reshape(-1, 2)).astype(np.float32).ravel())
    hid = _alone(ob, (C.ob, *lights))
    lkit.glow(False)
    for o in lights:
        o.hide_render = True
    got, sheet = {}, {}
    N = P.N
    few = min(1.0, 1200 / N)  # a large sheet needs fewer rays per texel
    for k, dist, spp in (("ao", 5.0, 72), ("soot", .45, 48)):
        old.light_settings.distance = dist
        got[k] = C.bake("AO", spp)[:, 0]
        if own:
            C.ob.hide_render = True
            sheet[k] = bake_sheet(ob, N, "AO", int(spp * few))[..., 0]
            C.ob.hide_render = False
    rw = rain_world()
    s.world = rw
    got["rain"] = C.bake("DIFFUSE", 64, pass_filter={"DIRECT"})[:, 0]
    if own:
        C.ob.hide_render = True
        sheet["rain"] = bake_sheet(ob, N, "DIFFUSE", int(64 * few), pass_filter={"DIRECT"})[..., 0]
        C.ob.hide_render = False
    # an open wall and an open roof
    nw = rain_open()
    s.world = old
    bpy.data.worlds.remove(rw)
    if lights:
        for o in lights:
            o.hide_render = False
        dk = bpy.data.worlds.new("_dark")
        dk.use_nodes = True
        next(n for n in dk.node_tree.nodes if n.type == "BACKGROUND").inputs["Strength"].default_value = 0
        s.world = dk
        s.cycles.diffuse_bounces = 3
        got["light"] = joined(L, has, C.bake("DIFFUSE", 200, fill=0.0, pass_filter={"DIRECT", "INDIRECT"}))
        if own:
            C.ob.hide_render = True
            sheet["light"] = bake_sheet(ob, N, "DIFFUSE", int(260 * few), pass_filter={"DIRECT", "INDIRECT"})
        s.world = old
        bpy.data.worlds.remove(dk)
    lkit.glow(True)
    C.free()
    if flat is not None:
        me.uv_layers["wear"].data.foreach_set("uv", lay)
    for o in lights:
        bpy.data.objects.remove(o)
    for o in hid:
        o.hide_render = False
    # ---- corners
    n = L["n"][L["of"]]
    open_ = np.interp(n[:, 2], *nw)
    rain = np.clip(got["rain"] / np.maximum(open_, .02), 0, 1)
    rain[open_ < .02] = 0
    k = w.get("strength", 1.0)
    below = Below(ob, name)
    b = 1 - w.get("ao", .55) * np.where(pane, .5, 1) * (1 - np.clip(got["ao"], 0, 1))
    p = L["p"].astype(float)
    stone = ~pane & ~has
    q = np.nonzero(stone)[0]
    d = 1 - .38 * k * smooth(1 - got["soot"][q], .15, .95) * (.6 + .8 * value_noise(p[q], .5))
    d *= 1 - .18 * k * smooth(1 - rain[q], .3, .95) * (.5 + value_noise(p[q], .9, 3))
    d *= 1 - .22 * k * smooth(n[q, 2], .35, .9) * (.4 + 1.1 * value_noise(p[q], .35, 5))      # dust and moss on top of ledges
    d *= 1 + .06 * (value_noise(L["c"][L["of"]][q].astype(float), .31, 9) - .5)                   # no two pieces alike
    side = np.abs(n[q, 2]) < .6
    h = np.full(len(q), 4.0, np.float32)
    h[side] = below(p[q][side], n[q][side])
    nz = value_noise(p[q], .5, 11)
    d *= 1 - k * (.26 * np.exp(-h / .16) + .20 * np.exp(-h / (.35 + 1.1 * nz)) * (.5 + nz))
    b[q] *= d
    b[has] = 1
    c = np.empty(len(b) * 4, np.float32)
    ca = me.color_attributes["Col"].data
    ca.foreach_get("color", c)
    c = c.reshape(-1, 4)
    c[:, :3] *= dark(b)
    # ---- the sheets
    if own:
        S = np.full((N, N), CLEAN / 255, np.float32)
        for i, p_ in enumerate(P.P):
            (x, y), (a, e) = p_["at"], p_["px"]
            cut = (slice(y, y + a), slice(x, x + e)) if p_["turn"] else (slice(y, y + e), slice(x, x + a))
            get = lambda q: q[cut].T if p_["turn"] else q[cut]
            wall = float(np.interp(p_["n"][2], *nw))
            t = patch_dirt(P, p_, np.clip(get(sheet["ao"]), 0, 1), np.clip(get(sheet["soot"]), 0, 1), np.clip(get(sheet["rain"]) / max(wall, .02), 0, 1), below, w)
            t = t * CLEAN / 255
            grow = (slice(y - 2, y + (a if p_["turn"] else e) + 2), slice(x - 2, x + (e if p_["turn"] else a) + 2))
            S[grow] = np.pad(t.T if p_["turn"] else t, 2, mode="edge")
        import PIL.Image as PI
        f = lkit.TEX / f"{name}_w.webp"
        PI.fromarray((np.clip(S[::-1], 0, 1) * 255 + .5).astype(np.uint8)).convert("RGB").save(f, quality=w.get("q", 72), method=6)
        log(f"{f.name}: {f.stat().st_size / 1e3:.0f} kB, mean {S.mean() * 255 / CLEAN:.2f}")
    light = None
    if lights:
        g = got["light"]
        # undersides are black with soot and the fittings are shielded: without this every cornice glows from below
        dim = lambda z: 1 - (1 - floods.get("under", .45)) * smooth(-z, .5, .85)
        g = g * dim(n[:, 2])[:, None]
        if own:
            l = sheet["light"]
            for p_ in P.P:
                if p_["n"][2] < -.5:
                    (x, y), (a, e) = p_["at"], p_["px"]
                    l[y:y + (a if p_["turn"] else e), x:x + (e if p_["turn"] else a)] *= float(dim(np.array(p_["n"][2])))
            lum = np.concatenate([l[l.sum(-1) > 0].max(-1), g[stone].max(-1)])
            top = float(np.percentile(lum, 99.5))
            zones(P, l)
            light = dict(top=top, lux=top * math.pi, color=floods.get("color", "#ffffff"))
            lt = np.sqrt(np.clip(l / top, 0, 1))
            h = one_hue(lt.astype(float) ** 2)       # what the game multiplies the picture with; everything here goes on in full colour
            light["game"] = dict(lux=round(light["lux"] * h["scale"], 1), color=h["color"], one=True) if h["one"] else dict(lux=round(light["lux"], 1), color=light["color"])
            pal = hues(g[stone])
            light["pal"] = pal
            for i, q in enumerate(pal):
                lt[0:16, i * 16:i * 16 + 16] = np.sqrt(q)
            import PIL.Image as PI
            f = lkit.TEX / f"{name}_l.webp"
            im = PI.fromarray((np.clip(lt[::-1], 0, 1) * 255 + .5).astype(np.uint8))
            M_ = floods.get("size", N)
            im.resize((M_, M_), PI.BOX).save(f, quality=82, method=6)
            log(f"{f.name}: {f.stat().st_size / 1e3:.0f} kB, brightest {light['lux']:.0f} lux, half of what is lit above {np.median(lum[lum > top * .02]) * math.pi:.0f}")
        else:
            light = W
        m = g.max(-1)
        c[:, 3] = np.where(has, 1, np.sqrt(np.clip(m / light["top"], 0, 1)))
        pal = light["pal"]
        if len(pal) > 1:
            uv = np.empty(len(b) * 2, np.float32)
            me.uv_layers["wear"].data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
            fl = np.add.reduceat(g, L["start"])
            i = np.argmin(((fl / np.maximum(fl.max(-1, keepdims=True), 1e-9))[:, None] - pal[None]).__pow__(2).sum(-1), 1)[L["of"]]
            uv[~has, 0] = (i[~has] * 16 + 8) / N
            me.uv_layers["wear"].data.foreach_set("uv", uv.ravel())
    else:
        c[:, 3] = 1
    ca.foreach_set("color", c.ravel())
    if flat is not None:
        me.vertices.foreach_set("co", flat)
    me.update()
    log(f"{ob.name}: {has.mean():.2f} of the corners lie in patches, AO {got['ao'][~has].mean():.2f}, rain {rain[~has].mean():.2f}")
    return light


def hues(g):
    """up to 16 tints that stand for the colours of the light on small pieces"""
    m = g.max(-1)
    t = g[m > m.max() * .02] / m[m > m.max() * .02][:, None] if m.max() > 0 else np.ones((1, 3))
    if not len(t) or np.ptp(t, 0).max() < .06:
        return np.ones((1, 3), np.float32)
    r = np.random.default_rng(1)
    c = t[r.integers(len(t), size=16)]
    for _ in range(12):
        i = np.argmin(((t[:, None] - c[None]) ** 2).sum(-1), 1) if len(t) < 60000 else np.argmin(((t[::len(t) // 60000 + 1, None] - c[None]) ** 2).sum(-1), 1)
        q = t if len(t) < 60000 else t[::len(t) // 60000 + 1]
        c = np.array([q[i == k].mean(0) if (i == k).any() else c[k] for k in range(16)])
    return c.astype(np.float32)


def rain_open():
    """what the rain sky gives an open surface, by how far its normal looks up"""
    z = np.linspace(-1, 1, 41)
    el, az = np.meshgrid(np.radians(np.arange(.5, 90)), np.radians(np.arange(1, 360, 2)), indexing="ij")
    f = np.clip((np.sin(el) - .45) / .3, 0, 1) * np.cos(el)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    out = [float((f * np.clip(d @ np.array([math.sqrt(max(0, 1 - q * q)), 0, q]), 0, None)).sum() * math.radians(1) * math.radians(2) / math.pi) for q in z]
    return z, np.array(out)


# ------------------------------------------------------------------ in Blender

def dress(ob, name, light=None, night=2.0):
    """the materials of ob multiplied with the sheet of dirt, and giving off what the floodlights throw on them"""
    import bpy as b_
    w = b_.data.images.load(str(lkit.TEX / f"{name}_w.webp"), check_existing=False)
    w.colorspace_settings.name = "Non-Color"
    l = None
    if light:
        l = b_.data.images.load(str(lkit.TEX / f"{name}_l.webp"), check_existing=False)
        l.colorspace_settings.name = "Non-Color"
    for m in ob.data.materials:
        if m.get("worn") or any(s in m.name for s in ("glow", "window")):
            continue
        m["worn"] = True
        nt, bs = m.node_tree, bsdf(m)
        N = nt.nodes.new
        uv, tx = N("ShaderNodeUVMap"), N("ShaderNodeTexImage")
        uv.uv_map = "wear"
        tx.image = w
        nt.links.new(uv.outputs[0], tx.inputs[0])
        sep = N("ShaderNodeCombineColor")
        for i, e in enumerate((.90, 1.0, 1.14)):
            d, p = N("ShaderNodeMath"), N("ShaderNodeMath")
            d.operation, p.operation = "DIVIDE", "POWER"
            d.inputs[1].default_value, p.inputs[1].default_value = CLEAN / 255, e
            nt.links.new(tx.outputs[0], d.inputs[0])
            nt.links.new(d.outputs[0], p.inputs[0])
            nt.links.new(p.outputs[0], sep.inputs[i])
        x = N("ShaderNodeMix")
        x.data_type, x.blend_type, x.clamp_result = "RGBA", "MULTIPLY", False
        x.inputs[0].default_value = 1
        i = bs.inputs["Base Color"]
        nt.links.new(i.links[0].from_socket, x.inputs[6])
        nt.links.new(sep.outputs[0], x.inputs[7])
        nt.links.new(x.outputs[2], i)
        if not l:
            continue
        tl, vc = N("ShaderNodeTexImage"), N("ShaderNodeVertexColor")
        tl.image = l
        vc.layer_name = "Col"
        nt.links.new(uv.outputs[0], tl.inputs[0])
        a, sq, k = N("ShaderNodeVectorMath"), N("ShaderNodeVectorMath"), N("ShaderNodeVectorMath")
        a.operation, sq.operation, k.operation = "SCALE", "MULTIPLY", "MULTIPLY"
        nt.links.new(tl.outputs[0], a.inputs[0])
        nt.links.new(vc.outputs["Alpha"], a.inputs["Scale"])
        nt.links.new(a.outputs[0], sq.inputs[0])
        nt.links.new(a.outputs[0], sq.inputs[1])
        nt.links.new(sq.outputs[0], k.inputs[0])
        nt.links.new(x.outputs[2], k.inputs[1])
        nt.links.new(k.outputs[0], bs.inputs["Emission Color"])
        t = N("ShaderNodeVectorMath")
        t.operation = "MULTIPLY"
        t.inputs[1].default_value = srgb(light["color"])[:3]
        nt.links.new(k.outputs[0], t.inputs[0])
        nt.links.new(t.outputs[0], bs.inputs["Emission Color"])
        bs.inputs["Emission Strength"].default_value = light["lux"] * LUX * night
        MATS.setdefault(m.name.split(".")[0], {})
        m["flood"] = light["lux"] * LUX * night

"""The Dewey Monument in the middle of Union Square, 1903: a column of granite with a Corinthian capital, a crown of scrolls, a ball and the goddess of Victory in bronze with wreath and trident.

  tools/b.sh dewey_monument.py [--look 0,3] [--fast] [--count [mid]]     otherwise it writes the forms
From the lidar of 2023: the middle, the pedestal, the taper of the shaft, all levels, and the statue itself, of which 200 points give where head, wreath, trident, skirt and
trailing foot are; the rest after photographs. The front looks to Geary Street."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from serif import text_shapes
from shapely.geometry import Polygon as Poly

S = Site("dewey_monument", 744.92, 1075.796, 170.5, 23.75, "lidar 2023, photographs", lots=(170691,))
STONE, LIGHT, DARKER = "#a3a098", "#aeaba2", "#8d8a83"
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
BRONZE = lambda: plain("lm_patina", "#ffffff", .46, .15)
G = lambda: sheet_mat("lm_finegranite", .8, base="granite")
ENGR = lambda: sheet_mat("lm_engraved", .8, base="granite")
pol = lambda r, a, z: (r * math.sin(math.radians(a)), -r * math.cos(math.radians(a)), z)
Z1, Z2, Z3 = 4.98, 21.35, 24.12          # foot and head of the shaft, top of the capital
RS = lambda z: .925 - .145 * ((z - Z1) / (Z2 - Z1)) ** 1.35


# ------------------------------------------------------------------ the bronze

def tubes(parts):
    """closed tubes with round ends: [(points, radii)], a radius is one number or (across, along)"""
    V, F = [], []
    for P, R in parts:
        P = [Vector(p) for p in P]
        n = 14
        rings = []
        R = [(r, r) if not isinstance(r, tuple) else r for r in R]
        side = None
        for i, p in enumerate(P):
            t = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
            ref = Vector((.7071, -.7071, 0)) if abs(t.dot(Vector((.7071, -.7071, 0)))) < .9 else Vector((0, 0, 1))
            a = (ref - t * ref.dot(t)).normalized()
            b = t.cross(a)
            if i in (0, len(P) - 1):        # round end
                s = -1 if i == 0 else 1
                caps = [(math.sin(q), math.cos(q)) for q in ((math.radians(80), math.radians(50), math.radians(22)) if s > 0 else ())]
                E = [(p + t * s * min(R[i]) * math.sin(math.radians(q)), math.cos(math.radians(q))) for q in ((78, 50, 22, 0) if s < 0 else (0, 22, 50, 78))]
            else:
                E = [(p, 1.0)]
            for c, k in E:
                rings.append([c + a * R[i][0] * k * math.cos(2 * math.pi * j / n) + b * R[i][1] * k * math.sin(2 * math.pi * j / n) for j in range(n)])
        o = len(V)
        for r in rings:
            V += r
        for i in range(len(rings) - 1):
            for j in range(n):
                k = (j + 1) % n
                F.append((o + i * n + j, o + i * n + k, o + (i + 1) * n + k, o + (i + 1) * n + j))
        F.append(tuple(o + j for j in range(n))[::-1])
        F.append(tuple(o + (len(rings) - 1) * n + j for j in range(n)))
    return V, F


def victory(target):
    """west, south, up from the ball; she steps to the south-west on her left foot. One skin over everything, folds of the dress drawn into it, thinned to `target` triangles"""
    f, r = Vector((.7071, .7071, 0)), Vector((.7071, -.7071, 0))
    v = lambda *a: Vector(a)
    head = v(.13, .10, 2.80)
    up = v(0, 0, 1)
    parts = [
        # the leg she stands on, the one behind, both feet
        ([v(.0, .02, 1.50), v(.05, .07, .88), v(.0, -.03, .50), v(-.03, -.07, .16)], [.16, .125, .095, .055]),
        ([v(-.04, -.09, .09), v(.02, .02, .055), v(.09, .10, .035)], [.06, (.07, .045), (.05, .03)]),
        ([v(.12, -.14, 1.46), v(-.13, -.58, 1.13), v(-.42, -.90, .92), v(-.60, -1.08, .76)], [.17, .13, .09, .052]),
        ([v(-.60, -1.10, .76), v(-.66, -1.13, .62), v(-.70, -1.12, .52)], [.052, (.06, .04), (.04, .025)]),
        # trunk
        ([v(.02, -.04, 1.42), v(.03, -.05, 1.62), v(.04, .02, 1.84), v(.06, .06, 2.02), v(.075, .10, 2.22), v(.085, .12, 2.42), v(.10, .125, 2.52)], [(.25, .21), (.27, .22), (.215, .175), (.19, .15), (.235, .175), (.25, .15), (.13, .10)]),
        ([v(.09, .12, 2.46), v(.11, .115, 2.66)], [.085, .075]),
        # shoulders, arms
        ([v(.27, -.07, 2.45), v(.55, -.20, 2.24), v(.80, -.28, 2.14)], [.10, .085, .068]),
        ([v(.80, -.28, 2.14), v(1.02, -.27, 2.27), v(1.24, -.23, 2.44)], [.066, .064, .042]),
        ([v(1.24, -.23, 2.44), v(1.33, -.21, 2.53)], [.045, .055]),
        ([v(-.10, .30, 2.46), v(-.06, .40, 2.70), v(.01, .46, 2.96)], [.10, .085, .066]),
        ([v(.01, .46, 2.96), v(.09, .46, 3.18), v(.17, .47, 3.36)], [.064, .060, .042]),
        ([v(.17, .47, 3.36), v(.20, .47, 3.46)], [.05, .055]),
    ]
    for s in (-1, 1):           # breasts
        c = v(.075, .11, 2.27) + r * s * .105
        parts.append(([c + f * .06, c + f * .125], [.105, .085]))
    # head: skull, face, chin, nose, hair in a knot, a diadem
    parts += [([head - f * .045 + up * .03, head + f * .03 + up * .03], [.125, .115]), ([head + f * .045 - up * .01, head + f * .055 - up * .10], [.095, .055]),
              ([head + f * .135 + up * .02, head + f * .165 - up * .035], [.012, .022]), ([head + f * .125 - up * .085, head + f * .13 - up * .092], [.022, .024]),
              ([head + f * .115 + up * .055 - r * .06, head + f * .125 + up * .055 + r * .06], [.018, .018]),
              ([head - f * .14 + up * .0, head - f * .17 - up * .02], [.075, .062]), ([head - f * .08 - up * .09, head - f * .06 - up * .17], [.05, .03]),
              ([head + f * .10 + up * .115 - r * .06, head + f * .115 + up * .16, head + f * .10 + up * .115 + r * .06], [.022, .03, .022])]
    # the belt under the breast, the cloth over it
    B0 = v(.065, .075, 2.10)
    parts.append(([B0 + (r * math.cos(q) * .20 + f * math.sin(q) * .165) for q in np.linspace(0, 6.2, 16)], [.028] * 16))
    # the skirt: long folds from the hips, those behind drawn out by the wind
    hips = v(.03, -.05, 1.66)
    R_ = random.Random(4)
    hem = [(.20, .10, .52), (.10, .14, .46), (-.06, .10, .44), (-.16, -.02, .50), (.27, -.04, .56), (.36, -.20, .66), (.44, -.36, .74), (.30, -.46, .66), (.16, -.60, .74), (.02, -.74, .72), (-.16, -.90, .80), (-.34, -.98, .92),
           (-.48, -.90, 1.02), (-.50, -.70, .88), (-.40, -.52, .72), (-.28, -.32, .60), (-.24, -.16, .54), (.05, -.30, .56), (-.12, -.50, .62), (-.02, -.15, .5)]
    for i, h in enumerate(hem):
        h = v(*h)
        d = (h - hips)
        o = v(d.x, d.y, 0).normalized()
        k = R_.uniform(-.05, .05)
        a, b = hips + o * .10 + v(0, 0, .06), hips + d * .45 + o * .06 + v(0, 0, .05 + k)
        parts.append(([a, b, hips + d * .8 + v(0, 0, k * .6), h], [.15, .125, .098, .060 + .02 * (i % 3)]))
    # two ends of cloth flying behind the knee
    parts += [([v(-.05, -.42, 1.40), v(-.22, -.78, 1.38), v(-.38, -1.02, 1.30)], [(.12, .06), (.10, .05), (.07, .03)]), ([v(-.18, -.55, 1.26), v(-.40, -.86, 1.20), v(-.62, -1.02, 1.10)], [(.12, .06), (.10, .05), (.06, .03)])]
    V, F = tubes(parts)
    me = bpy.data.meshes.new("victory")
    me.from_pydata([tuple(p) for p in V], [], F)
    ob = bpy.data.objects.new("victory", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    q = ob.modifiers.new("r", "REMESH")
    q.mode, q.voxel_size, q.adaptivity = "VOXEL", .016, 0
    q = ob.modifiers.new("s", "SMOOTH")
    q.factor, q.iterations = .5, 5
    dg = bpy.context.evaluated_depsgraph_get()
    m2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    n = len(m2.vertices)
    P, N = np.empty(n * 3, "f4"), np.empty(n * 3, "f4")
    m2.vertices.foreach_get("co", P)
    m2.vertex_normals.foreach_get("vector", N)
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    # folds: ridges that run down from the belt and backwards with the wind
    w = np.clip((2.36 - P[:, 2]) / .3, 0, 1) * np.clip((P[:, 2] - .42) / .12, 0, 1)
    leg = np.minimum(np.hypot(P[:, 0] + .55, P[:, 1] + 1.02) / .30, 1) ** 2
    ang = np.arctan2((P[:, 0] - .03) * .7071 - (P[:, 1] + .05) * .7071, (P[:, 0] - .03) * .7071 + (P[:, 1] + .05) * .7071)
    ph = 13 * ang + 5 * P[:, 2] + 2.2 * np.sin(3.1 * P[:, 2] + 2 * ang)
    a = (.007 + .016 * np.clip((1.9 - P[:, 2]) / 1.2, 0, 1)) * w * leg
    H = .47 + .43 * np.clip(-(P[:, 0] + P[:, 1]) * .7071 / 1.05, 0, 1) + .012 * np.sin(ph)          # the hem: cut off, not round
    seg = lambda a_, b_: np.linalg.norm(P - (np.array(a_) + np.clip(((P - np.array(a_)) @ (np.array(b_) - np.array(a_))) / np.sum((np.array(b_) - np.array(a_)) ** 2), 0, 1)[:, None] * (np.array(b_) - np.array(a_))), axis=1)
    legs = np.minimum(np.minimum(seg((.05, .07, .88), (.0, -.03, .5)), seg((.0, -.03, .5), (-.03, -.07, .1))), np.minimum(seg((-.13, -.58, 1.13), (-.42, -.90, .92)), seg((-.42, -.90, .92), (-.72, -1.15, .5))))
    cut = (P[:, 2] < H) & (P[:, 2] > .30) & (legs > .115)
    P = P + N * (a * (np.abs(np.sin(ph / 2)) * 2 - 1.2 + .35 * np.sin(ph * 2.3 + 1)))[:, None]
    P[cut, 2] = H[cut]
    m2.vertices.foreach_set("co", P.astype("f4").ravel())
    m2.update()
    bpy.data.objects.remove(ob)
    ob = bpy.data.objects.new("victory2", m2)
    bpy.context.scene.collection.objects.link(ob)
    m2.calc_loop_triangles()
    q = ob.modifiers.new("d", "DECIMATE")
    q.ratio = target / max(1, len(m2.loop_triangles))
    q.use_collapse_triangulate = True
    m3 = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    out = [tuple(p.co) for p in m3.vertices], [tuple(p.vertices) for p in m3.polygons]
    bpy.data.objects.remove(ob)
    return out


def patina(p, n, k=1.0):
    """green where rain runs, dark brown under it"""
    a, b = Vector(srgb("#2b332e")[:3]), Vector(srgb("#6b9384")[:3])
    t = .30 + .42 * max(0, n[2]) + .14 * math.sin(7 * p[0] + 11 * p[2]) + .12 * math.sin(23 * p[1] - 5 * p[2] + 3 * math.sin(9 * p[0]))
    c = a.lerp(b, min(1, max(0, t)))
    return tuple(q * k for q in c)


def bronze(B, z0):
    fine, m = B.fine, BRONZE()
    V, F = victory(9000 if fine else 1500)
    T = [(-x, -y, z0 + z) for x, y, z in V]
    for f in F:
        a, b, c = (Vector(T[i]) for i in f[:3])
        n = (b - a).cross(c - a).normalized()
        with B.paint(patina((a + b + c) / 3, n), 0):
            B.raw([T[i] for i in f], [list(range(len(f)))], [[(0, 0)] * len(f)], m)
    P = lambda *q: (-q[0], -q[1], z0 + q[2])
    with B.paint(raw("#46635a"), .04):
        B.sphere(P(0, 0, -.26), .255, m, 24 if fine else 12, 14 if fine else 7)
        B.lathe([(.46, z0 - .78), (.46, z0 - .70), (.40, z0 - .62), (.30, z0 - .53), (.20, z0 - .47)], m, 24)
        # the trident: a shaft, a fork of three points with barbs
        tip, butt = Vector(P(.27, .27, 3.72)), Vector(P(-.02, 1.13, 1.84))
        d = (tip - butt).normalized()
        B.tube([butt, tip], .026, m, 8 if fine else 5, True, True)
        s = d.cross(Vector((0, 1, .35))).normalized()
        B.tube([tip - s * .115 + d * .06, tip - s * .09, tip, tip + s * .09, tip + s * .115 + d * .06], .020, m, 6)
        for k in (-1, 0, 1):
            a = tip + s * .115 * k + d * (.05 if k else -.02)
            b = a + d * (.30 if k else .36)
            B.tube([a, b, b + d * .09], [.017, .014, .002], m, 6 if fine else 4)
            if fine:
                for w in (-1, 1):
                    B.tube([b + d * .04, b + s * .035 * w - d * .02], [.010, .003], m, 4)
        # the wreath, leaves in pairs along a ring that stands north and south
        c, R = Vector(P(1.40, -.16, 2.84)), .265
        ring = [c + Vector((0, math.cos(q) * R, math.sin(q) * R)) for q in np.linspace(0, 2 * math.pi, 25 if fine else 13)]
        B.tube(ring, .034 if fine else .055, m, 6)
        if fine:
            r_ = random.Random(2)
            for i in range(44):
                q = 2 * math.pi * i / 44
                o = Vector((0, math.cos(q), math.sin(q)))
                t = Vector((0, -math.sin(q), math.cos(q))) * (1 if math.cos(q) > 0 else -1)
                x = Vector((1, 0, 0))
                a = c + o * R
                w = (o * r_.uniform(.3, .9) * (1 if i % 2 else -.7) + x * r_.uniform(-.8, .8)).normalized()
                b = a + t * .13 + w * .055
                sd = t.cross(w).normalized() * .034
                M_ = (a + b) / 2 + w * .018
                B.raw([a, M_ + sd, b, M_ - sd], [[0, 1, 2, 3]], [[(0, 0)] * 4], m)
                q_ = (M_ + sd - a).cross(M_ - sd - a).normalized() * -.004
                B.raw([p + q_ for p in (a, M_ + sd, b, M_ - sd)], [[3, 2, 1, 0]], [[(0, 0)] * 4], m)
        if fine:                # fingers round the shaft and the wreath
            h = Vector(P(.20, .47, 3.46))
            for k in range(4):
                o = tip + d * ((h - tip).dot(d) + .045 * (k - 1.5))
                e1 = d.cross(Vector((1, 0, 0))).normalized()
                e2 = d.cross(e1)
                B.tube([o + (e1 * math.cos(q) + e2 * math.sin(q)) * .042 for q in np.linspace(0, 4.6, 7)], .019, m, 5, True, True)


# ------------------------------------------------------------------ stone

def acanthus(B, a, r0, z0, ht, wd, out, lobes=5):
    """a leaf of the capital: stands up along the bell, its top rolls over and hangs; a rib in the middle, the edge in lobes that stand forward"""
    n, k = (15, 9) if B.fine else (5, 3)
    e, s = Vector((math.sin(math.radians(a)), -math.cos(math.radians(a)), 0)), Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
    V = []
    q0 = out / 2
    L0, L1 = ht - q0, q0 * math.radians(215)
    for i in range(n):
        t = i / (n - 1)
        x = t * (L0 + L1)
        if x < L0:
            q, z, nr, nz = r0 + .065 + .03 * x / L0, x, 1.0, 0.0
        else:
            f = (x - L0) / q0
            q, z, nr, nz = r0 + .095 + q0 * (1 - math.cos(f)), L0 + q0 * math.sin(f), math.cos(f), math.sin(f)
        c = abs(math.sin(math.pi * lobes * t))
        b = wd / 2 * (.80 + .20 * math.sin(min(1, t * 2) * math.pi / 2)) * (1 if t < .72 else math.sqrt(max(.03, 1 - ((t - .72) / .30) ** 2))) * (.80 + .20 * c)
        for j in range(k):
            u = 2 * j / (k - 1) - 1
            o = .06 * math.exp(-(u / .15) ** 2) - .045 * math.exp(-((abs(u) - .40) / .2) ** 2) + (.085 * c - .035) * abs(u) ** 2 if k > 3 else .03 * (1 - abs(u))
            V.append(e * (q + nr * o) + s * (u * b) + Vector((0, 0, z0 + z + nz * o - .10 * out * u * u * (1 if x > L0 else 0))))
    F = [[i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j] for i in range(n - 1) for j in range(k - 1)]
    B.raw(V, F, [[(V[q][0] * .5 + V[q][1] * .5, V[q][2]) for q in f] for f in F], G())
    if B.fine:          # the roll from below
        F = [f[::-1] for f in F[-(k - 1) * 7:]]
        B.raw(V, F, [[(V[q][0], V[q][2]) for q in f] for f in F], G())


def scroll(B, o, s, up, R, turns, w, th):
    """a volute in the plane of s and up round o, starting at the bottom outside; a band w wide with a rounded face"""
    N = Vector(s).cross(Vector(up)).normalized()
    s, up = Vector(s), Vector(up)
    n = 26 if B.fine else 9
    P = []
    for i in range(n + 1):
        t = i / n
        a = 2 * math.pi * turns * t
        q = R * (1 - .86 * t)
        P.append((o + s * math.cos(a) * q + up * math.sin(a) * q, th * (1 - .7 * t)))
    for (p, a), (q, b) in zip(P, P[1:]):
        ip, iq = p + (o - p).normalized() * a, q + (o - q).normalized() * b
        for sg in (1, -1):
            m0, m1 = (p + ip) / 2 + N * sg * (w / 2 + .012), (q + iq) / 2 + N * sg * (w / 2 + .012)
            Q = [p + N * sg * w / 2, q + N * sg * w / 2, m1, m0]
            B.raw(Q, [[0, 1, 2, 3][::sg]], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]], G())
            Q = [m0, m1, iq + N * sg * w / 2, ip + N * sg * w / 2]
            B.raw(Q, [[0, 1, 2, 3][::sg]], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]], G())
        B.raw([p - N * w / 2, q - N * w / 2, q + N * w / 2, p + N * w / 2], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, w), (0, w)]], G())
    for sg in (1, -1):          # the plate the band stands on
        C_ = [o + s * math.cos(q) * R * .93 + up * math.sin(q) * R * .93 + N * sg * (w / 2 - .035) for q in np.linspace(0, 2 * math.pi, 17)[:-1]]
        B.raw(C_, [list(range(16))[::sg]], [[(math.cos(q), math.sin(q)) for q in np.linspace(0, 2 * math.pi, 17)[:-1]][::sg]], G())


def capital(B):
    fine, m = B.fine, G()
    z, h = Z2, Z3 - Z2
    r = .80
    with B.paint(col(LIGHT), .02):
        B.lathe([(RS(Z2 - .35), z - .36), (r + .06, z - .33), (r + .13, z - .24), (r + .13, z - .14), (r + .05, z - .07), (r, z - .02), (r, z + h * .52), (r + .10, z + h * .74), (r + .22, z + h * .86)], m, 40 if fine else 14)
        for i in range(8):
            acanthus(B, 45 * i, r, z - .02, h * .36, .52, .34)
        for i in range(8):
            acanthus(B, 45 * i + 22.5, r - .02, z + .02, h * .62, .50, .42, 6)
        if fine:                # stalks between, and what grows out of them
            for i in range(8):
                a = 45 * i
                B.tube([pol(r + .05, a, z + h * .30), pol(r + .07, a, z + h * .48), pol(r + .12, a, z + h * .60)], [.05, .055, .085], m, 8)
                for s in (-1, 1):
                    acanthus(B, a + 9 * s, r + .02, z + h * .52, h * .16, .26, .16, 3)
        # corner scrolls in pairs, smaller ones in the middle of each side
        up = Vector((0, 0, 1))
        for i in range(4):
            a = 45 + 90 * i
            e = Vector(pol(1, a, 0))
            for s in (-1, 1):
                d = Vector(pol(1, a - s * 9, 0))
                o = e * 1.36 + Vector(pol(1, a + 90, 0)) * .10 * s + up * (z + h * .735)
                scroll(B, o, e if s > 0 else e, up, .27, 1.9, .15, .062)
                q = [Vector(pol(r + .08, a - s * 26, z + h * .56)), Vector(pol(r + .20, a - s * 18, z + h * .70)), Vector(pol(1.22, a - s * 9, z + h * .83)), o + up * .25]
                B.tube(q, [.045, .06, .065, .05] if fine else .06, m, 6)
            acanthus(B, a, 1.02, z + h * .46, h * .22, .40, .46, 3)
            f = Vector(pol(1, 90 * i, 0))
            t = Vector(pol(1, 90 * i + 90, 0))
            for s in (-1, 1):
                scroll(B, f * 1.02 + t * .15 * s + up * (z + h * .74), t * s, up, .14, 1.6, .10, .035)
                if fine:
                    B.tube([f * .90 + t * .34 * s + up * (z + h * .56), f * .98 + t * .26 * s + up * (z + h * .68), f * 1.02 + t * .16 * s + up * (z + h * .86)], .032, m, 6)
        # the slab with hollow sides
        k = 8 if fine else 3
        for (za, zb, q0, q1) in ((.86, .895, 1.0, 1.0), (.895, .93, 1.0, 1.075), (.93, 1.0, 1.085, 1.085)):
            def edge(q):
                o = []
                for i in range(4):
                    a = 90 * i
                    e, t = Vector(pol(1, a, 0)), Vector(pol(1, a + 90, 0))
                    for j in range(k + 1):
                        u = 2 * j / k - 1
                        o.append((e * (1.02 + .26 * u * u) + t * (1.18 * u)) * q)
                return o
            A_, C_ = edge(q0), edge(q1)
            n = len(A_)
            for i in range(n):
                j = (i + 1) % n
                p = [A_[i] + up * (z + h * za), A_[j] + up * (z + h * za), C_[j] + up * (z + h * zb), C_[i] + up * (z + h * zb)]
                B.raw(p, [[0, 1, 2, 3]], [[(i * .3, 0), (i * .3 + .3, 0), (i * .3 + .3, .2), (i * .3, .2)]], m)
            for i in range(n):
                j = (i + 1) % n
                if za == .86:
                    B.raw([A_[j] + up * (z + h * za), A_[i] + up * (z + h * za), up * (z + h * za)], [[0, 1, 2]], [[(0, 0), (.3, 0), (.15, 1)]], m)
                if zb == 1.0:
                    B.raw([C_[i] + up * (z + h), C_[j] + up * (z + h), up * (z + h)], [[0, 1, 2]], [[(0, 0), (.3, 0), (.15, 1)]], m)
        # a shell in a frame of ruffles in the middle of each side
        for i in range(4):
            f, t = Vector(pol(1, 90 * i, 0)), Vector(pol(1, 90 * i + 90, 0))
            o = f * 1.10 + up * (z + h * .955)
            nn = 22 if fine else 8
            Pr = []
            for j in range(nn):
                q = 2 * math.pi * j / nn
                w = 1 + (.10 if j % 2 else -.05)
                Pr.append((o + (t * math.cos(q) * .40 + up * math.sin(q) * .27) * w + f * .02, o + (t * math.cos(q) * .27 + up * math.sin(q) * .16) + f * .13, o + (t * math.cos(q) * .16 + up * math.sin(q) * .08) + f * .05))
            for j in range(nn):
                a, b = Pr[j], Pr[(j + 1) % nn]
                for u in (0, 1):
                    B.raw([a[u], b[u], b[u + 1], a[u + 1]], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]], m)
            B.raw([p[2] for p in Pr], [list(range(nn))], [[(0, 0)] * nn], m)


def crown(B, z):
    """between capital and ball: a round block held by eight scrolls"""
    fine, m = B.fine, G()
    up = Vector((0, 0, 1))
    with B.paint(col(LIGHT), .02):
        B.lathe([(.98, z), (.98, z + .10), (.86, z + .16), (.62, z + .24), (.56, z + .34), (.56, z + .88), (.50, z + 1.00), (.46, z + 1.06), (.46, z + 1.12), (0, z + 1.14)], m, 28 if fine else 10)
        for i in range(8):
            a = 45 * i
            w = .13 if i % 2 else .17
            C_ = [(.60, .22), (.80, .26), (.72, .50), (.70, .72), (.72, .92), (.62, 1.05), (.48, 1.10)] if i % 2 else [(.60, .22), (.84, .24), (.76, .46), (.74, .72), (.78, .96), (.66, 1.12), (.46, 1.16)]
            e, t = Vector(pol(1, a, 0)), Vector(pol(1, a + 90, 0))
            for (p, y), (q, v) in zip(C_, C_[1:]):
                P = lambda r_, u, s, d=0.0: e * (r_ + d) + t * s + up * (z + u)
                if fine:
                    for s0, s1, d0, d1 in ((-w, -w * .5, 0, .035), (-w * .5, 0, .035, .0), (0, w * .5, .0, .035), (w * .5, w, .035, 0)):
                        B.raw([P(p, y, s0, d0), P(p, y, s1, d1), P(q, v, s1, d1), P(q, v, s0, d0)], [[0, 1, 2, 3]], [[(s0, y), (s1, y), (s1, v), (s0, v)]], m)
                else:
                    B.raw([P(p, y, -w), P(p, y, w), P(q, v, w), P(q, v, -w)], [[0, 1, 2, 3]], [[(-w, y), (w, y), (w, v), (-w, v)]], m)
                for s in (-1, 1):
                    B.raw([P(p, y, s * w), P(q, v, s * w), P(.44, v, s * w), P(.44, y, s * w)], [[0, 1, 2, 3][::-s]], [[(p, y), (q, v), (.44, v), (.44, y)][::-s]], m)
    return z + 1.14


TEXT = [["ERECTED BY", "THE CITIZENS OF", "SAN FRANCISCO", "TO COMMEMORATE", "THE VICTORY OF", "THE AMERICAN NAVY", "UNDER COMMODORE", "GEORGE DEWEY AT", "MANILA BAY MAY", "FIRST MDCCCXCVIII", "", "ON MAY TWENTY", "THIRD MCMI THE", "GROUND FOR THIS", "MONUMENT WAS", "BROKEN BY PRESIDENT", "WILLIAM McKINLEY"],
        ["AMERICAN SQUADRON", "MANILA BAY", "", "OLYMPIA", "BALTIMORE", "RALEIGH", "PETREL", "CONCORD", "BOSTON", "McCULLOCH"],
        ["THIS MONUMENT", "DEDICATED BY", "PRESIDENT", "THEODORE ROOSEVELT", "MAY FOURTEENTH", "MCMIII"],
        ["ON THE NIGHT OF", "APRIL THIRTIETH", "MDCCCXCVIII", "THE SQUADRON", "ENTERED", "MANILA BAY"]]


def carved(B, w, lines, top, h, step):
    """letters cut into the stone: a dark floor and, below, the lit lip of the cut"""
    for i, t in enumerate(lines):
        if not t:
            continue
        g, wd = text_shapes(t, h)
        g = g.simplify(h * .03)
        k = min(1.0, (w.L - .30) / wd)
        u, z = w.L / 2 - wd * k / 2, top - i * step
        for dz, d, c in ((-.006, .0015, "#d6d1c6"), (0, .003, "#4a4742")):
            with B.paint(col(c), 0):
                for p in getattr(g, "geoms", [g]):
                    shape(B, w, [[(u + x * k, z + y + dz) for x, y in list(r.coords)[:-1]] for r in (p.exterior, *p.interiors)], ENGR(), d)


def pedestal(B):
    fine, m = B.fine, G()
    sq = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]

    def course(h, z0, z1, tint, n=2, bev=.03, joint=True):
        P = sq(h)
        for a, b in zip(P, P[1:] + P[:1]):
            w = Wall(B, a, b)
            for j in range(n if fine else 1):
                u0, u1 = w.L * j / (n if fine else 1), w.L * (j + 1) / (n if fine else 1)
                with B.paint(col(tint, B.rng.uniform(.95, 1.05)), 0):
                    g = .006 if fine and j else 0
                    w.rect(u0 + g, u1, z0, z1 - bev, m)
                    if g:
                        w.rect(u0, u0 + g, z0, z1 - bev, m, -.004)
            with B.paint(col(tint, 1.06), 0):
                B.raw([w.P(0, z1 - bev), w.P(w.L, z1 - bev), w.P(w.L - bev, z1, -bev), w.P(bev, z1, -bev)], [[0, 1, 2, 3]], [[(0, 0), (w.L, 0), (w.L, bev), (0, bev)]], m)
        with B.paint(col(tint, 1.04), 0):
            B.flat([sq(h - bev)], z1, m)
    # a round step of yellow granite, two square ones, the block with its corners cut in, a cornice, the round foot of the shaft
    n = 48 if fine else 20
    with B.paint(col("#a8997c"), .03):
        B.lathe([(3.10, -.35), (3.10, .19), (3.07, .225), (2.4, .235), (1.0, .24)], m, n)
    course(1.92, .10, .92, DARKER, 3)
    course(1.52, .90, 1.36, STONE, 2)
    a, c = 1.13, .20
    PL = [(-a + c, -a), (a - c, -a), (a - c, -a + .05), (a - .05, -a + .05), (a - .05, -a + c), (a, -a + c), (a, a - c), (a - .05, a - c), (a - .05, a - .05), (a - c, a - .05), (a - c, a), (-a + c, a), (-a + c, a - .05), (-a + .05, a - .05), (-a + .05, a - c), (-a, a - c),
          (-a, -a + c), (-a + .05, -a + c), (-a + .05, -a + .05), (-a + c, -a + .05)]
    with B.paint(col(STONE), .02):
        z0, z1 = 1.34, 4.12
        B.band(PL, [(.10, z0), (.10, z0 + .14), (.02, z0 + .24), (0, z0 + .26), (0, z1), (.03, z1 + .02), (.05, z1 + .08), (.12, z1 + .14), (.13, z1 + .24), (.09, z1 + .28)] if fine else [(.08, z0), (0, z0 + .24), (0, z1), (.12, z1 + .16), (.10, z1 + .28)], m)
        B.flat([[(x * 1.09, y * 1.09) for x, y in PL]], z1 + .28, m)
    if fine:
        for i, (p, q) in enumerate((((-a + c, -a), (a - c, -a)), ((a, -a + c), (a, a - c)), ((a - c, a), (-a + c, a)), ((-a, a - c), (-a, -a + c)))):
            w = Wall(B, p, q)
            t = TEXT[i]
            h = .090 if i == 0 else .115
            carved(B, w, t, 3.66, h, .1215 if i == 0 else .19)
            with B.paint(col(LIGHT), 0):        # three stars above the lines
                for u in (.25, .5, .75):
                    s = [(w.L * u + (.055 if k % 2 == 0 else .024) * math.sin(k * math.pi / 5), 3.92 + (.055 if k % 2 == 0 else .024) * math.cos(k * math.pi / 5)) for k in range(10)][::-1]
                    solid(B, w, Poly(s), 0, .014, m, m)
    # foot of the shaft: a square of eight sides, a torus
    with B.paint(col(STONE), .02):
        z = 4.40
        P = [pol(1.17, 22.5 + 45 * i, 0)[:2] for i in range(8)]
        B.band(P, [(0, z - .02), (0, z + .22), (-.02, z + .25), (-.14, z + .27)], m)
        B.lathe([(1.04, z + .25), (1.10, z + .29), (1.10, z + .36), (1.03, z + .42), (.965, z + .45), (.955, z + .50), (RS(Z1), Z1)], m, 40 if fine else 14)


def shaft(B):
    m, fine = G(), B.fine
    n = 40 if fine else 14
    zs = np.linspace(Z1, Z2 - .3, 9)
    r_ = random.Random(3)
    for i, (a, b) in enumerate(zip(zs, zs[1:])):
        with B.paint(col(STONE, r_.uniform(.94, 1.05)), 0):
            g = .010 if fine else 0
            q = [(RS(a), a + g), (RS((a + b) / 2), (a + b) / 2), (RS(b), b - g)]
            if fine:
                q += [(RS(b) - .009, b - g), (RS(b) - .009, b + g), (RS(b), b + g)]
            B.lathe(q, m, n)


def build(B):
    pedestal(B)
    shaft(B)
    capital(B)
    z = crown(B, Z3)
    bronze(B, 26.20)
    with B.paint(col(LIGHT), 0):
        B.lathe([(.50, z - .04), (.50, z + .12), (.44, z + .20)], G(), 20 if B.fine else 8)


def far(B):
    F = far_mat()
    sq = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]
    for h, a, b in ((1.92, 0, .92), (1.52, .92, 1.36), (1.14, 1.36, 4.4)):
        B.walls(sq(h), a, b, F)
        B.flat([sq(h)], b, F)
    B.lathe([(3.1, -.3), (3.1, .22), (1.9, .24)], F, 12)
    B.lathe([(1.12, 4.4), (1.06, 4.8), (RS(Z1), Z1), (RS(14), 14), (RS(Z2), Z2), (.95, Z2 + .1), (1.0, Z2 + .9), (1.25, Z2 + 1.6), (1.5, Z2 + 2.2)], F, 9)
    B.walls(sq(1.36), Z2 + 2.15, Z3, F)
    B.flat([sq(1.36)], Z2 + 2.15, F, up=False)
    B.flat([sq(1.36)], Z3, F)
    B.lathe([(.98, Z3), (.72, Z3 + .4), (.74, Z3 + 1), (.4, Z3 + 1.2), (.26, 25.7), (.26, 26.0), (0, 26.2)], F, 6)
    P = lambda *q: (-q[0], -q[1], 26.2 + q[2])
    B.tube([P(0, 0, 0), P(0, .03, .5), P(.03, -.05, 1.6), P(.06, .06, 2.0), P(.08, .12, 2.45), P(.12, .1, 2.65), P(.13, .1, 2.95)], [.06, .20, .27, .19, .26, .09, .13], F, 5, True, True)
    B.tube([P(0, -.1, 1.5), P(-.1, -.55, 1.05), P(-.45, -.95, .9), P(-.7, -1.13, .55)], [.28, .30, .14, .04], F, 5, True, True)
    B.tube([P(.1, 0, 2.4), P(.8, -.28, 2.14), P(1.33, -.2, 2.55), P(1.4, -.16, 3.05)], [.1, .07, .06, .10], F, 4, True, True)
    B.tube([P(-.08, .3, 2.4), P(0, .46, 2.95), P(.2, .47, 3.45)], .06, F, 4, True, True)
    B.tube([P(-.02, 1.13, 1.84), P(.28, .24, 4.0)], .035, F, 3, True, True)


def night():
    """lamps in the paving of the square shine up the shaft, four on the capital at the goddess"""
    L = []
    for a in (45, 135, 225, 315):
        L.append(dict(at=pol(9.5, a, .4), to=pol(0, a, 18.5), cd=15000, cone=44, blend=1.0, color="#ffe2b8"))
        L.append(dict(at=pol(4.2, a, .4), to=pol(0, a, 4.2), cd=420, cone=70, blend=1.0, color="#ffe2b8"))
        L.append(dict(at=pol(1.42, a, 4.72), to=pol(.75, a, 11), cd=620, cone=80, blend=1.0, color="#ffe2b8"))    # on the cornice of the pedestal: its shadow falls on the foot of the shaft
        L.append(dict(at=pol(1.45, a, Z3 + .25), to=(0, 0, 28.2), cd=1100, cone=80, blend=.8, color="#fff0d8"))
    return dict(lamps=L)


WEAR = dict(dirt=dict(strength=1.0, ao=.45, repairs=.6), N=1024)
V = [(0, 3, 40, (0, 0, 14), 44), (30, 3, 12, (0, 0, 4), 60), (200, 14, 60, (0, 0, 15), 40)]
EYES = [((6, -24, 1.7), (0, 0, 15.2), 66, 0), ((1.4, -4.6, 1.7), (0, 0, 3.0), 74, 0), ((3.5, -14, 20), (0, 0, 25.6), 36, 0), ((6, -24, 1.7), (0, 0, 15.2), 66, 1), ((-14, .5, 20), (0, 0, 27.4), 28, 0), ((8, -19, 1.7), (0, 0, 24.6), 26, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["pedestal", "carved", "shaft", "capital", "acanthus", "scroll", "crown", "bronze"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=dict(**WEAR, floods=night()) if not flag("far") else None)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-2.2, -2.2), (2.2, -2.2), (2.2, 2.2), (-2.2, 2.2)], extrude=.5, reach=1.6, far_size=512, size=(700, 700), mid=70, to=360, wear=dict(**WEAR, floods=night()))

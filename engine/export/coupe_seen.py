"""Which triangles of the coupe can anybody see? Z-buffer pictures of triangle numbers from many places (round it, above, below, the driver's seat, the
bonnet camera), glass not in the way; a triangle that wins no pixel in any picture is never seen. Not from below the ground: what only shows from there
(through the openings of the floor) goes, though the coupe may lie on its roof for a moment (drive.ts puts it back after 2.5 s).
  python engine/export/coupe_seen.py <parts>/coupe hidden.json [threads] [body|rest]
(body: only the body and doors; rest: only the other meshes; what the file already holds for the same part.bin is kept.)
The body and the doors together as the car stands (doors shut); every other mesh by itself, seen from all round (only what is shut inside it goes).
Writes the triangles never seen, by mesh, with the size and checksum of the part.bin they belong to, for engine/export/coupe_trim.mjs.
Numpy only; about half an hour on four threads."""
import json, sys, math, os, hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor

PART, OUT = sys.argv[1], sys.argv[2]
THREADS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ONLY = sys.argv[4] if len(sys.argv) > 4 else None
j = json.load(open(os.path.join(PART, 'part.json')))
lay = json.load(open(os.path.join(PART, 'moves.json')))['layout']

def mesh(name):
    m = next(x for x in j['meshes'] if x['name'] == name)
    with open(os.path.join(PART, 'part.bin'), 'rb') as f:
        def rd(off, n, dt):
            f.seek(off); return np.frombuffer(f.read(n * np.dtype(dt).itemsize), dt).copy()
        P = rd(m['pos'], m['verts'] * 3, np.float32).reshape(-1, 3).astype(np.float64)
        I = rd(m['idx'], m['tris'] * 3, np.uint32).reshape(-1, 3)
        M = rd(m['mats'], m['tris'], np.uint16) if 'mats' in m else np.full(m['tris'], m.get('mat', 0), np.uint16)
    return P, I, M

GLASS = np.array(['glass' in (mt.get('flags') or []) for mt in j['materials']])

def views_round(centre, radii, n_az=18, els=(-75, -45, -20, -5, 5, 20, 40, 65, 89, -89), fov=70):
    out = []
    for r in radii:
        for el in els:
            for k in range(n_az if abs(el) < 85 else 1):
                az = 2 * math.pi * (k + (0.5 if el % 2 else 0)) / n_az
                e = np.array([math.sin(az) * math.cos(math.radians(el)), math.sin(math.radians(el)), math.cos(az) * math.cos(math.radians(el))])
                out.append((centre + e * r, -e, fov))
    return out

def views_near(size, cz, gap=0.5, n=28, heights=(0.15, 0.45, 0.8, 1.2, 1.7), fov=95):
    """close round it, half a metre outside its outline (a rounded box), at several heights, looking at the middle line"""
    a, b = size[0] + gap, size[2] + gap
    out = []
    for k in range(n):
        t = 2 * math.pi * (k + 0.5) / n; c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(s) ** 0.5, s); z = cz + b * math.copysign(abs(c) ** 0.5, c)
        for y in heights:
            tgt = np.array([0, min(y, 0.9) * 0.7 + 0.15, cz + max(-size[2] + 0.4, min(size[2] - 0.4, z - cz))])
            e = np.array([x, y, z]); d = tgt - e
            out.append((e, d / np.linalg.norm(d), fov))
    return out

def views_cube(eye, offsets, fov=95):
    out = []
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (0.7, 0, 0.7), (-0.7, 0, 0.7), (0.7, 0, -0.7), (-0.7, 0, -0.7), (0, -0.7, 0.7), (0, 0.7, 0.7), (0, -0.7, -0.7)]
    for o in offsets:
        for d in dirs:
            out.append((np.array(eye) + np.array(o), np.array(d, float) / np.linalg.norm(d), fov))
    return out

G = {}
def setup(V, occ):
    G['V'], G['occ'] = V, occ

def picture(args):
    """the triangle numbers that win a pixel in one picture"""
    eye, fwd, fov, W = args
    V, occ = G['V'], G['occ']
    up0 = np.array([0, 1, 0.0]) if abs(fwd[1]) < 0.95 else np.array([0, 0, 1.0])
    right = np.cross(up0, fwd); right /= np.linalg.norm(right); up = np.cross(fwd, right)
    f = (W / 2) / math.tan(math.radians(fov) / 2)
    rel = V - eye
    x = rel @ right; y = rel @ up; z = rel @ fwd
    near = 0.03
    cut = (z > near).any(1) & ~(z > near).all(1)        # through the plane of the eye: kept, they are right at it
    tri = np.nonzero((z > near).all(1))[0]
    x, y, z = x[tri], y[tri], z[tri]
    sx = W / 2 + f * x / z; sy = W / 2 - f * y / z
    on = ~((sx.max(1) < 0) | (sx.min(1) >= W) | (sy.max(1) < 0) | (sy.min(1) >= W))
    tri, x, y, z, sx, sy = tri[on], x[on], y[on], z[on], sx[on], sy[on]
    edge = np.maximum.reduce([np.hypot(sx[:, a] - sx[:, b], sy[:, a] - sy[:, b]) for a, b in ((0, 1), (1, 2), (2, 0))])
    k = np.ceil(edge * 1.3).astype(int).clip(1, None)
    # lattices: exact up to 14 samples a side, then in steps up to 64; bigger ones pixel by pixel
    for lo, hi in ((15, 20), (21, 28), (29, 40), (41, 52), (53, 64)): k[(k >= lo) & (k <= hi)] = hi
    pix, dep, who = [], [], []
    for kk in np.unique(k[k <= 64]):
        sel = np.nonzero(k == kk)[0]
        a, b = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1)); m = a + b <= kk
        u = a[m] / kk; v = b[m] / kk; w = 1 - u - v
        u = 1 / 3 + (u - 1 / 3) * 0.97; v = 1 / 3 + (v - 1 / 3) * 0.97; w = 1 / 3 + (w - 1 / 3) * 0.97
        px = x[sel, 0:1] * w + x[sel, 1:2] * u + x[sel, 2:3] * v
        py = y[sel, 0:1] * w + y[sel, 1:2] * u + y[sel, 2:3] * v
        pz = z[sel, 0:1] * w + z[sel, 1:2] * u + z[sel, 2:3] * v
        qx = (W / 2 + f * px / pz).astype(np.int64); qy = (W / 2 - f * py / pz).astype(np.int64)
        ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < W)
        pix.append((qy * W + qx)[ok]); dep.append(pz[ok]); who.append(np.broadcast_to(tri[sel][:, None], pz.shape)[ok])
    # the big ones pixel by pixel
    for i in np.nonzero(k > 64)[0]:
        a0, a1 = max(int(sx[i].min()), 0), min(int(sx[i].max()) + 1, W - 1); b0, b1 = max(int(sy[i].min()), 0), min(int(sy[i].max()) + 1, W - 1)
        X, Y = np.meshgrid(np.arange(a0, a1 + 1) + 0.5, np.arange(b0, b1 + 1) + 0.5)
        (ax, bx, cx), (ay, by, cy) = sx[i], sy[i]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-9: continue
        w0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / d; w1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / d; w2 = 1 - w0 - w1
        m = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        iz = w0 / z[i, 0] + w1 / z[i, 1] + w2 / z[i, 2]
        pix.append((Y[m].astype(np.int64) * W + X[m].astype(np.int64))); dep.append(1 / iz[m]); who.append(np.full(m.sum(), tri[i]))
    if not pix: return np.nonzero(cut)[0]
    pix = np.concatenate(pix); dep = np.concatenate(dep); who = np.concatenate(who)
    g = ~occ[who]
    po, do_, wo = pix[~g], dep[~g], who[~g]
    o = np.lexsort((do_, po)); po, do_, wo = po[o], do_[o], wo[o]
    first = np.ones(len(po), bool); first[1:] = po[1:] != po[:-1]
    best = np.full(W * W, np.inf); best[po[first]] = do_[first]
    win = np.unique(wo[first])
    pg, dg, wg = pix[g], dep[g], who[g]
    wing = np.unique(wg[dg <= best[pg] + 1e-4])
    return np.union1d(np.union1d(win, wing), np.nonzero(cut)[0])

def save(out):
    """the triangles never seen, by mesh (written after each mesh, so that a stop loses little)"""
    data = open(os.path.join(PART, j['bin']), 'rb').read()
    js = {'bin': {'size': len(data), 'md5': hashlib.md5(data).hexdigest()}, 'meshes': {}}
    if os.path.exists(OUT):                         # what an earlier run (of the same part) found for other meshes stays
        was = json.load(open(OUT))
        if was['bin'] == js['bin']: js['meshes'] = was['meshes']
    js['meshes'].update({k: np.nonzero(~v)[0].tolist() for k, v in out.items()})
    json.dump(js, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)

def run(name, V, occ, views, W):
    seen = np.zeros(len(V), bool)
    jobs = [(e, f, fov, W if (len(v) < 4) else v[3]) for v in views for (e, f, fov) in [v[:3]]]
    with ProcessPoolExecutor(THREADS, initializer=setup, initargs=(V, occ)) as ex:
        for w in ex.map(picture, jobs, chunksize=4):
            seen[w] = True
    print(f'{name}: {seen.sum()} of {len(V)} triangles seen from {len(views)} places', flush=True)
    return seen

if __name__ == '__main__':
    out = {}
    if ONLY != 'rest':
        # body and doors as the car stands
        Pb, Ib, Mb = mesh('coupe body')
        parts = [('coupe body', Pb, Ib, Mb, np.zeros(3))]
        for name, h in (('coupe door l', lay['doors'][0]), ('coupe door r', lay['doors'][1])):
            P, I, M = mesh(name); parts.append((name, P, I, M, np.array(h, float)))
        V = np.concatenate([(P + t)[I] for (_, P, I, _, t) in parts]); occ = np.concatenate([~GLASS[M] for (_, _, _, M, _) in parts])
        centre = np.array([0, 0.65, lay.get('centre', 0)])
        eye = [-0.356, 1.02, -0.15]
        views = views_round(centre, (2.6,), n_az=16) + [v + (800,) for v in views_round(centre, (5.0,), n_az=16)] + views_near(lay['size'], centre[2])
        views += views_cube(eye, [(0, 0, 0), (0.1, 0.05, 0.08), (-0.08, -0.05, -0.08), (0.12, -0.08, 0.1), (0.25, 0.0, 0.0), (0.0, 0.08, -0.15)])
        views += views_cube([0, 0.93, 1.0], [(0, 0, 0), (0.2, 0.05, 0), (-0.2, 0.05, 0), (0, 0.15, 0.2)])
        views = [v for v in views if v[0][1] >= 0.05]       # nobody looks from under the street
        seen = run('body and doors', V, occ, views, 1200)
        n0 = 0
        for (name, P, I, M, t) in parts:
            out[name] = seen[n0:n0 + len(I)] | GLASS[M]; n0 += len(I)
        save(out)
    if ONLY != 'body':
        # the rest each by itself, from all round
        for name in ('coupe wheel', 'coupe brake l', 'coupe brake r', 'coupe steer', 'coupe driver', 'coupe needle speed', 'coupe needle revs'):
            P, I, M = mesh(name)
            c = (P.min(0) + P.max(0)) / 2; r = np.linalg.norm(P.max(0) - P.min(0))
            V = P[I]
            s = run(name, V, ~GLASS[M], views_round(c, (r * 1.2, r * 2.5), n_az=16, els=(-80, -50, -25, -8, 8, 25, 50, 80, 89, -89)), 1000)
            out[name] = s | GLASS[M]
            save(out)

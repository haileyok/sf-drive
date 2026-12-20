import sys, time, zlib
import numpy as np
import skin, look, panels
name, out = sys.argv[1], sys.argv[2]
t = time.time()
b, regs, P, holes = skin.skin(name, float(sys.argv[3]) if len(sys.argv) > 3 else .012)
print("cut", round(time.time() - t, 1))
C = dict(glass=((.03, .035, .04), "glass"), gloss=((.02, .02, .02), "paint"), frit=((.015, .015, .015), "paint"), trim=((.04, .04, .042), "matte"), chrome=((.7, .7, .7), "chrome"), cover=((.6, .6, .6), "chrome"), cover_red=((.5, .02, .02), "paint"))
V, F, N, M, mats, k, tot = [], [], [], [], {}, 0, 0
for i, p in enumerate(P):
    q = skin.edge(skin.lighten(p, .0004))
    print(f"{p.name:11s}{p.fin:10s}{len(p.f):7d} -> {len(q.f)}")
    tot += len(q.f)
    V.append(q.v); F.append(q.f + k); N.append(q.n); M.append(np.full(len(q.f), i)); k += len(q.v)
    r = np.random.default_rng(zlib.crc32(p.name.encode())).uniform(.75, 1.15, 3) if "tint" in sys.argv else np.ones(3)
    mats[i] = C.get(p.fin, (tuple(np.array([.33, .36, .4]) * r), "paint"))
print("half triangles", tot, round(time.time() - t, 1))
v, f, n, m = map(np.concatenate, (V, F, N, M))
A = dict(at=(0, b.s["l"] / 2, b.s["h"] * .47), W=1500, H=800)
S = [look.render(v, f, n, m, mats, az=90, el=2, dist=40, fov=max(7, b.s["l"] * 1.5), **A), look.render(v, f, n, m, mats, az=32, el=11, dist=2.8 * max(b.s["l"], 4.65), fov=21, **A),
     look.render(v, f, n, m, mats, az=0, el=5, dist=30, fov=max(5.5, b.s["h"] * 3.7), **A), look.render(v, f, n, m, mats, az=148, el=15, dist=2.8 * max(b.s["l"], 4.65), fov=21, **A)]
look.sheet(S, 2, out)
print(round(time.time() - t, 1), "s")

import sys, time
import numpy as np
import surf, look, bodies
name = sys.argv[1]; out = sys.argv[2]
t = time.time(); b = surf.Body(bodies.BODIES[name]); v, f = surf.mesh(b, .016); n = b.normal(v)
print(len(v), len(f), v.min(0).round(3), v.max(0).round(3), round(time.time()-t, 1), "s")
m = np.zeros(len(f), int); M = {0: ((.32, .36, .40), "paint")}
A = dict(at=(0, b.s["l"]/2, .68), dist=13)
ims = [look.render(v, f, n, m, M, az=90, el=2, **{**A, "dist": 40, "fov": 7.5}), look.render(v, f, n, m, M, az=35, el=10, **A), look.render(v, f, n, m, M, az=0, el=3, **{**A, "dist": 30, "fov": 7.5}),
       look.render(v, f, n, m, M, az=150, el=14, **A), look.render(v, f, n, m, M, az=40, el=12, mode="zebra", **A), look.render(v, f, n, m, M, az=90, el=8, mode="zebra", **{**A, "dist": 20, "fov": 15})]
look.sheet(ims, 2, out); print(round(time.time()-t, 1), "s")

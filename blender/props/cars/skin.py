"""Body -> cut panels. Shared by the preview and the final build."""
import numpy as np
import surf, bodies, panels
from panels import Piece

DEPTH = dict(paint=0, gloss=.0018, trim=.0015, chrome=0, frit=.002, glass=.0045, cover=0, cover_red=0)


def skin(name, h=.010, err=.0004, side="L", s=None):
    s = s or bodies.BODIES[name]
    b = surf.Body(s, side)
    v, f = surf.mesh(b, h)
    regs = {k: r for k, r in bodies.outlines(s).items() if r.get("side", side) == side}
    raw = panels.cut(b, v, f, regs)
    out, holes = [], {}
    for pn, fin, V, F in raw:
        lock = np.zeros(V.shape, bool)
        lock[np.abs(V[:, 0]) < 1e-6, 0] = True
        V = b.project(V, 2, lock)
        n = b.normal(V)
        if regs.get(pn, {}).get("hole"):
            holes[pn] = Piece(pn, "hole", V, F, n)
            continue
        out.append(Piece(pn, fin, V, F, n))
    return b, regs, out, holes


def lighten(p, err):
    v, f, n = panels.simplify(p.v, p.f, p.n, err)
    return p.copy(v=v, f=f, n=n)


def edge(p, r=.0015, depth=.012):
    d = DEPTH.get(p.fin, 0)
    if p.fin == "glass":
        return p.copy(v=p.v - p.n * d)
    v, f, n = panels.rolled(p.v - p.n * d, p.f, p.n, r, depth)
    return p.copy(v=v, f=f, n=n)

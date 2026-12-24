"""Blender, CPU: 555 California Street for the engine. The script's own tower (blender/landmarks/california_555.py): granite piers and spandrels on
the folded bays, here with bronze-tinted glass in the windows. Behind the lowest row over the soffit an open office floor (lm_offices.py), the plate following
the folds; the lobby under the soffit behind its glass the same way. From the next floor up (the fifth over the plaza: nobody looks into an
office that high from the street) an opaque skin 0.3 m behind the glass, following the folds as far up as each bay goes, then the core's own
folded face, its floors lit on the hours of BUILDINGS' offices (lm_skin); the plant floors behind their louvres dark.

Floors: carpet 0.75 m under each sill of the script's SILLS, ceiling 0.1 m over the head of the window (2.25 m over the sill)."""
import random
import zlib

import california_555 as CA
import landmarks_engine as LE
import lm_offices as OF
import lm_skin as SK

H = lambda *x: zlib.crc32(repr(x).encode())


def outline(z):
    """the face of the tower at height z, counter-clockwise: each bay's fold out to its tip while the bay stands, else the core's folded face"""
    P, D, hy_, hx_ = CA.P, CA.D, CA.HY, CA.HX
    out = []
    sides = (("f", 11, hx_, hy_, lambda u, v: (CA.CX + u, CA.CY - v)), ("r", 6, hy_, hx_, lambda u, v: (CA.CX + v, CA.CY + u)),
             ("b", 11, hx_, hy_, lambda u, v: (CA.CX - u, CA.CY + v)), ("l", 6, hy_, hx_, lambda u, v: (CA.CX - v, CA.CY - u)))
    for side, n, hx, hy, T in sides:
        t = CA.TOPS[side] if side in "fr" else CA.TOPS[side][::-1]       # b and l run backwards along their own u
        c = (n - 1) / 2
        live = [k in (0, n - 1) or t[k] > z for k in range(n)]
        for k in range(n):
            u = (k - c) * P
            out.append(T(u, hy) if live[k] else T(u, hy - 2 * D))
            if k == n - 1:
                break
            f, deep = T(u + P / 2, hy - D), T(u + P / 2, hy - 3 * D)
            if live[k] and live[k + 1]:
                out.append(f)
            elif not live[k] and not live[k + 1]:
                out.append(deep)
            elif k == 0 or k + 1 == n - 1:                                # beside a corner bay the core's face runs straight to the fold
                out.append(f)
            else:
                out += [f, deep] if live[k] else [deep, f]
        # the corner between this side and the next: the chamfer point of full()
        dx, dy = {"f": (34.7, -18.85), "r": (34.7, 18.85), "b": (-34.7, 18.85), "l": (-34.7, -18.85)}[side]
        out.append((CA.CX + dx, CA.CY + dy))
    return out


def build(B):
    LE.engine_mode()
    M = OF.mats()
    G = OF.glass("lme_glass_555", (.34, .30, .26))
    CA.M = OF.Proxy(CA.M, ("tower_windows",), G)
    CA.HALL.mat = LE.pane
    with OF.blinds(G, .35, 555):
        CA.build(B)
    core = (CA.CX - 23.5, CA.CY - 9.6, CA.CX + 23.5, CA.CY + 9.6)
    s = CA.SILLS[0]
    ring = OF.inset(outline(s + 2.35), .45)
    OF.plate(B, M, ring, core, s - .75, s + 2.35, random.Random(H("555", 0)), ("555", 0))
    skin(B)
    k = 5.5 + .3                                          # the lobby's glass stands on the inner ring 5.5 m in from the bays' line
    ring = OF.rect(CA.CX - CA.HX + k, CA.CY - CA.HY + k, CA.CX + CA.HX - k, CA.CY + CA.HY - k)
    OF.lobby(B, M, ring, core, .02, 10.25, random.Random(555), "555")


def skin(B):
    """the skin 0.3 m behind the glass (0.36 m in from the folds' faces) from the second row of windows up: a floor whose bay ends within
    it in two pieces, under the terrace the folds' line, over it the core's"""
    G = .36 + SK.GAP
    tops = sorted({t for v in CA.TOPS.values() for t in v})
    floors = []
    for j, s in enumerate(CA.SILLS):
        if j == 0:
            continue
        if s + 2.25 > CA.ROOF - 2.6:
            break
        nx = CA.SILLS[j + 1] if j + 1 < len(CA.SILLS) else CA.ROOF - .3
        kind = "plant" if nx - s > 6 else None
        live, dead = OF.inset(outline(s + 1.5), G), OF.inset(outline(nx - .05), G)
        cut = [t for t in tops if s + 1.5 < t < nx]
        if cut and not SK._same(live, dead):
            t = cut[0] - .05
            floors.append((s, min(s + 2.25, t), t, lambda z, R=live: R, kind, j))
            floors.append((t, nx, nx, lambda z, R=dead: R, kind, j))
        else:
            floors.append((s, s + 2.25, nx, lambda z, R=live: R, kind, j))
    SK.skin(B, "555_california", floors)

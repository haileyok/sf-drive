"""Carved ornament: heights drawn by the program -> texture sheets (normals, cavities) and light meshes that follow the outline.

  ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/reliefs.py [--look]      -> tex/relief_{c,m,n}.webp (stone), tex/gilt_{c,m,n}.webp (gold leaf)
  and $SF_SCRATCH/work/landmarks/reliefs.npz: per cell <name>_v (x, y, height in metres), <name>_f (triangles), <name>_u (texture coordinates)
  classic.py places them: LM.carve(wall, cell, u, z, width). A cell is drawn in metres, x to the right, y up, 0 = the wall.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import Delaunay

SCRATCH = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive"))
TEX = Path(__file__).resolve().parents[2] / "public/assets/landmarks/tex"
WORK = SCRATCH / "work/landmarks"
WORK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
import churri
import stucco

R = np.random.default_rng(11)


class Pad:
    """a height field of w x h metres at s pixels per metre; everything drawn is joined by its highest point"""

    def __init__(self, w, h, s):
        self.w, self.h, self.s = w, h, s
        self.W, self.H = int(round(w * s)), int(round(h * s))
        self.a = np.zeros((self.H, self.W), np.float32)

    def _box(self, x, y, r):
        i0, i1 = max(0, int((x - r) * self.s)), min(self.W, int((x + r) * self.s) + 2)
        k0, k1 = max(0, int((y - r) * self.s)), min(self.H, int((y + r) * self.s) + 2)
        if i0 >= i1 or k0 >= k1:
            return None
        X, Y = np.meshgrid((np.arange(i0, i1) + .5) / self.s, (np.arange(k0, k1) + .5) / self.s)
        return slice(k0, k1), slice(i0, i1), X - x, Y - y

    def ell(self, x, y, rx, ry, rz, a=0.0, z=0.0, cut=False, p=2.0):
        """ellipsoid; cut takes away instead"""
        q = self._box(x, y, max(rx, ry))
        if not q:
            return
        sy, sx, X, Y = q
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        d = np.abs((X * c + Y * s) / rx) ** p + np.abs((-X * s + Y * c) / ry) ** p
        h = np.sqrt(np.clip(1 - d, 0, 1)) * rz
        t = self.a[sy, sx]
        if cut:
            t -= np.minimum(h, np.maximum(t - z, 0))
        else:
            np.maximum(t, np.where(d < 1, z + h, 0), out=t)

    def stroke(self, pts, r0, r1=None, rz=1.0, z=0.0, z1=None, mid=None):
        """round bar along a line, radius from r0 to r1 (mid: thicker in the middle)"""
        P = np.array(pts, float)
        for _ in range(3 if 2 < len(P) < 12 else 0):  # round the corners
            P = np.vstack([P[:1], np.stack([P[:-1] * .75 + P[1:] * .25, P[:-1] * .25 + P[1:] * .75], 1).reshape(-1, 2), P[-1:]])
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        r1 = r0 if r1 is None else r1
        z1 = z if z1 is None else z1
        n = max(2, int(L[-1] * self.s / max(1.0, min(r0, r1) * self.s * .35)) + 1)
        for t in np.linspace(0, 1, min(n, 900)):
            x, y = np.interp(t * L[-1], L, P[:, 0]), np.interp(t * L[-1], L, P[:, 1])
            r = r0 + (r1 - r0) * t + (mid or 0) * 4 * t * (1 - t)
            self.ell(x, y, r, r, r * rz, z=z + (z1 - z) * t)

    def rect(self, x0, y0, x1, y1, z, bev=.01):
        X, Y = np.meshgrid((np.arange(self.W) + .5) / self.s, (np.arange(self.H) + .5) / self.s)
        d = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
        np.maximum(self.a, np.clip(d / max(bev, 1e-4), 0, 1) * z, out=self.a)

    def ring(self, x, y, rx, ry, r, rz=1.0, z=0.0, a0=0, a1=360):
        n = 90
        self.stroke([(x + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), y + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)], r, rz=rz, z=z)

    def leaf(self, x, y, a, L, w, rz=.35, lobes=4, z=0.0, curl=0.0):
        """acanthus leaf: a rib and lobes that get smaller towards the tip"""
        pts = []
        t = math.radians(a)
        px, py = x, y
        for i in range(13):
            pts.append((px, py))
            t += math.radians(curl) / 12
            px += math.cos(t) * L / 12
            py += math.sin(t) * L / 12
        for i in range(lobes):
            k = (i + .4) / lobes
            j = int(k * 11)
            (ax, ay), (bx, by) = pts[j], pts[j + 1]
            b = math.degrees(math.atan2(by - ay, bx - ax))
            q = w * (1 - .62 * k) * (.72 + .5 * math.sin(math.pi * min(1, k + .25)))
            for s in (-1, 1):
                c = b + s * 46
                self.ell(ax + math.cos(math.radians(c)) * q * .5, ay + math.sin(math.radians(c)) * q * .5, q * .62, q * .27, q * rz, c, z)
                self.ell(ax + math.cos(math.radians(c)) * q * .55, ay + math.sin(math.radians(c)) * q * .55, q * .5, q * .05, q * rz * .5, c, z + q * .1, cut=True)
        self.stroke(pts, w * .16, w * .05, rz=1.1, z=z + w * .06)

    def spiral(self, x, y, r, turns, a0, d=1, r0=.03, r1=.015, z=0.0, eye=1.5, rz=1.0):
        """scroll that winds in from radius r at angle a0; returns its outer end"""
        n = int(26 * turns)
        p = [(x + r * (1 - .86 * i / n) * math.cos(math.radians(a0 + d * 360 * turns * i / n)), y + r * (1 - .86 * i / n) * math.sin(math.radians(a0 + d * 360 * turns * i / n))) for i in range(n + 1)]
        self.stroke(p, r0, r1, z=z, rz=rz)
        self.ell(x, y, r1 * eye * 1.6, r1 * eye * 1.6, r1 * eye * 1.7, z=z)
        return p[0]

    def rosette(self, x, y, r, n=8, rz=.3, z=0.0, a=0.0):
        for k, q in ((n, 1.0), (n, .62)):
            for i in range(k):
                t = math.radians(a + 360 * (i + (.5 if q < 1 else 0)) / k)
                self.ell(x + math.cos(t) * r * q * .56, y + math.sin(t) * r * q * .56, r * q * .46, r * q * .27, r * rz * (1.25 if q < 1 else .8), math.degrees(t), z + (.1 * r if q < 1 else 0))
        self.ell(x, y, r * .2, r * .2, r * rz * 1.6, z=z)

    def soft(self, px):
        self.a = nd.gaussian_filter(self.a, px)
        return self

    def mirror(self):
        """left half over to the right"""
        n = self.W // 2
        self.a[:, self.W - n:] = np.maximum(self.a[:, self.W - n:], self.a[:, :n][:, ::-1])
        self.a[:, :n] = self.a[:, self.W - n:][:, ::-1]
        return self


def face(p, x, y, s, beard=False, hair=1.0):
    """a head of height s, from the front, round (x, y)"""
    e = lambda dx, dy, rx, ry, rz, a=0, z=0, cut=False: p.ell(x + dx * s, y + dy * s, rx * s, ry * s, rz * s, a, z * s, cut)
    e(0, 0, .33, .46, .36)
    e(0, .22, .30, .24, .34)
    for q in (-1, 1):
        e(q * .13, .05, .10, .055, .16, q * -6, .20, True)       # sockets
        e(q * .13, .045, .062, .032, .07, 0, .225)                # eyeballs
        e(q * .135, .125, .12, .028, .06, q * -14, .285)          # brows
        e(q * .17, -.10, .10, .11, .10, 0, .19)                   # cheeks
    p.stroke([(x, y + .10 * s), (x, y - .10 * s)], .032 * s, .055 * s, z=.30 * s, z1=.345 * s)
    for q in (-1, 1):
        e(q * .045, -.105, .034, .028, .05, 0, .32)
    e(0, -.19, .11, .03, .06, 0, .295)
    e(0, -.235, .085, .03, .06, 0, .29)
    e(0, -.215, .12, .010, .05, 0, .27, True)
    e(0, -.36, .10, .08, .10, 0, .22)
    r = np.random.default_rng(int(x * 1000 + s * 77))
    if beard:
        for q in (-1, 1):
            p.stroke([(x + q * .02 * s, y - .16 * s), (x + q * .13 * s, y - .185 * s), (x + q * .21 * s, y - .27 * s)], .035 * s, .015 * s, z=.27 * s, z1=.2 * s)
        for i in range(46):
            a = r.uniform(200, 340)
            k = r.uniform(.30, .60)
            bx, by = x + math.cos(math.radians(a)) * .42 * k * 1.5 * s, y - .12 * s + math.sin(math.radians(a)) * k * s
            p.spiral(bx, by, r.uniform(.035, .06) * s, 1.1, r.uniform(0, 360), r.choice((-1, 1)), .024 * s, .013 * s, z=(.24 - .16 * k) * s)
    for i in range(int(64 * hair)):
        a = r.uniform(18, 162) if i % 5 else r.choice((r.uniform(-42, 18), r.uniform(162, 222)))
        k = r.uniform(.44, .62) if i % 5 else r.uniform(.38, .52)
        bx, by = x + math.cos(math.radians(a)) * k * .86 * s, y + .07 * s + math.sin(math.radians(a)) * k * s
        p.spiral(bx, by, r.uniform(.05, .085) * s, 1.0, a + r.uniform(60, 120), r.choice((-1, 1)), .032 * s, .016 * s, z=(.30 - .28 * (k - .35)) * s)


def body(out, x, y, s, pose, seed=0, drape=1.0, z=0.0):
    """a draped figure from joints (in units of s): head, neck, hips, shoulders, elbows, hands, knees, feet"""
    r = np.random.default_rng(seed)
    p = Pad(out.w, out.h, out.s)
    J = {k: (x + v[0] * s, y + v[1] * s) for k, v in pose.items() if isinstance(v, tuple)}
    lim = lambda a, b, r0, r1, z0=0, z1=0: p.stroke([J[a], J[b]], r0 * s, r1 * s, rz=1.15, z=z + z0 * s, z1=z + z1 * s)
    nx, ny = J["neck"]
    hx, hy = J["hip"]
    ax = math.degrees(math.atan2(ny - hy, nx - hx))
    L = math.hypot(nx - hx, ny - hy)
    at = lambda t, o=0.0: (hx + (nx - hx) * t - (ny - hy) / L * o * s, hy + (ny - hy) * t + (nx - hx) / L * o * s)
    p.ell(*at(.70), L * .42, .145 * s, .13 * s, ax, z + .05 * s)
    p.ell(*at(.30), L * .40, .115 * s, .12 * s, ax, z + .04 * s)
    p.ell(*at(-.02), L * .28, .15 * s, .13 * s, ax, z + .03 * s)
    for q in (-1, 1):
        p.ell(*at(.76, q * .062), .075 * s, .068 * s, .045 * s, ax, z + .145 * s)
    lim("neck", "head", .048, .052, .06, .1)
    for i in "lr":
        if i + "el" in J:
            J["sh" + i] = (nx + (-.125 if i == "l" else .125) * s, ny - .045 * s)
            p.ell(*J["sh" + i], .066 * s, .062 * s, .07 * s, 0, z + .08 * s)
            lim("sh" + i, i + "el", .054, .043, .09, .10)
            lim(i + "el", i + "ha", .043, .028, .10, .12)
            p.ell(*J[i + "ha"], .038 * s, .032 * s, .035 * s, 0, z + .12 * s)
        if i + "kn" in J:
            lim("hip", i + "kn", .088, .066, .07, .13)
            lim(i + "kn", i + "ft", .064, .038, .13, .06)
            p.ell(*J[i + "ft"], .06 * s, .032 * s, .05 * s, 0, z + .05 * s)
    p.soft(.020 * s * p.s)  # flesh runs together at the joints
    if drape:
        q = Pad(out.w, out.h, out.s)
        if "lkn" in J:
            for k in range(15):  # cloth from the lap over both legs to the ground
                t = k / 14
                m = lambda n: (J["l" + n][0] * (1 - t) + J["r" + n][0] * t, J["l" + n][1] * (1 - t) + J["r" + n][1] * t)
                w = r.uniform(-.02, .02) * s
                a, b, c = (hx + (t - .5) * .22 * s, hy + .05 * s * r.random()), m("kn"), m("ft")
                q.stroke([a, (b[0] + w, b[1] - .035 * s * math.sin(math.pi * t)), (c[0] + w * 2, max(y, c[1]))], .032 * s, .022 * s, z=z + (.10 + .05 * (k % 2)) * s, z1=z + (.03 + .03 * (k % 2)) * s)
        for k in range(7):  # and across the chest from one shoulder
            t = (k - 3) * .028
            q.stroke([at(.98, .10 + t * .4), at(.62, t * 1.2), at(.12, -.13 + t)], .020 * s, .024 * s, z=z + (.135 + .02 * (k % 2)) * s)
        q.soft(.006 * s * q.s)
        np.maximum(p.a, q.a * drape, out=p.a)
    ex, ey = J["head"]
    e = lambda dx, dy, rx, ry, rz, a=0, zz=0, cut=False: p.ell(ex + dx * s, ey + dy * s, rx * s, ry * s, rz * s, a, z + zz * s, cut)
    lk = pose.get("look", 0)
    e(0, 0, .066, .088, .085, pose.get("tilt", 0), .10)
    e(-.01 * lk, .035, .084, .068, .075, 0, .09)
    for i in range(18):
        a = math.radians(r.uniform(-10, 190))
        e(math.cos(a) * .072, .03 + math.sin(a) * .062, .024, .020, .03, 0, .11)
    e(lk * .045, -.012, .013, .026, .035, 0, .165)
    for i in (-1, 1):
        e(lk * .03 + i * .026, .012, .017, .010, .03, 0, .155, True)
    e(lk * .035, -.052, .022, .007, .02, 0, .165)
    np.maximum(out.a, p.a, out=out.a)


# ------------------------------------------------------------------ the cells: name -> (pad, triangles wanted, sheet)

def cells():
    C = {}
    # masks on the keystones
    for n, b, seed in (("mask_m", True, 1), ("mask_f", False, 2)):
        p = Pad(.9, 1.15, 420)
        face(p, .45, .62 if b else .56, .62 if b else .70, b, 1.0 if b else 1.35)
        if not b:
            for q in (-1, 1):
                p.leaf(.45 + q * .30, .60, 80 if q > 0 else 100, .4, .16, z=.08)
                p.stroke([(.45 + q * .20, .30), (.45 + q * .10, .16), (.45, .12)], .035, .03, z=.05)
        C[n] = (p.soft(.8), 100, "relief")
    # shell and garland under the windows, festoon of the attic
    p = Pad(2.2, .95, 330)
    for q in (0, 1):
        x0, x1 = (.24, 1.1) if not q else (1.96, 1.1)
        for i in range(34):
            t = i / 33
            x, y = x0 + (x1 - x0) * t, .70 - .52 * math.sin(math.pi / 2 * t ** .8)
            for k in range(3):
                p.ell(x + R.uniform(-.05, .05), y + R.uniform(-.07, .07), R.uniform(.035, .06), R.uniform(.035, .06), .07 + .03 * math.sin(math.pi * t), z=.03)
        p.rosette(x0, .74, .13, 8)
        p.stroke([(x0, .66), (x0 - .02 * (1 - 2 * q), .40), (x0 + .03, .22)], .045, .02, z=.01)
        p.leaf(x0, .62, -90, .42, .12)
    p.rosette(1.1, .22, .12, 7, z=.06)
    C["festoon"] = (p.soft(.8), 130, "relief")
    # oval with a wreath, on a panel
    p = Pad(2.3, 3.2, 250)
    p.ring(1.15, 1.62, .72, 1.02, .05, z=.02)
    p.ring(1.15, 1.62, .97, 1.30, .035, z=.02)
    for i in range(44):
        a = 2 * math.pi * i / 44
        x, y = 1.15 + .85 * math.cos(a), 1.62 + 1.16 * math.sin(a)
        d = math.degrees(a) + (90 if math.cos(a) < 0 else -90) * (1 if math.sin(a) < .98 else 0)
        p.ell(x + .05 * math.cos(a), y + .05 * math.sin(a), .13, .05, .075, d + 28, .04)
        p.ell(x - .05 * math.cos(a), y - .05 * math.sin(a), .13, .05, .075, d - 28, .04)
        if i % 4 == 0:
            p.ell(x, y, .05, .05, .09, 0, .05)
    for q in (-1, 1):
        p.spiral(1.15 + q * .55, 2.98, .16, 1.4, 90, q, .04, .02, z=.03)
        p.leaf(1.15 + q * .9, .52, 90 - q * 40, .5, .2)
        p.spiral(1.15 + q * .62, .24, .15, 1.4, 270, -q, .04, .02, z=.03)
    p.leaf(1.15, 2.86, 90, .32, .24)
    p.rosette(1.15, .30, .18, 8, z=.03)
    C["oval"] = (p.soft(.8), 260, "relief")
    # shield between horns of plenty, over the doors
    p = Pad(4.6, 1.6, 220)
    p.ell(2.3, .84, .46, .60, .22, p=2.6)
    p.ring(2.3, .84, .50, .64, .055, z=.05)
    for q in (-1, 1):
        x = lambda v: 2.3 + q * v
        p.spiral(x(.50), 1.38, .15, 1.4, 180 if q > 0 else 0, -q, .05, .025, z=.06)
        p.spiral(x(.46), .26, .14, 1.4, 0 if q > 0 else 180, -q, .045, .022, z=.05)
        for i in range(60):
            t = R.uniform(0, 1)
            w = .26 * math.sin(math.pi * min(1, .25 + .8 * t)) * (1 - .55 * t)
            p.ell(x(.72 + 1.35 * t), .92 + .22 * math.sin(3.2 * t) - .42 * t + R.uniform(-w, w), R.uniform(.045, .085), R.uniform(.045, .085), .12, 0, .05 * R.random())
        p.leaf(x(.66), .62, -18 if q > 0 else 198, .95, .34, z=.02, curl=-30 * q)
        p.leaf(x(.70), 1.18, 12 if q > 0 else 168, .85, .30, z=.02, curl=-45 * q)
        p.leaf(x(1.5), .66, -30 if q > 0 else 210, .65, .24, z=.01, curl=40 * q)
        p.stroke([(x(1.2), 1.1), (x(1.7), 1.22), (x(2.05), .95), (x(2.16), .55)], .035, .015, z=.02)
    p.leaf(2.3, 1.42, 90, .2, .26, z=.06)
    C["shield"] = (p.soft(.8), 420, "relief")
    # frieze: bucranium-like metope with a ring, and one with a rosette
    for n in ("metope_a", "metope_b"):
        p = Pad(1.0, .62, 300)
        if n[-1] == "a":
            p.ring(.5, .31, .235, .235, .025, z=.01)
            p.ring(.5, .31, .16, .16, .018, z=.01)
            p.rosette(.5, .31, .13, 8, z=.01)
        else:
            p.leaf(.5, .30, 200, .40, .20, curl=60)
            p.leaf(.5, .30, -20, .40, .20, curl=-60)
            p.ell(.5, .33, .12, .15, .11)
            p.ell(.5, .45, .16, .06, .09)
            p.spiral(.26, .44, .09, 1.2, 0, 1, .022, .012)
            p.spiral(.74, .44, .09, 1.2, 180, -1, .022, .012)
        C[n] = (p.soft(.7), 70, "relief")
    # running dog on the parapet, one wave of 0.9 m
    p = Pad(1.0, .62, 300)
    p.spiral(.44, .31, .23, 1.6, 270, 1, .04, .022, z=.0)
    p.stroke([(.44, .08), (.70, .09), (.86, .2), (.98, .10)], .04, .035)
    p.leaf(.70, .14, 60, .26, .13)
    C["wave"] = (p.soft(.6), 60, "relief")
    # tympanum of the pediment: seven figures, the middle one seated on a throne (San Francisco between Industry and Commerce)
    p = Pad(20.0, 4.0, 102)
    sit = dict(head=(0, .98), neck=(0, .84), hip=(0, .40), lel=(-.26, .66), lha=(-.36, .86), rel=(.24, .62), rha=(.36, .46), lkn=(-.14, .30), lft=(-.16, .0), rkn=(.15, .32), rft=(.17, .02))
    lean = dict(head=(-.02, .92), neck=(0, .79), hip=(.10, .38), lel=(-.24, .58), lha=(-.10, .44), rel=(.20, .56), rha=(.40, .58), lkn=(.36, .40), lft=(.44, .04), rkn=(.46, .26), rft=(.70, .03), look=1)
    recl = dict(head=(-.10, .62), neck=(-.02, .52), hip=(.34, .20), lel=(-.20, .30), lha=(-.32, .10), rel=(.18, .40), rha=(.40, .36), lkn=(.66, .32), lft=(.98, .06), rkn=(.60, .14), rft=(1.04, .02), look=1)
    kneel = dict(head=(.02, .80), neck=(0, .68), hip=(-.06, .30), lel=(-.22, .50), lha=(-.10, .32), rel=(.22, .52), rha=(.36, .68), lkn=(.18, .26), lft=(.16, .0), rkn=(-.22, .06), rft=(-.46, .03))
    flip = lambda d: {k: ((-v[0], v[1]) if isinstance(v, tuple) else -v) for k, v in d.items()}
    p.rect(9.3, .05, 10.7, 2.1, .16, .1)
    body(p, 10, .15, 3.15, sit, 3, z=.12)
    body(p, 7.75, .12, 2.5, lean, 4, z=.05)
    body(p, 12.35, .12, 2.5, flip(kneel), 5, z=.05)
    body(p, 5.75, .10, 1.95, flip(recl), 6, z=.03)
    body(p, 14.2, .10, 1.95, recl, 7, z=.03)
    body(p, 3.6, .08, 1.45, flip(recl), 8, z=.0)
    body(p, 16.4, .08, 1.45, recl, 9, z=.0)
    p.ell(8.75, 1.15, .52, .74, .30, 8, .1)
    p.ring(8.75, 1.15, .53, .75, .05, z=.14)
    p.ring(11.35, .55, .42, .42, .06, z=.05)
    for i in range(8):
        a = math.pi * i / 4
        p.stroke([(11.35, .55), (11.35 + .42 * math.cos(a), .55 + .42 * math.sin(a))], .03, z=.04)
    for i in range(170):  # sheaves, fruit and ground at their feet
        x = R.uniform(1.6, 18.4)
        p.ell(x, R.uniform(.03, .16) + .10 * (1 - abs(x - 10) / 9), R.uniform(.06, .20), R.uniform(.05, .11), R.uniform(.06, .15), R.uniform(0, 180))
    for q in (-1, 1):
        p.leaf(10 + q * 8.6, .16, 90 - q * 78, 1.0, .20)
        for k in range(5):
            p.leaf(10 + q * (3.2 + .1 * k), 1.0 + .1 * k, 90 - q * (30 + 14 * k), .75, .18, z=.0)
    C["tympanum"] = (p.soft(.7), 1500, "relief")
    # console under the balcony, from the front
    p = Pad(.9, 1.7, 230)
    p.leaf(.45, .30, 90, 1.05, .52, rz=.42, lobes=5, z=.06)
    for q in (-1, 1):
        p.stroke([(.45 + q * .33, .2), (.45 + q * .36, 1.5)], .05, .06, z=.03)
        p.spiral(.45 + q * .20, 1.46, .17, 1.4, 90 - q * 90, -q, .05, .025, z=.08)
    p.rosette(.45, .18, .16, 7, z=.04)
    C["console"] = (p.soft(.8), 220, "relief")
    # giant of the Van Ness front: from the hips up, arms raised to the balcony
    p = Pad(1.9, 3.6, 170)
    at = dict(head=(-.03, .845), neck=(0, .765), hip=(0, .42), lel=(-.235, .80), lha=(-.10, .955), rel=(.235, .80), rha=(.10, .955), look=.4, tilt=8)
    body(p, .95, .10, 3.05, at, 21, drape=0, z=.12)
    q = Pad(1.9, 3.6, 170)
    for k in range(22):  # cloth round the hips, gathered to the pier below
        t = (k - 10.5) / 10.5
        q.stroke([(.95 + t * .40, 1.52 + .10 * math.cos(t * 2) + .03 * (k % 2)), (.95 + t * .43, 1.05), (.95 + t * .26 + .05, .55), (.95 + t * .10, .12 + .1 * abs(t))], .06, .035, z=.20 + .07 * (k % 2), z1=.03)
    for k in range(5):
        q.stroke([(.52, 1.62 - .06 * k), (.95, 1.40 - .07 * k), (1.40, 1.68 - .06 * k)], .045, .045, z=.27 + .03 * (k % 2))
    for k in range(9):  # and hanging from the raised arms
        t = (k - 4) / 4
        q.stroke([(.95 + t * .66, 2.62 - .1 * abs(t)), (.95 + t * .72, 2.2 - .2 * abs(t)), (.95 + t * .60, 1.70 + .1 * (k % 2))], .05, .02, z=.05 + .04 * (k % 2), z1=0) if abs(t) > .6 else None
    q.soft(1.2)
    np.maximum(p.a, q.a, out=p.a)
    C["giant"] = (p.soft(1.0), 650, "relief")

    # ------------- gold leaf
    # the crest over the doors: scrolls that climb to a ring with a rose, palmettes, urns
    p = Pad(2.4, 1.32, 400)
    p.stroke([(.1, .05), (2.3, .05)], .035, z=.0)
    p.ring(1.2, .66, .235, .235, .035, z=.03)
    p.ring(1.2, .66, .165, .165, .014, z=.03)
    for q in (0, 1):
        m = (lambda x: x) if not q else (lambda x: 2.4 - x)
        d = 1 if not q else -1
        p.spiral(m(.80), .24, .17, 1.5, 90, d, .036, .016, z=.02)
        p.spiral(m(.46), .20, .135, 1.4, 90, -d, .032, .015, z=.02)
        p.spiral(m(.20), .16, .09, 1.3, 90, d, .024, .012, z=.02)
        p.spiral(m(.92), .86, .12, 1.4, 270, -d, .032, .015, z=.02)
        p.stroke([(m(.80), .41), (m(.90), .56), (m(.88), .74)], .04, .03, z=.02)
        p.stroke([(m(1.04), .97), (m(1.12), 1.06), (m(1.2), 1.08)], .04, .03, z=.02)
        for a, L, x, y in ((150, .22, .74, .46), (110, .20, .62, .36), (160, .2, .40, .33), (60, .16, .90, 1.0), (170, .14, .22, .26)):
            p.leaf(m(x), y, a if not q else 180 - a, L, .11, z=.01)
        p.stroke([(m(.30), .30), (m(.30), .52)], .018, .012)
        for y, r in ((.34, .035), (.41, .045), (.48, .03), (.54, .02)):
            p.ell(m(.30), y, r, r * .8, r, z=.01)
        for i in range(5):
            p.leaf(1.2, .22, 90 + (i + .5) * 17 * d, .20, .07, z=.03)
    p.leaf(1.2, 1.06, 90, .22, .20, z=.03)
    p.leaf(1.2, 1.10, 130, .14, .09, z=.02)
    p.leaf(1.2, 1.10, 50, .14, .09, z=.02)
    p.rosette(1.2, .66, .14, 8, .34, z=.03)
    C["crest"] = (p.soft(.7), 440, "gilt")
    # rail of the great balcony: a mask between scrolls, one panel of 4.6 x 0.9 m
    p = Pad(4.6, .92, 380)
    face(p, 2.3, .46, .42, False, .9)
    for q in (0, 1):
        m = (lambda x: x) if not q else (lambda x: 4.6 - x)
        d = 1 if not q else -1
        for x, r, s in ((1.52, .31, 1), (.86, .30, -1), (.28, .24, 1)):
            p.spiral(m(x), .46 if s > 0 else .45, r, 1.75, 90 * s, d * s, .042, .02, z=.015)
            p.rosette(m(x), .46, r * .40, 6, rz=.45, z=.03)
            for a in (30, 100, 170, 240, 310):
                p.leaf(m(x) + math.cos(math.radians(a)) * r * .92, .46 + math.sin(math.radians(a)) * r * .92, a + 60 * d * s, .16, .085, z=.01)
        p.stroke([(m(2.06), .30), (m(1.86), .16), (m(1.52), .13)], .045, .035, z=.015)
        p.stroke([(m(1.20), .62), (m(1.14), .80), (m(.86), .77)], .04, .035, z=.015)
        p.stroke([(m(.55), .3), (m(.46), .16), (m(.28), .2)], .035, .03, z=.015)
    C["rail"] = (p.soft(.7), 560, "gilt")
    p = Pad(.62, .92, 380)
    p.ring(.31, .46, .22, .34, .035, z=.01)
    face(p, .31, .45, .40, True, .8)
    for a in (90, 270):
        p.leaf(.31, .46 + (.3 if a == 90 else -.3), a, .15, .12)
    C["rail_post"] = (p.soft(.7), 130, "gilt")
    # sunflower of the small balconies
    p = Pad(.5, .5, 420)
    p.rosette(.25, .25, .20, 9, rz=.30)
    p.ell(.25, .25, .07, .07, .09)
    C["sunflower"] = (p.soft(.6), 20, "gilt")
    # chain of rings and lozenges round the door, one link of 0.3 m
    p = Pad(.17, .34, 640)
    p.ring(.085, .17, .048, .105, .014, z=.004)
    p.rosette(.085, .17, .04, 6, rz=.4)
    for y in (.02, .32):
        p.ell(.085, y, .035, .022, .02)
    C["chain"] = (p.soft(.6), 20, "gilt")
    # ends of the bars beside the doors
    p = Pad(.62, .95, 400)
    for q in (-1, 1):
        p.spiral(.31 + q * .13, .74, .10, 1.4, 90, q, .026, .013, z=.01)
        p.spiral(.31 + q * .15, .36, .09, 1.4, 270, -q, .024, .012, z=.01)
        p.leaf(.31 + q * .06, .55, 90 - q * 52, .26, .13)
        p.leaf(.31 + q * .05, .30, 270 + q * 48, .22, .11)
    p.leaf(.31, .46, 90, .42, .22, rz=.4)
    p.leaf(.31, .40, 270, .36, .18, rz=.4)
    C["spray"] = (p.soft(.7), 130, "gilt")
    p = Pad(.62, .62, 400)
    for a in range(0, 360, 90):
        p.leaf(.31, .31, a, .27, .17, rz=.4)
    for a in range(45, 360, 90):
        p.stroke([(.31, .31), (.31 + .27 * math.cos(math.radians(a)), .31 + .27 * math.sin(math.radians(a)))], .020, .024)
    p.ell(.31, .31, .06, .06, .07)
    C["cross"] = (p.soft(.7), 110, "gilt")
    # frame of a bull's eye in the dome
    p = Pad(1.9, 2.3, 230)
    p.ring(.95, 1.0, .42, .46, .10, z=.03)
    for q in (-1, 1):
        p.spiral(.95 + q * .50, .44, .22, 1.4, 90, q, .07, .035, z=.03)
        p.spiral(.95 + q * .45, 1.62, .20, 1.4, 270, -q, .065, .03, z=.03)
        p.leaf(.95 + q * .62, 1.0, 90 - q * 12, .6, .24)
        p.leaf(.95 + q * .1, 1.62, 90 - q * 40, .5, .24)
    p.leaf(.95, 1.62, 90, .62, .34, z=.03)
    p.leaf(.95, .50, 270, .46, .30, z=.02)
    C["bull"] = (p.soft(.8), 130, "gilt")
    return C


def doors():
    """the ironwork of City Hall's doors, after photos: the crest before the lunette, one panel beside the doors, the links of the frame. A sheet of its own, `door`"""
    C = {}
    W = 2.4
    p = Pad(W, 1.46, 620)
    cos, sin = (lambda a: math.cos(math.radians(a))), (lambda a: math.sin(math.radians(a)))
    # the wreath: laurel round a ring, a rose in it
    p.ring(1.2, .60, .215, .255, .020, z=.03)
    p.ring(1.2, .60, .145, .180, .010, z=.03)
    for i in range(30):
        a = 12 * i
        p.ell(1.2 + .215 * cos(a), .60 + .255 * sin(a), .034, .018, .030, a + 58, z=.045)
        p.ell(1.2 + .215 * cos(a + 6), .60 + .255 * sin(a + 6), .032, .016, .026, a + 128, z=.045)
    p.rosette(1.2, .60, .115, 8, .40, z=.03, a=22)
    # under it: a shell with drops
    for i in range(7):
        t = (i - 3) / 3
        p.stroke([(1.2 + t * .05, .30), (1.2 + t * .19, .13 + .05 * abs(t))], .012, .034, z=.03)
    p.stroke([(.98, .335), (1.42, .335)], .022, z=.03)
    for q in (0, 1):
        m = (lambda x: x) if not q else (lambda x: W - x)
        d = 1 if not q else -1
        A = lambda a: a if not q else 180 - a
        def lf(x, y, a, L, w, z=.012, curl=0.0, lobes=5): p.leaf(m(x), y, A(a), L, w, rz=.42, lobes=lobes, z=z, curl=curl * d)
        # two great leaves rise from the wreath and roll over towards the cup
        S = [(.96, .72), (.93, .90), (1.00, 1.05), (1.10, 1.10)]
        p.stroke([(m(x), y) for x, y in S], .042, .026, z=.035, rz=1.1)
        p.spiral(m(1.085), 1.02, .082, 1.35, 90, -d, .026, .012, z=.04)
        for x, y, a, L, w, c in ((.95, .78, 118, .19, .12, 40), (.93, .90, 92, .20, .12, 30), (.985, 1.03, 72, .17, .10, 30), (.96, .74, 160, .17, .10, 50), (1.10, 1.10, 60, .12, .07, 0)):
            lf(x, y, a, L, w, .03, -c)
        # the long scroll down to the side, its big volute and the leaf that ends it
        S = [(.97, .52), (.86, .50), (.76, .40), (.64, .44), (.52, .50), (.40, .47)]
        p.stroke([(m(x), y) for x, y in S], .032, .030, z=.02)
        p.spiral(m(.40), .265, .205, 1.85, 90, d, .034, .014, z=.018)
        p.rosette(m(.40), .265, .052, 7, .5, z=.03)
        p.spiral(m(.76), .215, .125, 1.6, 100, -d, .026, .012, z=.018)
        p.spiral(m(.135), .30, .085, 1.4, 80, -d, .024, .011, z=.018)
        S = [(.30, .455), (.20, .46), (.10, .41), (.05, .32)]
        p.stroke([(m(x), y) for x, y in S], .026, .02, z=.018)
        for x, y, a, L, w, c in ((.62, .45, 150, .17, .10, 45), (.50, .50, 125, .15, .09, -30), (.80, .43, 100, .16, .09, 40), (.88, .50, 142, .16, .10, 30), (.60, .40, 232, .14, .08, 40), (.27, .47, 150, .15, .09, 40),
                                 (.12, .42, 165, .11, .07, 40), (.21, .16, 205, .16, .09, -40), (.58, .13, 340, .14, .08, 40), (.93, .40, 205, .14, .08, -40), (.90, .13, 20, .12, .07, 0), (.64, .30, 260, .13, .07, 30), (.05, .22, 262, .12, .07, 0)):
            lf(x, y, a, L, w, .012, c, 4)
        # the flame on its stem
        x = m(.50)
        p.stroke([(x, .52), (x, .92)], .012, .008, z=.02)
        for y, r, h in ((.555, .050, .016), (.60, .030, .02), (.655, .055, .026), (.71, .026, .014), (.755, .042, .022), (.805, .020, .012), (.845, .030, .018), (.90, .014, .03)):
            p.ell(x, y, r, h, r * .9, z=.012)
        for s in (-1, 1): p.leaf(x, .64, 90 + s * 40, .075, .045, z=.02)
        # little fillers: buds on thin stems
        for x, y, a in ((.70, .56, 95), (.30, .60, 110), (.17, .56, 120), (.88, .24, 60)):
            p.stroke([(m(x), y - .10), (m(x + .02 * cos(a)), y)], .010, .007, z=.012); p.ell(m(x), y + .015, .016, .026, .018, z=.012)
    # the cup at the top
    p.stroke([(1.2, .88), (1.2, 1.18)], .020, .016, z=.04)
    for y, rx, ry in ((1.13, .042, .016), (1.17, .024, .016), (1.215, .060, .036), (1.255, .078, .018)): p.ell(1.2, y, rx, ry, rx * .9, z=.04)
    for a, L in ((90, .17), (66, .15), (114, .15), (40, .13), (140, .13)): p.leaf(1.2 + .05 * cos(a), 1.25, a, L, .075, rz=.5, z=.05)
    p.ell(1.2, .90, .034, .034, .05, z=.04)
    C["door_crest"] = (p.soft(.7), 1500, "door")
    # a panel beside the doors: two rods with beads, leaves at the head, a star of leaves, a shell at the foot; the field between them is open
    w, h = .46, 3.30
    p = Pad(w, h, 400)
    c = w / 2
    for q in (-1, 1):
        p.stroke([(c + q * .055, .16), (c + q * .055, 1.02), (c + q * .02, 1.16), (c + q * .06, 1.40), (c + q * .06, 2.62)], .0085, .0085, z=.004)
        p.stroke([(c + q * .175, .10), (c + q * .175, h - .30)], .0065, .0065, z=.003)
        for y in (1.62, 1.95, 2.28): p.ell(c + q * .06, y, .017, .034, .018, z=.004)
        for y in (.34, 1.42): p.ell(c + q * .175, y, .014, .03, .014, z=.003)
        p.spiral(c + q * .115, .115, .070, 1.35, 90, q, .016, .008, z=.008)
        p.spiral(c + q * .12, 3.17, .075, 1.35, 270, -q, .018, .009, z=.008)
        p.spiral(c + q * .10, 2.70, .055, 1.3, 90, q, .014, .007, z=.008)
        for y, a, L, ww in ((2.94, 90 - q * 38, .20, .10), (2.88, 270 + q * 48, .19, .10), (2.74, 90 - q * 60, .13, .07), (.20, 90 - q * 40, .16, .085)): p.leaf(c + q * .03, y, a, L, ww, z=.008)
        for y, a in ((1.09, 90 - q * 55), (1.09, 270 + q * 55)): p.leaf(c, y, a, .17, .085, z=.006)
    for a, y, L, ww in ((90, 2.90, .34, .14), (270, 2.94, .40, .13), (270, 2.62, .30, .06), (90, .10, .28, .12), (90, 1.10, .22, .09), (270, 1.08, .22, .09)): p.leaf(c, y, a, L, ww, rz=.45, z=.010, lobes=5)
    p.rosette(c, 1.09, .055, 8, .5, z=.02)
    p.rosette(c, 2.92, .055, 8, .5, z=.02)
    for y in (2.27, 2.20, 2.14): p.ell(c, y, .02 - .004 * (2.27 - y) * 10, .024, .02, z=.006)
    p.stroke([(c, 2.35), (c, 2.10)], .006, .004, z=.004)
    for q in (-1, 1): p.stroke([(c + q * .02, .05), (c + q * .20, .06)], .014, .010, z=.006)
    C["door_side"] = (p.soft(.6), 760, "door")
    # links of the frame: an oval ring, a rose, a knot between two of them; 0.21 m, laid on their side over the doors
    p = Pad(.125, .21, 900)
    p.ring(.0625, .105, .036, .066, .0095, z=.004)
    p.rosette(.0625, .105, .024, 6, rz=.5, z=.004)
    for y in (0, .21):
        p.ell(.0625, y, .024, .020, .017)
        for q in (-1, 1): p.ell(.0625 + q * .034, y, .016, .011, .012)
    C["door_link"] = (p.soft(.6), 46, "door")
    q = Pad(.21, .125, 900)
    q.a = p.a.T.copy()
    C["door_linkh"] = (q, 46, "door")
    return C


# ------------------------------------------------------------------ mesh that follows the outline

def mesh(p, want):
    """points on the outline and where the surface bends, joined by triangles inside the outline -> v (x, y, z), f"""
    from contourpy import contour_generator
    a = np.pad(p.a, 1)
    top = a.max()
    eps = max(.004, top * .05)
    lines = contour_generator(z=a, name="serial").lines(eps)
    m = a > eps
    L = sum(np.hypot(*np.diff(l, axis=0).T).sum() for l in lines)
    nb = want * .42
    step = max(2.0, L / nb)
    pts = []
    for l in lines:
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
        if s[-1] < 3 * step * .8:
            if s[-1] < 8:
                continue
            k = 4
        else:
            k = max(4, int(s[-1] / step))
        t = np.arange(k) / k * s[-1]
        pts += list(zip(np.interp(t, s, l[:, 0]), np.interp(t, s, l[:, 1])))
    edge = len(pts)
    B = nd.gaussian_filter(a, max(1.0, step * .3))
    P = np.array(pts)
    z = [0.0] * edge
    k = max(3, int(step * .9))
    H, W = a.shape
    for it in range(14):
        ni = (want / 2 - edge / 2) * (it + 1) / 14
        T = Delaunay(P)
        ys, xs = np.nonzero(m)
        q = np.column_stack([xs, ys]).astype(float)
        si = T.find_simplex(q)
        ok = si >= 0
        q, si = q[ok], si[ok]
        X = T.transform[si]
        b = np.einsum("nij,nj->ni", X[:, :2], q - X[:, 2])
        w = np.column_stack([b, 1 - b.sum(1)])
        zz = np.array(z)
        e = np.zeros_like(a)
        yy, xx = q[:, 1].astype(int), q[:, 0].astype(int)
        e[yy, xx] = np.abs((zz[T.simplices[si]] * w).sum(1) - B[yy, xx])
        dist = nd.distance_transform_edt(m)
        e[dist < 1.5] = 0
        mx = nd.maximum_filter(e, size=2 * k + 1)
        c = np.argwhere((e == mx) & (e > top * .02))
        c = c[np.argsort(-e[c[:, 0], c[:, 1]])][:max(0, int(ni - (len(P) - edge)))]
        if len(c):
            P = np.vstack([P, c[:, ::-1]])
            z += [float(B[i, j]) for i, j in c]
    T = Delaunay(P)
    f = T.simplices
    ce = P[f].mean(1)
    mids = [(P[f[:, i]] + P[f[:, (i + 1) % 3]]) / 2 for i in range(3)]
    g = nd.map_coordinates(nd.binary_dilation(m, iterations=1).astype(float), ce.T[::-1], order=0) > .5
    big = nd.binary_dilation(m, iterations=max(1, int(step * .3))).astype(float)
    for q in mids:
        g &= nd.map_coordinates(big, q.T[::-1], order=0) > .5
    f = f[g]
    A, B2 = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]
    s = A[:, 0] * B2[:, 1] - A[:, 1] * B2[:, 0]
    f = np.where((s < 0)[:, None], f[:, ::-1], f)
    v = np.column_stack([(P - .5) / p.s, np.array(z)])
    return v.astype(np.float32), f.astype(np.int32)


def lay(C, sheet, N):
    """shelves: cells into a sheet of N x N -> name -> (x, y, scale)"""
    items = sorted([n for n in C if C[n][2] == sheet], key=lambda n: -C[n][0].H)
    x = y = h = 0
    g = 6
    out = {}
    for n in items:
        p = C[n][0]
        if x + p.W + g > N:
            x, y, h = 0, y + h + g, 0
        assert x + p.W <= N and y + p.H <= N, (sheet, n, x, y, p.W, p.H)
        out[n] = (x, y)
        x += p.W + g
        h = max(h, p.H)
    return out


LOW = dict(door_crest=110, door_side=70, rail=90, crest=60, bull=24, tympanum=260, giant=130,
           cs_band=170, cs_orn=170, cs_drop=60, cs_col=70, cs_cart=90, cs_oval=100, cs_aed=130, cs_vol=40, cs_frieze=60, cs_leaf=16,
           md_strip=95, md_corner=60, md_cart=130, md_vol=46, md_med=64, md_frieze=56, md_crest=90, md_drop=40, md_shell=44, md_low=56, md_panel=40, md_apron=60, md_side=160, md_dia=36, md_crown=90, md_saint=120)  # second net for the middle form


def main():
    only = next((q for q in ("door", "mission") if f"--{q}" in sys.argv), None)     # that sheet alone; the others stay as they are
    C = doors() if only == "door" else churri.cells(Pad, face) if only else {**cells(), **stucco.cells(Pad, face), **doors(), **churri.cells(Pad, face)}
    LOW.update(churri.LOW)
    f = WORK / "reliefs.npz"
    data = dict(np.load(f)) if f.exists() else {}       # grace_sheets.py puts its own there, too
    for sheet, N in (("relief", 2048), ("gilt", 2048), ("castro", 2048), ("door", 2048), ("mission", 2048)):
        if only and sheet != only:
            continue
        at = lay(C, sheet, N)
        nrm = np.zeros((N, N, 3), np.float32)
        nrm[..., 2] = 1
        ao = np.ones((N, N), np.float32)
        tan = np.zeros((N, N), np.float32)
        for n, (x, y) in at.items():
            p = C[n][0]
            q = np.pad(p.a, 3) * p.s  # pixels
            dx, dy = nd.sobel(q, 1) / 8, nd.sobel(q, 0) / 8
            k = np.stack([-dx, -dy, np.ones_like(q)], -1)
            k /= np.linalg.norm(k, axis=-1, keepdims=True)
            o = np.ones_like(q)
            for s in (2, 5, 12, 26):
                o -= np.clip((nd.gaussian_filter(q, s) - q) / (s * 1.5), 0, 1) * .42
            y0 = N - y - p.H  # rows from the top; v = 1 at row 0
            nrm[y0:y0 + p.H, x:x + p.W] = k[3:-3, 3:-3][::-1]
            ao[y0:y0 + p.H, x:x + p.W] = np.clip(o, .15, 1)[3:-3, 3:-3][::-1]
            if sheet == "castro":  # fields painted tan between the white ornament
                Y, X = (np.mgrid[0:p.H, 0:p.W] + .5) / p.s
                for kind, a, b, u, v in stucco.TAN.get(n, ()):
                    f = ((X - a) / u) ** 2 + ((Y - b) / v) ** 2 < 1 if kind == "o" else (np.abs(X - a) < u) & (np.abs(Y - b) < v)
                    tan[y0:y0 + p.H, x:x + p.W] = np.maximum(tan[y0:y0 + p.H, x:x + p.W], nd.gaussian_filter((f & (p.a < .024)).astype(np.float32), .8)[::-1])
            for k, want in ((n, C[n][1] * (1.7 if sheet == "castro" else 1)), (n + "_lo", LOW.get(n))):
                if want:
                    v, f = mesh(p, want)
                    data[k + "_v"], data[k + "_f"] = v, f
                    data[k + "_u"] = np.column_stack([(x + v[:, 0] * p.s) / N, (y + v[:, 1] * p.s) / N]).astype(np.float32)
                    data[k + "_s"] = np.array([p.w, p.h, 1 if sheet in ("gilt", "door") else 0], np.float32)
            print(f"{n}: {p.W}x{p.H} px, {len(f)} triangles")
        grain = nd.gaussian_filter(R.standard_normal((N, N)), .8, mode="wrap")
        grain /= grain.std()
        blot = nd.gaussian_filter(R.standard_normal((N, N)), 24, mode="wrap")
        blot /= blot.std()
        to = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
        enc = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 0, 1) ** (1 / 2.4) - .055)
        if sheet == "castro":  # painted many times: the colour comes from the paint, dust lies in the hollows
            c = .75 * (1 + .015 * grain + .03 * blot) * (.32 + .68 * ao ** 1.5)
            c = np.stack([c, c * (.96 + .04 * ao), c * (.87 + .13 * ao)], -1) * (1 - tan[..., None] * np.array([.14, .26, .44]))
            m = np.stack([ao, .72 + .02 * grain, 0 * ao], -1)
        elif sheet == "relief":
            c = .75 * (1 + .05 * grain + .05 * blot) * (.35 + .65 * ao ** 1.3)
            c = np.stack([c, c * (.985 + .015 * ao), c * (.95 + .05 * ao)], -1)
            m = np.stack([ao, .80 + .02 * grain, 0 * ao], -1)
        elif sheet == "mission":  # painted cement: warm dirt in the hollows, little on what the rain reaches
            c = .75 * (1 + .025 * grain + .05 * blot) * (.30 + .70 * ao ** 1.4)
            c = np.stack([c, c * (.975 + .025 * ao), c * (.90 + .10 * ao)], -1)
            m = np.stack([ao, .74 + .02 * grain, 0 * ao], -1)
        elif sheet == "door":  # leaf of a pale old gold, dull, brown in the hollows
            c = (.90 - .05 * np.clip(blot, -2, 2) * .5)[..., None] * (np.array([.20, .13, .06]) + np.array([.80, .87, .94]) * ao[..., None] ** 1.6)
            m = np.stack([ao, .36 + .30 * (1 - ao) + .04 * np.clip(blot, -1, 1), np.clip(1.15 * ao, .2, .95)], -1)
        else:  # leaf over red ground: worn on what stands out, dull in the hollows
            wear = np.clip(.5 * blot + .5 * grain - 1.35, 0, 1) * .5
            c = np.stack([np.full((N, N), .92), np.full((N, N), .92), np.full((N, N), .92)], -1) * (.30 + .70 * ao)[..., None]
            c *= 1 - wear[..., None] * np.array([.25, .5, .5])
            m = np.stack([ao, .30 + .28 * (1 - ao) + .05 * np.abs(grain) + .25 * wear, 1 - .6 * wear], -1)
        for k, a, ql in (("c", enc(c), 86), ("m", m, 84), ("n", nrm * .5 + .5, 90)):
            f = TEX / f"{sheet}_{k}.webp"
            im = Image.fromarray(to(a))
            if sheet == "mission" and k == "m":
                im = im.resize((N // 2, N // 2), Image.BOX)
            im.save(f, quality=ql, method=6)
            print(f.name, f.stat().st_size // 1024, "kB")
    np.savez(WORK / "reliefs.tmp.npz", **data)      # other scripts may be reading it
    os.replace(WORK / "reliefs.tmp.npz", WORK / "reliefs.npz")
    if "--look" in sys.argv:
        ims = []
        for sheet in (only,) if only else ("relief", "gilt", "castro", "door", "mission"):
            n = np.asarray(Image.open(TEX / f"{sheet}_n.webp"), float) / 127.5 - 1
            c = np.asarray(Image.open(TEX / f"{sheet}_c.webp"), float) / 255
            l = np.array([-.5, .62, .6])
            s = np.clip((n * l).sum(-1), 0, 1)[..., None] * .85 + .12
            ims.append(Image.fromarray(to(c * s * (1.25 if sheet not in ("gilt", "door") else np.array([1.5, 1.2, .55])))).resize((1000, 1000), Image.LANCZOS))
        s = Image.new("RGB", (1000 * len(ims), 1000))
        for i, im in enumerate(ims):
            s.paste(im, (1000 * i, 0))
        s.save(WORK / "reliefs.png")


if __name__ == "__main__":
    main()

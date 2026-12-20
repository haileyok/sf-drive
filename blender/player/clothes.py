"""The clothes of a person: clothes.py <person> [jeans tee jacket] -> WORK/<person>_<garment>_<level>.npz. Patterns in metres in the size of the base mesh, sewn and hung on the body."""
import sys, os, time
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from person import PEOPLE, WORK
from cloth import Garment, Body, curve, length, run, norm
from pose import Rig, rot
import texel as T

smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))
mirror = lambda p: np.asarray(p) * [-1, 1]


class Wearer:
    """the body as it moves from arms and legs apart to the pose of the base mesh"""
    def __init__(s, name):
        B = np.load(f"{WORK}/body.npz"); s.rig = Rig(name); v, f = B["v2"].astype(float), B["f2"]; keep = v[:, 2] < 1.43; W1 = s.rig.W; t = cKDTree(B["v1"]); d, i = t.query(v, 3); w = 1 / np.maximum(d, 1e-5); w /= w.sum(1)[:, None]; W = (W1[i] * w[..., None]).sum(1)
        n = T.normals(v, f); hands = W[:, [k for k, q in enumerate(s.rig.names) if q[:4] in ("hand", "thum", "inde", "midd", "ring", "pink")]].sum(1) > .6; H = np.load(f"{WORK}/{name}_head.npz"); hv = H["v"][:11248].astype(float); hn = T.normals(hv, H["f"][:11144]); hk = hv[:, 2] < 1.46
        foot = smooth(.115, .085, v[:, 2]); v = v + n * (.011 * foot)[:, None] * [1, 1, .3]                       # room for the shoe
        keep &= ~hands; tr = cKDTree(H["v"][:11248]); under = tr.query(v)[0] < .02; keep &= ~(under & (v[:, 2] > 1.36)); wi = t.query(hv[hk])[1]; s.v, s.n, s.W = np.vstack([v[keep], hv[hk]]), np.vstack([n[keep], hn[hk]]), np.vstack([W[keep], W1[wi]])

    def turns(s, arms, legs=0., hip=(0, 0), knee=(0, 0), lean=0., elbow=(0, 0), swing=(0, 0), twist=0., side=0.):
        """degrees: arms up from the pose of the mesh, legs apart, hips and knees bent (left, right), back bent forward"""
        r = {}
        for k, a in (("L", 1), ("R", -1)): i = int(a < 0); r["uarm" + k] = rot([0, 1, 0], -arms * a) @ rot([1, 0, 0], -swing[i]); r["farm" + k] = rot([1, 0, 0], -elbow[i]); r["thigh" + k] = rot([0, 1, 0], -legs * a) @ rot([1, 0, 0], -hip[i]); r["shin" + k] = rot([1, 0, 0], knee[i])
        for k in ("spine1", "spine2", "chest"): r[k] = rot([0, 0, 1], twist / 3) @ rot([0, 1, 0], side / 3) @ rot([1, 0, 0], lean / 3)
        return r

    def at(s, arms, legs=0., more=(), **bend):
        p, n = s.rig.skin(s.v, s.W, s.rig.pose(s.turns(arms, legs, **bend)), s.n)
        for q, m in more: p, n = np.vstack([p, q]), np.vstack([n, m])
        return Body(p, n)

    def limb(s, bones, arms, legs=0.):
        M = s.rig.pose(s.turns(arms, legs)); return np.array([M[max(s.rig.parent[s.rig.i[b]], 0) if k else s.rig.i[b]] @ np.r_[s.rig.joint[s.rig.i[b]], 1] for k, b in enumerate(bones)] + [M[s.rig.i[bones[-1]]] @ np.r_[s.rig.end[s.rig.i[bones[-1]]], 1]])


def along(line, t):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; k = np.clip(np.searchsorted(s, t, "right") - 1, 0, len(s) - 2); d = norm(np.diff(line, axis=0)); return line[k] + d[k] * (t - s[k])[:, None], d[k]


def tube(line, t, ang, r, out, front):
    """round a limb: ang 0 looks `out`, a quarter turn looks to the front"""
    c, d = along(line, t); o = norm(out - d * (d @ out)[:, None]); F = np.cross(o, d); F *= np.sign((F * front).sum(1))[:, None]; return c + (o * np.cos(ang)[:, None] + F * np.sin(ang)[:, None]) * r[:, None]


def save(name, what, g, level, **more):
    np.savez(f"{WORK}/{name}_{what}_{level}.npz", x=g.x, n=g.normals(), uv=g.uv, f=g.f, pan=g.pan, names=g.names, one=g.one, sew=g.sew, h=g.h, **{"e_%s_%s" % k: i for k, i in g.edge.items()}, **more); print("saved", what, level, len(g.uv), len(g.f), flush=True)


def body_of(g, off=.0008): return [(g.x + g.normals() * off, g.normals())]


def jeans(name, w):
    """slim straight five-pocket jeans; panel x across, y = height"""
    top, cr, kn, he = .968, .752, .455, .038; fw, bw = .230, .250; P = {}; S = []
    F = dict(waist=[(.026, top), (fw - .004, top - .012)], rise=curve([(fw - .004, top - .012), (fw, cr + .10), (fw + .004, cr + .045), (fw + .036, cr)]), inseam=curve([(fw + .036, cr), (.136 + .108, cr - .10), (.136 + .094, kn), (.136 + .086, he)]), hem=[(.136 + .086, he), (.136 - .086, he)], side=curve([(.136 - .086, he), (.136 - .094, kn), (.015, .66), (.007, .80), (.009, .88), (.026, top)]))
    b = .176; Bk = dict(waist=[(.038, top), (bw - .040, top + .022)], rise=curve([(bw - .040, top + .022), (bw - .004, cr + .10), (bw + .018, cr + .035), (bw + .080, cr - .006)]), inseam=curve([(bw + .080, cr - .006), (b + .122, cr - .10), (b + .108, kn), (b + .096, he)]), hem=[(b + .096, he), (b - .096, he)], side=curve([(b - .096, he), (b - .108, kn), (.019, .66), (.007, .80), (.011, .88), (.038, top)]))
    ws = lambda E: list(E.items())
    def flip(E): return [(k, mirror(np.asarray(E[k])[::-1])) for k in ("waist", "side", "hem", "inseam", "rise")]
    P["FR"], P["FL"], P["BL"], P["BR"] = ws(F), flip(F), ws(Bk), flip(Bk)       # as seen from outside: u to the right, so u is +x in front and -x behind
    for a in "LR": S += [(("F" + a, "side", 1), ("B" + a, "side")), (("F" + a, "inseam", 1), ("B" + a, "inseam"))]
    S += [(("FL", "rise", 1), ("FR", "rise")), (("BL", "rise", 1), ("BR", "rise"))]; wf, wb = length(np.array(F["waist"])), length(np.array(Bk["waist"])); y = .040; c = np.array([0, wf, wf + wb, wf + 2 * wb, 2 * wf + 2 * wb]) * .985
    P["band"] = [("a", [(c[0], 0), (c[1], 0)]), ("b", [(c[1], 0), (c[2], 0)]), ("c", [(c[2], 0), (c[3], 0)]), ("d", [(c[3], 0), (c[4], 0)]), ("e", [(c[4], 0), (c[4], y)]), ("top", [(c[4], y), (c[0], y)]), ("s", [(c[0], y), (c[0], 0)])]
    S += [(("band", "a"), ("FL", "waist")), (("band", "b"), ("BL", "waist")), (("band", "c"), ("BR", "waist")), (("band", "d"), ("FR", "waist")), (("band", "e", 1), ("band", "s"))]      # from the middle front to her left, round the back
    legs = {k: w.limb(["thigh" + k, "shin" + k, "foot" + k], 0, 7.)[[0, 1, 2]] for k in "LR"}

    def place(p, u):
        if p == "band": t = u[:, 0] / c[-1] * 2 * np.pi; return np.stack([.155 * np.sin(t), -.022 - .118 * np.cos(t), top + .012 + u[:, 1]], 1)
        fr, k = p[0] == "F", p[1]; sg = 1 if k == "L" else -1; E = F if fr else Bk; W_ = fw if fr else bw; q = np.abs(u[:, 0]); z = u[:, 1]; side, ins = np.array(E["side"])[::-1], np.array(E["inseam"]); a0 = np.interp(-z, -side[:, 1], side[:, 0]); a1 = np.interp(-z, -ins[:, 1], ins[:, 0])
        l = legs[k]; tz = np.clip(z, .02, None); cx, cy = np.interp(-tz, -l[:, 2], l[:, 0]), np.interp(-tz, -l[:, 2], l[:, 1]); wd = a1 - a0; al = ((q - a0) / wd - .5) * np.pi; r = (wd / np.pi) * 1.02 + .004; xl = cx - sg * r * np.sin(al); yl = cy + (-1 if fr else 1) * r * np.cos(al) * 1.05
        ph = np.clip((W_ - q) / W_, -.25, 1) * np.pi / 2; xu = sg * .178 * np.sin(ph); yu = -.004 + (-1 if fr else 1) * .128 * np.cos(ph); t = smooth(cr - .06, cr + .06, z); return np.stack([xl * (1 - t) + xu * t, yl * (1 - t) + yu * t, z + .004], 1)
    return P, S, place


def make_jeans(name, w):
    P, S, place = jeans(name, w); g = Garment(P, S, .0125, place, stiff=dict(band=6)); t0 = time.time(); print("jeans", len(g.uv), len(g.f)); still = w.at(12, 7); B = 1.2e-4
    run(g, still, 30, B, ks=.03, grav=0, say="sew", own=False); run(g, still, 30, B, ks=.3, grav=1, say="sew", own=False); g.weld(); q = lambda n: (lambda s: w.at(12 * (1 - s / n), 7 * smooth(1, 0, s / n)))
    pin = lambda: (np.unique(g.one[g.edge["band", "top"]]), 1.006); run(g, q(60), 60, B, say="hang", pin=pin(), sub=25)
    def sit(s): t = np.sin(np.pi * s / 170) ** 2; return w.at(0, 4 * t, hip=(78 * t, 74 * t), knee=(88 * t, 84 * t))
    def steps(s):                                              # a step with each leg, so that the cloth creases where it creases on people
        t = s / 260; a, b = np.sin(np.pi * np.clip(t * 2, 0, 1)) ** 2, np.sin(np.pi * np.clip(t * 2 - 1, 0, 1)) ** 2; return w.at(0, hip=(50 * a - 12 * b, 45 * b - 12 * a), knee=(75 * a, 68 * b))
    run(g, sit, 170, B, say="sit", pin=pin(), sub=25, give=22, rate=.10); run(g, steps, 260, B, say="walk", pin=pin(), sub=25, give=22, rate=.10); run(g, w.at(0), 50, B, say="hang", pin=pin(), sub=25, give=30); save(name, "jeans", g, 0); finest(name, "jeans", g, w.at(0), B, pin=pin, thick=.0015); print("%.0f s" % (time.time() - t0))


def finest(name, what, g, body, B, pin=lambda: None, steps=(70, 50), pucker=.02, give=40, **k):
    """two rounds of finer cloth from where it hangs"""
    for l, (n, sub) in enumerate(zip(steps, (55, 110))):
        g.keep = .7; g.finer(); g.pucker(pucker * (l + 1) / 2); run(g, body, n, B, say="fine", sub=sub, give=give, damp=.85, pin=pin(), **k); save(name, what, g, l + 1)


def torso(u, back, half, a=.178, b=.135, cy=-.040, lean=(1.20, 1.36), sx=1., sy=.022, up=.018):
    """round the chest below the armholes, two flat halves towards the shoulders. half: pattern width from the middle to the side"""
    ph = u[:, 0] / half * np.pi / 2; k = -1 if back else 1; x = k * a * np.sin(ph); y = cy - k * b * np.cos(ph); t = smooth(*lean, u[:, 1]); return np.stack([x * (1 - t) + k * u[:, 0] * sx * t, y * (1 - t) + (.012 - k * sy) * t, u[:, 1] + up * t], 1)


def load(name, what, level):
    D = np.load(f"{WORK}/{name}_{what}_{level}.npz"); return D["x"], D["n"]


def make_tee(name, w):
    hem, arm, h = .800, 1.205, .0125; half, hh = .238, .250
    Bk = dict(neck=curve([(0, 1.374), (.045, 1.378), (.088, 1.394)]), sh=[(.088, 1.394), (.158, 1.366)], arm=curve([(.158, 1.366), (.150, 1.30), (.168, 1.24), (half, arm)]), side=curve([(half, arm), (half - .012, 1.04), (hh, .90), (hh, hem)]), hem=[(hh, hem), (0, hem - .004)])
    F = dict(Bk); F["neck"] = curve([(0, 1.330), (.040, 1.337), (.074, 1.362), (.088, 1.394)]); F["arm"] = curve([(.158, 1.366), (.142, 1.30), (.162, 1.24), (half, arm)])
    ring = lambda E: [(k + "R", E[k]) for k in ("neck", "sh", "arm", "side", "hem")] + [(k + "L", mirror(np.asarray(E[k])[::-1])) for k in ("hem", "side", "arm", "sh", "neck")]
    P = dict(F=ring(F), B=ring(Bk)); S = [(("F", "sh" + a, 1), ("B", "sh" + b)) for a, b in ("RL", "LR")] + [(("F", "side" + a, 1), ("B", "side" + b)) for a, b in ("RL", "LR")]
    place = lambda p, u: torso(u, p == "B", half, .172, .130, -.036); g = Garment(P, S, h, place); print("tee", len(g.uv), len(g.f)); B = 1.2e-5; t0 = time.time(); more = [load(name, "jeans", 0)]; k = dict(weight=.17, thick=.0018)
    run(g, w.at(30, 0, more), 30, B, ks=.03, grav=0, say="sew", own=False, **k); run(g, w.at(30, 0, more), 30, B, ks=.3, grav=2, say="sew", own=False, **k); g.weld()
    run(g, lambda s: w.at(30 * smooth(1, 0, s / 70), 0, more, lean=10 * np.sin(np.pi * s / 70)), 70, B, say="hang", sub=25, **k); run(g, w.at(0, 0, more), 60, B, say="hang", sub=25, **k); save(name, "tee", g, 0); finest(name, "tee", g, w.at(0, 0, more), B, pucker=.0, **k); print("%.0f s" % (time.time() - t0))


def jacket(name, w):
    """denim jacket, open: back, two fronts, sleeves, cuffs, waistband, collar"""
    hem, arm, h = .905, 1.190, .0125; half, hh = .262, .240; ov = .016; bandh, cuffh = .042, .050
    Bk = dict(neck=curve([(0, 1.372), (.042, 1.376), (.080, 1.393)]), sh=[(.080, 1.393), (.206, 1.352)], arm=curve([(.206, 1.352), (.194, 1.295), (.204, 1.235), (.226, 1.206), (half, arm)]), side=curve([(half, arm), (half - .004, 1.04), (hh, hem)]), hem=[(hh, hem), (0, hem)])
    Fr = dict(neck=curve([(-ov, 1.312), (.030, 1.316), (.066, 1.344), (.080, 1.393)]), sh=Bk["sh"], arm=curve([(.206, 1.352), (.184, 1.295), (.197, 1.232), (.222, 1.204), (half, arm)]), side=Bk["side"], hem=[(hh, hem), (-ov, hem)], front=[(-ov, hem), (-ov, 1.312)])
    fl = lambda E, k: mirror(np.asarray(E[k])[::-1]); order = ("neck", "sh", "arm", "side", "hem")
    P = dict(B=[(k + "R", Bk[k]) for k in order] + [(k + "L", fl(Bk, k)) for k in order[::-1]], FL=[(k, Fr[k]) for k in order + ("front",)], FR=[(k, fl(Fr, k)) for k in ("front",) + order[::-1]])
    # u of the back runs to her right, so its right half (u > 0) is her right side
    S = [(("FL", "sh", 1), ("B", "shL")), (("FR", "sh", 1), ("B", "shR")), (("FL", "side", 1), ("B", "sideL")), (("FR", "side", 1), ("B", "sideR"))]
    # sleeve: u to the front for her right arm, to the back for her left; cap from the back or front corner over the top
    sw, cap, un, bw_ = .365, .088, .392, .252; ch = lambda f: curve([(0, 0), (.040, -.007), (.092, -.040 if f else -.034), (.140, -.074 if f else -.066), (sw / 2, -cap)])
    for a in "LR":
        f = a == "R"                                          # the right half (u > 0) goes to the front armhole on her right arm
        r, l = ch(f), mirror(ch(not f)[::-1]); P["S" + a] = [("capr", r), ("ur", curve([(sw / 2, -cap), (.160, -cap - .16), (bw_ / 2, -cap - un)])), ("bot", [(bw_ / 2, -cap - un), (-bw_ / 2, -cap - un)]), ("ul", mirror(curve([(sw / 2, -cap), (.160, -cap - .16), (bw_ / 2, -cap - un)])[::-1])), ("capl", l)]
        S.append((("S" + a, "ur", 1), ("S" + a, "ul"))); cw = .222; P["C" + a] = [("top", [(-cw / 2, 0), (cw / 2, 0)]), ("r", [(cw / 2, 0), (cw / 2, -cuffh)]), ("end", [(cw / 2, -cuffh), (-cw / 2, -cuffh)]), ("l", [(-cw / 2, -cuffh), (-cw / 2, 0)])]; S += [(("S" + a, "bot", 1), ("C" + a, "top")), (("C" + a, "r", 1), ("C" + a, "l"))]
        # armhole of the back runs from the shoulder down on her right (armR) and up on her left (armL); front: FL down, FR up
        if a == "R": S += [(("SR", "capr", 1), ("FR", "arm")), (("SR", "capl", 1), ("B", "armR"))]
        else: S += [(("SL", "capl", 1), ("FL", "arm")), (("SL", "capr", 1), ("B", "armL"))]
    wb, wf = hh, hh + ov; c = np.cumsum([0, wf, 2 * wb, wf]) * .985; P["W"] = [("e0", [(c[0], -bandh), (c[0], 0)][::-1]), ("low", [(c[0], -bandh), (c[3], -bandh)]), ("e1", [(c[3], -bandh), (c[3], 0)]), ("tr", [(c[3], 0), (c[2], 0)]), ("tbR", [(c[2], 0), ((c[1] + c[2]) / 2, 0)]), ("tbL", [((c[1] + c[2]) / 2, 0), (c[1], 0)]), ("tl", [(c[1], 0), (c[0], 0)])]
    # band: from the middle front to her left, round the back; the back's hem is two edges, one after the other
    S += [(("W", "tl"), ("FL", "hem")), (("W", "tr"), ("FR", "hem")), (("W", "tbR"), ("B", "hemR")), (("W", "tbL"), ("B", "hemL"))]
    nb, nf = length(Bk["neck"]), length(Fr["neck"]); m = nb + nf - .012; col = .072; fall = .030
    P["K"] = [("nr", [(-m, 0), (-nb, 0)]), ("nbR", [(-nb, 0), (0, 0)]), ("nbL", [(0, 0), (nb, 0)]), ("nl", [(nb, 0), (m, 0)]), ("p1", [(m, 0), (m + .020, col)]), ("out", curve([(m + .020, col), (m * .5, col + .004), (0, col + .006), (-m * .5, col + .004), (-m - .020, col)])), ("p0", [(-m - .020, col), (-m, 0)])]
    S += [(("K", "nr", 1), ("FR", "neck")), (("K", "nbR", 1), ("B", "neckR")), (("K", "nbL", 1), ("B", "neckL")), (("K", "nl", 1), ("FL", "neck"))]
    arms = {k: w.limb(["uarm" + k, "farm" + k, "hand" + k], 35, 0)[:4] for k in "LR"}
    def place(p, u):
        if p == "B": return torso(u, True, half, .186, .150, -.040, sx=1.0)
        if p in ("FL", "FR"): q = u.copy(); q[:, 0] = u[:, 0] * (1 if p == "FL" else 1); return torso(q, False, half, .186, .152, -.040, sx=1.0)
        if p[0] in "SC":
            k = p[1]; sg = 1 if k == "L" else -1; t = -u[:, 1] + (.004 if p[0] == "S" else cap + un + .004); wd = np.interp(t, [0, cap, cap + .16, cap + un, 1], [sw, sw, .32, bw_, .235]); r = wd / (2 * np.pi) * 1.05; an = u[:, 0] / wd * 2 * np.pi * (1 if k == "R" else -1); out = np.array([sg * 1., 0, .75]); return tube(arms[k] + [sg * .012, 0, .006], t - .022, an, r, out, np.array([0, -1., 0]))
        if p == "W": t = u[:, 0] / c[3] * 2 * np.pi; return np.stack([.180 * np.sin(t), -.030 - .146 * np.cos(t), hem - .012 + u[:, 1]], 1)
        t = u[:, 0] / m * np.radians(152); r = np.where(u[:, 1] < fall, 0, (u[:, 1] - fall) * .75) + .004; z0 = 1.388 - .062 * smooth(.3, 1, np.abs(u[:, 0]) / m); z = z0 + np.where(u[:, 1] < fall, u[:, 1], fall - (u[:, 1] - fall) * .6); return np.stack([(.084 + r) * np.sin(t) * -1 * -1, -.012 + (.074 + r) * np.cos(t), z], 1)
    # collar: u > 0 goes to her left when it stands up and is seen from inside, so the outside is what shows once it is folded over
    return P, S, place, dict(c=c, m=m, nb=nb, nf=nf, col=col, fall=fall)


def make_jacket(name, w):
    P, S, place, q = jacket(name, w); g = Garment(P, S, .0125, place, stiff=dict(W=4, CL=4, CR=4, K=3)); print("jacket", len(g.uv), len(g.f)); B = 7e-5; t0 = time.time(); more = [load(name, "jeans", 1), load(name, "tee", 1)]; k = dict(weight=.38, thick=.0026, mu=.3); K = g.names.index("K")
    g.fold = lambda uv, pan: (pan == K).all(1) & (np.abs(uv[..., 1].mean(1) - q["fall"]) < .012)
    run(g, w.at(35, 0, more), 40, B, ks=.02, grav=0, say="sew", own=False, **k); run(g, w.at(35, 0, more), 40, B, ks=.3, grav=2, say="sew", own=False, **k); g.weld()
    def down(s): t = s / 80; return w.at(35 * smooth(1, 0, t), 0, more, lean=8 * np.sin(np.pi * t))
    def bend(s): t = s / 140; a, b = np.sin(np.pi * np.clip(t * 1.6, 0, 1)) ** 2, np.sin(np.pi * np.clip(t * 1.6 - .6, 0, 1)) ** 2; return w.at(0, 0, more, elbow=(75 * a, 70 * b), swing=(18 * a - 14 * b, 18 * b - 14 * a))
    def turn(s): t = s / 110; a = np.sin(2 * np.pi * t); return w.at(0, 0, more, twist=16 * a, side=7 * np.sin(np.pi * t) ** 2, lean=6 * np.sin(np.pi * t) ** 2)
    run(g, down, 80, B, say="arms down", sub=25, give=22, rate=.1, **k); run(g, bend, 140, B, say="elbows", sub=25, give=22, rate=.10, **k); run(g, turn, 110, B, say="turn", sub=25, give=22, rate=.10, **k); run(g, w.at(0, 0, more), 60, B, say="hang", sub=25, give=30, **k); save(name, "jacket", g, 0)
    finest(name, "jacket", g, w.at(0, 0, more), B, **k); print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    name = sys.argv[1]; what = sys.argv[2:] or ["jeans", "tee", "jacket"]; w = Wearer(name)
    for k in what: globals()["make_" + k](name, w)

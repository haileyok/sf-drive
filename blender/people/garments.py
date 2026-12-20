"""The wardrobe: every piece is a function of the body it is worn on and of what lies below. A piece: dict(x, n, f: as it hangs in the resting pose; W: bone weights; A: numbers per corner for painting it; kind; part)
Columns of A: 0 u (metres round the body or the arm from its front middle), 1 v (metres: height, or way along the sleeve), 2 where (0 trunk, 1 left sleeve, 2 right sleeve, 3 left leg, 4 right leg, 5 collar, 6 hood, 7 extra),
3 seam between sleeve and trunk (metres from it), 4..6 place in the form."""
import time
import numpy as np
from scipy.spatial import cKDTree
from forms import *
from cloth3 import Sheet, Moving, run
from mh import BI, BONES, norm, normals, Person

H = .0105


def carried(w, p, sides=True, blend=5):
    """bone weights from the nearest places of the body, evened out"""
    d, i = w.t.query(p, 24, workers=8); k = 1 / (d + .012) ** 2; k /= k.sum(1)[:, None]; return (w.W[i] * k[..., None]).sum(1)


def evened(W, f, n, rounds):
    import scipy.sparse as sp
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds): W = .5 * W + .5 * (A @ W)
    return W


def finish(g, A, W, S, kind, part, **more): return dict(x=g.x, n=normals(g.x, g.f), f=g.f, A=A, W=W, kind=kind, part=part, **S, **more)


def settle(w, g, A, bend, weight, inner=(), thick=.003, give=0, fine=1, down=70, still=50, mu=.35, pin=None, quiet=False, hide=None, **k):
    """arms go from the pose of the form into the resting pose, a few movements crease the cloth, then it hangs still. What is worn below (inner) has both shapes too and moves with the body"""
    m = Moving(w, (w.hand["L"] + w.hand["R"] > .35) if hide is None else hide, inner); all_ = Moving(w, (w.hand["L"] + w.hand["R"] > .35) if hide is None else hide, [dict(q, x1=q["x"], n1=q["n"]) for q in inner]); t0 = time.time();     # hands would catch the cloth on their way down
    loose = [q for q in inner if q.get("free")]; lay = [(q["x0"], q["n0"]) for q in loose]; lay1 = [(q["x1"], q["n1"]) for q in loose]; kw = dict(weight=weight, thick=thick, mu=mu, own=True, **k); pn = lambda: None if pin is None else pin(g)
    run(g, m.at(0, lay), 30, bend, sub=14, pin=pn(), **kw); S = dict(x0=g.x.copy(), n0=normals(g.x, g.f))
    def way(s):
        t = smooth(0, 1, (s + 1) / down); return m.at(t, [(a * (1 - t) + b * t, na) for (a, na), (b, nb) in zip(lay, lay1)])
    run(g, way, down, bend, sub=18, give=give, rate=.08, pin=pn(), **kw); run(g, m.at(1, lay1), still, bend, sub=18, give=give, rate=.05, damp=.86, pin=pn(), **kw); run(g, all_.at(1, lay1), 16, bend, sub=18, damp=.8, pin=pn(), **kw); S |= dict(x1=g.x.copy(), n1=normals(g.x, g.f))
    for i in range(fine): g.keep = .7; A = g.finer(A); run(g, all_.at(1, [(q["x"], q["n"]) for q in loose]), 34, bend, sub=40, give=give * 1.5, damp=.84, pin=pn(), **kw)
    if not quiet: print("      %d corners, %.0f s" % (len(g.x), time.time() - t0), flush=True)
    return A, S


def top(w, chest=.012, waist=.018, hip=.016, hem=.86, sleeve=1.95, upper=.012, elbow=.012, cuff=.006, drape=.35, bridge=.10, neck=(.030, -.052), wide=.082, front=None, bend=2e-5, weight=.2, inner=(), thick=.003, give=0, kind="tee", part=2, h=H, cuffed=0., long=1.02, tight=None, band=0., high=None, fine=1, stiffer=5., **k):
    """shirts, sweaters, jackets, coats, dresses above the waist. hem: height of its lower edge; sleeve: 0 shoulder, 1 elbow, 2 wrist; neck: height of the opening behind and in front, from the root of the neck;
    front: how far an open front gapes (metres to each side) or None; drape: how much it follows the waist (0: hangs straight from the widest); cuffed / band: how much narrower the last centimetres are"""
    w0, w = w, Moving.dressed(w, inner); P, J = w.P, w.J; T = J["neck"][1]; y0 = hem - .12; lo = [-.62, y0, -.42]; hi = [.62, T + .16, .42]
    legs = w.leg["L"] + w.leg["R"]; G = Grid(lo, hi, .0085); trunk = (w.trunk + w.neck * 0 + legs * (w.p[:, 1] > y0 - .05) > .5) & (w.p[:, 1] < T + .075)
    if hem < w.crotch: trunk |= (legs > .5) & (w.p[:, 1] > y0 - .05)
    yc, yw, yh = J["uarmL"][1] - .10, J["spine"][1] + .02, J["thighL"][1]; ey = lambda p, n: np.interp(p[:, 1], [yh - .3, yh, yw, yc, J["uarmL"][1] + .02, T + .02], [hip, hip, waist, chest, chest * .55, .003])
    F = w.field(G, trunk, ey); 
    try: F = closing(G, F, bridge)
    except ValueError: pass
    F = hang(G, F, 2.5 + (drape - 2.5) * smooth(yc + .02, yc - .12, G.ax[1]))
    q = G.points(); S_ = {}
    if sleeve > 0:
        for S in "LR":
            pick = (w.arm[S] > .35) & (w.hand[S] < .6); f = lambda p, n: np.interp(w.arm_t(p, S), [0, .5, 1, 1.6, 2.0], [upper, upper, elbow, (elbow + cuff) / 2, cuff]); q_ = w.field(G, pick, f); S_[S] = q_
        A_ = np.minimum(S_["L"], S_["R"]); U = smin(F, A_, .035)
    else: A_ = np.full(F.shape, 1.); U = F
    v, f = G.surface(U); v, f, _ = biggest(v, f); v, f = even(v, f, h); 
    if np.einsum("ij,ij->i", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), v[f].mean(1) - v.mean(0)).sum() < 0: f = f[:, ::-1]
    ds = G.at(A_ - F, v); side = np.where(v[:, 0] < 0, "L", "R"); arm = ds < 0; t = np.where(v[:, 0] < 0, w.arm_t(v, "L"), w.arm_t(v, "R")); c = np.array([0, 0, J["chest"][2] * .5 + J["hips"][2] * .5 + .0]); ang = np.arctan2(v[:, 0], v[:, 2] - c[2]); rr = np.hypot(v[:, 0], v[:, 2] - c[2]); A = np.zeros((len(v), 7)); A[:, 0] = ang * .165; A[:, 1] = v[:, 1]; A[:, 2] = np.where(arm, np.where(v[:, 0] < 0, 1, 2), 0); A[:, 3] = ds; A[:, 4:] = v
    for S, l in (("L", 1), ("R", 2)):
        m = A[:, 2] == l; a, b, e = J["uarm" + S], J["farm" + S], J["hand" + S]; ax = norm(b - a) * .5 + norm(e - b) * .5; ax = norm(ax); fr = norm(np.array([0, 0, 1.]) - ax * ax[2]); sd = np.cross(ax, fr); r = v - a; A[m, 0] = np.arctan2((r[m] @ sd), (r[m] @ fr)) * .055; A[m, 1] = t[m] * .27
    # the openings
    s = np.where(arm, (sleeve - t) * .27, v[:, 1] - hem); v, f, A = clip(v, f, A, s); 
    around = (w.neck > .5) & (np.abs(w.p[:, 1] - T - .015) < .02); zc = (w.p[around, 2].max() + w.p[around, 2].min()) / 2; r = np.hypot(v[:, 0], v[:, 2] - zc); ny = T + neck[0] + (neck[1] - neck[0]) * smooth(-.05, .07, v[:, 2] - zc); s = np.where(r < .19, np.minimum(np.maximum(ny - v[:, 1], (r - wide) * .9 if high is None else -1), T + max(.045, neck[0] + .012) - v[:, 1] if high is None else 1), 1.); v, f, A = clip(v, f, A, s); v, f, A = biggest(v, f, A)
    if front is not None: gap = front if callable(front) else (lambda y: np.full(len(y), front)); s = np.where((v[:, 2] > J["chest"][2] + .02) & (A[:, 2] == 0), np.abs(v[:, 0]) - gap(v[:, 1]), 1.); v, f, A = clip(v, f, A, s); v, f, A = biggest(v, f, A)
    # the neck holds a garment up: its opening keeps its height
    nk = np.concatenate([v[r] for r in loops(f)]); nk = nk[(np.hypot(nk[:, 0], nk[:, 2] - zc) < .17) & (nk[:, 1] > T - (.12 if front is None else .035)) & (np.abs(nk[:, 0]) < .17)]; tn = cKDTree(nk) if len(nk) else None
    def held(g): i = np.flatnonzero(tn.query(g.r)[0] < .011); return i, g.r[i, 1] - .002
    W = carried(w, v); W = evened(W, f, len(v), 6)
    def longer(a, b):
        k = np.ones(len(a)); m = (a + b) / 2; d = norm(b - a); y = m[:, 1]
        for S, sg in (("L", -1), ("R", 1)):
            t = w.arm_t(m, S); on = (m[:, 0] * sg > 0) & (G.at(A_ - F, m) < 0); ax = norm(J["hand" + S] - J["uarm" + S]); al = np.abs(d @ ax); k = np.where(on, k * (1 + (long - 1) * al), k)
            if cuffed: k = np.where(on & (t > sleeve - .22), k * (1 - cuffed * (1 - al)), k)
        if band: k = np.where((y < hem + .055) & (np.abs(d[:, 1]) < .5), k * (1 - band), k)
        return k
    st = np.ones(len(v)) if front is None else 1 + stiffer * smooth(.13, .05, np.abs(v[:, 0]) - (0 if callable(front) else front)) * (v[:, 2] > J["chest"][2]) * (A[:, 2] == 0); g = Sheet(v, f, h, st, longer); A, S = settle(w0, g, np.hstack([A, W]), bend, weight, inner, thick, give, fine, pin=held if tn is not None else None, **k); return finish(g, A[:, :7], A[:, 7:], S, kind, part)


def trousers(w, waist=1.02, hem=.055, seat=.006, thigh=.008, knee=.012, calf=.018, ankle=.02, taper=.10, bend=8e-5, weight=.35, inner=(), thick=.003, give=18, kind="jeans", part=4, long=1.03, h=H, bridge=.05, fine=1, elastic=0., **k):
    """trousers of any width; hem: height of the lower edge; long: more cloth below the knee than leg, it falls in folds on the shoe; taper: how fast it may follow the leg inwards (0: straight down)"""
    w0, w = w, Moving.dressed(w, inner); P, J = w.P, w.J; lo = [-.42, hem - .05, -.34]; hi = [.42, waist + .06, .34]; G = Grid(lo, hi, .0085); legs = w.leg["L"] + w.leg["R"]; low = J["footL"][1]; F = None
    for S, sg in (("L", -1), ("R", 1)):
        pick = (w.leg[S] > .3) & (w.p[:, 1] > low - .01) & (w.p[:, 0] * sg > -.01); e = lambda p, n: np.interp(w.leg_t(p, S), [0, .5, 1, 1.5, 2], [thigh, thigh, knee, calf, ankle]); q = w.field(G, pick, e); X = G.ax[0][:, None, None]; q = np.maximum(q, -X * sg + .0015); q = np.maximum(hang(G, q, 2.5 + (taper - 2.5) * smooth(w.crotch - .02, w.crotch - .22, G.ax[1])), -X * sg + .0015); F = q if F is None else np.minimum(F, q)
    trunk = (w.trunk > .3) & (w.p[:, 1] < waist + .12) & (w.p[:, 1] > w.crotch - .02) | (legs > .3) & (w.p[:, 1] > w.crotch + .015); B = w.field(G, trunk, lambda p, n: np.interp(p[:, 1], [w.crotch, waist - .08, waist], [seat, seat, .003]))
    try: B = closing(G, B, bridge)
    except ValueError: pass
    U = smin(F, B, .02); v, f = G.surface(U); v, f, _ = biggest(v, f); v, f = even(v, f, h)
    if np.einsum("ij,ij->i", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), normals(v, f)[f].sum(1)).sum() < 0 or (normals(v, f) * (v - np.c_[np.sign(v[:, 0]) * .1, v[:, 1], v[:, 2] * 0 + .02])).sum() < 0: f = f[:, ::-1]
    side = v[:, 0] < 0; A = np.zeros((len(v), 7)); A[:, 1] = v[:, 1]; A[:, 2] = np.where(side, 3, 4); A[:, 3] = v[:, 1] - w.crotch; A[:, 4:] = v
    for S, l in (("L", 3), ("R", 4)):
        m = A[:, 2] == l; a, b, c = J["thigh" + S], J["shin" + S], J["foot" + S]; y = v[m, 1]; cx = np.interp(-y, [-a[1], -b[1], -c[1]], [a[0], b[0], c[0]]); cz = np.interp(-y, [-a[1], -b[1], -c[1]], [a[2], b[2], c[2]]); A[m, 0] = np.arctan2(v[m, 0] - cx, v[m, 2] - cz) * .08
    v, f, A = clip(v, f, A, v[:, 1] - hem); v, f, A = clip(v, f, A, waist - v[:, 1]); v, f, A = biggest(v, f, A); W = carried(w, v); W = evened(W, f, len(v), 6)
    ky = J["shinL"][1]
    def longer(a, b): m = (a + b) / 2; al = np.abs(norm(b - a)[:, 1]); k = 1 + (long - 1) * al * smooth(ky + .05, ky - .10, m[:, 1]); k = np.where(m[:, 1] > waist - .03, k * (1 - .03 * (1 - al)), k); return np.where((m[:, 1] < hem + .06), k * (1 - elastic * (1 - al)), k)
    pin = lambda g: (np.flatnonzero(g.r[:, 1] > waist - .012), waist * w.P.v[:, 1].max() / max(w.P.v[:, 1].max(), 1e-9)); g = Sheet(v, f, h, None, longer); A, S = settle(w0, g, np.hstack([A, W]), bend, weight, inner, thick, give, fine, pin=pin, **k); return finish(g, A[:, :7], A[:, 7:], S, kind, part)


if __name__ == "__main__":
    import sys, quick
    out = "/home/penguin/scratch-ref/sf-drive/work/people/look/"; from looks import TYPES
    ps = []; T = TYPES[int(sys.argv[1]) if len(sys.argv) > 1 else 0]; w = Wearer(Person(**T["body"])); print(T["name"]); j = trousers(w); sh = lambda n, c: (n["x"], n["f"], c)
    for i, k in enumerate((dict(waist=.03, chest=.018, hip=.022, drape=.15, bend=7e-6, long=1.05, sleeve=.62, upper=.022, elbow=.03, hem=.84), dict(waist=.04, chest=.024, hip=.026, drape=.1, bend=3e-5, long=1.10, sleeve=2.03, upper=.02, elbow=.022, cuff=.012, cuffed=.25, band=.12, hem=.84, thick=.004, weight=.35, give=8), dict(waist=.05, chest=.035, hip=.045, drape=.05, bend=1.2e-4, long=1.03, sleeve=2.02, upper=.026, elbow=.026, cuff=.024, hem=.55, thick=.006, weight=.6, give=18, front=.05, neck=(.02, -.09), wide=.088))):
        t = top(w, inner=[j], **k); parts = [(w.P.v, w.f, (.55, .38, .30)), sh(j, (.10, .14, .22)), sh(t, ((.55, .55, .53), (.30, .10, .09), (.16, .14, .12))[i])]
        for a, e in ((0, (.6, 1.1, 4.6)), (1, (3.6, 1.2, 2.9))): quick.shot(out + f"g_{i}{a}.png", parts, e, (0, .88, 0), 24, (420, 780)); ps.append(out + f"g_{i}{a}.png")
    quick.row(ps, out + "garments.png")
